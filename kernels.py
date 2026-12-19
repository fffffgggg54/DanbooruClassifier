"""Triton kernels"""

import torch
from torch import nn

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        raise
    triton = None

# CrossSwiGLU
# Codex + GPT 6.3 Astra

BATCH_TILE = 16
QUERY_TILE = 128
HIDDEN_TILE = 128
FORWARD_ROWS = 4


def can_use_fused_cross_swiglu_kernels(head: nn.Module, x: torch.Tensor, q: torch.Tensor) -> bool:
    f = head.ffn
    return (
        triton is not None
        # Older pickled heads predate use_kernels.
        and getattr(head, "use_kernels", False)
        and head.training
        and x.is_cuda
        and x.ndim == 2
        and x.shape[0] > 0
        and x.shape[0] % BATCH_TILE == 0
        and q.ndim == 2
        and q.shape[0] > 0
        and (not head.use_random_query or head.share_random_queries)
        and not f.pre_norm
        and f.drop1.p == 0.0
        and f.drop2.training
        and f.drop2.p == 0.5
        and type(f.norm) is nn.LayerNorm
        and f.norm.elementwise_affine
        and f.norm.bias is not None
        and type(f.act) is nn.SiLU
        and f.fc2.in_features == 2048
        and f.fc2.out_features == 1
        and f.fc2.bias is not None
        and f.fc2.weight.dtype == torch.float32
    )


class FusedCrossSwiGLU(torch.autograd.Function):
    @staticmethod
    def logits(f: nn.Module, x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        xp, g = f.fc1_x(x), f.fc1_q(q)
        # Keep the seed on the device so backward can reproduce the mask without a CPU sync.
        pair = torch.randint(0, 2147483647, (2, 1), device=x.device, dtype=torch.int64)
        seed = (pair[0] << 32) | pair[1]

        # Fold the LayerNorm affine transform into the scalar projection.
        w = f.fc2.weight.view(-1)
        v = f.norm.weight * w
        c = (f.norm.bias * w).sum() + f.fc2.bias[0]
        # Normalized rows have mean zero. Centering v simplifies backward.
        return FusedCrossSwiGLU.apply(xp, g, v - v.mean(), seed, f.norm.eps) + c

    @staticmethod
    def forward(ctx, x, g, v, seed, eps):
        bt, r = BATCH_TILE, FORWARD_ROWS
        B, H = x.shape
        K = g.shape[0]
        y = x.new_empty(B, K)
        mu = torch.empty_like(y)
        rs = torch.empty_like(y)
        _gated_norm_forward[(B * K // r,)](x, g, v, seed, y, mu, rs, B, K, H, eps, bt, r)
        ctx.save_for_backward(x, g, v, seed, y, mu, rs)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, g, v, seed, y, mu, rs = ctx.saved_tensors
        bt, kt, ht = BATCH_TILE, QUERY_TILE, HIDDEN_TILE
        B, H = x.shape
        K = g.shape[0]
        nk = (K + kt - 1) // kt
        dx = x.new_empty(nk, B, H)
        dg = torch.empty_like(g)
        dv = x.new_empty(nk, H)
        a = torch.empty_like(y)
        b = torch.empty_like(y)
        c = torch.empty_like(y)
        _norm_coefficients[((B * K + 255) // 256,)](
            y, mu, rs, dy.contiguous(), a, b, c, B * K, H, 256
        )
        _gated_norm_backward[(H // ht, nk)](
            x, g, v, seed, a, b, c, dx, dg, dv, B, K, H, bt, kt, ht
        )
        return dx.sum(0), dg, dv.sum(0), None, None


if triton is not None:
    @triton.jit
    def _gated_norm_forward(
        X,
        G,
        V,
        M,
        Y,
        Mean,
        Rs,
        B: tl.constexpr,
        K: tl.constexpr,
        H: tl.constexpr,
        EPS: tl.constexpr,
        PACK: tl.constexpr,
        R: tl.constexpr,
    ):
        p = tl.program_id(0)
        # Group the queries so nearby programs can reuse projected features.
        b0 = (p // (K * (PACK // R))) * PACK + (p % (PACK // R)) * R
        k = p // (PACK // R) % K
        b = b0 + tl.arange(0, R)
        j = tl.arange(0, H)
        x = tl.load(X + b[:, None] * H + j[None, :])
        g = tl.load(G + k * H + j)
        g = g * tl.sigmoid(g)
        v = tl.load(V + j)
        # Each image in the tile gets one keep bit. Backward regenerates the same word.
        word = tl.randint(tl.load(M), ((b0 // PACK) * K + k) * H + j)
        keep = ((word[None, :] >> (b[:, None] % PACK)) & 1) != 0
        z = tl.where(keep, 2.0 * x * g[None, :], 0.0)
        mu = tl.sum(z, 1) * (1.0 / H)
        z = z - mu[:, None]
        var = tl.sum(z * z, 1) * (1.0 / H)
        dot = tl.sum(z * v[None, :], 1)
        rs = tl.rsqrt(var + EPS)
        r = b * K + k
        tl.store(Y + r, rs * dot)
        tl.store(Mean + r, mu)
        tl.store(Rs + r, rs)


    @triton.jit
    def _norm_coefficients(
        Y, Mean, Rs, DY, A, Beta, C, N: tl.constexpr, H: tl.constexpr, D: tl.constexpr
    ):
        i = tl.program_id(0) * D + tl.arange(0, D)
        rs = tl.load(Rs + i, i < N, 0.0)
        mu = tl.load(Mean + i, i < N, 0.0)
        y = tl.load(Y + i, i < N, 0.0)
        u = tl.load(DY + i, i < N, 0.0)
        # For a retained product t = x * SiLU(g), dL/dt = A*v + Beta + C*t.
        # v is the centered output weight. The factor two is inverted dropout.
        a = 2.0 * u * rs
        b = a * y * rs * (1.0 / H)
        tl.store(A + i, a, i < N)
        tl.store(Beta + i, mu * b, i < N)
        tl.store(C + i, -2.0 * b, i < N)


    @triton.jit
    def _gated_norm_backward(
        X,
        G,
        V,
        M,
        A,
        Beta,
        C,
        DX,
        DG,
        DV,
        B: tl.constexpr,
        K: tl.constexpr,
        H: tl.constexpr,
        BT: tl.constexpr,
        KT: tl.constexpr,
        HT: tl.constexpr,
    ):
        ki = tl.program_id(1)
        h = tl.program_id(0) * HT + tl.arange(0, HT)
        v = tl.load(V + h)
        seed = tl.load(M)
        dw = tl.full((HT,), 0.0, tl.float32)
        # Each program owns its gate-gradient columns. Revisit them for each
        # group of images and reduce only the smaller image gradients across tiles.
        for bi in tl.range(0, B // BT):
            xx = ()
            dx = ()
            for i in tl.static_range(BT):
                xx += (tl.load(X + (bi * BT + i) * H + h),)
                dx += (tl.full((HT,), 0.0, tl.float32),)
            for j in tl.range(0, KT):
                k = ki * KT + j
                pre = tl.load(G + k * H + h, k < K, 0.0)
                sig = tl.sigmoid(pre)
                g = pre * sig
                word = tl.randint(seed, (bi * K + k) * H + h)
                dg = tl.full((HT,), 0.0, tl.float32)
                dxt = ()
                for i in tl.static_range(BT):
                    r = (bi * BT + i) * K + k
                    a = tl.load(A + r, k < K, 0.0)
                    b = tl.load(Beta + r, k < K, 0.0)
                    c = tl.load(C + r, k < K, 0.0)
                    t = xx[i] * g
                    take = ((word >> i) & 1) != 0
                    dh = tl.where(take, a * v + b + c * t, 0.0)
                    dg += dh * xx[i]
                    dxt += (dx[i] + dh * g,)
                    dw += tl.where(take, a * t, 0.0)
                dx = dxt
                addr = DG + k * H + h
                prev = tl.load(addr, (bi > 0) & (k < K), 0.0)
                tl.store(addr, prev + dg * sig * (1.0 + pre * (1.0 - sig)), k < K)
            for i in tl.static_range(BT):
                tl.store(DX + (ki * B + bi * BT + i) * H + h, dx[i])
            tl.debug_barrier()
        tl.store(DV + ki * H + h, dw)
