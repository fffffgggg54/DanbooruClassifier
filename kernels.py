"""Pure-Triton kernels for Danbooru ClassEmbedClassifierHeadOptimized.

Implements:
  1. `FusedCrossSwiGLU` (modes: `fast_128bit` using 8-query x 16-image 128-bit Philox via
     `tl.randint4x`, and `exact_rng` matching the legacy per-(b//16, k, h) `tl.randint` mask):
     - Forward: 1D single-warp (`HT=32, num_warps=1`) fused FFMA accumulation over H with zero
       shared memory, zero CTA barriers, and L2-swizzled batch-tile grid.
     - Backward: Fused norm_coeffs transpose + zeroing kernel, followed by 1D runtime-query-loop
       L2-coherent (`bi` fastest) backward with vectorized 16-float ABC unpacking and
       `sem="relaxed"` atomic reductions (or zero-atomic split-K reduction when
       `deterministic=True`).
  2. `FusedQueryPrep` (`query_noise + random_q + embed_norm + embed_drop + cat`):
     - Forward: 2 queries/CTA from a single `tl.randint4x` call (Box-Muller Gaussian pair +
       2 dropout uniforms), exact 2-pass LayerNorm, and 2-bit-packed coalesced uint8 mask.
     - Backward: computes `d_ln_w, d_ln_b` via `BD=32, NK=16, num_warps=1` (relaxed atomics or
       zero-atomic deterministic split-K reduction).

All kernels are exposed via `torch.library.custom_op` (`danbooru_head::*`) with `register_fake`
and `register_autograd` for `torch.compile(..., fullgraph=True)`, CUDA-Graph, and multi-stream
safety.
"""

from typing import Optional

import torch
from torch import nn

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        raise
    triton = None
    tl = None


BATCH_TILE = 16
KERNEL_MODES = ("full", "fast_swiglu", "exact_rng")


def can_use_fused_cross_swiglu_kernels(head: nn.Module, x: torch.Tensor, q: torch.Tensor) -> bool:
    f = head.ffn
    h = f.fc2.in_features
    return (
        triton is not None
        # Older pickled heads predate use_kernels.
        and getattr(head, "use_kernels", False)
        and head.training
        and x.is_cuda
        and x.ndim == 2
        and x.shape[0] > 0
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
        and h >= 32
        and (h & (h - 1)) == 0
        and f.fc2.out_features == 1
        and f.fc2.bias is not None
        and f.fc2.weight.dtype == torch.float32
    )


def can_use_fused_query_prep_kernels(
    head: nn.Module, x: torch.Tensor, q: Optional[torch.Tensor]
) -> bool:
    return (
        triton is not None
        and getattr(head, "use_kernels", False)
        and head.training
        and x.is_cuda
        and q is None
        and not head.class_embed.requires_grad
        and head.class_embed.device == x.device
        and head.class_embed.dtype == torch.float32
        and head.embed_dim == 1024
        and head.use_query_noise
        and head.use_random_query
        and head.share_random_queries
        and type(head.embed_norm) is nn.LayerNorm
        and head.embed_norm.elementwise_affine
        and head.embed_norm.bias is not None
        and head.embed_drop.training
        and 0.0 <= head.embed_drop.p < 1.0
    )


if triton is not None:
    # ==========================================================================
    # Shared Triton helpers (platform-agnostic built-in ops)
    # ==========================================================================
    @triton.jit
    def _fast_sigmoid(x):
        return 1.0 / (1.0 + tl.exp2(-x * 1.4426950408889634))

    @triton.jit
    def _u32_to_u01_open(u):
        uf = u.to(tl.uint32).to(tl.float32)
        scale: tl.constexpr = 1.0 / 4294967296.0
        return uf * scale + (0.5 * scale)

    @triton.jit
    def _unpack16(vec):
        """Unpack 16-element 1D tensor into 16 scalars purely in registers via tl.split."""
        v8a, v8b = tl.split(tl.reshape(vec, (8, 2)))
        v4a, v4b = tl.split(tl.reshape(v8a, (4, 2)))
        v4c, v4d = tl.split(tl.reshape(v8b, (4, 2)))
        v2a, v2b = tl.split(tl.reshape(v4a, (2, 2)))
        v2c, v2d = tl.split(tl.reshape(v4b, (2, 2)))
        v2e, v2f = tl.split(tl.reshape(v4c, (2, 2)))
        v2g, v2h = tl.split(tl.reshape(v4d, (2, 2)))
        s0, s8 = tl.split(v2a)
        s4, s12 = tl.split(v2b)
        s2, s10 = tl.split(v2c)
        s6, s14 = tl.split(v2d)
        s1, s9 = tl.split(v2e)
        s5, s13 = tl.split(v2f)
        s3, s11 = tl.split(v2g)
        s7, s15 = tl.split(v2h)
        return (s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)

    # ==========================================================================
    # 1. FusedCrossSwiGLU Forward Kernel (exact_rng and fast_128bit 8Q x 16B)
    # ==========================================================================
    @triton.jit
    def _swiglu_fwd_1d_kernel(
        X, G, V, Seed, Y, Mean, Rs,
        B: tl.constexpr, K: tl.constexpr, H: tl.constexpr, EPS: tl.constexpr,
        HT: tl.constexpr, BT: tl.constexpr, Q: tl.constexpr,
        EXACT_RNG: tl.constexpr, LOOP_STAGES: tl.constexpr,
    ):
        """1D single-warp fused FFMA forward (zero warp replication, zero SMEM, zero CTA barriers).

        RNG contract:
          - EXACT_RNG=True:  word = tl.randint(seed, ((b // 16) * K + k) * H + h),
                             keep = ((word >> (b % 16)) & 1) != 0
          - EXACT_RNG=False: (w0,w1,w2,w3) = tl.randint4x(seed, ((b // 16) * cdiv(K, 8) + (k // 8)) * H + h),
                             word = w_{(k % 8) // 2},
                             keep = ((word >> (((k % 8) % 2) * 16 + (b % 16))) & 1) != 0
        """
        N_BI: tl.constexpr = (B + BT - 1) // BT
        B_DIV: tl.constexpr = (B % BT == 0)
        K_GRP8: tl.constexpr = (K + 7) // 8

        pid = tl.program_id(0)
        bi = pid % N_BI
        p = pid // N_BI
        k0 = p * Q
        b_base = bi * BT
        bi16 = b_base // 16
        bit_off = b_base % 16

        seed = tl.load(Seed)
        base_h = tl.arange(0, HT)

        s1 = ()
        s2 = ()
        sv = ()
        for _ in tl.static_range(Q * BT):
            s1 += (tl.zeros((HT,), dtype=tl.float32),)
            s2 += (tl.zeros((HT,), dtype=tl.float32),)
            sv += (tl.zeros((HT,), dtype=tl.float32),)
        sum_v_vec = tl.zeros((HT,), dtype=tl.float32)

        k_grp = (p * Q) // 8
        q_start_in_8 = (p * Q) % 8

        for h0 in tl.range(0, H, HT, num_stages=LOOP_STAGES):
            h = h0 + base_h
            v = tl.load(V + h)
            sum_v_vec += v

            xx = ()
            for i in tl.static_range(BT):
                if B_DIV:
                    xx += (tl.load(X + (b_base + i) * H + h),)
                else:
                    xx += (tl.load(X + (b_base + i) * H + h, mask=(b_base + i) < B, other=0.0),)

            if not EXACT_RNG:
                r0, r1, r2, r3 = tl.randint4x(seed, (bi16 * K_GRP8 + k_grp) * H + h)

            ns1 = ()
            ns2 = ()
            nsv = ()
            for q in tl.static_range(Q):
                kq = k0 + q
                gq = tl.load(G + kq * H + h, mask=kq < K, other=0.0)
                if EXACT_RNG:
                    wq = tl.randint(seed, (bi16 * K + kq) * H + h) >> bit_off
                else:
                    q8 = q_start_in_8 + q
                    wq_raw = tl.where(q8 < 2, r0, tl.where(q8 < 4, r1, tl.where(q8 < 6, r2, r3)))
                    wq = wq_raw >> ((q8 & 1) * 16 + bit_off)
                g2 = 2.0 * gq * _fast_sigmoid(gq)
                for i in tl.static_range(BT):
                    z = tl.where(((wq >> i) & 1) != 0, xx[i] * g2, 0.0)
                    ns1 += (s1[q * BT + i] + z,)
                    ns2 += (s2[q * BT + i] + z * z,)
                    nsv += (sv[q * BT + i] + z * v,)
            s1 = ns1
            s2 = ns2
            sv = nsv

        invH: tl.constexpr = 1.0 / H
        sum_v = tl.sum(sum_v_vec, axis=0)
        for q in tl.static_range(Q):
            kq = k0 + q
            if kq < K:
                for i in tl.static_range(BT):
                    b_i = b_base + i
                    if B_DIV or (b_i < B):
                        mu = tl.sum(s1[q * BT + i], axis=0) * invH
                        var = tl.maximum(tl.sum(s2[q * BT + i], axis=0) * invH - mu * mu, 0.0)
                        rs = tl.rsqrt(var + EPS)
                        dot = tl.sum(sv[q * BT + i], axis=0) - mu * sum_v
                        oi = b_i * K + kq
                        tl.store(Y + oi, rs * dot)
                        tl.store(Mean + oi, mu)
                        tl.store(Rs + oi, rs)

    # ==========================================================================
    # 2. FusedCrossSwiGLU Backward Prep + Main Kernels (Atomic & Deterministic)
    # ==========================================================================
    @triton.jit
    def _swiglu_bwd_prep_kernel(
        Y, Mean, Rs, DY, A, Beta, C, DG, DX, DV,
        B: tl.constexpr, K: tl.constexpr, H: tl.constexpr,
        ZERO_OUTS: tl.constexpr, ZBLK: tl.constexpr,
        N_ABC_BLKS: tl.constexpr, N_DG_BLKS: tl.constexpr, N_DX_BLKS: tl.constexpr,
    ):
        """Single-launch fused norm_coeffs transpose (B,K)->(K,B) + optional zeroing of DG, DX, DV."""
        pid = tl.program_id(0)
        if pid < N_ABC_BLKS:
            nb: tl.constexpr = (B + 31) // 32
            pb = pid % nb
            pk = pid // nb
            b = pb * 32 + tl.arange(0, 32)
            k = pk * 32 + tl.arange(0, 32)
            m = (b[:, None] < B) & (k[None, :] < K)
            idx_in = b[:, None] * K + k[None, :]
            y = tl.load(Y + idx_in, mask=m, other=0.0)
            mu = tl.load(Mean + idx_in, mask=m, other=0.0)
            rs = tl.load(Rs + idx_in, mask=m, other=0.0)
            u = tl.load(DY + idx_in, mask=m, other=0.0)
            a = 2.0 * u * rs
            bb = a * y * rs * (1.0 / H)
            idx_out = k[None, :] * B + b[:, None]
            tl.store(A + idx_out, a, mask=m)
            tl.store(Beta + idx_out, mu * bb, mask=m)
            tl.store(C + idx_out, -2.0 * bb, mask=m)
        elif ZERO_OUTS and (pid < N_ABC_BLKS + N_DG_BLKS):
            p = pid - N_ABC_BLKS
            offs = p * ZBLK + tl.arange(0, ZBLK)
            tl.store(DG + offs, tl.zeros((ZBLK,), dtype=tl.float32), mask=offs < (K * H))
        elif ZERO_OUTS:
            p = pid - N_ABC_BLKS - N_DG_BLKS
            if p < N_DX_BLKS:
                offs_dx = p * ZBLK + tl.arange(0, ZBLK)
                tl.store(DX + offs_dx, tl.zeros((ZBLK,), dtype=tl.float32), mask=offs_dx < (B * H))
            else:
                offs_dv = tl.arange(0, H)
                tl.store(DV + offs_dv, tl.zeros((H,), dtype=tl.float32))

    @triton.jit
    def _swiglu_bwd_atomic_kernel(
        X, G, V, Seed, A, Beta, C, DX, DG, DV,
        B: tl.constexpr, K: tl.constexpr, H: tl.constexpr,
        HT: tl.constexpr, NK: tl.constexpr, EXACT_RNG: tl.constexpr,
    ):
        """L2-coherent (bi fastest) 1D backward with vectorized 16-float ABC loads and sem='relaxed' atomics."""
        BT: tl.constexpr = 16
        N_BI: tl.constexpr = (B + BT - 1) // BT
        B_DIV: tl.constexpr = (B % BT == 0)

        pid = tl.program_id(0)
        bi = pid % N_BI
        rem = pid // N_BI
        ki = rem % NK
        hi = rem // NK
        h = hi * HT + tl.arange(0, HT)

        Q_GRP: tl.constexpr = 1 if EXACT_RNG else 8
        K_GRP: tl.constexpr = (K + Q_GRP - 1) // Q_GRP
        kg_per = (K_GRP + NK - 1) // NK
        kg_start = ki * kg_per
        kg_end = tl.minimum(K_GRP, kg_start + kg_per)
        if kg_start >= kg_end:
            return

        seed = tl.load(Seed)
        v = tl.load(V + h)
        dw = tl.zeros((HT,), dtype=tl.float32)

        b_base = bi * BT
        xx = ()
        dx = ()
        for i in tl.static_range(16):
            if B_DIV:
                xx += (tl.load(X + (b_base + i) * H + h),)
            else:
                xx += (tl.load(X + (b_base + i) * H + h, mask=(b_base + i) < B, other=0.0),)
            dx += (tl.zeros((HT,), dtype=tl.float32),)

        ar16 = tl.arange(0, 16)
        mb16 = (b_base + ar16) < B

        if EXACT_RNG:
            for k0 in tl.range(kg_start, kg_end):
                pre = tl.load(G + k0 * H + h)
                base_abc = k0 * B + b_base
                if B_DIV:
                    av = tl.load(A + base_abc + ar16)
                    bev = tl.load(Beta + base_abc + ar16)
                    cv = tl.load(C + base_abc + ar16)
                else:
                    av = tl.load(A + base_abc + ar16, mask=mb16, other=0.0)
                    bev = tl.load(Beta + base_abc + ar16, mask=mb16, other=0.0)
                    cv = tl.load(C + base_abc + ar16, mask=mb16, other=0.0)
                wq = tl.randint(seed, (bi * K + k0) * H + h)
                sig = _fast_sigmoid(pre)
                g = pre * sig
                at = _unpack16(av)
                bet = _unpack16(bev)
                ct = _unpack16(cv)
                dg = tl.zeros((HT,), dtype=tl.float32)
                dxt = ()
                for i in tl.static_range(16):
                    take = ((wq >> i) & 1) != 0 if B_DIV else ((((wq >> i) & 1) != 0) & ((b_base + i) < B))
                    t = tl.where(take, xx[i] * g, 0.0)
                    dh = tl.where(take, at[i] * v + bet[i], 0.0) + ct[i] * t
                    dg += dh * xx[i]
                    dxt += (dx[i] + dh * g,)
                    dw += at[i] * t
                dx = dxt
                tl.atomic_add(DG + k0 * H + h, dg * sig * (1.0 + pre * (1.0 - sig)), sem="relaxed")
        else:
            for k_grp in tl.range(kg_start, kg_end):
                k0 = k_grp * 8
                w0, w1, w2, w3 = tl.randint4x(seed, (bi * K_GRP + k_grp) * H + h)
                q_lim = tl.minimum(8, K - k0)
                for q in tl.range(0, q_lim):
                    kq = k0 + q
                    wq_raw = tl.where(q < 2, w0, tl.where(q < 4, w1, tl.where(q < 6, w2, w3)))
                    wq = wq_raw >> ((q & 1) * 16)
                    pre = tl.load(G + kq * H + h)
                    base_abc = kq * B + b_base
                    if B_DIV:
                        av = tl.load(A + base_abc + ar16)
                        bev = tl.load(Beta + base_abc + ar16)
                        cv = tl.load(C + base_abc + ar16)
                    else:
                        av = tl.load(A + base_abc + ar16, mask=mb16, other=0.0)
                        bev = tl.load(Beta + base_abc + ar16, mask=mb16, other=0.0)
                        cv = tl.load(C + base_abc + ar16, mask=mb16, other=0.0)
                    sig = _fast_sigmoid(pre)
                    g = pre * sig
                    at = _unpack16(av)
                    bet = _unpack16(bev)
                    ct = _unpack16(cv)
                    dg = tl.zeros((HT,), dtype=tl.float32)
                    dxt = ()
                    for i in tl.static_range(16):
                        take = ((wq >> i) & 1) != 0 if B_DIV else ((((wq >> i) & 1) != 0) & ((b_base + i) < B))
                        t = tl.where(take, xx[i] * g, 0.0)
                        dh = tl.where(take, at[i] * v + bet[i], 0.0) + ct[i] * t
                        dg += dh * xx[i]
                        dxt += (dx[i] + dh * g,)
                        dw += at[i] * t
                    dx = dxt
                    tl.atomic_add(DG + kq * H + h, dg * sig * (1.0 + pre * (1.0 - sig)), sem="relaxed")

        for i in tl.static_range(16):
            if B_DIV or ((b_base + i) < B):
                tl.atomic_add(DX + (b_base + i) * H + h, dx[i], sem="relaxed")
        tl.atomic_add(DV + h, dw, sem="relaxed")

    @triton.jit
    def _swiglu_bwd_det_kernel(
        X, G, V, Seed, A, Beta, C, DX_part, DG_part, DV_part,
        B: tl.constexpr, K: tl.constexpr, H: tl.constexpr,
        HT: tl.constexpr, NK: tl.constexpr, EXACT_RNG: tl.constexpr,
    ):
        """Bitwise-deterministic backward (zero atomics).

        Writes plain stores to DG_part[bi, k, h], DX_part[ki, b, h], DV_part[ki * N_BI + bi, h],
        followed by fixed-order reduction kernels.
        """
        BT: tl.constexpr = 16
        N_BI: tl.constexpr = (B + BT - 1) // BT
        B_DIV: tl.constexpr = (B % BT == 0)

        pid = tl.program_id(0)
        bi = pid % N_BI
        rem = pid // N_BI
        ki = rem % NK
        hi = rem // NK
        h = hi * HT + tl.arange(0, HT)

        Q_GRP: tl.constexpr = 1 if EXACT_RNG else 8
        K_GRP: tl.constexpr = (K + Q_GRP - 1) // Q_GRP
        kg_per = (K_GRP + NK - 1) // NK
        kg_start = ki * kg_per
        kg_end = tl.minimum(K_GRP, kg_start + kg_per)
        if kg_start >= kg_end:
            return

        seed = tl.load(Seed)
        v = tl.load(V + h)
        dw = tl.zeros((HT,), dtype=tl.float32)

        b_base = bi * BT
        ar16 = tl.arange(0, 16)
        mb16 = (b_base + ar16) < B
        xx = ()
        dx = ()
        for i in tl.static_range(16):
            if B_DIV:
                xx += (tl.load(X + (b_base + i) * H + h),)
            else:
                xx += (tl.load(X + (b_base + i) * H + h, mask=(b_base + i) < B, other=0.0),)
            dx += (tl.zeros((HT,), dtype=tl.float32),)

        dg_bi_base = bi * K * H
        if EXACT_RNG:
            for k0 in tl.range(kg_start, kg_end):
                pre = tl.load(G + k0 * H + h)
                base_abc = k0 * B + b_base
                if B_DIV:
                    av = tl.load(A + base_abc + ar16)
                    bev = tl.load(Beta + base_abc + ar16)
                    cv = tl.load(C + base_abc + ar16)
                else:
                    av = tl.load(A + base_abc + ar16, mask=mb16, other=0.0)
                    bev = tl.load(Beta + base_abc + ar16, mask=mb16, other=0.0)
                    cv = tl.load(C + base_abc + ar16, mask=mb16, other=0.0)
                wq = tl.randint(seed, (bi * K + k0) * H + h)
                sig = _fast_sigmoid(pre)
                g = pre * sig
                at = _unpack16(av)
                bet = _unpack16(bev)
                ct = _unpack16(cv)
                dg = tl.zeros((HT,), dtype=tl.float32)
                dxt = ()
                for i in tl.static_range(16):
                    take = ((wq >> i) & 1) != 0 if B_DIV else ((((wq >> i) & 1) != 0) & ((b_base + i) < B))
                    t = tl.where(take, xx[i] * g, 0.0)
                    dh = tl.where(take, at[i] * v + bet[i], 0.0) + ct[i] * t
                    dg += dh * xx[i]
                    dxt += (dx[i] + dh * g,)
                    dw += at[i] * t
                dx = dxt
                tl.store(DG_part + dg_bi_base + k0 * H + h, dg * sig * (1.0 + pre * (1.0 - sig)))
        else:
            for k_grp in tl.range(kg_start, kg_end):
                k0 = k_grp * 8
                w0, w1, w2, w3 = tl.randint4x(seed, (bi * K_GRP + k_grp) * H + h)
                q_lim = tl.minimum(8, K - k0)
                for q in tl.range(0, q_lim):
                    kq = k0 + q
                    wq_raw = tl.where(q < 2, w0, tl.where(q < 4, w1, tl.where(q < 6, w2, w3)))
                    wq = wq_raw >> ((q & 1) * 16)
                    pre = tl.load(G + kq * H + h)
                    base_abc = kq * B + b_base
                    if B_DIV:
                        av = tl.load(A + base_abc + ar16)
                        bev = tl.load(Beta + base_abc + ar16)
                        cv = tl.load(C + base_abc + ar16)
                    else:
                        av = tl.load(A + base_abc + ar16, mask=mb16, other=0.0)
                        bev = tl.load(Beta + base_abc + ar16, mask=mb16, other=0.0)
                        cv = tl.load(C + base_abc + ar16, mask=mb16, other=0.0)
                    sig = _fast_sigmoid(pre)
                    g = pre * sig
                    at = _unpack16(av)
                    bet = _unpack16(bev)
                    ct = _unpack16(cv)
                    dg = tl.zeros((HT,), dtype=tl.float32)
                    dxt = ()
                    for i in tl.static_range(16):
                        take = ((wq >> i) & 1) != 0 if B_DIV else ((((wq >> i) & 1) != 0) & ((b_base + i) < B))
                        t = tl.where(take, xx[i] * g, 0.0)
                        dh = tl.where(take, at[i] * v + bet[i], 0.0) + ct[i] * t
                        dg += dh * xx[i]
                        dxt += (dx[i] + dh * g,)
                        dw += at[i] * t
                    dx = dxt
                    tl.store(DG_part + dg_bi_base + kq * H + h, dg * sig * (1.0 + pre * (1.0 - sig)))

        dx_base = ki * B * H
        for i in tl.static_range(16):
            if B_DIV or ((b_base + i) < B):
                tl.store(DX_part + dx_base + (b_base + i) * H + h, dx[i])

        tl.store(DV_part + (ki * N_BI + bi) * H + h, dw)

    @triton.jit
    def _sum_nk_triton_kernel(In, Out, NK: tl.constexpr, N: tl.constexpr, BLK: tl.constexpr):
        offs = tl.program_id(0) * BLK + tl.arange(0, BLK)
        m = offs < N
        acc = tl.zeros((BLK,), dtype=tl.float32)
        for i in tl.static_range(NK):
            acc += tl.load(In + i * N + offs, mask=m, other=0.0)
        tl.store(Out + offs, acc, mask=m)

    # ==========================================================================
    # 3. FusedQueryPrep Forward & Backward Kernels (Pure Triton)
    # ==========================================================================
    @triton.jit
    def _qp_fwd_q2_kernel(
        ClassEmbed, Stdev, MeanBuf, LnW, LnB, Seed,
        QOut, XHat, MaskPacked,
        K_base: tl.constexpr, K_total: tl.constexpr, D: tl.constexpr,
        noise_strength, drop_p, eps,
    ):
        """2 queries/CTA from a single `tl.randint4x`, exact 2-pass LayerNorm, 2-bit packed uint8 mask."""
        kp = tl.program_id(0)
        k0 = kp * 2
        d = tl.arange(0, D)

        sd = tl.load(Stdev + d)
        lw = tl.load(LnW + d)
        lb = tl.load(LnB + d)
        seed = tl.load(Seed)

        r0, r1, r2, r3 = tl.randint4x(seed, kp * D + d)
        TWO_PI: tl.constexpr = 6.28318530717958647692
        u0 = _u32_to_u01_open(r0)
        v0 = _u32_to_u01_open(r1)
        rad = tl.sqrt(-2.0 * tl.log(u0))
        ang = TWO_PI * v0
        n0 = rad * tl.cos(ang)
        n1 = rad * tl.sin(ang)

        thresh = (drop_p * 4294967296.0).to(tl.uint32)
        scale = 1.0 / (1.0 - drop_p)
        invD: tl.constexpr = 1.0 / D

        # Query 0
        if k0 < K_base:
            val0 = tl.load(ClassEmbed + k0 * D + d) + n0 * noise_strength * sd
        else:
            val0 = tl.load(MeanBuf + d) + n0 * sd
        mu0 = tl.sum(val0, axis=0) * invD
        diff0 = val0 - mu0
        var0 = tl.sum(diff0 * diff0, axis=0) * invD
        xh0 = diff0 * tl.rsqrt(var0 + eps)
        keep0 = r2.to(tl.uint32) >= thresh
        tl.store(QOut + k0 * D + d, tl.where(keep0, (xh0 * lw + lb) * scale, 0.0))
        tl.store(XHat + k0 * D + d, xh0)
        m_pack = keep0.to(tl.uint8)

        # Query 1
        k1 = k0 + 1
        if k1 < K_total:
            if k1 < K_base:
                val1 = tl.load(ClassEmbed + k1 * D + d) + n1 * noise_strength * sd
            else:
                val1 = tl.load(MeanBuf + d) + n1 * sd
            mu1 = tl.sum(val1, axis=0) * invD
            diff1 = val1 - mu1
            var1 = tl.sum(diff1 * diff1, axis=0) * invD
            xh1 = diff1 * tl.rsqrt(var1 + eps)
            keep1 = r3.to(tl.uint32) >= thresh
            tl.store(QOut + k1 * D + d, tl.where(keep1, (xh1 * lw + lb) * scale, 0.0))
            tl.store(XHat + k1 * D + d, xh1)
            m_pack = m_pack | (keep1.to(tl.uint8) << 1)

        tl.store(MaskPacked + kp * D + d, m_pack)

    @triton.jit
    def _qp_bwd_q2_kernel(
        DQ, XHat, MaskPacked, DWB,
        K_total: tl.constexpr, D: tl.constexpr,
        BD: tl.constexpr, NK: tl.constexpr, scale,
        USE_ATOMIC: tl.constexpr,
    ):
        pd = tl.program_id(0)
        pk = tl.program_id(1)
        d = pd * BD + tl.arange(0, BD)

        K_PAIR: tl.constexpr = (K_total + 1) // 2
        kp_per = (K_PAIR + NK - 1) // NK
        kp_start = pk * kp_per
        kp_end = tl.minimum(K_PAIR, kp_start + kp_per)
        if kp_start >= kp_end:
            return

        dw = tl.zeros((BD,), dtype=tl.float32)
        db = tl.zeros((BD,), dtype=tl.float32)

        for kp in tl.range(kp_start, kp_end):
            mp = tl.load(MaskPacked + kp * D + d)
            k0 = kp * 2
            keep0 = (mp & 1) != 0
            g0 = tl.where(keep0, tl.load(DQ + k0 * D + d), 0.0)
            dw += g0 * tl.load(XHat + k0 * D + d)
            db += g0
            k1 = k0 + 1
            if k1 < K_total:
                keep1 = (mp & 2) != 0
                g1 = tl.where(keep1, tl.load(DQ + k1 * D + d), 0.0)
                dw += g1 * tl.load(XHat + k1 * D + d)
                db += g1

        if USE_ATOMIC:
            tl.atomic_add(DWB + d, dw * scale, sem="relaxed")
            tl.atomic_add(DWB + D + d, db * scale, sem="relaxed")
        else:
            tl.store(DWB + pk * (2 * D) + d, dw * scale)
            tl.store(DWB + pk * (2 * D) + D + d, db * scale)

    @triton.jit
    def _qp_bwd_reduce_kernel(Part, OutW, OutB, NK: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
        d = tl.program_id(0) * BD + tl.arange(0, BD)
        w = tl.zeros((BD,), dtype=tl.float32)
        b = tl.zeros((BD,), dtype=tl.float32)
        for k in tl.static_range(NK):
            w += tl.load(Part + k * (2 * D) + d)
            b += tl.load(Part + k * (2 * D) + D + d)
        tl.store(OutW + d, w)
        tl.store(OutB + d, b)


# ==============================================================================
# 4. torch.library custom ops (`danbooru_head` namespace)
# ==============================================================================
def _pick_bwd_ht(H: int) -> tuple[int, int]:
    if H % 256 == 0:
        return 256, 8
    if H % 128 == 0:
        return 128, 4
    if H % 64 == 0:
        return 64, 2
    assert H % 32 == 0, f"H must be divisible by 32, got {H}"
    return 32, 1


@torch.library.custom_op("danbooru_head::swiglu_fwd", mutates_args=())
def _swiglu_fwd_op(
    x: torch.Tensor,
    g: torch.Tensor,
    v: torch.Tensor,
    seed: torch.Tensor,
    eps: float,
    exact_rng: bool,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_c = x.contiguous()
    g_c = g.contiguous()
    v_c = v.contiguous()
    s_c = seed.contiguous()
    B, H = x_c.shape
    K = g_c.shape[0]
    y = x_c.new_empty(B, K)
    mu = torch.empty_like(y)
    rs = torch.empty_like(y)

    Q = 2
    BT = BATCH_TILE
    HT = 32
    grid = (triton.cdiv(K, Q) * triton.cdiv(B, BT),)
    ls = 1 if exact_rng else 2
    _swiglu_fwd_1d_kernel[grid](
        x_c, g_c, v_c, s_c, y, mu, rs,
        B, K, H, float(eps),
        HT, BT, Q, exact_rng, ls,
        num_warps=1, num_stages=1,
    )
    return y, mu, rs


@_swiglu_fwd_op.register_fake
def _swiglu_fwd_fake(x, g, v, seed, eps, exact_rng, deterministic):
    B = x.shape[0]
    K = g.shape[0]
    return x.new_empty(B, K), x.new_empty(B, K), x.new_empty(B, K)


@torch.library.custom_op("danbooru_head::swiglu_bwd", mutates_args=())
def _swiglu_bwd_op(
    x: torch.Tensor,
    g: torch.Tensor,
    v: torch.Tensor,
    seed: torch.Tensor,
    y: torch.Tensor,
    mu: torch.Tensor,
    rs: torch.Tensor,
    dy: torch.Tensor,
    exact_rng: bool,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_c = x.contiguous()
    g_c = g.contiguous()
    v_c = v.contiguous()
    s_c = seed.contiguous()
    dy_c = dy.contiguous()
    B, H = x_c.shape
    K = g_c.shape[0]

    Q_GRP = 1 if exact_rng else 8
    K_GRP = triton.cdiv(K, Q_GRP)
    NK = min(5, K_GRP) if K_GRP > 0 else 1
    HT, nw = _pick_bwd_ht(H)

    A_t = x_c.new_empty(K, B)
    B_t = x_c.new_empty(K, B)
    C_t = x_c.new_empty(K, B)
    dx = x_c.new_empty(B, H)
    dg = torch.empty_like(g_c)
    dv = x_c.new_empty(H)

    ZBLK = 2048
    n_abc = triton.cdiv(B, 32) * triton.cdiv(K, 32)
    n_dg = triton.cdiv(K * H, ZBLK)
    n_dx = triton.cdiv(B * H, ZBLK)

    if not deterministic:
        prep_grid = (n_abc + n_dg + n_dx + 1,)
        _swiglu_bwd_prep_kernel[prep_grid](
            y, mu, rs, dy_c, A_t, B_t, C_t, dg, dx, dv,
            B, K, H, True, ZBLK, n_abc, n_dg, n_dx,
            num_warps=8,
        )
        N_BI = triton.cdiv(B, BATCH_TILE)
        bwd_grid = ((H // HT) * NK * N_BI,)
        _swiglu_bwd_atomic_kernel[bwd_grid](
            x_c, g_c, v_c, s_c, A_t, B_t, C_t, dx, dg, dv,
            B, K, H, HT, NK, exact_rng,
            num_warps=nw, num_stages=1,
        )
    else:
        _swiglu_bwd_prep_kernel[(n_abc,)](
            y, mu, rs, dy_c, A_t, B_t, C_t, dg, dx, dv,
            B, K, H, False, ZBLK, n_abc, 0, 0,
            num_warps=4,
        )
        N_BI = triton.cdiv(B, BATCH_TILE)
        kg_per = triton.cdiv(K_GRP, NK)
        nk_eff = triton.cdiv(K_GRP, kg_per)
        dx_part = x_c.new_empty(nk_eff, B, H)
        dg_part = x_c.new_empty(N_BI, K, H)
        dv_part = x_c.new_empty(nk_eff * N_BI, H)
        bwd_grid = ((H // HT) * nk_eff * N_BI,)
        _swiglu_bwd_det_kernel[bwd_grid](
            x_c, g_c, v_c, s_c, A_t, B_t, C_t, dx_part, dg_part, dv_part,
            B, K, H, HT, NK, exact_rng,
            num_warps=nw, num_stages=1,
        )
        if nk_eff == 1:
            dx = dx_part[0]
        else:
            _sum_nk_triton_kernel[(triton.cdiv(B * H, 1024),)](dx_part, dx, nk_eff, B * H, 1024, num_warps=4)
        if N_BI == 1:
            dg = dg_part[0]
        else:
            _sum_nk_triton_kernel[(triton.cdiv(K * H, 1024),)](dg_part, dg, N_BI, K * H, 1024, num_warps=4)
        if nk_eff * N_BI == 1:
            dv = dv_part[0]
        else:
            _sum_nk_triton_kernel[(triton.cdiv(H, 256),)](dv_part, dv, nk_eff * N_BI, H, 256, num_warps=4)
    return dx, dg, dv


@_swiglu_bwd_op.register_fake
def _swiglu_bwd_fake(x, g, v, seed, y, mu, rs, dy, exact_rng, deterministic):
    return torch.empty_like(x), torch.empty_like(g), torch.empty_like(v)


def _swiglu_setup_context(ctx, inputs, output):
    x, g, v, seed, eps, exact_rng, deterministic = inputs
    y, mu, rs = output
    ctx.save_for_backward(x, g, v, seed, y, mu, rs)
    ctx.exact_rng = exact_rng
    ctx.deterministic = deterministic


def _swiglu_autograd_bwd(ctx, dy, dmu, drs):
    x, g, v, seed, y, mu, rs = ctx.saved_tensors
    dx, dg, dv = _swiglu_bwd_op(x, g, v, seed, y, mu, rs, dy, ctx.exact_rng, ctx.deterministic)
    return dx, dg, dv, None, None, None, None


_swiglu_fwd_op.register_autograd(_swiglu_autograd_bwd, setup_context=_swiglu_setup_context)


@torch.library.custom_op("danbooru_head::query_prep_fwd", mutates_args=())
def _query_prep_fwd_op(
    class_embed: torch.Tensor,
    stdev: torch.Tensor,
    mean_buf: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    seed: torch.Tensor,
    num_random: int,
    noise_strength: float,
    drop_p: float,
    eps: float,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ce = class_embed.contiguous()
    sd = stdev.contiguous()
    mn = mean_buf.contiguous()
    lw = ln_w.contiguous()
    lb = ln_b.contiguous()
    s_c = seed.contiguous()
    K_base, D = ce.shape
    K_total = K_base + num_random
    K_pair = triton.cdiv(K_total, 2)
    q_out = ce.new_empty(K_total, D)
    xhat = ce.new_empty(K_total, D)
    mask_p = ce.new_empty((K_pair, D), dtype=torch.uint8)
    _qp_fwd_q2_kernel[(K_pair,)](
        ce, sd, mn, lw, lb, s_c, q_out, xhat, mask_p,
        K_base, K_total, D, float(noise_strength), float(drop_p), float(eps),
        num_warps=8,
    )
    return q_out, xhat, mask_p


@_query_prep_fwd_op.register_fake
def _query_prep_fwd_fake(
    class_embed, stdev, mean_buf, ln_w, ln_b, seed, num_random, noise_strength, drop_p, eps, deterministic
):
    K_base, D = class_embed.shape
    K_total = K_base + num_random
    K_pair = (K_total + 1) // 2
    return (
        class_embed.new_empty(K_total, D),
        class_embed.new_empty(K_total, D),
        class_embed.new_empty((K_pair, D), dtype=torch.uint8),
    )


@torch.library.custom_op("danbooru_head::query_prep_bwd", mutates_args=())
def _query_prep_bwd_op(
    dq: torch.Tensor,
    xhat: torch.Tensor,
    mask_p: torch.Tensor,
    drop_p: float,
    deterministic: bool,
) -> torch.Tensor:
    dq_c = dq.contiguous()
    K_total, D = dq_c.shape
    scale = 1.0 / (1.0 - float(drop_p))
    BD = 32
    NK = min(16, triton.cdiv(K_total, 2))
    if not deterministic:
        dwb = dq_c.new_zeros(2, D)
        _qp_bwd_q2_kernel[(D // BD, NK)](
            dq_c, xhat, mask_p, dwb,
            K_total, D, BD, NK, scale, True,
            num_warps=1,
        )
        return dwb
    else:
        part = dq_c.new_empty(NK, 2, D)
        _qp_bwd_q2_kernel[(D // BD, NK)](
            dq_c, xhat, mask_p, part,
            K_total, D, BD, NK, scale, False,
            num_warps=1,
        )
        dwb = dq_c.new_empty(2, D)
        _qp_bwd_reduce_kernel[(D // 128,)](part, dwb[0], dwb[1], NK, D, 128, num_warps=4)
        return dwb


@_query_prep_bwd_op.register_fake
def _query_prep_bwd_fake(dq, xhat, mask_p, drop_p, deterministic):
    D = dq.shape[1]
    return dq.new_empty(2, D)


def _qp_setup_context(ctx, inputs, output):
    class_embed, stdev, mean_buf, ln_w, ln_b, seed, num_random, noise_strength, drop_p, eps, deterministic = inputs
    q_out, xhat, mask_p = output
    ctx.save_for_backward(xhat, mask_p)
    ctx.drop_p = drop_p
    ctx.deterministic = deterministic


def _qp_autograd_bwd(ctx, dq, dxhat, dmask):
    xhat, mask_p = ctx.saved_tensors
    dwb = _query_prep_bwd_op(dq, xhat, mask_p, ctx.drop_p, ctx.deterministic)
    return None, None, None, dwb[0], dwb[1], None, None, None, None, None, None


_query_prep_fwd_op.register_autograd(_qp_autograd_bwd, setup_context=_qp_setup_context)


# ==============================================================================
# 5. Public entry points
# ==============================================================================
class FusedCrossSwiGLU:
    @staticmethod
    def logits(
        f: nn.Module,
        x: torch.Tensor,
        q: torch.Tensor,
        *,
        exact_rng: bool = False,
        deterministic: bool = False,
    ) -> torch.Tensor:
        xp, g = f.fc1_x(x), f.fc1_q(q)
        # Keep the seed on the device so backward can reproduce the mask without a CPU sync.
        pair = torch.randint(0, 2147483647, (2, 1), device=x.device, dtype=torch.int64)
        seed = (pair[0] << 32) | pair[1]

        # Fold the LayerNorm affine transform into the scalar projection.
        w = f.fc2.weight.view(-1)
        v = f.norm.weight * w
        c = (f.norm.bias * w).sum() + f.fc2.bias[0]
        # Normalized rows have mean zero. Centering v simplifies backward.
        y, _, _ = _swiglu_fwd_op(xp, g, v - v.mean(), seed, f.norm.eps, exact_rng, deterministic)
        return y + c


class FusedQueryPrep:
    @staticmethod
    def prepare(
        head: nn.Module,
        device: torch.device,
        *,
        deterministic: bool = False,
    ) -> torch.Tensor:
        pair = torch.randint(0, 2147483647, (2, 1), device=device, dtype=torch.int64)
        q_seed = (pair[0] << 32) | pair[1]
        q_all, _, _ = _query_prep_fwd_op(
            head.class_embed,
            head.class_embed_stdev,
            head.class_embed_mean,
            head.embed_norm.weight,
            head.embed_norm.bias,
            q_seed,
            head.num_random_query,
            head.query_noise_strength,
            head.embed_drop.p,
            head.embed_norm.eps,
            deterministic,
        )
        return q_all
