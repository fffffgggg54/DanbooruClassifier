from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import hashlib
import tempfile
import os
import torch
import torch.utils.data
import torchvision
import pandas as pd
import time
import shutil
import numpy as np
import torchvision.transforms as transforms

from PIL import Image, ImageOps, ImageDraw
import PIL
import requests
from io import BytesIO
import io
import time
import random
import bz2
import pickle
import _pickle as cPickle
import json
import gzip

from copy import deepcopy
import gc

import multiprocessing

import tarfile
import sys



from PIL import PngImagePlugin
LARGE_ENOUGH_NUMBER = 100
PngImagePlugin.MAX_TEXT_CHUNK = LARGE_ENOUGH_NUMBER * (1024**2)

Image.MAX_IMAGE_PIXELS = None
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True


def create_dir(dir):
    if not os.path.exists(dir):
        os.makedirs(dir)
        print("Created Directory : ", dir)
    return dir

class FileReader:
    def __init__(self, rootPath):
        self.rootPath = rootPath
    def read_file(self, file_path):
        with open(rootPath + file_path, 'rb') as f:
            return f.read()

class TarReader:
    def __init__(self, tar_path):
        self.tar_path = tar_path
        self._index = {}
        self._tar_file = None
        self._index_path = self.tar_path + '.tarindex.json.gz'
        
        self._load_or_build_index()
    
    def _load_or_build_index(self):
        if os.path.exists(self._index_path):
            with gzip.open(self._index_path, 'rt', encoding='utf-8') as f:
                self._index = json.load(f)
        
        else:
            print(f"Building index for {self.tar_path}. This may take a while...")
            start_time = time.time()
            index_data = {}
            
            with tarfile.open(self.tar_path, 'r:') as tar_file:
                for member in tar_file.getmembers():
                    index_data[member.name] = (member.offset_data, member.size)
            
            with gzip.open(self._index_path, 'wt', encoding='utf-8', compresslevel=6) as f:
                json.dump(index_data, f)

            self._index = index_data
            end_time = time.time()
            print(f"Index built for {len(self._index)} files in {end_time - start_time:.2f} seconds.")

    def read_file(self, file_path):
        member_data = self._index.get(file_path)
        
        if not member_data:
            print(f"Warning: File '{file_path}' not found in the archive index.")
            return None

        offset, size = member_data
        
        # We must reconstruct a minimal TarInfo object for extractfile()
        member_info = tarfile.TarInfo(name=file_path)
        member_info.offset_data = offset
        member_info.size = size

        if self._tar_file is None:
            self._tar_file = tarfile.open(self.tar_path, 'r:')
            
        extracted_file = self._tar_file.extractfile(member_info)
        
        if extracted_file:
            content = extracted_file.read()
            extracted_file.close()
            return content
        return None

def TarReaderWorkerProcess(workQueue, tar_data, index):
    while(1):
        (file_path, returnConnection) = workQueue.get()
        member_info = index.get(file_path)
        result = None
        if not member_info:
            print(f"Warning: File '{file_path}' not found in the archive index.")
            result = None
        else:
            start_offset = member_info.offset_data
            file_size = member_info.size
            end_offset = start_offset + file_size
            result = deepcopy(tar_data[start_offset:end_offset])
        returnConnection.send(result)
        returnConnection.close()


def build_tar_index(tar_path, tar_data):
    
    index_path = tar_path + '.TARINFO.pkl.bz2'
    if os.path.exists(index_path):
        gc.disable()
        cached_index = bz2.BZ2File(index_path, 'rb')
        index = cPickle.load(cached_index)
        gc.enable()
        cached_index.close()
    else:
        print(f"Building index for {tar_path}. This may take a while...")
        start_time = time.time()
        index = {}
        with tarfile.open(fileobj=BytesIO(tar_data), mode='r:') as tar_obj:
            for member in tar_obj.getmembers():
                if member.isfile():
                    index[member.name] = member

        with bz2.BZ2File(index_path, 'w') as cached_index: cPickle.dump(index, cached_index)

        end_time = time.time()
        print(f"Index built for {len(index)} files in {end_time - start_time:.2f} seconds.")
    return index

class TarReaderWithServer:
    def __init__(self, tar_path, worker_count):
        self.tar_path = tar_path

        tar_data = None
        index = None
        
        print(f"Loading '{os.path.basename(self.tar_path)}' into memory...")
        start_time = time.time()
        with open(self.tar_path, 'rb') as f:
            tar_data = f.read()
        end_time = time.time()
        print(f"Loaded {len(tar_data) / (1024*1024):.2f} MB in {end_time - start_time:.2f} seconds.")

        index = build_tar_index(self.tar_path, tar_data)


        self.serverWorkerCount = worker_count
        self.serverProcessPool = []
        self.workQueue = multiprocessing.Queue()

        for nthWorkerProcess in range(self.serverWorkerCount):
            currProcess = multiprocessing.Process(target=TarReaderWorkerProcess,
                args=(self.workQueue,
                    deepcopy(tar_data),
                    deepcopy(index),),
                daemon = True)
            currProcess.start()
            self.serverProcessPool.append(currProcess)

        del tar_data
        tar_data = None
        del index
        index = None

    def read_file(self, file_path):
        recvConn, sendConn = multiprocessing.Pipe()

        self.workQueue.put((file_path, sendConn))

        result = recvConn.recv()
        return result

class CocoDataset(torchvision.datasets.coco.CocoDetection):
    def __init__(
        self,
        root,
        annFile,
    ):
        super().__init__(
            root, 
            annFile, 
            transform=None,
            target_transform=None,
            transforms=None
        )
        # plaintext names of each class
        self.classes = [x['name'] for x in self.coco.cats.values()]
        # lookup for coco category id to index of class
        self.id_to_idx = {x : idx for idx, x in enumerate(list(self.coco.cats.keys()))}
        self.transform = None
        
        
    def __getitem__(self, index):

        if not isinstance(index, int):
            raise ValueError(f"Index must be of type integer, got {type(index)} instead.")

        id = self.ids[index]
        image = self._load_image(id)
        target = self._load_target(id)
        
        # onehot vector
        new_target = torch.zeros(80, dtype=torch.long)
        indices = [self.id_to_idx[instance['category_id']] for instance in target]
        for idx in indices:
            new_target[idx] +=1
        target = (new_target > 0).to(torch.long)

        if self.transform is not None:
            image_out = self.transform(image)

        image.close()
        return image_out, target

class DanbooruDataset(torch.utils.data.Dataset):


    def __init__(self, imageRoot, postList, tagList, transform=None, cacheRoot = None):

        #PIL.ImageFile.LOAD_TRUNCATED_IMAGES = True
        #self.classes = deepcopy({classIndex : className for classIndex, className in enumerate(deepcopy(tagList))}) #property of dataset?
        self.postList = deepcopy(postList)    #dataframe with string type, not object
        #self.imageRoot = deepcopy(imageRoot)  #string
        #self.tagList = tagList
        self.tagList = pd.Series(deepcopy(tagList), dtype=pd.StringDtype())
        self.transform = transform  #transform, callable?
        self.cacheRoot = deepcopy(cacheRoot)  #string

    def __len__(self):
        return deepcopy(len(self.postList))
    
    # TODO profile and optimize
    #@profile
    def __getitem__(self, index):
    

        if torch.is_tensor(deepcopy(index)):
            index = deepcopy(index.item())
        
        #startTime = time.time()
        postData = deepcopy(self.postList.iloc[index])
        #postData.tag_string = postData.tag_string.split()
        
        postID = int(deepcopy(postData.loc["id"]))
        image = torch.Tensor()
        postTags = torch.Tensor()
        
        
        
        try:
            assert deepcopy(self.cacheRoot) is not None
            cacheDir = create_dir(deepcopy(self.cacheRoot) + str(postID % 1000).zfill(4))
            cachePath = cacheDir + "/" + str(postID) + ".pkl.bz2"
            cachedSample = bz2.BZ2File(cachePath, 'rb')
            image, postTags,_ = cPickle.load(cachedSample)
            cachedSample.close()
            #print(f"got pickle from {cachePath}")
        except:
        
            postTagList = set(deepcopy(postData.loc["tag_string"]).split()).intersection(set(deepcopy(self.tagList.to_list())))

            # one-hot encode the tags of a given post
            # TODO find better way to find matching tags
            postTags = []
            for key in list(deepcopy(self.tagList.to_list())):
                match = False
                for tag in postTagList:
                    if tag == key:
                        match = True
                
                postTags.append(int(match))
        
            
            #metaTime = time.time() - startTime
            #startTime = time.time()
            imagePath = str(postID % 1000).zfill(4) + "/" + str(postID) + "." + deepcopy(postData.loc["file_ext"])
            #cachedImagePath = cacheRoot + imagePath
            imagePath = deepcopy(self.imageRoot) + imagePath
            
            try: 
                #path = cachedImagePath
                path = imagePath
                image = Image.open(path)    #check if file exists
                image.load()    # check if file valid
            except:     #if file doesn't exist or isn't valid, download it and save/overwrite
                imageURL = deepcopy(postData.loc["file_url"])
                #print("Getting image from " + imageURL)
                response = requests.get(imageURL)
                image = Image.open(BytesIO(response.content))
                myFile = open(path, "wb")
                myFile.write(response.content)
                myFile.close()
            
                #print("Image saved to " + path)
            # TODO implement switchable cache use
            '''
            except FileNotFoundError:
                
                try:
                    create_dir(cacheRoot + str(postID % 1000).zfill(4))
                    #print(f"copy {imagePath} to {cachedImagePath}")
                    image = Image.open(shutil.copy2(imagePath, cachedImagePath))
                    image = image.convert("RGB")
           
                except:
                    imageURL = postData.loc["file_url"]
                    print("Getting image from " + imageURL)
                    response = requests.get(imageURL)
                    image = ImageOps.pad(Image.open(BytesIO(response.content)), (512, 512))
                    image = image.convert("RGB")
                    image.save(path)
                    print("Image saved to " + path)
            '''
            #image = ImageOps.exif_transpose(image)
            #imageLoadTime = time.time() - startTime
            #startTime = time.time()
            #process our image
            
            image = image.convert("RGBA")
            
            color = (255,255,255)
            
            background = Image.new('RGB', image.size, color)
            background.paste(image, mask=image.split()[3])
            image = background
            
            
            #image = transforms.functional.pil_to_tensor(image).squeeze()
            
            image = transforms.functional.resize(image, (224,224))
            image = transforms.functional.pil_to_tensor(image)
            
            postTags = torch.Tensor(postTags)
            

            
            if(self.cacheRoot is not None):
                cacheDir = create_dir(deepcopy(self.cacheRoot) + str(postID % 1000).zfill(4))
                cachePath = cacheDir + "/" + str(postID) + ".pkl.bz2"
                with bz2.BZ2File(cachePath, 'w') as cachedSample: cPickle.dump((image, postTags, postID), cachedSample)
        
        image = transforms.functional.to_pil_image(image)
        
        if self.transform: image = self.transform(image)

        
        del postData
        
        # if(torch.utils.data.get_worker_info().id == 1):objgraph.show_growth() 
            
            
        return image, postTags
        
        

def DFServerWorkerProcess(workQueue, myDF, tagList, imageRoot, imageCacheRoot, tagCacheRoot):
    locator = myDF.loc
    while(1):
        (index, returnConnection) = workQueue.get()
        returnConnection.send((locator[index].copy(deep=True), tagList, imageRoot, imageCacheRoot, tagCacheRoot))
        returnConnection.close()

class DanbooruDatasetWithServer(torch.utils.data.Dataset):


    def __init__(self, postData, tagData, imageRoot, cacheRoot, size, serverWorkerCount, transform=None):

        #PIL.ImageFile.LOAD_TRUNCATED_IMAGES = True
        #self.classes = {classIndex : className for classIndex, className in enumerate(tagList)} #property of dataset?
        self.postListLength = len(postData)
        #self.imageRoot = imageRoot  #string
        #self.tagList = tagList
        #self.tagList = pd.Series(tagList, dtype=pd.StringDtype())
        self.transform = transform  #transform, callable?
        #self.cacheRoot = cacheRoot  #string
        self.size = size
        self.num_tags = len(tagData)
        self.serverWorkerCount = serverWorkerCount
        self.serverProcessPool = []
        self.workQueue = multiprocessing.Queue()
        if cacheRoot is not None:
            imageCacheRoot = cacheRoot + 'images/' + str(size) + '/'
            #imageCacheRoot = cacheRoot + str(size) + '/'
            tagCacheRoot = cacheRoot + 'tags/' + str(self.num_tags) + '/'
        for nthWorkerProcess in range(self.serverWorkerCount):
            currProcess = multiprocessing.Process(target=DFServerWorkerProcess,
                args=(self.workQueue,
                    postData.copy(deep=True),
                    pd.Series(tagData.name.copy(deep=True), dtype=pd.StringDtype()),
                    imageRoot,
                    imageCacheRoot,
                    tagCacheRoot,),
                daemon = True)
            currProcess.start()
            self.serverProcessPool.append(currProcess)

    def __len__(self):
        return self.postListLength

    # TODO profile and optimize
    def __getitem__(self, index):
        if torch.is_tensor(index):
            index = index.item()

        #startTime = time.time()
        #postData = self.postList.iloc[index].copy()
        #postData.tag_string = postData.tag_string.split()

        recvConn, sendConn = multiprocessing.Pipe()

        self.workQueue.put((index, sendConn))

        (postData, tagList, imageRoot, imageCacheRoot, tagCacheRoot) = recvConn.recv()

        postID = int(postData.loc["id"])
        image = torch.Tensor()
        postTags = torch.Tensor()
        bruh = False

        try:
            tagCacheDir = create_dir(tagCacheRoot + str(postID % 1000).zfill(4))
            tagCachePath = tagCacheDir + "/" + str(postID) + ".pkl.bz2"
            with bz2.BZ2File(tagCachePath, 'rb') as cachedTags:
                postTags = cPickle.load(cachedTags)

            #print(f"got pickle from {cachePath}")
            '''
            if len(postTags) != len(tagList):
                postTagList = set(postData.loc["tag_string"].split()).intersection(set(tagList.to_list()))

                # one-hot encode the tags of a given post
                # TODO find better way to find matching tags
                postTags = []
                for key in list(tagList.to_list()):
                    match = False
                    for tag in postTagList:
                        if tag == key:
                            match = True

                    postTags.append(int(match))
                postTags = torch.Tensor(postTags)
            '''
        
        except Exception as e:
            #print(e)
            #print("cached file not found")
            postTagList = set(postData.loc["tag_string"].split()).intersection(set(tagList.to_list()))

            # one-hot encode the tags of a given post
            # TODO find better way to find matching tags
            postTags = []
            for key in list(tagList.to_list()):
                match = False
                for tag in postTagList:
                    if tag == key:
                        match = True

                postTags.append(int(match))
            
            postTags = torch.Tensor(postTags)
            
            if(tagCacheRoot is not None):    
                tagCacheDir = create_dir(tagCacheRoot + str(postID % 1000).zfill(4))
                tagCachePath = tagCacheDir + "/" + str(postID) + ".pkl.bz2"
                with bz2.BZ2File(tagCachePath, 'w') as cachedSample: cPickle.dump(postTags, cachedSample)
        
        
        try:
            imageCacheDir = create_dir(imageCacheRoot + str(postID % 1000).zfill(4))
            imageCachePath = imageCacheDir + "/" + str(postID) + ".jpeg"
            
            image = Image.open(imageCachePath)    #check if file exists
            image.load()
            
        except Exception as e:
            #metaTime = time.time() - startTime
            #startTime = time.time()
            imagePath = str(postID % 1000).zfill(4) + "/" + str(postID) + "." + postData.loc["file_ext"]
            #cachedImagePath = cacheRoot + imagePath
            imagePath = imageRoot + imagePath

            try: 
                #path = cachedImagePath
                path = imagePath
                '''
                # TODO mess with gpu decoding, needs rewrite for how stuff is handled later on
                if postData.loc["file_ext"] == 'jpg' and torch.cuda.is_available():
                    image = torchvision.io.read_file(path)
                    image = torchvision.io.decode_jpeg(image, device='cuda:0')
                    image = torchvision.transforms.functional.to_pil_image(image)
                else:
                '''
                image = Image.open(path)    #check if file exists
                image.load()    # check if file valid
            except:     #if file doesn't exist or isn't valid, download it and save/overwrite
                imageURL = postData.loc["file_url"]
                #print("Getting image from " + imageURL)
                response = requests.get(imageURL)
                image = Image.open(BytesIO(response.content))
                myFile = open(path, "wb")
                myFile.write(response.content)
                myFile.close()

                #print("Image saved to " + path)
            # TODO implement switchable cache use
            '''
            old caching and crawling
            except FileNotFoundError:
                
                try:
                    create_dir(cacheRoot + str(postID % 1000).zfill(4))
                    #print(f"copy {imagePath} to {cachedImagePath}")
                    image = Image.open(shutil.copy2(imagePath, cachedImagePath))
                    image = image.convert("RGB")
           
                except:
                    imageURL = postData.loc["file_url"]
                    print("Getting image from " + imageURL)
                    response = requests.get(imageURL)
                    image = ImageOps.pad(Image.open(BytesIO(response.content)), (512, 512))
                    image = image.convert("RGB")
                    image.save(path)
                    print("Image saved to " + path)
            '''
            #image = ImageOps.exif_transpose(image)
            #imageLoadTime = time.time() - startTime
            #startTime = time.time()
            #process our image
            image = transforms.functional.resize(image, (self.size, self.size))
            image = image.convert("RGBA")

            color = (255,255,255)

            background = Image.new('RGB', image.size, color)
            background.paste(image, mask=image.split()[3])
            image = background


            #image = transforms.functional.pil_to_tensor(image).squeeze()
            
            if(imageCacheRoot is not None):
                imageCacheDir = create_dir(imageCacheRoot + str(postID % 1000).zfill(4))
                imageCachePath = imageCacheDir + "/" + str(postID) + ".jpeg"
                image.save(imageCachePath, format='jpeg', quality=75, optimize=True)
                #with bz2.BZ2File(imageCachePath, 'w') as cachedSample: cPickle.dump((image, postTags, postID), cachedSample)


        if self.transform: image = self.transform(image)


        del postData
        # if(torch.utils.data.get_worker_info().id == 1):objgraph.show_growth() 


        return image, postTags


class DanbooruDatasetWithServerAndReader(torch.utils.data.Dataset):


    def __init__(self, postData, tagData, imageReader, tagReader, size, serverWorkerCount, transform=None):
        super().__init__()
        self.imageReader = imageReader
        self.tagReader = tagReader
        self.postListLength = len(postData)
        self.transform = transform  #transform, callable?
        self.size = size
        self.num_tags = len(tagData)
        self.serverWorkerCount = serverWorkerCount
        self.serverProcessPool = []
        self.workQueue = multiprocessing.Queue()
        for nthWorkerProcess in range(self.serverWorkerCount):
            currProcess = multiprocessing.Process(target=DFServerWorkerProcess,
                args=(self.workQueue,
                    postData.copy(deep=True),
                    pd.Series(tagData.name.copy(deep=True), dtype=pd.StringDtype()),
                    None,
                    None,
                    None,),
                daemon = True)
            currProcess.start()
            self.serverProcessPool.append(currProcess)

    def __len__(self):
        return self.postListLength

    # TODO profile and optimize
    def __getitem__(self, index):
        if torch.is_tensor(index):
            index = index.item()

        recvConn, sendConn = multiprocessing.Pipe()

        self.workQueue.put((index, sendConn))

        (postData, tagList, imageRoot, imageCacheRoot, tagCacheRoot) = recvConn.recv()

        postID = int(postData.loc["id"])
        image = torch.Tensor()
        postTags = torch.Tensor()

        try:
            tag_path = "tags/" + str(self.num_tags) + '/' + str(postID % 1000).zfill(4) + "/" + str(postID) + ".pkl.bz2"
            tag_bytes = self.tagReader.read_file(tag_path)
            with bz2.BZ2File(BytesIO(tag_bytes), 'rb') as cachedTags:
                postTags = cPickle.load(cachedTags)
        
        except Exception as e:
            print(e)
            print("cached file not found, running tag encode")
            postTagList = set(postData.loc["tag_string"].split()).intersection(set(tagList.to_list()))

            # one-hot encode the tags of a given post
            # TODO find better way to find matching tags
            postTags = []
            for key in list(tagList.to_list()):
                match = False
                for tag in postTagList:
                    if tag == key:
                        match = True

                postTags.append(int(match))
            
            postTags = torch.Tensor(postTags)

        try:
            imagePath = str(self.size) + '/' + str(postID % 1000).zfill(4) + "/" + str(postID) + ".jpeg"
            image_bytes = self.imageReader.read_file(imagePath)           
            image = Image.open(BytesIO(image_bytes))    #check if file exists
            image.load()

        except Exception as e:
            print(e)
            print(postData)
            imageURL = postData.loc["file_url"]
            print("Getting image from " + imageURL)
            sys.stdout.flush()
            response = requests.get(imageURL)
            image = Image.open(BytesIO(response.content))
            image = transforms.functional.resize(image, (self.size, self.size))
            image = image.convert("RGBA")

            color = (255,255,255)

            background = Image.new('RGB', image.size, color)
            background.paste(image, mask=image.split()[3])
            image = background

        if self.transform: image = self.transform(image)

        del postData

        return image, postTags


# Codex + 6.3 Astra

@contextmanager
def _atomic_write(path):
    """Write to a temporary file so another worker can't read a half-written image or pickle."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            yield tmp
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


class _MappedArrays:
    """Reopen each .npy file when a worker unpickles the dataset."""

    # [PyTorch / NumPy] With spawn, pickling a memmap would copy its contents
    # to each worker. We can save just the path because we map whole files.
    def __getstate__(self):
        state = vars(self).copy()
        paths = {k: v.filename for k, v in state.items() if isinstance(v, np.memmap)}
        for key in paths:
            del state[key]
        state.pop("_slots", None)
        return state, paths

    def __setstate__(self, data):
        state, paths = data
        vars(self).update(state)
        for key, path in paths.items():
            setattr(self, key, np.load(path, mmap_mode="r", allow_pickle=False))


def _tag_source(posts):
    # Hash the IDs and tag strings in post ID order so shuffling the DataFrame
    # doesn't make the tag cache look out of date.
    ids = posts.id.to_numpy(dtype=np.int64)
    lines = posts.tag_string.to_numpy()
    order = np.argsort(ids)
    digest = hashlib.sha256(ids[order].astype("<i8", copy=False))
    # Separate posts with a zero byte so moving a tag between posts changes the hash.
    for start in range(0, len(ids), 8192):
        block = lines[order[start:start + 8192]]
        digest.update(("\0".join(block) + "\0").encode())
    return {"count": len(ids), "sha256": digest.hexdigest()}


def _check_tag_source(posts, names, source, lookup):
    """Check the cached labels against the posts supplied to the dataset."""
    if posts is None:
        return  # postData=None skips the comparison with the original tag strings.
    if "tag_string" not in posts:
        raise ValueError("Tag validation requires tag_string. Use postData=None for cache-only reads.")
    if len(posts) == source["count"]:
        if _tag_source(posts) != source:
            raise ValueError("Post tags changed. Rebuild the tag cache.")
        return
    # A subset can't match the hash of the full table, so rebuild its labels
    # a few rows at a time and compare them with the cached ones.
    columns = {name: i for i, name in enumerate(names)}
    for start in range(0, len(posts), 1024):
        rows = posts.iloc[start:start + 1024]
        labels = lookup(rows.id.to_numpy(dtype=np.int64))
        expected = np.zeros((len(rows), len(names)), dtype=np.uint8)
        for i, line in enumerate(rows.tag_string):
            expected[i, [columns[t] for t in line.split() if t in columns]] = 1
        if labels is None or not np.array_equal(expected, labels.numpy()):
            raise ValueError("Post tags differ from the cache. Rebuild the tag cache.")


@lru_cache(maxsize=1024)
def _blend_lut(offset, mag):
    # [Pillow / torchvision] Blend all 256 input values once per (offset, magnitude)
    # so the lookup table rounds each byte the same way as ImageEnhance.
    base = Image.new("L", (256, 1), offset)
    ramp = Image.frombytes("L", (256, 1), bytes(range(256)))
    return list(Image.blend(base, ramp, 1.0 + mag).getdata()) * 3


class _FastAugment:
    def __init__(self, op, size=224):
        # [torchvision] RandAugment uses two private helpers, _augmentation_space
        # to list the operations in sampling order and _apply_op to run one.
        from torchvision.transforms.autoaugment import _apply_op

        self.apply = _apply_op
        self.op = op
        # RandAugment uses a scalar tensor for operations with no magnitude.
        self.ops = [
            (name, float(mags[op.magnitude].item()) if mags.ndim else 0.0, signed)
            for name, (mags, signed) in op._augmentation_space(
                op.num_magnitude_bins, (size, size)
            ).items()
        ]

    def __call__(self, im):
        op = self.op
        # [torchvision] For signed operations RandAugment.forward draws a sign
        # even at magnitude zero. Skip that draw and later augmentations change.
        for _ in range(op.num_ops):
            name, mag, signed = self.ops[int(torch.randint(len(self.ops), (1,)).item())]
            if signed and torch.randint(2, (1,)).item():
                mag = -mag
            if name == "Identity" or (name == "Posterize" and int(mag) == 8):
                continue
            if name in ("Brightness", "Contrast"):
                if mag == 0:
                    continue
                mean = 0
                if name == "Contrast":
                    # [Pillow] ImageEnhance blends against black for brightness
                    # and the rounded mean gray value for contrast.
                    h = im.convert("L").histogram()
                    mean = int(sum(i * n for i, n in enumerate(h)) / (im.width * im.height) + 0.5)
                im = im.point(_blend_lut(mean, mag))
            elif name in ("TranslateX", "TranslateY"):
                # [torchvision / Pillow] _apply_op truncates the shift to whole pixels.
                # Moving the crop the other way gives the same shift with black padding.
                dx, dy = (-int(mag), 0) if name == "TranslateX" else (0, -int(mag))
                im = im.crop((dx, dy, im.width + dx, im.height + dy))
            else:
                im = self.apply(im, name, mag, interpolation=op.interpolation, fill=op.fill)
        return im


def build_packed_tags(posts, tags, path, block_size=8192):
    """Store one bit per tag in a table indexed by post ID."""
    path = os.fspath(path)
    if block_size < 1 or not len(posts):
        raise ValueError("Expected a positive block size and nonempty posts")
    if os.path.exists(path):
        raise FileExistsError(path)
    # The order in tagData determines which model output each bit represents.
    names = tags.name.tolist()
    lookup = {name: i for i, name in enumerate(names)}
    if (not names or len(lookup) != len(names) or not pd.api.types.is_integer_dtype(posts.id)
            or posts.id.isna().any() or posts.id.min() < 0 or not posts.id.is_unique):
        raise ValueError("Expected unique names and unique nonnegative integer post IDs")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = path + ".partial." + str(os.getpid())
    # Use the post ID as the row number and leave gaps in the ID range all zero.
    # The first byte marks a post as present even if none of its tags match.
    # Each remaining byte holds up to eight tags.
    table = np.lib.format.open_memmap(
        tmp, mode="w+", dtype=np.uint8, shape=(int(posts.id.max()) + 1, 1 + (len(names) + 7) // 8)
    )
    try:
        for start in range(0, len(posts), block_size):
            part = posts.iloc[start : start + block_size]
            ids = part.id.to_numpy(dtype=np.int64)
            # Keep the larger, one-byte-per-tag array in RAM for just this block.
            flags = np.zeros((len(part), len(names)), dtype=np.uint8)
            for i, line in enumerate(part.tag_string):
                flags[i, [lookup[tag] for tag in line.split() if tag in lookup]] = 1
            # np.packbits puts tag 0 in the high bit of the first tag byte.
            table[ids, 1:] = np.packbits(flags, axis=1)
            table[ids, 0] = 1
        table.flush()
        with open(tmp + ".json", "w", encoding="utf-8") as f:
            json.dump({"names": names, "source": _tag_source(posts)}, f)
        os.replace(tmp + ".json", path + ".json")
        os.replace(tmp, path)
    finally:
        for temp in [tmp, tmp + ".json"]:
            if os.path.exists(temp):
                os.unlink(temp)


def build_csr_tags(posts, tags, path, block_size=8192):
    """Store each post's tag numbers in compressed sparse row (CSR) format."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    names = tags.name.tolist()
    lookup = {name: i for i, name in enumerate(names)}
    if not 0 < len(names) <= 65536 or len(lookup) != len(names):
        raise ValueError("CSR needs unique tag names and 1 to 65536 columns")
    if (not len(posts) or not pd.api.types.is_integer_dtype(posts.id)
            or posts.id.isna().any() or posts.id.min() < 0 or not posts.id.is_unique):
        raise ValueError("Expected unique nonnegative integer post IDs")
    if block_size < 1:
        raise ValueError("Expected positive block size")

    # Append the tag numbers in post ID order so each post's slice starts
    # where the previous one ends, regardless of the DataFrame's row order.
    order = np.argsort(posts.id.to_numpy())
    ids = posts.id.to_numpy(dtype=np.int64)[order]
    lines = posts.tag_string.to_numpy()
    size = int(ids[-1]) + 1
    present = np.zeros(size, dtype=np.uint8)
    # Both a missing post and a post with no matching tags have an empty slice.
    # The presence bit tells us which one we found.
    present[ids] = 1
    offsets = np.zeros(size + 1, dtype=np.uint32)
    blocks = []
    for start in range(0, len(ids), block_size):
        rows = lines[order[start:start + block_size]]
        # Keep each selected tag once per post, in model output order.
        cols = [sorted({lookup[t] for t in row.split() if t in lookup}) for row in rows]
        # Store the count for post p at p + 1 so offsets[0] stays zero.
        offsets[ids[start:start + len(rows)] + 1] = [len(c) for c in cols]
        blocks.append(np.fromiter((v for c in cols for v in c), dtype=np.uint16))

    if sum(len(b) for b in blocks) > np.iinfo(np.uint32).max:
        raise OverflowError("CSR needs wider offsets for this dataset")
    # After the running sum, post p owns indices[offsets[p]:offsets[p + 1]].
    np.cumsum(offsets, out=offsets)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="." + path.name + "-", dir=path.parent))
    try:
        np.save(tmp / "offsets.npy", offsets)
        np.save(tmp / "indices.npy", np.concatenate(blocks))
        np.save(tmp / "present.npy", np.packbits(present))
        (tmp / "vocabulary.json").write_text(json.dumps(names), encoding="utf-8")
        (tmp / "source.json").write_text(json.dumps(_tag_source(posts)), encoding="utf-8")
        _DirectCSR(tmp, names).validate()
        tmp.rename(path)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


class _DirectCSR(_MappedArrays):
    """Read the requested posts' tag numbers and turn them into labels for one batch."""

    def __init__(self, path, names):
        path = Path(path)
        if json.loads((path / "vocabulary.json").read_text(encoding="utf-8")) != names:
            raise ValueError("CSR tag order differs from the training vocabulary")
        self.width = len(names)
        self.offsets, self.indices, self.present = (
            np.load(path / f"{key}.npy", mmap_mode="r", allow_pickle=False)
            for key in ("offsets", "indices", "present")
        )
        self.size = len(self.offsets) - 1
        if (self.size < 1 or self.offsets.ndim != 1 or self.offsets.dtype != np.uint32
                or self.indices.ndim != 1 or self.indices.dtype != np.uint16
                or self.present.shape != ((self.size + 7) // 8,) or self.present.dtype != np.uint8
                or self.offsets[0] != 0 or self.offsets[-1] != len(self.indices)):
            raise ValueError("Invalid CSR tag cache")

    def validate(self):
        # Scan the arrays when building the cache so every rank can skip this at startup.
        if (np.any(self.offsets[1:] < self.offsets[:-1])
                or (len(self.indices) and self.indices.max() >= self.width)):
            raise ValueError("Invalid CSR offsets or column indices")

    def lookup(self, ids, packed=False):
        # np.packbits stores ID p in byte p // 8, counting from the high bit.
        if (ids.min() < 0 or ids.max() >= self.size
                or not np.all((self.present[ids >> 3] >> (7 - (ids & 7))) & 1)):
            return None
        # A post with no matching tags has equal start and end offsets, so
        # np.repeat below skips it and leaves its output row all zero.
        first = self.offsets[ids].astype(np.int64)
        counts = self.offsets[ids + 1].astype(np.int64) - first

        # Gather the slices in batch order. For example, slices [8:10] and [3:4]
        # start at 0 and 2 in the batch. Adding [8, 8, 1] to [0, 1, 2] gives
        # the positions [8, 9, 3] on disk, which belong to batch rows [0, 0, 1].
        ends = counts.cumsum()
        batch_starts = ends - counts
        positions = np.arange(ends[-1]) + np.repeat(first - batch_starts, counts)
        rows = np.repeat(np.arange(len(ids)), counts)
        cols = self.indices[positions]
        if packed:
            out = np.zeros((len(ids), (self.width + 7) // 8), dtype=np.uint8)
            # Use bitwise_or.at so tags that share a byte don't overwrite each other.
            np.bitwise_or.at(out, (rows, cols >> 3), (128 >> (cols & 7)).astype(np.uint8))
        else:
            out = np.zeros((len(ids), self.width), dtype=np.float32)
            out[rows, cols] = 1
        return torch.from_numpy(out)


def _bind_rank_numa():
    """Restrict the calling thread to CPUs on the current GPU's NUMA node."""
    if not sys.platform.startswith("linux") or not hasattr(os, "sched_setaffinity"):
        raise NotImplementedError("bind_rank_numa requires Linux CPU affinity support")
    # [PyTorch / Linux] CUDA_VISIBLE_DEVICES can reorder the GPUs. Use the
    # selected GPU's PCI address to look up its NUMA node in sysfs.
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    address = f"{device.pci_domain_id:04x}:{device.pci_bus_id:02x}:{device.pci_device_id:02x}.0"
    node = int((Path("/sys/bus/pci/devices") / address / "numa_node").read_text())
    if node < 0:
        raise RuntimeError(f"Linux reported no NUMA node for GPU {address}")

    with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
        ranges = f.read().strip().split(",")
    allowed = set()
    for r in ranges:
        a, _, b = r.partition("-")
        allowed.update(range(int(a), int(b or a) + 1))
    # Keep any CPU restrictions the launcher set for this rank.
    cpus = allowed & os.sched_getaffinity(0)
    if not cpus:
        raise ValueError(f"None of the CPUs on NUMA node {node} are available to this process")
    # [Linux / PyTorch] The DataLoader workers and pinning thread inherit
    # this CPU set when the rank starts the iterator.
    os.sched_setaffinity(0, cpus)


class _Erasures:
    """Record where timm would erase pixels and which values it would write."""

    # [timm] RandomErasing reads size() and dtype before assigning to a CHW slice.
    # This works only while _erase can generate the patch without reading the image.
    dtype = torch.float32

    def __init__(self, height, width):
        self.shape = (3, height, width)
        self.patches = []
        self.noise = []

    def size(self):
        return self.shape

    def __setitem__(self, idx, t):
        self.patches.append((self.i, idx, t.shape, t.numel()))
        self.noise.append(t.reshape(-1))


class _PinnedBatch:
    """Keep images as bytes until the parent process converts the batch to floats."""

    def _expand(self, pin):
        # [torchvision / PyTorch] ToTensor divides RGB bytes by 255. Writing
        # through the NumPy view puts the result directly in the output tensor.
        out = torch.empty(self.buf.shape, dtype=torch.float32, pin_memory=pin)
        np.divide(self.buf.numpy(), np.float32(255.0), out=out.numpy())
        # Expose NCHW to the trainer while keeping the RGB values adjacent in memory.
        out = out.permute(0, 3, 1, 2)
        pos = 0
        # [timm] Apply patches after scaling, in their original order in case they overlap.
        for i, idx, shape, n in self.patches:
            out[i][idx] = self.noise[pos:pos + n].view(shape)
            pos += n
        self.available[0] = 1
        if self.y.dtype == torch.uint8:
            tags = torch.empty((len(self.y), self.num_tags), dtype=torch.float32, pin_memory=pin)
            np.copyto(tags.numpy(), np.unpackbits(self.y.numpy(), axis=1, count=self.num_tags))
        else:
            tags = self.y.pin_memory() if pin else self.y
        return out, tags

    # [PyTorch] The pinning thread checks for a Sequence before calling
    # pin_memory(), so inheriting from Sequence would bypass this method.
    def pin_memory(self):
        if hasattr(self, "_pair"):
            return tuple(t.pin_memory() for t in self._pair)
        self._pair = self._expand(True)
        return self._pair

    # With pinning disabled, unpacking the batch triggers the conversion.
    def __getitem__(self, index):
        if not hasattr(self, "_pair"):
            self._pair = self._expand(False)
        return self._pair[index]

    def __iter__(self):
        return iter(self[:])

    def __len__(self):
        return 2


def _collate_ready(batch, *, collate_fn_map):
    # [PyTorch] collate passes its own dictionary here, so popping the entry
    # removes this handler before the worker fetches another batch.
    collate_fn_map.pop(_PinnedBatch, None)
    return batch[0]


def _compact_collation():
    # [PyTorch] default_collate looks up the first item's type in the worker's
    # registry, which PyTorch exposes through a private import. Disable compact
    # batches if a custom collate_fn would skip _collate_ready and its cleanup.
    try:
        from torch.utils.data._utils.collate import default_collate_fn_map
    except ImportError:
        return False
    if not isinstance(default_collate_fn_map, dict) or _PinnedBatch in default_collate_fn_map:
        return False
    default_collate_fn_map[_PinnedBatch] = _collate_ready
    return True


_IMAGE_EXTENSIONS = ("", "jpg", "png", "gif")
_IMAGE_HASH_BYTES = 16  # The filename is a 32-digit hexadecimal MD5.
_IMAGE_RECORD_BYTES = 1 + _IMAGE_HASH_BYTES  # Extension code followed by the binary MD5.


def _original_location(record):
    # [Danbooru] The first four hex digits of the filename give the two
    # directory names in the original image URL.
    code = int(record[0])
    if not 0 < code < len(_IMAGE_EXTENSIONS):
        raise ValueError("Missing or invalid image metadata")
    ext = _IMAGE_EXTENSIONS[code]
    key = bytes(record[1:]).hex()
    return ext, f"https://cdn.donmai.us/original/{key[:2]}/{key[2:4]}/{key}.{ext}"


def build_image_metadata(posts, directory):
    """Save the row-to-post index and the data needed to recover a missing JPEG."""
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    keys = np.asarray(posts.index, dtype=np.int64)
    ids = np.asarray(posts["id"], dtype=np.int64)
    if (not pd.api.types.is_integer_dtype(posts.index) or not pd.api.types.is_integer_dtype(posts.id)
            or not len(ids) or keys.min() < 0 or not posts.index.is_unique
            or ids.min() <= 0 or ids.max() > np.iinfo(np.uint32).max or not posts.id.is_unique):
        raise ValueError("Expected unique row labels and positive uint32 post IDs")
    # Filtering leaves gaps in the DataFrame index. Zero marks a missing row
    # because Danbooru post IDs start at one.
    index = np.zeros(int(keys.max()) + 1, dtype=np.uint32)
    index[keys] = ids

    # Once we have the post ID, we can look up the filename without keeping
    # millions of Python URL strings in each worker.
    images = np.zeros((int(ids.max()) + 1, _IMAGE_RECORD_BYTES), dtype=np.uint8)
    for pid, ext, url in zip(ids, posts["file_ext"], posts["file_url"], strict=True):
        code = _IMAGE_EXTENSIONS.index(ext)
        key = bytes.fromhex(url.rsplit("/", 1)[-1].split(".", 1)[0])
        record = bytes([code]) + key
        # Check that we can reconstruct the exact URL before discarding it.
        if len(key) != _IMAGE_HASH_BYTES or _original_location(record) != (ext, url):
            raise ValueError(f"Unsupported image metadata for post {pid}")
        images[pid] = np.frombuffer(record, dtype=np.uint8)

    directory.parent.mkdir(parents=True, exist_ok=True)
    # Rename the directory only after both files are ready for other ranks.
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".metadata-") as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        np.save(stage / "index.npy", index)
        np.save(stage / "image.npy", images)
        if directory.exists():
            raise FileExistsError(directory)
        stage.rename(directory)


class _PostMetadata(_MappedArrays):
    """Map DataFrame row labels to post IDs and post IDs to original image URLs."""

    def __init__(self, posts, directory):
        index_path = os.path.join(directory, "index.npy")
        image_path = os.path.join(directory, "image.npy")
        self.images = None
        self.keys = None
        index = None
        # index[row] gives the post ID used to address images[post_id].
        # The largest ID must fit even if some rows were filtered out.
        if os.path.exists(directory):
            index = np.load(index_path, mmap_mode="r", allow_pickle=False)
            self.images = np.load(image_path, mmap_mode="r", allow_pickle=False)
            if (index.ndim != 1 or index.dtype != np.uint32 or self.images.ndim != 2
                    or self.images.dtype != np.uint8 or self.images.shape[1] != _IMAGE_RECORD_BYTES
                    or not len(index) or index.max() >= len(self.images)):
                raise ValueError("Invalid image metadata cache")

        # Without a DataFrame, count the nonzero IDs to exclude filtered rows.
        if posts is None:
            if index is None:
                raise FileNotFoundError(index_path)
            self.ids = index
            self.length = int(np.count_nonzero(index))
            return

        keys = np.asarray(posts.index, dtype=np.int64)
        values = np.asarray(posts["id"], dtype=np.int64)
        self.length = len(keys)
        if not posts.index.is_unique or (len(keys) and keys.min() < 0):
            raise ValueError("Expected unique nonnegative row labels")
        # A stale row label could put the wrong post in a split. Check each
        # row against the supplied DataFrame before using the on-disk index.
        if index is not None:
            if (len(keys) and (keys.max() >= len(index) or values.min() <= 0)) or not np.array_equal(index[keys], values):
                raise ValueError("Post index differs from metadata cache. Rebuild the cache.")
            if self.length == np.count_nonzero(index):
                self.ids = index
                return
        # For a subset, keep only its row labels so a lookup outside it fails
        # even if the full cache contains that row.
        order = np.argsort(keys)
        self.keys = keys[order]
        self.ids = values[order]

    def resolve(self, indices):
        keys = np.asarray(indices, dtype=np.int64)
        if self.keys is not None:
            # searchsorted returns an insertion point even for a missing label.
            pos = np.searchsorted(self.keys, keys)
            if np.any(pos >= self.length) or not np.array_equal(self.keys[pos], keys):
                raise KeyError("Unknown post index")
            return self.ids[pos]
        if np.any(keys < 0) or np.any(keys >= len(self.ids)):
            raise KeyError("Unknown post index")
        ids = self.ids[keys].astype(np.int64, copy=False)
        if np.any(ids == 0):
            raise KeyError("Unknown post index")
        return ids

    def original(self, pid):
        if self.images is None:
            raise FileNotFoundError("Image recovery requires the compact metadata cache")
        if not 0 < pid < len(self.images) or not self.images[pid, 0]:
            raise KeyError(f"No image metadata for post {pid}")
        return _original_location(self.images[pid])


def _ensure_cache(path, posts, tags=None, *, bitset=False):
    """Let the first rank that acquires the lock build the missing cache."""
    path = Path(path)
    if path.exists():
        return
    if posts is None:
        raise FileNotFoundError(f"{path} is missing. Prepare the cache with postData first.")
    from filelock import FileLock

    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        if path.exists():
            return
        if tags is None:
            build_image_metadata(posts, path)
        elif bitset:
            build_packed_tags(posts, tags, path)
        else:
            build_csr_tags(posts, tags, path)


def prefetch_to_cuda(loader, device):
    """Copy the next pinned batch while the model processes the current one."""
    stream = torch.cuda.Stream(device=device)
    batches = iter(loader)

    def stage():
        batch = next(batches, None)
        if batch is None:
            return None
        with torch.cuda.stream(stream):
            return tuple(t.to(device, non_blocking=True) for t in batch)

    ready = stage()
    while ready is not None:
        compute = torch.cuda.current_stream(device)
        # Wait only for this batch. The next transfer can overlap the model.
        compute.wait_stream(stream)
        # [PyTorch] Keep the storage alive until the compute stream finishes with it.
        for tensor in ready:
            tensor.record_stream(compute)
        current, ready = ready, stage()
        yield current


class DanbooruDatasetV2(_MappedArrays, torch.utils.data.Dataset):
    """Look up each image and its tags by the original DataFrame row index.

    Passing postData builds missing caches and checks the cached tags against the
    supplied posts. Pass None to use existing caches without reading the DataFrame.
    """

    def __init__(self, postData, tagData, imageRoot, cacheRoot, size, serverWorkerCount,
                 transform=None, *, compact_batches: bool = True, tag_format="auto",
                 tag_path=None, packed_ipc: bool = False, bind_rank_numa: bool = False, metadata_path=None):
        """Use CSR by default, or an existing bitset if there is no CSR cache.

        Set compact_batches=False for a custom collate_fn. With default collation,
        workers send RGB bytes to the parent, which converts them to floats when
        pinning or unpacking the batch. packed_ipc also packs the tags into bits.

        On Linux, set the rank's CUDA device before enabling bind_rank_numa.
        The rank and its workers then share the CPUs local to that GPU.
        V2 accepts serverWorkerCount for compatibility with V1 but starts no servers.
        """
        if not all(isinstance(flag, bool) for flag in (compact_batches, packed_ipc, bind_rank_numa)):
            raise TypeError("compact_batches, packed_ipc and bind_rank_numa must be booleans")
        if bind_rank_numa:
            _bind_rank_numa()
        self.transform = transform
        self.size = size
        self.num_tags = len(tagData)
        self.serverWorkerCount = 0
        self.serverProcessPool = []
        self._image_root = Path(imageRoot) if imageRoot is not None else None
        self._image_cache = os.path.join(cacheRoot, "images", str(size), "")
        self._tag_cache = Path(cacheRoot) / "tags" / str(self.num_tags)
        self._bits_ipc = packed_ipc
        self._packed = self._csr = None
        table = self._tag_cache / "by_post_id.npy"
        csr_path = self._tag_cache / "by_post_id.csr"
        if tag_format == "auto":
            if tag_path is not None:
                tag_format = "bitset" if os.fspath(tag_path).endswith(".npy") else "csr"
            else:
                tag_format = "bitset" if table.is_file() and not csr_path.exists() else "csr"
        if tag_format not in ("csr", "bitset", "legacy"):
            raise ValueError("tag_format must be auto, csr, bitset or legacy")
        if tag_format == "legacy" and tag_path is not None:
            raise ValueError("tag_path requires a CSR or bitset cache")

        if metadata_path is None:
            metadata_path = Path(cacheRoot) / "metadata"
        if postData is None or {"file_ext", "file_url"}.issubset(postData.columns):
            _ensure_cache(metadata_path, postData)
        self._metadata = _PostMetadata(postData, metadata_path)
        self.postListLength = self._metadata.length

        self.tag_format = tag_format
        names = tagData.name.tolist()
        if tag_format == "bitset":
            table = Path(tag_path) if tag_path is not None else table
            _ensure_cache(table, postData, tagData, bitset=True)
            info = json.loads(Path(str(table) + ".json").read_text(encoding="utf-8"))
            if not isinstance(info, dict) or info.get("names") != names:
                raise ValueError("Packed tag cache is outdated or has a different vocabulary. Rebuild it.")
            packed = np.load(table, mmap_mode="r", allow_pickle=False)
            if packed.dtype != np.uint8 or packed.ndim != 2 or packed.shape[1] != 1 + (self.num_tags + 7) // 8:
                raise ValueError("Invalid packed tag table")
            self._packed = packed
            source = info["source"]
        else:
            # Legacy mode checks each pickle against the CSR labels before returning it.
            path = Path(tag_path) if tag_path is not None else csr_path
            _ensure_cache(path, postData, tagData)
            self._csr = _DirectCSR(path, names)
            source_path = path / "source.json"
            if not source_path.exists():
                raise ValueError(f"Unversioned CSR cache at {path}. Rebuild it before training.")
            source = json.loads(source_path.read_text(encoding="utf-8"))
        # Check for missing posts before starting the DataLoader workers.
        ids = self._metadata.ids
        if self._metadata.keys is None:
            ids = ids[ids != 0]
        present = (np.unpackbits(self._csr.present, count=self._csr.size)
                   if self._csr is not None else self._packed[:, 0])
        if len(ids) and (ids.min() < 0 or ids.max() >= len(present) or not np.all(present[ids] == 1)):
            raise ValueError("Tag cache is missing posts. Rebuild the tag cache.")
        _check_tag_source(postData, names, source, self._lookup_tags)

        self._compact = tag_format != "legacy" and compact_batches

    def __len__(self):
        return self.postListLength

    def _lookup_tags(self, ids, packed=False):
        if self._csr is not None:
            return self._csr.lookup(ids, packed)
        if ids.min() < 0 or ids.max() >= len(self._packed):
            return None
        rows = self._packed[ids]
        if not np.all(rows[:, 0] == 1):
            return None
        if packed:
            return torch.from_numpy(np.ascontiguousarray(rows[:, 1:]))
        return torch.from_numpy(np.unpackbits(rows[:, 1:], axis=1, count=self.num_tags)).float()

    def _cached_tags(self, post_id):
        labels = self._lookup_tags(np.array([post_id], dtype=np.int64))
        if labels is None:
            raise KeyError(f"Post {post_id} is missing from the tag cache. Rebuild it.")
        tags = labels[0]
        if self.tag_format == "legacy":
            path = self._tag_cache / f"{post_id % 1000:04d}" / f"{post_id}.pkl.bz2"
            try:
                with bz2.open(path, "rb") as cached:
                    old = cPickle.load(cached)
                if torch.is_tensor(old) and old.dtype == tags.dtype and torch.equal(old, tags):
                    return old
            except (OSError, EOFError, pickle.UnpicklingError):
                pass
            with _atomic_write(path) as f:
                with bz2.BZ2File(f, "w") as cached:
                    cPickle.dump(tags, cached)
        return tags

    def _recover_image(self, pid, path):
        ext, url = self._metadata.original(pid)
        if self._image_root is None:
            raise FileNotFoundError(f"Missing cached JPEG for {pid} and no imageRoot configured")
        original = self._image_root / f"{pid % 1000:04d}" / f"{pid}.{ext}"
        try:
            image = Image.open(original)
            image.load()
        except (OSError, ValueError):
            response = requests.get(url, timeout=(5, 30))
            response.raise_for_status()
            image = Image.open(BytesIO(response.content))
            image.load()
            with _atomic_write(original) as f:
                f.write(response.content)

        image = transforms.functional.resize(image, (self.size, self.size)).convert("RGBA")
        background = Image.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.split()[3])
        with _atomic_write(path) as f:
            background.save(f, format="jpeg", quality=75, optimize=True)
        return background

    def _read_image(self, pid):
        path = self._image_cache + f"{pid % 1000:04d}/{pid}.jpeg"
        try:
            image = Image.open(path)
            image.load()
            return image
        except (OSError, ValueError):
            return self._recover_image(pid, path)

    def __getitem__(self, index):
        if torch.is_tensor(index):
            index = index.item()
        pid = int(self._metadata.resolve([index])[0])
        tags = self._cached_tags(pid)
        image = self._read_image(pid)
        if self.transform:
            image = self.transform(image)
        return image, tags

    def __getitems__(self, indices):
        # [PyTorch] Subset translates positions to row labels. _MapDatasetFetcher
        # passes our single packet straight to collate_fn without checking its length.
        if not self._compact or not torch.utils.data.get_worker_info() or len(indices) == 0:
            return [self[i] for i in indices]
        # Recheck the operations once per batch in case the caller edited Compose
        # in place, e.g. by changing RandAugment.magnitude between epochs.
        pipeline = self._compile_transforms()
        if pipeline is None:
            return [self[i] for i in indices]
        resize, pil_ops, erase = pipeline
        ids = self._metadata.resolve(indices)
        labels = self._lookup_tags(ids, self._bits_ipc)
        if labels is None:
            return [self[i] for i in indices]
        packet = _PinnedBatch()
        packet.num_tags = self.num_tags
        packet.y = labels
        h, w = resize.size
        shape = (len(ids), h, w, 3)
        # [PyTorch] The parent sets the shared flag in _expand after copying
        # the pixels. If all buffers are busy, allocate a temporary one to
        # avoid overwriting a batch the parent hasn't read yet.
        if not hasattr(self, "_slots"):
            self._slots = []
        for buf, available in self._slots:
            if available[0].item() and tuple(buf.shape) == shape:
                break
        else:
            buf = torch.empty(shape, dtype=torch.uint8).share_memory_()
            available = torch.zeros(1, dtype=torch.int32).share_memory_()
            if len(self._slots) < 3:
                self._slots.append((buf, available))
        available[0] = 0
        packet.buf, packet.available = buf, available

        dst = packet.buf.numpy()
        erasures = _Erasures(h, w)
        for j, pid in enumerate(ids):
            im = self._read_image(int(pid))
            if im.size != (w, h):
                im = resize(im)
            if im.mode != "RGB":
                raise ValueError("Expected RGB cache images")
            for op in pil_ops:
                im = op(im)
            dst[j] = np.frombuffer(im.tobytes(), np.uint8).reshape(h, w, 3)
            if erase is not None:
                erasures.i = j
                # [timm] Draw noise here so the next image gets the same random
                # draws it would get with the original Compose.
                erase(erasures)
        packet.patches = erasures.patches
        packet.noise = torch.cat(erasures.noise) if erasures.noise else None
        if not _compact_collation():
            # Give default_collate individual samples without running augmentation twice.
            return list(zip(*packet._expand(False)))
        return [packet]

    def _compile_transforms(self):
        """Find the PIL operations we can run before the parent converts RGB bytes to floats."""
        # [torchvision] ToTensor uses the default floating dtype. The compact
        # batch allocates float32, so other dtypes need the original transform.
        if type(self.transform) is not transforms.Compose or torch.get_default_dtype() != torch.float32:
            return None
        # [torchvision] Copy the v1 Compose list so replacing RandAugment here
        # leaves the original transforms intact for single-item reads.
        ops = list(self.transform.transforms)
        if not ops or type(ops[0]) is not transforms.Resize:
            return None
        resize = ops.pop(0)
        if not isinstance(resize.size, (tuple, list)) or len(resize.size) != 2:
            return None

        # [timm] RandomErasing sets per_pixel for mode="pixel", which gives
        # _Erasures one value per channel and pixel in each patch.
        erase = None
        if ops and type(ops[-1]) is not transforms.ToTensor:
            try:
                from timm.data.random_erasing import RandomErasing
            except ImportError:
                return None
            erase = ops.pop()
            if (type(erase) is not RandomErasing or getattr(erase, "device", None) != "cpu"
                    or not getattr(erase, "per_pixel", False)):
                return None
        if not ops or type(ops[-1]) is not transforms.ToTensor:
            return None
        ops.pop()  # _PinnedBatch._expand does this conversion in the parent.

        # The shared buffer assumes every image stays RGB at the requested size.
        # Run the original Compose via __getitem__ if an operation might change either.
        for i, op in enumerate(ops):
            if type(op) in (transforms.RandomHorizontalFlip, transforms.RandomVerticalFlip,
                            transforms.ColorJitter, transforms.RandomGrayscale):
                continue
            if type(op) is not transforms.RandAugment:
                return None
            # [torchvision] The crop shortcut assumes nearest interpolation and
            # black fill. Use the supplied RandAugment if those assumptions fail
            # or the private magnitude table changes.
            if (resize.size[0] == resize.size[1] and op.fill is None
                    and op.interpolation == transforms.InterpolationMode.NEAREST):
                try:
                    ops[i] = _FastAugment(op, resize.size[0])
                except (ImportError, AttributeError, TypeError, ValueError, IndexError):
                    continue
        return resize, ops, erase


def filterDanbooruData(tagData, postData, minPostCount = 10000, blockedRatings = [], blockedTags = ['animated', 'flash', 'corrupted_file', 'corrupted_metadata', 'cosplay_photo']):
    
    # get general tags with more than minPostCount posts and without any of the tags in blockedTags
    queryStartTime = time.time() 
    tagData.query('(category == 0) & (post_count > @minPostCount) & (is_deprecated == False)', inplace = True)
    print("tag query time: " + str(time.time()-queryStartTime)) #tag query time: 0.03899264335632324
    
    # get posts that have an id
    queryStartTime = time.time()
    postData.dropna(subset=["id"], inplace=True)
    print("non-NaN id query time: " + str(time.time()-queryStartTime)) #non-NaN id query time: 2.1638450622558594
    
    # get posts with a rating that is not in blockedRatings
    queryStartTime = time.time()
    postData.query("(rating not in @blockedRatings)", inplace = True)
    #postData.query("(tag_count_general > 30)", inplace = True)
    print("rating query time: " + str(time.time()-queryStartTime)) #rating query time: 6.7838006019592285
    
    # filter posts by id
    queryStartTime = time.time()
    postData.query("(id <= 5400000)", inplace = True)
    #postData.query("(id >= 5000000)", inplace = True)
    print("post age query time: " + str(time.time()-queryStartTime))
    
    # get posts that are not banned
    queryStartTime = time.time()
    postData.query("is_banned == False", inplace = True)
    blockedIDs = [5190773, 5142098, 5210705, 5344403, 5237708, 5344394, 5190771, 5237705, 5174387, 5344400, 5344397, 5174384, 4473254]
    for postID in blockedIDs: postData.query("id != @postID", inplace = True)
    print("banned post query time: " + str(time.time()-queryStartTime))
    
    
    # get posts that are not deleted
    queryStartTime = time.time()
    postData.query("is_deleted == False", inplace = True)
    print("deleted post query time: " + str(time.time()-queryStartTime))
    
    # get posts without any of the tags in blockedTags
    # TODO find something to do this without for loop, very slow
    # TODO profile this against this: https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.apply.html
    queryStartTime = time.time()
    ''' loop method
    #toDelete = []
    #tagsToDelete = []
    #for index, post in postData.iterrows():
        #if any(map(lambda v: v in post.tag_string, blockedTags)): toDelete.append(index)
    
    #filter blocked tags out of tags, appears to not be working
    # TODO check effectiveness
    #toDelete = []
    #for index, tag in tagData.iterrows():
        #if any(map(lambda v: v == tag.name, blockedTags)): toDelete.append(index)
    #tagData.drop(toDelete, inplace=True)
    #toDelete = None
    '''
    for tag in blockedTags:
        #postData.drop(postData[postData.tag_string.str.contains("\b" + tag + "\b")].index, inplace=True)
        #tagData.drop(tagData[tagData.name.str.contains("\b" + tag + "\b")].index, inplace=True)
        postDataToDrop = postData[postData.tag_string.str.contains(str("\\b" + tag + "\\b"), regex=True, case=False)].index.to_list()
        tagDataToDrop = tagData[tagData.name.str.match(tag, case=False)].index.to_list()
        print(len(postDataToDrop))
        print(len(tagDataToDrop))
        postData.drop(postDataToDrop, inplace=True)
        tagData.drop(tagDataToDrop, inplace=True)
    print("blocked tag query time: " + str(time.time()-queryStartTime))
    #loop: blocked tag query time: 376.6717150211334
    #str contains: blocked tag query time: 350.0482497215271
    '''
    # convert space delimited tag string to list
    queryStartTime = time.time()
    postData.tag_string = postData.tag_string.str.split()
    print("split time: " + str(time.time()-queryStartTime)) #split time: 37.70384955406189
    '''
    return tagData, postData

class CutoutPIL(object):
    def __init__(self, cutout_factor=0.5):
        self.cutout_factor = cutout_factor

    def __call__(self, x):
        img_draw = ImageDraw.Draw(x)
        h, w = x.size[0], x.size[1]  # HWC
        h_cutout = int(self.cutout_factor * h + 0.5)
        w_cutout = int(self.cutout_factor * w + 0.5)
        y_c = np.random.randint(h)
        x_c = np.random.randint(w)

        y1 = np.clip(y_c - h_cutout // 2, 0, h)
        y2 = np.clip(y_c + h_cutout // 2, 0, h)
        x1 = np.clip(x_c - w_cutout // 2, 0, w)
        x2 = np.clip(x_c + w_cutout // 2, 0, w)
        fill_color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        img_draw.rectangle([x1, y1, x2, y2], fill=fill_color)

        return x