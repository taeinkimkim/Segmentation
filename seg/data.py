import random
from typing import List

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .labels import LabelEncoder
from .manifest import Pair


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ===================================================================
# 전처리 / 증강
# ===================================================================
class SegTransform:
    """resize → (train만) hflip, color jitter → tensor 변환 + normalize"""

    def __init__(self, img_size: int, train: bool, hflip=True, color_jitter=True):
        self.size = (img_size, img_size)
        self.train = train

        self.hflip = train and hflip
        self.jitter = T.ColorJitter(0.2, 0.2, 0.2, 0.02) if (train and color_jitter) else None

        self.normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __call__(self, image: Image.Image, mask: np.ndarray):
        # 1. resize (마스크는 클래스 값이 섞이지 않도록 NEAREST)
        image = image.resize(self.size, Image.BILINEAR)
        mask = Image.fromarray(mask).resize(self.size, Image.NEAREST)

        # 2. 증강
        if self.hflip and random.random() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        if self.jitter is not None:
            image = self.jitter(image)

        # 3. tensor 변환
        image = self.normalize(TF.to_tensor(image))
        mask = torch.from_numpy(np.array(mask, dtype=np.int64))

        return image, mask


# ===================================================================
# Dataset / DataLoader
# ===================================================================
class SurfaceSegDataset(Dataset):
    def __init__(self, pairs: List[Pair], transform: SegTransform, encoder: LabelEncoder = None):
        self.pairs = pairs
        self.transform = transform
        self.encoder = encoder or LabelEncoder()

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]

        image = Image.open(img_path).convert("RGB")

        mask_rgb = np.array(Image.open(mask_path).convert("RGB"))
        mask = self.encoder(mask_rgb)  # RGB → 클래스 인덱스(0~7)

        return self.transform(image, mask)


def build_loader(pairs: List[Pair], dcfg, train: bool, encoder: LabelEncoder = None) -> DataLoader:
    transform = SegTransform(dcfg.img_size, train, dcfg.hflip, dcfg.color_jitter)
    dataset = SurfaceSegDataset(pairs, transform, encoder)

    return DataLoader(
        dataset,
        batch_size=dcfg.batch_size,
        shuffle=train,
        drop_last=train,
        num_workers=dcfg.num_workers,
        pin_memory=True,
        persistent_workers=dcfg.num_workers > 0,
    )
