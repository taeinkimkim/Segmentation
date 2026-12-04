import json
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import List
import numpy as np
from PIL import Image

from .labels import GROUP_NAMES, LabelEncoder, N_CLASSES
from .manifest import Pair


_encoder = None

def _count_mask(mask_path: str, img_size: int) -> np.ndarray:
    """
    마스크 1장의 클래스별 픽셀 수

    학습 시 SegTransform과 동일한 순서로 처리:
    RGB → 클래스 인덱스 변환 → (img_size, img_size)로 NEAREST resize
    """

    global _encoder

    if _encoder is None:
        _encoder = LabelEncoder()

    mask_rgb = np.array(Image.open(mask_path).convert("RGB"))
    class_mask = _encoder(mask_rgb)

    resized = Image.fromarray(class_mask).resize((img_size, img_size), Image.NEAREST)

    return np.bincount(np.asarray(resized).ravel(), minlength=N_CLASSES)


class ClassFrequency:
    """
    split별 GT 마스크의 클래스 빈도 계산 (모델 입력 크기로 resize한 후 기준)

    pixel_count : 클래스별 전체 픽셀 수
    pixel_ratio : 클래스별 픽셀 비율 (split 내 합 = 1)
    image_count : 해당 클래스가 1픽셀 이상 등장하는 이미지 수
    image_ratio : image_count / 전체 이미지 수
    """

    def __init__(self, img_size: int, workers: int = 8, names=GROUP_NAMES):
        self.img_size = img_size
        self.workers = workers
        self.names = names

    def compute(self, pairs: List[Pair]) -> dict:
        mask_paths = [mask for _, mask in pairs]

        with Pool(self.workers) as pool:
            count_fn = partial(_count_mask, img_size=self.img_size)
            per_image = np.stack(pool.map(count_fn, mask_paths, chunksize=64))

        pixel_count = per_image.sum(axis=0)
        image_count = (per_image > 0).sum(axis=0)

        n_images = len(mask_paths)
        n_pixels = int(pixel_count.sum())

        return {
            "num_images": n_images,
            "num_pixels": n_pixels,
            "classes": {
                name: {
                    "pixel_count": int(pixel_count[i]),
                    "pixel_ratio": round(float(pixel_count[i]) / max(n_pixels, 1), 6),
                    "image_count": int(image_count[i]),
                    "image_ratio": round(float(image_count[i]) / max(n_images, 1), 6),
                }
                for i, name in enumerate(self.names)
            },
        }

    @staticmethod
    def save(stats: dict, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))

    @staticmethod
    def format_table(stats: dict) -> str:
        """split별 pixel 비율(%) / 등장 이미지 비율(%) 비교표"""
        
        splits = list(stats["splits"])
        names = list(stats["splits"][splits[0]]["classes"])

        header = f"{'Class':<14}" + "".join(f"{s + ' px%':>12}{s + ' img%':>12}" for s in splits)
        line = "-" * len(header)

        rows = [header, line]

        for name in names:
            row = f"{name:<14}"

            for s in splits:
                c = stats["splits"][s]["classes"][name]
                row += f"{c['pixel_ratio'] * 100:>12.2f}{c['image_ratio'] * 100:>12.2f}"

            rows.append(row)

        rows.append(line)
        rows.append(f"{'#images':<14}" + "".join(f"{stats['splits'][s]['num_images']:>24}" for s in splits))

        return "\n".join(rows)
