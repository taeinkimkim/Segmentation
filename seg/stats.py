import json
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import List
import numpy as np
from PIL import Image

from .labels import GROUP_NAMES, LabelEncoder, MERGED_CLASSES, RAW_LABELS
from .manifest import Pair


# level별 (클래스 이름, LabelEncoder에 넘길 클래스 묶음)
#   merged: 학습에 쓴 8개 통합 클래스
#   raw   : 원본 22개 하위 클래스 (각 하위 클래스를 자기 자신만 묶은 클래스로 취급)
LEVELS = {
    "merged": (GROUP_NAMES, MERGED_CLASSES),
    "raw": (list(RAW_LABELS), {i: [name] for i, name in enumerate(RAW_LABELS)}),
}

_encoders = {}

def _count_mask(mask_path: str, img_size: int, level: str = "merged") -> np.ndarray:
    """
    마스크 1장의 클래스별 픽셀 수

    학습 시 SegTransform과 동일한 순서로 처리:
    RGB → 클래스 인덱스 변환 → (img_size, img_size)로 NEAREST resize
    """

    names, classes = LEVELS[level]

    if level not in _encoders:
        _encoders[level] = LabelEncoder(merged_classes=classes)

    mask_rgb = np.array(Image.open(mask_path).convert("RGB"))
    class_mask = _encoders[level](mask_rgb)

    resized = Image.fromarray(class_mask).resize((img_size, img_size), Image.NEAREST)

    return np.bincount(np.asarray(resized).ravel(), minlength=len(names))


class ClassFrequency:
    """
    split별 GT 마스크의 클래스 빈도 계산 (모델 입력 크기로 resize한 후 기준)

    pixel_count : 클래스별 전체 픽셀 수
    pixel_ratio : 클래스별 픽셀 비율 (split 내 합 = 1)
    image_count : 해당 클래스가 1픽셀 이상 등장하는 이미지 수
    image_ratio : image_count / 전체 이미지 수
    """

    def __init__(self, img_size: int, workers: int = 8, level: str = "merged"):
        self.img_size = img_size
        self.workers = workers
        self.level = level
        self.names = LEVELS[level][0]

    def compute(self, pairs: List[Pair]) -> dict:
        mask_paths = [mask for _, mask in pairs]

        with Pool(self.workers) as pool:
            count_fn = partial(_count_mask, img_size=self.img_size, level=self.level)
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

    @staticmethod
    def format_raw_table(stats: dict) -> str:
        """level="raw" 결과를 통합 클래스별로 묶어서 출력. split별 등장 이미지 수(비율) / pixel 비율(%)"""

        splits = list(stats["splits"])
        header = f"{'Class / subclass':<34}" + "".join(f"{s + ' img':>20}{s + ' px%':>10}" for s in splits)
        line = "-" * len(header)

        def row(label, name):
            cells = ""

            for s in splits:
                c = stats["splits"][s]["classes"][name]
                cells += f"{c['image_count']:>10} ({c['image_ratio'] * 100:5.1f}%){c['pixel_ratio'] * 100:>10.2f}"

            return f"{label:<34}" + cells

        rows = [header, line]

        for group_idx, subs in MERGED_CLASSES.items():
            rows.append(GROUP_NAMES[group_idx])

            for sub in subs:
                rows.append(row(f"  - {sub}", sub))

            rows.append("")

        rows.append(line)
        rows.append(f"{'#images':<34}" + "".join(f"{stats['splits'][s]['num_images']:>30}" for s in splits))

        return "\n".join(rows)
