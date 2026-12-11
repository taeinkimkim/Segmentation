import json
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from .barrierfree import OOD_CLASSES, Sample, ood_annotations


SUBCLASSES = [sub for subs in OOD_CLASSES.values() for sub in subs]


def _count_sample(args) -> dict:
    """
    이미지 1장의 subclass / class별 픽셀 수, polygon 수

    - ood_annotations 기준 (OOD 클래스의 polygon만, FALLBACKS 규칙 적용)
    - 같은 subclass의 polygon끼리 겹친 픽셀은 1번만 셈
    - class 픽셀 = 소속 subclass 마스크의 합집합, background = 어떤 class에도 속하지 않는 픽셀
    """

    sample, scale = args
    h, w = int(round(sample.height * scale)), int(round(sample.width * scale))

    masks = {sub: np.zeros((h, w), dtype=np.uint8) for sub in SUBCLASSES}
    polygons = dict.fromkeys(SUBCLASSES, 0)

    for ann in ood_annotations(sample):
        cv2.fillPoly(masks[ann.category], [np.round(ann.points * scale).astype(np.int32)], 1)
        polygons[ann.category] += 1

    pixels = {sub: int(mask.sum()) for sub, mask in masks.items()}
    foreground = np.zeros((h, w), dtype=bool)

    for cls, subs in OOD_CLASSES.items():
        if not subs:
            continue

        union = np.any([masks[sub] for sub in subs], axis=0)
        foreground |= union
        pixels[cls] = int(union.sum())
        polygons[cls] = sum(polygons[sub] for sub in subs)

    pixels["background"] = int(h * w - foreground.sum())
    polygons["background"] = 0

    return {"pixels": pixels, "polygons": polygons, "total": h * w}


class BarrierFreeClassStats:
    """
    OOD_CLASSES 기준 class / subclass별 데이터 양

    images      : 1픽셀 이상 등장하는 이미지 수
    polygons    : polygon annotation 수
    pixel_ratio : 전체 이미지 픽셀 중 비율 (scale배로 줄여서 계산)
    """

    def __init__(self, scale: float = 0.25, workers: int = 8):
        self.scale = scale
        self.workers = workers

    def count(self, samples: List[Sample]) -> List[dict]:
        """이미지별 픽셀 / polygon 수 (aggregate로 여러 폴더를 합쳐서 집계할 수 있도록 분리)"""

        with Pool(self.workers) as pool:
            return pool.map(_count_sample, [(s, self.scale) for s in samples], chunksize=32)

    def compute(self, samples: List[Sample]) -> dict:
        return self.aggregate(self.count(samples))

    @staticmethod
    def aggregate(per_image: List[dict]) -> dict:
        total_pixels = sum(r["total"] for r in per_image)
        stats = {"num_images": len(per_image), "classes": {}}

        for name in list(OOD_CLASSES) + SUBCLASSES:
            pixels = sum(r["pixels"][name] for r in per_image)

            stats["classes"][name] = {
                "images": sum(r["pixels"][name] > 0 for r in per_image),
                "polygons": sum(r["polygons"][name] for r in per_image),
                "pixel_ratio": round(pixels / max(total_pixels, 1), 6),
            }

        return stats

    @staticmethod
    def save(stats: dict, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))

    @staticmethod
    def format_table(stats: Dict[str, dict]) -> str:
        """class별 소계 행 + 그 아래 subclass 행. 열은 데이터셋 구성(전체 / 정제 후 등)마다 반복"""

        sets = list(stats)
        header = f"{'Class / subclass':<30}" + "".join(f"{s + ' img':>18}{'poly':>9}{'px%':>8}" for s in sets)
        line = "-" * len(header)

        def row(label, name):
            cells = ""

            for s in sets:
                c = stats[s]["classes"][name]
                n = stats[s]["num_images"]
                img = f"{c['images']} ({c['images'] / max(n, 1) * 100:.1f}%)" if name != "background" else "-"
                cells += f"{img:>18}{c['polygons']:>9}{c['pixel_ratio'] * 100:>8.2f}"

            return f"{label:<30}" + cells

        rows = [header, line]

        for cls, subs in OOD_CLASSES.items():
            rows.append(row(cls, cls))

            for sub in subs:
                rows.append(row(f"  - {sub}", sub))

            rows.append("")

        rows.append(line)
        rows.append(f"{'#images':<30}" + "".join(f"{stats[s]['num_images']:>35}" for s in sets))

        return "\n".join(rows)
