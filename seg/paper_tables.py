import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from .barrierfree import OOD_CLASS_NAMES
from .labels import GROUP_NAMES, MERGED_CLASSES, RAW_LABELS
from .ood_tables import OOD_DISPLAY_NAMES, OODTableBuilder, mean_std


# ===================================================================
# 논문 표 4개에 들어갈 값 집계 (모두 seed 평균 / 표준편차, ddof=1)
#   Table 1: ID test 클래스별 frequency / IoU / precision / recall   (EffDet 기본 구성 vs 최종 모델)
#   Table 2: ID test Caution Zone 하위 라벨별 frequency / recall      (EffDet 기본 구성 vs 최종 모델)
#   Table 3: 경량 세그멘테이션 모델 vs 최종 모델의 ID / OOD mIoU (6클래스)
#   Table 4: 최종 모델의 OOD 클래스별 frequency / IoU / precision / recall
# ===================================================================
CAUTION_SUBLABELS = MERGED_CLASSES[GROUP_NAMES.index("Caution Zone")]

CAUTION_DISPLAY_NAMES = {
    "caution_zone_stairs": "Stairs",
    "caution_zone_manhole": "Manhole",
    "caution_zone_tree_zone": "Tree zone",
    "caution_zone_grating": "Grating",
    "caution_zone_repair_zone": "Repair zone",
}

assert set(CAUTION_DISPLAY_NAMES) == set(CAUTION_SUBLABELS) and set(CAUTION_SUBLABELS) <= set(RAW_LABELS)


def _read(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _freq(stats: dict, name: str) -> dict:
    return {"images": stats[name]["image_count"], "pixel_ratio": stats[name]["pixel_ratio"]}


class PaperTableBuilder:
    """
    final     : 최종 모델의 seed별 run 폴더
    baseline  : EffDet 기본 구성의 seed별 run 폴더 (Table 1, 2 비교용)
    externals : {모델 이름: seed별 run 폴더} 외부 경량 세그멘테이션 모델 (Table 3)
    freq      : 통합 클래스 / 원본 라벨 빈도 JSON (class_freq.py 결과, 같은 분할)
    """

    def __init__(self, final: List[Path], baseline: List[Path], externals: Dict[str, List[Path]],
                 freq_merged, freq_raw, split="test", ood_dir="ood_barrierfree"):
        self.final = [Path(d) for d in final]
        self.baseline = [Path(d) for d in baseline]
        self.externals = {name: [Path(d) for d in dirs] for name, dirs in externals.items()}

        self.split = split
        self.ood_dir = ood_dir

        self.freq_merged = _read(freq_merged)["splits"][split]
        self.freq_raw = _read(freq_raw)["splits"][split]

    def build(self) -> dict:
        return {
            "split": self.split,
            "table1": self.id_per_class(),
            "table2": self.caution_subclasses(),
            "table3": self.ood_comparison(),
            "table4": self.ood_per_class(),
        }

    # ---------------------------------------------------------------
    def _id_metrics(self, run_dirs: List[Path]) -> dict:
        rows = {"iou": [], "precision": [], "recall": [], "mean": []}

        for run_dir in run_dirs:
            m = _read(run_dir / f"{self.split}_metrics.json")

            for key in ("iou", "precision", "recall"):
                rows[key].append([m["per_class"][c][key] for c in GROUP_NAMES])

            rows["mean"].append([m["miou"], m["mean_precision"], m["mean_recall"]])

        return {key: mean_std(values) for key, values in rows.items()}

    def id_per_class(self) -> dict:
        return {
            "classes": GROUP_NAMES,
            "num_images": self.freq_merged["num_images"],
            "frequency": [_freq(self.freq_merged["classes"], c) for c in GROUP_NAMES],
            "baseline": self._id_metrics(self.baseline),
            "final": self._id_metrics(self.final),
        }

    # ---------------------------------------------------------------
    def _caution_recall(self, run_dirs: List[Path]) -> dict:
        """하위 라벨 픽셀 중 Caution Zone으로 예측된 비율 (evaluate_raw.py 결과) + Caution Zone 전체 recall"""

        sub, total = [], []

        for run_dir in run_dirs:
            raw = _read(run_dir / f"{self.split}_raw_metrics.json")["per_raw_label"]
            sub.append([raw[name]["recall"] for name in CAUTION_SUBLABELS])

            total.append(_read(run_dir / f"{self.split}_metrics.json")["per_class"]["Caution Zone"]["recall"])

        return {"subclass": mean_std(sub), "class": mean_std(total)}

    def caution_subclasses(self) -> dict:
        return {
            "subclasses": [CAUTION_DISPLAY_NAMES[name] for name in CAUTION_SUBLABELS],
            "raw_labels": CAUTION_SUBLABELS,
            "frequency": [_freq(self.freq_raw["classes"], name) for name in CAUTION_SUBLABELS],
            "class_frequency": _freq(self.freq_merged["classes"], "Caution Zone"),
            "baseline": self._caution_recall(self.baseline),
            "final": self._caution_recall(self.final),
        }

    # ---------------------------------------------------------------
    def ood_comparison(self) -> dict:
        models = {**self.externals, "final": self.final}
        result = OODTableBuilder(models, self.ood_dir).build()

        return {
            name: {key: result["models"][name][key] for key in ("id_miou_6", "ood_miou", "delta_miou")}
            for name in models
        }

    def ood_per_class(self) -> dict:
        rows = {"iou": [], "precision": [], "recall": [], "mean": []}

        for run_dir in self.final:
            m = _read(run_dir / self.ood_dir / "metrics.json")

            for key in ("iou", "precision", "recall"):
                rows[key].append([m["per_class"][c][key] for c in OOD_CLASS_NAMES])

            rows["mean"].append([m["miou"]] + [np.nanmean([m["per_class"][c][key] for c in OOD_CLASS_NAMES])
                                               for key in ("precision", "recall")])

        stats = OODTableBuilder.dataset_stats(_read(self.final[0] / self.ood_dir / "metrics.json"))

        return {
            "classes": [OOD_DISPLAY_NAMES[c] for c in OOD_CLASS_NAMES],
            "num_images": stats["num_images"],
            "num_sessions": stats["num_sessions"],
            "frequency": [stats["class"][c] for c in OOD_CLASS_NAMES],
            "final": {key: mean_std(values) for key, values in rows.items()},
        }
