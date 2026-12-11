import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from .barrierfree import OOD_CLASS_NAMES, OOD_CLASSES, PRED_TO_OOD
from .labels import GROUP_NAMES


# ===================================================================
# 논문 표용 OOD 결과 집계
#   모델마다 seed별 run 폴더의 test_metrics.json(인도보행 test) / ood_barrierfree/metrics.json(베리어프리존)을 읽어
#   seed 평균 ± 표준편차(ddof=1)로 정리
# ===================================================================
OOD_DISPLAY_NAMES = {
    "background": "Background",
    "sidewalk_roadway_alley": "Sidewalk/Roadway/Alley",
    "braille_block": "Braille Block",
    "crosswalk": "Crosswalk",
    "bike_lane": "Bike Lane",
    "caution_zone": "Caution Zone",
}

SUBCLASS_NAMES = [sub for cls in OOD_CLASS_NAMES for sub in OOD_CLASSES[cls]]

# 인도보행 8클래스 GT / 예측 → OOD 6클래스로 합치는 행렬 (8, 6)
ID_TO_OOD = np.zeros((len(GROUP_NAMES), len(OOD_CLASS_NAMES)))

for i, name in enumerate(GROUP_NAMES):
    ID_TO_OOD[i, OOD_CLASS_NAMES.index(PRED_TO_OOD[name])] = 1


def _read(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def iou_from_cm(cm: np.ndarray) -> np.ndarray:
    """confusion matrix(행 = GT, 열 = 예측) → 클래스별 IoU"""

    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp

    with np.errstate(invalid="ignore", divide="ignore"):
        return tp / union


def mean_std(values) -> dict:
    values = np.asarray(values, dtype=np.float64)

    return {"mean": values.mean(0).tolist(), "std": values.std(0, ddof=1).tolist(), "values": values.tolist()}


# ===================================================================
# 집계
# ===================================================================
class OODTableBuilder:
    """
    models : {표에 쓸 모델 이름: [seed별 run 폴더, ...]}

    build() 결과 (모든 값은 seed 평균 / 표준편차):
        summary     : ID mIoU(8클래스), ID mIoU(6클래스로 합침), OOD mIoU, ΔmIoU, OOD pixel acc
        per_class   : OOD 클래스별 IoU / precision / recall
        subclass    : 하위 클래스별 recall (+ 이미지 수 / 픽셀 비율은 GT 값이라 모델과 무관)
        frequency   : OOD 클래스별 이미지 수 / GT 픽셀 비율
        confusion   : 모델별 행 정규화 6x6 confusion matrix (seed 합산 픽셀 기준)
    """

    def __init__(self, models: Dict[str, List[Path]], ood_dir="ood_barrierfree"):
        self.models = {name: [Path(d) for d in dirs] for name, dirs in models.items()}
        self.ood_dir = ood_dir

    def build(self) -> dict:
        result = {"classes": OOD_CLASS_NAMES, "subclasses": SUBCLASS_NAMES, "models": {}}

        for name, run_dirs in self.models.items():
            result["models"][name] = self.aggregate(run_dirs)

        first = _read(self.models[next(iter(self.models))][0] / self.ood_dir / "metrics.json")
        result["dataset"] = self.dataset_stats(first)

        return result

    def aggregate(self, run_dirs: List[Path]) -> dict:
        id_8, id_6, ood, acc = [], [], [], []
        iou, prec, rec, sub_rec = [], [], [], []
        cm_sum = 0

        for run_dir in run_dirs:
            test = _read(run_dir / "test_metrics.json")
            m = _read(run_dir / self.ood_dir / "metrics.json")

            # 1. 인도보행 test: 8클래스 mIoU + 같은 6클래스로 합친 mIoU (OOD와 같은 기준으로 비교)
            cm8 = np.asarray(test["confusion_matrix"]["counts"], dtype=np.float64)
            assert test["confusion_matrix"]["labels"] == GROUP_NAMES

            id_8.append(test["miou"])
            id_6.append(np.nanmean(iou_from_cm(ID_TO_OOD.T @ cm8 @ ID_TO_OOD)))

            # 2. 베리어프리존 OOD
            ood.append(m["miou"])
            acc.append(m["pixel_acc"])
            iou.append([m["per_class"][c]["iou"] for c in OOD_CLASS_NAMES])
            prec.append([m["per_class"][c]["precision"] for c in OOD_CLASS_NAMES])
            rec.append([m["per_class"][c]["recall"] for c in OOD_CLASS_NAMES])
            sub_rec.append([m["per_subclass"][s]["recall"] for s in SUBCLASS_NAMES])

            cm_sum = cm_sum + np.asarray(m["confusion_matrix"]["counts"], dtype=np.float64)

        delta = np.asarray(ood) - np.asarray(id_6)

        return {
            "runs": [d.name for d in run_dirs],
            "id_miou_8": mean_std(id_8),
            "id_miou_6": mean_std(id_6),
            "ood_miou": mean_std(ood),
            "delta_miou": mean_std(delta),
            "ood_pixel_acc": mean_std(acc),
            "iou": mean_std(iou),
            "precision": mean_std(prec),
            "recall": mean_std(rec),
            "subclass_recall": mean_std(sub_rec),
            "confusion_row_norm": (cm_sum / cm_sum.sum(1, keepdims=True)).tolist(),
        }

    @staticmethod
    def dataset_stats(metrics: dict) -> dict:
        """GT 통계 (어느 run의 metrics.json이든 같음)"""

        total_px = sum(sum(row) for row in metrics["confusion_matrix"]["counts"])

        return {
            "num_images": metrics["num_images"],
            "num_sessions": metrics["num_sessions"],
            "class": {c: {"images": metrics["per_class"][c]["images"],
                          "pixel_ratio": metrics["per_class"][c]["gt_pixel_ratio"]} for c in OOD_CLASS_NAMES},
            "subclass": {s: {"class": metrics["per_subclass"][s]["class"],
                             "images": metrics["per_subclass"][s]["images"],
                             "pixel_ratio": metrics["per_subclass"][s]["pixels"] / total_px} for s in SUBCLASS_NAMES},
        }


# ===================================================================
# 콘솔 확인용 표
# ===================================================================
def format_summary(result: dict) -> str:
    def ms(d, i=None):
        m, s = (d["mean"], d["std"]) if i is None else (d["mean"][i], d["std"][i])
        return f"{m:.4f}±{s:.4f}"

    lines = [f"{'Model':<26}{'ID(8)':>16}{'ID(6)':>16}{'OOD(6)':>16}{'Δ':>17}"]

    for name, r in result["models"].items():
        lines.append(f"{name:<26}{ms(r['id_miou_8']):>16}{ms(r['id_miou_6']):>16}"
                     f"{ms(r['ood_miou']):>16}{ms(r['delta_miou']):>17}")

    lines.append("")
    lines.append(f"{'OOD IoU':<26}" + "".join(f"{OOD_DISPLAY_NAMES[c][:14]:>16}" for c in OOD_CLASS_NAMES))

    for name, r in result["models"].items():
        lines.append(f"{name:<26}" + "".join(f"{ms(r['iou'], i):>16}" for i in range(len(OOD_CLASS_NAMES))))

    return "\n".join(lines)
