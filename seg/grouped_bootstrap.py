import csv
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np

from .barrierfree import OOD_CLASS_NAMES
from .labels import GROUP_NAMES
from .ood_eval import PRED_TO_OOD_MATRIX
from .raw_eval import RAW_TO_GROUP


# ===================================================================
# Grouped (paired) bootstrap
#   이미지 대신 묶음(ID: 장면 그룹, OOD: 촬영 세션)을 복원 추출 → 같은 묶음의 이미지끼리 상관이 있어도 신뢰구간이 과소추정되지 않음
#   모든 모델에 같은 재표본을 써서(paired) 모델 간 차이의 신뢰구간도 계산
#   한 재표본 안에서 seed별 mIoU를 구한 뒤 seed 평균 → 표의 점추정(seed 평균)과 같은 정의
# ===================================================================
# ID 8개 클래스 → 6개 클래스 (Sidewalk, Roadway, Alley 합침, Table 3과 같은 정의)
ID_TO_6 = np.zeros((len(GROUP_NAMES), len(OOD_CLASS_NAMES)))

for i, name in enumerate(GROUP_NAMES):
    j = {"Background": 0, "Sidewalk": 1, "Roadway": 1, "Alley": 1, "Braille Block": 2,
         "Crosswalk": 3, "Bike Lane": 4, "Caution Zone": 5}[name]
    ID_TO_6[i, j] = 1

RAW_TO_8 = np.zeros((len(RAW_TO_GROUP), len(GROUP_NAMES)))
RAW_TO_8[np.arange(len(RAW_TO_GROUP)), RAW_TO_GROUP] = 1


def miou(cm: np.ndarray) -> np.ndarray:
    """(..., K, K) GT × 예측 → (...) mIoU. GT와 예측 모두 없는 클래스는 평균에서 제외"""

    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    union = cm.sum(-1) + cm.sum(-2) - tp

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.where(union > 0, tp / np.maximum(union, 1), np.nan), axis=-1)


def to_six(cm8: np.ndarray) -> np.ndarray:
    """(..., 8, 8) → (..., 6, 6): GT와 예측 모두 Sidewalk / Roadway / Alley 합침"""

    return np.einsum("gk,...gp,pl->...kl", ID_TO_6, cm8, ID_TO_6)


def load_id_counts(run_dir, split="test") -> (np.ndarray, np.ndarray):
    """evaluate_raw.py --per-image 결과 → (이미지 경로, (N, 8, 8) GT × 예측)"""

    with np.load(Path(run_dir) / f"{split}_raw_per_image.npz") as z:
        return z["images"], np.einsum("nrp,rg->ngp", z["counts"].astype(np.float64), RAW_TO_8)


def load_ood_counts(run_dir, ood_dir="ood_barrierfree") -> (List[str], np.ndarray):
    """evaluate_ood.py 결과 → (이미지별 세션, (N, 6, 6) GT × 예측). 예측 8개 클래스는 OOD 6개로 합침"""

    run_dir = Path(run_dir) / ood_dir

    with open(run_dir / "per_image.csv", encoding="utf-8") as f:
        sessions = [row["session"] for row in csv.DictReader(f)]

    with np.load(run_dir / "counts.npz") as z:
        cm = z["cm"].astype(np.float64) @ PRED_TO_OOD_MATRIX

    return sessions, cm


class GroupedBootstrap:
    """
    groups : 이미지별 묶음 이름 / 번호 (모든 모델이 같은 이미지 순서)
    models : {모델 이름: [seed별 (N, K, K) 카운트]}
    """

    def __init__(self, groups, n_boot=2000, seed=0):
        keys, self.inv = np.unique(np.asarray(groups), return_inverse=True)
        self.n_groups = len(keys)
        self.n_boot = n_boot

        # 각 반복에서 묶음이 뽑힌 횟수 (n_boot, n_groups)
        rng = np.random.default_rng(seed)
        self.weights = rng.multinomial(self.n_groups, np.full(self.n_groups, 1 / self.n_groups), size=n_boot).astype(float)

    def _per_group(self, cm: np.ndarray) -> np.ndarray:
        out = np.zeros((self.n_groups, *cm.shape[1:]))
        np.add.at(out, self.inv, cm)
        return out

    def run(self, models: Dict[str, List[np.ndarray]], reference: str) -> dict:
        """모델별 mIoU 점추정 / 신뢰구간, reference − 각 모델 차이의 신뢰구간과 P(차이 > 0)"""

        boot, result = {}, {}

        for name, runs in models.items():
            point, samples = [], []

            for cm in runs:
                grouped = self._per_group(cm)
                k = cm.shape[-1]

                point.append(miou(grouped.sum(0)))
                samples.append(miou((self.weights @ grouped.reshape(self.n_groups, -1)).reshape(self.n_boot, k, k)))

            boot[name] = np.mean(samples, axis=0)
            result[name] = {
                "miou_mean": float(np.mean(point)),
                "miou_std": float(np.std(point, ddof=1)),
                "seeds": [float(v) for v in point],
                "ci95": np.percentile(boot[name], [2.5, 97.5]).tolist(),
            }

        for name in models:
            if name == reference:
                continue

            diff = boot[reference] - boot[name]
            result[name]["diff_vs_reference"] = {
                "mean": float(result[reference]["miou_mean"] - result[name]["miou_mean"]),
                "ci95": np.percentile(diff, [2.5, 97.5]).tolist(),
                "p_positive": float((diff > 0).mean()),
            }

        return {"n_groups": self.n_groups, "n_boot": self.n_boot, "reference": reference, "models": result}


def scene_disjoint_subsets(models: Dict[str, List[np.ndarray]], nn_sim: np.ndarray, thresholds=(0.94, 0.92, 0.90)) -> list:
    """
    Sensitivity: 기준 분할(train 또는 val)에 비슷한 장면(유사도 ≥ threshold)이 있는 test 이미지를 빼고 다시 계산한 mIoU (seed 평균 ± 표준편차)
    nn_sim: test 이미지별 기준 분할에서 가장 비슷한 이미지와의 유사도
    빼는 이미지는 "흔한 장면"이기도 하므로 절대값 하락은 누수만의 효과가 아님 → 모델 순위 / 차이가 유지되는지를 봄
    """

    out = [{"threshold": None, "num_images": int(len(nn_sim)),
            "models": {name: _seed_stats([miou(cm.sum(0)) for cm in runs]) for name, runs in models.items()}}]

    for thr in thresholds:
        keep = nn_sim < thr
        out.append({"threshold": thr, "num_images": int(keep.sum()),
                    "models": {name: _seed_stats([miou(cm[keep].sum(0)) for cm in runs]) for name, runs in models.items()}})

    return out


def _seed_stats(values) -> dict:
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}
