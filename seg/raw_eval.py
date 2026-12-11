import json
from pathlib import Path

import numpy as np
import torch

from .labels import GROUP_NAMES, MERGED_CLASSES, N_CLASSES, RAW_LABELS, LabelEncoder
from .utils import tqdm


# ===================================================================
# 원본 라벨 단위 평가
#   통합 8클래스로 학습한 모델의 예측을 원본 22개 라벨 GT와 비교
#   → 예: Caution Zone에 합쳐진 계단 / 맨홀 / 가로수영역 / 배수구 / 보수구역을 각각 얼마나 Caution Zone으로 맞히는지
# ===================================================================
RAW_NAMES = list(RAW_LABELS)

# 원본 라벨 → 자기 자신만 담은 클래스 (LabelEncoder에 넘기면 RGB 마스크 → 원본 라벨 인덱스)
RAW_AS_CLASSES = {i: [name] for i, name in enumerate(RAW_NAMES)}

# 원본 라벨 인덱스 → 통합 클래스 인덱스
RAW_TO_GROUP = np.zeros(len(RAW_NAMES), dtype=np.int64)

for group_idx, names in MERGED_CLASSES.items():
    for name in names:
        RAW_TO_GROUP[RAW_NAMES.index(name)] = group_idx


def raw_encoder() -> LabelEncoder:
    """학습 때와 같은 RGB → 인덱스 변환이지만 원본 라벨을 합치지 않음 (정의에 없는 색은 background 0)"""

    return LabelEncoder(merged_classes=RAW_AS_CLASSES)


class RawConfusionEvaluator:
    """
    원본 라벨 GT(행, 22) × 모델 예측(열, 8) 픽셀 수 누적

    per_image=True면 이미지별 (N, 22, 8) 카운트를 돌려줌 (성공 / 실패 사례 선정용)
    """

    def __init__(self, device, amp=True):
        self.device = device
        self.amp = amp and device.type == "cuda"

    @torch.no_grad()
    def run(self, model, loader, desc="Raw", per_image=False) -> np.ndarray:
        model.eval()

        n_raw = len(RAW_NAMES)
        n_bins = n_raw * N_CLASSES
        counts = torch.zeros(n_bins, dtype=torch.int64, device=self.device)
        images = []

        for imgs, masks in tqdm(loader, desc=desc, leave=False):
            imgs = imgs.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)

            with torch.autocast(self.device.type, enabled=self.amp):
                pred = model(imgs).argmax(1)

            bins = masks * N_CLASSES + pred

            if per_image:
                # 이미지마다 bin 번호를 겹치지 않게 밀어서 한 번에 bincount
                offset = torch.arange(len(bins), device=self.device).view(-1, 1, 1) * n_bins
                batch = torch.bincount((bins + offset).flatten(), minlength=len(bins) * n_bins)
                images.append(batch.view(-1, n_raw, N_CLASSES).cpu())

            counts += torch.bincount(bins.flatten(), minlength=n_bins)

        if per_image:
            return torch.cat(images).numpy().astype(np.int32)

        return counts.view(n_raw, N_CLASSES).cpu().numpy()


# ===================================================================
# 결과 정리 / 저장
# ===================================================================
def summarize_raw(counts: np.ndarray) -> dict:
    """
    원본 라벨별:
        pixels      : GT 픽셀 수
        recall      : 소속 통합 클래스로 예측된 비율
        predicted_as: 예측 클래스별 비율
    """

    result = {}

    for i, name in enumerate(RAW_NAMES):
        total = int(counts[i].sum())
        ratio = counts[i] / total if total else np.full(N_CLASSES, np.nan)

        result[name] = {
            "group": GROUP_NAMES[RAW_TO_GROUP[i]],
            "pixels": total,
            "recall": float(ratio[RAW_TO_GROUP[i]]),
            "predicted_as": {g: float(r) for g, r in zip(GROUP_NAMES, ratio)},
        }

    return result


def save_raw_json(path, counts: np.ndarray, **extra):
    data = {
        **extra,
        "rows": "raw ground truth",
        "cols": "prediction",
        "raw_labels": RAW_NAMES,
        "pred_labels": GROUP_NAMES,
        "counts": counts.tolist(),
        "per_raw_label": summarize_raw(counts),
    }

    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
