import json
import math
from pathlib import Path

import torch

from .labels import GROUP_NAMES


class SegMetrics:
    """confusion matrix를 누적해 pixel acc / 클래스별 IoU / mIoU 계산"""

    def __init__(self, n_classes: int, device="cpu"):
        self.n = n_classes
        self.cm = torch.zeros(n_classes, n_classes, dtype=torch.int64, device=device)

    def reset(self):
        self.cm.zero_()

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor):
        preds = logits.argmax(dim=1)

        # (정답, 예측) 쌍을 하나의 인덱스로 만들어 한 번에 카운트
        idx = targets.flatten() * self.n + preds.flatten()
        counts = torch.bincount(idx, minlength=self.n ** 2)

        self.cm += counts.view(self.n, self.n)

    def compute(self) -> dict:
        """
        confusion matrix: 행 = 정답(GT), 열 = 예측(Pred)

        IoU       = TP / (TP + FP + FN)
        Precision = TP / (TP + FP)   ← 예측한 것 중 맞은 비율 (열 합 기준)
        Recall    = TP / (TP + FN)   ← 정답 중 찾아낸 비율 (행 합 기준)
        """
        
        cm = self.cm.double()

        tp = cm.diag()
        gt_count = cm.sum(1)    # TP + FN
        pred_count = cm.sum(0)  # TP + FP
        union = gt_count + pred_count - tp

        iou = self._safe_div(tp, union)
        precision = self._safe_div(tp, pred_count)
        recall = self._safe_div(tp, gt_count)

        return {
            "pixel_acc": (tp.sum() / cm.sum().clamp(min=1)).item(),
            "miou": torch.nanmean(iou).item(),
            "mean_precision": torch.nanmean(precision).item(),
            "mean_recall": torch.nanmean(recall).item(),
            "iou": iou.tolist(),
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "confusion_matrix": self.cm.cpu().tolist(),
        }

    @staticmethod
    def _safe_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
        """분모가 0인 클래스는 NaN → 평균(mIoU 등)에서 제외"""

        nan = torch.full_like(num, float("nan"))
        return torch.where(den > 0, num / den.clamp(min=1), nan)

    @staticmethod
    def format_table(result: dict, names=GROUP_NAMES) -> str:
        line = "-" * 44

        rows = [f"{'Class':<14}{'IoU':>10}{'Precision':>10}{'Recall':>10}", line]

        for name, iou, prec, rec in zip(names, result["iou"], result["precision"], result["recall"]):
            rows.append(f"{name:<14}{iou:>10.4f}{prec:>10.4f}{rec:>10.4f}")

        rows.append(line)
        rows.append(
            f"{'Mean':<14}{result['miou']:>10.4f}"
            f"{result['mean_precision']:>10.4f}{result['mean_recall']:>10.4f}"
        )
        rows.append(f"{'Pixel Acc':<14}{result['pixel_acc']:>10.4f}")

        return "\n".join(rows)


# ===================================================================
# 결과 JSON 저장
# ===================================================================
def save_metrics_json(path, result: dict, names=GROUP_NAMES, **extra):
    """
    평가 결과를 JSON으로 저장

    {
      ...extra (epoch, checkpoint 등),
      "loss", "miou", "mean_precision", "mean_recall", "pixel_acc",
      "per_class": {"Sidewalk": {"iou", "precision", "recall"}, ...},
      "confusion_matrix": {
        "labels": [...], "rows": "ground_truth", "cols": "prediction",
        "counts": [[...]],       # 픽셀 수
        "normalized": [[...]]    # 행(GT) 기준 정규화 → 대각선 = recall
      }
    }

    분모가 0인 값(NaN)은 null로 저장한다.
    """

    def clean(v):
        return None if v is None or math.isnan(v) else round(v, 6)

    per_class = {
        name: {"iou": clean(iou), "precision": clean(prec), "recall": clean(rec)}
        for name, iou, prec, rec in zip(names, result["iou"], result["precision"], result["recall"])
    }

    counts = result["confusion_matrix"]
    normalized = [
        [clean(c / sum(row)) if sum(row) > 0 else None for c in row]
        for row in counts
    ]

    data = {
        **extra,
        "loss": clean(result.get("loss")),
        "miou": clean(result["miou"]),
        "mean_precision": clean(result["mean_precision"]),
        "mean_recall": clean(result["mean_recall"]),
        "pixel_acc": clean(result["pixel_acc"]),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(names),
            "rows": "ground_truth",
            "cols": "prediction",
            "counts": counts,
            "normalized": normalized,
        },
    }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
