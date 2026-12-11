import csv
import json
import math
import warnings
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .barrierfree import (OOD_CLASS_NAMES, OOD_CLASSES, OOD_DRAW_ORDER, OOD_SUBCLASSES, PRED_TO_OOD,
                          Sample, ood_annotations, session_key)
from .data import SegTransform
from .labels import GROUP_NAMES
from .utils import tqdm


SUBCLASS_NAMES = [sub for cls in OOD_CLASS_NAMES for sub in OOD_CLASSES[cls]]

N_OOD = len(OOD_CLASS_NAMES)    # GT 클래스 수 (6)
N_PRED = len(GROUP_NAMES)       # 모델 예측 클래스 수 (8)
N_SUB = len(SUBCLASS_NAMES)     # 하위 클래스 수 (비트마스크로 저장하므로 31개 이하)
assert N_SUB <= 31

SUB_CLASS_IDX = np.array([OOD_CLASS_NAMES.index(OOD_SUBCLASSES[sub]) for sub in SUBCLASS_NAMES])

# 모델 예측 8개 클래스 → OOD 6개 클래스로 합치는 행렬 (N_PRED, N_OOD)
PRED_TO_OOD_MATRIX = np.zeros((N_PRED, N_OOD))

for i, name in enumerate(GROUP_NAMES):
    PRED_TO_OOD_MATRIX[i, OOD_CLASS_NAMES.index(PRED_TO_OOD[name])] = 1


# ===================================================================
# GT 마스크 생성
# ===================================================================
def rasterize(sample: Sample, size: int):
    """
    라벨 polygon → (size, size) GT 마스크

    gt   : OOD 클래스 인덱스 (라벨 없는 픽셀 = background 0). OOD_DRAW_ORDER 순서로 그려서 겹치면 뒤 클래스 우선
    bits : 하위 클래스 비트마스크 (k번째 비트 = SUBCLASS_NAMES[k]).
           겹침 처리 후 GT가 해당 하위 클래스의 상위 클래스인 픽셀만 표시 → 하위 클래스별 recall 계산용

    좌표는 원본 크기 → size로 바로 축소해서 그림 (cv2 shift=4: 1/16 픽셀 정밀도)
    """

    scale = np.array([size / sample.width, size / sample.height]) * 16
    gt = np.zeros((size, size), dtype=np.uint8)
    sub_masks = {}

    annotations = ood_annotations(sample)

    for cls in OOD_DRAW_ORDER:
        cls_idx = OOD_CLASS_NAMES.index(cls)

        for ann in annotations:
            if OOD_SUBCLASSES[ann.category] != cls:
                continue

            pts = [np.round(ann.points * scale).astype(np.int32)]
            mask = sub_masks.setdefault(ann.category, np.zeros((size, size), dtype=np.uint8))

            cv2.fillPoly(gt, pts, cls_idx, shift=4)
            cv2.fillPoly(mask, pts, 1, shift=4)

    bits = np.zeros((size, size), dtype=np.int32)

    for sub, mask in sub_masks.items():
        k = SUBCLASS_NAMES.index(sub)
        visible = (mask > 0) & (gt == SUB_CLASS_IDX[k])
        bits |= visible.astype(np.int32) << k

    return gt, bits


class BarrierFreeOODDataset(Dataset):
    """이미지는 학습 평가와 같은 전처리(SegTransform, train=False), GT는 rasterize로 생성"""

    def __init__(self, samples: List[Sample], img_size: int):
        self.samples = samples
        self.img_size = img_size
        self.transform = SegTransform(img_size, train=False)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        image = Image.open(sample.image_path).convert("RGB")
        gt, bits = rasterize(sample, self.img_size)

        image, gt = self.transform(image, gt)  # gt는 이미 img_size라 NEAREST resize는 변화 없음

        return image, gt, torch.from_numpy(bits), idx


def build_ood_loader(samples: List[Sample], img_size: int, batch_size: int, workers: int) -> DataLoader:
    return DataLoader(
        BarrierFreeOODDataset(samples, img_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )


# ===================================================================
# 평가 (이미지별 픽셀 카운트 누적)
# ===================================================================
class OODEvaluator:
    """
    이미지별로 아래 카운트를 저장 (bootstrap에서 세션 단위로 다시 합치기 위해 이미지 단위로 보관)

    cm  : (N, N_OOD, N_PRED)  GT(OOD 6클래스) × 예측(모델 8클래스) 픽셀 수
    sub : (N, N_SUB, N_PRED)  하위 클래스 픽셀 × 예측(모델 8클래스) 픽셀 수
    """

    def __init__(self, device, amp=True):
        self.device = device
        self.amp = amp and device.type == "cuda"

    @torch.no_grad()
    def run(self, model, loader, desc="OOD") -> dict:
        model.eval()

        n = len(loader.dataset)
        cm = np.zeros((n, N_OOD, N_PRED), dtype=np.int64)
        sub = np.zeros((n, N_SUB, N_PRED), dtype=np.int64)

        for imgs, gts, bits, idxs in tqdm(loader, desc=desc, leave=False):
            imgs = imgs.to(self.device, non_blocking=True)
            gts = gts.to(self.device, non_blocking=True)
            bits = bits.to(self.device, non_blocking=True)

            with torch.autocast(self.device.type, enabled=self.amp):
                logits = model(imgs)

            preds = logits.argmax(dim=1)
            b = torch.arange(preds.shape[0], device=self.device).view(-1, 1, 1).expand_as(preds)
            n_b = preds.shape[0]

            # 1. GT × 예측 (이미지별)
            idx = (b * N_OOD + gts) * N_PRED + preds
            cm_b = torch.bincount(idx.flatten(), minlength=n_b * N_OOD * N_PRED).view(n_b, N_OOD, N_PRED)

            # 2. 하위 클래스 픽셀 × 예측 (이미지별)
            sub_b = torch.zeros(n_b, N_SUB, N_PRED, dtype=torch.int64, device=self.device)

            for k in range(N_SUB):
                m = ((bits >> k) & 1).bool()

                if m.any():
                    sub_b[:, k] = torch.bincount(b[m] * N_PRED + preds[m], minlength=n_b * N_PRED).view(n_b, N_PRED)

            idxs = idxs.numpy()
            cm[idxs] = cm_b.cpu().numpy()
            sub[idxs] = sub_b.cpu().numpy()

        return {"cm": cm, "sub": sub}


# ===================================================================
# 지표 계산
# ===================================================================
def to_ood(cm: np.ndarray) -> np.ndarray:
    """(..., N_OOD, N_PRED) → (..., N_OOD, N_OOD): 예측 8클래스를 OOD 6클래스로 합침"""

    return cm @ PRED_TO_OOD_MATRIX


def class_scores(cm6: np.ndarray) -> dict:
    """(..., N_OOD, N_OOD) confusion matrix → IoU / precision / recall (분모 0이면 NaN). 행 = GT, 열 = 예측"""

    tp = np.diagonal(cm6, axis1=-2, axis2=-1)
    gt_count = cm6.sum(-1)
    pred_count = cm6.sum(-2)

    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(gt_count + pred_count - tp > 0, tp / (gt_count + pred_count - tp), np.nan)
        precision = np.where(pred_count > 0, tp / pred_count, np.nan)
        recall = np.where(gt_count > 0, tp / gt_count, np.nan)

    return {"iou": iou, "precision": precision, "recall": recall, "miou": np.nanmean(iou, axis=-1)}


def subclass_recall(sub: np.ndarray) -> np.ndarray:
    """(..., N_SUB, N_PRED) → (..., N_SUB): 하위 클래스 픽셀을 자기 상위 클래스로 예측한 비율"""

    sub6 = sub @ PRED_TO_OOD_MATRIX
    correct = np.take_along_axis(sub6, np.broadcast_to(SUB_CLASS_IDX[:, None], sub6.shape[:-1] + (1,)), -1)[..., 0]
    total = sub6.sum(-1)

    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, correct / total, np.nan)


def session_bootstrap(cm: np.ndarray, sub: np.ndarray, sessions: List[str], n_boot=1000, seed=0) -> dict:
    """
    촬영 세션 단위 bootstrap: 세션을 복원 추출해서 픽셀 카운트를 다시 합친 뒤 지표 계산 → 2.5 / 97.5 percentile

    같은 세션의 이미지끼리는 상관이 있으므로 이미지(또는 픽셀)를 독립으로 보지 않는다.
    """

    keys, inv = np.unique(np.asarray(sessions), return_inverse=True)
    n_sess = len(keys)

    sess_cm = np.zeros((n_sess, N_OOD * N_PRED))
    sess_sub = np.zeros((n_sess, N_SUB * N_PRED))
    np.add.at(sess_cm, inv, cm.reshape(len(cm), -1))
    np.add.at(sess_sub, inv, sub.reshape(len(sub), -1))

    # 각 bootstrap 반복에서 세션이 뽑힌 횟수 (n_boot, n_sess)
    weights = np.random.default_rng(seed).multinomial(n_sess, np.full(n_sess, 1 / n_sess), size=n_boot).astype(float)

    boot = class_scores(to_ood((weights @ sess_cm).reshape(n_boot, N_OOD, N_PRED)))
    boot["subclass_recall"] = subclass_recall((weights @ sess_sub).reshape(n_boot, N_SUB, N_PRED))

    def ci(x):
        # 샘플이 매우 적은 하위 클래스는 일부 반복에서 아예 안 뽑혀 NaN → 경고 없이 NaN 처리
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanpercentile(x, [2.5, 97.5], axis=0)

    return {
        "n_sessions": n_sess,
        "n_boot": n_boot,
        **{key: ci(boot[key]) for key in ("iou", "precision", "recall", "miou", "subclass_recall")},
    }


# ===================================================================
# 결과 정리 / 저장
# ===================================================================
def _clean(v):
    v = float(v)
    return None if math.isnan(v) else round(v, 6)


def summarize(cm: np.ndarray, sub: np.ndarray, sessions: List[str], n_boot=1000, seed=0) -> dict:
    total_cm = cm.sum(0)
    total_sub = sub.sum(0)

    cm6 = to_ood(total_cm)
    scores = class_scores(cm6)
    recall_sub = subclass_recall(total_sub)
    ci = session_bootstrap(cm, sub, sessions, n_boot, seed)

    gt_pixels = total_cm.sum(1)
    images_with = (cm.sum(2) > 0).sum(0)

    per_class = {
        name: {
            "iou": _clean(scores["iou"][i]),
            "iou_ci95": [_clean(v) for v in ci["iou"][:, i]],
            "precision": _clean(scores["precision"][i]),
            "precision_ci95": [_clean(v) for v in ci["precision"][:, i]],
            "recall": _clean(scores["recall"][i]),
            "recall_ci95": [_clean(v) for v in ci["recall"][:, i]],
            "gt_pixel_ratio": _clean(gt_pixels[i] / gt_pixels.sum()),
            "images": int(images_with[i]),
        }
        for i, name in enumerate(OOD_CLASS_NAMES)
    }

    sub6 = total_sub @ PRED_TO_OOD_MATRIX
    per_subclass = {
        name: {
            "class": OOD_SUBCLASSES[name],
            "recall": _clean(recall_sub[k]),
            "recall_ci95": [_clean(v) for v in ci["subclass_recall"][:, k]],
            "pixels": int(total_sub[k].sum()),
            "images": int((sub[:, k].sum(1) > 0).sum()),
            # 이 하위 클래스 픽셀이 어떤 OOD 클래스로 예측됐는지 비율
            "predicted_as": {
                cls: _clean(sub6[k, j] / max(sub6[k].sum(), 1)) for j, cls in enumerate(OOD_CLASS_NAMES)
            },
        }
        for k, name in enumerate(SUBCLASS_NAMES)
    }

    return {
        "num_images": len(cm),
        "num_sessions": ci["n_sessions"],
        "bootstrap": {"unit": "session (region/collector/date)", "n_boot": n_boot, "seed": seed, "interval": "percentile 95%"},
        "miou": _clean(scores["miou"]),
        "miou_ci95": [_clean(v) for v in ci["miou"]],
        "pixel_acc": _clean(np.trace(cm6) / cm6.sum()),
        "per_class": per_class,
        "per_subclass": per_subclass,
        "confusion_matrix": {
            "rows": "ground_truth (OOD classes)",
            "labels": OOD_CLASS_NAMES,
            "counts": cm6.astype(np.int64).tolist(),
            "raw_prediction_labels": GROUP_NAMES,
            "counts_raw_prediction": total_cm.tolist(),  # 예측을 합치기 전 (GT 6 × 예측 8)
        },
    }


def format_table(summary: dict) -> str:
    rows = [f"{'Class':<26}{'IoU':>8}{'95% CI':>18}{'Prec':>8}{'Recall':>8}{'GT px%':>8}{'images':>8}", "-" * 84]

    for name, c in summary["per_class"].items():
        lo, hi = c["iou_ci95"]
        rows.append(f"{name:<26}{c['iou']:>8.4f}{f'[{lo:.4f}, {hi:.4f}]':>18}{c['precision']:>8.4f}"
                    f"{c['recall']:>8.4f}{c['gt_pixel_ratio'] * 100:>8.2f}{c['images']:>8}")

    lo, hi = summary["miou_ci95"]
    rows.append("-" * 84)
    rows.append(f"{'mIoU':<26}{summary['miou']:>8.4f}{f'[{lo:.4f}, {hi:.4f}]':>18}")
    rows.append(f"{'Pixel Acc':<26}{summary['pixel_acc']:>8.4f}")

    rows += ["", f"{'Subclass':<28}{'Recall':>8}{'95% CI':>18}{'images':>8}   predicted as (top)", "-" * 100]

    for name, s in summary["per_subclass"].items():
        lo, hi = s["recall_ci95"]
        ci_text = f"[{lo:.4f}, {hi:.4f}]" if lo is not None else "-"
        top = sorted(s["predicted_as"].items(), key=lambda x: -(x[1] or 0))[:3]
        top_text = ", ".join(f"{cls} {v:.2f}" for cls, v in top if v)
        recall = f"{s['recall']:.4f}" if s["recall"] is not None else "-"
        rows.append(f"  {name:<26}{recall:>8}{ci_text:>18}{s['images']:>8}   {top_text}")

    rows.append("")
    rows.append(f"#images {summary['num_images']}, #sessions {summary['num_sessions']} "
                f"(CI: session bootstrap x{summary['bootstrap']['n_boot']})")

    return "\n".join(rows)


def save_per_image_csv(path, samples: List[Sample], sessions: List[str], cm: np.ndarray, root: Path):
    """이미지별 클래스 IoU / 이미지 mIoU (실패 사례 찾기용). GT에 없고 예측에도 없는 클래스는 빈칸"""

    scores = class_scores(to_ood(cm))
    gt_pixels = cm.sum(2)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "label", "session", "miou"]
                        + [f"iou_{c}" for c in OOD_CLASS_NAMES] + [f"gt_px_{c}" for c in OOD_CLASS_NAMES])

        for i, sample in enumerate(samples):
            iou = ["" if math.isnan(v) else round(v, 4) for v in scores["iou"][i]]
            writer.writerow([sample.image_path.relative_to(root).as_posix(), sample.label_path.relative_to(root).as_posix(),
                             sessions[i], round(float(scores["miou"][i]), 4), *iou, *gt_pixels[i].tolist()])


def save_summary_json(path, summary: dict, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**extra, **summary}, indent=2, ensure_ascii=False))
