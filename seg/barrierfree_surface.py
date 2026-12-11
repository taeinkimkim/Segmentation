import csv
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .barrierfree import OOD_SUBCLASSES, BarrierFreeDataset, Sample
from .barrierfree_filter import DatasetCleaner, RemoveRule
from .utils import tqdm


# ===================================================================
# 노면 라벨 누락 검출
#   외부 모델(Cityscapes로 학습된 SegFormer)이 노면(road / sidewalk)으로 본 픽셀 중
#   바닥 계열 라벨이 하나도 칠해져 있지 않은 픽셀의 비율로 "노면인데 어노테이션이 없는" 이미지를 찾음
#
#   논문에서 비교하는 모델(EffDet-Seg, 베이스라인)로 거르면 그 모델에 유리하게 데이터가 골라지므로
#   비교 대상과 무관한 모델을 사용함
# ===================================================================
SURFACE_MODEL = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
SURFACE_LABELS = ("road", "sidewalk")

# 바닥을 덮는 라벨: 이 영역은 노면이 다른 이름으로라도 라벨링된 것으로 보고 누락으로 세지 않음
#   OOD 클래스의 하위 클래스 전부 + OOD 평가에는 안 쓰지만 바닥 위에 칠해지는 라벨
#   (포장도로/보도블럭의 상태 속성 라벨은 노면 라벨 자체가 아니므로 넣지 않음)
GROUND_CATEGORIES = set(OOD_SUBCLASSES) | {
    "parkspace",                                    # 주차공간
    "ramp_no", "ramp_yes", "steepramp",             # 경사로
    "flowerbed", "weed",                            # 화단, 잡초
    "outcurb_rectangle", "outcurb_rectangle_broken",
    "outcurb_slide", "outcurb_slide_broken",        # 연석
    "sidegap_out", "enterrail", "fireshutter",      # 문턱, 출입문 레일, 방화셔터 바닥홈
    "bump_zigzag", "restspace", "braille_sign",     # 지그재그형 도로, 휴식참, 바닥 장애인 표시
}

INPUT_SIZE = (1024, 576)        # (W, H) SegFormer 입력. 1920x1080과 같은 16:9
OUTPUT_SIZE = (256, 144)        # SegFormer 출력은 입력의 1/4

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def ground_mask(sample: Sample, size=OUTPUT_SIZE) -> np.ndarray:
    """바닥 계열 라벨이 칠해진 영역 (H, W) bool. rectangle(주차공간 등의 bbox)도 영역으로 포함"""

    w, h = size
    scale = np.array([w / sample.width, h / sample.height]) * 16
    mask = np.zeros((h, w), dtype=np.uint8)

    for ann in sample.annotations:
        if ann.category not in GROUND_CATEGORIES:
            continue

        pts = np.round(ann.points * scale).astype(np.int32)

        if ann.kind == "rectangle":
            cv2.rectangle(mask, tuple(pts[0]), tuple(pts[1]), 1, thickness=-1, shift=4)
        else:
            cv2.fillPoly(mask, [pts], 1, shift=4)

    return mask > 0


class SurfaceDataset(Dataset):
    def __init__(self, samples: List[Sample]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        image = Image.open(sample.image_path)
        image.draft("RGB", (INPUT_SIZE[0], INPUT_SIZE[1]))  # JPEG를 디코딩 단계에서 축소 (속도)
        image = np.asarray(image.convert("RGB").resize(INPUT_SIZE, Image.BILINEAR), dtype=np.float32) / 255

        image = torch.from_numpy(((image - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1))

        return image, torch.from_numpy(ground_mask(sample)), idx


# ===================================================================
# 이미지별 노면 / 누락 비율 계산
# ===================================================================
class UnlabeledSurfaceFinder:
    """
    이미지마다 아래 값을 계산 (모두 이미지 전체 픽셀 대비 비율)

    surface   : SegFormer가 노면(road, sidewalk)으로 예측한 비율
    labeled   : 바닥 계열 라벨이 칠해진 비율
    unlabeled : 노면으로 예측됐지만 바닥 계열 라벨이 없는 비율  ← 누락 판단 기준
    """

    def __init__(self, device, model_name=SURFACE_MODEL, amp=True):
        from transformers import SegformerForSemanticSegmentation

        self.device = torch.device(device)
        self.amp = amp and self.device.type == "cuda"

        self.model = SegformerForSemanticSegmentation.from_pretrained(model_name).to(self.device).eval()

        label2id = self.model.config.label2id
        self.surface_ids = torch.tensor([label2id[name] for name in SURFACE_LABELS], device=self.device)

    @torch.no_grad()
    def predict_surface(self, images: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) → (B, h, w) bool 노면 마스크 (OUTPUT_SIZE)"""

        with torch.autocast(self.device.type, enabled=self.amp):
            logits = self.model(pixel_values=images.to(self.device, non_blocking=True)).logits

        logits = F.interpolate(logits.float(), size=OUTPUT_SIZE[::-1], mode="bilinear", align_corners=False)

        return torch.isin(logits.argmax(1), self.surface_ids)

    def run(self, samples: List[Sample], batch_size=32, workers=8) -> Dict[str, np.ndarray]:
        loader = DataLoader(SurfaceDataset(samples), batch_size=batch_size, num_workers=workers, pin_memory=True)

        stats = {key: np.zeros(len(samples), dtype=np.float32) for key in ("surface", "labeled", "unlabeled")}

        for images, ground, idx in tqdm(loader, desc="Surface check"):
            surface = self.predict_surface(images)
            ground = ground.to(self.device)

            stats["surface"][idx] = surface.float().mean((1, 2)).cpu().numpy()
            stats["labeled"][idx] = ground.float().mean((1, 2)).cpu().numpy()
            stats["unlabeled"][idx] = (surface & ~ground).float().mean((1, 2)).cpu().numpy()

        return stats


# ===================================================================
# 결과 저장 / 불러오기
# ===================================================================
STAT_KEYS = ("surface", "labeled", "unlabeled")


def save_stats_csv(path, dataset: BarrierFreeDataset, stats: Dict[str, np.ndarray]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label"] + list(STAT_KEYS))

        for i, sample in enumerate(dataset.samples):
            rel = sample.label_path.relative_to(dataset.root).as_posix()
            writer.writerow([rel] + [f"{stats[key][i]:.5f}" for key in STAT_KEYS])


def load_stats_csv(path, dataset: BarrierFreeDataset) -> Dict[str, np.ndarray]:
    """저장해 둔 CSV를 현재 dataset 순서에 맞춰 읽음 (CSV에 없는 sample이 있으면 에러)"""

    with Path(path).open(encoding="utf-8") as f:
        rows = {row["label"]: row for row in csv.DictReader(f)}

    stats = {key: np.zeros(len(dataset), dtype=np.float32) for key in STAT_KEYS}

    for i, sample in enumerate(dataset.samples):
        row = rows[sample.label_path.relative_to(dataset.root).as_posix()]

        for key in STAT_KEYS:
            stats[key][i] = float(row[key])

    return stats


# ===================================================================
# 제거: DatasetCleaner의 이동 / 보고서 / 복구 기능을 그대로 사용
# ===================================================================
class UnlabeledSurfaceCleaner(DatasetCleaner):
    """unlabeled 비율이 threshold 이상인 이미지를 제거 대상으로 지정"""

    def __init__(self, dataset: BarrierFreeDataset, stats: Dict[str, np.ndarray], threshold: float):
        self.stats = stats
        self.threshold = threshold

        rule = RemoveRule(
            name="unlabeled_surface",
            description=f"SegFormer 노면 예측 중 바닥 라벨이 없는 영역이 이미지의 {threshold:.0%} 이상",
        )

        super().__init__(dataset, rules=[rule])

    def find(self) -> Dict[int, List[str]]:
        flagged = np.flatnonzero(self.stats["unlabeled"] >= self.threshold)

        return {int(i): [self.rules[0].name] for i in flagged}
