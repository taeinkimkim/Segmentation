import json
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .labels import COLOR_PALETTE, GROUP_NAMES


# ===================================================================
# 논문 그림 공통 스타일
# ===================================================================
# 한 가지 색(파랑)의 연한 → 진한 순차 색상 (0에 가까울수록 배경색에 가깝게)
SEQUENTIAL_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)

TEXT_COLOR = "#1a1a1a"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.edgecolor": "#888888",
    "axes.labelcolor": TEXT_COLOR,
    "xtick.color": TEXT_COLOR,
    "ytick.color": TEXT_COLOR,
    "pdf.fonttype": 42,          # PDF 안의 글자를 편집 가능한 TrueType으로 저장
})


def _read(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_figure(fig, out_stem: Path, dpi=600):
    """같은 이름으로 PDF(벡터) + PNG 저장"""

    out_stem.parent.mkdir(parents=True, exist_ok=True)

    for ext in ("pdf", "png"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), dpi=dpi, bbox_inches="tight", pad_inches=0.02)

    plt.close(fig)


# ===================================================================
# Confusion matrix (seed 평균)
# ===================================================================
def seed_confusion(run_dirs: List[Path], split="test"):
    """
    seed마다 행(GT) 기준으로 정규화한 뒤 평균 / 표준편차(ddof=1)
    → 대각선 평균이 seed별 recall의 평균(Table 1의 Recall)과 같음
    """

    mats = []

    for run_dir in run_dirs:
        cm = _read(Path(run_dir) / f"{split}_metrics.json")["confusion_matrix"]
        assert cm["labels"] == GROUP_NAMES

        counts = np.asarray(cm["counts"], dtype=np.float64)
        mats.append(counts / counts.sum(1, keepdims=True))

    mats = np.stack(mats)

    return mats.mean(0), mats.std(0, ddof=1)


def plot_confusion_mean(mean: np.ndarray, names, out_stem: Path, width_in=6.3):
    """
    칸마다 seed 평균을 적은 정규화 confusion matrix (표준편차는 seed_confusion에서 따로 확인)
    width_in: 그림 폭 (인치). MDPI 본문 폭 기준 약 16 cm
    """

    n = len(names)
    fig, ax = plt.subplots(figsize=(width_in, width_in * 0.86))

    im = ax.imshow(mean, cmap=SEQUENTIAL_BLUE, vmin=0, vmax=1)

    # 칸 사이 흰 경계선
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=0)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xticks(np.arange(n), names, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(n), names)
    ax.set_xlabel("Predicted class", labelpad=6)
    ax.set_ylabel("Ground-truth class", labelpad=6)

    # 진한 칸은 흰 글씨
    for i in range(n):
        for j in range(n):
            color = "white" if mean[i, j] > 0.55 else TEXT_COLOR
            weight = "bold" if i == j else "normal"

            ax.text(j, i, f"{mean[i, j]:.4f}", ha="center", va="center", color=color,
                    fontsize=7.5, fontweight=weight)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0)

    save_figure(fig, out_stem)


# ===================================================================
# 성공 / 실패 사례 (원본 이미지 | GT | 예측)
# ===================================================================
# 클래스 색: labels.COLOR_PALETTE (학습 / 시각화 코드, 원고의 기존 그림과 같은 색). Background는 검은색
CLASS_COLORS = {name: "#%02x%02x%02x" % tuple(rgb) for name, rgb in zip(GROUP_NAMES, COLOR_PALETTE)}

DISPLAY_SIZE = (640, 360)   # (W, H) 그림에 넣을 크기 (원본 1920x1080과 같은 16:9)


# OOD 그림용: OOD 6개 클래스 ↔ 8개 클래스 번호 (색은 8개 클래스 팔레트 그대로)
def _ood_maps():
    from .barrierfree import OOD_CLASS_NAMES, PRED_TO_OOD

    # OOD 클래스 → 같은 색을 쓸 8개 클래스 (합친 노면 클래스는 Sidewalk 색)
    ood_to_group = np.array([GROUP_NAMES.index(n) for n in
                             ("Background", "Sidewalk", "Braille Block", "Crosswalk", "Bike Lane", "Caution Zone")])
    pred_to_ood = np.array([OOD_CLASS_NAMES.index(PRED_TO_OOD[n]) for n in GROUP_NAMES])

    return ood_to_group, pred_to_ood


OOD_TO_GROUP, PRED_TO_OOD_IDX = _ood_maps()

# OOD 그림 범례 (이름 → 색)
OOD_LEGEND = {
    "Background": CLASS_COLORS["Background"],
    "Sidewalk/Roadway/Alley": CLASS_COLORS["Sidewalk"],
    "Braille Block": CLASS_COLORS["Braille Block"],
    "Crosswalk": CLASS_COLORS["Crosswalk"],
    "Bike Lane": CLASS_COLORS["Bike Lane"],
    "Caution Zone": CLASS_COLORS["Caution Zone"],
}


def colorize(mask: np.ndarray) -> np.ndarray:
    """클래스 마스크 → 클래스 색으로 칠한 (H, W, 3) 이미지 (Background 검은색)"""

    return COLOR_PALETTE[mask]


class CasePredictor:
    """run 폴더의 모델로 이미지 1장씩 예측 (학습 / 평가와 같은 전처리)"""

    def __init__(self, run_dir, device="cuda", checkpoint="best.pt"):
        import torch

        from .config import Config
        from .data import SegTransform
        from .labels import LabelEncoder
        from .model import build_model

        self.torch = torch
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        cfg = Config.load(Path(run_dir) / "config.json")
        cfg.model.backbone_pretrained = False

        self.model = build_model(cfg.model, cfg.data.img_size).to(self.device).eval()
        self.model.load_state_dict(torch.load(Path(run_dir) / checkpoint, map_location=self.device))

        self.amp = cfg.train.amp and self.device.type == "cuda"
        self.transform = SegTransform(cfg.data.img_size, train=False)
        self.encoder = LabelEncoder()

        self.img_size = cfg.data.img_size

    def predict(self, image, gt):
        """PIL 이미지 + 클래스 마스크 → (표시용 이미지, GT, 예측) 모두 DISPLAY_SIZE"""

        from PIL import Image

        torch = self.torch

        x, _ = self.transform(image, gt)

        with torch.no_grad(), torch.autocast(self.device.type, enabled=self.amp):
            pred = self.model(x[None].to(self.device)).argmax(1)[0].cpu().numpy().astype(np.uint8)

        # 원본 비율로 표시 (마스크는 클래스 값이 섞이지 않도록 NEAREST)
        image = np.array(image.resize(DISPLAY_SIZE, Image.BILINEAR))
        gt = np.array(Image.fromarray(gt).resize(DISPLAY_SIZE, Image.NEAREST))
        pred = np.array(Image.fromarray(pred).resize(DISPLAY_SIZE, Image.NEAREST))

        return image, gt, pred

    def __call__(self, image_path, mask_path):
        """인도보행 영상 (ID): 이미지 / 색 마스크 경로 → (표시용 이미지, GT, 예측)"""

        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        gt = self.encoder(np.array(Image.open(mask_path).convert("RGB")))

        return self.predict(image, gt)

    def ood(self, sample):
        """
        베리어프리존 (OOD): barrierfree.Sample → (표시용 이미지, GT, 예측)

        GT는 OOD 평가와 같은 rasterize로 만들고, GT / 예측 모두 OOD 6개 클래스로 합친 뒤
        8개 클래스 번호로 되돌려서 같은 색으로 칠함 (Sidewalk / Roadway / Alley → Sidewalk 색)
        """

        from PIL import Image

        from .ood_eval import rasterize

        image = Image.open(sample.image_path).convert("RGB")
        gt, _ = rasterize(sample, self.img_size)

        image, gt, pred = self.predict(image, gt)

        return image, OOD_TO_GROUP[gt], OOD_TO_GROUP[PRED_TO_OOD_IDX[pred]]


def plot_cases(groups, out_stem: Path, width_in=6.7, per_row=2, legend=None):
    """
    groups: [(그룹 제목, [(image, gt, pred, 설명), ...]), ...]

    사례마다 원본 이미지 | GT | 예측 세 칸 (GT / 예측은 클래스 색, Background 검은색), 한 행에 사례 per_row개
    사례 번호는 (a1), (a2), ... (그룹 순서 알파벳 + 그룹 안 순서), 아래에 클래스 범례
    width_in: 그림 폭 (인치). MDPI 전체 폭 기준 약 17 cm
    legend: 범례 {이름: 색}. None이면 8개 클래스 (CLASS_COLORS)
    """

    import textwrap

    gap_case, gap_panel = 0.14, 0.03            # 사례 사이 / GT-예측 사이 간격 (인치)
    title_h, col_h, note_h, legend_h = 0.24, 0.17, 0.3, 0.32

    panel_w = (width_in - gap_case * (per_row - 1) - 2 * gap_panel * per_row) / (3 * per_row)
    panel_h = panel_w * DISPLAY_SIZE[1] / DISPLAY_SIZE[0]
    case_w = 3 * panel_w + 2 * gap_panel

    n_case_rows = [int(np.ceil(len(cases) / per_row)) for _, cases in groups]
    height = sum(title_h + col_h + n * (panel_h + note_h) for n in n_case_rows) + legend_h

    fig = plt.figure(figsize=(width_in, height))
    y = height                                   # 위에서부터 내려가며 배치 (인치)

    def axes(x, y0, w, h):
        return fig.add_axes([x / width_in, y0 / height, w / width_in, h / height])

    for g, (title, cases) in enumerate(groups):
        y -= title_h
        fig.text(0.5, (y + 0.05) / height, title, fontsize=9, color=TEXT_COLOR, ha="center", va="bottom")

        # 열 제목
        y -= col_h

        for k in range(per_row):
            x = k * (case_w + gap_case)

            for c, name in enumerate(("Image", "Ground truth", "Prediction")):
                fig.text((x + c * (panel_w + gap_panel) + panel_w / 2) / width_in, (y + 0.03) / height, name,
                         fontsize=6.8, color=TEXT_COLOR, ha="center", va="bottom")

        for start in range(0, len(cases), per_row):
            y -= panel_h

            for k, (image, gt, pred, note) in enumerate(cases[start:start + per_row]):
                x = k * (case_w + gap_case)

                for c, panel in enumerate((image, colorize(gt), colorize(pred))):
                    ax = axes(x + c * (panel_w + gap_panel), y, panel_w, panel_h)
                    ax.imshow(panel)
                    ax.set_axis_off()

                label = f"({chr(ord('a') + g)}{start + k + 1}) {note}".replace("Caution Zone", "Caution\u00a0Zone")
                text = textwrap.fill(label, width=int(case_w * 19))
                fig.text((x + case_w / 2) / width_in, (y - 0.03) / height, text, fontsize=6.8, color=TEXT_COLOR,
                         ha="center", va="top", multialignment="center", linespacing=1.15)

            y -= note_h

    # 범례
    from matplotlib.patches import Patch

    legend = legend or CLASS_COLORS
    handles = [Patch(facecolor=color, edgecolor="#888888", linewidth=0.3, label=name)
               for name, color in legend.items()]
    fig.legend(handles=handles, loc="lower center", ncol=len(legend), fontsize=7, frameon=False,
               handlelength=1.2, handletextpad=0.4, columnspacing=0.9, bbox_to_anchor=(0.5, 0.0))

    save_figure(fig, out_stem, dpi=400)
