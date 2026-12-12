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


# ===================================================================
# 정확도–지연시간 trade-off (mIoU vs Jetson P99 지연시간)
#   리뷰어 지적: 모든 점에 설정 라벨이 붙어 겹침 → baseline, 최종 모델, non-dominated 설정만 라벨
#   y: ID validation mIoU의 seed 평균 (ablation에서 설정을 validation으로 비교했으므로. 오차막대 = seed 표준편차, ddof=1)
#   x: Jetson Orin Nano TensorRT FP16 engine 실행 시간(compute)의 P99 (timing 세션 평균)
# ===================================================================
# 실험 그룹별 색 (Okabe–Ito, 색각이상 구분은 marker 모양으로 보완)
# 범례 이름에 바꾼 값(W, D)과 고정한 값을 Wb/Db/Wc/Dc 순서로 표시
TRADEOFF_GROUPS = {
    "BiFPN width varied (W/3/64/3)":           {"color": "#0072B2", "marker": "o"},
    "BiFPN depth varied (64/D/64/3)":          {"color": "#E69F00", "marker": "s"},
    "BiFPN depth varied (96/D/64/3)":          {"color": "#009E73", "marker": "^"},
    "Head width varied (64/3/W/3)":            {"color": "#56B4E9", "marker": "v"},
    "Head depth varied (64/3/64/D)":           {"color": "#D55E00", "marker": "P"},
    "Head width and depth varied (96/3/W/D)":  {"color": "#CC79A7", "marker": "D"},
}
GROUP_KEYS = list(TRADEOFF_GROUPS)


def tradeoff_group(cfg: str, baseline: str) -> str:
    """설정 문자열 'Wb/Db/Wc/Dc' → 실험 그룹 이름 (baseline이면 'Baseline')"""

    if cfg == baseline:
        return "Baseline"

    wb, db, wc, dc = (int(v) for v in cfg.split("/"))

    if (wc, dc) == (64, 3):                       # head 고정 → BiFPN을 바꾼 실험
        if db == 3:
            return GROUP_KEYS[0]
        return GROUP_KEYS[1] if wb == 64 else GROUP_KEYS[2]

    if (wb, db) == (64, 3):                       # BiFPN 고정(baseline) → head 한 축만 바꾼 실험
        return GROUP_KEYS[3] if dc == 3 else GROUP_KEYS[4]

    return GROUP_KEYS[5]                          # BiFPN 96/3에서 head width / depth를 함께 바꾼 실험


def seed_miou(run_dirs: List[Path], metrics_file="best_val_metrics.json"):
    """seed별 mIoU의 평균 / 표준편차(ddof=1). 기본: 학습 중 가장 좋은 epoch의 validation mIoU (run_ablation.py 요약과 같은 값)"""

    values = [_read(Path(d) / metrics_file)["miou"] for d in run_dirs]
    return float(np.mean(values)), float(np.std(values, ddof=1)), values


def latest_bench_latency(bench_dir: Path, model: str, key="compute_p99_ms"):
    """
    jetson_bench/<시각>_<split>/summary.csv 중 model 행이 있는 가장 최근 측정의 값
    (폴더 이름이 측정 시각이라 이름순 = 시간순)
    """

    import csv

    for run in sorted(Path(bench_dir).glob("*/summary.csv"), reverse=True):
        with open(run, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["model"] == model and row.get(key):
                    return float(row[key]), run.parent.name

    raise FileNotFoundError(f"{model}: {bench_dir} 안에 {key} 측정이 없음")


def non_dominated(points: dict) -> List[str]:
    """
    points: {설정: (지연시간, mIoU)}
    지연시간이 같거나 더 짧으면서 mIoU가 같거나 더 높은(둘 중 하나는 엄격히) 다른 설정이 없는 설정들 (지연시간 순)
    """

    front = []

    for k, (lat, acc) in points.items():
        dominated = any(l2 <= lat and a2 >= acc and (l2 < lat or a2 > acc)
                        for k2, (l2, a2) in points.items() if k2 != k)
        if not dominated:
            front.append(k)

    return sorted(front, key=lambda k: points[k][0])


def plot_tradeoff(rows: List[dict], baseline: str, selected: str, out_stem: Path, width_in=6.7,
                  label_offsets: dict = None, error_bars=False, ylabel="Validation mIoU"):
    """
    rows: [{"config": 'Wb/Db/Wc/Dc', "latency": ms, "miou": 평균, "miou_std": 표준편차}, ...]
    라벨은 baseline, 선택한 설정, non-dominated 설정에만 붙임
    label_offsets: {설정: (dx, dy, ha)} 라벨 위치 (point 단위). 없으면 점 오른쪽 위
    error_bars   : seed 표준편차 오차막대 (기본 끔: 점이 많으면 그림이 복잡해짐. 표준편차는 표에 있음)
    """

    from matplotlib.lines import Line2D

    label_offsets = label_offsets or {}
    points = {r["config"]: (r["latency"], r["miou"]) for r in rows}
    front = non_dominated(points)
    labeled = {baseline, selected, *front}

    fig, ax = plt.subplots(figsize=(width_in, width_in * 0.55))

    for r in rows:
        group = tradeoff_group(r["config"], baseline)
        style = {"color": TEXT_COLOR, "marker": "*"} if group == "Baseline" else TRADEOFF_GROUPS[group]
        size = 13 if group == "Baseline" else 7

        if error_bars:
            ax.errorbar(r["latency"], r["miou"], yerr=r["miou_std"], fmt="none", ecolor=style["color"],
                        elinewidth=0.8, capsize=2, alpha=0.35, zorder=2)

        ax.plot(r["latency"], r["miou"], linestyle="none", marker=style["marker"], markersize=size,
                color=style["color"], markeredgecolor="white", markeredgewidth=0.6, zorder=4)

    # non-dominated frontier (점 추정 기준)
    fx, fy = zip(*(points[k] for k in front))
    ax.plot(fx, fy, linestyle="--", color="#777777", linewidth=1.0, zorder=3)

    # 선택한 설정: 테두리 원
    sx, sy = points[selected]
    ax.plot(sx, sy, linestyle="none", marker="o", markersize=16, markerfacecolor="none",
            markeredgecolor=TEXT_COLOR, markeredgewidth=1.1, zorder=5)

    for k in labeled:
        dx, dy, ha = label_offsets.get(k, (7, 5, "left"))
        ax.annotate(k, points[k], xytext=(dx, dy), textcoords="offset points", fontsize=8.5, ha=ha, va="center",
                    fontweight="bold" if k == selected else "normal", color=TEXT_COLOR, zorder=6)

    ax.margins(x=0.04, y=0.08)
    ax.set_xlabel("P99 inference latency (ms)", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(length=0, labelsize=8.5)
    ax.grid(color="#e8e8e8", linewidth=0.6)
    ax.set_axisbelow(True)

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    # 범례: 왼쪽 열 = baseline + BiFPN 실험 + frontier, 오른쪽 열 = head 실험 + 선택한 설정 (matplotlib은 열 단위로 채움)
    def group_handle(name):
        st = TRADEOFF_GROUPS[name]
        return Line2D([], [], linestyle="none", marker=st["marker"], markersize=6.5, color=st["color"], label=name)

    handles = [Line2D([], [], linestyle="none", marker="*", markersize=11, color=TEXT_COLOR,
                      label=f"Baseline ({baseline})")]
    handles += [group_handle(name) for name in GROUP_KEYS[:3]]
    handles += [Line2D([], [], linestyle="--", color="#777777", linewidth=1.0, label="Non-dominated frontier")]
    handles += [group_handle(name) for name in GROUP_KEYS[3:]]
    handles += [Line2D([], [], linestyle="none", marker="o", markersize=11, markerfacecolor="none",
                       markeredgecolor=TEXT_COLOR, label="Selected configuration")]

    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8,
              frameon=False, handletextpad=0.4, columnspacing=2.5,
              title="Configuration: BiFPN width / BiFPN depth / head width / head depth", title_fontsize=8)

    save_figure(fig, out_stem)

    return front


# ===================================================================
# 모델 구조도 (Figure 1)
#   리뷰어 지적: 4개 scaling 변수(W_bifpn, D_bifpn, W_class, D_class)를 그림에 표시하고
#   BiFPN과 segmentation head를 구성 요소로 분명히 구분할 것
#   좌표는 인치 단위 (axes 좌표 = 그림 크기)
# ===================================================================
ARCH_VAR_COLOR = "#B03A2E"                      # scaling 변수 강조색
ARCH_EDGE = "#555555"
ARCH_TOPDOWN = "#0072B2"
ARCH_BOTTOMUP = "#D55E00"
ARCH_SKIP = "#009E73"                           # same-level skip connection (Okabe–Ito green)
ARCH_BG = {"backbone": "#EEF2F7", "proj": "#F4F4F4", "bifpn": "#FCF3E4", "head": "#F3EDF6"}

VAR = {                                         # 본문과 같은 이탤릭 수식 표기
    "Wb": r"$W_{bifpn}$", "Db": r"$D_{bifpn}$",
    "Wc": r"$W_{class}$", "Dc": r"$D_{class}$",
}


def _arrow(ax, p, q, color=ARCH_EDGE, lw=0.8, rad=0.0, shrink=0.0, head=5):
    from matplotlib.patches import FancyArrowPatch

    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=f"-|>,head_length={head * 0.08},head_width={head * 0.045}",
                                 connectionstyle=f"arc3,rad={rad}", color=color, linewidth=lw,
                                 shrinkA=shrink, shrinkB=shrink, mutation_scale=10, zorder=3))


def _box(ax, x, y, w, h, text="", fc="white", ec=ARCH_EDGE, fontsize=7, lw=0.8, ls="-", zorder=2, **kw):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec,
                                linewidth=lw, linestyle=ls, zorder=zorder))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=TEXT_COLOR,
                zorder=zorder + 1, linespacing=1.25, **kw)


def _region(ax, x, y, w, h, title, fc, title_bottom=False):
    """구성 요소 배경 (제목은 가운데 위, title_bottom이면 가운데 아래)"""

    _box(ax, x, y, w, h, fc=fc, ec="#BBBBBB", lw=0.6, zorder=0)
    from matplotlib import patheffects

    ty, va = (y + 0.07, "bottom") if title_bottom else (y + h - 0.07, "top")
    # bold는 이탤릭 수식과 굵기 차이가 커서, 보통 굵기에 얇은 외곽선만 더해 살짝 굵게
    ax.text(x + w / 2, ty, title, ha="center", va=va, fontsize=7.5, color=TEXT_COLOR, zorder=1,
            path_effects=[patheffects.withStroke(linewidth=0.35, foreground=TEXT_COLOR)])


def _repeat_bracket(ax, x0, x1, y, text, below=True):
    """가로 대괄호 + 반복 횟수 (예: × D_bifpn)"""

    d = -0.06 if below else 0.06
    ax.plot([x0, x0, x1, x1], [y - d, y, y, y - d], color=ARCH_VAR_COLOR, linewidth=0.9, zorder=3)
    ax.text((x0 + x1) / 2, y + (-0.04 if below else 0.04), text, ha="center", va="top" if below else "bottom",
            fontsize=7.5, color=ARCH_VAR_COLOR, zorder=3)


def _rich_text(ax, x, y, parts, ha="left", **kw):
    """색이 다른 조각들을 한 줄로 이어 씀 (parts: [(text, color), ...], 세로 기준선은 baseline)"""

    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    texts = [ax.text(0, y, t, color=c, ha="left", va="baseline", **kw) for t, c in parts]
    # 좌표 = 인치, 수식 조각은 오른쪽 여백이 있어서 살짝 당김
    widths = [t.get_window_extent(renderer).width / fig.dpi - (0.015 if t.get_text().endswith("$") else 0)
              for t in texts]
    x0 = {"left": x, "center": x - sum(widths) / 2, "right": x - sum(widths)}[ha]
    for t, w in zip(texts, widths):
        t.set_x(x0)
        x0 += w


def _image(ax, img, x, y, w, h, zorder=2, frame=True, interpolation="lanczos"):
    ax.imshow(img, extent=(x, x + w, y, y + h), aspect="auto", zorder=zorder, interpolation=interpolation)
    if frame:
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#666666", linewidth=0.6, zorder=zorder + 1))


def _fit_image(ax, img, cx, cy, max_w, max_h, zorder=2):
    """종횡비를 유지해서 (cx, cy) 중심, max_w × max_h 안에 그림 (투명 배경 그림용)"""

    h_px, w_px = img.shape[:2]
    scale = min(max_w / w_px, max_h / h_px)
    w, h = w_px * scale, h_px * scale
    # 투명 배경 그림은 lanczos를 쓰면 알파 가장자리에 링잉이 생겨서 bilinear
    _image(ax, img, cx - w / 2, cy - h / 2, w, h, zorder=zorder, frame=False, interpolation="bilinear")
    return w, h


def plot_architecture(image: np.ndarray, mask: np.ndarray, out_stem: Path, glasses: np.ndarray = None,
                      device: np.ndarray = None, n_classes=8, width_in=6.7):
    """
    EfficientDet-Seg 구조도 (Figure 1)
      위    : 사용 환경 (AI 안경 카메라 → Jetson Orin Nano) + 이 연구에서 바꾼 4개 scaling 축
      가운데: backbone → projection → BiFPN 한 층 → 예측 마스크
      아래  : 클래스 범례 + segmentation head 내부
    image / mask: 원본 비율(16:9)의 입력 이미지 / 예측 클래스 마스크 (모델에는 512 × 512로 resize해서 입력)
    glasses / device: 사용 환경 그림 (RGBA)
    """

    from matplotlib.patches import Circle, Rectangle

    height_in = 5.6
    fig = plt.figure(figsize=(width_in, height_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width_in)
    ax.set_ylim(0, height_in)
    ax.set_axis_off()

    levels = [2, 3, 4, 5, 6, 7]
    row = {k: 1.93 + (k - 2) * 0.36 for k in levels}            # P2 (아래) → P7 (위)
    reg_lo, reg_hi = row[2] - 0.5, row[7] + 0.47               # 가운데 구성 요소 배경 범위

    def subtitle(x, y, text):
        ax.text(x, y, text, ha="center", va="top", fontsize=6.2, style="italic", color="#555555", zorder=1,
                multialignment="center")

    # =========================== 위: 사용 환경 ===========================
    top_lo, top_hi = reg_hi + 0.1, height_in - 0.03
    _region(ax, 0.02, top_lo, 3.5, top_hi - top_lo, "Target system: AI glasses with edge inference", "#F6F8F6")

    cy = (top_lo + top_hi) / 2 - 0.08
    if glasses is not None:
        _fit_image(ax, glasses, 0.62, cy + 0.05, 1.0, 0.62)
    ax.text(0.62, top_lo + 0.08, "Forward-facing camera\n(pedestrian viewpoint)", ha="center", va="bottom",
            fontsize=6.3, linespacing=1.2)
    _arrow(ax, (1.2, cy + 0.05), (1.55, cy + 0.05), head=5)
    ax.text(1.375, cy + 0.12, "frames", ha="center", va="bottom", fontsize=6)
    if device is not None:
        _fit_image(ax, device, 2.0, cy + 0.05, 0.78, 0.55)
    ax.text(2.0, top_lo + 0.08, "Jetson Orin Nano\n(TensorRT, FP16)", ha="center", va="bottom",
            fontsize=6.3, linespacing=1.2)
    _arrow(ax, (2.45, cy + 0.05), (2.7, cy + 0.05), head=5)
    ax.text(3.08, cy + 0.05, "Per-frame\nsurface map\nfor navigation\nassistance", ha="center", va="center",
            fontsize=6.3, linespacing=1.2)

    # =========================== 위: scaling 축 ===========================
    sx = 3.62
    _region(ax, sx, top_lo, width_in - sx - 0.02, top_hi - top_lo, "Capacity allocation: Four scaling axes",
            "#FBF1F0")
    axes_rows = [
        (VAR["Wb"], "BiFPN width (channels)", "64, 96, 128, 160"),
        (VAR["Db"], "BiFPN depth (layers)", "1, 2, 3, 4, 5"),
        (VAR["Wc"], "Head width (channels)", "32, 64, 96, 128"),
        (VAR["Dc"], "Head depth (DSConv blocks)", "1, 2, 3, 4"),
    ]
    # 표: 기호 | 설명 | 값 (열 사이를 좁게, 가는 구분선)
    col_w = [0.5, 1.44, 0.84]
    tx0 = sx + (width_in - sx - 0.02) / 2 - sum(col_w) / 2
    cx = np.cumsum([tx0] + col_w)                              # 열 경계
    rh, ty_top = 0.16, top_hi - 0.22
    grid = dict(color="#C9B5B2", linewidth=0.5, zorder=1)
    for i, (sym, desc, values) in enumerate(axes_rows):
        yc = ty_top - (i + 0.5) * rh
        ax.text(cx[0] + 0.06, yc, sym, ha="left", va="center", fontsize=7.2, color=ARCH_VAR_COLOR)
        ax.text(cx[1] + 0.06, yc, desc, ha="left", va="center", fontsize=6.4)
        ax.text(cx[2] + 0.06, yc, values, ha="left", va="center", fontsize=6.4, color="#444444")
    for i in range(len(axes_rows) + 1):
        ax.plot([cx[0], cx[-1]], [ty_top - i * rh] * 2, **grid)
    for x_ in cx[1:-1]:
        ax.plot([x_, x_], [ty_top, ty_top - len(axes_rows) * rh], **grid)
    ty = ty_top - len(axes_rows) * rh
    ax.text(cx[0], ty - 0.13, "Notation: " + "/".join(VAR[k] for k in ("Wb", "Db", "Wc", "Dc")),
            ha="left", va="center", fontsize=6.3)
    ax.text(cx[0], ty - 0.3, "Baseline  64/3/64/3", ha="left", va="center", fontsize=6.3)
    ax.text(cx[-1], ty - 0.3, "Selected  96/3/32/1", ha="right", va="center", fontsize=6.5,
            fontweight="bold")

    # =========================== 가운데: 입력 ===========================
    iw = 1.06
    ih = iw * image.shape[0] / image.shape[1]
    ix, iy = 0.04, (row[3] + row[5]) / 2 - ih / 2
    _image(ax, image, ix, iy, iw, ih)
    ax.text(ix + iw / 2, iy - 0.06, "Input frame\n(resized to\n512 × 512)", ha="center", va="top", fontsize=6.5,
            linespacing=1.2)

    # =========================== 가운데: backbone ===========================
    bb_x = 1.38
    _region(ax, bb_x - 0.06, reg_lo, 0.98, reg_hi - reg_lo, "Backbone", ARCH_BG["backbone"])
    subtitle(bb_x + 0.43, reg_hi - 0.24, "ImageNet-\npretrained")
    _box(ax, bb_x, row[2] - 0.15, 0.3, row[5] - row[2] + 0.3, "EfficientNet-B0", fontsize=6.6, rotation=90)
    _arrow(ax, (ix + iw, iy + ih / 2), (bb_x, iy + ih / 2))
    strides = {2: 4, 3: 8, 4: 16, 5: 32}
    for k in (2, 3, 4, 5):
        ax.text(bb_x + 0.47, row[k], rf"$C_{k}$", ha="left", va="center", fontsize=7)
        ax.text(bb_x + 0.65, row[k], f"1/{strides[k]}", ha="left", va="center", fontsize=5.8, color="#666666")
        _arrow(ax, (bb_x + 0.3, row[k]), (bb_x + 0.46, row[k]), head=4)

    # =========================== 가운데: projection (P2–P7 입력) ===========================
    #   P2–P5: C2–C5의 1×1 projection, P6 = DSConv(P5, stride 2), P7 = DSConv(P6, stride 2)
    fp_x0, pj_x, pj_w = 2.42, 2.48, 0.5
    col_in = 3.3
    r = 0.068
    _region(ax, fp_x0, reg_lo, 1.08, reg_hi - reg_lo, "Projection", ARCH_BG["proj"])
    _rich_text(ax, fp_x0 + 0.54, reg_hi - 0.305, [(VAR["Wb"], ARCH_VAR_COLOR), (" channels", ARCH_VAR_COLOR)],
               ha="center", fontsize=6.2, style="italic")
    _box(ax, pj_x, row[2] - 0.14, pj_w, row[5] - row[2] + 0.28)
    ax.text(pj_x + pj_w / 2, (row[2] + row[5]) / 2, "1×1 Conv,\nBN, SiLU", ha="center", va="center",
            fontsize=6.2, linespacing=1.25, zorder=4)
    for k in (2, 3, 4, 5):
        _arrow(ax, (bb_x + 0.9, row[k]), (pj_x, row[k]), head=4)
    inp = {k: (col_in, row[k]) for k in levels}
    for k in levels:
        ax.add_patch(Circle(inp[k], r, fc="#E6E6E6", ec=ARCH_EDGE, linewidth=0.8, zorder=4))
        ax.text(col_in - r - 0.02, row[k] - 0.03, rf"$P_{k}$", ha="right", va="top", fontsize=6.8)
    for k in (2, 3, 4, 5):
        _arrow(ax, (pj_x + pj_w, row[k]), (col_in - r, row[k]), head=4)
    for k in (6, 7):                                           # P5 → P6 → P7 (순서대로 생성)
        bx, by, bh = pj_x, row[k] - 0.11, 0.22
        _box(ax, bx, by, pj_w, bh, "DSConv\nstride 2", fontsize=5.7)
        src = inp[k - 1]
        _arrow(ax, (src[0] - r * 0.7, src[1] + r * 0.7), (bx + pj_w * 0.62, by), rad=-0.25, head=3)
        _arrow(ax, (bx + pj_w, row[k]), (col_in - r, row[k]), head=4)

    # =========================== 가운데: BiFPN layer (top-down + bottom-up fusion 노드만 반복) ===========================
    bf_x0, bf_x1 = 3.57, 4.86
    col_td, col_bu = 3.9, 4.52
    _region(ax, bf_x0, reg_lo, bf_x1 - bf_x0, reg_hi - reg_lo, "BiFPN", ARCH_BG["bifpn"])
    subtitle((bf_x0 + bf_x1) / 2, reg_hi - 0.24, "bidirectional fusion")

    td = {k: (col_td, row[k]) for k in (2, 3, 4, 5, 6)}       # top-down: P6 → P2
    bu = {k: (col_bu, row[k]) for k in (3, 4, 5, 6, 7)}       # bottom-up: P3 → P7
    for pnt in [*td.values(), *bu.values()]:
        ax.add_patch(Circle(pnt, r, fc="white", ec=ARCH_EDGE, linewidth=0.8, zorder=4))
    ax.add_patch(Circle(td[2], r, fc="#FFE3B3", ec=ARCH_EDGE, linewidth=0.9, zorder=4))   # fused P2 → head

    sh = 6
    _arrow(ax, inp[7], td[6], ARCH_TOPDOWN, shrink=sh)
    for k in (6, 5, 4, 3):
        _arrow(ax, td[k], td[k - 1], ARCH_TOPDOWN, shrink=sh)
    for k in (2, 3, 4, 5, 6):
        _arrow(ax, inp[k], td[k], shrink=sh)
    _arrow(ax, td[2], bu[3], ARCH_BOTTOMUP, shrink=sh)
    for k in (3, 4, 5, 6):
        _arrow(ax, bu[k], bu[k + 1], ARCH_BOTTOMUP, shrink=sh)
        _arrow(ax, td[k], bu[k], shrink=sh)
        _arrow(ax, inp[k], bu[k], color=ARCH_SKIP, rad=-0.28, shrink=sh, lw=0.8)
    _arrow(ax, inp[7], bu[7], shrink=sh)

    _repeat_bracket(ax, col_td - 0.17, col_bu + 0.17, row[2] - 0.15, "× " + VAR["Db"] + " layers")
    ax.text((col_td + col_bu) / 2, row[2] - 0.42, "outputs feed the next layer", ha="center", va="center",
            fontsize=5.9, color=ARCH_VAR_COLOR)

    # =========================== 가운데: 출력 + 범례 ===========================
    mw = 1.5
    mh = mw * mask.shape[0] / mask.shape[1]
    mx, my = width_in - mw - 0.05, row[2] - 0.38
    _image(ax, colorize(mask), mx, my, mw, mh)
    ax.text(mx + mw / 2, my + mh + 0.05, "Predicted surface map " + r"$Y$", ha="center", va="bottom",
            fontsize=6.5)

    lx, ly, dy = 4.98, reg_hi - 0.1, 0.205
    legend_rows = [
        (ARCH_TOPDOWN, "Top-down: Nearest-neighbor\nUpsampling"),
        (ARCH_BOTTOMUP, "Bottom-up: 2×2 Max pooling"),
        (ARCH_EDGE, "Same-level input"),
        (ARCH_SKIP, "Same-level skip connection"),
    ]
    for i, (c, name) in enumerate(legend_rows):
        y = ly - i * dy - (0.04 if i else 0)
        _arrow(ax, (lx, y), (lx + 0.22, y), c, head=3)
        ax.text(lx + 0.28, y, name, ha="left", va="center", fontsize=6, linespacing=1.1)
    y = ly - len(legend_rows) * dy - 0.04
    ax.add_patch(Circle((lx + 0.11, y), r * 0.8, fc="#E6E6E6", ec=ARCH_EDGE, linewidth=0.7, zorder=4))
    ax.text(lx + 0.28, y, "Input level", ha="left", va="center", fontsize=6)
    y -= dy
    ax.add_patch(Circle((lx + 0.11, y), r * 0.8, fc="white", ec=ARCH_EDGE, linewidth=0.7, zorder=4))
    ax.text(lx + 0.28, y, "Fusion node: Fast normalized\nfusion + DSConv", ha="left", va="center",
            fontsize=6, linespacing=1.1)

    # =========================== 아래: head ===========================
    hd_x0, hd_y, hd_h = 2.6, 0.3, 0.52
    _region(ax, hd_x0 - 0.12, 0.03, width_in - hd_x0 + 0.1, 1.04,
            "Segmentation head  (on the fused " + r"$P_2^{out}$" + ", 1/4 resolution)", ARCH_BG["head"],
            title_bottom=True)
    # 블록 안에는 연산만, 각 블록의 출력 이름(위)과 shape(아래)은 블록 사이 화살표에 표기
    boxes = [
        ("1×1 Conv,\nBN, SiLU", 0.6),
        ("DSConv", 0.5),
        ("1×1 Conv", 0.52),
        ("Bilinear\nupsampling\n×4", 0.6),
    ]
    edge_labels = [
        (r"$F^{(0)}$", VAR["Wc"]),
        (r"$F^{(D_{class})}$", VAR["Wc"]),
        ("Logits", r"$K$"),
    ]
    gap = 0.58
    xs, x = [], hd_x0
    for text, w in boxes:
        _box(ax, x, hd_y, w, hd_h, text, fontsize=6.1)
        xs.append((x, w))
        x += w + gap
    ya = hd_y + hd_h / 2
    for ((x0, w0), (x1, _)), (name, shape) in zip(zip(xs, xs[1:]), edge_labels):
        _arrow(ax, (x0 + w0, ya), (x1, ya), head=4)
        xm = (x0 + w0 + x1) / 2
        ax.text(xm, ya + 0.04, name, ha="center", va="bottom", fontsize=6.4)
        ax.text(xm, ya - 0.04, "128 × 128", ha="center", va="top", fontsize=5.8, color="#444444")
        _rich_text(ax, xm, ya - 0.235, [("× ", "#444444"), (shape, ARCH_VAR_COLOR if shape != r"$K$" else "#444444")],
                   ha="center", fontsize=5.8)
    dsx, dsw = xs[1]
    _repeat_bracket(ax, dsx, dsx + dsw, hd_y + hd_h + 0.08, "× " + VAR["Dc"], below=False)

    p2x, p2y = td[2]
    ymid = (reg_lo + 1.07) / 2
    elbow = bf_x1 + 0.08
    ax.plot([p2x + r, elbow, elbow, hd_x0 + 0.4], [p2y, p2y, ymid, ymid], color=ARCH_EDGE, linewidth=0.8,
            zorder=3)
    _arrow(ax, (hd_x0 + 0.4, ymid), (hd_x0 + 0.4, hd_y + hd_h), head=4)
    ax.text(hd_x0 + 0.48, ymid + 0.03, "fused " + r"$P_2^{out}$" + " of the last BiFPN layer", ha="left",
            va="bottom", fontsize=6.2)
    ux, uw = xs[-1]
    _arrow(ax, (ux + uw / 2, hd_y + hd_h), (ux + uw / 2, my), head=4)
    ym = (1.07 + my) / 2 + 0.03                       # head 영역 위, 지도 아래 사이
    ax.text(ux + uw / 2 - 0.06, ym + 0.02, r"$Y$", ha="right", va="bottom", fontsize=6.4)
    ax.text(ux + uw / 2 - 0.06, ym - 0.02, "512 × 512 × " + r"$K$", ha="right", va="top", fontsize=5.8,
            color="#444444")

    # =========================== 아래: 클래스 범례 ===========================
    _region(ax, 0.02, 0.03, hd_x0 - 0.2, 1.04, "Surface classes", "#FFFFFF")
    names = list(CLASS_COLORS)
    for i, name in enumerate(names):
        cx_, cy_ = 0.12 + (i // 4) * 1.12, 0.78 - (i % 4) * 0.17
        ax.add_patch(Rectangle((cx_, cy_ - 0.05), 0.14, 0.1, fc=CLASS_COLORS[name], ec="#888888", lw=0.3, zorder=2))
        ax.text(cx_ + 0.2, cy_, name, ha="left", va="center", fontsize=6.2)

    save_figure(fig, out_stem)
