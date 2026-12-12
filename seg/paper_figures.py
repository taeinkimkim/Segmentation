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
    ax.set_xlabel("P99 inference latency on Jetson Orin Nano (ms)", fontsize=9)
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
