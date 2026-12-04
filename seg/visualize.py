from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")  # 파일 저장 전용 (디스플레이 불필요)
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from .labels import COLOR_PALETTE, GROUP_NAMES  # noqa: E402


class Visualizer:
    """원본 / 정답 / 예측 / 오버레이 4장을 한 이미지로 저장"""

    TITLES = ["Image", "Ground Truth", "Prediction", "Overlay"]

    def __init__(self, out_dir, max_images: int):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.max_images = max_images
        self.count = 0

        self.legend = [
            mpatches.Patch(color=COLOR_PALETTE[i] / 255.0, label=name)
            for i, name in enumerate(GROUP_NAMES)
        ]

    @staticmethod
    def denormalize(img_tensor) -> np.ndarray:
        """normalize된 tensor(C,H,W) → uint8 이미지(H,W,C)"""

        img = img_tensor.cpu().float().permute(1, 2, 0).numpy()
        img = img * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)

        return (img.clip(0, 1) * 255).astype(np.uint8)

    def __call__(self, imgs, masks, logits):
        """Evaluator.run(on_batch=...) 콜백으로 사용"""

        preds = logits.argmax(1).cpu().numpy()
        masks = masks.cpu().numpy()

        for img_tensor, gt, pred in zip(imgs, masks, preds):
            if self.count >= self.max_images:
                return

            image = self.denormalize(img_tensor)
            save_path = self.out_dir / f"{self.count:04d}.png"

            self.save(image, gt, pred, save_path)
            self.count += 1

    def save(self, image, gt, pred, path):
        gt_rgb = COLOR_PALETTE[gt]
        pred_rgb = COLOR_PALETTE[pred]
        overlay = cv2.addWeighted(image, 0.7, pred_rgb, 0.3, 0)

        fig, axes = plt.subplots(1, 4, figsize=(24, 6))

        for ax, im, title in zip(axes, [image, gt_rgb, pred_rgb, overlay], self.TITLES):
            ax.imshow(im)
            ax.set_title(title)
            ax.axis("off")

        axes[-1].legend(
            handles=self.legend,
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            fontsize="small",
        )

        plt.tight_layout()
        plt.savefig(path, bbox_inches="tight")
        plt.close(fig)


def plot_confusion_matrix(counts, path, names=GROUP_NAMES, title="Confusion Matrix"):
    """행(GT) 기준으로 정규화한 confusion matrix 히트맵 저장 (대각선 = 클래스별 recall)"""

    cm = np.array(counts, dtype=np.float64)
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sum, out=np.zeros_like(cm), where=row_sum > 0)

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(names))
    ax.set_xticks(ticks, names, rotation=45, ha="right")
    ax.set_yticks(ticks, names)
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Ground Truth")
    ax.set_title(title)

    # 칸마다 비율 표시 (진한 칸은 흰 글씨)
    for i in ticks:
        for j in ticks:
            value = cm_norm[i, j]
            color = "white" if value > 0.5 else "black"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=color, fontsize=8)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
