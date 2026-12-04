from pathlib import Path

import torch

from seg.config import Config
from seg.data import build_loader
from seg.engine import Evaluator, Trainer
from seg.labels import LabelEncoder, N_CLASSES
from seg.manifest import Manifest
from seg.metrics import SegMetrics, save_metrics_json
from seg.model import build_model
from seg.utils import count_params, get_logger, seed_everything
from seg.visualize import plot_confusion_matrix


def load_manifest(cfg, logger) -> Manifest:
    """
    run 폴더에 manifest.json 사본이 있으면(=resume) 그것을 사용하고,
    없으면 cfg.data.manifest를 읽어 run 폴더에 사본을 저장한다.
    → 원본 manifest가 나중에 바뀌어도 이 run이 쓴 분할은 그대로 남는다.
    """
    run_copy = cfg.run_dir / "manifest.json"
    src = run_copy if run_copy.exists() else Path(cfg.data.manifest)

    if not src.exists():
        raise FileNotFoundError(f"{src} not found. Run `python make_manifest.py` first.")

    manifest = Manifest.load(src)
    manifest.save(run_copy)

    logger.info(f"Manifest: {src} ({manifest.summary()})")

    return manifest


def main():
    # 1. 설정
    cfg = Config.from_args()
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(cfg.run_dir / "config.json")

    logger = get_logger(cfg.run_dir / "train.log")
    seed_everything(cfg.train.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Run dir: {cfg.run_dir} | device: {device}")

    # 2. 데이터
    manifest = load_manifest(cfg, logger)

    def pairs(split):
        return manifest.pairs(split, cfg.data.data_root)

    encoder = LabelEncoder()
    train_loader = build_loader(pairs("train"), cfg.data, train=True, encoder=encoder)
    val_loader = build_loader(pairs("val"), cfg.data, train=False, encoder=encoder)

    # 3. 모델
    model = build_model(cfg.model, cfg.data.img_size)
    logger.info(
        f"Model: EfficientDet-Seg ({cfg.model.backbone_name}), "
        f"{count_params(model):.2f}M params, {N_CLASSES} classes"
    )

    # 4. 학습
    trainer = Trainer(cfg, model, train_loader, val_loader, device, logger)

    if cfg.train.resume:
        trainer.resume(cfg.train.resume)

    trainer.fit()

    # 5. best 모델로 test split 최종 평가
    if pairs("test"):
        model.load_state_dict(torch.load(trainer.ckpt.best_path, map_location=device))
        test_loader = build_loader(pairs("test"), cfg.data, train=False, encoder=encoder)

        evaluator = Evaluator(device, amp=cfg.train.amp)
        result = evaluator.run(model, test_loader, desc="Test")

        logger.info("Test result (best.pt)\n" + SegMetrics.format_table(result))
        save_metrics_json(cfg.run_dir / "test_metrics.json", result, checkpoint=str(trainer.ckpt.best_path))
        plot_confusion_matrix(
            result["confusion_matrix"],
            cfg.run_dir / "test_confusion_matrix.png",
            title=f"Test Confusion Matrix (mIoU {result['miou']:.4f})",
        )


if __name__ == "__main__":
    main()


"""
실행 명령어 예시:
    python train.py \
        --no-hflip --no-color-jitter \
        --W-bifpn 96 --D-bifpn 2 \
        --W-class 32 --D-class 2 \
        --scheduler onecycle \
        --seed 42 \
        --run-name effdet_seg_no_aug_96_2_32_2_seed_42

    python train.py \
        --W-bifpn 96 --D-bifpn 2 \
        --W-class 32 --D-class 2 \
        --scheduler onecycle \
        --seed 42 \
        --run-name effdet_seg_96_2_32_2_seed_42

    python train.py \
        --no-hflip --no-color-jitter \
        --W-bifpn 96 --D-bifpn 2 \
        --W-class 32 --D-class 2 \
        --scheduler none \
        --seed 42 \
        --run-name effdet_seg_no_aug_96_2_32_2_no_sche_seed_42
"""
