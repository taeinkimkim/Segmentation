import argparse
from pathlib import Path
import torch

from seg.config import Config
from seg.data import build_loader
from seg.engine import Evaluator
from seg.manifest import Manifest
from seg.metrics import SegMetrics, save_metrics_json
from seg.model import build_model
from seg.visualize import Visualizer, plot_confusion_matrix


def parse_args():
    parser = argparse.ArgumentParser(description="Segmentation evaluation (train.py 결과 폴더의 config.json으로 모델 복원)")

    parser.add_argument("--run-dir", required=True,
                        help="train.py 결과 폴더 (config.json, manifest.json 포함)")
    parser.add_argument("--checkpoint", default="",
                        help="기본값: <run-dir>/best.pt")
    parser.add_argument("--manifest", default="",
                        help="기본값: <run-dir>/manifest.json (학습 때 사용한 분할)")
    parser.add_argument("--split", default="val", choices=["val", "test", "train"])
    parser.add_argument("--batch-size", type=int, default=0,
                        help="0이면 학습 설정값 사용")
    parser.add_argument("--save-vis", type=int, default=0,
                        help="저장할 시각화 이미지 수")

    return parser.parse_args()


def main():
    # 1. 설정 (학습 때 저장한 config.json 사용)
    args = parse_args()
    run_dir = Path(args.run_dir)

    cfg = Config.load(run_dir / "config.json")

    if args.batch_size:
        cfg.data.batch_size = args.batch_size

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. 데이터 (manifest의 분할 그대로 사용)
    manifest = Manifest.load(args.manifest or run_dir / "manifest.json")
    pairs = manifest.pairs(args.split, cfg.data.data_root)
    loader = build_loader(pairs, cfg.data, train=False)

    # 3. 모델 + 체크포인트
    cfg.model.backbone_pretrained = False  # 체크포인트로 덮어쓰므로 사전학습 가중치 다운로드 불필요
    model = build_model(cfg.model, cfg.data.img_size).to(device)

    ckpt = Path(args.checkpoint or run_dir / "best.pt")
    model.load_state_dict(torch.load(ckpt, map_location=device))

    print(f"Loaded {ckpt} | arch={cfg.model.arch} | split={args.split} ({len(pairs)} images) | device={device}")

    # 4. 평가
    vis = None
    if args.save_vis > 0:
        vis = Visualizer(run_dir / f"vis_{args.split}", args.save_vis)

    evaluator = Evaluator(device, amp=cfg.train.amp)
    result = evaluator.run(model, loader, desc=args.split, on_batch=vis)

    # 5. 결과 출력 / 저장
    print(f"Loss: {result['loss']:.4f}")
    print(SegMetrics.format_table(result))

    out_path = run_dir / f"{args.split}_metrics.json"
    save_metrics_json(out_path, result, checkpoint=str(ckpt), split=args.split)

    cm_path = run_dir / f"{args.split}_confusion_matrix.png"
    plot_confusion_matrix(
        result["confusion_matrix"], cm_path,
        title=f"{args.split} Confusion Matrix (mIoU {result['miou']:.4f})",
    )

    print(f"Saved metrics to {out_path}, confusion matrix to {cm_path}")
    if vis is not None:
        print(f"Saved visualizations to {vis.out_dir}")


if __name__ == "__main__":
    main()


"""
실행 명령어 예시:
    python evaluate.py --run-dir trained_models/pt/effdet_seg_96_2_32_2_seed_42
    python evaluate.py --run-dir trained_models/pt/effdet_seg_96_2_32_2_seed_42 --split test --save-vis 30
    python evaluate.py --run-dir trained_models/pt/pidnet_s_seed_17 --split test   # 비교 모델
"""
