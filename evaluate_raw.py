import argparse
from pathlib import Path

import numpy as np
import torch

from seg.config import Config
from seg.data import build_loader
from seg.manifest import Manifest
from seg.model import build_model
from seg.raw_eval import RAW_TO_GROUP, RawConfusionEvaluator, raw_encoder, save_raw_json
from seg.labels import N_CLASSES


def parse_args():
    parser = argparse.ArgumentParser(description="원본 22개 라벨 단위 평가 (통합 클래스 안의 하위 라벨별 recall)")

    parser.add_argument("--run-dirs", nargs="+", required=True,
                        help="train.py 결과 폴더들 (config.json + best.pt, manifest.json이 없으면 config의 manifest 사용)")
    parser.add_argument("--checkpoint", default="best.pt",
                        help="run 폴더 안의 체크포인트 파일 이름")
    parser.add_argument("--split", default="test", choices=["val", "test", "train"])
    parser.add_argument("--per-image", action="store_true",
                        help="이미지별 (N, 22, 8) 카운트를 <run-dir>/<split>_raw_per_image.npz로 저장 (사례 선정 / grouped bootstrap용)")
    parser.add_argument("--data-root", default=None,
                        help="데이터 폴더 (다른 PC에서 학습한 run처럼 config.json의 data_root가 이 PC와 다를 때)")

    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for run_dir in map(Path, args.run_dirs):
        # 1. 설정 / 데이터 (학습 때 분할 그대로, GT는 원본 라벨 인덱스)
        cfg = Config.load(run_dir / "config.json")
        # 내려받은 체크포인트처럼 run 폴더에 manifest.json이 없으면 config.json의 manifest (repo의 manifests/)
        manifest_path = run_dir / "manifest.json" if (run_dir / "manifest.json").exists() else cfg.data.manifest
        pairs = Manifest.load(manifest_path).pairs(args.split, args.data_root or cfg.data.data_root)
        loader = build_loader(pairs, cfg.data, train=False, encoder=raw_encoder())

        # 2. 모델
        cfg.model.backbone_pretrained = False
        model = build_model(cfg.model, cfg.data.img_size).to(device)

        ckpt = run_dir / args.checkpoint
        model.load_state_dict(torch.load(ckpt, map_location=device))

        # 3. 평가
        evaluator = RawConfusionEvaluator(device, amp=cfg.train.amp)

        if args.per_image:
            per_image = evaluator.run(model, loader, desc=run_dir.name, per_image=True)
            out = run_dir / f"{args.split}_raw_per_image.npz"

            np.savez_compressed(out, counts=per_image, images=np.array([str(img) for img, _ in pairs]))
            print(f"{run_dir.name}: {len(pairs)} images → {out}")
            continue

        counts = evaluator.run(model, loader, desc=run_dir.name)

        # 원본 라벨 행을 통합 클래스로 합친 값이 기존 {split}_metrics.json의 confusion matrix와 같아야 함
        merged = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
        np.add.at(merged, RAW_TO_GROUP, counts)

        out = run_dir / f"{args.split}_raw_metrics.json"
        save_raw_json(out, counts, checkpoint=str(ckpt), split=args.split, merged_counts=merged.tolist())

        print(f"{run_dir.name}: {len(pairs)} images → {out}")


if __name__ == "__main__":
    main()


"""
실행 명령어 예시:
    python evaluate_raw.py --run-dirs trained_models/pt/patience3/effdet_seg_96_3_32_1_seed_{17,42,73} \
                                      trained_models/pt/patience3/effdet_seg_64_3_64_3_seed_{17,42,73}
    python evaluate_raw.py --run-dirs trained_models/pt/patience3/pidnet_s_seed_17 --split val

    # 이미지별 카운트 (성공 / 실패 사례 선정용)
    python evaluate_raw.py --run-dirs trained_models/pt/patience3/effdet_seg_96_3_32_1_seed_73 --per-image
"""
