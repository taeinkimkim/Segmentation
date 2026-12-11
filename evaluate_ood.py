import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from seg.barrierfree import OOD_CLASS_NAMES, BarrierFreeDataset, session_key
from seg.barrierfree_filter import DatasetCleaner
from seg.config import Config
from seg.model import build_model
from seg.ood_eval import (OODEvaluator, build_ood_loader, format_table, save_per_image_csv, save_summary_json,
                          summarize)
from seg.visualize import plot_confusion_matrix


DATA_ROOT = "/media/taein/PortableSSD/TaeinKim/베리어프리존(장애물 없는 생활공간) 주행영상"


def parse_args():
    parser = argparse.ArgumentParser(description="베리어프리존 데이터셋 전체로 OOD 평가 (train.py 결과 폴더의 모델)")

    parser.add_argument("--run-dirs", nargs="+", required=True,
                        help="train.py 결과 폴더들 (config.json, best.pt 포함). 여러 개면 순서대로 평가")
    parser.add_argument("--checkpoint", default="best.pt",
                        help="각 run 폴더 안의 체크포인트 파일 이름")
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--roots", nargs="+", default=["Training", "Validation"],
                        help="data-root 아래에서 합칠 폴더들 (정제 규칙에 걸리는 이미지는 제외)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--n-boot", type=int, default=1000,
                        help="세션 단위 bootstrap 반복 횟수 (95% 신뢰구간)")
    parser.add_argument("--out-name", default="ood_barrierfree",
                        help="결과 저장 폴더 이름: <run-dir>/<out-name>/")
    parser.add_argument("--summary", default="",
                        help="여러 run 결과를 모은 CSV. 기본값: <첫 run-dir의 상위 폴더>/<out-name>_summary.csv")

    return parser.parse_args()


def load_samples(data_root: Path, roots):
    samples = []

    for root in roots:
        dataset = BarrierFreeDataset(data_root / root)
        targets = DatasetCleaner(dataset).targets
        samples += [s for i, s in enumerate(dataset.samples) if i not in targets]

    return samples


def load_model(run_dir: Path, checkpoint: str, device):
    cfg = Config.load(run_dir / "config.json")
    cfg.model.backbone_pretrained = False  # 체크포인트로 덮어쓰므로 사전학습 가중치 다운로드 불필요

    model = build_model(cfg.model, cfg.data.img_size).to(device)
    model.load_state_dict(torch.load(run_dir / checkpoint, map_location=device))

    return model, cfg


def write_summary(path: Path, results: dict):
    """run별 행 + 같은 구성(seed만 다른 run)끼리 평균 ± 표준편차 행"""

    header = ["run", "miou", "miou_ci_low", "miou_ci_high"] + [f"iou_{c}" for c in OOD_CLASS_NAMES]
    rows = []

    for run, s in results.items():
        rows.append([run, s["miou"], *s["miou_ci95"]] + [s["per_class"][c]["iou"] for c in OOD_CLASS_NAMES])

    groups = defaultdict(list)

    for run, s in results.items():
        groups[re.sub(r"_seed_\d+", "", run)].append(s)

    group_rows = []

    for name, ss in groups.items():
        if len(ss) < 2:
            continue

        values = [[s["miou"]] + [s["per_class"][c]["iou"] for c in OOD_CLASS_NAMES] for s in ss]
        mean, std = np.mean(values, axis=0), np.std(values, axis=0, ddof=1)
        group_rows.append([f"{name} (mean±std, n={len(ss)})", f"{mean[0]:.4f}±{std[0]:.4f}", "", ""]
                          + [f"{m:.4f}±{sd:.4f}" for m, sd in zip(mean[1:], std[1:])])

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows + group_rows)

    return group_rows


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 데이터 (모든 run이 같은 이미지 / GT 사용)
    samples = load_samples(data_root, args.roots)
    sessions = [session_key(s) for s in samples]
    print(f"OOD data: {len(samples)} images, {len(set(sessions))} sessions")

    evaluator = OODEvaluator(device)
    results = {}

    # 2. run별 평가
    for run_dir in map(Path, args.run_dirs):
        model, cfg = load_model(run_dir, args.checkpoint, device)
        loader = build_ood_loader(samples, cfg.data.img_size, args.batch_size, args.workers)
        evaluator.amp = cfg.train.amp and device.type == "cuda"

        print(f"\n=== {run_dir.name} | arch={cfg.model.arch} | img_size={cfg.data.img_size}")

        counts = evaluator.run(model, loader, desc=run_dir.name)
        summary = summarize(counts["cm"], counts["sub"], sessions, n_boot=args.n_boot)

        out_dir = run_dir / args.out_name
        save_summary_json(out_dir / "metrics.json", summary, run=run_dir.name, checkpoint=args.checkpoint,
                          data_root=str(data_root), roots=args.roots)
        save_per_image_csv(out_dir / "per_image.csv", samples, sessions, counts["cm"], data_root)
        np.savez_compressed(out_dir / "counts.npz", cm=counts["cm"], sub=counts["sub"])
        plot_confusion_matrix(summary["confusion_matrix"]["counts"], out_dir / "confusion_matrix.png",
                              names=OOD_CLASS_NAMES, title=f"OOD Confusion Matrix (mIoU {summary['miou']:.4f})")

        print(format_table(summary))
        print(f"Saved to {out_dir}")

        results[run_dir.name] = summary

    # 3. 여러 run 요약
    if len(results) > 1:
        summary_path = Path(args.summary or Path(args.run_dirs[0]).parent / f"{args.out_name}_summary.csv")
        group_rows = write_summary(summary_path, results)

        for row in group_rows:
            print(f"{row[0]}: mIoU {row[1]}")

        print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()


"""
실행 명령어 예시:
    python evaluate_ood.py --run-dirs trained_models/pt/effdet_seg_96_2_32_2_seed_42
    python evaluate_ood.py --run-dirs trained_models/pt/effdet_seg_96_2_32_2_seed_{17,42,73}
    python evaluate_ood.py --run-dirs trained_models/pt/{bisenetv1,pidnet_s,fast_scnn}_seed_42

결과 (run 폴더마다):
    <run-dir>/ood_barrierfree/metrics.json          클래스별 IoU / precision / recall + 95% CI, 하위 클래스별 recall, confusion matrix
    <run-dir>/ood_barrierfree/confusion_matrix.png  OOD 6클래스 confusion matrix (행 기준 정규화)
    <run-dir>/ood_barrierfree/per_image.csv         이미지별 IoU (실패 사례 찾기용)
    <run-dir>/ood_barrierfree/counts.npz            이미지별 픽셀 카운트 (재집계용)
"""
