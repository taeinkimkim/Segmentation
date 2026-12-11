import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from seg.barrierfree import BarrierFreeDataset
from seg.barrierfree_surface import UnlabeledSurfaceCleaner, UnlabeledSurfaceFinder, load_stats_csv, save_stats_csv


DATA_ROOT = "/media/taein/PortableSSD/TaeinKim/베리어프리존(장애물 없는 생활공간) 주행영상"


def parse_args():
    parser = argparse.ArgumentParser(description="베리어프리존 데이터셋에서 노면이 보이는데 노면 라벨이 없는 이미지 찾기 / 제거")

    parser.add_argument("--data-root", default=DATA_ROOT,
                        help="Training, Validation 폴더가 있는 데이터셋 폴더")
    parser.add_argument("--roots", nargs="+", default=["Training", "Validation"],
                        help="검사할 하위 폴더")
    parser.add_argument("--threshold", type=float, default=0.10,
                        help="노면 예측 중 라벨 없는 영역이 이미지의 이 비율 이상이면 제거 대상")
    parser.add_argument("--stats-dir", default="manifests",
                        help="이미지별 비율 CSV 저장 폴더 (barrierfree_surface_<root>.csv)")
    parser.add_argument("--recompute", action="store_true",
                        help="CSV가 있어도 SegFormer를 다시 실행")
    parser.add_argument("--apply", action="store_true",
                        help="실제로 <root>_removed 폴더로 이동 (생략하면 대상 수만 출력 / 목록 저장)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")

    return parser.parse_args()


def main():
    args = parse_args()
    finder = None

    for name in args.roots:
        root = Path(args.data_root) / name
        dataset = BarrierFreeDataset(root)
        csv_path = Path(args.stats_dir) / f"barrierfree_surface_{name}.csv"

        if csv_path.exists() and not args.recompute:
            stats = load_stats_csv(csv_path, dataset)
        else:
            finder = finder or UnlabeledSurfaceFinder(args.device)
            stats = finder.run(dataset.samples, args.batch_size, args.workers)
            save_stats_csv(csv_path, dataset, stats)
            print(f"Saved per-image ratios to {csv_path}")

        print(f"\n[{name}] unlabeled 비율 분포 ({len(dataset)}장)")
        print(format_distribution(stats["unlabeled"]))

        cleaner = UnlabeledSurfaceCleaner(dataset, stats, args.threshold)
        print(cleaner.summary())

        trash = root.with_name(f"{root.name}_removed")
        report = Path(f"manifests/barrierfree_removed_surface_{name}_{datetime.now():%Y%m%d_%H%M%S}.json")

        cleaner.save_report(report, applied=f"moved to {trash}" if args.apply else "dry-run")
        print(f"Saved target list to {report}")

        if args.apply:
            cleaner.apply(trash_dir=trash)
            print(f"Moved {len(cleaner.targets)} image-label pairs to {trash}")


def format_distribution(values: np.ndarray) -> str:
    lines = []

    for t in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30):
        n = int((values >= t).sum())
        lines.append(f"  >= {t:4.0%}: {n:>6} ({n / len(values):5.1%})")

    return "\n".join(lines)


if __name__ == "__main__":
    main()


"""
실행 명령어 예시:
    python find_unlabeled_surface.py                          # 비율 계산 + CSV 저장 + 대상 수 확인 (이동 안 함)
    python find_unlabeled_surface.py --threshold 0.15         # 저장된 CSV로 기준만 바꿔서 확인
    python find_unlabeled_surface.py --apply                  # <root>_removed 폴더로 이동

    # 되돌리기: 이동 목록은 manifests/barrierfree_removed_surface_<root>_<시각>.json에 기록됨
"""
