import argparse
from pathlib import Path

from seg.barrierfree import BarrierFreeDataset
from seg.barrierfree_filter import DatasetCleaner
from seg.barrierfree_stats import BarrierFreeClassStats


DATA_ROOT = "/media/taein/PortableSSD/TaeinKim/베리어프리존(장애물 없는 생활공간) 주행영상"


def parse_args():
    parser = argparse.ArgumentParser(description="베리어프리존 데이터셋의 OOD 클래스 / 하위 클래스별 데이터 양 계산")

    parser.add_argument("--roots", nargs="+",
                        default=[f"{DATA_ROOT}/Training", f"{DATA_ROOT}/Validation"],
                        help="[원천]*, [라벨]* 폴더가 있는 데이터셋 폴더들. 2개 이상이면 합계 열도 출력")
    parser.add_argument("--clean", action="store_true",
                        help="clean_barrierfree.py의 삭제 규칙에 걸리는 이미지를 빼고 집계 (파일은 건드리지 않음)")
    parser.add_argument("--scale", type=float, default=0.25,
                        help="픽셀 비율 계산 시 이미지 축소 배율 (1.0이면 원본 해상도)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", default="",
                        help="기본값: manifests/barrierfree_class_stats_<폴더 이름들>[_clean].json")

    return parser.parse_args()


def main():
    args = parse_args()
    roots = [Path(root) for root in args.roots]
    suffix = "_clean" if args.clean else ""
    out = Path(args.out or f"manifests/barrierfree_class_stats_{'_'.join(r.name for r in roots)}{suffix}.json")

    counter = BarrierFreeClassStats(scale=args.scale, workers=args.workers)
    stats, all_counts, removed = {}, [], {}

    for root in roots:
        dataset = BarrierFreeDataset(root)
        samples = dataset.samples

        if args.clean:
            targets = DatasetCleaner(dataset).targets
            samples = [s for i, s in enumerate(samples) if i not in targets]
            removed[root.name] = len(targets)

        print(f"Counting {root.name} ({len(samples)} images)...")
        counts = counter.count(samples)

        stats[root.name] = BarrierFreeClassStats.aggregate(counts)
        all_counts += counts

    if len(roots) > 1:
        stats["total"] = BarrierFreeClassStats.aggregate(all_counts)

    BarrierFreeClassStats.save({"roots": [str(r) for r in roots], "clean": args.clean, "removed_by_rules": removed,
                                "scale": args.scale, "sets": stats}, out)

    print()
    print(BarrierFreeClassStats.format_table(stats))

    if args.clean:
        print(f"\nExcluded by cleaning rules: {removed}")

    print(f"Saved class stats to {out}")


if __name__ == "__main__":
    main()


"""
실행 명령어 예시:
    python barrierfree_class_stats.py                      # Training + Validation, 폴더별 + 합계
    python barrierfree_class_stats.py --clean              # 삭제 규칙에 걸리는 이미지 제외하고 집계
    python barrierfree_class_stats.py --roots "/media/taein/PortableSSD/TaeinKim/베리어프리존(장애물 없는 생활공간) 주행영상/Validation"
"""
