import argparse
from datetime import datetime
from pathlib import Path

from seg.barrierfree import BarrierFreeDataset
from seg.barrierfree_filter import DatasetCleaner


def parse_args():
    parser = argparse.ArgumentParser(description="베리어프리존 데이터셋에서 라벨 규칙에 맞지 않는 이미지-라벨 쌍 제거")

    parser.add_argument("--root",
                        default="/media/taein/PortableSSD/TaeinKim/베리어프리존(장애물 없는 생활공간) 주행영상/Validation",
                        help="[원천]*, [라벨]* 폴더가 있는 데이터셋 폴더")
    parser.add_argument("--apply", action="store_true",
                        help="실제로 제거 (생략하면 대상 목록만 출력 / 저장)")
    parser.add_argument("--delete", action="store_true",
                        help="--apply와 함께: 이동 대신 영구 삭제")
    parser.add_argument("--trash", default="",
                        help="제거한 파일을 옮길 폴더. 기본값: <root>_removed")
    parser.add_argument("--restore", action="store_true",
                        help="반대로 동작: 제거 폴더(--trash)에서 현재 규칙에 안 걸리는 쌍을 --root로 되돌림 (--apply 필요)")
    parser.add_argument("--report", default="",
                        help="제거 대상 목록 JSON. 기본값: manifests/barrierfree_removed_<root 이름>_<실행 시각>.json")

    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.root)
    trash = Path(args.trash or root.with_name(f"{root.name}_removed"))
    # 같은 폴더에 여러 번 실행해도 이전 제거 기록이 덮어써지지 않도록 실행 시각을 붙임
    report = Path(args.report or f"manifests/barrierfree_removed_{root.name}_{datetime.now():%Y%m%d_%H%M%S}.json")

    if args.delete and not args.apply:
        raise SystemExit("--delete is only used together with --apply.")

    if args.restore:
        restore(trash, root, apply=args.apply)
        return

    dataset = BarrierFreeDataset(root)
    cleaner = DatasetCleaner(dataset)

    print(cleaner.summary())

    if not args.apply:
        cleaner.save_report(report, applied="dry-run")
        print(f"\nSaved target list to {report}")
        print("Dry run only. Add --apply to move the files (or --apply --delete to delete them).")
        return

    cleaner.save_report(report, applied="delete" if args.delete else f"moved to {trash}")
    cleaner.apply(trash_dir=trash, delete=args.delete)

    action = "Deleted" if args.delete else f"Moved to {trash}:"
    print(f"\n{action} {len(cleaner.targets)} image-label pairs")
    print(f"Saved removed list to {report}")


def restore(trash: Path, root: Path, apply: bool):
    """규칙을 바꾼 뒤, 예전에 옮겨둔 쌍 중 지금 규칙에는 안 걸리는 것을 원래 폴더로 복구"""

    cleaner = DatasetCleaner(BarrierFreeDataset(trash))
    n_restore = len(cleaner.dataset) - len(cleaner.targets)

    print(f"{trash.name}: {len(cleaner.dataset)} pairs, still matched {len(cleaner.targets)}, to restore {n_restore}")

    if not apply:
        print("Dry run only. Add --apply to move them back.")
        return

    cleaner.restore(root)
    print(f"Restored {n_restore} image-label pairs to {root}")


if __name__ == "__main__":
    main()


"""
실행 명령어 예시:
    python clean_barrierfree.py                       # 대상 확인만 (아무것도 지우지 않음)
    python clean_barrierfree.py --apply               # <root>_removed 폴더로 이동 (복구 가능)
    python clean_barrierfree.py --apply --delete      # 영구 삭제

    python clean_barrierfree.py --restore             # 규칙 변경 후 <root>_removed에서 되돌릴 대상 확인
    python clean_barrierfree.py --restore --apply     # 되돌리기

    python clean_barrierfree.py --root "/media/taein/PortableSSD/TaeinKim/베리어프리존(장애물 없는 생활공간) 주행영상/Training"
"""
