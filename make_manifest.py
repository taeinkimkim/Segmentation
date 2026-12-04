import argparse
from pathlib import Path

from seg.manifest import Manifest


def parse_args():
    parser = argparse.ArgumentParser(description="고정 시드로 train/val/test 분할 manifest 생성")

    parser.add_argument("--data-root",
                        default="/media/taein/PortableSSD/TaeinKim/인도보행 영상/서피스마스킹")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--split-by", default="frame", choices=["frame", "folder"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="",
                        help="기본값: manifests/split_<split-by>_seed<seed>.json")
    parser.add_argument("--overwrite", action="store_true",
                        help="이미 있는 manifest 덮어쓰기 (기존 실험과 분할이 달라질 수 있음)")

    return parser.parse_args()


def main():
    args = parse_args()
    out = Path(args.out or f"manifests/split_{args.split_by}_seed{args.seed}.json")

    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} already exists. Use --overwrite to replace it.")

    manifest = Manifest.build(
        data_root=args.data_root,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        by=args.split_by,
        seed=args.seed,
    )
    manifest.save(out)

    print(f"Saved manifest to {out}")
    print(manifest.summary())


if __name__ == "__main__":
    main()


"""
실행 명령어 예시:
    python make_manifest.py                                  # manifests/split_frame_seed42.json
    python make_manifest.py --split-by folder                # manifests/split_folder_seed42.json
"""
