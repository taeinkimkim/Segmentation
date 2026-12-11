import argparse
from pathlib import Path

from seg.config import DataConfig
from seg.manifest import SPLITS, Manifest
from seg.stats import ClassFrequency


def parse_args():
    parser = argparse.ArgumentParser(description="manifest의 split별 GT 클래스 빈도 계산")

    parser.add_argument("--manifest", default="manifests/split_frame_seed42.json")
    parser.add_argument("--data-root", default="",
                        help="비우면 manifest에 기록된 경로 사용")
    parser.add_argument("--img-size", type=int, default=DataConfig.img_size,
                        help="모델 입력 크기 (학습의 --img-size와 동일하게)")
    parser.add_argument("--level", default="merged", choices=["merged", "raw"],
                        help="merged: 학습용 8개 통합 클래스, raw: 원본 22개 하위 클래스")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", default="",
                        help="기본값: <manifest 이름>_class_freq_<img-size>.json (raw는 _class_freq_raw_<img-size>.json)")

    return parser.parse_args()


def main():
    args = parse_args()
    manifest_path = Path(args.manifest)
    suffix = "_raw" if args.level == "raw" else ""
    out = Path(args.out or manifest_path.with_name(f"{manifest_path.stem}_class_freq{suffix}_{args.img_size}.json"))

    manifest = Manifest.load(manifest_path)
    counter = ClassFrequency(img_size=args.img_size, workers=args.workers, level=args.level)

    stats = {"manifest": str(manifest_path), "img_size": args.img_size, "level": args.level, "splits": {}}

    for split in SPLITS:
        pairs = manifest.pairs(split, args.data_root)
        print(f"Counting {split} ({len(pairs)} masks)...")

        stats["splits"][split] = counter.compute(pairs)

    ClassFrequency.save(stats, out)

    print()
    print(ClassFrequency.format_raw_table(stats) if args.level == "raw" else ClassFrequency.format_table(stats))
    print(f"\nSaved class frequency to {out}")


if __name__ == "__main__":
    main()


"""
실행 명령어 예시:
    python class_freq.py
    python class_freq.py --manifest manifests/split_folder_seed42.json --workers 12
    python class_freq.py --level raw                         # 원본 22개 하위 클래스별
"""
