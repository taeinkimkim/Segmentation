import argparse
import json
from pathlib import Path

from seg.paper_tables import PaperTableBuilder


# run 폴더 이름 패턴 ({seed} 자리에 seed가 들어감)
FINAL = "effdet_seg_96_3_32_1_seed_{seed}"
BASELINE = "effdet_seg_64_3_64_3_seed_{seed}"
EXTERNALS = {
    "Fast-SCNN": "fast_scnn_seed_{seed}",
    "BiSeNetV1": "bisenetv1_seed_{seed}",
    "PIDNet-S": "pidnet_s_seed_{seed}",
}


def parse_args():
    parser = argparse.ArgumentParser(description="논문 Table 1~4 값 집계 (seed 평균 ± 표준편차)")

    parser.add_argument("--runs-dir", default="trained_models/pt/patience3")
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 42, 73])
    parser.add_argument("--freq-merged", default="manifests/split_frame_seed42_class_freq_512.json",
                        help="통합 8클래스 빈도 (class_freq.py)")
    parser.add_argument("--freq-raw", default="manifests/split_frame_seed42_class_freq_raw_512.json",
                        help="원본 라벨 빈도 (class_freq.py --level raw)")
    parser.add_argument("--out", default="trained_models/pt/paper_tables.json")

    return parser.parse_args()


def main():
    args = parse_args()
    runs_dir = Path(args.runs_dir)

    def dirs(pattern):
        return [runs_dir / pattern.format(seed=s) for s in args.seeds]

    builder = PaperTableBuilder(
        final=dirs(FINAL),
        baseline=dirs(BASELINE),
        externals={name: dirs(pattern) for name, pattern in EXTERNALS.items()},
        freq_merged=args.freq_merged,
        freq_raw=args.freq_raw,
    )

    out = Path(args.out)
    out.write_text(json.dumps(builder.build(), indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Saved to {out}")


if __name__ == "__main__":
    main()


"""
실행 명령어 예시:
    # Table 2에 필요한 원본 라벨 평가를 먼저 실행
    python evaluate_raw.py --run-dirs trained_models/pt/patience3/effdet_seg_{96_3_32_1,64_3_64_3}_seed_{17,42,73}

    python make_paper_tables.py

    # docx 표 (paper_docx 폴더에서 npm install 한 번)
    node paper_docx/paper_tables.js trained_models/pt/paper_tables.json trained_models/pt/paper_tables.docx
"""
