import argparse
import json
from pathlib import Path

from seg.ood_tables import OODTableBuilder, format_summary


# 표에 넣을 모델 이름 → run 폴더 이름 패턴 ({seed} 자리에 seed가 들어감)
MODELS = {
    "Fast-SCNN": "fast_scnn_seed_{seed}",
    "BiSeNetV1": "bisenetv1_seed_{seed}",
    "PIDNet-S": "pidnet_s_seed_{seed}",
    "EffDet-Seg (96/3/64/3)": "effdet_seg_96_3_64_3_seed_{seed}",
    "EffDet-Seg (96/3/32/1)": "effdet_seg_96_3_32_1_seed_{seed}",
}


def parse_args():
    parser = argparse.ArgumentParser(description="논문 표용 OOD(베리어프리존) 결과 집계: seed 평균 ± 표준편차")

    parser.add_argument("--runs-dir", default="trained_models/pt/patience3",
                        help="run 폴더들이 있는 폴더")
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 42, 73])
    parser.add_argument("--out", default="trained_models/pt/ood_barrierfree_tables.json",
                        help="집계 결과 JSON (표 생성에 사용)")

    return parser.parse_args()


def main():
    args = parse_args()
    runs_dir = Path(args.runs_dir)

    models = {name: [runs_dir / pattern.format(seed=s) for s in args.seeds] for name, pattern in MODELS.items()}
    result = OODTableBuilder(models).build()

    out = Path(args.out)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(format_summary(result))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()


"""
실행 명령어 예시:
    python make_ood_tables.py
    python make_ood_tables.py --seeds 17 42 73 --out trained_models/pt/ood_barrierfree_tables.json
"""
