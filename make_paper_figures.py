import argparse
from pathlib import Path

from seg.config import Config
from seg.labels import GROUP_NAMES
from seg.manifest import Manifest
from seg.paper_figures import OOD_LEGEND, CasePredictor, plot_cases, plot_confusion_mean, seed_confusion


FINAL = "effdet_seg_96_3_32_1_seed_{seed}"

# Figure 2: ID test 성공 / 실패 사례 (seed 73: test mIoU 0.7662가 3 seed 평균 0.7661에 가장 가까움)
#   evaluate_raw.py --per-image 결과로 후보를 고른 뒤 직접 확인해서 선정 (GT 라벨이 장면과 맞지 않는 이미지는 제외)
#   8장을 합치면 8개 클래스 + Caution Zone 하위 라벨 5개가 모두 포함되도록 함
#   실패 사례는 confusion matrix의 주요 오류(Caution→Sidewalk, Bike Lane→Sidewalk, Roadway→Alley)에 맞춤
CASES_SEED = 73
ID_CASES = [
    ("(a) Success cases", [
        (1009, "Sidewalk, Braille Block, Roadway, Bike Lane and a manhole (Caution Zone)"),
        (4017, "Alley, Braille Block, a grating and a manhole (Caution Zone)"),
        (2846, "Crosswalk, Braille Block and a tree zone (Caution Zone)"),
        (2575, "Sidewalk, Roadway, stairs and a manhole (Caution Zone)"),
    ]),
    ("(b) Failure cases", [
        (478, "Damaged stairs (Caution Zone) predicted as Sidewalk"),
        (1017, "Bike Lane predicted as Sidewalk"),
        (4346, "Roadway predicted as Alley"),
        (3197, "Repair zone (Caution Zone) predicted as Sidewalk"),
    ]),
]


# Figure 3: 베리어프리존 OOD 성공 / 실패 사례 (같은 seed 73)
#   번호 = OOD 평가 순서 (evaluate_ood.py의 ood_barrierfree/per_image.csv 행 번호, 0부터)
#   GT / 예측 모두 OOD 6개 클래스 (Sidewalk / Roadway / Alley는 한 클래스로 합쳐서 Sidewalk 색)
#   8장을 합치면 6개 클래스 + Caution Zone 하위 라벨 6개(계단, 계단 파손, 가로수영역, 맨홀, 격자형 / 비 격자형 배수구)가 모두 포함되도록 함
#   실패 사례는 OOD confusion matrix의 주요 오류(Caution Zone → Sidewalk / Background, Bike Lane → Sidewalk)에 맞춤
OOD_CASES = [
    ("(a) Success cases", [
        (17162, "Sidewalk/Roadway/Alley, Braille Block, Crosswalk and a grating (Caution Zone)"),
        (8386, "Sidewalk/Roadway/Alley, Bike Lane and a tree zone (Caution Zone)"),
        (3592, "Sidewalk/Roadway/Alley, Braille Block and stairs (Caution Zone)"),
        (3376, "Sidewalk/Roadway/Alley, tree zones, a manhole and linear gratings (Caution Zone)"),
    ]),
    ("(b) Failure cases", [
        (29164, "Damaged stairs (Caution Zone) predicted as Sidewalk/Roadway/Alley"),
        (28033, "Tree zone (Caution Zone) predicted as Background"),
        (30422, "Bike Lane on block paving predicted as Sidewalk/Roadway/Alley"),
        (13274, "Wide outdoor stairs (Caution Zone) predicted as Sidewalk/Roadway/Alley"),
    ]),
]


def parse_args():
    parser = argparse.ArgumentParser(description="논문 그림 생성")

    parser.add_argument("--figure", default="confusion", choices=["confusion", "cases-id", "cases-ood"],
                        help="confusion: ID test confusion matrix (Figure 1) / cases-id: ID test 성공·실패 사례 (Figure 2) / "
                             "cases-ood: 베리어프리존 OOD 성공·실패 사례 (Figure 3)")
    parser.add_argument("--ood-root", default="/media/taein/PortableSSD/TaeinKim/베리어프리존(장애물 없는 생활공간) 주행영상",
                        help="베리어프리존 데이터 폴더 (per_image.csv의 경로 기준)")
    parser.add_argument("--runs-dir", default="trained_models/pt/patience3")
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 42, 73])
    parser.add_argument("--out-dir", default="trained_models/pt/paper_figures")

    return parser.parse_args()


def main():
    args = parse_args()
    run_dirs = [Path(args.runs_dir) / FINAL.format(seed=s) for s in args.seeds]
    out_dir = Path(args.out_dir)

    if args.figure == "confusion":
        mean, _ = seed_confusion(run_dirs, split="test")
        out = out_dir / "figure1_confusion_matrix"

        plot_confusion_mean(mean, GROUP_NAMES, out)
        print(f"Saved {out}.pdf / .png")

    if args.figure == "cases-id":
        run_dir = Path(args.runs_dir) / FINAL.format(seed=CASES_SEED)
        pairs = Manifest.load(run_dir / "manifest.json").pairs("test", Config.load(run_dir / "config.json").data.data_root)
        predictor = CasePredictor(run_dir)

        groups = []

        for title, cases in ID_CASES:
            # 번호는 test 분할 안의 순서 (evaluate_raw.py --per-image 결과와 같은 순서)
            groups.append((title, [(*predictor(*pairs[idx]), note) for idx, note in cases]))

        out = out_dir / "figure2_cases_id"
        plot_cases(groups, out)
        print(f"Saved {out}.pdf / .png")

    if args.figure == "cases-ood":
        import csv

        from seg.barrierfree import load_label

        run_dir = Path(args.runs_dir) / FINAL.format(seed=CASES_SEED)
        ood_root = Path(args.ood_root)

        with open(run_dir / "ood_barrierfree" / "per_image.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        predictor = CasePredictor(run_dir)
        groups = []

        for title, cases in OOD_CASES:
            samples = [load_label(ood_root / rows[idx]["label"], ood_root / rows[idx]["image"]) for idx, _ in cases]
            groups.append((title, [(*predictor.ood(s), note) for s, (_, note) in zip(samples, cases)]))

        out = out_dir / "figure3_cases_ood"
        plot_cases(groups, out, legend=OOD_LEGEND)
        print(f"Saved {out}.pdf / .png")


if __name__ == "__main__":
    main()


"""
실행 명령어 예시:
    python make_paper_figures.py --figure confusion
    python make_paper_figures.py --figure cases-id
    python make_paper_figures.py --figure cases-ood
"""
