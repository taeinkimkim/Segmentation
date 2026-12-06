import argparse
import csv
import itertools
import json
import statistics
import subprocess
import sys
from pathlib import Path


# ===================================================================
# 실험 설정 (여기만 수정하면 됨)
# ===================================================================
SEEDS = [17, 42, 73]

BASELINE = {"W_bifpn": 64, "D_bifpn": 3, "W_class": 64, "D_class": 3}

# 바꿔볼 값 (ablation: 한 번에 한 축만 변경 / grid: 모든 조합)
# 주석 처리된 축은 BASELINE 값으로 고정
AXES = {
    # "W_bifpn": [64, 96, 128, 160],
    "D_bifpn": [1, 2, 3, 4, 5],
    # "W_class": [32, 64, 96, 128],
    # "D_class": [1, 2, 3, 4],
}

# ablation/grid와 별개로 항상 함께 돌릴 설정
EXTRA_CONFIGS = [
    # {"W_bifpn": 96, "D_bifpn": 2, "W_class": 32, "D_class": 2},
]

# --mode baselines: 비교용 경량 segmentation 모델 (train.py --arch 값)
#   학습 조건(데이터, 입력 크기, optimizer, scheduler, 증강)은 EfficientDet-Seg와 동일
BASELINE_ARCHS = ["fast_scnn", "bisenetv1", "pidnet_s"]

# 모든 실험에 공통으로 붙는 train.py 인자
COMMON_ARGS = ["--scheduler", "onecycle"]

OUT_DIR = Path("trained_models/pt")

# run 이름 뒤에 붙일 꼬리표 (--suffix로 지정, 예: "patience3" → ..._seed_17_patience3)
SUFFIX = ""


# ===================================================================
# 실험 목록 만들기
# ===================================================================
def build_configs(mode: str) -> list:
    if mode == "baselines":
        return [{"arch": arch} for arch in BASELINE_ARCHS]

    if mode == "ablation":
        # baseline에서 한 축씩만 바꾼 설정들
        configs = [dict(BASELINE)]

        for axis, values in AXES.items():
            for value in values:
                configs.append({**BASELINE, axis: value})

    else:  # grid
        keys = list(AXES)
        configs = [
            {**BASELINE, **dict(zip(keys, values))}
            for values in itertools.product(*AXES.values())
        ]

    configs += EXTRA_CONFIGS

    # 중복 제거 (순서 유지)
    unique = []
    for cfg in configs:
        if cfg not in unique:
            unique.append(cfg)

    return unique


def is_effdet(cfg: dict) -> bool:
    return cfg.get("arch", "effdet_seg") == "effdet_seg"


def run_name(cfg: dict, seed: int) -> str:
    if is_effdet(cfg):
        name = f"effdet_seg_{cfg['W_bifpn']}_{cfg['D_bifpn']}_{cfg['W_class']}_{cfg['D_class']}_seed_{seed}"
    else:
        name = f"{cfg['arch']}_seed_{seed}"  # 예: pidnet_s_seed_17
    return f"{name}_{SUFFIX}" if SUFFIX else name


def config_tag(cfg: dict) -> str:
    if is_effdet(cfg):
        return f"{cfg['W_bifpn']}/{cfg['D_bifpn']}/{cfg['W_class']}/{cfg['D_class']}"
    return cfg["arch"]


def model_args(cfg: dict) -> list:
    """train.py에 넘길 모델 인자"""

    if is_effdet(cfg):
        return [
            "--W-bifpn", str(cfg["W_bifpn"]),
            "--D-bifpn", str(cfg["D_bifpn"]),
            "--W-class", str(cfg["W_class"]),
            "--D-class", str(cfg["D_class"]),
        ]
    return ["--arch", cfg["arch"]]


# ===================================================================
# 실행
# ===================================================================
class ExperimentRunner:
    """
    run 폴더 상태에 따라 자동으로 처리:
      test_metrics.json 있음 → 완료된 실험, 건너뜀
      last.pt만 있음         → 중단된 실험, 이어서 학습 (--resume)
      없음                   → 새로 학습
    """

    def __init__(self, extra_args: list, dry_run: bool):
        self.extra_args = extra_args
        self.dry_run = dry_run
        self.failed = []

    def build_command(self, cfg: dict, seed: int) -> list:
        name = run_name(cfg, seed)
        run_dir = OUT_DIR / name

        cmd = [
            sys.executable, "train.py",
            *model_args(cfg),
            "--seed", str(seed),
            "--out-dir", str(OUT_DIR),
            "--run-name", name,
            *COMMON_ARGS,
            *self.extra_args,
        ]

        if (run_dir / "last.pt").exists():
            cmd += ["--resume", str(run_dir / "last.pt")]

        return cmd

    def run(self, jobs: list):
        for i, (cfg, seed) in enumerate(jobs, 1):
            name = run_name(cfg, seed)
            header = f"[{i}/{len(jobs)}] {name}"

            if (OUT_DIR / name / "test_metrics.json").exists():
                print(f"{header} - already done, skip")
                continue

            cmd = self.build_command(cfg, seed)
            print(f"{header}\n  $ {' '.join(cmd)}", flush=True)

            if self.dry_run:
                continue

            # 한 실험이 실패해도 나머지는 계속 진행
            if subprocess.run(cmd).returncode != 0:
                print(f"  !! FAILED: {name}", flush=True)
                self.failed.append(name)

        if self.failed:
            print(f"\nFailed runs ({len(self.failed)}):")
            for name in self.failed:
                print(f"  - {name}")


# ===================================================================
# 결과 요약 (seed 평균 ± 표준편차)
# ===================================================================
def summarize(configs: list, out_path: Path):
    rows = []
    # 첫 열 이름: EfficientDet 설정이면 Wb/Db/Wc/Dc, 비교 모델이면 모델 이름
    key = "config (Wb/Db/Wc/Dc)" if all(is_effdet(c) for c in configs) else "model"

    for cfg in configs:
        val_mious, test_mious = [], []
        class_iou = {}

        for seed in SEEDS:
            run_dir = OUT_DIR / run_name(cfg, seed)
            best_val = run_dir / "best_val_metrics.json"
            test = run_dir / "test_metrics.json"

            if not (best_val.exists() and test.exists()):
                continue

            val_mious.append(json.loads(best_val.read_text())["miou"])
            test_data = json.loads(test.read_text())
            test_mious.append(test_data["miou"])

            for name, m in test_data["per_class"].items():
                if m["iou"] is not None:
                    class_iou.setdefault(name, []).append(m["iou"])

        if not test_mious:
            continue

        row = {
            key: config_tag(cfg),
            **cfg,
            "n_seeds": len(test_mious),
            "val_miou_mean": mean(val_mious),
            "val_miou_std": std(val_mious),
            "test_miou_mean": mean(test_mious),
            "test_miou_std": std(test_mious),
        }
        row.update({f"test_iou_{name}": mean(v) for name, v in class_iou.items()})
        rows.append(row)

    if not rows:
        print("No finished runs to summarize.")
        return

    fieldnames = list(dict.fromkeys(k for row in rows for k in row))

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'config':<18}{'seeds':>6}{'val mIoU':>18}{'test mIoU':>18}")
    for row in rows:
        print(
            f"{row[key]:<18}{row['n_seeds']:>6}"
            f"{row['val_miou_mean']:>10.4f} ± {row['val_miou_std']:.4f}"
            f"{row['test_miou_mean']:>10.4f} ± {row['test_miou_std']:.4f}"
        )
    print(f"\nSaved summary to {out_path}")


def mean(values):
    return round(statistics.mean(values), 6)


def std(values):
    return round(statistics.stdev(values), 6) if len(values) > 1 else 0.0


# ===================================================================
# main
# ===================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="BiFPN / Class head ablation 및 비교 모델 실험 일괄 실행",
        epilog="알 수 없는 인자는 그대로 train.py에 전달됨 (예: --epochs 30 --batch-size 8)",
    )

    parser.add_argument("--mode", default="ablation", choices=["ablation", "grid", "baselines"],
                        help="ablation: baseline에서 한 축씩 변경 / grid: 모든 조합 / "
                             "baselines: 비교 모델 (BASELINE_ARCHS)")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--archs", nargs="+", choices=BASELINE_ARCHS, default=None,
                        help="--mode baselines에서 이 모델만 학습 (예: --archs pidnet_s). "
                             "요약은 항상 BASELINE_ARCHS 전체 중 끝난 run 기준")
    parser.add_argument("--dry-run", action="store_true", help="실행할 명령어만 출력")
    parser.add_argument("--summary-only", action="store_true", help="학습 없이 결과 요약만")
    parser.add_argument("--suffix", default="",
                        help="run 이름 / 요약 파일 이름 뒤에 붙일 꼬리표 (예: patience3)")

    return parser.parse_known_args()


def main():
    global SEEDS, SUFFIX

    args, extra_args = parse_args()
    SEEDS = args.seeds
    SUFFIX = args.suffix

    configs = build_configs(args.mode)

    if args.archs and args.mode != "baselines":
        sys.exit("--archs는 --mode baselines에서만 사용 가능")

    # 학습할 설정 (--archs로 일부만 고를 수 있음), 요약은 configs 전체 기준
    run_configs = [c for c in configs if not args.archs or c["arch"] in args.archs]
    jobs = [(cfg, seed) for cfg in run_configs for seed in SEEDS]

    print(f"Mode: {args.mode} | {len(run_configs)} configs x {len(SEEDS)} seeds = {len(jobs)} runs")
    for cfg in run_configs:
        print(f"  - {config_tag(cfg)}")
    print()

    if not args.summary_only:
        ExperimentRunner(extra_args, args.dry_run).run(jobs)

    if not args.dry_run:
        tag = f"_{SUFFIX}" if SUFFIX else ""
        summarize(configs, OUT_DIR / f"{args.mode}_summary{tag}.csv")


if __name__ == "__main__":
    main()


"""
실행 명령어 예시:
    python run_ablation.py --dry-run                 # 실행될 명령어만 확인
    python run_ablation.py                           # ablation 36개 실행 (한 축씩 변경)
    python run_ablation.py --mode grid               # 모든 조합 240개 실행
    python run_ablation.py --epochs 30               # train.py 인자 추가 전달
    python run_ablation.py --summary-only            # 학습 없이 결과 요약만
    python run_ablation.py --patience 3 --suffix patience3   # ..._seed_17_patience3 이름으로 저장

    # 비교 모델 (Fast-SCNN, BiSeNetV1, PIDNet-S) x seed 3개 → fast_scnn_seed_17 등, baselines_summary.csv
    python run_ablation.py --mode baselines --dry-run
    python run_ablation.py --mode baselines
    python run_ablation.py --mode baselines --archs pidnet_s                         # 특정 모델만
    python run_ablation.py --mode baselines --archs fast_scnn bisenetv1 --seeds 17   # 여러 모델 / seed 지정

    # 터미널을 닫아도 계속 돌게 하려면
    nohup python run_ablation.py > ablation.log 2>&1 &
"""
