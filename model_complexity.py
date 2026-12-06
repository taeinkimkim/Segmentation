"""
모델 구성별 Params / FLOPs 계산 (논문 Table 5~7, 비교 모델 표용)

    Params (total)  : model.parameters()에 등록된 전체 파라미터 수
    Params (active) : 추론 경로(입력 → logits)에서 실제로 쓰이는 파라미터 수
                      eval 모드로 forward + backward 해서 gradient가 생긴 파라미터만 셈
                      (EfficientNet-B0의 stage 8, 9처럼 segmentation에 안 쓰이는 층 제외)
    GFLOPs          : 입력 1장 (1 x 3 x img_size x img_size) 기준, eval 모드
                      torch.utils.flop_counter로 conv / matmul 연산만 셈 (1 MAC = 2 FLOPs)
                      BN, 활성화 함수, 덧셈, upsampling(interpolate)은 포함 안 함 → fvcore/thop와 같은 방식
                      Params (active)에서 빠진 층(forward에서 실행되지만 출력이 버려지는 층)의 연산도 제외
                      → ONNX / TensorRT engine이 실제로 수행하는 연산과 같은 범위 (제외한 양은 gflops_unused)
    GMACs           : GFLOPs / 2 (논문에 따라 "FLOPs"를 MACs로 적는 경우가 많으니 표기에 주의)

학습된 가중치는 필요 없음 (구조만으로 계산). run 폴더의 config.json으로 구조를 만든다.
seed / --suffix만 다른 run은 구조가 같으므로 한 번만 계산.
"""

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from seg.config import Config, ModelConfig
from seg.model import build_model, model_tag


# EfficientDet-Seg 부분별 집계 (최상위 모듈 이름 → 그룹)
EFFDET_GROUPS = {
    "backbone": ["backbone"],
    "bifpn": ["proj_p2", "proj_p3", "proj_p4", "proj_p5", "p6", "p7", "bifpn"],  # 입력 projection + P6/P7 + BiFPN
    "head": ["seg_head"],
}


# ===================================================================
# 계산할 구성 모으기
# ===================================================================
def config_from_spec(spec: str) -> ModelConfig:
    """'96/2/32/2' → effdet_seg, 'fast_scnn' 등 → 해당 arch"""

    if "/" in spec:
        Wb, Db, Wc, Dc = (int(v) for v in spec.split("/"))
        return ModelConfig(arch="effdet_seg", W_bifpn=Wb, D_bifpn=Db, W_class=Wc, D_class=Dc)
    return ModelConfig(arch=spec)


def collect(args) -> list:
    """[(ModelConfig, img_size), ...] 구조가 같은 것은 하나만"""

    items = []

    for spec in args.configs or []:
        items.append((config_from_spec(spec), args.img_size or 512))

    run_dirs = [Path(r) for r in args.runs or []]
    if not items and not run_dirs:  # 아무것도 안 주면 out-dir의 run 전부
        run_dirs = sorted(p.parent for p in Path(args.out_dir).glob("*/config.json"))

    for run_dir in run_dirs:
        cfg = Config.load(run_dir / "config.json")
        items.append((cfg.model, args.img_size or cfg.data.img_size))

    unique = {}
    for mcfg, size in items:
        unique.setdefault((model_tag(mcfg), size), (mcfg, size))
    return list(unique.values())


# ===================================================================
# 계산
# ===================================================================
def count_active(model: torch.nn.Module, x: torch.Tensor) -> set:
    """추론 경로에서 gradient를 받는 파라미터 이름"""

    model.zero_grad(set_to_none=True)
    model(x).float().sum().backward()
    active = {n for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return active


def unused_modules(model: torch.nn.Module, active: set) -> list:
    """
    파라미터가 있지만 하나도 추론 경로에 안 쓰이는 모듈 (가장 바깥 것만)
    예: EfficientDet-Seg의 backbone.features.7, backbone.features.8
        (forward에서 실행은 되지만 출력이 버려짐 → ONNX / TensorRT 변환 시 제거됨)
    """

    unused = []
    for name, module in model.named_modules():
        if not name or any(name.startswith(u + ".") for u in unused):
            continue
        names = [n for n, _ in module.named_parameters(prefix=name)]
        if names and not any(n in active for n in names):
            unused.append(name)
    return unused


def count_flops(model: torch.nn.Module, x: torch.Tensor, unused: list) -> dict:
    """
    {'total': FLOPs, 'unused': FLOPs, '<최상위 모듈 이름>': FLOPs, ...}
    total과 최상위 모듈 값은 unused 모듈의 FLOPs를 뺀 값 (= ONNX / TensorRT engine이 실제로 하는 연산)
    """

    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        model(x)

    root = type(model).__name__
    counts = {name: sum(ops.values()) for name, ops in counter.get_flop_counts().items()}

    out = {}
    for name, flops in counts.items():
        parts = name.split(".")
        if len(parts) == 2 and parts[0] == root:  # 'EfficientDetSemanticSeg.backbone' → 'backbone'
            out[parts[1]] = flops

    out["unused"] = 0
    for name in unused:
        flops = counts.get(f"{root}.{name}", 0)
        out["unused"] += flops
        top = name.split(".")[0]
        if top in out:
            out[top] -= flops

    out["total"] = counter.get_total_flops() - out["unused"]
    return out


def measure(mcfg: ModelConfig, img_size: int) -> dict:
    mcfg.backbone_pretrained = False  # 구조만 필요, 가중치 다운로드 X
    model = build_model(mcfg, img_size).eval()
    x = torch.randn(1, 3, img_size, img_size)

    params = dict(model.named_parameters())
    active = count_active(model, x)
    unused = unused_modules(model, active)
    flops = count_flops(model, x, unused)

    row = {
        "model": model_tag(mcfg),
        "arch": mcfg.arch,
        "img_size": img_size,
        "params_total_m": sum(p.numel() for p in params.values()) / 1e6,
        "params_active_m": sum(params[n].numel() for n in active) / 1e6,
        "gflops": flops["total"] / 1e9,
        "gmacs": flops["total"] / 2e9,
        "gflops_unused": flops["unused"] / 1e9,  # 위 값에서 뺀 미사용 층 연산 (참고용)
        "unused_modules": " ".join(unused),
    }

    if mcfg.arch == "effdet_seg":
        for group, modules in EFFDET_GROUPS.items():
            row[f"params_active_{group}_m"] = sum(
                params[n].numel() for n in active if n.split(".")[0] in modules) / 1e6
            row[f"gflops_{group}"] = sum(flops.get(m, 0) for m in modules) / 1e9

    return row


# ===================================================================
# 출력
# ===================================================================
def sort_key(row: dict):
    if row["arch"] == "effdet_seg":
        return (0, *(int(v) for v in row["model"].split("_")[2:6]), row["img_size"])
    return (1, row["arch"], 0, 0, 0, row["img_size"])


def print_table(rows: list):
    print(f"\n{'model':<26}{'size':>6}{'Params total':>14}{'Params active':>15}{'GFLOPs':>9}{'GMACs':>8}"
          f"{'  [active M / GFLOPs: backbone | bifpn | head]'}")
    for r in rows:
        line = (f"{r['model']:<26}{r['img_size']:>6}{r['params_total_m']:>13.3f}M{r['params_active_m']:>14.3f}M"
                f"{r['gflops']:>9.2f}{r['gmacs']:>8.2f}")
        if r["arch"] == "effdet_seg":
            line += "  " + " | ".join(
                f"{r[f'params_active_{g}_m']:.2f} / {r[f'gflops_{g}']:.2f}" for g in EFFDET_GROUPS)
        print(line)


def write_csv(rows: list, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def parse_args():
    parser = argparse.ArgumentParser(description="모델 구성별 Params (total / active) 및 GFLOPs 계산")

    parser.add_argument("--runs", nargs="+", help="run 폴더 (config.json 사용)")
    parser.add_argument("--configs", nargs="+",
                        help="학습 없이 구조만 지정: Wb/Db/Wc/Dc (예: 96/2/32/2) 또는 fast_scnn / bisenetv1 / pidnet_s")
    parser.add_argument("--out-dir", default="trained_models/pt",
                        help="--runs, --configs 둘 다 없으면 이 폴더의 run 전부")
    parser.add_argument("--img-size", type=int, default=0, help="입력 크기 (기본: config.json 값, --configs는 512)")
    parser.add_argument("--out", default="trained_models/model_complexity.csv")

    return parser.parse_args()


def main():
    args = parse_args()
    torch.set_grad_enabled(True)

    rows = []
    for mcfg, size in collect(args):
        print(f"  {model_tag(mcfg)} ({size}x{size}) ...", flush=True)
        rows.append(measure(mcfg, size))

    if not rows:
        print("계산할 구성이 없습니다.")
        return

    rows.sort(key=sort_key)
    print_table(rows)

    out = Path(args.out)
    write_csv(rows, out)
    out.with_suffix(".json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"\nSaved {out} (+ .json)")


if __name__ == "__main__":
    main()


"""
실행 명령어 예시:
    python model_complexity.py                                        # trained_models/pt의 run 전부 (구조별 1회)
    python model_complexity.py --configs 64/3/64/3 96/2/32/2 96/2/64/3 96/3/32/2   # 학습 전에도 계산 가능
    python model_complexity.py --configs fast_scnn bisenetv1 pidnet_s
    python model_complexity.py --runs trained_models/pt/effdet_seg_64_3_64_3_seed_17
"""
