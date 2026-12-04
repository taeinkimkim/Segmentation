import argparse
from pathlib import Path

import numpy as np
import torch

from seg.config import Config
from seg.model import build_model


class OnnxExporter:
    """
    run 폴더(config.json + best.pt) → ONNX 변환

    입력 : images (B, 3, H, W) float32, ImageNet mean/std로 정규화된 RGB
    출력 : logits (B, n_classes, H, W) float32  (argmax 하면 클래스 맵)
    """

    def __init__(self, out_dir: Path, opset: int, dynamic_batch: bool, verify: bool):
        self.out_dir = out_dir
        self.opset = opset
        self.dynamic_batch = dynamic_batch
        self.verify = verify

        self.out_dir.mkdir(parents=True, exist_ok=True)

    def load_model(self, run_dir: Path, checkpoint: str):
        cfg = Config.load(run_dir / "config.json")
        cfg.model.backbone_pretrained = False  # 어차피 best.pt로 덮어쓰므로 다운로드 불필요

        model = build_model(cfg.model, cfg.data.img_size)
        state = torch.load(run_dir / checkpoint, map_location="cpu")
        model.load_state_dict(state.get("model", state))  # best.pt(state_dict) / last.pt(전체 상태) 모두 지원
        model.eval()

        return model, cfg

    def export(self, run_dir: Path, checkpoint: str = "best.pt", img_size: int = 0) -> Path:
        model, cfg = self.load_model(run_dir, checkpoint)
        size = img_size or cfg.data.img_size

        out_path = self.out_dir / f"{run_dir.name}.onnx"
        dummy = torch.randn(1, 3, size, size)

        dynamic_axes = None
        if self.dynamic_batch:
            dynamic_axes = {"images": {0: "batch"}, "logits": {0: "batch"}}

        with torch.no_grad():
            torch.onnx.export(
                model,
                dummy,
                str(out_path),
                input_names=["images"],
                output_names=["logits"],
                dynamic_axes=dynamic_axes,  # 어떤 차원을 가변으로 둘지. None이면 batch size = 1.
                opset_version=self.opset,   # opset 버전
                export_params=True,         # 학습된 가중치를 .onnx 파일 안에 함께 저장
                do_constant_folding=True,   # 입력과 상관없이 항상 같은 결과가 나오는 연산은 onnx 변환 시점에 미리 계산해서 상수로 변경
                dynamo=True,                # 파이썬 코드를 분석하여 연산 그래프 추출
                external_data=False,        # .onnx 한 파일에 그래프와 가중치 모두 저장 (.onnx.data 생성 X)
            )

        print(f"  saved {out_path}  (input 1x3x{size}x{size}, opset {self.opset})")

        if self.verify:
            self.check(model, out_path, dummy)

        return out_path

    @staticmethod
    def check(model, onnx_path: Path, dummy: torch.Tensor):
        """PyTorch 출력과 ONNX Runtime 출력 비교"""

        import onnx
        import onnxruntime as ort

        onnx.checker.check_model(str(onnx_path))

        with torch.no_grad():
            ref = model(dummy).numpy()

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        out = sess.run(None, {"images": dummy.numpy()})[0]

        max_diff = float(np.abs(ref - out).max())
        rel_diff = max_diff / max(float(np.abs(ref).max()), 1e-6)  # logit 크기 대비 오차
        same_pred = float((ref.argmax(1) == out.argmax(1)).mean())

        # float32 연산 순서 차이로 생기는 미세 오차는 정상 (상대오차 1e-4 미만이면 OK)
        status = "OK" if rel_diff < 1e-4 else "CHECK"
        print(
            f"  verify [{status}] max|diff| {max_diff:.2e} (relative {rel_diff:.1e}), "
            f"argmax 일치율 {same_pred * 100:.4f}%"
        )


def find_runs(root: Path) -> list:
    """학습이 끝난 run 폴더 (test_metrics.json 존재 = 완료)"""

    return sorted(
        d for d in root.iterdir()
        if d.is_dir() and (d / "test_metrics.json").exists() and (d / "best.pt").exists()
    )


def parse_args():
    parser = argparse.ArgumentParser(description="학습된 모델(.pt) → ONNX 변환")

    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--run-dir", nargs="+", type=Path, help="변환할 run 폴더 (여러 개 가능)")
    target.add_argument("--all", action="store_true", help="--pt-root 아래 학습 완료된 run 전부 변환")

    parser.add_argument("--pt-root", type=Path, default=Path("trained_models/pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("trained_models/onnx"))
    parser.add_argument("--checkpoint", default="best.pt", help="run 폴더 안의 체크포인트 파일")
    parser.add_argument("--img-size", type=int, default=0, help="0이면 학습 시 img_size 사용")
    parser.add_argument("--opset", type=int, default=21)
    parser.add_argument("--dynamic-batch", action="store_true", help="batch 차원을 가변으로")
    parser.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True,
                        help="ONNX Runtime으로 PyTorch 출력과 비교 (--no-verify로 끄기)")
    parser.add_argument("--overwrite", action="store_true", help="이미 있는 .onnx도 다시 변환")

    return parser.parse_args()


def main():
    args = parse_args()
    runs = find_runs(args.pt_root) if args.all else args.run_dir

    exporter = OnnxExporter(args.out_dir, args.opset, args.dynamic_batch, args.verify)
    failed = []

    for i, run_dir in enumerate(runs, 1):
        print(f"[{i}/{len(runs)}] {run_dir.name}")

        if not args.overwrite and (args.out_dir / f"{run_dir.name}.onnx").exists():
            print("  already exported, skip (--overwrite로 다시 변환)")
            continue

        try:
            exporter.export(run_dir, args.checkpoint, args.img_size)
        except Exception as e:
            print(f"  !! FAILED: {e}")
            failed.append(run_dir.name)

    if failed:
        print(f"\nFailed ({len(failed)}): {', '.join(failed)}")


if __name__ == "__main__":
    main()


"""
실행 명령어 예시:
    python export_onnx.py --run-dir trained_models/pt/effdet_seg_160_3_64_3_seed_17
    python export_onnx.py --all                          # 학습 완료된 run 전부
    python export_onnx.py --all --dynamic-batch          # batch 크기 가변
    python export_onnx.py --run-dir <run> --img-size 640 # 다른 입력 크기로 변환
"""
