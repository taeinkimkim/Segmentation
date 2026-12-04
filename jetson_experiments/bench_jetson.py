"""
Jetson TensorRT 벤치마크 (1 engine × 1 session)

테스트 이미지를 한 장씩 넣어 단계별 지연시간을 기록하고, 같은 예측으로 mIoU도 계산한다.
여러 모델 / 여러 세션 반복은 run_jetson_bench.sh가 이 스크립트를 반복 실행한다.

이미지 1장 처리 순서 (batch 1, stream 1개, CUDA Graph 없음, 이미지마다 동기화)
    [측정 제외] 디스크에서 이미지 파일 읽기 & 디코딩 작업
    ① preprocess : resize(512, BILINEAR) → /255 → ImageNet 정규화 → CHW → pinned 버퍼   (host 시간)
    ② h2d        : 입력 배열 복사 Host(CPU) → Device(GPU)                               (CUDA event)
    ③ compute    : TensorRT execute_async_v3                                         (CUDA event)
    ④ d2h        : 모델의 출력한 결과 logits 배열 복사 Device(GPU) → Host(CPU)             (CUDA event)
    ⑤ postprocess: argmax → 클래스 맵 (512×512)                                         (host 시간)
    e2e = ① 시작 ~ ⑤ 끝                                                                (host 시간)
    [측정 제외] mIoU 계산을 위한 confusion matrix 누적 작업

필요 패키지 (Jetson): tensorrt (JetPack 포함), cuda-python, numpy, pillow
"""

import argparse
import ctypes
import gc
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import tensorrt as trt
from PIL import Image

try:
    from cuda.bindings import runtime as cudart  # cuda-python 12.6+
except ImportError:
    from cuda import cudart  # 이전 버전

# seg/, manifests/는 jetson_experiments/의 상위 폴더(프로젝트 루트)에 있음
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from seg.labels import GROUP_NAMES, N_CLASSES, LabelEncoder
from seg.manifest import Manifest

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

STAGES = ["preprocess", "h2d", "compute", "d2h", "postprocess", "e2e"]


def check(ret):
    """cuda-python 호출 결과 (err, value...) 에서 에러 확인 후 값만 반환"""

    err, *values = ret if isinstance(ret, tuple) else (ret,)
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA error: {err}")

    return values[0] if len(values) == 1 else values


# ===================================================================
# TensorRT engine 실행기
# ===================================================================
class TrtRunner:
    """입력 1개 / 출력 1개 engine. 버퍼는 한 번만 할당하고 재사용한다."""

    def __init__(self, engine_path: Path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_path.read_bytes())
        self.context = self.engine.create_execution_context()

        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        assert len(inputs) == 1 and len(outputs) == 1, f"입력/출력이 1개씩이어야 합니다: {names}"

        self.in_name, self.out_name = inputs[0], outputs[0]

        in_shape = tuple(self.engine.get_tensor_shape(self.in_name))
        assert -1 not in in_shape, f"고정 shape engine만 지원합니다: {in_shape}"

        out_shape = tuple(self.context.get_tensor_shape(self.out_name))

        self.in_host, self.in_dev, self.in_bytes = self._alloc(self.in_name, in_shape)
        self.out_host, self.out_dev, self.out_bytes = self._alloc(self.out_name, out_shape)

        self.context.set_tensor_address(self.in_name, self.in_dev)
        self.context.set_tensor_address(self.out_name, self.out_dev)

        self.stream = check(cudart.cudaStreamCreate())
        self.events = [check(cudart.cudaEventCreate()) for _ in range(4)]

    def _alloc(self, name, shape):
        """pinned host 메모리(numpy view) + device 메모리"""

        dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
        nbytes = int(np.prod(shape)) * dtype.itemsize

        host_ptr = check(cudart.cudaMallocHost(nbytes))
        dev_ptr = check(cudart.cudaMalloc(nbytes))

        buf = (ctypes.c_byte * nbytes).from_address(host_ptr)
        host = np.frombuffer(buf, dtype=dtype).reshape(shape)

        return host, int(dev_ptr), nbytes

    @property
    def input_hw(self):
        return self.in_host.shape[-2:]

    def info(self) -> dict:
        e = self.engine
        dev_mem = getattr(e, "device_memory_size_v2", None) or getattr(e, "device_memory_size", 0)

        return {
            "input": {"name": self.in_name, "shape": list(self.in_host.shape), "dtype": str(self.in_host.dtype)},
            "output": {"name": self.out_name, "shape": list(self.out_host.shape), "dtype": str(self.out_host.dtype)},
            "engine_device_memory_bytes": int(dev_mem),
        }

    def infer(self):
        """in_host → (H2D → compute → D2H) → out_host. 단계별 GPU 시간(ms) 반환"""

        H2D = cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
        D2H = cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost
        ev, s = self.events, self.stream

        check(cudart.cudaEventRecord(ev[0], s))
        check(cudart.cudaMemcpyAsync(self.in_dev, self.in_host.ctypes.data, self.in_bytes, H2D, s))
        check(cudart.cudaEventRecord(ev[1], s))

        if not self.context.execute_async_v3(int(s)):
            raise RuntimeError("execute_async_v3 failed")

        check(cudart.cudaEventRecord(ev[2], s))
        check(cudart.cudaMemcpyAsync(self.out_host.ctypes.data, self.out_dev, self.out_bytes, D2H, s))
        check(cudart.cudaEventRecord(ev[3], s))

        check(cudart.cudaStreamSynchronize(s))  # 이 이미지가 완전히 끝난 뒤 다음 이미지 시작

        return (
            check(cudart.cudaEventElapsedTime(ev[0], ev[1])),
            check(cudart.cudaEventElapsedTime(ev[1], ev[2])),
            check(cudart.cudaEventElapsedTime(ev[2], ev[3])),
        )

    def close(self):
        for e in self.events:
            cudart.cudaEventDestroy(e)
        cudart.cudaStreamDestroy(self.stream)
        cudart.cudaFreeHost(self.in_host.ctypes.data)
        cudart.cudaFreeHost(self.out_host.ctypes.data)
        cudart.cudaFree(self.in_dev)
        cudart.cudaFree(self.out_dev)


# ===================================================================
# 전처리 / 후처리 (학습 시 SegTransform(train=False)와 동일)
# ===================================================================
def preprocess(image: Image.Image, size_hw, out: np.ndarray):
    """resize(BILINEAR) → /255 → 정규화 → CHW, out(pinned 버퍼)에 바로 기록"""

    h, w = size_hw
    x = np.asarray(image.resize((w, h), Image.BILINEAR), dtype=np.float32)
    x = (x / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    out[0] = x.transpose(2, 0, 1)  # dtype이 fp16 engine 입력이면 여기서 자동 변환


def argmax_channels(logits: np.ndarray) -> np.ndarray:
    """(C, H, W) → (H, W) uint8. np.argmax(axis=0)과 결과 동일 (동점이면 앞 클래스), 약 2배 빠름"""

    best = logits.max(axis=0)
    idx = np.zeros(best.shape, dtype=np.uint8)

    for c in range(logits.shape[0] - 1, -1, -1):  # 뒤에서부터 덮어써서 동점이면 앞 클래스가 남음
        np.putmask(idx, logits[c] == best, c)

    return idx


def load_pair(img_path, mask_path, encoder, size_hw, with_mask: bool):
    """[측정 제외] 파일 읽기 + 디코딩. 마스크는 학습 때처럼 NEAREST로 입력 크기에 맞춤"""

    image = Image.open(img_path).convert("RGB")  # convert에서 실제 디코딩까지 끝남

    mask = None
    if with_mask:
        mask_rgb = np.array(Image.open(mask_path).convert("RGB"))
        h, w = size_hw
        mask = np.array(Image.fromarray(encoder(mask_rgb)).resize((w, h), Image.NEAREST))

    return image, mask


# ===================================================================
# 지표
# ===================================================================
def latency_stats(ms: np.ndarray) -> dict:
    return {
        "mean": float(ms.mean()),
        "std": float(ms.std(ddof=1)) if len(ms) > 1 else 0.0,
        "median": float(np.percentile(ms, 50)),
        "p95": float(np.percentile(ms, 95)),
        "p99": float(np.percentile(ms, 99)),
        "min": float(ms.min()),
        "max": float(ms.max()),
    }


def seg_metrics(cm: np.ndarray) -> dict:
    """confusion matrix (행=GT, 열=Pred) → IoU / precision / recall (분모 0이면 null)"""

    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    gt, pred = cm.sum(1), cm.sum(0)

    def div(a, b):
        return np.where(b > 0, a / np.maximum(b, 1), np.nan)

    iou, prec, rec = div(tp, gt + pred - tp), div(tp, pred), div(tp, gt)

    def clean(v):
        return None if np.isnan(v) else round(float(v), 6)

    return {
        "miou": clean(np.nanmean(iou)),
        "mean_precision": clean(np.nanmean(prec)),
        "mean_recall": clean(np.nanmean(rec)),
        "pixel_acc": clean(tp.sum() / max(cm.sum(), 1)),
        "per_class": {
            name: {"iou": clean(i), "precision": clean(p), "recall": clean(r)}
            for name, i, p, r in zip(GROUP_NAMES, iou, prec, rec)
        },
        "confusion_matrix": {
            "labels": list(GROUP_NAMES), "rows": "ground_truth", "cols": "prediction",
            "counts": cm.astype(np.int64).tolist(),
        },
    }


# ===================================================================
# 세션 실행
# ===================================================================
def run_session(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = Manifest.load(args.manifest).pairs(args.split, args.data_root)
    if args.limit:
        pairs = pairs[:args.limit]

    encoder = LabelEncoder() if args.miou else None
    runner = TrtRunner(Path(args.engine))
    size_hw = runner.input_hw
    logits = runner.out_host[0]  # (C, H, W)

    if args.miou:
        assert logits.shape[-2:] == tuple(size_hw), "출력 해상도가 입력과 달라 mIoU 계산 불가"

    print(f"engine  : {args.engine}")
    print(f"input   : {runner.in_host.shape} {runner.in_host.dtype} / output {runner.out_host.shape} {runner.out_host.dtype}")
    print(f"images  : {len(pairs)} ({args.split}) | warm-up {args.warmup} | mIoU {'on' if args.miou else 'off'}")

    # ---------------------------------------------------------------
    # 1. warm-up (테스트 이미지 앞에서부터 사용, 결과는 버리고 시간만 따로 저장)
    # ---------------------------------------------------------------
    def process(image):
        t0 = time.perf_counter_ns()
        preprocess(image, size_hw, runner.in_host)
        t1 = time.perf_counter_ns()
        h2d, compute, d2h = runner.infer()
        t2 = time.perf_counter_ns()
        pred = argmax_channels(logits)
        t3 = time.perf_counter_ns()

        row = ((t1 - t0) / 1e6, h2d, compute, d2h, (t3 - t2) / 1e6, (t3 - t0) / 1e6)
        return pred, row

    warm_rows = []
    for i in range(args.warmup):
        img_path, mask_path = pairs[i % len(pairs)]
        image, _ = load_pair(img_path, mask_path, encoder, size_hw, with_mask=False)
        warm_rows.append(process(image)[1])

    # ---------------------------------------------------------------
    # 2. 본 측정: 이미지 1장씩 전부
    # ---------------------------------------------------------------
    rows = []
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)

    gc.collect()
    gc.disable()  # Python GC가 측정 중간에 끼어들어 P99가 튀는 것 방지

    wall_start = time.time()

    for i, (img_path, mask_path) in enumerate(pairs):
        image, mask = load_pair(img_path, mask_path, encoder, size_hw, with_mask=args.miou)

        pred, row = process(image)
        rows.append(row)

        if args.miou:  # [측정 제외] confusion matrix 누적
            idx = mask.ravel().astype(np.int64) * N_CLASSES + pred.ravel()
            cm += np.bincount(idx, minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)

        if (i + 1) % 500 == 0:
            gc.collect()  # 측정 구간 밖(이미지 처리 사이)에서만 정리
            print(f"  {i + 1}/{len(pairs)}  e2e {np.mean([r[-1] for r in rows[-500:]]):.2f} ms")

    wall_end = time.time()
    gc.enable()

    # ---------------------------------------------------------------
    # 3. 저장
    # ---------------------------------------------------------------
    header = "idx," + ",".join(f"{s}_ms" for s in STAGES)
    for name, data in (("latency.csv", rows), ("warmup.csv", warm_rows)):
        arr = np.array(data, dtype=np.float64).reshape(-1, len(STAGES))
        np.savetxt(out_dir / name, np.column_stack([np.arange(len(arr)), arr]),
                   delimiter=",", header=header, comments="", fmt=["%d"] + ["%.4f"] * len(STAGES))

    lat = np.array(rows, dtype=np.float64)
    stats = {s: latency_stats(lat[:, k]) for k, s in enumerate(STAGES)}

    engine_path = Path(args.engine)
    result = {
        "engine": str(engine_path),
        "model": args.model or engine_path.stem,
        "session": args.session,
        "split": args.split,
        "num_images": len(pairs),
        "warmup": args.warmup,
        "settings": {
            "batch": 1, "streams": 1, "cuda_graph": False,
            "sync": "cudaStreamSynchronize per image",
            "host_memory": "pinned (cudaMallocHost), allocated once",
            "excluded_from_timing": ["image/mask file read + decode", "confusion matrix update"],
        },
        "wall_clock": {
            "start": wall_start, "end": wall_end, "duration_s": wall_end - wall_start,
            "start_local": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(wall_start)),
            "end_local": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(wall_end)),
        },
        "fps_e2e": 1000.0 / stats["e2e"]["mean"],
        "fps_compute": 1000.0 / stats["compute"]["mean"],
        "latency_ms": stats,
        "engine_info": {**runner.info(), "engine_file_bytes": engine_path.stat().st_size},
        "process_max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "versions": {"tensorrt": trt.__version__, "numpy": np.__version__, "python": platform.python_version()},
    }

    if args.miou:
        result["metrics"] = seg_metrics(cm)

    (out_dir / "session.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    runner.close()

    e2e, comp = stats["e2e"], stats["compute"]
    print(f"done in {wall_end - wall_start:.1f}s")
    print(f"  e2e     mean {e2e['mean']:.3f} ms | P99 {e2e['p99']:.3f} ms | {result['fps_e2e']:.1f} FPS")
    print(f"  compute mean {comp['mean']:.3f} ms | P99 {comp['p99']:.3f} ms")
    if args.miou:
        print(f"  mIoU {result['metrics']['miou']:.4f}")
    print(f"saved {out_dir}")


def parse_args():
    p = argparse.ArgumentParser(description="Jetson TensorRT 벤치마크 (engine 1개, 세션 1회)")

    p.add_argument("--engine", required=True)
    p.add_argument("--out-dir", required=True, help="이 세션 결과 폴더")
    p.add_argument("--model", default="", help="결과에 기록할 모델 이름 (기본: engine 파일명)")
    p.add_argument("--session", type=int, default=1)

    p.add_argument("--manifest", default=str(ROOT / "manifests/split_frame_seed42.json"))
    p.add_argument("--data-root", default="", help="Jetson의 데이터 폴더 (manifest의 PC 경로 대신 사용)")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--limit", type=int, default=0, help="앞에서부터 N장만 (빠른 동작 확인용)")

    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--miou", action=argparse.BooleanOptionalAction, default=True,
                   help="mIoU도 계산 (--no-miou로 끄기)")

    return p.parse_args()


if __name__ == "__main__":
    run_session(parse_args())


"""
실행 명령어 예시 (jetson_experiments/ 안에서, 보통은 run_jetson_bench.sh로 실행):
    python3 bench_jetson.py --engine ../trained_models/engine/effdet_seg_160_3_64_3_seed_17_fp16.engine \
        --out-dir jeston_bench/test_run --data-root /mnt/ssd/서피스마스킹 --limit 200
"""
