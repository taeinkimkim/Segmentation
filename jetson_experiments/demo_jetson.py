"""
실험 B: 프로토타입 end-to-end 측정 (카메라 → 추론 → 오버레이 → 화면 표시)

한 프로세스로 --duration 초 동안 끊김 없이 실행하면서 프레임마다 단계별 시간과 시각(epoch)을 기록한다.
tegrastats / 외부 전력계 로그와 같은 시간축으로 맞춰 장시간 발열·전력 분석에 사용한다.
(보통은 run_jetson_demo.sh로 실행)

프레임 1장 처리 순서 (단일 스레드, 순차 처리)
    capture     : cap.read()가 프레임을 돌려줄 때까지 (카메라 다음 프레임 대기 포함)
    ① preprocess: BGR→RGB → resize(BILINEAR, PIL) → 정규화 → pinned 버퍼   (bench_jetson.py와 동일)
    ② h2d / ③ compute / ④ d2h                                           (CUDA event)
    ⑤ postprocess: argmax → 클래스 맵
    ⑥ overlay   : 색칠 → 프레임 크기로 resize(NEAREST) → 원본과 반투명 합성 + FPS 표시
    ⑦ display   : cv2.imshow + waitKey(1) 반환까지 (모니터 실제 표시 시점은 아님)
    e2e         = ① 시작 ~ ⑦ 끝   (프레임을 받은 뒤 화면에 넘기기까지 처리 지연시간)
    interval    = 이전 프레임 ⑦ 끝 ~ 이번 프레임 ⑦ 끝   (1000 / interval = 지속 FPS)
    gpu_mhz     : ⑦ 끝난 직후 읽은 GPU 현재 클럭 (sysfs devfreq cur_freq, 시간 측정 구간 밖에서 읽음)
                  JetPack 버전에 따라 tegrastats가 GR3D 클럭(MHz)을 출력하지 않아 따로 기록한다.
"""

import argparse
import gc
import json
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from bench_jetson import TrtRunner, argmax_channels, latency_stats, preprocess, trt
from seg.labels import COLOR_PALETTE

STAGES = ["capture", "preprocess", "h2d", "compute", "d2h", "postprocess", "overlay", "display", "e2e", "interval"]
PALETTE_BGR = np.ascontiguousarray(COLOR_PALETTE[:, ::-1])
GPU_DEVFREQ_KEYS = ("gpu", "ga10b", "gv11b", "gp10b")  # Orin / Xavier / TX2 GPU devfreq 이름


# ===================================================================
# GPU 클럭 (sysfs devfreq)
# ===================================================================
class GpuClock:
    """
    GPU 현재 클럭을 sysfs devfreq에서 읽는다 (root 권한 불필요).
        자동 탐색: /sys/class/devfreq/ 아래 이름에 gpu / ga10b 등이 들어간 폴더
        --gpu-freq-path: devfreq 폴더 또는 cur_freq 파일을 직접 지정
    찾지 못하면 nan을 기록한다 (측정은 계속 진행).
    """

    def __init__(self, path: str = ""):
        self.dir = None
        self.fd = None

        target = Path(path) if path else self._find()
        if target is not None:
            freq_file = target if target.is_file() else target / "cur_freq"
            self.dir = freq_file.parent
            try:
                self.fd = os.open(freq_file, os.O_RDONLY)
            except OSError as e:
                print(f"!! GPU 클럭 파일을 열 수 없습니다: {freq_file} ({e})")

        if self.fd is None:
            print("!! GPU 클럭을 기록하지 않습니다 (--gpu-freq-path로 devfreq 폴더 지정 가능)")

    @staticmethod
    def _find():
        root = Path("/sys/class/devfreq")
        if not root.is_dir():
            return None
        for d in sorted(root.iterdir()):
            if any(k in d.name.lower() for k in GPU_DEVFREQ_KEYS) and (d / "cur_freq").exists():
                return d
        return None

    def read_mhz(self) -> float:
        """현재 GPU 클럭 (MHz). sysfs는 offset 0부터 읽을 때마다 값을 새로 만든다."""
        if self.fd is None:
            return float("nan")
        try:
            return int(os.pread(self.fd, 32, 0)) / 1e6
        except (OSError, ValueError):
            return float("nan")

    def info(self) -> dict:
        """governor, 설정된 min/max 클럭 → clocks_locked (jetson_clocks 적용 여부 판단용)"""
        if self.fd is None:
            return {"path": None}

        def get(name):
            try:
                return (self.dir / name).read_text().strip()
            except OSError:
                return None

        def mhz(v):
            return int(v) / 1e6 if v and v.isdigit() else None

        lo, hi = mhz(get("min_freq")), mhz(get("max_freq"))
        avail = get("available_frequencies")
        return {
            "path": str(self.dir),
            "governor": get("governor"),
            "min_freq_mhz": lo,
            "max_freq_mhz": hi,
            "available_mhz": [int(v) / 1e6 for v in avail.split() if v.isdigit()] if avail else None,
            "clocks_locked": (lo == hi) if lo is not None and hi is not None else None,
        }

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


# ===================================================================
# 카메라
# ===================================================================
def open_source(args) -> cv2.VideoCapture:
    """
    --source 0, 1, ...      USB 카메라 (V4L2)
    --source "... ! ..."    GStreamer 파이프라인 (CSI 카메라 등)
    --source video.mp4      동영상 파일 (동작 확인용, 카메라 속도 제한 없음)
    """

    src = args.source

    if src.isdigit():
        cap = cv2.VideoCapture(int(src), cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 처리가 늦을 때 오래된 프레임이 쌓이지 않도록
    elif "!" in src:
        cap = cv2.VideoCapture(src, cv2.CAP_GSTREAMER)
    else:
        cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        raise RuntimeError(f"입력을 열 수 없습니다: {src}")

    return cap


def camera_info(cap, args) -> dict:
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    return {
        "source": args.source,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps_reported": cap.get(cv2.CAP_PROP_FPS),
        "fourcc": "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)) if fourcc else "",
        "backend": cap.getBackendName(),
    }


# ===================================================================
# 온도 기준 (throttling 시작 온도 등)
# ===================================================================
def thermal_trips() -> dict:
    """
    /sys/class/thermal/thermal_zone*/trip_point_*  →  {zone 이름: [{type, temp_c}, ...]}
    type: active(팬 제어) / passive(클럭을 낮추는 throttling) / hot / critical(강제 종료)
    summarize_demo.py가 tj zone의 passive/hot 중 가장 낮은 온도를 throttling 기준선으로 쓴다.
    """

    zones = {}
    for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            name = (z / "type").read_text().strip()
        except OSError:
            continue

        trips = []
        for f in sorted(z.glob("trip_point_*_temp")):
            idx = f.name.split("_")[2]
            try:
                trips.append({"type": (z / f"trip_point_{idx}_type").read_text().strip(),
                              "temp_c": int(f.read_text()) / 1000})
            except (OSError, ValueError):
                continue
        zones[name] = trips

    return zones


# ===================================================================
# 실행
# ===================================================================
def run(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runner = TrtRunner(Path(args.engine))
    size_hw = runner.input_hw
    logits = runner.out_host[0]

    cap = open_source(args)
    cam = camera_info(cap, args)

    gpu = GpuClock(args.gpu_freq_path)
    gpu_info = gpu.info()  # 시작 시점 설정 (jetson_clocks 적용 여부)

    win = "segmentation"
    if args.display:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        if args.fullscreen:
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    print(f"engine : {args.engine}")
    print(f"camera : {cam}")
    if gpu_info["path"]:
        print(f"gpu clk: {gpu_info['path']} | governor {gpu_info['governor']} | "
              f"{gpu_info['min_freq_mhz']}~{gpu_info['max_freq_mhz']} MHz | locked {gpu_info['clocks_locked']}")
    print(f"run    : warm-up {args.warmup_sec}s + {args.duration}s ('q'로 중단)")

    is_file = not args.source.isdigit() and "!" not in args.source
    rows = []  # 측정 구간 프레임 (epoch, stage...)
    n_warm = 0
    stopped_by_user = False

    gc.collect()
    gc.disable()  # 자동 GC 끔 → 아래에서 주기적으로 직접 정리

    t_start = time.time()
    t_measure = t_start + args.warmup_sec
    t_end = t_measure + args.duration
    prev_done = time.perf_counter_ns()
    fps_shown = 0.0

    while True:
        # --- capture
        c0 = time.perf_counter_ns()
        ok, frame = cap.read()
        if not ok:
            if is_file:  # 동영상 끝 → 처음부터 반복
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            raise RuntimeError("카메라 프레임을 읽지 못했습니다")

        # --- ① preprocess
        t0 = time.perf_counter_ns()
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        preprocess(image, size_hw, runner.in_host)
        t1 = time.perf_counter_ns()

        # --- ②③④ inference
        h2d, compute, d2h = runner.infer()
        t2 = time.perf_counter_ns()

        # --- ⑤ postprocess
        pred = argmax_channels(logits)
        t3 = time.perf_counter_ns()

        # --- ⑥ overlay
        color = cv2.resize(PALETTE_BGR[pred], (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
        vis = cv2.addWeighted(frame, 1 - args.alpha, color, args.alpha, 0)
        cv2.putText(vis, f"{fps_shown:5.1f} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        t4 = time.perf_counter_ns()

        # --- ⑦ display
        key = -1
        if args.display:
            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
        t5 = time.perf_counter_ns()

        interval = (t5 - prev_done) / 1e6
        prev_done = t5
        fps_shown = 0.9 * fps_shown + 0.1 * (1000 / interval) if fps_shown else 1000 / interval

        now = time.time()
        if now >= t_measure:
            gpu_mhz = gpu.read_mhz()  # 측정 구간 밖 (다음 프레임 interval에만 수십 µs 영향)
            rows.append((now, (t0 - c0) / 1e6, (t1 - t0) / 1e6, h2d, compute, d2h,
                         (t3 - t2) / 1e6, (t4 - t3) / 1e6, (t5 - t4) / 1e6, (t5 - t0) / 1e6, interval, gpu_mhz))

            if len(rows) % 1000 == 0:
                gc.collect()  # 처리 시간(e2e)에는 포함되지 않음 (다음 프레임 interval에만 영향)
                elapsed = now - t_measure
                print(f"  {elapsed / 60:5.1f} min | {len(rows)} frames | {len(rows) / elapsed:5.1f} FPS")
        else:
            n_warm += 1

        if key == ord("q"):
            stopped_by_user = True
            break
        if now >= t_end:
            break

    gc.enable()
    gpu_info_end = gpu.info()  # 끝난 시점 설정 (측정 중 바뀌었는지 확인용)
    gpu.close()
    cap.release()
    cv2.destroyAllWindows()

    # ---------------------------------------------------------------
    # 저장
    # ---------------------------------------------------------------
    arr = np.array(rows, dtype=np.float64)
    header = "time," + ",".join(f"{s}_ms" for s in STAGES) + ",gpu_mhz"
    np.savetxt(out_dir / "frames.csv", arr, delimiter=",", header=header, comments="",
               fmt=["%.6f"] + ["%.4f"] * len(STAGES) + ["%.1f"])

    measured_s = arr[-1, 0] - t_measure if len(arr) else 0.0
    stats = {s: latency_stats(arr[:, k + 1]) for k, s in enumerate(STAGES)} if len(arr) > 1 else {}

    clk = arr[:, -1] if len(arr) else np.array([])
    clk = clk[np.isfinite(clk)]
    gpu_clock = {
        **gpu_info,
        "settings_changed_during_run": gpu_info_end != gpu_info,
        "observed_mhz": {"min": float(clk.min()), "max": float(clk.max()), "mean": float(clk.mean()),
                         "num_samples": int(len(clk))} if len(clk) else None,
    }

    engine_path = Path(args.engine)
    result = {
        "engine": str(engine_path),
        "model": args.model or engine_path.stem,
        "camera": cam,
        "settings": {
            "pipeline": "single thread, sequential (capture → preprocess → infer → argmax → overlay → display)",
            "batch": 1, "streams": 1, "cuda_graph": False,
            "resize": "PIL BILINEAR (same as training)", "overlay_alpha": args.alpha,
            "display": args.display, "fullscreen": args.fullscreen,
            "display_time_definition": "cv2.imshow + cv2.waitKey(1) return (not photon-to-screen)",
        },
        "warmup_sec": args.warmup_sec,
        "warmup_frames": n_warm,
        "duration_sec_target": args.duration,
        "stopped_by_user": stopped_by_user,
        "wall_clock": {
            "start": t_measure, "end": t_measure + measured_s, "duration_s": measured_s,
            "start_local": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_measure)),
            "end_local": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_measure + measured_s)),
        },
        "num_frames": len(arr),
        "fps_sustained": len(arr) / measured_s if measured_s else None,
        "latency_ms": stats,
        "gpu_clock": gpu_clock,
        "thermal_trips": thermal_trips(),
        "engine_info": {**runner.info(), "engine_file_bytes": engine_path.stat().st_size},
        "versions": {"tensorrt": trt.__version__, "opencv": cv2.__version__, "python": platform.python_version()},
    }

    (out_dir / "demo.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    runner.close()

    if stats:
        print(f"done: {len(arr)} frames in {measured_s:.0f}s | sustained {result['fps_sustained']:.1f} FPS")
        print(f"  e2e     mean {stats['e2e']['mean']:.2f} ms | P99 {stats['e2e']['p99']:.2f} ms")
        print(f"  compute mean {stats['compute']['mean']:.2f} ms | capture wait mean {stats['capture']['mean']:.2f} ms")
        o = gpu_clock["observed_mhz"]
        if o:
            print(f"  GPU clk {o['min']:.0f}~{o['max']:.0f} MHz (mean {o['mean']:.0f}) | locked {gpu_clock['clocks_locked']}")
    print(f"saved {out_dir}")


def parse_args():
    p = argparse.ArgumentParser(description="Jetson 프로토타입 end-to-end 측정 (카메라 + 화면 표시)")

    p.add_argument("--engine", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default="")

    p.add_argument("--source", default="0", help="카메라 번호 / GStreamer 파이프라인 / 동영상 파일")
    p.add_argument("--width", type=int, default=640, help="USB 카메라 요청 해상도")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30, help="USB 카메라 요청 FPS")
    p.add_argument("--fourcc", default="MJPG", help="USB 카메라 포맷 (MJPG / YUYV)")

    p.add_argument("--duration", type=float, default=1800, help="측정 시간 (초, warm-up 제외)")
    p.add_argument("--warmup-sec", type=float, default=10, help="처음 N초는 기록에서 제외")
    p.add_argument("--alpha", type=float, default=0.5, help="오버레이 투명도")
    p.add_argument("--display", action=argparse.BooleanOptionalAction, default=True,
                   help="--no-display: 화면 표시 없이 (동작 확인용)")
    p.add_argument("--fullscreen", action="store_true")
    p.add_argument("--gpu-freq-path", default="",
                   help="GPU devfreq 폴더 또는 cur_freq 파일 (기본: /sys/class/devfreq에서 자동 탐색)")

    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())


"""
실행 명령어 예시 (jetson_experiments/ 안에서, 보통은 run_jetson_demo.sh로 실행):
    python3 demo_jetson.py --engine ../trained_models/engine/<model>_fp16.engine --out-dir jetson_demo/test --duration 60
    python3 demo_jetson.py ... --source test.mp4 --no-display          # 카메라 없이 동작 확인
    python3 demo_jetson.py ... --gpu-freq-path /sys/class/devfreq/17000000.gpu   # GPU 클럭 경로 직접 지정

GPU 클럭 경로 확인 (Jetson에서):
    ls /sys/class/devfreq/                   # 17000000.gpu 같은 이름
    cat /sys/class/devfreq/*gpu*/cur_freq    # Hz 단위

CSI 카메라 (GStreamer) 예:
    --source "nvarguscamerasrc ! video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1 ! \
              nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1"
"""
