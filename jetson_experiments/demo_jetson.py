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
"""

import argparse
import gc
import json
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

    win = "segmentation"
    if args.display:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        if args.fullscreen:
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    print(f"engine : {args.engine}")
    print(f"camera : {cam}")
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
            rows.append((now, (t0 - c0) / 1e6, (t1 - t0) / 1e6, h2d, compute, d2h,
                         (t3 - t2) / 1e6, (t4 - t3) / 1e6, (t5 - t4) / 1e6, (t5 - t0) / 1e6, interval))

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
    cap.release()
    cv2.destroyAllWindows()

    # ---------------------------------------------------------------
    # 저장
    # ---------------------------------------------------------------
    arr = np.array(rows, dtype=np.float64)
    header = "time," + ",".join(f"{s}_ms" for s in STAGES)
    np.savetxt(out_dir / "frames.csv", arr, delimiter=",", header=header, comments="",
               fmt=["%.6f"] + ["%.4f"] * len(STAGES))

    measured_s = arr[-1, 0] - t_measure if len(arr) else 0.0
    stats = {s: latency_stats(arr[:, k + 1]) for k, s in enumerate(STAGES)} if len(arr) > 1 else {}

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
        "engine_info": {**runner.info(), "engine_file_bytes": engine_path.stat().st_size},
        "versions": {"tensorrt": trt.__version__, "opencv": cv2.__version__, "python": platform.python_version()},
    }

    (out_dir / "demo.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    runner.close()

    if stats:
        print(f"done: {len(arr)} frames in {measured_s:.0f}s | sustained {result['fps_sustained']:.1f} FPS")
        print(f"  e2e     mean {stats['e2e']['mean']:.2f} ms | P99 {stats['e2e']['p99']:.2f} ms")
        print(f"  compute mean {stats['compute']['mean']:.2f} ms | capture wait mean {stats['capture']['mean']:.2f} ms")
    print(f"saved {out_dir}")


def parse_args():
    p = argparse.ArgumentParser(description="Jetson 프로토타입 end-to-end 측정 (카메라 + 화면 표시)")

    p.add_argument("--engine", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default="")

    p.add_argument("--source", default="0", help="카메라 번호 / GStreamer 파이프라인 / 동영상 파일")
    p.add_argument("--width", type=int, default=1280, help="USB 카메라 요청 해상도")
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30, help="USB 카메라 요청 FPS")
    p.add_argument("--fourcc", default="MJPG", help="USB 카메라 포맷 (MJPG / YUYV)")

    p.add_argument("--duration", type=float, default=1800, help="측정 시간 (초, warm-up 제외)")
    p.add_argument("--warmup-sec", type=float, default=10, help="처음 N초는 기록에서 제외")
    p.add_argument("--alpha", type=float, default=0.5, help="오버레이 투명도")
    p.add_argument("--display", action=argparse.BooleanOptionalAction, default=True,
                   help="--no-display: 화면 표시 없이 (동작 확인용)")
    p.add_argument("--fullscreen", action="store_true")

    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())


"""
실행 명령어 예시 (jetson_experiments/ 안에서, 보통은 run_jetson_demo.sh로 실행):
    python3 demo_jetson.py --engine ../trained_models/engine/<model>_fp16.engine --out-dir jetson_demo/test --duration 60
    python3 demo_jetson.py ... --source test.mp4 --no-display          # 카메라 없이 동작 확인

CSI 카메라 (GStreamer) 예:
    --source "nvarguscamerasrc ! video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1 ! \
              nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1"
"""
