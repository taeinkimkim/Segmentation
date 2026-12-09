"""
run_jetson_demo.sh 결과 집계 (장시간 동작 / 발열 / 전력)

입력: <out>/demo.json, frames.csv, tegrastats.log, marks.csv
출력:
    timeseries.csv  --bin 초 단위 구간별 FPS, 지연시간(mean/P99), 전력, 온도, GPU/EMC 클럭, RAM
    summary.json    전체 요약 + throttling 판정 + (옵션) 배터리 가동 시간 추정
GPU 클럭: frames.csv의 gpu_mhz (demo_jetson.py가 sysfs에서 기록)를 우선 쓰고, 없으면 tegrastats GR3D 클럭을 쓴다.
    timeseries.png  시간 변화 그래프 (matplotlib이 있을 때만)
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from summarize_bench import parse_tegrastats, window_stats, write_csv


def load_frames(path: Path):
    with open(path) as f:
        header = f.readline().strip().split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return header, data


def main(args):
    out = Path(args.out_dir)
    demo = json.loads((out / "demo.json").read_text())
    header, fr = load_frames(out / "frames.csv")
    col = {name: i for i, name in enumerate(header)}
    clk_col = col.get("gpu_mhz")
    if clk_col is not None and not np.isfinite(fr[:, clk_col]).any():
        clk_col = None  # 기록 실패 (전부 nan)

    samples = parse_tegrastats(out / "tegrastats.log")

    idle = {}
    if (out / "marks.csv").exists():
        with open(out / "marks.csv") as f:
            for row in csv.DictReader(f):
                idle[row["label"]] = window_stats(samples, float(row["start"]), float(row["end"]))
    idle_w = idle.get("idle_before", {}).get("VDD_IN_avg_w")

    w = demo["wall_clock"]
    t0, t1 = w["start"], w["end"]

    # ---------------------------------------------------------------
    # 1. 구간별 시계열
    # ---------------------------------------------------------------
    rows = []
    edges = np.arange(t0, t1 + 1e-9, args.bin)
    if t1 - edges[-1] >= args.bin / 2 or len(edges) < 2:  # 마지막 자투리 구간은 절반 이상일 때만 포함
        edges = np.append(edges, t1)

    for a, b in zip(edges[:-1], edges[1:]):
        m = (fr[:, 0] >= a) & (fr[:, 0] < b)
        n = int(m.sum())
        row = {"model": demo["model"], "t_min": (a - t0) / 60, "frames": n, "fps": n / (b - a) if b > a else None}

        if n:
            e2e = fr[m, col["e2e_ms"]]
            row["e2e_mean_ms"] = float(e2e.mean())
            row["e2e_p99_ms"] = float(np.percentile(e2e, 99))
            row["compute_mean_ms"] = float(fr[m, col["compute_ms"]].mean())

        tg = window_stats(samples, a, b)
        for key in ("VDD_IN_avg_w", "VDD_CPU_GPU_CV_avg_w", "VDD_SOC_avg_w",
                    "temp_tj_max_c", "temp_gpu_max_c", "temp_cpu_max_c",
                    "gpu_mhz_mean", "gpu_mhz_min", "emc_mhz_min", "gpu_load_mean", "ram_peak_mb"):
            if key in tg:
                row[key] = tg[key]

        if clk_col is not None and n:  # sysfs 클럭이 있으면 tegrastats 값 대신 사용
            g = fr[m, clk_col]
            g = g[np.isfinite(g)]
            if len(g):
                row["gpu_mhz_mean"], row["gpu_mhz_min"] = float(g.mean()), float(g.min())

        rows.append(row)

    write_csv(out / "timeseries.csv", rows)

    # ---------------------------------------------------------------
    # 2. 전체 요약
    # ---------------------------------------------------------------
    whole = window_stats(samples, t0, t1)
    first, last = rows[0], rows[-1]

    # GPU 클럭 → throttling 판정
    #   jetson_clocks로 클럭이 고정된 경우(clocks_locked): 설정 최대 클럭보다 tol 이상 떨어지면 throttling
    #   고정되지 않은 경우(DVFS): 부하에 따라 클럭이 원래 바뀌므로 판정하지 않음 (None)
    clk_info = demo.get("gpu_clock") or {}
    if clk_col is not None:
        g = fr[:, clk_col]
        gpu_all, gpu_source = g[np.isfinite(g)].tolist(), "sysfs devfreq cur_freq (per frame)"
    else:
        gpu_all = [s["gpu_mhz"] for s in samples if t0 <= s["t"] <= t1 and "gpu_mhz" in s]
        gpu_source = "tegrastats GR3D_FREQ" if gpu_all else None
    gpu_max = max(gpu_all) if gpu_all else None
    gpu_min = min(gpu_all) if gpu_all else None
    gpu_mean = float(np.mean(gpu_all)) if gpu_all else None

    locked = clk_info.get("clocks_locked")
    ref_mhz = clk_info.get("max_freq_mhz") if locked else gpu_max
    if not gpu_all or locked is False:
        throttled = None
    else:
        throttled = gpu_min < ref_mhz * (1 - args.throttle_tol)
    if locked is False:
        rule = "not evaluated: GPU clocks not locked (DVFS), clock changes follow load (run sudo jetson_clocks)"
    elif locked:
        rule = f"GPU clock dropped more than {args.throttle_tol:.0%} below the locked max ({ref_mhz:.0f} MHz)"
    else:
        rule = f"GPU clock dropped more than {args.throttle_tol:.0%} below its max during the run"

    summary = {
        "model": demo["model"],
        "camera": demo["camera"],
        "duration_min": w["duration_s"] / 60,
        "num_frames": demo["num_frames"],
        "fps_sustained": demo["fps_sustained"],
        "latency_ms": {k: demo["latency_ms"][k] for k in ("e2e", "compute", "capture", "interval")
                       if k in demo["latency_ms"]},
        "stage_mean_ms": {k: v["mean"] for k, v in demo["latency_ms"].items()},
        "drift_first_vs_last_bin": {
            "fps": [first.get("fps"), last.get("fps")],
            "e2e_mean_ms": [first.get("e2e_mean_ms"), last.get("e2e_mean_ms")],
            "temp_tj_c": [first.get("temp_tj_max_c"), last.get("temp_tj_max_c")],
        },
        "thermal": {
            "temp_max_c": {k[5:-6]: v for k, v in whole.items() if k.startswith("temp_")},
            "gpu_mhz_min": gpu_min, "gpu_mhz_max": gpu_max, "gpu_mhz_mean": gpu_mean,
            "gpu_mhz_source": gpu_source,
            "gpu_governor": clk_info.get("governor"),
            "gpu_clocks_locked": locked,
            "gpu_max_freq_mhz_setting": clk_info.get("max_freq_mhz"),
            "gpu_settings_changed_during_run": clk_info.get("settings_changed_during_run"),
            "emc_mhz_min": whole.get("emc_mhz_min"),
            "throttling_detected": throttled,
            "throttling_rule": rule,
        },
        "power_module_tegrastats": {
            "idle_w": idle_w,
            "avg_w": whole.get("VDD_IN_avg_w"),
            "peak_w": whole.get("VDD_IN_peak_w"),
            "delta_w": (whole["VDD_IN_avg_w"] - idle_w) if idle_w and "VDD_IN_avg_w" in whole else None,
            "energy_mj_per_frame": (whole["VDD_IN_avg_w"] * 1000 / demo["fps_sustained"])
                                   if "VDD_IN_avg_w" in whole and demo["fps_sustained"] else None,
        },
        "ram_peak_mb": whole.get("ram_peak_mb"),
        "measurement_window": {"start_local": w["start_local"], "end_local": w["end_local"],
                               "start_epoch": t0, "end_epoch": t1},
    }

    # 배터리 가동 시간 (외부 전력계 평균값을 넣으면 그 값 기준, 없으면 모듈 전력 기준)
    if args.battery_wh:
        p_sys = args.system_power_w or whole.get("VDD_IN_avg_w")
        if p_sys:
            summary["battery_estimate"] = {
                "battery_wh": args.battery_wh,
                "usable_ratio": args.usable_ratio,
                "power_w": p_sys,
                "power_source": "external meter (system)" if args.system_power_w else "tegrastats VDD_IN (module only)",
                "runtime_h": args.battery_wh * args.usable_ratio / p_sys,
            }

    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # ---------------------------------------------------------------
    # 3. 출력 / 그래프
    # ---------------------------------------------------------------
    e2e = demo["latency_ms"]["e2e"]
    pw = summary["power_module_tegrastats"]
    th = summary["thermal"]

    def f(v, fmt):
        return "-" if v is None else format(v, fmt)

    print(f"model      : {summary['model']}")
    print(f"duration   : {summary['duration_min']:.1f} min, {summary['num_frames']} frames")
    print(f"FPS        : {f(summary['fps_sustained'], '.1f')} (first bin {f(first.get('fps'), '.1f')} → last bin {f(last.get('fps'), '.1f')})")
    print(f"e2e        : mean {e2e['mean']:.2f} ms | P99 {e2e['p99']:.2f} ms | max {e2e['max']:.2f} ms")
    print("stages     : " + " | ".join(f"{k} {v:.2f}" for k, v in summary["stage_mean_ms"].items()
                                     if k not in ("e2e", "interval")))
    print(f"temp max   : " + ", ".join(f"{k} {v:.1f}C" for k, v in th["temp_max_c"].items()))
    print(f"GPU clock  : {f(th['gpu_mhz_min'], '.0f')}~{f(th['gpu_mhz_max'], '.0f')} MHz (locked {th['gpu_clocks_locked']},"
          f" {th['gpu_mhz_source']}) → throttling {th['throttling_detected']}")
    if th["gpu_clocks_locked"] is False:
        print("             (클럭 고정 안 됨: throttling 판정 생략. 측정 전 sudo jetson_clocks 실행 권장)")
    print(f"power (mod): idle {f(pw['idle_w'], '.2f')} W | avg {f(pw['avg_w'], '.2f')} W | peak {f(pw['peak_w'], '.2f')} W"
          f" | {f(pw['energy_mj_per_frame'], '.1f')} mJ/frame")
    if "battery_estimate" in summary:
        b = summary["battery_estimate"]
        print(f"battery    : {b['battery_wh']} Wh × {b['usable_ratio']} / {b['power_w']:.2f} W = {b['runtime_h']:.2f} h ({b['power_source']})")
    print(f"window     : {w['start_local']} ~ {w['end_local']} (외부 전력계 로그를 이 구간으로 자르기)")

    plot(rows, out / "timeseries.png", demo["model"])
    print(f"saved {out}/timeseries.csv, summary.json")


def plot(rows, path, model=""):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib 없음: timeseries.png 생략)")
        return

    t = [r["t_min"] for r in rows]

    def series(key):
        return [r.get(key, np.nan) for r in rows]

    panels = [
        ("FPS", [("fps", "FPS")]),
        ("Latency (ms)", [("e2e_mean_ms", "e2e mean"), ("e2e_p99_ms", "e2e P99"), ("compute_mean_ms", "compute")]),
        ("Temperature (°C)", [("temp_tj_max_c", "tj"), ("temp_gpu_max_c", "gpu"), ("temp_cpu_max_c", "cpu")]),
        ("GPU clock (MHz)", [("gpu_mhz_mean", "mean"), ("gpu_mhz_min", "min")]),
        ("Power (W)", [("VDD_IN_avg_w", "VDD_IN"), ("VDD_CPU_GPU_CV_avg_w", "CPU_GPU_CV"), ("VDD_SOC_avg_w", "SOC")]),
    ]

    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 2.2 * len(panels)), sharex=True)
    for ax, (title, lines) in zip(axes, panels):
        for key, label in lines:
            ax.plot(t, series(key), label=label, marker="o", markersize=2.5, linewidth=1.2)
        ax.set_ylabel(title)
        ax.grid(alpha=0.3)
        if len(lines) > 1:
            ax.legend(fontsize=8, loc="best")
    axes[-1].set_xlabel("Time (min)")
    if model:
        fig.suptitle(model, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


def parse_args():
    p = argparse.ArgumentParser(description="run_jetson_demo.sh 결과 집계")
    p.add_argument("out_dir")
    p.add_argument("--bin", type=float, default=60, help="시계열 구간 (초)")
    p.add_argument("--throttle-tol", type=float, default=0.05, help="GPU 클럭이 최대값보다 이 비율 이상 떨어지면 throttling")
    p.add_argument("--battery-wh", type=float, default=0, help="배터리 용량 (Wh). 주면 가동 시간 추정")
    p.add_argument("--usable-ratio", type=float, default=0.85, help="배터리에서 실제 쓸 수 있는 비율 (변환 손실 등)")
    p.add_argument("--system-power-w", type=float, default=0, help="외부 전력계로 잰 측정 구간 평균 전력 (W)")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())


"""
실행 명령어 예시 (jetson_experiments/ 안에서):
    python3 summarize_demo.py jetson_demo/<날짜_시각>_<모델>
    python3 summarize_demo.py jetson_demo/<날짜_시각>_<모델> --battery-wh 74 --system-power-w 11.3   # 외부 전력계 평균값으로 배터리 추정
"""
