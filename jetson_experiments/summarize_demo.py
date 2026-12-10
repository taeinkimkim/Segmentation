"""
run_jetson_demo.sh 결과 집계 (장시간 동작 / 발열 / 전력)

입력: <out>/demo.json, frames.csv, tegrastats.log, marks.csv
출력:
    timeseries.csv  --bin 초 단위 구간별 FPS, 지연시간(mean/P99), 전력, 온도, GPU/EMC 클럭, RAM
    summary.json    전체 요약 + throttling 판정 + (옵션) 배터리 가동 시간 추정
GPU 클럭: frames.csv의 gpu_mhz (demo_jetson.py가 sysfs에서 기록)를 우선 쓰고, 없으면 tegrastats GR3D 클럭을 쓴다.
    timeseries.png  시간 변화 그래프 (+ timeseries.pdf, matplotlib이 있을 때만)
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


def load_power_csv(path: Path) -> list:
    """외부 전력계 1분 평균 전력 (W): 한 줄에 한 구간, 마지막 열의 숫자 (헤더 등 숫자가 아닌 줄은 건너뜀)"""
    values = []
    for line in path.read_text().splitlines():
        try:
            values.append(float(line.strip().split(",")[-1]))
        except ValueError:
            continue
    return values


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
        row = {"model": demo["model"], "t_min": (a - t0) / 60, "t_mid_min": ((a + b) / 2 - t0) / 60,
               "frames": n, "fps": n / (b - a) if b > a else None}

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

    # 외부 전력계 1분 평균값 (--system-power-csv): 구간 순서대로 붙임
    ext = load_power_csv(Path(args.system_power_csv)) if args.system_power_csv else []
    if ext:
        if len(ext) != len(rows):
            print(f"!! 외부 전력계 값 {len(ext)}개 ≠ 구간 {len(rows)}개: 앞에서부터 겹치는 만큼만 사용")
        for row, v in zip(rows, ext):
            row["system_power_ext_w"] = v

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

    thr_c, thr_src = throttle_threshold(demo, args.throttle_temp_c)
    tj_max = whole.get("temp_tj_max_c")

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
            "throttle_temp_c": thr_c,
            "throttle_temp_source": thr_src,
            "tj_margin_c": (thr_c - tj_max) if thr_c is not None and tj_max is not None else None,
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
        "power_system_external_per_bin": {
            "source": args.system_power_csv, "n_bins": len(ext),
            "mean_w": float(np.mean(ext)), "std_w": float(np.std(ext, ddof=1)) if len(ext) > 1 else 0.0,
            "min_w": float(np.min(ext)), "max_w": float(np.max(ext)),
        } if ext else None,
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
    if thr_c is not None:
        print(f"throttle   : {thr_c:.1f}C ({thr_src}) → Tj 여유 {f(th['tj_margin_c'], '.1f')}C")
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

    plot(rows, out / "timeseries.png")
    print(f"saved {out}/timeseries.csv, summary.json")


def throttle_threshold(demo: dict, override: float = 0):
    """
    throttling 시작 온도 (°C)와 출처
        --throttle-temp-c 를 주면 그 값
        아니면 demo.json의 thermal_trips에서 tj zone의 passive/hot trip point 중 가장 낮은 온도
        (active trip은 팬 제어용이라 제외)
    """

    if override:
        return override, "--throttle-temp-c"

    for zone, trips in (demo.get("thermal_trips") or {}).items():
        if "tj" in zone.lower():
            temps = [t["temp_c"] for t in trips if t["type"] in ("passive", "hot") and t["temp_c"] > 0]
            if temps:
                return min(temps), f"{zone} trip point"

    return None, None


# 그래프 색 (색각 이상 검사 통과한 2색) / 글자 / 격자
C_BLUE, C_ORANGE = "#257de0", "#f47230"
C_TEXT, C_TEXT2, C_GRID = "#191919", "#666666", "#e6e6e6"


def plot(rows, path):
    """
    시간 변화 그래프 (2행 2열, 논문용): (a) 처리량 (b) end-to-end 지연시간 (c) 접합부 온도 (d) 모듈 전력
    점마다 값을 다 적으면 읽을 수 없으므로 각 선의 최고점 / 최저점에만 값을 적고,
    점선은 30개 구간 값의 평균 (표의 mean과 같은 값, 오른쪽 끝에 값 표시).
    모든 점의 정확한 값은 timeseries.csv. PNG와 PDF(벡터)로 저장.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator
    except ImportError:
        print("(matplotlib 없음: timeseries.png 생략)")
        return

    t = np.array([r["t_mid_min"] for r in rows])  # 점은 구간 가운데 (0~1분 구간 → 0.5분)
    t_end = 2 * rows[-1]["t_mid_min"] - rows[-1]["t_min"]  # 마지막 구간 끝 (= 측정 끝)

    def series(key):
        return np.array([r.get(key, np.nan) for r in rows], dtype=float)

    # (제목, 단위, y 눈금 형식, 값 표시 형식, [(열, 이름, 색, 마커)], 평균 점선 표시)
    #   온도는 tj만: tj는 여러 온도 센서 중 최고값이라 gpu/cpu 온도와 겹침
    #   GPU 클럭은 jetson_clocks로 고정되어 일정하므로 그래프 대신 표/summary.json으로 보고
    panels = [
        ("(a) Sustained throughput", "FPS", "%.2f", ".2f", [("fps", "Throughput", C_BLUE, "o")], True),
        ("(b) End-to-end latency", "ms", "%.1f", ".2f",
         [("e2e_mean_ms", "Mean", C_BLUE, "o"), ("e2e_p99_ms", "P99", C_ORANGE, "s")], True),
        ("(c) Junction temperature", "°C", "%.1f", ".1f", [("temp_tj_max_c", "Junction temperature", C_BLUE, "o")], True),
        ("(d) Jetson module power", "W", "%.2f", ".2f", [("VDD_IN_avg_w", "Module power", C_BLUE, "o")], True),
    ]

    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "axes.edgecolor": "black",
                         "xtick.color": "black", "ytick.color": "black", "axes.labelcolor": "black"})

    def label_point(ax, x, y, text, above):
        """점 위(최고점) / 아래(최저점)에 값. 양 끝 점은 글자가 축 밖으로 나가지 않게 정렬을 바꿈"""
        ha = "left" if x < t_end * 0.08 else "right" if x > t_end * 0.92 else "center"
        ax.annotate(text, (x, y), xytext=(0, 6 if above else -6), textcoords="offset points",
                    ha=ha, va="bottom" if above else "top", fontsize=7.5, color=C_TEXT,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), sharex=True)
    for ax, (title, unit, tick_fmt, val_fmt, lines, mean_line) in zip(axes.flat, panels):
        ax.set_xlim(0, t_end)
        for key, name, color, marker in lines:
            y = series(key)
            ax.plot(t, y, color=color, linewidth=1.5, solid_joinstyle="round", solid_capstyle="round",
                    marker=marker, markersize=4.5, markeredgecolor="white", markeredgewidth=0.8, label=name)

            # 최고점 / 최저점 값
            i_max, i_min = int(np.nanargmax(y)), int(np.nanargmin(y))
            label_point(ax, t[i_max], y[i_max], f"max {y[i_max]:{val_fmt}}", above=True)
            label_point(ax, t[i_min], y[i_min], f"min {y[i_min]:{val_fmt}}", above=False)

            if mean_line:  # 30개 구간 값의 평균: 점선 + 오른쪽 끝(축 밖)에 값
                #   선이 여러 개면 점선을 선 색으로 (어느 선의 평균인지는 위치 + 범례로 구분)
                m = np.nanmean(y)
                multi = len(lines) > 1
                ax.axhline(m, color=color if multi else C_TEXT2, linewidth=0.9, linestyle=(0, (4, 3)),
                           alpha=0.8 if multi else 1.0, zorder=0)
                ax.annotate(f"mean\n{m:{val_fmt}}", (t_end, m), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=7.5, color=C_TEXT2, annotation_clip=False)

        ax.set_title(title, fontsize=10, color=C_TEXT)
        ax.set_ylabel(unit)
        ax.margins(y=0.18)  # 최고 / 최저 값 글자 자리
        ax.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))  # 0.01 / 0.02 / 0.05 단위 눈금
        ax.yaxis.set_major_formatter(FormatStrFormatter(tick_fmt))
        ax.grid(axis="y", color=C_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.xaxis.set_major_locator(MultipleLocator(5))
        if len(lines) > 1:
            ax.legend(loc="center right", fontsize=8, frameon=False)

    for ax in axes[-1]:
        ax.set_xlabel("Time (min)")
    fig.tight_layout(h_pad=4.0, w_pad=3.0)  # h_pad: 위아래 행 사이 간격
    fig.savefig(path, dpi=300)
    fig.savefig(Path(path).with_suffix(".pdf"))  # 논문용 벡터 그림
    plt.close(fig)
    print(f"saved {path} (+ .pdf)")


def parse_args():
    p = argparse.ArgumentParser(description="run_jetson_demo.sh 결과 집계")
    p.add_argument("out_dir")
    p.add_argument("--bin", type=float, default=60, help="시계열 구간 (초)")
    p.add_argument("--throttle-tol", type=float, default=0.05, help="GPU 클럭이 최대값보다 이 비율 이상 떨어지면 throttling")
    p.add_argument("--battery-wh", type=float, default=0, help="배터리 용량 (Wh). 주면 가동 시간 추정")
    p.add_argument("--usable-ratio", type=float, default=0.85, help="배터리에서 실제 쓸 수 있는 비율 (변환 손실 등)")
    p.add_argument("--system-power-w", type=float, default=0, help="외부 전력계로 잰 측정 구간 평균 전력 (W)")
    p.add_argument("--system-power-csv", default="",
                   help="외부 전력계 1분 평균 전력 파일 (한 줄에 한 값, 구간 순서대로) → timeseries 열/그래프 추가")
    p.add_argument("--throttle-temp-c", type=float, default=0,
                   help="throttling 시작 온도 (°C). 안 주면 demo.json의 thermal trip point 사용 (Tj 여유 계산)")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())


"""
실행 명령어 예시 (jetson_experiments/ 안에서):
    python3 summarize_demo.py jetson_demo/<날짜_시각>_<모델>
    python3 summarize_demo.py jetson_demo/<날짜_시각>_<모델> --battery-wh 74 --system-power-w 11.3   # 외부 전력계 평균값으로 배터리 추정
    python3 summarize_demo.py jetson_demo/<날짜_시각>_<모델> --throttle-temp-c 99   # trip point 기록이 없는 예전 결과
    python3 summarize_demo.py jetson_demo/<날짜_시각>_<모델> --system-power-csv system_power_1min.csv   # 외부 전력계 그래프 추가

throttling 시작 온도 확인 (Jetson에서):
    for z in /sys/class/thermal/thermal_zone*; do echo "== $(cat $z/type)"; for t in $z/trip_point_*_temp; do echo "  $(cat ${t%_temp}_type) $(cat $t)"; done; done   # m°C
"""
