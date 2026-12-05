"""
run_jetson_bench.sh 결과 집계

입력: <out>/<model>/session_<k>/session.json, <out>/tegrastats.log, <out>/marks.csv
출력:
    summary.csv   모델별 1행. 지연시간/FPS/전력은 timing 세션(1..N)의 mean ± std, mIoU는 session 0
    sessions.csv  모델 × 세션별 원값 (세션 간 변동 확인용)
    windows.csv   각 측정 구간의 시작/끝 시각 (외부 전력계 로그를 자를 때 사용)
"""

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

LAT_KEYS = [  # (stage, 통계)
    ("e2e", "mean"), ("e2e", "p99"), ("e2e", "std"),
    ("compute", "mean"), ("compute", "p99"),
    ("preprocess", "mean"), ("h2d", "mean"), ("d2h", "mean"), ("postprocess", "mean"),
]

RE_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
RE_GPU = re.compile(r"GR3D_FREQ (\d+)%(?:@\[?(\d+))?")
RE_EMC = re.compile(r"EMC_FREQ (\d+)%(?:@\[?(\d+))?")
RE_TEMP = re.compile(r"\b([a-zA-Z]\w*)@(-?[\d.]+)C\b")
RE_POWER = re.compile(r"\b(\w+) (\d+)mW/(\d+)mW")


# ===================================================================
# tegrastats
# ===================================================================
def parse_tegrastats(path: Path) -> list:
    """각 줄: '<epoch> <tegrastats 원문>' → dict"""

    samples = []
    if not path.exists():
        return samples

    for line in path.read_text(errors="ignore").splitlines():
        ts, _, text = line.partition(" ")
        try:
            t = float(ts)
        except ValueError:
            continue

        s = {"t": t, "power": {}, "temp": {}}

        if m := RE_RAM.search(text):
            s["ram_mb"] = int(m.group(1))
        if m := RE_GPU.search(text):
            s["gpu_load"] = int(m.group(1))
            if m.group(2):
                s["gpu_mhz"] = int(m.group(2))
        if m := RE_EMC.search(text):
            s["emc_load"] = int(m.group(1))
            if m.group(2):
                s["emc_mhz"] = int(m.group(2))
        for name, val in RE_TEMP.findall(text):
            s["temp"][name] = float(val)
        for name, cur, _avg in RE_POWER.findall(text):
            s["power"][name] = int(cur)  # 순간값 (mW)

        samples.append(s)

    return samples


def window_stats(samples: list, start: float, end: float) -> dict:
    """측정 구간 [start, end]의 tegrastats 요약"""

    win = [s for s in samples if start <= s["t"] <= end]
    out = {"n_samples": len(win)}
    if not win:
        return out

    for rail in sorted({r for s in win for r in s["power"]}):
        v = np.array([s["power"][rail] for s in win if rail in s["power"]], dtype=float) / 1000
        out[f"{rail}_avg_w"] = float(v.mean())
        out[f"{rail}_peak_w"] = float(v.max())

    for sensor in sorted({k for s in win for k in s["temp"]}):
        out[f"temp_{sensor}_max_c"] = max(s["temp"][sensor] for s in win if sensor in s["temp"])

    for key in ("gpu_load", "gpu_mhz", "emc_mhz"):
        v = [s[key] for s in win if key in s]
        if v:
            out[f"{key}_mean"] = float(np.mean(v))
            out[f"{key}_min"] = float(np.min(v))

    ram = [s["ram_mb"] for s in win if "ram_mb" in s]
    if ram:
        out["ram_peak_mb"] = max(ram)

    return out


# ===================================================================
# 집계
# ===================================================================
def mean_std(values):
    v = np.array([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return None, None
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def main(out: Path):
    samples = parse_tegrastats(out / "tegrastats.log")

    idle = {}
    if (out / "marks.csv").exists():
        with open(out / "marks.csv") as f:
            for row in csv.DictReader(f):
                idle[row["label"]] = window_stats(samples, float(row["start"]), float(row["end"]))

    idle_ref = idle.get("idle_before", {})
    idle_w = idle_ref.get("VDD_IN_avg_w")
    idle_ram = idle_ref.get("ram_peak_mb")

    sessions = defaultdict(dict)
    for p in sorted(out.glob("*/session_*/session.json")):
        r = json.loads(p.read_text())
        sessions[r["model"]][r["session"]] = r

    session_rows, window_rows, summary_rows = [], [], []

    for model, by_s in sorted(sessions.items()):
        timing = []

        for s, r in sorted(by_s.items()):
            w = r["wall_clock"]
            tg = window_stats(samples, w["start"], w["end"])
            n = r["num_images"]

            row = {"model": model, "split": r.get("split"), "session": s, "num_images": n,
                   "duration_s": w["duration_s"]}
            for stage, stat in LAT_KEYS:
                row[f"{stage}_{stat}_ms"] = r["latency_ms"][stage][stat]
            row["fps_e2e"] = r["fps_e2e"]
            row["fps_compute"] = r["fps_compute"]

            if "VDD_IN_avg_w" in tg:
                row["power_avg_w"] = tg["VDD_IN_avg_w"]
                row["power_peak_w"] = tg["VDD_IN_peak_w"]
                row["power_delta_w"] = tg["VDD_IN_avg_w"] - idle_w if idle_w is not None else None
                row["energy_mj_per_frame"] = tg["VDD_IN_avg_w"] * w["duration_s"] / n * 1000
            row["temp_tj_max_c"] = tg.get("temp_tj_max_c")
            row["gpu_mhz_min"] = tg.get("gpu_mhz_min")
            row["ram_peak_mb"] = tg.get("ram_peak_mb")
            row["miou"] = r.get("metrics", {}).get("miou")

            session_rows.append(row)
            window_rows.append({"model": model, "session": s, "start": w["start"], "end": w["end"],
                                "start_local": w["start_local"], "end_local": w["end_local"]})
            if s > 0:
                timing.append(row)

        any_r = next(iter(by_s.values()))
        acc = by_s.get(0, {}).get("metrics", {})

        summ = {
            "model": model,
            "split": any_r.get("split"),
            "n_sessions": len(timing),
            "num_images": any_r["num_images"],
            "miou": acc.get("miou"),
            "pixel_acc": acc.get("pixel_acc"),
        }
        for key in [k for k in session_rows[-1] if k not in ("model", "split", "session", "num_images", "miou")]:
            m, sd = mean_std(r.get(key) for r in timing)
            summ[f"{key}"] = m
            summ[f"{key}_std"] = sd

        info = any_r["engine_info"]
        summ["engine_mb"] = info["engine_file_bytes"] / 2 ** 20
        summ["engine_device_mem_mb"] = info["engine_device_memory_bytes"] / 2 ** 20
        if idle_ram is not None and summ.get("ram_peak_mb") is not None:
            summ["ram_delta_mb"] = summ["ram_peak_mb"] - idle_ram

        summary_rows.append(summ)

    write_csv(out / "sessions.csv", session_rows)
    write_csv(out / "windows.csv", window_rows)
    write_csv(out / "summary.csv", summary_rows)
    (out / "summary.json").write_text(json.dumps(
        {"idle": idle, "models": summary_rows}, indent=2, ensure_ascii=False))

    print_table(summary_rows, idle_w)
    print(f"\nsaved {out}/summary.csv, sessions.csv, windows.csv, summary.json")


def write_csv(path: Path, rows: list):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def print_table(rows: list, idle_w):
    def ms(r, k):
        m, sd = r.get(k), r.get(f"{k}_std")
        return "-" if m is None else f"{m:.3f}±{sd:.3f}"

    def num(v, fmt):
        return "-" if v is None else format(v, fmt)

    print(f"idle VDD_IN: {num(idle_w, '.2f')} W")
    print(f"{'model':<34}{'split':<7}{'mIoU':>8}{'e2e mean':>16}{'e2e P99':>16}{'compute':>16}{'FPS':>8}{'W':>7}{'mJ/f':>8}")
    for r in rows:
        print(f"{r['model'][:33]:<34}{r.get('split') or '-':<7}{num(r['miou'], '.4f'):>8}{ms(r, 'e2e_mean_ms'):>16}"
              f"{ms(r, 'e2e_p99_ms'):>16}{ms(r, 'compute_mean_ms'):>16}{num(r.get('fps_e2e'), '.1f'):>8}"
              f"{num(r.get('power_avg_w'), '.2f'):>7}{num(r.get('energy_mj_per_frame'), '.1f'):>8}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("사용법: python3 summarize_bench.py <run_jetson_bench.sh 결과 폴더>")
        sys.exit(1)
    main(Path(sys.argv[1]))
