"""
run_jetson_bench.sh 결과 집계

입력: <out>/<model>/session_<k>/session.json, <out>/tegrastats.log, <out>/marks.csv
구성 = engine 이름에서 _seed_<N>을 뺀 것 (예: effdet_seg_64_3_64_3_seed_17_fp16 → effdet_seg_64_3_64_3_fp16)

출력:
    summary.csv   구성별 1행
                    miou, pixel_acc : 구성의 모든 seed engine의 session 0 값 → mean ± std (seed 간)
                    지연시간/FPS/전력: timing 세션(1..N)의 mean ± std (세션 간, 보통 구성당 seed 1개 engine)
    accuracy.csv  engine(seed)별 session 0 정확도 (mIoU, pixel acc, 클래스별 IoU)
    sessions.csv  engine × 세션별 원값 (세션 간 변동 확인용)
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
RE_SEED = re.compile(r"_seed_(\d+)")


def config_of(name: str) -> str:
    return RE_SEED.sub("", name)


def seed_of(name: str):
    m = RE_SEED.search(name)
    return int(m.group(1)) if m else None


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

    session_rows, window_rows, acc_rows, summary_rows = [], [], [], []
    timing_by_config = defaultdict(list)  # 구성 → timing 세션 행
    acc_by_config = defaultdict(list)     # 구성 → seed별 session 0 metrics
    info_by_config = {}                   # 구성 → timing engine의 session.json (engine 크기 등)
    split_by_config = {}

    for model, by_s in sorted(sessions.items()):
        config = config_of(model)
        split_by_config.setdefault(config, next(iter(by_s.values())).get("split"))

        for s, r in sorted(by_s.items()):
            w = r["wall_clock"]
            tg = window_stats(samples, w["start"], w["end"])
            n = r["num_images"]

            row = {"model": model, "config": config, "seed": seed_of(model), "split": r.get("split"),
                   "session": s, "num_images": n, "duration_s": w["duration_s"]}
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
                timing_by_config[config].append(row)
                info_by_config.setdefault(config, r)

        if "metrics" in by_s.get(0, {}):
            m = by_s[0]["metrics"]
            acc_by_config[config].append(m)
            acc_row = {"model": model, "config": config, "seed": seed_of(model), "split": by_s[0].get("split"),
                       "miou": m.get("miou"), "pixel_acc": m.get("pixel_acc")}
            for cls, v in m.get("per_class", {}).items():
                acc_row[f"iou_{cls}"] = v.get("iou") if isinstance(v, dict) else v
            acc_rows.append(acc_row)

    lat_keys = [k for k in (session_rows[-1] if session_rows else {})
                if k not in ("model", "config", "seed", "split", "session", "num_images", "miou")]

    for config in sorted(set(timing_by_config) | set(acc_by_config)):
        timing = timing_by_config.get(config, [])
        accs = acc_by_config.get(config, [])
        seeds = sorted({r["seed"] for r in acc_rows if r["config"] == config and r["seed"] is not None})

        miou, miou_sd = mean_std(a.get("miou") for a in accs)
        pacc, pacc_sd = mean_std(a.get("pixel_acc") for a in accs)

        summ = {
            "model": config,
            "split": split_by_config.get(config),
            "n_seeds": len(accs),
            "seeds": " ".join(map(str, seeds)),
            "miou": miou, "miou_std": miou_sd,
            "pixel_acc": pacc, "pixel_acc_std": pacc_sd,
            "timing_engines": " ".join(sorted({r["model"] for r in timing})),
            "n_sessions": len(timing),
            "num_images": timing[0]["num_images"] if timing else None,
        }
        for key in lat_keys:
            m, sd = mean_std(r.get(key) for r in timing)
            summ[key] = m
            summ[f"{key}_std"] = sd

        info = info_by_config.get(config)
        if info:
            summ["engine_mb"] = info["engine_info"]["engine_file_bytes"] / 2 ** 20
            summ["engine_device_mem_mb"] = info["engine_info"]["engine_device_memory_bytes"] / 2 ** 20
        if idle_ram is not None and summ.get("ram_peak_mb") is not None:
            summ["ram_delta_mb"] = summ["ram_peak_mb"] - idle_ram

        summary_rows.append(summ)

    write_csv(out / "sessions.csv", session_rows)
    write_csv(out / "windows.csv", window_rows)
    write_csv(out / "accuracy.csv", acc_rows)
    write_csv(out / "summary.csv", summary_rows)
    (out / "summary.json").write_text(json.dumps(
        {"idle": idle, "models": summary_rows}, indent=2, ensure_ascii=False))

    print_table(summary_rows, idle_w)
    print(f"\nsaved {out}/summary.csv, accuracy.csv, sessions.csv, windows.csv, summary.json")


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
    print(f"{'model':<34}{'split':<7}{'seeds':>6}{'mIoU':>16}{'sess':>5}{'e2e mean':>16}{'e2e P99':>16}{'compute':>16}{'FPS':>8}{'W':>7}{'mJ/f':>8}")
    for r in rows:
        miou = "-" if r["miou"] is None else f"{r['miou']:.4f}±{r['miou_std']:.4f}"
        print(f"{r['model'][:33]:<34}{r.get('split') or '-':<7}{r['n_seeds']:>6}{miou:>16}{r['n_sessions']:>5}"
              f"{ms(r, 'e2e_mean_ms'):>16}"
              f"{ms(r, 'e2e_p99_ms'):>16}{ms(r, 'compute_mean_ms'):>16}{num(r.get('fps_e2e'), '.1f'):>8}"
              f"{num(r.get('power_avg_w'), '.2f'):>7}{num(r.get('energy_mj_per_frame'), '.1f'):>8}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("사용법: python3 summarize_bench.py <run_jetson_bench.sh 결과 폴더>")
        sys.exit(1)
    main(Path(sys.argv[1]))
