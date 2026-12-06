#!/usr/bin/env bash

# ===================================================================
# Jetson 벤치마크 전체 실행 (이 스크립트는 Jetson Orin Nano에서 실행하기!)
#
# 실행: ./run_jetson_bench.sh [옵션]   (sh run_jetson_bench.sh 로 실행하면 안 됨: sh는 bash가 아니라서 오류 발생)
#
#   1. 시스템 정보 기록 (전원 모드, 클럭, JetPack/TensorRT 버전)
#   2. tegrastats 기록 시작 (각 줄 앞에 epoch 시각을 붙임 → 측정 구간과 매칭)
#   3. idle 구간 기록
#   4. engine마다 accuracy pass 1회 (session 0: mIoU 계산, 지연시간 통계에는 미사용)
#      → 모든 seed의 engine (seed별 mIoU → 구성별 mean ± std)
#   5. timing session 1..N 반복 (세션마다 engine 순서를 섞고, 프로세스를 새로 띄움)
#      → 구성당 engine 1개만 (--timing-seed, 기본 seed 17). 지연시간은 seed와 거의 무관하므로
#   6. idle 구간 기록 → tegrastats 종료 → summarize_bench.py로 집계
#
# 측정 전 준비 (스크립트가 대신하지 않음):
#   sudo nvpmodel -m <25W 모드 번호>   # 번호는 /etc/nvpmodel.conf 에서 확인
#   sudo jetson_clocks                 # 클럭 최대 고정
#   다른 프로그램 종료, 화면 보호기/자동 잠금 끄기
# ===================================================================

set -uo pipefail

# -------------------------------------------------------------------
# 기본 설정 (옵션으로 덮어쓰기 가능)
# -------------------------------------------------------------------
# 경로는 실행 위치와 상관없이 이 스크립트 위치 기준
#   SCRIPT_DIR = jetson_experiments/ (스크립트, 결과 저장)
#   ROOT       = 그 상위 폴더 (seg/, manifests/, trained_models/)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"

ENGINE_DIR="${ROOT}/trained_models/engine"
OUT_ROOT="${SCRIPT_DIR}/jetson_bench"
DATA_ROOT="${ROOT}/data/surface"
MANIFEST="${ROOT}/manifests/split_frame_seed42.json"
SPLIT="val"       # manifest에서 사용할 split (train / val / test)
SESSIONS=3
TIMING_SEED=17     # timing 세션에 쓸 seed (구성당 이 seed의 engine 1개), all이면 모든 engine
WARMUP=50
COOLDOWN=60        # 세션 사이 대기 (초)
IDLE=60            # 시작 전 idle 기록 (초), 끝난 뒤에는 IDLE/2
TEGRA_INTERVAL=100 # tegrastats 기록 간격 (ms)
LIMIT=0
SKIP_ACCURACY=0
PYTHON="${PYTHON:-python3}"

usage() {
    cat <<EOF
사용법: $0 --data-root DIR [옵션] [ENGINE 파일 ...]

  ENGINE 파일을 지정하지 않으면 ${ENGINE_DIR}/*.engine 전부

옵션:
  --data-root DIR       Jetson의 데이터 폴더 (필수, manifest 경로 기준 폴더)
  --manifest FILE       분할 파일 (기본: ${MANIFEST})
  --split NAME          train / val / test (기본: ${SPLIT})
  --sessions N          timing 세션 수 (기본: ${SESSIONS})
  --timing-seed N|all   timing 세션에 쓸 seed (기본: ${TIMING_SEED}). 구성에 이 seed가 없으면
                        그 구성의 첫 번째 engine 사용. all: 모든 engine으로 timing
  --warmup N            warm-up 횟수 (기본: ${WARMUP})
  --cooldown SEC        세션 사이 대기 (기본: ${COOLDOWN})
  --idle SEC            시작 전 idle 기록 시간 (기본: ${IDLE})
  --interval MS         tegrastats 간격 (기본: ${TEGRA_INTERVAL})
  --limit N             앞에서부터 N장만 (빠른 동작 확인용)
  --skip-accuracy       accuracy pass(mIoU) 생략
  --out-root DIR        결과 상위 폴더 (기본: ${OUT_ROOT})
  -h, --help            도움말
EOF
}

ENGINES=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data-root)     DATA_ROOT="$2"; shift 2 ;;
        --manifest)      MANIFEST="$2"; shift 2 ;;
        --split)         SPLIT="$2"; shift 2 ;;
        --sessions)      SESSIONS="$2"; shift 2 ;;
        --timing-seed)   TIMING_SEED="$2"; shift 2 ;;
        --warmup)        WARMUP="$2"; shift 2 ;;
        --cooldown)      COOLDOWN="$2"; shift 2 ;;
        --idle)          IDLE="$2"; shift 2 ;;
        --interval)      TEGRA_INTERVAL="$2"; shift 2 ;;
        --limit)         LIMIT="$2"; shift 2 ;;
        --skip-accuracy) SKIP_ACCURACY=1; shift ;;
        --out-root)      OUT_ROOT="$2"; shift 2 ;;
        -h|--help)       usage; exit 0 ;;
        -*)              echo "알 수 없는 옵션: $1"; usage; exit 1 ;;
        *)               ENGINES+=("$1"); shift ;;
    esac
done

if [[ -z "$DATA_ROOT" ]]; then
    echo "--data-root를 지정하세요."; usage; exit 1
fi

if [[ ! "$SPLIT" =~ ^(train|val|test)$ ]]; then
    echo "--split은 train / val / test 중 하나: ${SPLIT}"; exit 1
fi

if [[ ${#ENGINES[@]} -eq 0 ]]; then
    shopt -s nullglob
    ENGINES=("${ENGINE_DIR}"/*.engine)
    shopt -u nullglob
fi

if [[ ${#ENGINES[@]} -eq 0 ]]; then
    echo "engine 파일이 없습니다: ${ENGINE_DIR}"; exit 1
fi

# -------------------------------------------------------------------
# timing 세션용 engine: 구성(engine 이름에서 _seed_<N> 을 뺀 것)당 1개
#   예: effdet_seg_64_3_64_3_seed_17_fp16 → 구성 effdet_seg_64_3_64_3_fp16
# -------------------------------------------------------------------
if [[ "$TIMING_SEED" == "all" ]]; then
    TIMING_ENGINES=("${ENGINES[@]}")
else
    declare -A PICK=()
    CONFIG_ORDER=()
    for engine in "${ENGINES[@]}"; do
        name="$(basename "$engine" .engine)"
        config="$(sed -E 's/_seed_[0-9]+//' <<< "$name")"
        if [[ -z "${PICK[$config]+x}" ]]; then
            CONFIG_ORDER+=("$config")
            PICK[$config]="$engine"
        elif [[ "$name" =~ _seed_${TIMING_SEED}(_|$) ]]; then
            PICK[$config]="$engine"
        fi
    done

    TIMING_ENGINES=()
    for config in "${CONFIG_ORDER[@]}"; do
        engine="${PICK[$config]}"
        if [[ ! "$(basename "$engine" .engine)" =~ _seed_${TIMING_SEED}(_|$) ]]; then
            echo "!! ${config}: seed ${TIMING_SEED} engine이 없어 $(basename "$engine")로 timing"
        fi
        TIMING_ENGINES+=("$engine")
    done
fi

OUT="${OUT_ROOT}/$(date +%y%m%d_%H%M%S)_${SPLIT}"   # 예: 261205_143000_test
mkdir -p "$OUT"

# 이후 터미널 출력(stdout + stderr)을 화면에 보여주면서 run.log에도 저장
exec > >(tee -a "${OUT}/run.log") 2>&1

MARKS="${OUT}/marks.csv"
echo "label,start,end" > "$MARKS"

# -------------------------------------------------------------------
# 1. 시스템 정보
# -------------------------------------------------------------------
{
    echo "### date";            date
    echo "### uname";           uname -a
    echo "### L4T";             cat /etc/nv_tegra_release 2>/dev/null
    echo "### JetPack";         dpkg-query -W nvidia-jetpack 2>/dev/null
    echo "### TensorRT";        "$PYTHON" -c "import tensorrt; print(tensorrt.__version__)" 2>&1
    echo "### nvpmodel -q";     nvpmodel -q 2>&1
    echo "### jetson_clocks --show"
    sudo -n jetson_clocks --show 2>&1 || echo "(sudo 권한 필요: sudo jetson_clocks --show 결과를 직접 기록하세요)"
    echo "### display";         echo "DISPLAY=${DISPLAY:-none}, XDG_SESSION_TYPE=${XDG_SESSION_TYPE:-none}"
    echo "### settings"
    echo "sessions=${SESSIONS} timing_seed=${TIMING_SEED} warmup=${WARMUP} cooldown=${COOLDOWN}s idle=${IDLE}s tegrastats=${TEGRA_INTERVAL}ms limit=${LIMIT}"
    echo "manifest=${MANIFEST} split=${SPLIT} data_root=${DATA_ROOT}"
    echo "engines (accuracy, session 0):"; printf '  %s\n' "${ENGINES[@]}"
    echo "engines (timing, session 1..${SESSIONS}):"; printf '  %s\n' "${TIMING_ENGINES[@]}"
} > "${OUT}/system_info.txt"

echo "results  : ${OUT}"
echo "engines  : ${#ENGINES[@]} (accuracy) / ${#TIMING_ENGINES[@]} (timing, seed ${TIMING_SEED}) | split ${SPLIT} | sessions ${SESSIONS} | warm-up ${WARMUP}"
grep -A3 "nvpmodel -q" "${OUT}/system_info.txt" | sed -n 2,3p

# -------------------------------------------------------------------
# 2. tegrastats (각 줄 앞에 epoch 시각)
# -------------------------------------------------------------------
TLOG="${OUT}/tegrastats.log"
stdbuf -oL tegrastats --interval "$TEGRA_INTERVAL" \
    > >(while IFS= read -r line; do printf '%s %s\n' "$EPOCHREALTIME" "$line"; done > "$TLOG") 2>&1 &
TEGRA_PID=$!

cleanup() { kill "$TEGRA_PID" 2>/dev/null; }
trap cleanup EXIT INT TERM

mark() {  # mark <label> <seconds>: 아무것도 하지 않는 구간 기록
    local start end
    start=$EPOCHREALTIME
    sleep "$2"
    end=$EPOCHREALTIME
    echo "$1,${start},${end}" >> "$MARKS"
}

run_one() {  # run_one <engine> <session> <miou flag>
    local engine="$1" session="$2" miou="$3"
    local name; name="$(basename "$engine" .engine)"
    local dir="${OUT}/${name}/session_${session}"

    echo "--- [session ${session}] ${name}"
    "$PYTHON" "${SCRIPT_DIR}/bench_jetson.py" \
        --engine "$engine" --out-dir "$dir" --session "$session" \
        --manifest "$MANIFEST" --data-root "$DATA_ROOT" --split "$SPLIT" \
        --warmup "$WARMUP" --limit "$LIMIT" "$miou" \
        > "${dir}.log" 2>&1 || { mkdir -p "$(dirname "$dir")"; echo "  !! FAILED (${dir}.log)"; return; }

    tail -n 4 "${dir}.log" | head -n 3
}

# -------------------------------------------------------------------
# 3. idle
# -------------------------------------------------------------------
echo; echo "idle ${IDLE}s ..."
mark idle_before "$IDLE"

# -------------------------------------------------------------------
# 4. accuracy pass (session 0, mIoU)
# -------------------------------------------------------------------
if [[ $SKIP_ACCURACY -eq 0 ]]; then
    echo; echo "=== accuracy pass (mIoU) ==="
    for engine in "${ENGINES[@]}"; do
        mkdir -p "${OUT}/$(basename "$engine" .engine)"
        run_one "$engine" 0 --miou
    done
    sleep "$COOLDOWN"
fi

# -------------------------------------------------------------------
# 5. timing sessions (구성당 engine 1개, 세션마다 순서 섞기)
# -------------------------------------------------------------------
for s in $(seq 1 "$SESSIONS"); do
    echo; echo "=== timing session ${s}/${SESSIONS} ==="
    mapfile -t ORDER < <(printf '%s\n' "${TIMING_ENGINES[@]}" | shuf)

    for engine in "${ORDER[@]}"; do
        mkdir -p "${OUT}/$(basename "$engine" .engine)"
        run_one "$engine" "$s" --no-miou
        sleep "$COOLDOWN"
    done
done

# -------------------------------------------------------------------
# 6. 마무리
# -------------------------------------------------------------------
echo; echo "idle $((IDLE / 2))s ..."
mark idle_after "$((IDLE / 2))"

cleanup
sleep 1

echo
"$PYTHON" "${SCRIPT_DIR}/summarize_bench.py" "$OUT"


# 실행 명령어 예시 (jetson_experiments/ 안에서, 결과는 jetson_experiments/jetson_bench/<날짜_시각>_<split>/):
#   ./run_jetson_bench.sh --data-root /mnt/ssd/서피스마스킹 --limit 100 --sessions 1 --idle 5 --cooldown 5   # 동작 확인
#   ./run_jetson_bench.sh --data-root /mnt/ssd/서피스마스킹 ../trained_models/engine/*seed_17_fp16.engine     # seed 17만
#   ./run_jetson_bench.sh --data-root /mnt/ssd/서피스마스킹                                                   # 전체
#   ./run_jetson_bench.sh --data-root ~/data/surface --split val                                           # val split으로 측정
#   ./run_jetson_bench.sh --data-root ~/data/surface --timing-seed 42                                      # timing은 seed 42 engine으로
#   ./run_jetson_bench.sh --data-root ~/data/surface --timing-seed all                                     # 모든 engine으로 timing (이전 방식)
