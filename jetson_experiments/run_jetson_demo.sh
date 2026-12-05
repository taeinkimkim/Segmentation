#!/usr/bin/env bash

# ===================================================================
# 실험 B: 프로토타입 end-to-end + 장시간 동작 측정 (이 스크립트는 Jetson Orin Nano에서 실행하기!)
#
# 실행: ./run_jetson_demo.sh [옵션]   (sh run_jetson_demo.sh 로 실행하면 안 됨: sh는 bash가 아니라서 오류 발생)
#
#   1. 시스템 정보 기록 (전원 모드, 클럭, 버전, 디스플레이)
#   2. tegrastats 기록 시작 (각 줄 앞에 epoch 시각)
#   3. idle 구간 기록 (GUI 켜진 상태, 카메라/추론 없음)
#   4. demo_jetson.py: 카메라 → 추론 → 오버레이 → 화면 표시를 --duration 동안 연속 실행
#   5. idle 구간 기록 → tegrastats 종료 → summarize_demo.py로 집계
#
# 측정 전 준비 (스크립트가 대신하지 않음):
#   sudo nvpmodel -m <25W 모드 번호>, sudo jetson_clocks
#   다른 프로그램 종료, 화면 보호기/자동 잠금 끄기
#   외부 전력계 로깅 시작 (끝난 뒤 windows 시각으로 자름)
# ===================================================================

set -uo pipefail

# 경로는 실행 위치와 상관없이 이 스크립트 위치 기준
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"

# -------------------------------------------------------------------
# 기본 설정 (옵션으로 덮어쓰기 가능)
# -------------------------------------------------------------------
ENGINE=""
OUT_ROOT="${SCRIPT_DIR}/jetson_demo"
DURATION=1800      # 측정 시간 (초, warm-up 제외)
WARMUP_SEC=10
IDLE=60            # 시작 전 idle 기록 (초), 끝난 뒤에는 IDLE/2
TEGRA_INTERVAL=100 # tegrastats 기록 간격 (ms)
BIN=60             # 시계열 구간 (초)
BATTERY_WH=0
PYTHON="${PYTHON:-python3}"

usage() {
    cat <<EOF
사용법: $0 --engine FILE [옵션] [-- demo_jetson.py 추가 옵션]

옵션:
  --engine FILE         측정할 engine (필수, 보통 최종 선정 모델)
  --duration SEC        측정 시간 (기본: ${DURATION})
  --warmup-sec SEC      처음 N초 기록 제외 (기본: ${WARMUP_SEC})
  --idle SEC            시작 전 idle 기록 시간 (기본: ${IDLE})
  --interval MS         tegrastats 간격 (기본: ${TEGRA_INTERVAL})
  --bin SEC             시계열 구간 (기본: ${BIN})
  --battery-wh WH       배터리 용량 → 가동 시간 추정 (모듈 전력 기준)
  --out-root DIR        결과 상위 폴더 (기본: ${OUT_ROOT})
  -h, --help            도움말

  -- 뒤의 옵션은 demo_jetson.py로 그대로 전달 (카메라 설정 등):
     -- --source 0 --width 1280 --height 720 --fps 30 --fullscreen
EOF
}

DEMO_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --engine)      ENGINE="$2"; shift 2 ;;
        --duration)    DURATION="$2"; shift 2 ;;
        --warmup-sec)  WARMUP_SEC="$2"; shift 2 ;;
        --idle)        IDLE="$2"; shift 2 ;;
        --interval)    TEGRA_INTERVAL="$2"; shift 2 ;;
        --bin)         BIN="$2"; shift 2 ;;
        --battery-wh)  BATTERY_WH="$2"; shift 2 ;;
        --out-root)    OUT_ROOT="$2"; shift 2 ;;
        -h|--help)     usage; exit 0 ;;
        --)            shift; DEMO_ARGS=("$@"); break ;;
        *)             echo "알 수 없는 옵션: $1"; usage; exit 1 ;;
    esac
done

if [[ -z "$ENGINE" || ! -f "$ENGINE" ]]; then
    echo "--engine 파일을 지정하세요: ${ENGINE}"; usage; exit 1
fi

if [[ -z "${DISPLAY:-}" ]]; then
    echo "DISPLAY가 비어 있습니다. SSH로 실행 중이면: export DISPLAY=:0"
    exit 1
fi

# 모델 이름: -- 뒤에 --model을 줬으면 그 값, 아니면 engine 파일명 (demo.json의 model과 같게)
MODEL="$(basename "$ENGINE" .engine)"
for ((i = 0; i < ${#DEMO_ARGS[@]} - 1; i++)); do
    [[ "${DEMO_ARGS[i]}" == "--model" ]] && MODEL="${DEMO_ARGS[i + 1]}"
done

OUT="${OUT_ROOT}/$(date +%y%m%d_%H%M%S)_${MODEL}"   # 예: 261205_143000_effdet_seg_64_3_64_3_seed_17_fp16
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
    echo "### OpenCV";          "$PYTHON" -c "import cv2; print(cv2.__version__)" 2>&1
    echo "### nvpmodel -q";     nvpmodel -q 2>&1
    echo "### jetson_clocks --show"
    sudo -n jetson_clocks --show 2>&1 || echo "(sudo 권한 필요: sudo jetson_clocks --show 결과를 직접 기록하세요)"
    echo "### display";         echo "DISPLAY=${DISPLAY}, XDG_SESSION_TYPE=${XDG_SESSION_TYPE:-none}"
    xrandr --current 2>/dev/null | grep -E '\*|connected primary' || true
    echo "### cameras";         ls /dev/video* 2>/dev/null
    echo "### settings"
    echo "engine=${ENGINE} duration=${DURATION}s warmup=${WARMUP_SEC}s idle=${IDLE}s tegrastats=${TEGRA_INTERVAL}ms"
    echo "demo_args=${DEMO_ARGS[*]:-}"
} > "${OUT}/system_info.txt"

echo "results  : ${OUT}"
echo "engine   : ${ENGINE}"
echo "duration : ${DURATION}s (+ warm-up ${WARMUP_SEC}s)"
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

# -------------------------------------------------------------------
# 3. idle
# -------------------------------------------------------------------
echo; echo "idle ${IDLE}s ..."
mark idle_before "$IDLE"

# -------------------------------------------------------------------
# 4. 실행 (화면의 창에서 'q'를 누르면 조기 종료)
# -------------------------------------------------------------------
echo; echo "=== demo ==="
"$PYTHON" "${SCRIPT_DIR}/demo_jetson.py" \
    --engine "$ENGINE" --out-dir "$OUT" \
    --duration "$DURATION" --warmup-sec "$WARMUP_SEC" \
    "${DEMO_ARGS[@]}"
STATUS=$?

# -------------------------------------------------------------------
# 5. 마무리
# -------------------------------------------------------------------
echo; echo "idle $((IDLE / 2))s ..."
mark idle_after "$((IDLE / 2))"

cleanup
sleep 1

if [[ $STATUS -ne 0 ]]; then
    echo "!! demo_jetson.py 실패 (위 출력 확인)"; exit 1
fi

echo
SUMMARY_ARGS=(--bin "$BIN")
[[ "$BATTERY_WH" != "0" ]] && SUMMARY_ARGS+=(--battery-wh "$BATTERY_WH")
"$PYTHON" "${SCRIPT_DIR}/summarize_demo.py" "$OUT" "${SUMMARY_ARGS[@]}"


# 실행 명령어 예시 (jetson_experiments/ 안에서, 결과는 jetson_experiments/jetson_demo/<날짜_시각>_<모델>/):
#   ./run_jetson_demo.sh --engine ../trained_models/engine/<model>_fp16.engine --duration 60 --idle 5    # 동작 확인 (1분)
#   ./run_jetson_demo.sh --engine ../trained_models/engine/<model>_fp16.engine -- --source 0 --fullscreen # 본 측정 (30분)
#
# 외부 전력계 평균값을 얻은 뒤 배터리 가동 시간 다시 계산:
#   python3 summarize_demo.py jetson_demo/<날짜_시각>_<모델> --battery-wh 74 --system-power-w 11.3
