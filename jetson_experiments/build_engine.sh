#!/usr/bin/env bash

# ===================================================================
# ONNX(.onnx) → TensorRT engine(.engine) 변환 (trtexec 사용)
#
# 이 스크립트는 Jetson Orin Nano에서 실행하기!
#
# 실행: ./build_engine.sh [옵션]   (sh build_engine.sh 로 실행하면 안 됨: sh는 bash가 아니라서 오류 발생)
#
# timing cache (기본 사용: <out-dir>/timing.cache)
#   TensorRT는 빌드 때 층마다 커널 후보의 실행 시간을 재서 가장 빠른 것을 고르는데,
#   측정 잡음 때문에 같은 구조라도 빌드마다 다른 커널이 뽑혀 engine 크기 / 메모리 / 지연시간이 달라질 수 있음.
#   모든 engine을 같은 cache로 빌드하면 같은 층(설정, 입력 크기가 같은 층)은 같은 커널을 사용
#   → seed만 다른 engine은 같은 커널 조합, 구성 간에는 실제로 바뀐 층(BiFPN / head)만 차이
#   cache를 바꾸거나 처음 적용할 때는 --overwrite로 전부 다시 빌드할 것 (cache 없이 빌드된 engine과 섞지 않기)
#   baseline 구성(BASE_FIRST)을 먼저 빌드해서 cache의 기준으로 삼음
# ===================================================================

set -uo pipefail

# -------------------------------------------------------------------
# 기본 설정 (옵션으로 덮어쓰기 가능)
# -------------------------------------------------------------------
# 경로는 실행 위치와 상관없이 이 스크립트 위치 기준 (ROOT = jetson_experiments/의 상위 폴더)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"

ONNX_DIR="${ROOT}/trained_models/onnx"
OUT_DIR="${ROOT}/trained_models/engine"
PRECISION="fp16"      # fp32 | fp16
WORKSPACE_MB=4096     # 빌드 시 TensorRT가 쓸 수 있는 GPU 메모리
OVERWRITE=0
TIMING_CACHE=""        # 비우면 <out-dir>/timing.cache
USE_CACHE=1
BASE_FIRST="effdet_seg_64_3_64_3_seed_"   # 이름이 이것으로 시작하는 ONNX를 먼저 빌드
SEEDS=()               # --seeds로 지정하면 이름에 _seed_<N>이 있는 ONNX만 빌드
TRTEXEC="${TRTEXEC:-}"

usage() {
    cat <<EOF
사용법: $0 [옵션] [ONNX 파일 ...]

  ONNX 파일을 지정하지 않으면 ${ONNX_DIR}/*.onnx 전부 변환

옵션:
  --precision fp32|fp16   계산 정밀도 (기본: ${PRECISION})
  --workspace MB          빌드 workspace 메모리 (기본: ${WORKSPACE_MB})
  --onnx-dir DIR          ONNX 폴더 (기본: ${ONNX_DIR})
  --out-dir DIR           engine 저장 폴더 (기본: ${OUT_DIR})
  --overwrite             이미 있는 engine도 다시 빌드
  --timing-cache FILE     timing cache 파일 (기본: <out-dir>/timing.cache, 없으면 새로 만듦)
  --no-timing-cache       timing cache 사용 안 함 (이전 방식)
  --seeds N [N ...]       이 seed의 ONNX만 빌드 (이름의 _seed_<N> 기준, 예: --seeds 42 73)
  -h, --help              도움말

trtexec 경로를 직접 지정하려면:  TRTEXEC=/path/to/trtexec $0 ...
EOF
}

# -------------------------------------------------------------------
# 옵션 파싱
# -------------------------------------------------------------------
FILES=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --precision)  PRECISION="$2"; shift 2 ;;
        --workspace)  WORKSPACE_MB="$2"; shift 2 ;;
        --onnx-dir)   ONNX_DIR="$2"; shift 2 ;;
        --out-dir)    OUT_DIR="$2"; shift 2 ;;
        --overwrite)  OVERWRITE=1; shift ;;
        --timing-cache)    TIMING_CACHE="$2"; shift 2 ;;
        --no-timing-cache) USE_CACHE=0; shift ;;
        --seeds)
            shift
            while [[ $# -gt 0 && "$1" =~ ^[0-9]+$ ]]; do SEEDS+=("$1"); shift; done
            [[ ${#SEEDS[@]} -eq 0 ]] && { echo "--seeds 뒤에 seed 번호를 지정하세요 (예: --seeds 42 73)"; exit 1; }
            ;;
        -h|--help)    usage; exit 0 ;;
        -*)           echo "알 수 없는 옵션: $1"; usage; exit 1 ;;
        *)            FILES+=("$1"); shift ;;
    esac
done

if [[ "$PRECISION" != "fp32" && "$PRECISION" != "fp16" ]]; then
    echo "--precision은 fp32 또는 fp16만 가능합니다: ${PRECISION}"
    exit 1
fi

# -------------------------------------------------------------------
# trtexec 찾기: 환경변수 → PATH → 기본 설치 경로
# -------------------------------------------------------------------
if [[ -z "$TRTEXEC" ]]; then
    for candidate in "$(command -v trtexec 2>/dev/null)" /usr/src/tensorrt/bin/trtexec /usr/local/tensorrt/bin/trtexec; do
        if [[ -n "$candidate" && -x "$candidate" ]]; then
            TRTEXEC="$candidate"
            break
        fi
    done
fi

if [[ -z "$TRTEXEC" || ! -x "$TRTEXEC" ]]; then
    echo "trtexec를 찾을 수 없습니다. TensorRT를 설치하거나 TRTEXEC=/path/to/trtexec 로 지정하세요."
    exit 1
fi

# 변환 대상 목록
if [[ ${#FILES[@]} -eq 0 ]]; then
    shopt -s nullglob
    FILES=("${ONNX_DIR}"/*.onnx)
    shopt -u nullglob
fi

# --seeds: 이름에 _seed_<N>(뒤에 _ 또는 .onnx)이 있는 파일만 (seed_17은 seed_170과 구분)
if [[ ${#SEEDS[@]} -gt 0 ]]; then
    SEED_RE="_seed_($(IFS='|'; echo "${SEEDS[*]}"))(_|\.onnx$)"
    KEEP=()
    for onnx in "${FILES[@]}"; do
        [[ "$(basename "$onnx")" =~ $SEED_RE ]] && KEEP+=("$onnx")
    done
    FILES=("${KEEP[@]}")
fi

if [[ ${#FILES[@]} -eq 0 ]]; then
    echo "변환할 ONNX 파일이 없습니다: ${ONNX_DIR}${SEEDS[*]:+ (seeds: ${SEEDS[*]})}"
    exit 1
fi

# baseline 구성을 맨 앞으로 (cache의 첫 측정 = baseline 빌드)
FIRST=(); REST=()
for onnx in "${FILES[@]}"; do
    if [[ -n "$BASE_FIRST" && "$(basename "$onnx")" == "${BASE_FIRST}"* ]]; then
        FIRST+=("$onnx")
    else
        REST+=("$onnx")
    fi
done
FILES=("${FIRST[@]}" "${REST[@]}")

mkdir -p "$OUT_DIR"

if [[ $USE_CACHE -eq 1 ]]; then
    TIMING_CACHE="${TIMING_CACHE:-${OUT_DIR}/timing.cache}"
    mkdir -p "$(dirname "$TIMING_CACHE")"
    CACHE_STATE="$([[ -f "$TIMING_CACHE" ]] && echo "기존 파일 사용" || echo "새로 생성")"
fi

echo "trtexec   : ${TRTEXEC}"
echo "precision : ${PRECISION}"
if [[ $USE_CACHE -eq 1 ]]; then
    echo "cache     : ${TIMING_CACHE} (${CACHE_STATE})"
else
    echo "cache     : 사용 안 함"
fi
echo "models    : ${#FILES[@]}${SEEDS[*]:+ (seeds: ${SEEDS[*]})}"
echo

# -------------------------------------------------------------------
# 변환
# -------------------------------------------------------------------
FAILED=()
SKIPPED=0
i=0

for onnx in "${FILES[@]}"; do
    i=$((i + 1))
    name="$(basename "$onnx" .onnx)_${PRECISION}"
    engine="${OUT_DIR}/${name}.engine"
    log="${OUT_DIR}/${name}.log"

    echo "[${i}/${#FILES[@]}] $(basename "$onnx")"

    if [[ ! -f "$onnx" ]]; then
        echo "  !! 파일 없음: ${onnx}"
        FAILED+=("$(basename "$onnx")")
        continue
    fi

    if [[ $OVERWRITE -eq 0 && -f "$engine" ]]; then
        echo "  already built, skip (--overwrite로 다시 빌드)"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    args=(
        --onnx="$onnx"
        --saveEngine="$engine"
        --memPoolSize=workspace:${WORKSPACE_MB}M
    )

    [[ "$PRECISION" == "fp16" ]] && args+=(--fp16)
    [[ $USE_CACHE -eq 1 ]] && args+=(--timingCacheFile="$TIMING_CACHE")   # 읽고, 새로 잰 층은 추가 저장

    # 빌드 후 trtexec가 자동으로 속도 측정까지 수행 → 전체 출력은 .log에 저장
    if "$TRTEXEC" "${args[@]}" > "$log" 2>&1; then
        latency=$(grep -m1 "GPU Compute Time:" "$log" | sed -E 's/.*mean = ([0-9.]+ ms).*/\1/')
        echo "  saved ${engine}  (GPU compute mean: ${latency:-N/A})"
    else
        echo "  !! FAILED (자세한 내용: ${log})"
        rm -f "$engine"
        FAILED+=("$(basename "$onnx")")
    fi
done

if [[ $USE_CACHE -eq 1 && $SKIPPED -gt 0 ]]; then
    echo
    echo "참고: 이미 있던 engine ${SKIPPED}개는 건너뜀. 이 cache 없이 빌드된 engine이면 --overwrite로 다시 빌드하세요."
fi

if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo
    echo "Failed (${#FAILED[@]}): ${FAILED[*]}"
    exit 1
fi


# 실행 명령어 예시 (jetson_experiments/ 안에서):
#   ./build_engine.sh                                         # ../trained_models/onnx/*.onnx 전부 (fp16)
#   ./build_engine.sh ../trained_models/onnx/effdet_seg_160_3_64_3_seed_17.onnx
#   ./build_engine.sh --precision fp32                        # fp32로 빌드
#   ./build_engine.sh --overwrite                             # timing cache 처음 적용: 전부 다시 빌드 (64/3/64/3 먼저)
#   ./build_engine.sh --timing-cache ~/trt_cache/seg.cache    # cache 파일 위치 지정
#   ./build_engine.sh --no-timing-cache                       # cache 없이 (이전 방식)
#   ./build_engine.sh --overwrite --seeds 42 73               # seed 42, 73 engine만 다시 빌드
#   TRTEXEC=/usr/src/tensorrt/bin/trtexec ./build_engine.sh   # trtexec 경로 직접 지정
