#!/usr/bin/env bash

# ===================================================================
# ONNX(.onnx) → TensorRT engine(.engine) 변환 (trtexec 사용)
#
# 이 스크립트는 Jetson Orin Nano에서 실행하기!
#
# 실행: ./build_engine.sh [옵션]   (sh build_engine.sh 로 실행하면 안 됨: sh는 bash가 아니라서 오류 발생)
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

if [[ ${#FILES[@]} -eq 0 ]]; then
    echo "변환할 ONNX 파일이 없습니다: ${ONNX_DIR}"
    exit 1
fi

mkdir -p "$OUT_DIR"

echo "trtexec   : ${TRTEXEC}"
echo "precision : ${PRECISION}"
echo "models    : ${#FILES[@]}"
echo

# -------------------------------------------------------------------
# 변환
# -------------------------------------------------------------------
FAILED=()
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
        continue
    fi

    args=(
        --onnx="$onnx"
        --saveEngine="$engine"
        --memPoolSize=workspace:${WORKSPACE_MB}M
    )

    [[ "$PRECISION" == "fp16" ]] && args+=(--fp16)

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

if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo
    echo "Failed (${#FAILED[@]}): ${FAILED[*]}"
    exit 1
fi


# 실행 명령어 예시 (jetson_experiments/ 안에서):
#   ./build_engine.sh                                         # ../trained_models/onnx/*.onnx 전부 (fp16)
#   ./build_engine.sh ../trained_models/onnx/effdet_seg_160_3_64_3_seed_17.onnx
#   ./build_engine.sh --precision fp32                        # fp32로 빌드
#   TRTEXEC=/usr/src/tensorrt/bin/trtexec ./build_engine.sh   # trtexec 경로 직접 지정
