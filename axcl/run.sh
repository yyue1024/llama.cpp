#!/bin/sh
# Qwen4-35B-A3B (NVFP4) AXCL launcher (llama.cpp + ggml-axera on AX8860 PCIe EP).
# Usage:
#   MODEL_DIR=/path/to/Qwen4-35B-A3B-AX8860-llama.cpp sh axcl/run.sh "<prompt>" [n]
#   MODEL_DIR=/path/to/Qwen4-35B-A3B-AX8860-llama.cpp sh axcl/run.sh -c
#   MODEL_DIR=/path/to/Qwen4-35B-A3B-AX8860-llama.cpp sh axcl/run.sh -s [port]
#   MODEL_DIR=... GGML_AXERA_Q4E_PLE_DEV=1 sh axcl/run.sh -s [port]  # offload 20.27 GiB PLE table to AX8860 CMM
#   MODEL_DIR=... NP=4 sh axcl/run.sh -s [port]                      # 4-user concurrent server
#   MODEL_DIR=... NP=8 sh axcl/run.sh -s [port]                      # 8-user concurrent server
#   MODEL_DIR=... DFLASH=0 sh axcl/run.sh -s [port]                  # disable speculative decoding
# Overrides: MODEL_DIR, BIN_DIR, AXCL_LIB_DIR, GGUF, GGML_AXERA_Q4E_PLE_DEV,
#            NP, CTX, CTXCP, CACHE_RAM, DFLASH, DFLASH_N_MAX, TEMP, TOP_P, TOP_K.

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
BIN_DIR=${BIN_DIR:-$REPO_DIR/build-axcl/bin}
AXCL_LIB_DIR=${AXCL_LIB_DIR:-/usr/local/axhelix/lib}

H=${MODEL_DIR:-}
if [ -z "$H" ]; then
    echo "ERROR: MODEL_DIR is not set." >&2
    echo "Example: MODEL_DIR=/root/llamacpp/models/Qwen4-35B-A3B-AX8860-llama.cpp sh $0 -s 8080" >&2
    exit 1
fi
if [ ! -d "$H" ]; then
    echo "ERROR: MODEL_DIR does not exist: $H" >&2
    exit 1
fi
if [ ! -x "$BIN_DIR/llama-completion" ] || [ ! -x "$BIN_DIR/llama-server" ]; then
    echo "ERROR: AXCL binaries not found in BIN_DIR=$BIN_DIR (build with -DGGML_AXERA=ON -DGGML_AXERA_RT=axcl)" >&2
    exit 1
fi

export LD_LIBRARY_PATH="${AXCL_LIB_DIR}:${BIN_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_AXERA_KERNEL_DIR=${GGML_AXERA_KERNEL_DIR:-$H/kernels}
export GGML_AXERA_ASYNC=${GGML_AXERA_ASYNC:-1}
export GGML_AXERA_Q4E_PLE_DEV=${GGML_AXERA_Q4E_PLE_DEV:-0}

if [ "$GGML_AXERA_Q4E_PLE_DEV" != "0" ] && [ ! -f "$GGML_AXERA_KERNEL_DIR/libqwen4_ple_kernel.so" ]; then
    echo "ERROR: GGML_AXERA_Q4E_PLE_DEV=$GGML_AXERA_Q4E_PLE_DEV requires $GGML_AXERA_KERNEL_DIR/libqwen4_ple_kernel.so" >&2
    echo "Build it with: ./ggml/src/ggml-axera/models/qwen4exp/build_ple_kernel_aarch64.sh libqwen4_ple_kernel.so" >&2
    exit 1
fi

G=${GGUF:-$H/Qwen4-35B-A3B-NVFP4.gguf}
NP=${NP:-1}
if [ "$NP" -gt 1 ] 2>/dev/null; then
    C=${CTX:-131072}
else
    C=${CTX:-32768}
fi

CP=${CTXCP:-0}
CR=${CACHE_RAM:-0}
S=""
if [ "${DFLASH:-1}" != "0" ]; then
    S="--spec-type draft-dflash --spec-draft-n-max ${DFLASH_N_MAX:-7}"
fi

M="-m $G -ngl 99 -b 4096 -ub 4096"
REC="--temp ${TEMP:-0.7} --top-p ${TOP_P:-0.95} --top-k ${TOP_K:-20} --min-p 0 --repeat-penalty 1.0"

case "${1:-}" in
-s)
    PORT=${2:-8080}
    # shellcheck disable=SC2086
    exec "$BIN_DIR/llama-server" $M $S $REC -c "$C" -np "$NP" \
        -ctxcp "$CP" --cache-ram "$CR" --host 0.0.0.0 --port "$PORT"
    ;;
-c)
    # shellcheck disable=SC2086
    exec "$BIN_DIR/llama-completion" $M -c "$C" -cnv $REC
    ;;
*)
    prompt=${1:-"The capital of France is"}
    n=${2:-512}
    # shellcheck disable=SC2086
    exec "$BIN_DIR/llama-completion" $M -c "$C" -p "$prompt" -n "$n" --temp 0 -no-cnv
    ;;
esac
