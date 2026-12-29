#!/bin/sh
# Qwen3.8-27B (MXFP4) AXCL launcher (llama.cpp + ggml-axera on AX8860 PCIe EP).
# Usage:
#   MODEL_DIR=/path/to/Qwen3.8-27B-AX8860-llama.cpp sh axcl/run.sh "<prompt>" [n]
#   MODEL_DIR=/path/to/Qwen3.8-27B-AX8860-llama.cpp sh axcl/run.sh -c
#   MODEL_DIR=/path/to/Qwen3.8-27B-AX8860-llama.cpp sh axcl/run.sh -i <image> "<prompt>" [n]
#   MODEL_DIR=/path/to/Qwen3.8-27B-AX8860-llama.cpp sh axcl/run.sh -s [port]
#   MODEL_DIR=... NP=4 sh axcl/run.sh -s [port]       # 4-user (-np 4 -c 262144 -kvu, 4x8 DFlash2)
#   MODEL_DIR=... NP=8 sh axcl/run.sh -s [port]       # 8-user (-np 8 -c 262144 -kvu, 8x8 DFlash2)
#   MODEL_DIR=... DFLASH=0 sh axcl/run.sh -s [port]   # disable speculative decoding
#   MODEL_DIR=... REASONING=auto sh axcl/run.sh -s [port]
# Overrides: MODEL_DIR, BIN_DIR, AXCL_LIB_DIR, GGUF, MMPROJ, DFLASH_GGUF,
#            NP, CTX, CTXCP, CACHE_RAM, CACHE_DIR, REASONING, TEMP, TOP_P, TOP_K, PRESENCE_PENALTY.

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
BIN_DIR=${BIN_DIR:-$REPO_DIR/build-axcl/bin}
AXCL_LIB_DIR=${AXCL_LIB_DIR:-/usr/local/axhelix/lib}

H=${MODEL_DIR:-}
if [ -z "$H" ]; then
    echo "ERROR: MODEL_DIR is not set." >&2
    echo "Example: MODEL_DIR=/root/llamacpp/models/Qwen3.8-27B-AX8860-llama.cpp sh $0 -s 8080" >&2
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

G=${GGUF:-$H/qwen3.8-27b-mxfp4.gguf}
P=${MMPROJ:-$H/mmproj-qwen3.8-27b-bf16.gguf}
D=${DFLASH_GGUF:-$H/Qwen3.8-27B-DFlash2-Q8_0.gguf}

NP=${NP:-1}
if [ "$NP" -gt 1 ] 2>/dev/null; then
    C=${CTX:-262144}
    KVU="-kvu"
else
    C=${CTX:-32768}
    KVU=""
fi

if [ "$NP" -ge 8 ] 2>/dev/null; then
    DEF_CTXCP=4; DEF_CACHE_RAM=2048
elif [ "$NP" -ge 4 ] 2>/dev/null; then
    DEF_CTXCP=6; DEF_CACHE_RAM=4096
else
    DEF_CTXCP=8; DEF_CACHE_RAM=4096
fi
CP=${CTXCP:-$DEF_CTXCP}
CR=${CACHE_RAM:-$DEF_CACHE_RAM}
CACHE="--cache-ram $CR"
if [ -n "${CACHE_DIR:-}" ] && mkdir -p "$CACHE_DIR" 2>/dev/null && [ -w "$CACHE_DIR" ]; then
    CACHE="--cache-ram 0 --slot-save-path $CACHE_DIR --cache-disk ${CACHE_DISK_MIB:-32768}"
fi

DFLASH_DEF=0
if [ -f "$D" ]; then DFLASH_DEF=1; fi
S=""
if [ "${DFLASH:-$DFLASH_DEF}" != "0" ]; then
    S="-md $D --spec-type draft-dflash --spec-draft-n-max ${DFLASH_N_MAX:-7}"
    export LLAMA_SPEC_ADAPTIVE=${LLAMA_SPEC_ADAPTIVE:-0}
    export LLAMA_DFLASH_MAX_CONC=${LLAMA_DFLASH_MAX_CONC:-8}
fi

M="-m $G -ngl 99 -b 4096 -ub 4096"
V="--mmproj $P"
REC="--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty 1.5 --repeat-penalty 1.0"
RECS="--temp ${TEMP:-0.7} --top-p ${TOP_P:-0.8} --top-k ${TOP_K:-20} --min-p 0 --presence-penalty ${PRESENCE_PENALTY:-0} --repeat-penalty 1.0"
REA="--reasoning ${REASONING:-off}"

case "${1:-}" in
-s)
    PORT=${2:-8080}
    # shellcheck disable=SC2086
    exec "$BIN_DIR/llama-server" $M $V $S $RECS -c "$C" -np "$NP" $KVU \
        -ctxcp "$CP" $CACHE --image-max-tokens 768 --jinja \
        --chat-template-file "$H/chat_template.jinja" $REA --host 0.0.0.0 --port "$PORT"
    ;;
-c)
    # shellcheck disable=SC2086
    exec "$BIN_DIR/llama-completion" $M -c "$C" -cnv $REC
    ;;
-i)
    if [ $# -lt 3 ]; then
        echo "Usage: MODEL_DIR=... sh $0 -i <image> \"<prompt>\" [n]" >&2
        exit 1
    fi
    img=$2; prompt=$3; n=${4:-512}
    # shellcheck disable=SC2086
    exec "$BIN_DIR/llama-mtmd-cli" $M $V -c 8192 \
        --image "$img" --image-max-tokens 768 -p "$prompt" -n "$n" --temp 0
    ;;
*)
    prompt=${1:-"The capital of France is"}
    n=${2:-512}
    # shellcheck disable=SC2086
    exec "$BIN_DIR/llama-completion" $M -c "$C" -p "$prompt" -n "$n" --temp 0 -no-cnv
    ;;
esac
