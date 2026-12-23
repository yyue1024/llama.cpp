#!/usr/bin/env bash
set -euo pipefail
# Cross-compile AX8860 device-side AArch64 custom CPU kernel (libqwen4_ple_kernel.so)
# Usage:
#   AXCL_INC=/path/to/axcl/include \
#   CROSS_CXX=aarch64-linux-gnu-g++ \
#   ./build_ple_kernel_aarch64.sh [output.so]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${SRC:-${SCRIPT_DIR}/qwen4_ple_kernel.cpp}"
OUT="${1:-libqwen4_ple_kernel.so}"
CROSS_CXX="${CROSS_CXX:-aarch64-linux-gnu-g++}"
AXCL_INC="${AXCL_INC:?Set AXCL_INC to the directory containing axcl_cpu_kernel_api.h}"

"$CROSS_CXX" -O3 -fPIC -shared -fvisibility=hidden -std=c++17 \
  -I"$AXCL_INC" \
  "$SRC" -o "$OUT"

file "$OUT"
nm -D "$OUT" | grep axclCpuKernelGetApiV1
md5sum "$OUT"
