# Qwen4-35B-A3B AXCL 运行指南（分支 `feat/qwen4-axcl`）

本目录提供与官方模型包 [`AXERA-TECH/Qwen4-35B-A3B-AX8860-llama.cpp`](https://huggingface.co/AXERA-TECH/Qwen4-35B-A3B-AX8860-llama.cpp) 配套的 AXCL 启动脚本，**无需修改模型包内任何文件**，适用于 `x86_64` / `aarch64` / `riscv64` 宿主机 + AX8860 PCIe 加速卡（`axhelix >= 3.4.0`）。

## 1. 编译 AXCL 二进制

```bash
source /etc/profile.d/axhelix.sh
cmake -S . -B build-axcl \
  -DGGML_AXERA=ON -DGGML_AXERA_RT=axcl \
  -DGGML_AXERA_AXCL_INCLUDE_DIR=/usr/local/axhelix/include \
  -DGGML_AXERA_AXCL_LIB_DIR=/usr/local/axhelix/lib \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-axcl --target llama-completion llama-server -j"$(nproc)"
```

### （可选）交叉编译卡端 PLE 算子 `libqwen4_ple_kernel.so`

适用于 8 GiB / 16 GiB 小内存宿主机，将 `20.27 GiB` PLE 表下沉到 AX8860 卡端 CMM（`GGML_AXERA_Q4E_PLE_DEV=1`）：

```bash
AXCL_INC=/usr/local/axhelix/include CROSS_CXX=aarch64-linux-gnu-g++ \
  ./ggml/src/ggml-axera/models/qwen4exp/build_ple_kernel_aarch64.sh libqwen4_ple_kernel.so
cp libqwen4_ple_kernel.so "$MODEL_DIR/kernels/"
```

## 2. 一键运行（对齐官方 `run.sh` 用法）

```bash
export MODEL_DIR=/path/to/Qwen4-35B-A3B-AX8860-llama.cpp

sh axcl/run.sh "The capital of France is" 64              # 单次贪心补全（默认 Host PLE）
sh axcl/run.sh -c                                         # 多轮交互对话
sh axcl/run.sh -s 8080                                    # OpenAI 服务（默认 DFlash2 + Host PLE）
GGML_AXERA_Q4E_PLE_DEV=1 sh axcl/run.sh -s 8080           # OpenAI 服务（卡端 PLE 下沉）
NP=4 sh axcl/run.sh -s 8080                               # 4 路并发服务
NP=8 sh axcl/run.sh -s 8080                               # 8 路并发服务
DFLASH=0 sh axcl/run.sh -s 8080                           # 关闭投机解码
```

## 3. 严格冷启基准测试（对齐官方 `bench.sh`）

```bash
export MODEL_DIR=/path/to/Qwen4-35B-A3B-AX8860-llama.cpp

# 默认严格冷启（COLD_START=1，Host PLE）
bash axcl/bench.sh

# 卡端 PLE 下沉模式（需先部署 kernels/libqwen4_ple_kernel.so）
GGML_AXERA_Q4E_PLE_DEV=1 bash axcl/bench.sh
```
