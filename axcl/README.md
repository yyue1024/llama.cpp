# Qwen3.6-35B-A3B AXCL 运行指南（分支 `qwen36-axcl`）

本目录提供与官方模型包 [`AXERA-TECH/Qwen3.6-35B-A3B-AX8860-llama.cpp`](https://huggingface.co/AXERA-TECH/Qwen3.6-35B-A3B-AX8860-llama.cpp) 配套的 AXCL 启动脚本，**无需修改模型包内任何文件**，适用于 `x86_64` / `aarch64` / `riscv64` 宿主机 + AX8860 PCIe 加速卡（`axhelix >= 3.4.0`）。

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
cmake --build build-axcl --target llama-completion llama-server llama-mtmd-cli -j"$(nproc)"
```

## 2. 一键运行（对齐官方 `run.sh` 用法）

```bash
export MODEL_DIR=/path/to/Qwen3.6-35B-A3B-AX8860-llama.cpp

sh axcl/run.sh "The capital of France is" 64              # 单次贪心补全
sh axcl/run.sh -c                                         # 多轮交互对话
sh axcl/run.sh -s 8080                                    # OpenAI 服务（默认 DFlash2）
NP=4 sh axcl/run.sh -s 8080                               # 4 路并发 256K 统一 KV 池
NP=8 sh axcl/run.sh -s 8080                               # 8 路并发 256K 统一 KV 池
DFLASH=0 sh axcl/run.sh -s 8080                           # 关闭投机解码
sh axcl/run.sh -i "$MODEL_DIR/bus.jpg" "Describe this image." 64
VIT=640x480 sh axcl/run.sh -i "$MODEL_DIR/bus.jpg" "Describe this image." 64
```

## 3. 严格冷启基准测试（对齐官方 `bench.sh`）

```bash
export MODEL_DIR=/path/to/Qwen3.6-35B-A3B-AX8860-llama.cpp

# 默认严格冷启（COLD_START=1，逐项 drop_caches + 禁用缓存）
bash axcl/bench.sh

```
