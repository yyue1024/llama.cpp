# `ggml-axera` AXCL 适配与性能优化提交追踪文档

本文档记录 `feat/qwen4-axcl` 分支从上游基线出发，逐步合入 **AXCL Host + PCIe 单卡适配** 与 **Qwen4-35B-A3B 性能优化** 的关键提交、改动逻辑、设计原因、构建验证方式及回滚策略，作为仓库内的自包含技术说明。

---

## 1. 仓库与基线信息

| 项目 | 值 |
| :--- | :--- |
| **工作分支** | `feat/qwen4-axcl` |
| **上游代码基线** | `ZHEQIUSHUI/llama.cpp` 分支 `feat/qwen4-multiuser` @ `320d29834` |
| **目标形态** | Host（RISC-V / x86_64）+ PCIe AX8860 加速卡（AXCL 3.3.0） |
| **兼容原则** | 默认 `GGML_AXERA_RT=native`，保持片上 `AX_SYS` / `AX_ENGINE` 零回归 |

---

## 2. 提交追踪总表

| 阶段 | Commit Hash | 状态 | 标题 | 改动规模 | 回滚 / 开关粒度 |
| :---: | :--- | :---: | :--- | :--- | :--- |
| **Base** | `320d29834` | 基线 | `server,axera: fix hybrid prefix cache ...` | — | 上游原始基线（仅 Native） |
| **Commit 1** | `f5958fc76` | **已提交（实机已验证）** | `ggml-axera: add AXCL host runtime backend and model adaptations` | 21 文件 (`+1555 / -786`) | 编译期开关 `-DGGML_AXERA_RT=native\|axcl`（默认 `native`） |
| **Commit 2** | `489f76f79` | **已提交（实机已验证）** | `ggml-axera: enable AXCL async batch execution via axclrtEngineExecuteAsync` | 2 文件 (`+81 / -11`) | 运行时 opt-in：`GGML_AXERA_ASYNC=1` |
| **Commit 3** | `da7414f39` | **已提交（实机已验证）** | `ggml-axera: add opt-in AXCL device-side PLE gather offload for Qwen4` | 6 文件 (`+708 / -3`) | 运行时 opt-in：`GGML_AXERA_Q4E_PLE_DEV=1`（默认关闭） |
| **Commit 4** | `f7b857cac` | **已提交（待上板复测）** | `ggml-axera: prefer axclrtEngineLoadFromHostMem in AXCL load_from_mem` | 2 文件 (`+12 / -1`) | 失败自动回退原 `Malloc+H2D+LoadFromMem`，或 `git revert f7b857cac` |
| **Commit 5** | `cb0811b39` | **已提交（待上板复测）** | `ggml-axera: pipeline AXCL PLE stream ops and harden axcl_state lifetime` | 3 文件 (`+172 / -66`) | 仅在 `GGML_AXERA_Q4E_PLE_DEV=1` 生效，或 `git revert cb0811b39` |

---

## 3. Commit 1 详细修改逻辑（`f5958fc76`）

**目标**：在不破坏片上 Native 模式的前提下，为 `ggml-axera` 建立统一的双后端运行时抽象层，打通 Host + PCIe AX8860 单卡基础推理（单路、DFlash2、多并发）。

### 3.1 构建系统（1 文件）

- **`ggml/src/ggml-axera/CMakeLists.txt`**（`+50 / -11`）
  - **修改原因**：原构建脚本硬编码要求片上 BSP（`GGML_AXERA_BSP_DIR`）并链接 `ax_engine` / `ax_interpreter` / `ax_sys`，无法在 Host + AXCL 环境下编译。
  - **修改逻辑**：
    1. 新增 `GGML_AXERA_RT` 选项（可选 `native` / `axcl`，默认 `native`），分别定义编译宏 `AXERA_RT_NATIVE=1` 与 `AXERA_RT_AXCL=1`；
    2. `axcl` 模式下检查 `GGML_AXERA_AXCL_INCLUDE_DIR/axcl_rt.h`，编译 `core/ax_rt_axcl.cpp`；传入 `GGML_AXERA_AXCL_LIB_DIR` 时链接 `libaxcl_rt` + `libaxcl_engine` 并附加 `-Wl,-rpath`；
    3. 新增 `GGML_AXERA_AXCL_STUBS` 分支，无卡或无 AXCL 动态库时编译 `core/axcl_stubs.cpp` 作为链接桩，便于 CI / PC 侧验证编译；
    4. 针对 GCC 给 `models/qwen38_flash/q38fn_gguf_banks.cpp` 附加 `-fno-tree-vectorize` 规避自动向量化编译异常。

### 3.2 双后端运行时抽象层（4 个新增文件）

- **`ggml/src/ggml-axera/core/ax_rt.h`**（`+125`）
  - **设计逻辑**：将上层引擎与模型依赖的底层能力统一抽象为 `axera::rt::*` 接口，屏蔽片上共享内存与 PCIe 独立显存差异，涵盖：
    - 运行时生命周期：`init()` / `shutdown()` / `copy_backend()` / `cmm_memory()`；
    - 内存与同步：`alloc()` / `free()` / `release_shadow()` / `flush()`（H2D）/ `invalidate()`（D2H）/ `memcpy_d2d()` / `memset_dev()`；
    - 模型与执行：`load_from_file()` / `load_from_mem()` / `unload()` / `io_bind()` / `run_sync()` / 异步批提交声明 `async_enabled()` / `async_batch_*()`。
- **`ggml/src/ggml-axera/core/ax_rt_native.cpp`**（`+466`）
  - **设计逻辑**：完整承接原 `AX_SYS_MemAlloc*` / `AX_ENGINE_*` 片上逻辑，`copy_backend()` 返回 `false`，保证默认 `GGML_AXERA_RT=native` 行为与上游 `320d29834` 等价。
- **`ggml/src/ggml-axera/core/ax_rt_axcl.cpp`**（`+471`）
  - **设计逻辑**：
    1. **Shadow Memory 模型**：AXCL 下 Host 无法直接解引用设备 CMM 物理地址，因此 `alloc()` 分配设备 CMM 的同时在 Host 分配影子缓冲（shadow buffer）；上层仍通过 `vir` 指针读写，再通过 `flush()`（`AXCL_MEMCPY_HOST_TO_DEVICE`）和 `invalidate()`（`AXCL_MEMCPY_DEVICE_TO_HOST`）完成显式同步；
    2. **`release_shadow()` 降宿主内存**：对于仅由 NPU 内部读写的大块设备缓冲（如 KV Cache、多并发状态池），初始化后主动释放 Host shadow 仅保留设备句柄，防止小内存 Host（如 8 GiB RAM）OOM；
    3. **设备上下文管理**：通过 `ensure_thread_context()` 保证多线程推理场景下每个工作线程绑定有效 AXCL context；
    4. **模型加载**：`load_from_mem()` 当前采用 `axclrtMalloc` + `H2D` + `axclrtEngineLoadFromMem` + `axclrtFree`；
    5. **同步执行**：本提交中 `run_sync()` 调用 `axclrtEngineExecute`，异步批提交 `async_enabled()` 暂为空桩返回 `false`（将在 Commit 2 补全）。
- **`ggml/src/ggml-axera/core/axcl_stubs.cpp`**（`+111`）
  - **设计逻辑**：为 `GGML_AXERA_AXCL_STUBS=ON` 提供 AXCL C API 空实现，仅用于无卡编译检查。

### 3.3 核心封装与 Buffer 层（6 文件）

- **`core/manifest.h` / `core/manifest.cpp`**（`+130 / -508`）：移除原 `manifest.cpp` 中大量直调 `AX_ENGINE_*` 的实现，统一委托给 `axera::rt::*`；新增 `axera_io_set` 封装，兼容 Native 与 AXCL 的输入/输出张量绑定与执行。
- **`core/runtime.h` / `core/runtime.cpp`**（`+88 / -123`）：`axera_cmm` 底层结构切换为持有 `axera::rt::memory`，`flush` / `invalidate` / `d2d` / `release_shadow` 透传至后端实现。
- **`ggml-axera-buffer.cpp`**（`+19 / -8`）：在 `copy_backend()` 模式下补齐后端 buffer 的 H2D / D2H 数据同步。
- **`ops/ops.cpp`**（`+17 / -0`）：在 `output_head` 读取设备端输出 logits 前补充 `invalidate` 同步，避免 AXCL 下 Host 读到过期影子数据。

### 3.4 模型层适配（10 文件）

- **`models/qwen4exp/qwen4exp.cpp`**（`+83 / -60`）
  1. **执行接口迁移**：将内嵌 `.axmodel` 子图直接调用 `AX_ENGINE_IO_T` / `AX_ENGINE_RunSync` 的路径统一替换为 `axera_io_set` + `axera::rt::run_sync`；
  2. **纯设备态缓冲 `release_shadow()`**：对 Paged KV Cache 与 GDN/PLE/DFlash2 状态池释放 Host shadow，显著降低宿主常驻内存；
  3. **AXCL 完整声明尺寸分配（防越界约束）**：
     - **原因**：上游 Native 版为了省内存，会在实际页数 `pages_dec < qsa_max_pages` 或并发槽位 `n_slots < 8` 时按需分配小于模型声明大小的 CMM；但 AXCL 在 `axclrtEngineSetInput/OutputBufferByIndex` 禁止 `size == 0`，且执行前通过 `axclrtTokenVaResolveBatch` 强校验 `[token, token + size)` 必须完全落在已分配的设备 CMM 区间内，要求满足 `实际分配 CMM >= 传入 bytes >= 模型声明大小`；
     - **逻辑**：在 `axera::rt::copy_backend()` 为真时，Paged KV 强制按模型完整声明 `decl` 分配，状态池（`pool_gdn_*`、`pool_ple_state`、`pool_df2_*`）按 `std::max(n_slots, 8)` 分配；
  4. **IO Buffer 重绑**：动态切页与多并发绑定时同步更新 `io_buffer` 的设备地址与所属 `owner` 句柄，确保 AXCL 按正确设备地址执行。
- **其余 9 个模型文件机械迁移**（`qwen38_flash.cpp`、`lightnav_vit_full.cpp`、`q3vl30_vit_full.cpp`、`qwen3vl4b_vit_full.cpp`、`minicpm_ocr_vit_full.cpp`、`minicpmv4_7_vit.cpp`、`qwen35_vit.cpp`、`qwen35_vit_full.cpp`、`qwen3_asr.cpp`）：
  - 统一替换裸 `AX_ENGINE_RunSync` 为 `axera::rt::run_sync` 并补齐 `io_buffer` 设备绑定字段，保证 `GGML_AXERA_RT=axcl` 下全仓库一次编译通过且不改变原有数学逻辑。

---

## 4. Commit 1 构建与验证记录

### 4.1 无卡 Stub 编译验证（已通过）

在 x86_64（GCC 11.4.0）环境使用打包后的 AXCL 头文件目录验证通过（`[100%] Built target ggml-axera`）：

```bash
cmake -S . -B /tmp/build-llama-axcl-c1 \
  -DGGML_AXERA=ON -DGGML_AXERA_RT=axcl -DGGML_AXERA_AXCL_STUBS=ON \
  -DGGML_AXERA_AXCL_INCLUDE_DIR=<AXCL_SDK>/include \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/build-llama-axcl-c1 --target ggml-axera -j$(nproc)
```

### 4.2 实机 AXCL 编译命令（Host + AX8860）

```bash
cmake -S . -B build-axcl \
  -DGGML_AXERA=ON -DGGML_AXERA_RT=axcl \
  -DGGML_AXERA_AXCL_INCLUDE_DIR=/usr/local/axhelix/include \
  -DGGML_AXERA_AXCL_LIB_DIR=/usr/local/axhelix/lib \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-axcl --target llama-completion llama-server -j$(nproc)
```

---

## 5. 优化提交详细修改逻辑（Commit 2 / 3 / 4 / 5）

### 5.1 Commit 2（`489f76f79`）：P0 异步批提交（`GGML_AXERA_ASYNC=1`）
- **改动范围**：`core/ax_rt_axcl.cpp`、`core/axcl_stubs.cpp`（`+81 / -11`，不改动模型层）。
- **核心逻辑**：
  1. 补全 `async_enabled()` / `async_batch_add()` / `async_batch_wait()` / `async_batch_delete()` / `async_batch_size()`；
  2. 通过 `axclrtEngineExecuteAsync` 在 `state().stream` 上连续发射子图、统一由 `axclrtSynchronizeStream` 收口，并增加 `stream_mu` 互斥保护与同步失败 `std::abort()`（防止异步错误被静默吞没）；
  3. 同步加固 `shutdown()` / `free()` / `destroy()` 中的空 context 保护，并补齐 `axcl_stubs.cpp` 的 `axclrtEngineExecuteAsync` 桩；
  4. **接口选型说明**：选用 `axclrtEngineExecuteAsync` 而非 `axclrtEngineRunAsync`，因其底层与同步接口共享 `AX_ENGINE_RunSyncV2` 语义，无需重构全部模型的 `AX_ENGINE_STREAM_ACCESS_READ_WRITE` 复用属性。

### 5.2 Commit 3（`da7414f39`）：Opt v3 卡端 PLE 下沉（`GGML_AXERA_Q4E_PLE_DEV=1`）
- **改动范围**：`core/ax_rt.h`、`core/ax_rt_axcl.cpp`、`core/axcl_stubs.cpp`、`models/qwen4exp/qwen4exp.cpp`，新增 `models/qwen4exp/qwen4_ple_kernel.cpp` 与 `models/qwen4exp/build_ple_kernel_aarch64.sh`（`+708 / -3`）。
- **核心逻辑**：
  1. 启动时将 Qwen4 20.27 GiB Q8_0 PLE 表按 64 MiB 顺序分块一次性上传常驻卡端 uncached CMM（规避 Worker 对大表做无谓的 cache invalidate）；
  2. 通过 AXCL `axclrtCpuKernel*` 在卡端 AArch64 CPU 执行 `qwen4_ple_gather_q8_bf16` 完成查表 + Q8_0→BF16 反量化（bit-exact 等价，不修改 `.gguf` / `.axmodel`，多线程错误状态采用 `std::atomic<int32_t>`）；
  3. 覆盖全路径：单路 Prefill、多并发 Decode/DFlash2（`ple_dev_gather_to_host` 复用 4 MiB cached 输出缓冲）以及多并发 Packed Prefill 直写设备端页缓冲 `dyn_pre_pages[gp]["ple_embd"]`（`ple_dev_gather_page`，省去大块 PCIe D2H+H2D 往返）；
  4. **零侵入与回滚**：默认关闭（opt-in），设置 `GGML_AXERA_Q4E_PLE_DEV=0` 即可免重编一键回滚至原版 Host CPU 路径；Native 运行时下 `ple_dev_*` 全为 `inline` 空实现。
- **卡端算子交叉编译命令**：
  ```bash
  AXCL_INC=<AXCL_SDK>/include CROSS_CXX=aarch64-linux-gnu-g++ \
    ./ggml/src/ggml-axera/models/qwen4exp/build_ple_kernel_aarch64.sh libqwen4_ple_kernel.so
  ```
- **AXCL SDK 前置依赖（重要）**：
  - 本提交**不包含**应用层退出段错误（`rc=139`）规避代码；
  - 该问题根因为 AXCL SDK 中 `axcl::rt::cpu_kernel::registry::instance()`（`axcl/host/runtime/cpu_kernel/registry.cpp`）使用局部静态对象，在 `std::atexit()` 调用 `axclFinalize()` 时触发 LIFO 逆序 Use-After-Destruction；
  - 启用 `GGML_AXERA_Q4E_PLE_DEV=1` 需配套已将 `registry::instance()` 修复为 immortal singleton（heap 分配不析构）的 AXCL SDK。

### 5.3 Commit 4（`f7b857cac`）：模型加载优先使用 `axclrtEngineLoadFromHostMem`
- **改动范围**：`core/ax_rt_axcl.cpp`、`core/axcl_stubs.cpp`（`+12 / -1`）。
- **核心逻辑**：
  1. `load_from_mem()` 优先调用 `axclrtEngineLoadFromHostMem(model, bytes, &k->model_id)`，支持 AX8860 Engine V3 卡端权重原地复用（in-place），消除原手动 `Malloc + H2D + LoadFromMem + Free` 带来的二次拷贝与 2x 加载期瞬时 CMM 峰值；
  2. 若 `axclrtEngineLoadFromHostMem` 返回非 `AXCL_SUCC`，打印警告并自动回退至原 `axclrtMalloc + H2D + axclrtEngineLoadFromMem + axclrtFree` 路径，保证向下兼容；
  3. **验证状态**：已完成 AXCL 头文件/Stub 编译验证，冷启提速幅度待上板实测确认。

### 5.4 Commit 5（`cb0811b39`）：PLE 流流水线批提交与 `axcl_state` 生命周期加固
- **改动范围**：`core/ax_rt.h`、`core/ax_rt_axcl.cpp`、`models/qwen4exp/qwen4exp.cpp`（`+172 / -66`）。
- **核心逻辑**：
  1. **多页 PLE 批提交（`ple_dev_gather_pages`）**：将 `ps.dev_idx` 容量扩展至 4,096 行（16 页 × 256 行），`qwen4exp.cpp` 在 `direct_pages` 路径一次传入整批页请求；每批最多 16 页合并为 **1 次 `axclrtMemcpyAsync(H2D)` + N 次 `axclrtLaunchCpuKernelAsync` + 1 次 `axclrtSynchronizeStream`**，大幅削减长文 Prefill（如 `p4k` 16 页、`p32k` 128 页）的逐页同步往返；
  2. **异步 D2H 合并（`ple_dev_gather_to_host`）**：在 `ps.stream` 上直接串联 `axclrtLaunchCpuKernelAsync` → `axclrtMemcpyAsync(D2H, ps.stream)` → 1 次 `axclrtSynchronizeStream`（利用 AXCL Worker Stream FIFO 严格保序），每 chunk 减少 1 次 Host↔Device 握手；
  3. **`axcl_state` immortal singleton 加固**：将 `state()` 中的局部静态对象改为 heap 分配不析构（`static axcl_state * s = new axcl_state();`），避免进程退出阶段先构造的全局对象析构调用 `free()`/`destroy()` 时触发 `s.mu` 析构竞争；
  4. **验证状态**：已完成 AXCL 头文件/Stub 编译验证，可与 Commit 4 一起上板联测。

---

## 6. 推荐运行环境变量（Host + AX8860）

```bash
export LD_LIBRARY_PATH=/usr/local/axhelix/lib:${LD_LIBRARY_PATH}
export GGML_AXERA_KERNEL_DIR=/path/to/model/kernels   # 内含 libqwen4_ple_kernel.so
export GGML_AXERA_ASYNC=1                             # 启用 Commit 2 异步批提交
export GGML_AXERA_Q4E_PLE_DEV=1                       # 启用 Commit 3 卡端 PLE 下沉（需配套已修复 registry.cpp 的 AXCL SDK）
```
