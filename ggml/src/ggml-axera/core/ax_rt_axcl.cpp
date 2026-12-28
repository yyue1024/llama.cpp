// AXCL backend: host + AX8860 PCIe card via AXCL RT.
// Uses demand-paged anonymous mmap shadows + MADV_DONTNEED reclamation so 23 GiB models run cleanly on 8 GiB hosts.
#include "ax_rt.h"

#include <axcl.h>
#include <axcl_rt.h>
#include <axcl_rt_cpu_kernel.h>

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace axera {
namespace rt {
namespace {

struct axcl_state {
    bool          init_ready = false;
    bool          device_ready = false;
    bool          context_ready = false;
    bool          engine_ready = false;
    bool          stream_ready = false;
    int           device_id = 0;
    axclrtContext context = nullptr;
    axclrtStream  stream = nullptr;
    bool          stream_pending = false;
    std::mutex    mu;
    std::mutex    stream_mu;
};

axcl_state & state() {
    static axcl_state * s = new axcl_state();
    return *s;
}

void warn(const char * api, axclError ret) {
    const char * s = axclrtGetErrorString(ret);
    fprintf(stderr, "axera axcl: %s failed: 0x%x%s%s\n", api, (unsigned) ret, s ? " (" : "", s ? s : "");
    if (s) {
        fputc(')', stderr);
        fputc('\n', stderr);
    }
}

bool check(const char * api, axclError ret) {
    if (ret == AXCL_SUCC) {
        return true;
    }
    warn(api, ret);
    return false;
}

inline void ensure_thread_context() {
    axcl_state & s = state();
    if (!s.context) {
        return;
    }
    thread_local axclrtContext tl_ctx = nullptr;
    if (tl_ctx != s.context) {
        if (axclrtSetCurrentContext(s.context) == AXCL_SUCC) {
            tl_ctx = s.context;
        }
    }
}

inline size_t page_size() {
    static const size_t ps = [] {
        long r = sysconf(_SC_PAGESIZE);
        return r > 0 ? (size_t) r : 4096u;
    }();
    return ps;
}

inline size_t mmap_len(size_t bytes) {
    const size_t ps = page_size();
    const size_t n  = bytes ? bytes : 1;
    return (n + ps - 1) & ~(ps - 1);
}

struct axcl_kernel {
    uint64_t       model_id = 0;
    uint64_t       context_id = 0;
    axclrtEngineIO binding = nullptr;
    std::mutex     mu;
};

axcl_kernel * as_kernel(kernel_handle handle) {
    return (axcl_kernel *) handle;
}

void copy_meta(io_meta & d, const char * name, uint64_t bytes, int dtype, const axclrtEngineIODims & dims) {
    d.pName      = name ? name : "";
    d.nSize      = bytes;
    d.eDataType  = dtype;
    d.nShapeSize = dims.dimCount < 0 ? 0 : (uint32_t) dims.dimCount;
    d.pShape.fill(0);
    for (uint32_t i = 0; i < d.nShapeSize && i < d.pShape.size(); ++i) {
        d.pShape[i] = dims.dims[i];
    }
}

}  // namespace

bool init() {
    axcl_state & s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.init_ready) {
        ensure_thread_context();
        return true;
    }
    if (const char * d = std::getenv("GGML_AXERA_AXCL_DEVICE")) {
        s.device_id = std::atoi(d);
    }
    const char * cfg = std::getenv("GGML_AXERA_AXCL_CONFIG");
    if (!check("axclInit", axclInit(cfg ? cfg : ""))) {
        return false;
    }
    s.init_ready = true;
    if (!check("axclrtSetDevice", axclrtSetDevice(s.device_id))) {
        return false;
    }
    s.device_ready = true;
    if (!check("axclrtCreateContext", axclrtCreateContext(&s.context, s.device_id))) {
        return false;
    }
    s.context_ready = true;
    if (!check("axclrtSetCurrentContext", axclrtSetCurrentContext(s.context))) {
        return false;
    }
    if (!check("axclrtEngineInit", axclrtEngineInit(AXCL_VNPU_DISABLE))) {
        return false;
    }
    s.engine_ready = true;
    if (!check("axclrtCreateStream", axclrtCreateStream(&s.stream))) {
        return false;
    }
    s.stream_ready = true;
    std::atexit(shutdown);
    fprintf(stderr, "axera axcl: initialized device %d, virtual demand-paged shadow runtime\n", s.device_id);
    return true;
}

void shutdown() {
    axcl_state & s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.context_ready && s.context) {
        axclrtSetCurrentContext(s.context);
    }
    ple_dev_shutdown();
    if (s.stream_ready) {
        axclrtDestroyStream(s.stream);
        s.stream_ready = false;
    }
    if (s.engine_ready) {
        axclrtEngineFinalize();
        s.engine_ready = false;
    }
    if (s.context_ready) {
        axclrtDestroyContext(s.context);
        s.context = nullptr;
        s.context_ready = false;
    }
    if (s.device_ready) {
        axclrtResetDevice(s.device_id);
        s.device_ready = false;
    }
    if (s.init_ready) {
        axclFinalize();
        s.init_ready = false;
    }
}

const char * backend_name() {
    return "AXCL RT";
}

bool copy_backend() {
    return true;
}

bool memory_info(size_t * free, size_t * total) {
    if (!init()) {
        return false;
    }
    ensure_thread_context();
    size_t f = 0, t = 0;
    if (!check("axclrtGetMemInfo", axclrtGetMemInfo(AXCL_DDR_CMM, &f, &t))) {
        return false;
    }
    if (free)  *free  = f;
    if (total) *total = t;
    return true;
}

bool alloc(memory * out, size_t bytes, size_t alignment, bool cached, const char * tag) {
    (void) alignment;
    (void) tag;
    if (!init()) {
        return false;
    }
    ensure_thread_context();
    *out = {};
    const size_t n  = bytes ? bytes : 1;
    const size_t ml = mmap_len(n);
    void * host = mmap(nullptr, ml, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (host == MAP_FAILED) {
        fprintf(stderr, "axera axcl: mmap(%zu) failed\n", ml);
        return false;
    }
    void * dev = nullptr;
    const axclError ret = cached ? axclrtMallocCached(&dev, n, AXCL_MEM_MALLOC_HUGE_FIRST)
                                 : axclrtMalloc(&dev, n, AXCL_MEM_MALLOC_HUGE_FIRST);
    if (!check(cached ? "axclrtMallocCached" : "axclrtMalloc", ret) || !dev) {
        munmap(host, ml);
        return false;
    }
    out->host   = host;
    out->dev    = dev;
    out->phy    = (uint64_t) (uintptr_t) dev;
    out->size   = bytes;
    out->cached = cached;
    out->owned  = true;
    out->shadow = true;
    return true;
}

void free(memory * mem) {
    if (!mem) {
        return;
    }
    if (mem->owned && mem->dev && state().context_ready && state().context) {
        axclrtSetCurrentContext(state().context);
        check("axclrtFree", axclrtFree(mem->dev));
    }
    if (mem->owned && mem->host) {
        munmap(mem->host, mmap_len(mem->size));
    }
    *mem = {};
}

void * map(const memory & mem, size_t offset) {
    return (char *) mem.host + offset;
}

void stream_sync() {
    axcl_state & s = state();
    if (!s.stream_ready || !s.stream) {
        return;
    }
    ensure_thread_context();
    std::lock_guard<std::mutex> slock(s.stream_mu);
    if (!s.stream_pending) {
        return;
    }
    const axclError ret = axclrtSynchronizeStream(s.stream);
    s.stream_pending = false;
    if (ret != AXCL_SUCC) {
        warn("axclrtSynchronizeStream", ret);
        fprintf(stderr, "axera axcl: fatal async stream sync error 0x%x; aborting\n", (unsigned) ret);
        std::abort();
    }
}

void release_shadow(const memory & mem, size_t offset, size_t bytes) {
    if (!bytes || !mem.host || !mem.shadow) {
        return;
    }
    stream_sync();
    const size_t ps = page_size();
    const uintptr_t base = (uintptr_t) mem.host + offset;
    const uintptr_t end  = base + bytes;
    const uintptr_t p0   = (base + ps - 1) & ~(ps - 1);
    const uintptr_t p1   = end & ~(ps - 1);
    if (p1 > p0) {
        madvise((void *) p0, (size_t) (p1 - p0), MADV_DONTNEED);
    }
}

void sync_to_device(const memory & mem, size_t offset, size_t bytes) {
    if (!bytes || !mem.host || !mem.dev) {
        return;
    }
    ensure_thread_context();
    check("axclrtMemcpy(H2D)", axclrtMemcpy((char *) mem.dev + offset, (const char *) mem.host + offset, bytes,
                                            AXCL_MEMCPY_HOST_TO_DEVICE));
}

void sync_to_device_async(const memory & mem, size_t offset, size_t bytes) {
    if (!bytes || !mem.host || !mem.dev) {
        return;
    }
    axcl_state & s = state();
    if (async_enabled() && s.stream_ready && s.stream) {
        ensure_thread_context();
        std::lock_guard<std::mutex> slock(s.stream_mu);
        if (check("axclrtMemcpyAsync(H2D)",
                  axclrtMemcpyAsync((char *) mem.dev + offset, (const char *) mem.host + offset, bytes,
                                    AXCL_MEMCPY_HOST_TO_DEVICE, s.stream))) {
            s.stream_pending = true;
            return;
        }
    }
    sync_to_device(mem, offset, bytes);
}

void sync_from_device_async(const memory & mem, size_t offset, size_t bytes) {
    if (!bytes || !mem.host || !mem.dev) {
        return;
    }
    axcl_state & s = state();
    if (async_enabled() && s.stream_ready && s.stream) {
        ensure_thread_context();
        std::lock_guard<std::mutex> slock(s.stream_mu);
        if (check("axclrtMemcpyAsync(D2H)",
                  axclrtMemcpyAsync((char *) mem.host + offset, (const char *) mem.dev + offset, bytes,
                                    AXCL_MEMCPY_DEVICE_TO_HOST, s.stream))) {
            s.stream_pending = true;
            return;
        }
    }
    sync_from_device(mem, offset, bytes);
}

void sync_from_device(const memory & mem, size_t offset, size_t bytes) {
    if (!bytes || !mem.host || !mem.dev) {
        return;
    }
    stream_sync();
    ensure_thread_context();
    check("axclrtMemcpy(D2H)", axclrtMemcpy((char *) mem.host + offset, (const char *) mem.dev + offset, bytes,
                                            AXCL_MEMCPY_DEVICE_TO_HOST));
}

void copy_d2d(const memory & dst, size_t dst_offset, const memory & src, size_t src_offset, size_t bytes) {
    if (!bytes || !dst.dev || !src.dev) {
        return;
    }
    stream_sync();
    ensure_thread_context();
    check("axclrtMemcpy(D2D)", axclrtMemcpy((char *) dst.dev + dst_offset, (const char *) src.dev + src_offset, bytes,
                                            AXCL_MEMCPY_DEVICE_TO_DEVICE));
}

void fill(const memory & mem, size_t offset, size_t bytes, int value) {
    if (!bytes || !mem.dev) {
        return;
    }
    stream_sync();
    ensure_thread_context();
    check("axclrtMemset", axclrtMemset((char *) mem.dev + offset, (uint8_t) value, bytes));
    if (!mem.host) {
        return;
    }
    if (value == 0) {
        if (offset == 0 && bytes == mem.size) {
            madvise(mem.host, mmap_len(mem.size), MADV_DONTNEED);
            return;
        }
        const size_t ps = page_size();
        const uintptr_t base = (uintptr_t) mem.host + offset;
        const uintptr_t end  = base + bytes;
        const uintptr_t p0   = (base + ps - 1) & ~(ps - 1);
        const uintptr_t p1   = end & ~(ps - 1);
        if (p1 > p0) {
            if (p0 > base) memset((void *) base, 0, (size_t) (p0 - base));
            madvise((void *) p0, (size_t) (p1 - p0), MADV_DONTNEED);
            if (end > p1) memset((void *) p1, 0, (size_t) (end - p1));
        } else {
            memset((void *) base, 0, bytes);
        }
    } else {
        memset((char *) mem.host + offset, value, bytes);
    }
}

kernel_handle load_from_mem(const void * model, size_t bytes) {
    if (!init() || !model || !bytes) {
        return nullptr;
    }
    ensure_thread_context();
    auto * k = new axcl_kernel;
    const axclError host_ret = axclrtEngineLoadFromHostMem(model, bytes, &k->model_id);
    if (host_ret == AXCL_SUCC) {
        return k;
    }
    warn("axclrtEngineLoadFromHostMem (fallback to Malloc+H2D+LoadFromMem)", host_ret);
    void * dev_model = nullptr;
    if (!check("axclrtMalloc(model)", axclrtMalloc(&dev_model, bytes, AXCL_MEM_MALLOC_HUGE_FIRST)) || !dev_model) {
        delete k;
        return nullptr;
    }
    if (!check("axclrtMemcpy(model H2D)", axclrtMemcpy(dev_model, model, bytes, AXCL_MEMCPY_HOST_TO_DEVICE))) {
        axclrtFree(dev_model);
        delete k;
        return nullptr;
    }
    const bool ok = check("axclrtEngineLoadFromMem", axclrtEngineLoadFromMem(dev_model, bytes, &k->model_id));
    axclrtFree(dev_model);
    if (!ok) {
        delete k;
        return nullptr;
    }
    return k;
}

void destroy(kernel_handle handle) {
    auto * k = as_kernel(handle);
    if (!k) {
        return;
    }
    if (state().context_ready && state().context) {
        axclrtSetCurrentContext(state().context);
        if (k->binding) {
            axclrtEngineDestroyIO(k->binding);
        }
        if (k->model_id) {
            axclrtEngineUnload(k->model_id);
        }
    }
    delete k;
}

bool create_context(kernel_handle handle) {
    auto * k = as_kernel(handle);
    ensure_thread_context();
    return k && check("axclrtEngineCreateContext", axclrtEngineCreateContext(k->model_id, &k->context_id));
}

bool get_io_info(kernel_handle handle, io_info * out) {
    auto * k = as_kernel(handle);
    if (!k) {
        return false;
    }
    ensure_thread_context();
    axclrtEngineIOInfo info = nullptr;
    if (!check("axclrtEngineGetIOInfo", axclrtEngineGetIOInfo(k->model_id, &info)) || !info) {
        return false;
    }
    const uint32_t ni = axclrtEngineGetNumInputs(info);
    const uint32_t no = axclrtEngineGetNumOutputs(info);
    out->nInputSize  = ni;
    out->nOutputSize = no;
    out->pInputs.assign(ni, {});
    out->pOutputs.assign(no, {});
    bool ok = true;
    for (uint32_t i = 0; ok && i < ni; ++i) {
        axclrtEngineIODims dims{};
        AX_ENGINE_DATA_TYPE_T dtype = AX_ENGINE_DT_UNKNOWN;
        const char * name = axclrtEngineGetInputNameByIndex(info, i);
        const uint64_t bytes = axclrtEngineGetInputSizeByIndex(info, 0, i);
        ok = check("axclrtEngineGetInputDims", axclrtEngineGetInputDims(info, 0, i, &dims)) &&
             check("axclrtEngineGetInputDataType", axclrtEngineGetInputDataType(info, i, &dtype));
        if (ok) {
            copy_meta(out->pInputs[i], name, bytes, (int) dtype, dims);
        }
    }
    for (uint32_t i = 0; ok && i < no; ++i) {
        axclrtEngineIODims dims{};
        AX_ENGINE_DATA_TYPE_T dtype = AX_ENGINE_DT_UNKNOWN;
        const char * name = axclrtEngineGetOutputNameByIndex(info, i);
        const uint64_t bytes = axclrtEngineGetOutputSizeByIndex(info, 0, i);
        ok = check("axclrtEngineGetOutputDims", axclrtEngineGetOutputDims(info, 0, i, &dims)) &&
             check("axclrtEngineGetOutputDataType", axclrtEngineGetOutputDataType(info, i, &dtype));
        if (ok) {
            copy_meta(out->pOutputs[i], name, bytes, (int) dtype, dims);
        }
    }
    if (ok) {
        ok = check("axclrtEngineCreateIO", axclrtEngineCreateIO(info, &k->binding));
    }
    axclrtEngineDestroyIOInfo(info);
    return ok;
}

bool set_affinity(kernel_handle handle, uint32_t mask) {
    auto * k = as_kernel(handle);
    ensure_thread_context();
    return k && check("axclrtEngineSetAffinity", axclrtEngineSetAffinity(k->model_id, (axclrtEngineSet) mask));
}

bool get_affinity(kernel_handle handle, uint32_t * mask) {
    auto * k = as_kernel(handle);
    if (!k) {
        return false;
    }
    ensure_thread_context();
    axclrtEngineSet set = 0;
    if (!check("axclrtEngineGetAffinity", axclrtEngineGetAffinity(k->model_id, &set))) {
        return false;
    }
    *mask = (uint32_t) set;
    return true;
}

int run_on_stream(kernel_handle handle, const io_set & io) {
    auto * k = as_kernel(handle);
    if (!k || !k->binding) {
        return -1;
    }
    axcl_state & s = state();
    if (!async_enabled() || !s.stream_ready || !s.stream) {
        return run_sync(handle, io);
    }
    ensure_thread_context();
    std::lock_guard<std::mutex> lock(k->mu);
    for (uint32_t i = 0; i < io.nInputSize; ++i) {
        const io_buffer & b = io.pInputs[i];
        if (!check("axclrtEngineSetInputBufferByIndex",
                   axclrtEngineSetInputBufferByIndex(k->binding, i, b.pDevAddr, b.bytes))) {
            return -1;
        }
    }
    for (uint32_t i = 0; i < io.nOutputSize; ++i) {
        const io_buffer & b = io.pOutputs[i];
        if (!check("axclrtEngineSetOutputBufferByIndex",
                   axclrtEngineSetOutputBufferByIndex(k->binding, i, b.pDevAddr, b.bytes))) {
            return -1;
        }
    }
    std::lock_guard<std::mutex> slock(s.stream_mu);
    if (!check("axclrtEngineExecuteAsync",
               axclrtEngineExecuteAsync(k->model_id, k->context_id, 0, k->binding, s.stream))) {
        return -1;
    }
    s.stream_pending = true;
    return 0;
}

int run_sync(kernel_handle handle, const io_set & io) {
    auto * k = as_kernel(handle);
    if (!k || !k->binding) {
        return -1;
    }
    axcl_state & s = state();
    if (async_enabled() && s.stream_ready && s.stream && s.stream_pending) {
        if (run_on_stream(handle, io) != 0) {
            return -1;
        }
        stream_sync();
        return 0;
    }
    ensure_thread_context();
    std::lock_guard<std::mutex> lock(k->mu);
    for (uint32_t i = 0; i < io.nInputSize; ++i) {
        const io_buffer & b = io.pInputs[i];
        if (!check("axclrtEngineSetInputBufferByIndex",
                   axclrtEngineSetInputBufferByIndex(k->binding, i, b.pDevAddr, b.bytes))) {
            return -1;
        }
    }
    for (uint32_t i = 0; i < io.nOutputSize; ++i) {
        const io_buffer & b = io.pOutputs[i];
        if (!check("axclrtEngineSetOutputBufferByIndex",
                   axclrtEngineSetOutputBufferByIndex(k->binding, i, b.pDevAddr, b.bytes))) {
            return -1;
        }
    }
    if (!check("axclrtEngineExecute", axclrtEngineExecute(k->model_id, k->context_id, 0, k->binding))) {
        return -1;
    }
    return 0;
}

bool async_enabled() {
    static const bool on = [] {
        const char * s = std::getenv("GGML_AXERA_SYNC");
        const char * a = std::getenv("GGML_AXERA_ASYNC");
        if ((s && *s && std::atoi(s) != 0) || !(a && *a && std::atoi(a) != 0)) {
            return false;
        }
        fprintf(stderr, "axera axcl: NPU async stream batching enabled (GGML_AXERA_ASYNC=1)\n");
        return true;
    }();
    return on;
}

struct async_batch {
    size_t pending = 0;
};

async_batch * async_batch_new() { return new async_batch; }

void async_batch_wait(async_batch * batch) {
    if (!batch || batch->pending == 0) {
        return;
    }
    if (state().stream_ready && state().stream) {
        ensure_thread_context();
        std::lock_guard<std::mutex> slock(state().stream_mu);
        const axclError ret = axclrtSynchronizeStream(state().stream);
        state().stream_pending = false;
        if (ret != AXCL_SUCC) {
            warn("axclrtSynchronizeStream", ret);
            fprintf(stderr, "axera axcl: fatal async stream sync error 0x%x; aborting\n", (unsigned) ret);
            std::abort();
        }
    }
    batch->pending = 0;
}

void async_batch_delete(async_batch * batch) {
    if (!batch) {
        return;
    }
    async_batch_wait(batch);
    delete batch;
}

bool async_batch_add(async_batch * batch, kernel_handle handle, const char *, const io_set & io, const char *) {
    auto * k = as_kernel(handle);
    if (!batch || !k || !k->binding || !state().stream_ready || !state().stream) {
        return false;
    }
    ensure_thread_context();
    std::lock_guard<std::mutex> lock(k->mu);
    for (uint32_t i = 0; i < io.nInputSize; ++i) {
        const io_buffer & b = io.pInputs[i];
        if (!check("axclrtEngineSetInputBufferByIndex",
                   axclrtEngineSetInputBufferByIndex(k->binding, i, b.pDevAddr, b.bytes))) {
            return false;
        }
    }
    for (uint32_t i = 0; i < io.nOutputSize; ++i) {
        const io_buffer & b = io.pOutputs[i];
        if (!check("axclrtEngineSetOutputBufferByIndex",
                   axclrtEngineSetOutputBufferByIndex(k->binding, i, b.pDevAddr, b.bytes))) {
            return false;
        }
    }
    {
        std::lock_guard<std::mutex> slock(state().stream_mu);
        if (!check("axclrtEngineExecuteAsync",
                   axclrtEngineExecuteAsync(k->model_id, k->context_id, 0, k->binding, state().stream))) {
            return false;
        }
    }
    batch->pending++;
    return true;
}

size_t async_batch_size(const async_batch * batch) {
    return batch ? batch->pending : 0;
}

namespace {

struct ple_dev_params {
    uint32_t valid_rows;
    uint32_t pad_rows;
    uint32_t heads;
    uint32_t index_row;
    uint32_t ple_row_bytes;
    uint32_t table_rows;
};

struct ple_dev_state {
    bool                  ready = false;
    axclrtCpuKernelModule mod = nullptr;
    axclrtCpuKernel       kern = nullptr;
    axclrtStream          stream = nullptr;
    void *                dev_table = nullptr;
    void *                dev_idx = nullptr;
    void *                dev_host_out = nullptr;
    size_t                table_bytes = 0;
    size_t                idx_cap_bytes = 0;
    uint32_t              idx_cap_rows = 0;
    size_t                host_out_cap_bytes = 0;
    uint32_t              table_rows = 0;
    uint32_t              row_bytes = 0;
    uint32_t              heads = 0;
    uint32_t              index_row = 0;
    std::mutex            mu;
};

ple_dev_state & ple_state() {
    static ple_dev_state * ps = new ple_dev_state();
    return *ps;
}

}  // namespace

void ple_dev_shutdown() {
    ple_dev_state & ps = ple_state();
    std::lock_guard<std::mutex> lock(ps.mu);
    if (!ps.ready && !ps.dev_table && !ps.dev_idx && !ps.mod && !ps.stream) {
        return;
    }
    if (state().context_ready && state().context) {
        axclrtSetCurrentContext(state().context);
        if (ps.stream) {
            axclrtSynchronizeStream(ps.stream);
            axclrtDestroyStream(ps.stream);
        }
        if (ps.dev_host_out) {
            axclrtFree(ps.dev_host_out);
        }
        if (ps.dev_idx) {
            axclrtFree(ps.dev_idx);
        }
        if (ps.dev_table) {
            axclrtFree(ps.dev_table);
        }
        if (ps.mod) {
            axclrtCpuKernelUnloadModule(ps.mod);
        }
    }
    ps.ready = false;
    ps.mod = nullptr;
    ps.kern = nullptr;
    ps.stream = nullptr;
    ps.dev_table = nullptr;
    ps.dev_idx = nullptr;
    ps.dev_host_out = nullptr;
    ps.table_bytes = 0;
    ps.idx_cap_bytes = 0;
    ps.idx_cap_rows = 0;
    ps.host_out_cap_bytes = 0;
}

bool ple_dev_init(const char * so_path, size_t table_bytes, uint32_t table_rows,
                  uint32_t row_bytes, uint32_t heads, uint32_t index_row) {
    if (!so_path || !*so_path || !table_bytes || !init()) {
        return false;
    }
    ple_dev_shutdown();
    ple_dev_state & ps = ple_state();
    std::lock_guard<std::mutex> lock(ps.mu);
    ensure_thread_context();

    if (!check("axclrtCpuKernelLoadModule", axclrtCpuKernelLoadModule(so_path, &ps.mod)) || !ps.mod) {
        return false;
    }
    if (!check("axclrtCpuKernelGet", axclrtCpuKernelGet(ps.mod, "qwen4_ple_gather_q8_bf16", &ps.kern)) || !ps.kern) {
        axclrtCpuKernelUnloadModule(ps.mod);
        ps.mod = nullptr;
        return false;
    }
    if (!check("axclrtCreateStream(ple)", axclrtCreateStream(&ps.stream)) || !ps.stream) {
        axclrtCpuKernelUnloadModule(ps.mod);
        ps.mod = nullptr;
        ps.kern = nullptr;
        return false;
    }
    // Uncached CMM: skips Worker AX_SYS_MinvalidateCache on 20.3 GiB input tensor
    if (!check("axclrtMalloc(ple_table)", axclrtMalloc(&ps.dev_table, table_bytes, AXCL_MEM_MALLOC_HUGE_FIRST)) || !ps.dev_table) {
        axclrtDestroyStream(ps.stream);
        axclrtCpuKernelUnloadModule(ps.mod);
        ps.stream = nullptr;
        ps.mod = nullptr;
        ps.kern = nullptr;
        return false;
    }
    constexpr uint32_t IDX_CAP_ROWS = 4096u;  // up to 16 x 256-row pages per single H2D + sync batch
    const size_t idx_bytes = (size_t) IDX_CAP_ROWS * (size_t) heads * sizeof(uint32_t);
    if (!check("axclrtMalloc(ple_idx)", axclrtMalloc(&ps.dev_idx, idx_bytes, AXCL_MEM_MALLOC_HUGE_FIRST)) || !ps.dev_idx) {
        axclrtFree(ps.dev_table);
        axclrtDestroyStream(ps.stream);
        axclrtCpuKernelUnloadModule(ps.mod);
        ps.dev_table = nullptr;
        ps.stream = nullptr;
        ps.mod = nullptr;
        ps.kern = nullptr;
        return false;
    }
    const size_t host_out_bytes = 256u * (size_t) heads * (size_t) index_row * sizeof(uint16_t);
    if (!check("axclrtMallocCached(ple_host_out)", axclrtMallocCached(&ps.dev_host_out, host_out_bytes, AXCL_MEM_MALLOC_HUGE_FIRST)) || !ps.dev_host_out) {
        axclrtFree(ps.dev_idx);
        axclrtFree(ps.dev_table);
        axclrtDestroyStream(ps.stream);
        axclrtCpuKernelUnloadModule(ps.mod);
        ps.dev_idx = nullptr;
        ps.dev_table = nullptr;
        ps.stream = nullptr;
        ps.mod = nullptr;
        ps.kern = nullptr;
        return false;
    }
    ps.table_bytes = table_bytes;
    ps.idx_cap_bytes = idx_bytes;
    ps.idx_cap_rows = IDX_CAP_ROWS;
    ps.host_out_cap_bytes = host_out_bytes;
    ps.table_rows = table_rows;
    ps.row_bytes = row_bytes;
    ps.heads = heads;
    ps.index_row = index_row;
    ps.ready = true;
    return true;
}

bool ple_dev_upload_chunk(size_t offset, const void * host_src, size_t bytes) {
    ple_dev_state & ps = ple_state();
    std::lock_guard<std::mutex> lock(ps.mu);
    if (!ps.ready || !ps.dev_table || !host_src || offset + bytes > ps.table_bytes) {
        return false;
    }
    ensure_thread_context();
    return check("axclrtMemcpy(ple_table H2D)",
                 axclrtMemcpy((uint8_t *) ps.dev_table + offset, host_src, bytes, AXCL_MEMCPY_HOST_TO_DEVICE));
}

bool ple_dev_ready() {
    return ple_state().ready;
}

bool ple_dev_gather_pages(const uint32_t * row_indices, uint32_t total_rows,
                          const ple_page_req * pages, size_t n_pages) {
    if (n_pages == 0) {
        return true;
    }
    ple_dev_state & ps = ple_state();
    std::lock_guard<std::mutex> lock(ps.mu);
    if (!ps.ready || !pages) {
        return false;
    }
    for (size_t i = 0; i < n_pages; ++i) {
        const ple_page_req & req = pages[i];
        if (!req.dst_mem || !req.dst_mem->dev || req.valid_rows > req.pad_rows || req.pad_rows == 0) {
            return false;
        }
        if (req.valid_rows > 0) {
            if (!row_indices || req.idx_row_offset > total_rows || req.valid_rows > total_rows - req.idx_row_offset) {
                return false;
            }
            if (req.valid_rows > ps.idx_cap_rows) {
                return false;
            }
        }
    }
    ensure_thread_context();
    const size_t row_idx_bytes = (size_t) ps.heads * sizeof(uint32_t);
    size_t p_idx = 0;
    while (p_idx < n_pages) {
        // Pack as many consecutive pages as fit into ps.dev_idx (contiguous in row_indices when possible)
        size_t chunk_end = p_idx;
        uint32_t chunk_rows = 0;
        bool contiguous = true;
        uint32_t base_row_off = pages[p_idx].idx_row_offset;
        while (chunk_end < n_pages) {
            const ple_page_req & req = pages[chunk_end];
            if (chunk_rows + req.valid_rows > ps.idx_cap_rows) {
                break;
            }
            if (req.valid_rows > 0) {
                if (chunk_rows == 0) {
                    base_row_off = req.idx_row_offset;
                } else if (req.idx_row_offset != base_row_off + chunk_rows) {
                    contiguous = false;
                }
            }
            chunk_rows += req.valid_rows;
            ++chunk_end;
        }

        if (chunk_rows > 0) {
            if (contiguous) {
                const size_t bytes = (size_t) chunk_rows * row_idx_bytes;
                if (!check("axclrtMemcpyAsync(ple_idx batch H2D)",
                           axclrtMemcpyAsync(ps.dev_idx,
                                             row_indices + (size_t) base_row_off * (size_t) ps.heads,
                                             bytes, AXCL_MEMCPY_HOST_TO_DEVICE, ps.stream))) {
                    return false;
                }
            } else {
                uint32_t dev_row_off = 0;
                for (size_t i = p_idx; i < chunk_end; ++i) {
                    const ple_page_req & req = pages[i];
                    if (req.valid_rows > 0) {
                        const size_t bytes = (size_t) req.valid_rows * row_idx_bytes;
                        if (!check("axclrtMemcpyAsync(ple_idx H2D)",
                                   axclrtMemcpyAsync((uint8_t *) ps.dev_idx + (size_t) dev_row_off * row_idx_bytes,
                                                     row_indices + (size_t) req.idx_row_offset * (size_t) ps.heads,
                                                     bytes, AXCL_MEMCPY_HOST_TO_DEVICE, ps.stream))) {
                            return false;
                        }
                        dev_row_off += req.valid_rows;
                    }
                }
            }
        }

        uint32_t dev_row_off = 0;
        for (size_t i = p_idx; i < chunk_end; ++i) {
            const ple_page_req & req = pages[i];
            const size_t idx_bytes = (size_t) req.valid_rows * row_idx_bytes;
            const uint64_t out_bytes = (uint64_t) req.pad_rows * ps.heads * ps.index_row * sizeof(uint16_t);

            axclrtCpuKernelTensor inputs[2]{};
            inputs[0].devPtr   = ps.dev_table;
            inputs[0].size     = ps.table_bytes;
            inputs[0].dataType = AX_ENGINE_DT_UINT8;
            inputs[0].dimCount = 2;
            inputs[0].dims[0]  = ps.table_rows;
            inputs[0].dims[1]  = ps.row_bytes;

            inputs[1].devPtr   = idx_bytes > 0 ? ((uint8_t *) ps.dev_idx + (size_t) dev_row_off * row_idx_bytes) : ps.dev_idx;
            inputs[1].size     = idx_bytes > 0 ? idx_bytes : sizeof(uint32_t);
            inputs[1].dataType = AX_ENGINE_DT_UINT32;
            inputs[1].dimCount = 2;
            inputs[1].dims[0]  = req.valid_rows;
            inputs[1].dims[1]  = ps.heads;

            axclrtCpuKernelTensor output{};
            output.devPtr   = (uint8_t *) req.dst_mem->dev + req.dst_offset;
            output.size     = out_bytes;
            output.dataType = AX_ENGINE_DT_UINT16;
            output.dimCount = 3;
            output.dims[0]  = req.pad_rows;
            output.dims[1]  = ps.heads;
            output.dims[2]  = ps.index_row;

            ple_dev_params p{ req.valid_rows, req.pad_rows, ps.heads, ps.index_row, ps.row_bytes, ps.table_rows };
            axclrtCpuKernelArgs kargs{};
            kargs.inputCount  = 2;
            kargs.inputs      = inputs;
            kargs.outputCount = 1;
            kargs.outputs     = &output;
            kargs.params      = &p;
            kargs.paramsSize  = sizeof(p);

            if (!check("axclrtLaunchCpuKernelAsync(ple)", axclrtLaunchCpuKernelAsync(ps.kern, &kargs, ps.stream))) {
                return false;
            }
            dev_row_off += req.valid_rows;
        }

        if (!check("axclrtSynchronizeStream(ple)", axclrtSynchronizeStream(ps.stream))) {
            return false;
        }
        p_idx = chunk_end;
    }
    return true;
}

bool ple_dev_gather_page(const uint32_t * row_indices, uint32_t valid_rows, uint32_t pad_rows,
                         const memory & dst_mem, size_t dst_offset) {
    ple_page_req req{};
    req.idx_row_offset = 0;
    req.valid_rows     = valid_rows;
    req.pad_rows       = pad_rows;
    req.dst_mem        = &dst_mem;
    req.dst_offset     = dst_offset;
    return ple_dev_gather_pages(row_indices, valid_rows, &req, 1);
}

bool ple_dev_gather_to_host(const uint32_t * row_indices, uint32_t nrows, void * host_dst) {
    if (nrows == 0) {
        return true;
    }
    ple_dev_state & ps = ple_state();
    std::lock_guard<std::mutex> lock(ps.mu);
    if (!ps.ready || !ps.dev_host_out || !row_indices || !host_dst) {
        return false;
    }
    ensure_thread_context();
    const size_t row_out_bytes = (size_t) ps.heads * (size_t) ps.index_row * sizeof(uint16_t);
    uint32_t done = 0;
    while (done < nrows) {
        const uint32_t chunk = std::min<uint32_t>(256u, nrows - done);
        const size_t idx_bytes = (size_t) chunk * (size_t) ps.heads * sizeof(uint32_t);
        const size_t out_bytes = (size_t) chunk * row_out_bytes;
        if (idx_bytes > ps.idx_cap_bytes || out_bytes > ps.host_out_cap_bytes) {
            return false;
        }
        if (!check("axclrtMemcpyAsync(ple_idx H2D)",
                   axclrtMemcpyAsync(ps.dev_idx, row_indices + (size_t) done * (size_t) ps.heads,
                                     idx_bytes, AXCL_MEMCPY_HOST_TO_DEVICE, ps.stream))) {
            return false;
        }
        axclrtCpuKernelTensor inputs[2]{};
        inputs[0].devPtr   = ps.dev_table;
        inputs[0].size     = ps.table_bytes;
        inputs[0].dataType = AX_ENGINE_DT_UINT8;
        inputs[0].dimCount = 2;
        inputs[0].dims[0]  = ps.table_rows;
        inputs[0].dims[1]  = ps.row_bytes;

        inputs[1].devPtr   = ps.dev_idx;
        inputs[1].size     = idx_bytes;
        inputs[1].dataType = AX_ENGINE_DT_UINT32;
        inputs[1].dimCount = 2;
        inputs[1].dims[0]  = chunk;
        inputs[1].dims[1]  = ps.heads;

        axclrtCpuKernelTensor output{};
        output.devPtr   = ps.dev_host_out;
        output.size     = out_bytes;
        output.dataType = AX_ENGINE_DT_UINT16;
        output.dimCount = 3;
        output.dims[0]  = chunk;
        output.dims[1]  = ps.heads;
        output.dims[2]  = ps.index_row;

        ple_dev_params p{ chunk, chunk, ps.heads, ps.index_row, ps.row_bytes, ps.table_rows };
        axclrtCpuKernelArgs kargs{};
        kargs.inputCount  = 2;
        kargs.inputs      = inputs;
        kargs.outputCount = 1;
        kargs.outputs     = &output;
        kargs.params      = &p;
        kargs.paramsSize  = sizeof(p);

        if (!check("axclrtLaunchCpuKernelAsync(ple_host)", axclrtLaunchCpuKernelAsync(ps.kern, &kargs, ps.stream))) {
            return false;
        }
        if (!check("axclrtMemcpyAsync(ple_host D2H)",
                   axclrtMemcpyAsync((uint8_t *) host_dst + (size_t) done * row_out_bytes,
                                     ps.dev_host_out, out_bytes, AXCL_MEMCPY_DEVICE_TO_HOST, ps.stream))) {
            return false;
        }
        if (!check("axclrtSynchronizeStream(ple_host)", axclrtSynchronizeStream(ps.stream))) {
            return false;
        }
        done += chunk;
    }
    return true;
}

}  // namespace rt
}  // namespace axera
