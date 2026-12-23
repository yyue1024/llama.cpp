// AXCL backend: host + AX8860 PCIe card via AXCL RT.
// Uses demand-paged anonymous mmap shadows + MADV_DONTNEED reclamation so 23 GiB models run cleanly on 8 GiB hosts.
#include "ax_rt.h"

#include <axcl.h>
#include <axcl_rt.h>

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
    std::mutex    mu;
    std::mutex    stream_mu;
};

axcl_state & state() {
    static axcl_state s;
    return s;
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

void release_shadow(const memory & mem, size_t offset, size_t bytes) {
    if (!bytes || !mem.host || !mem.shadow) {
        return;
    }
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

void sync_from_device(const memory & mem, size_t offset, size_t bytes) {
    if (!bytes || !mem.host || !mem.dev) {
        return;
    }
    ensure_thread_context();
    check("axclrtMemcpy(D2H)", axclrtMemcpy((char *) mem.host + offset, (const char *) mem.dev + offset, bytes,
                                            AXCL_MEMCPY_DEVICE_TO_HOST));
}

void copy_d2d(const memory & dst, size_t dst_offset, const memory & src, size_t src_offset, size_t bytes) {
    if (!bytes || !dst.dev || !src.dev) {
        return;
    }
    ensure_thread_context();
    check("axclrtMemcpy(D2D)", axclrtMemcpy((char *) dst.dev + dst_offset, (const char *) src.dev + src_offset, bytes,
                                            AXCL_MEMCPY_DEVICE_TO_DEVICE));
}

void fill(const memory & mem, size_t offset, size_t bytes, int value) {
    if (!bytes || !mem.dev) {
        return;
    }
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
    void * dev_model = nullptr;
    if (!check("axclrtMalloc(model)", axclrtMalloc(&dev_model, bytes, AXCL_MEM_MALLOC_HUGE_FIRST)) || !dev_model) {
        return nullptr;
    }
    if (!check("axclrtMemcpy(model H2D)", axclrtMemcpy(dev_model, model, bytes, AXCL_MEMCPY_HOST_TO_DEVICE))) {
        axclrtFree(dev_model);
        return nullptr;
    }
    auto * k = new axcl_kernel;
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

int run_sync(kernel_handle handle, const io_set & io) {
    auto * k = as_kernel(handle);
    if (!k || !k->binding) {
        return -1;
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

}  // namespace rt
}  // namespace axera
