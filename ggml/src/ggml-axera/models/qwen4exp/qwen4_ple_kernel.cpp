#include "axcl_cpu_kernel.h"

#include <atomic>
#include <cstdint>
#include <cstring>

namespace {

struct qwen4_ple_params {
    uint32_t valid_rows;
    uint32_t pad_rows;
    uint32_t heads;
    uint32_t index_row;
    uint32_t ple_row_bytes;
    uint32_t table_rows;
};

static inline float fp16_to_fp32(uint16_t h) {
#if defined(__aarch64__)
    __fp16 fh;
    std::memcpy(&fh, &h, sizeof(h));
    return (float) fh;
#else
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03ffu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

static inline uint16_t fp32_to_bf16(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t) ((bits >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t) ((bits + rounding_bias) >> 16);
}

static inline void q8_row_to_bf16(const uint8_t * src, uint32_t n, uint16_t * dst) {
    const uint32_t blocks = n >> 5;
    for (uint32_t b = 0; b < blocks; ++b, src += 34, dst += 32) {
        uint16_t h;
        std::memcpy(&h, src, sizeof(h));
        const float d = fp16_to_fp32(h);
        const int8_t * q = (const int8_t *) (src + 2);
        for (uint32_t j = 0; j < 32; ++j) {
            dst[j] = fp32_to_bf16(d * (float) q[j]);
        }
    }
}

struct gather_ctx {
    const uint8_t * table;
    const uint32_t * rows_all;
    uint16_t * out;
    qwen4_ple_params p;
    std::atomic<int32_t> err{0};
};

static void gather_range(void * arg, uint64_t begin, uint64_t end) {
    auto * ctx = (gather_ctx *) arg;
    const uint32_t heads = ctx->p.heads;
    const uint32_t index_row = ctx->p.index_row;
    const uint32_t row_bytes = ctx->p.ple_row_bytes;
    const uint32_t table_rows = ctx->p.table_rows;
    const uint64_t ple_row_elems = (uint64_t) heads * index_row;

    for (uint64_t r = begin; r < end; ++r) {
        if (ctx->err.load(std::memory_order_relaxed) != 0) {
            return;
        }
        const uint32_t * rows = ctx->rows_all + r * heads;
        uint16_t * dst = ctx->out + r * ple_row_elems;
        for (uint32_t h = 0; h < heads; ++h) {
            if (h + 4 < heads) {
                const uint32_t pf_row = rows[h + 4];
                if (pf_row < table_rows) {
                    const uint8_t * pf = ctx->table + (uint64_t) pf_row * row_bytes;
                    __builtin_prefetch(pf, 0, 0);
                    __builtin_prefetch(pf + 64, 0, 0);
                    __builtin_prefetch(pf + 128, 0, 0);
                }
            }
            const uint32_t row = rows[h];
            if (row >= table_rows) {
                ctx->err.store(-3, std::memory_order_relaxed);
                return;
            }
            q8_row_to_bf16(ctx->table + (uint64_t) row * row_bytes, index_row,
                           dst + (uint64_t) h * index_row);
        }
    }
}

static int32_t run_qwen4_ple_gather(const axclCpuKernelArgs * args) {
    if (!args || args->inputCount != 2 || args->outputCount != 1 ||
        !args->inputs || !args->outputs || !args->params ||
        args->paramsSize != sizeof(qwen4_ple_params)) {
        return -1;
    }
    qwen4_ple_params p;
    std::memcpy(&p, args->params, sizeof(p));
    if (p.valid_rows > p.pad_rows || p.heads == 0 || (p.index_row & 31u) != 0 ||
        p.ple_row_bytes < (p.index_row / 32u) * 34u) {
        return -2;
    }
    const uint64_t need_table = (uint64_t) p.table_rows * p.ple_row_bytes;
    const uint64_t need_idx = (uint64_t) p.valid_rows * p.heads * sizeof(uint32_t);
    const uint64_t ple_row_bytes_out = (uint64_t) p.heads * p.index_row * sizeof(uint16_t);
    const uint64_t need_out = (uint64_t) p.pad_rows * ple_row_bytes_out;
    if (args->inputs[0].size < need_table || args->inputs[1].size < need_idx ||
        args->outputs[0].size < need_out) {
        return -4;
    }
    gather_ctx ctx;
    ctx.table = (const uint8_t *) args->inputs[0].data;
    ctx.rows_all = (const uint32_t *) args->inputs[1].data;
    ctx.out = (uint16_t *) args->outputs[0].data;
    ctx.p = p;
    ctx.err.store(0, std::memory_order_relaxed);

    if (p.valid_rows > 0) {
        if (args->services && args->services->parallelFor && p.valid_rows >= 4) {
            args->services->parallelFor(p.valid_rows, 0, gather_range, &ctx);
        } else {
            gather_range(&ctx, 0, p.valid_rows);
        }
    }
    const int32_t err = ctx.err.load(std::memory_order_relaxed);
    if (err != 0) {
        return err;
    }
    if (p.valid_rows < p.pad_rows) {
        const uint64_t off = (uint64_t) p.valid_rows * ple_row_bytes_out;
        const uint64_t rem = (uint64_t) (p.pad_rows - p.valid_rows) * ple_row_bytes_out;
        std::memset((uint8_t *) ctx.out + off, 0, (size_t) rem);
    }
    return 0;
}

static const axclCpuKernelApi kApis[] = {
    {
        sizeof(axclCpuKernelApi),
        AXCL_CPU_KERNEL_ABI_VERSION,
        "qwen4_ple_gather_q8_bf16",
        "1.0.0",
        2,
        1,
        run_qwen4_ple_gather,
    },
};

}  // namespace

AXCL_CPU_KERNEL_API int32_t axclCpuKernelGetApiV1(const axclCpuKernelApi ** apis, uint32_t * count) {
    if (!apis || !count) {
        return -1;
    }
    *apis = kApis;
    *count = (uint32_t) (sizeof(kApis) / sizeof(kApis[0]));
    return 0;
}
