/*
 * Native kernels of wsbuilder.accel, compiled on demand with the system C
 * compiler (see accel.py) and loaded with ctypes. Plain C99 with libm and
 * POSIX threads (the thread pool near the end).
 *
 * Weights stay in their file layout (little-endian): F32, F64, F16, BF16, the
 * ggml blocks Q8_0, Q4_0, Q4_1, Q5_0 and Q5_1 and the K-quants Q2_K, Q3_K,
 * Q4_K, Q5_K and Q6_K. Every weight is first turned into its exact float value
 * (ggml's dequantize_row_* computed with the same float operations, which is
 * also the value wsbuilder's Python decoders produce) and then
 * multiplied by the double input, accumulating in double, so the results stay
 * within rounding of the pure Python backend. Built without -ffast-math and
 * with -ffp-contract=off (no fused multiply-add), so the order and rounding of
 * the additions are fixed: eight independent partial sums per row.
 *
 * With GCC (5 or later) or Clang on x86-64, AVX2 variants of the kernels (compiled with
 * target attributes, so the library still loads on any x86 CPU) keep those
 * eight sums in two 4-wide registers and make exactly the same float and
 * double operations in the same order: no fused multiply-add, so their
 * results are bit-identical to the scalar code. wsb_init picks them when the
 * CPU and the OS support AVX2 and F16C; the caller can ask for the scalar
 * code with simd = WSB_SIMD_NONE.
 *
 * wsb_pool_matmul_q8 is the optional fast mode (see "Fast mode" before the
 * thread pool): int8 activations and integer products, like llama.cpp, so
 * not bit-identical to the kernels above.
 */
#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* The thread pool needs POSIX threads and the GCC/Clang __atomic builtins. */
#if defined(__GNUC__) && !defined(__TINYC__) && (defined(__unix__) || defined(__APPLE__))
#define WSB_POOL 1
#include <pthread.h>
#include <signal.h>
#include <time.h>
#include <unistd.h>
#endif

/* x86-64 only: 32-bit x86 may compute the scalar code with x87 extended
 * precision, which would round differently from the SSE/AVX2 code. GCC
 * before 5 (and compilers that only claim __GNUC__) may not compile AVX2
 * intrinsics in target() functions; they get the scalar code. */
#if defined(__x86_64__) && !defined(__TINYC__) && !defined(__INTEL_COMPILER) \
    && (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 5))
#define WSB_X86_SIMD 1
#include <cpuid.h>
#include <immintrin.h>
/* Never "fma": a fused multiply-add would round differently. */
#define WSB_AVX2 __attribute__((target("avx2,f16c")))
/* Inlined into each caller: its constant block unpacker becomes a direct call
 * that the compiler can inline too. */
#define WSB_FORCE_INLINE __attribute__((always_inline)) inline
/* Everything the function calls is inlined into it (its block decoder too). */
#define WSB_FLATTEN __attribute__((flatten))
#endif

#define WSB_F32 0
#define WSB_F64 1
#define WSB_F16 2
#define WSB_BF16 3
#define WSB_Q8_0 4
#define WSB_Q4_0 5
#define WSB_Q4_1 6
#define WSB_Q5_0 7
#define WSB_Q5_1 8
#define WSB_Q2_K 9
#define WSB_Q3_K 10
#define WSB_Q4_K 11
#define WSB_Q5_K 12
#define WSB_Q6_K 13

#define WSB_SIMD_NONE 0
#define WSB_SIMD_AVX2 1

#define WSB_ABI_VERSION 9

static float f16_table[65536];
static int f16_ready = 0;
static int simd_supported = WSB_SIMD_NONE;

static float half_to_float(uint16_t half)
{
    uint32_t sign = (uint32_t)(half & 0x8000u) << 16;
    uint32_t exponent = (half >> 10) & 0x1fu;
    uint32_t mantissa = half & 0x3ffu;
    uint32_t bits;
    float value;
    if (exponent == 0) {
        /* zero or subnormal: mantissa * 2^-24, exact in float */
        value = (float)mantissa * (1.0f / 16777216.0f);
        return sign ? -value : value;
    }
    if (exponent == 31)
        bits = sign | 0x7f800000u | (mantissa << 13);
    else
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    memcpy(&value, &bits, sizeof value);
    return value;
}

int wsb_abi_version(void)
{
    return WSB_ABI_VERSION;
}

#ifdef WSB_X86_SIMD
static int detect_simd(void)
{
    unsigned int eax, ebx, ecx, edx;
    __builtin_cpu_init();
    /* __builtin_cpu_supports("avx2") also checks that the OS saves the
     * 256-bit registers (XGETBV). */
    if (!__builtin_cpu_supports("avx2"))
        return WSB_SIMD_NONE;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx) || !(ecx & bit_F16C))
        return WSB_SIMD_NONE;
    return WSB_SIMD_AVX2;
}

/*
 * Core types, for the K-quant kernels only (they give the same bits either
 * way; the type just picks the faster code). Big cores run 256-bit
 * operations at full width; small cores (Intel E-cores) split each one in
 * two, so there the 128-bit kernels win. A hybrid CPU (CPUID 7: EDX bit 15)
 * mixes both: the type of each logical CPU (CPUID 0x1A: EAX bits 24-31,
 * 0x20 for a small core) is read the first time a thread runs a K-quant
 * product on it; RDPID (CPUID 7: ECX bit 22) gives the CPU number (Linux
 * keeps it in TSC_AUX). Without RDPID every core gets the big-core kernels.
 * RDPID, unlike RDTSC(P), does not fault when time stamps are disabled.
 */
#define WSB_CORE_BIG 1
#define WSB_CORE_SMALL 2
#define WSB_MAX_CPUS 1024

static int core_default = WSB_CORE_BIG; /* the type of every core, or of the unknown ones */
static int core_hybrid = 0;
static unsigned char core_types[WSB_MAX_CPUS]; /* 0 until known */

static int core_type_here(void)
{
    unsigned int eax, ebx, ecx, edx;
    __cpuid_count(0x1a, 0, eax, ebx, ecx, edx);
    (void)ebx, (void)ecx, (void)edx;
    return (eax >> 24) == 0x20 ? WSB_CORE_SMALL : WSB_CORE_BIG;
}

static void detect_cores(void)
{
    unsigned int eax, ebx, ecx, edx;
    if (__get_cpuid_max(0, NULL) < 0x1a)
        return;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    if ((edx >> 15) & 1) { /* hybrid */
        core_hybrid = (ecx >> 22) & 1;
        return; /* without RDPID: big-core kernels everywhere */
    }
    core_default = core_type_here();
}

static unsigned int current_cpu(void)
{
    uint64_t aux;
    /* rdpid %rax, as bytes for assemblers that do not know it */
    __asm__ __volatile__(".byte 0xf3, 0x0f, 0xc7, 0xf8" : "=a"(aux));
    return (unsigned int)(aux & 0xfff);
}

/* The type of the core the calling thread runs on now (a hint: it may move). */
static int core_type(void)
{
    unsigned int cpu;
    int type;
    if (!core_hybrid)
        return core_default;
    cpu = current_cpu();
    if (cpu >= WSB_MAX_CPUS)
        return core_default;
    type = __atomic_load_n(&core_types[cpu], __ATOMIC_RELAXED);
    if (!type) {
        type = core_type_here();
        if (current_cpu() == cpu)
            __atomic_store_n(&core_types[cpu], (unsigned char)type, __ATOMIC_RELAXED);
    }
    return type;
}
#endif

/* Which K-quant kernels the AVX2 products use: 0 by core type (the
 * default), 1 the big-core ones, 2 the small-core ones. */
static int block_kernels = 0;

/* Sets the K-quant kernel choice (for tests and benchmarks: the results do
 * not change); returns the previous one, or -1 for an unknown mode. */
int wsb_set_block_kernels(int mode)
{
    int previous;
    if (mode < 0 || mode > 2)
        return -1;
#if defined(__GNUC__) && !defined(__TINYC__)
    previous = __atomic_exchange_n(&block_kernels, mode, __ATOMIC_RELAXED);
#else
    previous = block_kernels;
    block_kernels = mode;
#endif
    return previous;
}

/* Fills the half-float table and detects the SIMD level; call once before
 * the kernels (not thread-safe). */
void wsb_init(void)
{
    uint32_t index;
    if (f16_ready)
        return;
    for (index = 0; index < 65536u; index++)
        f16_table[index] = half_to_float((uint16_t)index);
#ifdef WSB_X86_SIMD
    simd_supported = detect_simd();
    if (simd_supported)
        detect_cores();
#endif
    f16_ready = 1;
}

/* The best SIMD level this CPU runs: WSB_SIMD_NONE or WSB_SIMD_AVX2. */
int wsb_simd_level(void)
{
    return simd_supported;
}

static uint16_t read_u16(const unsigned char *bytes)
{
    return (uint16_t)(bytes[0] | (bytes[1] << 8));
}

static double sum8(const double *acc)
{
    return ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
}

static double dot_f32(const float *w, const double *x, int64_t cols)
{
    double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t j = 0;
    int k;
    for (; j + 8 <= cols; j += 8)
        for (k = 0; k < 8; k++)
            acc[k] += (double)w[j + k] * x[j + k];
    for (; j < cols; j++)
        acc[0] += (double)w[j] * x[j];
    return sum8(acc);
}

static double dot_f64(const double *w, const double *x, int64_t cols)
{
    double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t j = 0;
    int k;
    for (; j + 8 <= cols; j += 8)
        for (k = 0; k < 8; k++)
            acc[k] += w[j + k] * x[j + k];
    for (; j < cols; j++)
        acc[0] += w[j] * x[j];
    return sum8(acc);
}

static double dot_f16(const unsigned char *w, const double *x, int64_t cols)
{
    double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t j = 0;
    int k;
    for (; j + 8 <= cols; j += 8)
        for (k = 0; k < 8; k++)
            acc[k] += (double)f16_table[read_u16(w + 2 * (j + k))] * x[j + k];
    for (; j < cols; j++)
        acc[0] += (double)f16_table[read_u16(w + 2 * j)] * x[j];
    return sum8(acc);
}

static float bf16_value(const unsigned char *bytes)
{
    uint32_t bits = (uint32_t)read_u16(bytes) << 16;
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

static double dot_bf16(const unsigned char *w, const double *x, int64_t cols)
{
    double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t j = 0;
    int k;
    for (; j + 8 <= cols; j += 8)
        for (k = 0; k < 8; k++)
            acc[k] += (double)bf16_value(w + 2 * (j + k)) * x[j + k];
    for (; j < cols; j++)
        acc[0] += (double)bf16_value(w + 2 * j) * x[j];
    return sum8(acc);
}

/* Q8_0 block: f16 scale d, then 32 int8 q; the weight is d * q, exact in float
 * (11 + 8 significant bits), as the Python decoder computes it. */
static double dot_q8_0(const unsigned char *w, const double *x, int64_t cols)
{
    double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t block;
    int k;
    for (block = 0; block < cols / 32; block++) {
        const unsigned char *data = w + 34 * block;
        const signed char *quants = (const signed char *)(data + 2);
        const double *xs = x + 32 * block;
        float scale = f16_table[read_u16(data)];
        for (k = 0; k < 32; k++)
            acc[k & 7] += (double)(scale * (float)quants[k]) * xs[k];
    }
    return sum8(acc);
}

/* Q4_0 block: f16 scale d, then 16 bytes; element k is the low nibble of byte
 * k and element k + 16 its high nibble; the weight is (nibble - 8) * d. */
static double dot_q4_0(const unsigned char *w, const double *x, int64_t cols)
{
    double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t block;
    int k;
    for (block = 0; block < cols / 32; block++) {
        const unsigned char *data = w + 18 * block;
        const double *xs = x + 32 * block;
        float scale = f16_table[read_u16(data)];
        for (k = 0; k < 16; k++) {
            int byte = data[2 + k];
            acc[k & 7] += (double)(scale * (float)((byte & 0x0f) - 8)) * xs[k];
            acc[(k + 16) & 7] += (double)(scale * (float)((byte >> 4) - 8)) * xs[k + 16];
        }
    }
    return sum8(acc);
}

/* The other block types: decode one block into floats exactly like ggml
 * (dequantize_row_*), then accumulate like the kernels above. */

static void block_q4_1(const unsigned char *data, float *w)
{
    float d = f16_table[read_u16(data)];
    float m = f16_table[read_u16(data + 2)];
    int k;
    for (k = 0; k < 16; k++) {
        w[k] = (float)(data[4 + k] & 0x0f) * d + m;
        w[k + 16] = (float)(data[4 + k] >> 4) * d + m;
    }
}

static uint32_t read_u32(const unsigned char *bytes)
{
    return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) | ((uint32_t)bytes[2] << 16)
        | ((uint32_t)bytes[3] << 24);
}

static void block_q5_0(const unsigned char *data, float *w)
{
    float d = f16_table[read_u16(data)];
    uint32_t qh = read_u32(data + 2);
    int k;
    for (k = 0; k < 16; k++) {
        int x0 = ((data[6 + k] & 0x0f) | (((qh >> k) << 4) & 0x10)) - 16;
        int x1 = ((data[6 + k] >> 4) | ((qh >> (k + 12)) & 0x10)) - 16;
        w[k] = (float)x0 * d;
        w[k + 16] = (float)x1 * d;
    }
}

static void block_q5_1(const unsigned char *data, float *w)
{
    float d = f16_table[read_u16(data)];
    float m = f16_table[read_u16(data + 2)];
    uint32_t qh = read_u32(data + 4);
    int k;
    for (k = 0; k < 16; k++) {
        int x0 = (data[8 + k] & 0x0f) | (((qh >> k) << 4) & 0x10);
        int x1 = (data[8 + k] >> 4) | ((qh >> (k + 12)) & 0x10);
        w[k] = (float)x0 * d + m;
        w[k + 16] = (float)x1 * d + m;
    }
}

static void block_q2_k(const unsigned char *data, float *w)
{
    const unsigned char *scales = data;
    const unsigned char *q = data + 16;
    float d = f16_table[read_u16(data + 80)];
    float dmin = f16_table[read_u16(data + 82)];
    int n, j, l, is = 0;
    for (n = 0; n < 2; n++) {
        int shift = 0;
        for (j = 0; j < 4; j++) {
            int sc = scales[is++];
            float dl = d * (float)(sc & 0x0f), ml = dmin * (float)(sc >> 4);
            for (l = 0; l < 16; l++)
                *w++ = dl * (float)((q[l] >> shift) & 3) - ml;
            sc = scales[is++];
            dl = d * (float)(sc & 0x0f);
            ml = dmin * (float)(sc >> 4);
            for (l = 0; l < 16; l++)
                *w++ = dl * (float)((q[l + 16] >> shift) & 3) - ml;
            shift += 2;
        }
        q += 32;
    }
}

static void block_q3_k(const unsigned char *data, float *w)
{
    const unsigned char *hm = data;
    const unsigned char *q = data + 32;
    const unsigned char *packed = data + 96;
    float d = f16_table[read_u16(data + 108)];
    int scales[16];
    int n, j, l, k, is = 0;
    unsigned int bit = 1;
    for (k = 0; k < 4; k++) {
        scales[k] = ((packed[k] & 0x0f) | (((packed[8 + k] >> 0) & 3) << 4)) - 32;
        scales[4 + k] = ((packed[4 + k] & 0x0f) | (((packed[8 + k] >> 2) & 3) << 4)) - 32;
        scales[8 + k] = ((packed[k] >> 4) | (((packed[8 + k] >> 4) & 3) << 4)) - 32;
        scales[12 + k] = ((packed[4 + k] >> 4) | (((packed[8 + k] >> 6) & 3) << 4)) - 32;
    }
    for (n = 0; n < 2; n++) {
        int shift = 0;
        for (j = 0; j < 4; j++) {
            float dl = d * (float)scales[is++];
            for (l = 0; l < 16; l++)
                *w++ = dl * (float)(((q[l] >> shift) & 3) - ((hm[l] & bit) ? 0 : 4));
            dl = d * (float)scales[is++];
            for (l = 0; l < 16; l++)
                *w++ = dl * (float)(((q[l + 16] >> shift) & 3) - ((hm[l + 16] & bit) ? 0 : 4));
            shift += 2;
            bit <<= 1;
        }
        q += 32;
    }
}

/* ggml get_scale_min_k4: the 6-bit scale and min of group j of a Q4_K/Q5_K block. */
static void scale_min_k4(int j, const unsigned char *q, int *scale, int *min)
{
    if (j < 4) {
        *scale = q[j] & 63;
        *min = q[j + 4] & 63;
    } else {
        *scale = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        *min = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static void block_q4_k(const unsigned char *data, float *w)
{
    float d = f16_table[read_u16(data)];
    float dmin = f16_table[read_u16(data + 2)];
    const unsigned char *packed = data + 4;
    const unsigned char *q = data + 16;
    int chunk, l, sc, m;
    for (chunk = 0; chunk < 4; chunk++) {
        float d1, m1, d2, m2;
        scale_min_k4(2 * chunk, packed, &sc, &m);
        d1 = d * (float)sc;
        m1 = dmin * (float)m;
        scale_min_k4(2 * chunk + 1, packed, &sc, &m);
        d2 = d * (float)sc;
        m2 = dmin * (float)m;
        for (l = 0; l < 32; l++)
            *w++ = d1 * (float)(q[l] & 0x0f) - m1;
        for (l = 0; l < 32; l++)
            *w++ = d2 * (float)(q[l] >> 4) - m2;
        q += 32;
    }
}

static void block_q5_k(const unsigned char *data, float *w)
{
    float d = f16_table[read_u16(data)];
    float dmin = f16_table[read_u16(data + 2)];
    const unsigned char *packed = data + 4;
    const unsigned char *qh = data + 16;
    const unsigned char *q = data + 48;
    unsigned int u1 = 1, u2 = 2;
    int chunk, l, sc, m;
    for (chunk = 0; chunk < 4; chunk++) {
        float d1, m1, d2, m2;
        scale_min_k4(2 * chunk, packed, &sc, &m);
        d1 = d * (float)sc;
        m1 = dmin * (float)m;
        scale_min_k4(2 * chunk + 1, packed, &sc, &m);
        d2 = d * (float)sc;
        m2 = dmin * (float)m;
        for (l = 0; l < 32; l++)
            *w++ = d1 * (float)((q[l] & 0x0f) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (l = 0; l < 32; l++)
            *w++ = d2 * (float)((q[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        q += 32;
        u1 <<= 2;
        u2 <<= 2;
    }
}

static void block_q6_k(const unsigned char *data, float *w)
{
    const unsigned char *ql = data;
    const unsigned char *qh = data + 128;
    const signed char *sc = (const signed char *)(data + 192);
    float d = f16_table[read_u16(data + 208)];
    float ds[16];
    int n, l, k;
    /* ggml computes d * sc * q as (d * sc) * q: the group scales are exact. */
    for (k = 0; k < 16; k++)
        ds[k] = d * (float)sc[k];
    for (n = 0; n < 2; n++) {
        const float *s = ds + 8 * n;
        for (l = 0; l < 32; l++) {
            int is = l / 16;
            int q1 = ((ql[l] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int q2 = ((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            w[l] = s[is] * (float)q1;
            w[l + 32] = s[is + 2] * (float)q2;
            w[l + 64] = s[is + 4] * (float)q3;
            w[l + 96] = s[is + 6] * (float)q4;
        }
        w += 128;
        ql += 64;
        qh += 32;
    }
}

typedef void (*block_decoder)(const unsigned char *, float *);

static double dot_blocks(const unsigned char *w, const double *x, int64_t cols, int64_t size,
                         int64_t bytes, block_decoder decode)
{
    double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float values[256];
    int64_t block, k;
    for (block = 0; block < cols / size; block++) {
        const double *xs = x + size * block;
        decode(w + bytes * block, values);
        for (k = 0; k < size; k++)
            acc[k & 7] += (double)values[k] * xs[k];
    }
    return sum8(acc);
}

/* Values and bytes per block of the block types (0 for the plain types). */
static int64_t block_size(int dtype)
{
    switch (dtype) {
    case WSB_Q8_0: case WSB_Q4_0: case WSB_Q4_1: case WSB_Q5_0: case WSB_Q5_1: return 32;
    case WSB_Q2_K: case WSB_Q3_K: case WSB_Q4_K: case WSB_Q5_K: case WSB_Q6_K: return 256;
    default: return 0;
    }
}

static int64_t block_bytes(int dtype)
{
    switch (dtype) {
    case WSB_Q8_0: return 34;
    case WSB_Q4_0: return 18;
    case WSB_Q4_1: return 20;
    case WSB_Q5_0: return 22;
    case WSB_Q5_1: return 24;
    case WSB_Q2_K: return 84;
    case WSB_Q3_K: return 110;
    case WSB_Q4_K: return 144;
    case WSB_Q5_K: return 176;
    case WSB_Q6_K: return 210;
    default: return 0;
    }
}

static int64_t row_bytes(int dtype, int64_t cols)
{
    switch (dtype) {
    case WSB_F32: return 4 * cols;
    case WSB_F64: return 8 * cols;
    case WSB_F16:
    case WSB_BF16: return 2 * cols;
    default:
        if (block_size(dtype) == 0)
            return -1;
        return block_bytes(dtype) * (cols / block_size(dtype));
    }
}

#ifdef WSB_X86_SIMD
/*
 * AVX2 kernels. Lane k of lo (k < 4) and hi (k >= 4) is acc[k] of the scalar
 * kernels: the same products (float operations in single precision, then
 * widened) are added to the same partial sums in the same order.
 */

/* acc[0..7] += (double)w[0..7] * x[0..7] */
WSB_AVX2 static inline void acc8(__m256d *lo, __m256d *hi, __m256 w, const double *x)
{
    *lo = _mm256_add_pd(*lo, _mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(w)),
                                           _mm256_loadu_pd(x)));
    *hi = _mm256_add_pd(*hi, _mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(w, 1)),
                                           _mm256_loadu_pd(x + 4)));
}

WSB_AVX2 static inline void store8(double *acc, __m256d lo, __m256d hi)
{
    _mm256_storeu_pd(acc, lo);
    _mm256_storeu_pd(acc + 4, hi);
}

/* Eight values that fit in 32 bits (int8, uint8 or uint16 lanes) as int32. */
WSB_AVX2 static inline __m256i load_u8x8(const unsigned char *bytes)
{
    return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)bytes));
}

WSB_AVX2 static double dot_f32_avx2(const float *w, const double *x, int64_t cols)
{
    __m256d lo = _mm256_setzero_pd(), hi = _mm256_setzero_pd();
    double acc[8];
    int64_t j = 0;
    for (; j + 8 <= cols; j += 8)
        acc8(&lo, &hi, _mm256_loadu_ps(w + j), x + j);
    store8(acc, lo, hi);
    for (; j < cols; j++)
        acc[0] += (double)w[j] * x[j];
    return sum8(acc);
}

WSB_AVX2 static double dot_f64_avx2(const double *w, const double *x, int64_t cols)
{
    __m256d lo = _mm256_setzero_pd(), hi = _mm256_setzero_pd();
    double acc[8];
    int64_t j = 0;
    for (; j + 8 <= cols; j += 8) {
        lo = _mm256_add_pd(lo, _mm256_mul_pd(_mm256_loadu_pd(w + j), _mm256_loadu_pd(x + j)));
        hi = _mm256_add_pd(hi, _mm256_mul_pd(_mm256_loadu_pd(w + j + 4),
                                             _mm256_loadu_pd(x + j + 4)));
    }
    store8(acc, lo, hi);
    for (; j < cols; j++)
        acc[0] += w[j] * x[j];
    return sum8(acc);
}

/* Half to single precision is exact: the same values as f16_table. */
WSB_AVX2 static inline __m256 load_f16x8(const unsigned char *bytes)
{
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)bytes));
}

WSB_AVX2 static inline __m256 load_bf16x8(const unsigned char *bytes)
{
    __m256i bits = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)bytes));
    return _mm256_castsi256_ps(_mm256_slli_epi32(bits, 16));
}

WSB_AVX2 static double dot_f16_avx2(const unsigned char *w, const double *x, int64_t cols)
{
    __m256d lo = _mm256_setzero_pd(), hi = _mm256_setzero_pd();
    double acc[8];
    int64_t j = 0;
    for (; j + 8 <= cols; j += 8)
        acc8(&lo, &hi, load_f16x8(w + 2 * j), x + j);
    store8(acc, lo, hi);
    for (; j < cols; j++)
        acc[0] += (double)f16_table[read_u16(w + 2 * j)] * x[j];
    return sum8(acc);
}

WSB_AVX2 static double dot_bf16_avx2(const unsigned char *w, const double *x, int64_t cols)
{
    __m256d lo = _mm256_setzero_pd(), hi = _mm256_setzero_pd();
    double acc[8];
    int64_t j = 0;
    for (; j + 8 <= cols; j += 8)
        acc8(&lo, &hi, load_bf16x8(w + 2 * j), x + j);
    store8(acc, lo, hi);
    for (; j < cols; j++)
        acc[0] += (double)bf16_value(w + 2 * j) * x[j];
    return sum8(acc);
}

/* scale * (float)q for eight int8 quants (exact, as in dot_q8_0). */
WSB_AVX2 static inline __m256 q8x8(const unsigned char *quants, __m256 scale)
{
    __m256i q = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)quants));
    return _mm256_mul_ps(_mm256_cvtepi32_ps(q), scale);
}

WSB_AVX2 static double dot_q8_0_avx2(const unsigned char *w, const double *x, int64_t cols)
{
    __m256d lo = _mm256_setzero_pd(), hi = _mm256_setzero_pd();
    double acc[8];
    int64_t block;
    int k;
    for (block = 0; block < cols / 32; block++) {
        const unsigned char *data = w + 34 * block;
        const double *xs = x + 32 * block;
        __m256 scale = _mm256_set1_ps(f16_table[read_u16(data)]);
        for (k = 0; k < 32; k += 8)
            acc8(&lo, &hi, q8x8(data + 2 + k, scale), xs + k);
    }
    store8(acc, lo, hi);
    return sum8(acc);
}

/* The 32 weights of a Q4_0 block as four groups of eight: elements 0..7,
 * 16..23, 8..15 and 24..31 (nibble - 8, times the scale). */
WSB_AVX2 static inline void q4_0x32(const unsigned char *data, __m256 *out)
{
    __m256 scale = _mm256_set1_ps(f16_table[read_u16(data)]);
    __m128i bytes = _mm_loadu_si128((const __m128i *)(data + 2));
    __m128i mask = _mm_set1_epi8(0x0f);
    __m128i low = _mm_and_si128(bytes, mask);
    __m128i high = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
    __m256i eight = _mm256_set1_epi32(8);
    __m128i parts[4];
    int k;
    parts[0] = low;
    parts[1] = high;
    parts[2] = _mm_srli_si128(low, 8);
    parts[3] = _mm_srli_si128(high, 8);
    for (k = 0; k < 4; k++) {
        __m256i q = _mm256_sub_epi32(_mm256_cvtepu8_epi32(parts[k]), eight);
        out[k] = _mm256_mul_ps(_mm256_cvtepi32_ps(q), scale);
    }
}

/* dot_q4_0's order: partial sum k gets element k, k + 16, k + 8, k + 24. */
WSB_AVX2 static double dot_q4_0_avx2(const unsigned char *w, const double *x, int64_t cols)
{
    __m256d lo = _mm256_setzero_pd(), hi = _mm256_setzero_pd();
    double acc[8];
    int64_t block;
    for (block = 0; block < cols / 32; block++) {
        const double *xs = x + 32 * block;
        __m256 v[4];
        q4_0x32(w + 18 * block, v);
        acc8(&lo, &hi, v[0], xs);
        acc8(&lo, &hi, v[1], xs + 16);
        acc8(&lo, &hi, v[2], xs + 8);
        acc8(&lo, &hi, v[3], xs + 24);
    }
    store8(acc, lo, hi);
    return sum8(acc);
}

/* block_q4_k with the same float operations, eight values at a time. */
WSB_AVX2 static void block_q4_k_avx2(const unsigned char *data, float *w)
{
    float d = f16_table[read_u16(data)];
    float dmin = f16_table[read_u16(data + 2)];
    const unsigned char *packed = data + 4;
    const unsigned char *q = data + 16;
    __m256i mask = _mm256_set1_epi32(0x0f);
    int chunk, l, sc, m;
    for (chunk = 0; chunk < 4; chunk++) {
        __m256 d1, m1, d2, m2;
        scale_min_k4(2 * chunk, packed, &sc, &m);
        d1 = _mm256_set1_ps(d * (float)sc);
        m1 = _mm256_set1_ps(dmin * (float)m);
        scale_min_k4(2 * chunk + 1, packed, &sc, &m);
        d2 = _mm256_set1_ps(d * (float)sc);
        m2 = _mm256_set1_ps(dmin * (float)m);
        for (l = 0; l < 32; l += 8) {
            __m256i bytes = load_u8x8(q + l);
            __m256 low = _mm256_cvtepi32_ps(_mm256_and_si256(bytes, mask));
            __m256 high = _mm256_cvtepi32_ps(_mm256_srli_epi32(bytes, 4));
            _mm256_storeu_ps(w + l, _mm256_sub_ps(_mm256_mul_ps(d1, low), m1));
            _mm256_storeu_ps(w + 32 + l, _mm256_sub_ps(_mm256_mul_ps(d2, high), m2));
        }
        w += 64;
        q += 32;
    }
}

/* block_q6_k with the same float operations, eight values at a time. */
WSB_AVX2 static void block_q6_k_avx2(const unsigned char *data, float *w)
{
    const unsigned char *ql = data;
    const unsigned char *qh = data + 128;
    const signed char *sc = (const signed char *)(data + 192);
    float d = f16_table[read_u16(data + 208)];
    float ds[16];
    __m256i low4 = _mm256_set1_epi32(0x0f), low2 = _mm256_set1_epi32(3);
    __m256i bias = _mm256_set1_epi32(32);
    int n, l, k;
    for (k = 0; k < 16; k++)
        ds[k] = d * (float)sc[k];
    for (n = 0; n < 2; n++) {
        const float *s = ds + 8 * n;
        for (l = 0; l < 32; l += 8) {
            int is = l / 16;
            __m256i a = load_u8x8(ql + l), b = load_u8x8(ql + l + 32), h = load_u8x8(qh + l);
            __m256i q1 = _mm256_or_si256(_mm256_and_si256(a, low4),
                                         _mm256_slli_epi32(_mm256_and_si256(h, low2), 4));
            __m256i q2 = _mm256_or_si256(
                _mm256_and_si256(b, low4),
                _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 2), low2), 4));
            __m256i q3 = _mm256_or_si256(
                _mm256_srli_epi32(a, 4),
                _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 4), low2), 4));
            __m256i q4 = _mm256_or_si256(_mm256_srli_epi32(b, 4),
                                         _mm256_slli_epi32(_mm256_srli_epi32(h, 6), 4));
            _mm256_storeu_ps(w + l, _mm256_mul_ps(_mm256_set1_ps(s[is]),
                                                  _mm256_cvtepi32_ps(_mm256_sub_epi32(q1, bias))));
            _mm256_storeu_ps(w + l + 32,
                             _mm256_mul_ps(_mm256_set1_ps(s[is + 2]),
                                           _mm256_cvtepi32_ps(_mm256_sub_epi32(q2, bias))));
            _mm256_storeu_ps(w + l + 64,
                             _mm256_mul_ps(_mm256_set1_ps(s[is + 4]),
                                           _mm256_cvtepi32_ps(_mm256_sub_epi32(q3, bias))));
            _mm256_storeu_ps(w + l + 96,
                             _mm256_mul_ps(_mm256_set1_ps(s[is + 6]),
                                           _mm256_cvtepi32_ps(_mm256_sub_epi32(q4, bias))));
        }
        w += 128;
        ql += 64;
        qh += 32;
    }
}

/* block_q4_1 with the same float operations, eight values at a time. */
WSB_AVX2 static void block_q4_1_avx2(const unsigned char *data, float *w)
{
    __m256 d = _mm256_set1_ps(f16_table[read_u16(data)]);
    __m256 m = _mm256_set1_ps(f16_table[read_u16(data + 2)]);
    __m256i mask = _mm256_set1_epi32(0x0f);
    int k;
    for (k = 0; k < 16; k += 8) {
        __m256i bytes = load_u8x8(data + 4 + k);
        __m256 low = _mm256_cvtepi32_ps(_mm256_and_si256(bytes, mask));
        __m256 high = _mm256_cvtepi32_ps(_mm256_srli_epi32(bytes, 4));
        _mm256_storeu_ps(w + k, _mm256_add_ps(_mm256_mul_ps(low, d), m));
        _mm256_storeu_ps(w + k + 16, _mm256_add_ps(_mm256_mul_ps(high, d), m));
    }
}

/* The fifth bits of Q5_0/Q5_1 elements k..k+7 (shifts = k..k+7) as 0 or 16. */
WSB_AVX2 static inline __m256i fifth_bits(__m256i qh, __m256i shifts)
{
    return _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(qh, shifts),
                                              _mm256_set1_epi32(1)), 4);
}

/* block_q5_0 (offset 16, no min) and block_q5_1, eight values at a time. */
WSB_AVX2 static inline void block_q5_avx2(const unsigned char *quants, uint32_t qh_bits,
                                          __m256 d, __m256 m, int with_min, float *w)
{
    __m256i qh = _mm256_set1_epi32((int)qh_bits);
    __m256i mask = _mm256_set1_epi32(0x0f), sixteen = _mm256_set1_epi32(16);
    __m256i shifts = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    int k;
    for (k = 0; k < 16; k += 8) {
        __m256i bytes = load_u8x8(quants + k);
        __m256i x0 = _mm256_or_si256(_mm256_and_si256(bytes, mask), fifth_bits(qh, shifts));
        __m256i x1 = _mm256_or_si256(_mm256_srli_epi32(bytes, 4),
                                     fifth_bits(qh, _mm256_add_epi32(shifts, sixteen)));
        __m256 v0, v1;
        if (with_min) {
            v0 = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(x0), d), m);
            v1 = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(x1), d), m);
        } else {
            v0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(x0, sixteen)), d);
            v1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(x1, sixteen)), d);
        }
        _mm256_storeu_ps(w + k, v0);
        _mm256_storeu_ps(w + k + 16, v1);
        shifts = _mm256_add_epi32(shifts, _mm256_set1_epi32(8));
    }
}

WSB_AVX2 static void block_q5_0_avx2(const unsigned char *data, float *w)
{
    __m256 d = _mm256_set1_ps(f16_table[read_u16(data)]);
    block_q5_avx2(data + 6, read_u32(data + 2), d, d, 0, w);
}

WSB_AVX2 static void block_q5_1_avx2(const unsigned char *data, float *w)
{
    __m256 d = _mm256_set1_ps(f16_table[read_u16(data)]);
    __m256 m = _mm256_set1_ps(f16_table[read_u16(data + 2)]);
    block_q5_avx2(data + 8, read_u32(data + 4), d, m, 1, w);
}

/* dl * (float)((q >> shift) & 3) - ml for 16 bytes q (block_q2_k). */
WSB_AVX2 static inline void q2_k16(const unsigned char *q, __m128i shift, float dl, float ml,
                                   float *w)
{
    __m256 dv = _mm256_set1_ps(dl), mv = _mm256_set1_ps(ml);
    __m256i three = _mm256_set1_epi32(3);
    int l;
    for (l = 0; l < 16; l += 8) {
        __m256i x = _mm256_and_si256(_mm256_srl_epi32(load_u8x8(q + l), shift), three);
        _mm256_storeu_ps(w + l, _mm256_sub_ps(_mm256_mul_ps(dv, _mm256_cvtepi32_ps(x)), mv));
    }
}

/* block_q2_k with the same float operations, eight values at a time. */
WSB_AVX2 static void block_q2_k_avx2(const unsigned char *data, float *w)
{
    const unsigned char *scales = data;
    const unsigned char *q = data + 16;
    float d = f16_table[read_u16(data + 80)];
    float dmin = f16_table[read_u16(data + 82)];
    int n, j, is = 0;
    for (n = 0; n < 2; n++) {
        for (j = 0; j < 4; j++) {
            __m128i shift = _mm_cvtsi32_si128(2 * j);
            int sc = scales[is++];
            q2_k16(q, shift, d * (float)(sc & 0x0f), dmin * (float)(sc >> 4), w);
            sc = scales[is++];
            q2_k16(q + 16, shift, d * (float)(sc & 0x0f), dmin * (float)(sc >> 4), w + 16);
            w += 32;
        }
        q += 32;
    }
}

/* dl * (float)(((q >> shift) & 3) - (hm & bit ? 0 : 4)) for 16 bytes (block_q3_k). */
WSB_AVX2 static inline void q3_k16(const unsigned char *q, const unsigned char *hm,
                                   __m128i shift, __m256i bit, float dl, float *w)
{
    __m256 dv = _mm256_set1_ps(dl);
    __m256i three = _mm256_set1_epi32(3), four = _mm256_set1_epi32(4);
    int l;
    for (l = 0; l < 16; l += 8) {
        __m256i x = _mm256_and_si256(_mm256_srl_epi32(load_u8x8(q + l), shift), three);
        __m256i clear = _mm256_cmpeq_epi32(_mm256_and_si256(load_u8x8(hm + l), bit),
                                           _mm256_setzero_si256());
        x = _mm256_sub_epi32(x, _mm256_and_si256(clear, four));
        _mm256_storeu_ps(w + l, _mm256_mul_ps(dv, _mm256_cvtepi32_ps(x)));
    }
}

/* block_q3_k with the same float operations, eight values at a time. */
WSB_AVX2 static void block_q3_k_avx2(const unsigned char *data, float *w)
{
    const unsigned char *hm = data;
    const unsigned char *q = data + 32;
    const unsigned char *packed = data + 96;
    float d = f16_table[read_u16(data + 108)];
    int scales[16];
    int n, j, k, is = 0, bit = 1;
    for (k = 0; k < 4; k++) {
        scales[k] = ((packed[k] & 0x0f) | (((packed[8 + k] >> 0) & 3) << 4)) - 32;
        scales[4 + k] = ((packed[4 + k] & 0x0f) | (((packed[8 + k] >> 2) & 3) << 4)) - 32;
        scales[8 + k] = ((packed[k] >> 4) | (((packed[8 + k] >> 4) & 3) << 4)) - 32;
        scales[12 + k] = ((packed[4 + k] >> 4) | (((packed[8 + k] >> 6) & 3) << 4)) - 32;
    }
    for (n = 0; n < 2; n++) {
        for (j = 0; j < 4; j++) {
            __m128i shift = _mm_cvtsi32_si128(2 * j);
            __m256i bits = _mm256_set1_epi32(bit);
            q3_k16(q, hm, shift, bits, d * (float)scales[is++], w);
            q3_k16(q + 16, hm + 16, shift, bits, d * (float)scales[is++], w + 16);
            w += 32;
            bit <<= 1;
        }
        q += 32;
    }
}

/* block_q5_k with the same float operations, eight values at a time. */
WSB_AVX2 static void block_q5_k_avx2(const unsigned char *data, float *w)
{
    float d = f16_table[read_u16(data)];
    float dmin = f16_table[read_u16(data + 2)];
    const unsigned char *packed = data + 4;
    const unsigned char *qh = data + 16;
    const unsigned char *q = data + 48;
    __m256i mask = _mm256_set1_epi32(0x0f), one = _mm256_set1_epi32(1);
    int chunk, l, sc, m;
    for (chunk = 0; chunk < 4; chunk++) {
        __m128i shift1 = _mm_cvtsi32_si128(2 * chunk), shift2 = _mm_cvtsi32_si128(2 * chunk + 1);
        __m256 d1, m1, d2, m2;
        scale_min_k4(2 * chunk, packed, &sc, &m);
        d1 = _mm256_set1_ps(d * (float)sc);
        m1 = _mm256_set1_ps(dmin * (float)m);
        scale_min_k4(2 * chunk + 1, packed, &sc, &m);
        d2 = _mm256_set1_ps(d * (float)sc);
        m2 = _mm256_set1_ps(dmin * (float)m);
        for (l = 0; l < 32; l += 8) {
            __m256i bytes = load_u8x8(q + l), high = load_u8x8(qh + l);
            __m256i h1 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srl_epi32(high, shift1), one), 4);
            __m256i h2 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srl_epi32(high, shift2), one), 4);
            __m256 x1 = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_and_si256(bytes, mask), h1));
            __m256 x2 = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_srli_epi32(bytes, 4), h2));
            _mm256_storeu_ps(w + l, _mm256_sub_ps(_mm256_mul_ps(d1, x1), m1));
            _mm256_storeu_ps(w + 32 + l, _mm256_sub_ps(_mm256_mul_ps(d2, x2), m2));
        }
        w += 64;
        q += 32;
    }
}

/* acc8 of eight floats in memory: each half is converted straight from
 * memory, with no lane extraction (cheaper than acc8 on big cores). */
WSB_AVX2 static inline void acc8_floats(__m256d *lo, __m256d *hi, const float *w,
                                        const double *x)
{
    *lo = _mm256_add_pd(*lo, _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(w)), _mm256_loadu_pd(x)));
    *hi = _mm256_add_pd(*hi, _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(w + 4)),
                                           _mm256_loadu_pd(x + 4)));
}

/* dot_blocks: the decoded block (any decoder) accumulated eight at a time. */
WSB_AVX2 static double dot_blocks_avx2(const unsigned char *w, const double *x, int64_t cols,
                                       int64_t size, int64_t bytes, block_decoder decode)
{
    __m256d lo = _mm256_setzero_pd(), hi = _mm256_setzero_pd();
    double acc[8];
    float values[256];
    int64_t block, k;
    for (block = 0; block < cols / size; block++) {
        const double *xs = x + size * block;
        decode(w + bytes * block, values);
        for (k = 0; k < size; k += 8)
            acc8_floats(&lo, &hi, values + k, xs + k);
    }
    store8(acc, lo, hi);
    return sum8(acc);
}

/*
 * K-quant kernels for big cores: dot_blocks with a direct call to the
 * decoder, inlined into the kernel (WSB_FLATTEN) except for Q6_K, where
 * inlining it measured slower.
 */
#define WSB_WIDE_KERNEL(name, attributes, decode, bytes)                                  \
    WSB_AVX2 attributes static double name(const unsigned char *w, const double *x,       \
                                           int64_t cols)                                  \
    {                                                                                     \
        __m256d lo = _mm256_setzero_pd(), hi = _mm256_setzero_pd();                       \
        double acc[8];                                                                    \
        float values[256];                                                                \
        int64_t block, k;                                                                 \
        for (block = 0; block < cols / 256; block++) {                                    \
            decode(w + (bytes) * block, values);                                          \
            for (k = 0; k < 256; k += 8)                                                  \
                acc8_floats(&lo, &hi, values + k, x + 256 * block + k);                   \
        }                                                                                 \
        store8(acc, lo, hi);                                                              \
        return sum8(acc);                                                                 \
    }

WSB_WIDE_KERNEL(dot_q2_k_wide, WSB_FLATTEN, block_q2_k_avx2, 84)
WSB_WIDE_KERNEL(dot_q3_k_wide, WSB_FLATTEN, block_q3_k_avx2, 110)
WSB_WIDE_KERNEL(dot_q4_k_wide, WSB_FLATTEN, block_q4_k_avx2, 144)
WSB_WIDE_KERNEL(dot_q5_k_wide, WSB_FLATTEN, block_q5_k_avx2, 176)
WSB_WIDE_KERNEL(dot_q6_k_wide, , block_q6_k_avx2, 210)

/*
 * K-quant kernels for small cores, 128 bits at a time: each block is
 * unpacked into its integer quants (int8, in value order) and the float
 * scale d and min m of each group of 16 or 32 values (computed like the
 * decoders), then every four values are converted, scaled (d * (float)q,
 * then - m when the type has mins) and widened in registers: the decoders'
 * float operations, with no float buffer and no lane extraction.
 */
typedef struct {
    signed char q[256];
    float d[16], m[16];
} kq_block;

typedef void (*kq_unpacker)(const unsigned char *, kq_block *);

/* (double)(d * (float)q[0..3] (- m)) */
WSB_AVX2 static inline __m256d kq_values4(const signed char *q, __m128 d, __m128 m,
                                          int with_min)
{
    int32_t bits;
    __m128 v;
    memcpy(&bits, q, sizeof bits);
    v = _mm_mul_ps(d, _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(bits))));
    if (with_min)
        v = _mm_sub_ps(v, m);
    return _mm256_cvtps_pd(v);
}

WSB_AVX2 static WSB_FORCE_INLINE double dot_kq_narrow(const unsigned char *w, const double *x,
                                                     int64_t cols, int64_t bytes,
                                                     kq_unpacker unpack, int group, int with_min)
{
    __m256d lo = _mm256_setzero_pd(), hi = _mm256_setzero_pd();
    double acc[8];
    kq_block b;
    int64_t block;
    int g, l;
    for (block = 0; block < cols / 256; block++) {
        const double *xs = x + 256 * block;
        unpack(w + bytes * block, &b);
        for (g = 0; g < 256 / group; g++) {
            __m128 d = _mm_set1_ps(b.d[g]);
            __m128 m = with_min ? _mm_set1_ps(b.m[g]) : _mm_setzero_ps();
            const signed char *q = b.q + group * g;
            for (l = 0; l < group; l += 8, xs += 8) {
                lo = _mm256_add_pd(lo, _mm256_mul_pd(kq_values4(q + l, d, m, with_min),
                                                     _mm256_loadu_pd(xs)));
                hi = _mm256_add_pd(hi, _mm256_mul_pd(kq_values4(q + l + 4, d, m, with_min),
                                                     _mm256_loadu_pd(xs + 4)));
            }
        }
    }
    store8(acc, lo, hi);
    return sum8(acc);
}

/* (bytes >> shift) & mask, byte by byte */
WSB_AVX2 static inline __m256i bits_epi8(__m256i bytes, int shift, int mask)
{
    return _mm256_and_si256(_mm256_srl_epi16(bytes, _mm_cvtsi32_si128(shift)),
                            _mm256_set1_epi8((char)mask));
}

WSB_AVX2 static inline __m256i load32(const unsigned char *bytes)
{
    return _mm256_loadu_si256((const __m256i *)bytes);
}

WSB_AVX2 static inline void store32(signed char *q, __m256i values)
{
    _mm256_storeu_si256((__m256i *)q, values);
}

/* block_q2_k: value 128n + 32j + l is (q[32n + l] >> 2j) & 3, group 8n + 2j (+1). */
WSB_AVX2 static void kq_q2_k(const unsigned char *data, kq_block *b)
{
    float d = f16_table[read_u16(data + 80)];
    float dmin = f16_table[read_u16(data + 82)];
    int n, j, k;
    for (k = 0; k < 16; k++) {
        b->d[k] = d * (float)(data[k] & 0x0f);
        b->m[k] = dmin * (float)(data[k] >> 4);
    }
    for (n = 0; n < 2; n++) {
        __m256i q = load32(data + 16 + 32 * n);
        for (j = 0; j < 4; j++)
            store32(b->q + 128 * n + 32 * j, bits_epi8(q, 2 * j, 3));
    }
}

/* block_q3_k: ((q >> 2j) & 3) - (hm bit 4n + j clear ? 4 : 0), no mins. */
WSB_AVX2 static void kq_q3_k(const unsigned char *data, kq_block *b)
{
    const unsigned char *packed = data + 96;
    float d = f16_table[read_u16(data + 108)];
    __m256i hm = load32(data), four = _mm256_set1_epi8(4);
    int scales[16];
    int n, j, k;
    for (k = 0; k < 4; k++) {
        scales[k] = ((packed[k] & 0x0f) | (((packed[8 + k] >> 0) & 3) << 4)) - 32;
        scales[4 + k] = ((packed[4 + k] & 0x0f) | (((packed[8 + k] >> 2) & 3) << 4)) - 32;
        scales[8 + k] = ((packed[k] >> 4) | (((packed[8 + k] >> 4) & 3) << 4)) - 32;
        scales[12 + k] = ((packed[4 + k] >> 4) | (((packed[8 + k] >> 6) & 3) << 4)) - 32;
    }
    for (k = 0; k < 16; k++)
        b->d[k] = d * (float)scales[k];
    for (n = 0; n < 2; n++) {
        __m256i q = load32(data + 32 + 32 * n);
        for (j = 0; j < 4; j++) {
            __m256i bit = _mm256_set1_epi8((char)(1 << (4 * n + j)));
            __m256i clear = _mm256_cmpeq_epi8(_mm256_and_si256(hm, bit), _mm256_setzero_si256());
            store32(b->q + 128 * n + 32 * j,
                    _mm256_sub_epi8(bits_epi8(q, 2 * j, 3), _mm256_and_si256(clear, four)));
        }
    }
}

/* The d * sc and dmin * m of the eight groups of a Q4_K/Q5_K block. */
WSB_AVX2 static inline void kq_scales_k4(const unsigned char *data, kq_block *b)
{
    float d = f16_table[read_u16(data)];
    float dmin = f16_table[read_u16(data + 2)];
    int j, sc, m;
    for (j = 0; j < 8; j++) {
        scale_min_k4(j, data + 4, &sc, &m);
        b->d[j] = d * (float)sc;
        b->m[j] = dmin * (float)m;
    }
}

/* block_q4_k: chunk j holds the low nibbles (values 64j..64j+31), then the high ones. */
WSB_AVX2 static void kq_q4_k(const unsigned char *data, kq_block *b)
{
    int j;
    kq_scales_k4(data, b);
    for (j = 0; j < 4; j++) {
        __m256i q = load32(data + 16 + 32 * j);
        store32(b->q + 64 * j, bits_epi8(q, 0, 0x0f));
        store32(b->q + 64 * j + 32, bits_epi8(q, 4, 0x0f));
    }
}

/* block_q5_k: the nibbles of block_q4_k plus 16 for bits 2j and 2j + 1 of qh. */
WSB_AVX2 static void kq_q5_k(const unsigned char *data, kq_block *b)
{
    __m256i qh = load32(data + 16);
    int j;
    kq_scales_k4(data, b);
    for (j = 0; j < 4; j++) {
        __m256i q = load32(data + 48 + 32 * j);
        store32(b->q + 64 * j, _mm256_or_si256(bits_epi8(q, 0, 0x0f),
                                               _mm256_slli_epi16(bits_epi8(qh, 2 * j, 1), 4)));
        store32(b->q + 64 * j + 32,
                _mm256_or_si256(bits_epi8(q, 4, 0x0f),
                                _mm256_slli_epi16(bits_epi8(qh, 2 * j + 1, 1), 4)));
    }
}

/* block_q6_k: four 6-bit quants from ql and qh, minus 32; group k is d * sc[k]. */
WSB_AVX2 static void kq_q6_k(const unsigned char *data, kq_block *b)
{
    const signed char *sc = (const signed char *)(data + 192);
    float d = f16_table[read_u16(data + 208)];
    __m256i bias = _mm256_set1_epi8(32);
    int n, k;
    for (k = 0; k < 16; k++)
        b->d[k] = d * (float)sc[k];
    for (n = 0; n < 2; n++) {
        __m256i a = load32(data + 64 * n), c = load32(data + 64 * n + 32);
        __m256i h = load32(data + 128 + 32 * n);
        signed char *q = b->q + 128 * n;
        store32(q, _mm256_sub_epi8(_mm256_or_si256(bits_epi8(a, 0, 0x0f),
                                                   _mm256_slli_epi16(bits_epi8(h, 0, 3), 4)),
                                   bias));
        store32(q + 32, _mm256_sub_epi8(_mm256_or_si256(bits_epi8(c, 0, 0x0f),
                                                        _mm256_slli_epi16(bits_epi8(h, 2, 3), 4)),
                                        bias));
        store32(q + 64, _mm256_sub_epi8(_mm256_or_si256(bits_epi8(a, 4, 0x0f),
                                                        _mm256_slli_epi16(bits_epi8(h, 4, 3), 4)),
                                        bias));
        store32(q + 96, _mm256_sub_epi8(_mm256_or_si256(bits_epi8(c, 4, 0x0f),
                                                        _mm256_slli_epi16(bits_epi8(h, 6, 3), 4)),
                                        bias));
    }
}

WSB_AVX2 static double dot_q2_k_narrow(const unsigned char *w, const double *x, int64_t cols)
{
    return dot_kq_narrow(w, x, cols, 84, kq_q2_k, 16, 1);
}

WSB_AVX2 static double dot_q3_k_narrow(const unsigned char *w, const double *x, int64_t cols)
{
    return dot_kq_narrow(w, x, cols, 110, kq_q3_k, 16, 0);
}

WSB_AVX2 static double dot_q4_k_narrow(const unsigned char *w, const double *x, int64_t cols)
{
    return dot_kq_narrow(w, x, cols, 144, kq_q4_k, 32, 1);
}

WSB_AVX2 static double dot_q5_k_narrow(const unsigned char *w, const double *x, int64_t cols)
{
    return dot_kq_narrow(w, x, cols, 176, kq_q5_k, 32, 1);
}

WSB_AVX2 static double dot_q6_k_narrow(const unsigned char *w, const double *x, int64_t cols)
{
    return dot_kq_narrow(w, x, cols, 210, kq_q6_k, 16, 0);
}

typedef double (*row_kernel)(const unsigned char *, const double *, int64_t);

/* The K-quant row kernel for the core the calling thread runs on (or the
 * one wsb_set_block_kernels forces); NULL for the other types. */
static row_kernel kquant_kernel(int dtype)
{
    int mode = __atomic_load_n(&block_kernels, __ATOMIC_RELAXED);
    int small = mode ? mode == 2 : core_type() == WSB_CORE_SMALL;
    switch (dtype) {
    case WSB_Q2_K: return small ? dot_q2_k_narrow : dot_q2_k_wide;
    case WSB_Q3_K: return small ? dot_q3_k_narrow : dot_q3_k_wide;
    case WSB_Q4_K: return small ? dot_q4_k_narrow : dot_q4_k_wide;
    case WSB_Q5_K: return small ? dot_q5_k_narrow : dot_q5_k_wide;
    case WSB_Q6_K: return small ? dot_q6_k_narrow : dot_q6_k_wide;
    default: return NULL;
    }
}

/* The AVX2 block decoder of the types without their own dot kernel. */
static block_decoder avx2_decoder(int dtype)
{
    switch (dtype) {
    case WSB_Q4_1: return block_q4_1_avx2;
    case WSB_Q5_0: return block_q5_0_avx2;
    case WSB_Q5_1: return block_q5_1_avx2;
    case WSB_Q2_K: return block_q2_k_avx2;
    case WSB_Q3_K: return block_q3_k_avx2;
    case WSB_Q4_K: return block_q4_k_avx2;
    case WSB_Q5_K: return block_q5_k_avx2;
    default: return block_q6_k_avx2;
    }
}

WSB_AVX2 static void matvec_avx2(int dtype, const unsigned char *base, int64_t stride,
                                 const double *x, const double *bias, double *out, int64_t cols,
                                 int64_t row_start, int64_t row_end)
{
    int64_t r, size = block_size(dtype), bytes = block_bytes(dtype);
    block_decoder decode = size ? avx2_decoder(dtype) : NULL;
    row_kernel kquant = size == 256 ? kquant_kernel(dtype) : NULL;
    for (r = row_start; r < row_end; r++) {
        const unsigned char *row = base + stride * (r - row_start);
        double value;
        switch (dtype) {
        case WSB_F32: value = dot_f32_avx2((const float *)row, x, cols); break;
        case WSB_F64: value = dot_f64_avx2((const double *)row, x, cols); break;
        case WSB_F16: value = dot_f16_avx2(row, x, cols); break;
        case WSB_BF16: value = dot_bf16_avx2(row, x, cols); break;
        case WSB_Q8_0: value = dot_q8_0_avx2(row, x, cols); break;
        case WSB_Q4_0: value = dot_q4_0_avx2(row, x, cols); break;
        default:
            value = kquant ? kquant(row, x, cols)
                           : dot_blocks_avx2(row, x, cols, size, bytes, decode);
            break;
        }
        out[r] = bias ? value + bias[r] : value;
    }
}
#endif

/*
 * out[r] = dot(row r of w, x) (+ bias[r]) for rows [row_start, row_end),
 * with the kernels of `simd` (WSB_SIMD_NONE, or at most wsb_simd_level()).
 * bias may be NULL. Returns 0, or -1 for an unknown dtype or bad arguments.
 */
static int check_matvec(int simd, int dtype, const void *weights, const double *x,
                        const double *out, int64_t rows, int64_t cols, int64_t row_start,
                        int64_t row_end)
{
    if (row_bytes(dtype, cols) < 0 || row_start < 0 || row_end > rows || row_start > row_end
        || !f16_ready || !weights || !x || !out || simd < WSB_SIMD_NONE || simd > simd_supported)
        return -1;
    if (block_size(dtype) && cols % block_size(dtype))
        return -1;
    return 0;
}

/* wsb_matvec without the checks; base points to row row_start. */
static void matvec_rows(int simd, int dtype, const unsigned char *base, const double *x,
                        const double *bias, double *out, int64_t cols, int64_t row_start,
                        int64_t row_end)
{
    int64_t stride = row_bytes(dtype, cols);
    int64_t r;
#ifdef WSB_X86_SIMD
    if (simd == WSB_SIMD_AVX2) {
        matvec_avx2(dtype, base, stride, x, bias, out, cols, row_start, row_end);
        return;
    }
#else
    (void)simd;
#endif
    for (r = row_start; r < row_end; r++) {
        const unsigned char *row = base + stride * (r - row_start);
        double value;
        switch (dtype) {
        case WSB_F32: value = dot_f32((const float *)row, x, cols); break;
        case WSB_F64: value = dot_f64((const double *)row, x, cols); break;
        case WSB_F16: value = dot_f16(row, x, cols); break;
        case WSB_BF16: value = dot_bf16(row, x, cols); break;
        case WSB_Q8_0: value = dot_q8_0(row, x, cols); break;
        case WSB_Q4_0: value = dot_q4_0(row, x, cols); break;
        case WSB_Q4_1: value = dot_blocks(row, x, cols, 32, 20, block_q4_1); break;
        case WSB_Q5_0: value = dot_blocks(row, x, cols, 32, 22, block_q5_0); break;
        case WSB_Q5_1: value = dot_blocks(row, x, cols, 32, 24, block_q5_1); break;
        case WSB_Q2_K: value = dot_blocks(row, x, cols, 256, 84, block_q2_k); break;
        case WSB_Q3_K: value = dot_blocks(row, x, cols, 256, 110, block_q3_k); break;
        case WSB_Q4_K: value = dot_blocks(row, x, cols, 256, 144, block_q4_k); break;
        case WSB_Q5_K: value = dot_blocks(row, x, cols, 256, 176, block_q5_k); break;
        default: value = dot_blocks(row, x, cols, 256, 210, block_q6_k); break;
        }
        out[r] = bias ? value + bias[r] : value;
    }
}

int wsb_matvec(int simd, int dtype, const void *weights, const double *x, const double *bias,
               double *out, int64_t rows, int64_t cols, int64_t row_start, int64_t row_end)
{
    if (check_matvec(simd, dtype, weights, x, out, rows, cols, row_start, row_end))
        return -1;
    matvec_rows(simd, dtype, (const unsigned char *)weights + row_bytes(dtype, cols) * row_start,
                x, bias, out, cols, row_start, row_end);
    return 0;
}

/*
 * Batched rows: wsb_matmul decodes each weight row once into doubles (the
 * exact float values, widened) and reuses it for every input vector while it
 * is hot in cache, four vectors per pass. Each vector still gets exactly the
 * additions of wsb_matvec, in the same order, so the results are
 * bit-identical: value j goes to acc[j & 7], j rising, like dot_f32, dot_f64,
 * dot_f16, dot_bf16, dot_q8_0 and dot_blocks (blocks hold a multiple of 8
 * values); Q4_0 interleaves each block's halves, so it keeps its own order.
 */

#define WSB_GROUP 4

static void decode_row(int dtype, const unsigned char *row, double *w, int64_t cols)
{
    int64_t j, block, size = block_size(dtype), bytes = block_bytes(dtype);
    float values[256];
    int k;
    switch (dtype) {
    case WSB_F32:
        for (j = 0; j < cols; j++) {
            float value;
            memcpy(&value, row + 4 * j, sizeof value);
            w[j] = value;
        }
        return;
    case WSB_F16:
        for (j = 0; j < cols; j++)
            w[j] = f16_table[read_u16(row + 2 * j)];
        return;
    case WSB_BF16:
        for (j = 0; j < cols; j++)
            w[j] = bf16_value(row + 2 * j);
        return;
    case WSB_Q8_0:
        for (block = 0; block < cols / 32; block++) {
            const unsigned char *data = row + 34 * block;
            const signed char *quants = (const signed char *)(data + 2);
            float scale = f16_table[read_u16(data)];
            for (k = 0; k < 32; k++)
                w[32 * block + k] = (double)(scale * (float)quants[k]);
        }
        return;
    case WSB_Q4_0:
        for (block = 0; block < cols / 32; block++) {
            const unsigned char *data = row + 18 * block;
            float scale = f16_table[read_u16(data)];
            for (k = 0; k < 16; k++) {
                int byte = data[2 + k];
                w[32 * block + k] = (double)(scale * (float)((byte & 0x0f) - 8));
                w[32 * block + k + 16] = (double)(scale * (float)((byte >> 4) - 8));
            }
        }
        return;
    default:
        break;
    }
    for (block = 0; block < cols / size; block++) {
        const unsigned char *data = row + bytes * block;
        switch (dtype) {
        case WSB_Q4_1: block_q4_1(data, values); break;
        case WSB_Q5_0: block_q5_0(data, values); break;
        case WSB_Q5_1: block_q5_1(data, values); break;
        case WSB_Q2_K: block_q2_k(data, values); break;
        case WSB_Q3_K: block_q3_k(data, values); break;
        case WSB_Q4_K: block_q4_k(data, values); break;
        case WSB_Q5_K: block_q5_k(data, values); break;
        default: block_q6_k(data, values); break;
        }
        for (k = 0; k < size; k++)
            w[size * block + k] = values[k];
    }
}

/* dot_f64 of one row with WSB_GROUP vectors x + g * cols. */
static void dot_group(const double *w, const double *x, int64_t cols, double *result)
{
    double acc[WSB_GROUP][8] = {{0}};
    const double *x0 = x, *x1 = x + cols, *x2 = x + 2 * cols, *x3 = x + 3 * cols;
    int64_t j = 0;
    int k;
    for (; j + 8 <= cols; j += 8)
        for (k = 0; k < 8; k++) {
            double value = w[j + k];
            acc[0][k] += value * x0[j + k];
            acc[1][k] += value * x1[j + k];
            acc[2][k] += value * x2[j + k];
            acc[3][k] += value * x3[j + k];
        }
    for (; j < cols; j++) {
        double value = w[j];
        acc[0][0] += value * x0[j];
        acc[1][0] += value * x1[j];
        acc[2][0] += value * x2[j];
        acc[3][0] += value * x3[j];
    }
    for (k = 0; k < WSB_GROUP; k++)
        result[k] = sum8(acc[k]);
}

/* dot_q4_0 over decoded weights: element k, then k + 16, into acc[k & 7]. */
static void dot_q4_0_group(const double *w, const double *x, int64_t cols, int64_t count,
                           double *result)
{
    double acc[WSB_GROUP][8] = {{0}};
    int64_t block, v;
    int k;
    for (block = 0; block < cols; block += 32)
        for (k = 0; k < 16; k++) {
            int64_t j = block + k;
            double low = w[j], high = w[j + 16];
            for (v = 0; v < count; v++) {
                acc[v][k & 7] += low * x[v * cols + j];
                acc[v][k & 7] += high * x[v * cols + j + 16];
            }
        }
    for (v = 0; v < count; v++)
        result[v] = sum8(acc[v]);
}

#ifdef WSB_X86_SIMD
WSB_AVX2 static inline void widen8(double *w, __m256 values)
{
    _mm256_storeu_pd(w, _mm256_cvtps_pd(_mm256_castps256_ps128(values)));
    _mm256_storeu_pd(w + 4, _mm256_cvtps_pd(_mm256_extractf128_ps(values, 1)));
}

/* decode_row with the AVX2 decoders: the same values. */
WSB_AVX2 static void decode_row_avx2(int dtype, const unsigned char *row, double *w,
                                     int64_t cols)
{
    int64_t j = 0, block, size = block_size(dtype), bytes = block_bytes(dtype);
    float values[256];
    int64_t k;
    switch (dtype) {
    case WSB_F32:
        for (; j + 8 <= cols; j += 8)
            widen8(w + j, _mm256_loadu_ps((const float *)(row + 4 * j)));
        break;
    case WSB_F16:
        for (; j + 8 <= cols; j += 8)
            widen8(w + j, load_f16x8(row + 2 * j));
        break;
    case WSB_BF16:
        for (; j + 8 <= cols; j += 8)
            widen8(w + j, load_bf16x8(row + 2 * j));
        break;
    case WSB_Q8_0:
        for (block = 0; block < cols / 32; block++) {
            const unsigned char *data = row + 34 * block;
            __m256 scale = _mm256_set1_ps(f16_table[read_u16(data)]);
            for (k = 0; k < 32; k += 8)
                widen8(w + 32 * block + k, q8x8(data + 2 + k, scale));
        }
        return;
    case WSB_Q4_0:
        for (block = 0; block < cols / 32; block++) {
            __m256 v[4];
            q4_0x32(row + 18 * block, v);
            widen8(w + 32 * block, v[0]);
            widen8(w + 32 * block + 16, v[1]);
            widen8(w + 32 * block + 8, v[2]);
            widen8(w + 32 * block + 24, v[3]);
        }
        return;
    default: {
        block_decoder decode = avx2_decoder(dtype);
        for (block = 0; block < cols / size; block++) {
            decode(row + bytes * block, values);
            for (k = 0; k < size; k += 8)
                widen8(w + size * block + k, _mm256_loadu_ps(values + k));
        }
        return;
    }
    }
    /* the last values of a plain row */
    if (j < cols)
        decode_row(dtype, row + (dtype == WSB_F32 ? 4 : 2) * j, w + j, cols - j);
}

/* dot_group: four vectors, two registers each. */
WSB_AVX2 static void dot_group_avx2(const double *w, const double *x, int64_t cols,
                                    double *result)
{
    __m256d lo[WSB_GROUP], hi[WSB_GROUP];
    double acc[8];
    int64_t j = 0;
    int v;
    for (v = 0; v < WSB_GROUP; v++)
        lo[v] = hi[v] = _mm256_setzero_pd();
    for (; j + 8 <= cols; j += 8) {
        __m256d wl = _mm256_loadu_pd(w + j), wh = _mm256_loadu_pd(w + j + 4);
        for (v = 0; v < WSB_GROUP; v++) {
            const double *xv = x + v * cols + j;
            lo[v] = _mm256_add_pd(lo[v], _mm256_mul_pd(wl, _mm256_loadu_pd(xv)));
            hi[v] = _mm256_add_pd(hi[v], _mm256_mul_pd(wh, _mm256_loadu_pd(xv + 4)));
        }
    }
    for (v = 0; v < WSB_GROUP; v++) {
        const double *xv = x + v * cols;
        int64_t i;
        store8(acc, lo[v], hi[v]);
        for (i = j; i < cols; i++)
            acc[0] += w[i] * xv[i];
        result[v] = sum8(acc);
    }
}

/* acc[0..7] += w[0..7] * x[0..7] in double */
WSB_AVX2 static inline void acc8_pd(__m256d *lo, __m256d *hi, const double *w, const double *x)
{
    *lo = _mm256_add_pd(*lo, _mm256_mul_pd(_mm256_loadu_pd(w), _mm256_loadu_pd(x)));
    *hi = _mm256_add_pd(*hi, _mm256_mul_pd(_mm256_loadu_pd(w + 4), _mm256_loadu_pd(x + 4)));
}

/* dot_q4_0_group: partial sum k gets element k, k + 16, k + 8, k + 24. */
WSB_AVX2 static void dot_q4_0_group_avx2(const double *w, const double *x, int64_t cols,
                                         int64_t count, double *result)
{
    double acc[8];
    int64_t block, v;
    for (v = 0; v < count; v++) {
        const double *xv = x + v * cols;
        __m256d lo = _mm256_setzero_pd(), hi = _mm256_setzero_pd();
        for (block = 0; block < cols; block += 32) {
            acc8_pd(&lo, &hi, w + block, xv + block);
            acc8_pd(&lo, &hi, w + block + 16, xv + block + 16);
            acc8_pd(&lo, &hi, w + block + 8, xv + block + 8);
            acc8_pd(&lo, &hi, w + block + 24, xv + block + 24);
        }
        store8(acc, lo, hi);
        result[v] = sum8(acc);
    }
}
#endif

/*
 * out[v * rows + r] = dot(row r of w, xs[v]) (+ bias[r]) for the `count`
 * vectors xs[v] = xs + v * cols and rows [row_start, row_end): wsb_matvec of
 * each vector, bit for bit, with the kernels of `simd` (as in wsb_matvec).
 * bias may be NULL. Returns 0, or -1 for an unknown dtype, bad arguments or
 * no memory.
 */
static int check_matmul(int simd, int dtype, const void *weights, const double *xs,
                        int64_t count, const double *out, int64_t rows, int64_t cols,
                        int64_t row_start, int64_t row_end)
{
    if (row_bytes(dtype, cols) < 0 || count < 0 || row_start < 0 || row_end > rows
        || row_start > row_end || !f16_ready || !weights || (count && (!xs || !out))
        || simd < WSB_SIMD_NONE || simd > simd_supported)
        return -1;
    if (block_size(dtype) && cols % block_size(dtype))
        return -1;
    return 0;
}

/* A row of decoded weights for matmul_rows, or NULL for F64 (no decoding);
 * *failed is set when it cannot be allocated. */
static double *matmul_scratch(int dtype, int64_t cols, int *failed)
{
    double *decoded;
    *failed = 0;
    if (dtype == WSB_F64)
        return NULL;
    decoded = (double *)malloc(sizeof(double) * (size_t)(cols > 0 ? cols : 1));
    if (!decoded)
        *failed = 1;
    return decoded;
}

/* wsb_matmul without the checks; base points to row row_start and decoded
 * comes from matmul_scratch. */
static void matmul_rows(int simd, int dtype, const unsigned char *base, const double *xs,
                        int64_t count, const double *bias, double *out, int64_t rows,
                        int64_t cols, int64_t row_start, int64_t row_end, double *decoded)
{
    int64_t stride = row_bytes(dtype, cols);
    double result[WSB_GROUP];
    int64_t r, v;
    int k;
#ifndef WSB_X86_SIMD
    (void)simd;
#endif
    for (r = row_start; r < row_end; r++) {
        const unsigned char *row = base + stride * (r - row_start);
        const double *w = (const double *)row;
        if (decoded) {
#ifdef WSB_X86_SIMD
            if (simd == WSB_SIMD_AVX2)
                decode_row_avx2(dtype, row, decoded, cols);
            else
#endif
                decode_row(dtype, row, decoded, cols);
            w = decoded;
        }
        for (v = 0; v < count; v += WSB_GROUP) {
            int64_t group = count - v < WSB_GROUP ? count - v : WSB_GROUP;
            const double *x = xs + v * cols;
#ifdef WSB_X86_SIMD
            if (simd == WSB_SIMD_AVX2) {
                if (dtype == WSB_Q4_0)
                    dot_q4_0_group_avx2(w, x, cols, group, result);
                else if (group == WSB_GROUP)
                    dot_group_avx2(w, x, cols, result);
                else
                    for (k = 0; k < group; k++)
                        result[k] = dot_f64_avx2(w, x + k * cols, cols);
            } else
#endif
            if (dtype == WSB_Q4_0)
                dot_q4_0_group(w, x, cols, group, result);
            else if (group == WSB_GROUP)
                dot_group(w, x, cols, result);
            else
                for (k = 0; k < group; k++)
                    result[k] = dot_f64(w, x + k * cols, cols);
            for (k = 0; k < group; k++)
                out[(v + k) * rows + r] = bias ? result[k] + bias[r] : result[k];
        }
    }
}

int wsb_matmul(int simd, int dtype, const void *weights, const double *xs, int64_t count,
               const double *bias, double *out, int64_t rows, int64_t cols,
               int64_t row_start, int64_t row_end)
{
    double *decoded;
    int failed;
    if (check_matmul(simd, dtype, weights, xs, count, out, rows, cols, row_start, row_end))
        return -1;
    if (count == 0 || row_start == row_end)
        return 0;
    decoded = matmul_scratch(dtype, cols, &failed);
    if (failed)
        return -1;
    matmul_rows(simd, dtype, (const unsigned char *)weights + row_bytes(dtype, cols) * row_start,
                xs, count, bias, out, rows, cols, row_start, row_end, decoded);
    free(decoded);
    return 0;
}

/*
 * Attention of the `group` query heads that share one KV head.
 * q: group x head_dim; keys/values: length x head_dim (row per position);
 * out: group x head_dim; scores: scratch of `length` doubles. Positions
 * [start, length) are attended. softcap <= 0 disables the logit softcap.
 */
int wsb_attend(const double *q, const double *keys, const double *values, double *out,
               double *scores, int64_t group, int64_t head_dim, int64_t start, int64_t length,
               double scale, double softcap)
{
    int64_t head, i, d;
    if (start < 0 || start >= length || group < 1 || head_dim < 1
        || !q || !keys || !values || !out || !scores)
        return -1;
    for (head = 0; head < group; head++) {
        const double *query = q + head * head_dim;
        double *result = out + head * head_dim;
        double peak = -HUGE_VAL;
        double total = 0.0;
        for (i = start; i < length; i++) {
            const double *key = keys + i * head_dim;
            double score = 0.0;
            for (d = 0; d < head_dim; d++)
                score += query[d] * key[d];
            score *= scale;
            if (softcap > 0.0)
                score = tanh(score / softcap) * softcap;
            scores[i - start] = score;
            if (score > peak)
                peak = score;
        }
        for (i = 0; i < length - start; i++) {
            scores[i] = exp(scores[i] - peak);
            total += scores[i];
        }
        for (i = 0; i < length - start; i++)
            scores[i] /= total;
        for (d = 0; d < head_dim; d++)
            result[d] = 0.0;
        for (i = start; i < length; i++) {
            const double *value = values + i * head_dim;
            double weight = scores[i - start];
            for (d = 0; d < head_dim; d++)
                result[d] += weight * value[d];
        }
    }
    return 0;
}

/*
 * Element-wise ops of the graph engine (ABI 5). Each one repeats the Python
 * code of wsbuilder.accel's reference functions operation by operation, so
 * the results are the same doubles: the same products and quotients in the
 * same order, exp(), tanh() and sqrt() of the same libm that CPython's math
 * module calls, and sums made like the built-in sum() of the running Python
 * (`compensated`: Neumaier's compensated sum of CPython 3.12 and later;
 * otherwise the plain left-to-right sum of 3.11). accel.py checks every op
 * against its reference when the backend starts and keeps Python for any op
 * that does not match bit for bit.
 */

/* sum() of n doubles produced by `item(i)`: starts at the int 0 (0 + x0). */
typedef struct {
    double f;
    double c;
} py_sum;

static void sum_add(py_sum *sum, double x, int compensated)
{
    if (compensated) {
        double t = sum->f + x;
        if (fabs(sum->f) >= fabs(x))
            sum->c += (sum->f - t) + x;
        else
            sum->c += (x - t) + sum->f;
        sum->f = t;
    } else {
        sum->f += x;
    }
}

static double sum_result(const py_sum *sum, int compensated)
{
    /* CPython: if (c && isfinite(c)) f_result += c; */
    if (compensated && sum->c != 0.0 && isfinite(sum->c))
        return sum->f + sum->c;
    return sum->f;
}

/* sum(map(operator.mul, x, x)) */
static double sum_squares(const double *x, int64_t n, int compensated)
{
    py_sum sum = {0.0, 0.0};
    int64_t i;
    for (i = 0; i < n; i++)
        sum_add(&sum, x[i] * x[i], compensated);
    return sum_result(&sum, compensated);
}

/* Python's sum() of x, for the tests and the self-check. */
double wsb_sum(const double *x, int64_t n, int compensated)
{
    py_sum sum = {0.0, 0.0};
    int64_t i;
    for (i = 0; i < n; i++)
        sum_add(&sum, x[i], compensated);
    return sum_result(&sum, compensated);
}

/*
 * RMS norm of `groups` consecutive slices of `size` values (one slice:
 * rms_norm; one per head: head_rms_norm), all with the same weight:
 *   inverse = 1.0 / math.sqrt(sum(map(mul, x, x)) / len(x) + eps)
 *   out = [value * inverse * scale for value, scale in zip(x, weight)]
 */
int wsb_rms_norm(const double *x, const double *weight, double *out, int64_t size,
                 int64_t groups, double eps, int compensated)
{
    int64_t g, i;
    if (size < 1 || groups < 1 || !x || !weight || !out)
        return -1;
    for (g = 0; g < groups; g++) {
        const double *row = x + g * size;
        double *result = out + g * size;
        double inverse = 1.0 / sqrt(sum_squares(row, size, compensated) / (double)size + eps);
        for (i = 0; i < size; i++)
            result[i] = row[i] * inverse * weight[i];
    }
    return 0;
}

static double silu_value(double value)
{
    return value > -700.0 ? value / (1.0 + exp(-value)) : 0.0;
}

/* silu(x); with b (not NULL), silu(x) * b: the gated MLP (SwiGLU). */
int wsb_silu(const double *x, const double *b, double *out, int64_t n)
{
    int64_t i;
    if (n == 0)
        return 0; /* empty arrays may have no buffer */
    if (n < 0 || !x || !out)
        return -1;
    if (b) {
        for (i = 0; i < n; i++)
            out[i] = silu_value(x[i]) * b[i];
    } else {
        for (i = 0; i < n; i++)
            out[i] = silu_value(x[i]);
    }
    return 0;
}

/* op 0: a + b, op 1: a * b, op 2: a * factor (b unused). */
int wsb_elementwise(int op, const double *a, const double *b, double factor, double *out,
                    int64_t n)
{
    int64_t i;
    if (n == 0 && op >= 0 && op <= 2)
        return 0;
    if (n < 0 || !a || !out || (op != 2 && !b))
        return -1;
    if (op == 0) {
        for (i = 0; i < n; i++)
            out[i] = a[i] + b[i];
    } else if (op == 1) {
        for (i = 0; i < n; i++)
            out[i] = a[i] * b[i];
    } else if (op == 2) {
        for (i = 0; i < n; i++)
            out[i] = a[i] * factor;
    } else {
        return -1;
    }
    return 0;
}

/*
 * Rotary embedding of every head of `size` values (head_dim each): the
 * first 2 * half values of a head turn in pairs (i, i + half) or, with
 * `interleaved`, (2i, 2i + 1), by the angles whose cosines and sines are
 * given; the other values are copied.
 *   a, b = x[first], x[second]
 *   x[first], x[second] = a * c - b * s, b * c + a * s
 */
int wsb_rope(const double *x, double *out, int64_t size, int64_t head_dim, int64_t half,
             int interleaved, const double *cos_table, const double *sin_table)
{
    int64_t start, i;
    if (size == 0 && head_dim >= 1)
        return 0;
    if (head_dim < 1 || half < 0 || 2 * half > head_dim || size % head_dim || !x || !out
        || (half && (!cos_table || !sin_table)))
        return -1;
    if (out != x)
        memcpy(out, x, (size_t)size * sizeof *out);
    for (start = 0; start < size; start += head_dim) {
        for (i = 0; i < half; i++) {
            int64_t first = start + (interleaved ? 2 * i : i);
            int64_t second = start + (interleaved ? 2 * i + 1 : i + half);
            double a = out[first];
            double b = out[second];
            double c = cos_table[i];
            double s = sin_table[i];
            out[first] = a * c - b * s;
            out[second] = b * c + a * s;
        }
    }
    return 0;
}

/* max(range(n), key=x.__getitem__): the first index of the largest value. */
int64_t wsb_argmax(const double *x, int64_t n)
{
    int64_t i, best = 0;
    if (n < 1 || !x)
        return -1;
    for (i = 1; i < n; i++)
        if (x[i] > x[best])
            best = i;
    return best;
}

/*
 * Attention of a whole layer in one call: `count` queries (a prompt
 * batch, or one token) over the `kv_heads` KV heads of the cache. Work item
 * w = query * kv_heads + KV head; items [item_start, item_end) are computed,
 * each by wsb_attend (one query, the `group` query heads of one KV head), so
 * the arithmetic and its order are those of one wsb_attend call per query
 * and KV head; wsb_pool_attend_heads hands the items out to the thread pool.
 *   q, out:          count x heads x head_dim
 *   keys[h]/values[h]: the cache rows of KV head h, head_dim values per position
 *   query j attends positions [starts[j], lengths[j]) (causal mask, window).
 */
static int check_attend_heads(const double *q, const double *const *keys,
                              const double *const *values, const double *out, int64_t count,
                              int64_t heads, int64_t kv_heads, int64_t head_dim,
                              const int64_t *starts, const int64_t *lengths)
{
    if (count < 1 || heads < 1 || kv_heads < 1 || heads % kv_heads || head_dim < 1
        || !q || !keys || !values || !out || !starts || !lengths)
        return -1;
    return 0;
}

/* Items [item_start, item_end) of wsb_attend_heads; scores holds the
 * longest span of those items. Returns the first wsb_attend error. */
static int attend_items(const double *q, const double *const *keys,
                        const double *const *values, double *out, int64_t heads,
                        int64_t kv_heads, int64_t head_dim, const int64_t *starts,
                        const int64_t *lengths, double scale, double softcap,
                        int64_t item_start, int64_t item_end, double *scores)
{
    int64_t group = heads / kv_heads;
    int64_t item;
    int code = 0;
    for (item = item_start; item < item_end && !code; item++) {
        int64_t query = item / kv_heads;
        int64_t head = item % kv_heads;
        int64_t offset = (query * heads + head * group) * head_dim;
        code = wsb_attend(q + offset, keys[head], values[head], out + offset, scores, group,
                          head_dim, starts[query], lengths[query], scale, softcap);
    }
    return code;
}

int wsb_attend_heads(const double *q, const double *const *keys, const double *const *values,
                     double *out, int64_t count, int64_t heads, int64_t kv_heads,
                     int64_t head_dim, const int64_t *starts, const int64_t *lengths,
                     double scale, double softcap, int64_t item_start, int64_t item_end)
{
    int64_t item, longest = 1;
    double *scores;
    int code;
    if (check_attend_heads(q, keys, values, out, count, heads, kv_heads, head_dim, starts,
                           lengths)
        || item_start < 0 || item_start > item_end || item_end > count * kv_heads)
        return -1;
    for (item = item_start; item < item_end; item++) {
        int64_t query = item / kv_heads;
        int64_t span = lengths[query] - starts[query];
        if (span > longest)
            longest = span;
    }
    scores = malloc((size_t)longest * sizeof *scores);
    if (!scores)
        return -2;
    code = attend_items(q, keys, values, out, heads, kv_heads, head_dim, starts, lengths, scale,
                        softcap, item_start, item_end, scores);
    free(scores);
    return code;
}

/*
 * Copies `count` rows of kv_heads x head_dim values (the K or V of each
 * token) into the cache rows of each KV head, from position `offset` on:
 * dest[h] must already hold room for offset + count positions.
 */
int wsb_kv_scatter(const double *rows, double *const *dest, int64_t count, int64_t kv_heads,
                   int64_t head_dim, int64_t offset)
{
    int64_t token, head;
    if (count < 0 || kv_heads < 1 || head_dim < 1 || offset < 0 || !dest || (count && !rows))
        return -1;
    for (token = 0; token < count; token++)
        for (head = 0; head < kv_heads; head++)
            memcpy(dest[head] + (offset + token) * head_dim,
                   rows + (token * kv_heads + head) * head_dim,
                   (size_t)head_dim * sizeof *rows);
    return 0;
}

/*
 * Fast mode (wsb_pool_matmul_q8): int8 activations, integer products, like
 * llama.cpp. Not bit-identical to the exact kernels above: the caller asks
 * for it explicitly.
 *
 * Each input vector is quantized once per call, in the calling thread, in
 * blocks of the weights' block size (32 for Q8_0, Q4_0, Q4_1, Q5_0 and Q5_1,
 * 256 for the K-quants): scale d = amax / 127 (a double), q = x / amax * 127
 * rounded half away from zero, plus the sum of each 16 quants. A block with
 * a NaN or an infinite value gets d = NaN (its products are NaN).
 *
 * The weights of a row are unpacked to small integers (wsb_qblock: the
 * scales of the block and int8/uint8 quants), then multiplied by the int8
 * activations with integer sums, which are exact; only the combination with
 * the scales is in floating point, always in the same order and in scalar
 * double code. So the AVX2 kernels (maddubs/madd) give the same doubles as
 * the scalar ones, and every row gives the same doubles in any thread.
 *
 * 32-value blocks: w = signed quants (value = d * w + m), eight int32 lanes
 * of four products each (lane l: values 4l..4l+3), acc[l] += d*dx * lane l;
 * the m term (Q4_1, Q5_1) goes to its own sum: m*dx * sum of the block's q.
 * K blocks: w = unsigned quants <= 63 with a scale and a min per 16 values
 * (value = d * sc * w - dmin * mn; Q6_K and Q3_K fold their offset into mn
 * with dmin = d), isum = sum sc * (w . q), msum = sum mn * (sum of q);
 * acc[block & 3] += d*dx * isum - dmin*dx * msum (folded: d*dx * (isum - msum)).
 */

typedef struct {
    float d, m;     /* m: Q4_1/Q5_1 min, or K dmin */
    int fold;       /* K: msum uses d (Q6_K, Q3_K) */
    int16_t sc[16]; /* K: scale of each 16 values */
    int16_t mn[16]; /* K: min of each 16 values */
} wsb_qblock;

/* The quantized activations of `count` vectors of `cols` values. */
typedef struct {
    int64_t block;
    signed char *q;  /* count * cols */
    double *d;       /* count * cols / block */
    int16_t *bsum;   /* count * cols / 16 */
} wsb_q8;

static void quantize_q8(const double *x, int64_t cols, int64_t block, signed char *q,
                        double *d, int16_t *bsum)
{
    int64_t b, j;
    if (block <= 0)
        return;
    for (b = 0; b < cols / block; b++) {
        const double *xs = x + b * block;
        signed char *qs = q + b * block;
        double amax = 0.0;
        int bad = 0;
        for (j = 0; j < block; j++) {
            double a = fabs(xs[j]);
            if (!(a <= DBL_MAX))
                bad = 1;
            else if (a > amax)
                amax = a;
        }
        if (bad || amax == 0.0) {
            memset(qs, 0, (size_t)block);
            d[b] = bad ? NAN : 0.0;
        } else {
            for (j = 0; j < block; j++) {
                double v = xs[j] / amax * 127.0;
                int value = (int)(v < 0.0 ? v - 0.5 : v + 0.5);
                qs[j] = (signed char)(value > 127 ? 127 : value < -127 ? -127 : value);
            }
            d[b] = amax / 127.0;
        }
    }
    for (j = 0; j < cols / 16; j++) {
        int sum = 0, k;
        for (k = 0; k < 16; k++)
            sum += q[16 * j + k];
        bsum[j] = (int16_t)sum;
    }
}

/* -- unpacking (scalar, shared by both paths unless noted) -- */

static void unpack_32(int dtype, const unsigned char *data, signed char *w, wsb_qblock *p)
{
    int k;
    uint32_t qh;
    p->m = 0.0f;
    p->d = f16_table[read_u16(data)];
    switch (dtype) {
    case WSB_Q8_0:
        memcpy(w, data + 2, 32);
        return;
    case WSB_Q4_0:
        for (k = 0; k < 16; k++) {
            w[k] = (signed char)((data[2 + k] & 0x0f) - 8);
            w[k + 16] = (signed char)((data[2 + k] >> 4) - 8);
        }
        return;
    case WSB_Q4_1:
        p->m = f16_table[read_u16(data + 2)];
        for (k = 0; k < 16; k++) {
            w[k] = (signed char)(data[4 + k] & 0x0f);
            w[k + 16] = (signed char)(data[4 + k] >> 4);
        }
        return;
    case WSB_Q5_0:
        qh = read_u32(data + 2);
        for (k = 0; k < 16; k++) {
            w[k] = (signed char)(((data[6 + k] & 0x0f) | (((qh >> k) << 4) & 0x10)) - 16);
            w[k + 16] = (signed char)(((data[6 + k] >> 4) | ((qh >> (k + 12)) & 0x10)) - 16);
        }
        return;
    default: /* Q5_1 */
        p->m = f16_table[read_u16(data + 2)];
        qh = read_u32(data + 4);
        for (k = 0; k < 16; k++) {
            w[k] = (signed char)((data[8 + k] & 0x0f) | (((qh >> k) << 4) & 0x10));
            w[k + 16] = (signed char)((data[8 + k] >> 4) | ((qh >> (k + 12)) & 0x10));
        }
        return;
    }
}

/* The scales and mins of a K block (the quants are unpacked apart). */
static void k_scales(int dtype, const unsigned char *data, wsb_qblock *p)
{
    int k, sc, mn;
    p->fold = 0;
    switch (dtype) {
    case WSB_Q2_K:
        p->d = f16_table[read_u16(data + 80)];
        p->m = f16_table[read_u16(data + 82)];
        for (k = 0; k < 16; k++) {
            p->sc[k] = (int16_t)(data[k] & 0x0f);
            p->mn[k] = (int16_t)(data[k] >> 4);
        }
        return;
    case WSB_Q3_K: {
        const unsigned char *packed = data + 96;
        int scales[16];
        for (k = 0; k < 4; k++) {
            scales[k] = ((packed[k] & 0x0f) | (((packed[8 + k] >> 0) & 3) << 4)) - 32;
            scales[4 + k] = ((packed[4 + k] & 0x0f) | (((packed[8 + k] >> 2) & 3) << 4)) - 32;
            scales[8 + k] = ((packed[k] >> 4) | (((packed[8 + k] >> 4) & 3) << 4)) - 32;
            scales[12 + k] = ((packed[4 + k] >> 4) | (((packed[8 + k] >> 6) & 3) << 4)) - 32;
        }
        p->d = p->m = f16_table[read_u16(data + 108)];
        p->fold = 1;
        for (k = 0; k < 16; k++) {
            p->sc[k] = (int16_t)scales[k];
            p->mn[k] = (int16_t)(4 * scales[k]);
        }
        return;
    }
    case WSB_Q4_K:
    case WSB_Q5_K:
        p->d = f16_table[read_u16(data)];
        p->m = f16_table[read_u16(data + 2)];
        for (k = 0; k < 8; k++) {
            scale_min_k4(k, data + 4, &sc, &mn);
            p->sc[2 * k] = p->sc[2 * k + 1] = (int16_t)sc;
            p->mn[2 * k] = p->mn[2 * k + 1] = (int16_t)mn;
        }
        return;
    default: /* Q6_K */
        p->d = p->m = f16_table[read_u16(data + 208)];
        p->fold = 1;
        for (k = 0; k < 16; k++) {
            p->sc[k] = (int16_t)(signed char)data[192 + k];
            p->mn[k] = (int16_t)(32 * p->sc[k]);
        }
        return;
    }
}

/* The 256 unsigned quants of a K block, in value order. */
static void k_quants(int dtype, const unsigned char *data, unsigned char *w)
{
    int n, j, l, chunk;
    switch (dtype) {
    case WSB_Q2_K: {
        const unsigned char *q = data + 16;
        for (n = 0; n < 2; n++, q += 32)
            for (j = 0; j < 4; j++)
                for (l = 0; l < 32; l++)
                    *w++ = (unsigned char)((q[l] >> (2 * j)) & 3);
        return;
    }
    case WSB_Q3_K: {
        const unsigned char *hm = data;
        const unsigned char *q = data + 32;
        unsigned int bit = 1;
        for (n = 0; n < 2; n++, q += 32)
            for (j = 0; j < 4; j++, bit <<= 1)
                for (l = 0; l < 32; l++)
                    *w++ = (unsigned char)(((q[l] >> (2 * j)) & 3) + ((hm[l] & bit) ? 4 : 0));
        return;
    }
    case WSB_Q4_K: {
        const unsigned char *q = data + 16;
        for (chunk = 0; chunk < 4; chunk++, q += 32) {
            for (l = 0; l < 32; l++)
                *w++ = (unsigned char)(q[l] & 0x0f);
            for (l = 0; l < 32; l++)
                *w++ = (unsigned char)(q[l] >> 4);
        }
        return;
    }
    case WSB_Q5_K: {
        const unsigned char *qh = data + 16;
        const unsigned char *q = data + 48;
        for (chunk = 0; chunk < 4; chunk++, q += 32) {
            for (l = 0; l < 32; l++)
                *w++ = (unsigned char)((q[l] & 0x0f) + (((qh[l] >> (2 * chunk)) & 1) << 4));
            for (l = 0; l < 32; l++)
                *w++ = (unsigned char)((q[l] >> 4) + (((qh[l] >> (2 * chunk + 1)) & 1) << 4));
        }
        return;
    }
    default: { /* Q6_K */
        const unsigned char *ql = data;
        const unsigned char *qh = data + 128;
        for (n = 0; n < 2; n++, ql += 64, qh += 32, w += 128)
            for (l = 0; l < 32; l++) {
                w[l] = (unsigned char)((ql[l] & 0x0f) | (((qh[l] >> 0) & 3) << 4));
                w[l + 32] = (unsigned char)((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4));
                w[l + 64] = (unsigned char)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4));
                w[l + 96] = (unsigned char)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4));
            }
        return;
    }
    }
}

/* -- integer products (scalar) -- */

static void lanes_32(const signed char *w, const signed char *x, int32_t *lanes)
{
    int l, t;
    for (l = 0; l < 8; l++) {
        int32_t sum = 0;
        for (t = 0; t < 4; t++)
            sum += (int32_t)w[4 * l + t] * x[4 * l + t];
        lanes[l] = sum;
    }
}

static void ints_k(const unsigned char *w, const wsb_qblock *p, const signed char *x,
                   const int16_t *bsum, int32_t *isum, int32_t *msum)
{
    int32_t is = 0, ms = 0;
    int s, e;
    for (s = 0; s < 16; s++) {
        int32_t sum = 0;
        for (e = 0; e < 16; e++)
            sum += (int32_t)w[16 * s + e] * x[16 * s + e];
        is += p->sc[s] * sum;
        ms += p->mn[s] * bsum[s];
    }
    *isum = is;
    *msum = ms;
}

#ifdef WSB_X86_SIMD
/* -- AVX2: the same integers -- */

/* 16 bytes of nibbles as 32 bytes: low nibbles, then high nibbles. */
WSB_AVX2 static inline __m256i nibbles_32_avx2(const unsigned char *bytes)
{
    __m128i raw = _mm_loadu_si128((const __m128i *)bytes);
    __m128i mask = _mm_set1_epi8(0x0f);
    __m128i lo = _mm_and_si128(raw, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

/* 0xff in byte e where bit e of the 32 bits at `bytes` is set (ggml). */
WSB_AVX2 static inline __m256i bits_32_avx2(const unsigned char *bytes)
{
    __m256i shuffle = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                        0x0101010101010101LL, 0x0000000000000000LL);
    __m256i spread = _mm256_shuffle_epi8(_mm256_set1_epi32((int)read_u32(bytes)), shuffle);
    spread = _mm256_or_si256(spread, _mm256_set1_epi64x(0x7fbfdfeff7fbfdfeLL));
    return _mm256_cmpeq_epi8(spread, _mm256_set1_epi64x(-1));
}

WSB_AVX2 static void unpack_32_avx2(int dtype, const unsigned char *data, signed char *w,
                                    wsb_qblock *p)
{
    __m256i v;
    p->m = 0.0f;
    p->d = f16_table[read_u16(data)];
    switch (dtype) {
    case WSB_Q8_0:
        v = _mm256_loadu_si256((const __m256i *)(data + 2));
        break;
    case WSB_Q4_0:
        v = _mm256_sub_epi8(nibbles_32_avx2(data + 2), _mm256_set1_epi8(8));
        break;
    case WSB_Q4_1:
        p->m = f16_table[read_u16(data + 2)];
        v = nibbles_32_avx2(data + 4);
        break;
    case WSB_Q5_0:
        /* nibble | 0xf0 where the high bit is clear: nibble + 16 * bit - 16 */
        v = _mm256_or_si256(nibbles_32_avx2(data + 6),
                            _mm256_andnot_si256(bits_32_avx2(data + 2), _mm256_set1_epi8(-16)));
        break;
    default: /* Q5_1 */
        p->m = f16_table[read_u16(data + 2)];
        v = _mm256_or_si256(nibbles_32_avx2(data + 8),
                            _mm256_and_si256(bits_32_avx2(data + 4), _mm256_set1_epi8(16)));
        break;
    }
    _mm256_storeu_si256((__m256i *)w, v);
}

WSB_AVX2 static void k_quants_avx2(int dtype, const unsigned char *data, unsigned char *w)
{
    __m256i mask = _mm256_set1_epi8(0x0f), three = _mm256_set1_epi8(3);
    int n, chunk;
    switch (dtype) {
    case WSB_Q4_K:
    case WSB_Q5_K: {
        int five = dtype == WSB_Q5_K;
        const unsigned char *q = data + (five ? 48 : 16);
        __m256i high = five ? _mm256_loadu_si256((const __m256i *)(data + 16))
                            : _mm256_setzero_si256();
        __m256i one = _mm256_set1_epi8(1);
        for (chunk = 0; chunk < 4; chunk++, q += 32, w += 64) {
            __m256i raw = _mm256_loadu_si256((const __m256i *)q);
            __m256i lo = _mm256_and_si256(raw, mask);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
            if (five) {
                __m128i shift = _mm_cvtsi32_si128(2 * chunk);
                __m128i next = _mm_cvtsi32_si128(2 * chunk + 1);
                lo = _mm256_or_si256(lo, _mm256_slli_epi16(
                    _mm256_and_si256(_mm256_srl_epi16(high, shift), one), 4));
                hi = _mm256_or_si256(hi, _mm256_slli_epi16(
                    _mm256_and_si256(_mm256_srl_epi16(high, next), one), 4));
            }
            _mm256_storeu_si256((__m256i *)w, lo);
            _mm256_storeu_si256((__m256i *)(w + 32), hi);
        }
        return;
    }
    case WSB_Q6_K: {
        const unsigned char *ql = data;
        const unsigned char *qh = data + 128;
        for (n = 0; n < 2; n++, ql += 64, qh += 32, w += 128) {
            __m256i l0 = _mm256_loadu_si256((const __m256i *)ql);
            __m256i l1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
            __m256i h = _mm256_loadu_si256((const __m256i *)qh);
            __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(h, three), 4);
            __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2), three), 4);
            __m256i h2 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 4), three), 4);
            __m256i h3 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 6), three), 4);
            _mm256_storeu_si256((__m256i *)w, _mm256_or_si256(_mm256_and_si256(l0, mask), h0));
            _mm256_storeu_si256((__m256i *)(w + 32),
                                _mm256_or_si256(_mm256_and_si256(l1, mask), h1));
            _mm256_storeu_si256((__m256i *)(w + 64), _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(l0, 4), mask), h2));
            _mm256_storeu_si256((__m256i *)(w + 96), _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(l1, 4), mask), h3));
        }
        return;
    }
    default:
        k_quants(dtype, data, w);
        return;
    }
}

WSB_AVX2 static inline int32_t hsum_i32_avx2(__m256i v)
{
    __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(sum);
}

/* acc[l] += dwx * lane l (see lanes_32), as two 4-wide double sums. */
WSB_AVX2 static inline void lanes_32_avx2(const signed char *w, const signed char *x,
                                          double dwx, __m256d *lo, __m256d *hi)
{
    __m256i wv = _mm256_loadu_si256((const __m256i *)w);
    __m256i xv = _mm256_loadu_si256((const __m256i *)x);
    __m256i pairs = _mm256_maddubs_epi16(_mm256_sign_epi8(wv, wv), _mm256_sign_epi8(xv, wv));
    __m256i lanes = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    __m256d scale = _mm256_set1_pd(dwx);
    *lo = _mm256_add_pd(*lo, _mm256_mul_pd(scale,
                        _mm256_cvtepi32_pd(_mm256_castsi256_si128(lanes))));
    *hi = _mm256_add_pd(*hi, _mm256_mul_pd(scale,
                        _mm256_cvtepi32_pd(_mm256_extracti128_si256(lanes, 1))));
}

WSB_AVX2 static void ints_k_avx2(const unsigned char *w, const wsb_qblock *p,
                                 const signed char *x, const int16_t *bsum, int32_t *isum,
                                 int32_t *msum)
{
    __m256i sums = _mm256_setzero_si256();
    int k;
    for (k = 0; k < 8; k++) {
        __m256i wv = _mm256_loadu_si256((const __m256i *)(w + 32 * k));
        __m256i xv = _mm256_loadu_si256((const __m256i *)(x + 32 * k));
        __m256i scales = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_set1_epi16(p->sc[2 * k])),
            _mm_set1_epi16(p->sc[2 * k + 1]), 1);
        sums = _mm256_add_epi32(sums, _mm256_madd_epi16(_mm256_maddubs_epi16(wv, xv), scales));
    }
    *isum = hsum_i32_avx2(sums);
    *msum = hsum_i32_avx2(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)p->mn),
                                            _mm256_loadu_si256((const __m256i *)bsum)));
}
#endif

/* -- rows -- */

/* Bytes of the unpacked row of q8_row (blocks, then quants). */
static size_t q8_scratch_bytes(int dtype, int64_t cols)
{
    return (size_t)(cols / block_size(dtype)) * sizeof(wsb_qblock) + (size_t)cols;
}

static void unpack_row_q8(int simd, int dtype, const unsigned char *row, int64_t cols,
                          wsb_qblock *blocks, unsigned char *w)
{
    int64_t b, size = block_size(dtype), bytes = block_bytes(dtype);
#ifndef WSB_X86_SIMD
    (void)simd;
#endif
    for (b = 0; b < cols / size; b++) {
        const unsigned char *data = row + bytes * b;
        if (size == 32) {
#ifdef WSB_X86_SIMD
            if (simd == WSB_SIMD_AVX2)
                unpack_32_avx2(dtype, data, (signed char *)w + 32 * b, blocks + b);
            else
#endif
                unpack_32(dtype, data, (signed char *)w + 32 * b, blocks + b);
        } else {
            k_scales(dtype, data, blocks + b);
#ifdef WSB_X86_SIMD
            if (simd == WSB_SIMD_AVX2)
                k_quants_avx2(dtype, data, w + 256 * b);
            else
#endif
                k_quants(dtype, data, w + 256 * b);
        }
    }
}

/* The Q4_1/Q5_1 min term of 32-value block b: m * dx * (sum of its quants). */
static double min_32(const wsb_qblock *p, double dx, const int16_t *bsum, int64_t b)
{
    return ((double)p->m * dx) * (double)(bsum[2 * b] + bsum[2 * b + 1]);
}

/* The product of an unpacked row of 32-value blocks with one quantized vector. */
static double dot_row_32(const wsb_qblock *blocks, const signed char *w, const signed char *x,
                         const double *dx, const int16_t *bsum, int64_t cols)
{
    double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0}, mins = 0.0;
    int32_t lanes[8];
    int64_t b;
    int l;
    for (b = 0; b < cols / 32; b++) {
        double dwx = (double)blocks[b].d * dx[b];
        lanes_32(w + 32 * b, x + 32 * b, lanes);
        for (l = 0; l < 8; l++)
            acc[l] += dwx * (double)lanes[l];
        if (blocks[b].m != 0.0f)
            mins += min_32(blocks + b, dx[b], bsum, b);
    }
    return sum8(acc) + mins;
}

#ifdef WSB_X86_SIMD
WSB_AVX2 static double dot_row_32_avx2(const wsb_qblock *blocks, const signed char *w,
                                       const signed char *x, const double *dx,
                                       const int16_t *bsum, int64_t cols)
{
    __m256d lo = _mm256_setzero_pd(), hi = _mm256_setzero_pd();
    double acc[8], mins = 0.0;
    int64_t b;
    for (b = 0; b < cols / 32; b++) {
        lanes_32_avx2(w + 32 * b, x + 32 * b, (double)blocks[b].d * dx[b], &lo, &hi);
        if (blocks[b].m != 0.0f)
            mins += min_32(blocks + b, dx[b], bsum, b);
    }
    store8(acc, lo, hi);
    return sum8(acc) + mins;
}
#endif

/* The product of an unpacked row of K blocks with one quantized vector. */
static double dot_row_k(int simd, const wsb_qblock *blocks, const unsigned char *w,
                        const signed char *x, const double *dx, const int16_t *bsum,
                        int64_t cols)
{
    double acc[4] = {0, 0, 0, 0};
    int64_t b;
#ifndef WSB_X86_SIMD
    (void)simd;
#endif
    for (b = 0; b < cols / 256; b++) {
        const wsb_qblock *p = blocks + b;
        int32_t isum, msum;
#ifdef WSB_X86_SIMD
        if (simd == WSB_SIMD_AVX2)
            ints_k_avx2(w + 256 * b, p, x + 256 * b, bsum + 16 * b, &isum, &msum);
        else
#endif
            ints_k(w + 256 * b, p, x + 256 * b, bsum + 16 * b, &isum, &msum);
        if (p->fold)
            acc[b & 3] += ((double)p->d * dx[b]) * (double)(isum - msum);
        else
            acc[b & 3] += ((double)p->d * dx[b]) * (double)isum
                - ((double)p->m * dx[b]) * (double)msum;
    }
    return (acc[0] + acc[1]) + (acc[2] + acc[3]);
}

/* The product of an unpacked row with the quantized vector v. */
static double dot_row_q8(int simd, int64_t size, const wsb_qblock *blocks,
                         const unsigned char *w, const wsb_q8 *act, int64_t v, int64_t cols)
{
    const signed char *x = act->q + v * cols;
    const double *dx = act->d + v * (cols / size);
    const int16_t *bsum = act->bsum + v * (cols / 16);
    if (size == 256)
        return dot_row_k(simd, blocks, w, x, dx, bsum, cols);
#ifdef WSB_X86_SIMD
    if (simd == WSB_SIMD_AVX2)
        return dot_row_32_avx2(blocks, (const signed char *)w, x, dx, bsum, cols);
#endif
    return dot_row_32(blocks, (const signed char *)w, x, dx, bsum, cols);
}

/* Rows [row_start, row_end) of the fast product (base points to row
 * row_start); scratch holds q8_scratch_bytes(dtype, cols) bytes. */
static void q8_rows(int simd, int dtype, const unsigned char *base, const wsb_q8 *act,
                    int64_t count, const double *bias, double *out, int64_t rows, int64_t cols,
                    int64_t row_start, int64_t row_end, void *scratch)
{
    int64_t size = block_size(dtype), stride = row_bytes(dtype, cols), r, v;
    wsb_qblock *blocks = (wsb_qblock *)scratch;
    unsigned char *w = (unsigned char *)(blocks + cols / size);
    for (r = row_start; r < row_end; r++) {
        unpack_row_q8(simd, dtype, base + stride * (r - row_start), cols, blocks, w);
        for (v = 0; v < count; v++) {
            double value = dot_row_q8(simd, size, blocks, w, act, v, cols);
            out[v * rows + r] = bias ? value + bias[r] : value;
        }
    }
}

/*
 * Thread pool (ABI 9). wsb_pool_create(threads, spin_ns) starts threads - 1
 * POSIX threads; wsb_pool_matvec, wsb_pool_matmul and wsb_pool_attend_heads
 * split one product (the rows of a matrix, or the (query, KV head) items of
 * an attention) in blocks of about block_macs multiply-adds that the calling
 * thread and the workers take from an atomic counter, so faster cores
 * (performance cores, idle siblings) take more blocks. Each row or item is
 * computed by the same code whoever takes it: the results do not depend on
 * the number of threads. Every argument is checked before any thread starts.
 *
 * One product at a time per pool: a call that finds the pool busy (another
 * thread of the caller) runs alone in its own thread. Idle workers spin for
 * spin_ns nanoseconds, then sleep on a condition variable. In a child after
 * fork() the workers do not exist: the calls run in the calling thread and
 * wsb_pool_destroy leaves the pool alone. Without GCC/Clang atomics and
 * POSIX threads there is no pool (wsb_pool_create returns NULL) and the
 * calls run in the calling thread.
 */
#ifdef WSB_POOL
#define WSB_LOAD(p) __atomic_load_n((p), __ATOMIC_SEQ_CST)
#define WSB_STORE(p, v) __atomic_store_n((p), (v), __ATOMIC_SEQ_CST)
#define WSB_FETCH_ADD(p, v) __atomic_fetch_add((p), (v), __ATOMIC_SEQ_CST)
#define WSB_ADD_FETCH(p, v) __atomic_add_fetch((p), (v), __ATOMIC_SEQ_CST)
#else
#define WSB_LOAD(p) (*(p))
#define WSB_STORE(p, v) (*(p) = (v))
static int64_t wsb_fetch_add(int64_t *p, int64_t v)
{
    int64_t old = *p;
    *p += v;
    return old;
}
#define WSB_FETCH_ADD(p, v) wsb_fetch_add((p), (v))
#endif

#define WSB_JOB_MATVEC 0
#define WSB_JOB_MATMUL 1
#define WSB_JOB_ATTEND 2
#define WSB_JOB_Q8 3

typedef struct {
    int kind, simd, dtype;
    /* products: the matrix in parts of whole rows, part p holding the rows
     * [part_ends[p - 1], part_ends[p]) (from 0 for the first part) */
    const unsigned char *const *parts;
    const int64_t *part_ends;
    const double *x; /* matvec: the vector; matmul: count vectors; attention: q */
    int64_t count;
    const double *bias;
    double *out;
    int64_t rows, cols; /* attention: rows = count * kv_heads items */
    const double *const *keys;
    const double *const *values;
    int64_t heads, kv_heads, head_dim, longest;
    const int64_t *starts, *lengths;
    double scale, softcap;
    const wsb_q8 *act; /* fast product: the quantized vectors */
    int64_t block;
    int64_t next; /* atomic: the first row (item) of the next block */
    int failed;   /* atomic: a thread could not allocate its scratch */
} wsb_job;

/* The scratch a thread needs for `job` (NULL when none); *failed is set
 * when it cannot be allocated. */
static double *job_scratch(const wsb_job *job, int *failed)
{
    double *scratch;
    *failed = 0;
    if (job->kind == WSB_JOB_MATMUL)
        return matmul_scratch(job->dtype, job->cols, failed);
    if (job->kind == WSB_JOB_Q8) {
        scratch = (double *)malloc(q8_scratch_bytes(job->dtype, job->cols) + 1);
        if (!scratch)
            *failed = 1;
        return scratch;
    }
    if (job->kind != WSB_JOB_ATTEND)
        return NULL;
    scratch = (double *)malloc((size_t)job->longest * sizeof *scratch);
    if (!scratch)
        *failed = 1;
    return scratch;
}

/* Rows [start, end) of a product, cut where one part of the matrix ends and
 * the next begins: every row is computed by the same code as in one part. */
static void job_rows(const wsb_job *job, int64_t start, int64_t end, void *scratch)
{
    int64_t stride = row_bytes(job->dtype, job->cols), part = 0;
    while (start < end) {
        int64_t first, stop;
        const unsigned char *base;
        while (job->part_ends[part] <= start)
            part++;
        first = part ? job->part_ends[part - 1] : 0;
        stop = job->part_ends[part] < end ? job->part_ends[part] : end;
        base = job->parts[part] + stride * (start - first);
        switch (job->kind) {
        case WSB_JOB_MATVEC:
            matvec_rows(job->simd, job->dtype, base, job->x, job->bias, job->out, job->cols,
                        start, stop);
            break;
        case WSB_JOB_MATMUL:
            matmul_rows(job->simd, job->dtype, base, job->x, job->count, job->bias, job->out,
                        job->rows, job->cols, start, stop, (double *)scratch);
            break;
        default:
            q8_rows(job->simd, job->dtype, base, job->act, job->count, job->bias, job->out,
                    job->rows, job->cols, start, stop, scratch);
            break;
        }
        start = stop;
    }
}

/* Takes blocks until none is left; called by every thread of the product. */
static void run_job(wsb_job *job)
{
    double *scratch = NULL;
    int ready = 0, failed = 0;
    int64_t start;
    while ((start = WSB_FETCH_ADD(&job->next, job->block)) < job->rows) {
        int64_t end = job->rows - start < job->block ? job->rows : start + job->block;
        if (!ready) {
            scratch = job_scratch(job, &failed);
            ready = 1;
        }
        if (failed) {
            WSB_STORE(&job->failed, 1);
            break;
        }
        if (job->kind == WSB_JOB_ATTEND)
            /* checked by wsb_pool_attend_heads: wsb_attend cannot refuse */
            attend_items(job->x, job->keys, job->values, job->out, job->heads, job->kv_heads,
                         job->head_dim, job->starts, job->lengths, job->scale, job->softcap,
                         start, end, scratch);
        else
            job_rows(job, start, end, scratch);
    }
    free(scratch);
}

#ifdef WSB_POOL

#define WSB_MAX_WORKERS 255

struct wsb_pool;

typedef struct {
    struct wsb_pool *pool;
    int index;
} wsb_worker;

typedef struct wsb_pool {
    pthread_mutex_t lock; /* the condition variables */
    pthread_cond_t wake, done;
    pthread_mutex_t busy; /* one product at a time */
    pthread_t *threads;
    wsb_worker *args;
    int workers;
    pid_t pid;
    int64_t spin_ns;
    wsb_job *job;
    /* atomics: (generation << 8) | engaged workers, the engaged workers
     * still working, sleeping workers, a waiting caller, the stop flag */
    uint64_t ticket;
    int active, sleepers, caller_waiting, stop;
} wsb_pool;

static void cpu_relax(void)
{
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield");
#endif
}

static int64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

/* Spins until cond(pool, arg) or spin_ns pass; returns cond(pool, arg). */
static int spin_until(wsb_pool *pool, int (*cond)(wsb_pool *, void *), void *arg)
{
    int64_t start = 0;
    unsigned int round;
    for (round = 0;; round++) {
        if (cond(pool, arg))
            return 1;
        cpu_relax();
        if ((round & 63) == 63) {
            int64_t now = now_ns();
            if (!start)
                start = now;
            else if (now - start >= pool->spin_ns)
                return cond(pool, arg);
        }
    }
}

static int new_ticket(wsb_pool *pool, void *seen)
{
    return WSB_LOAD(&pool->ticket) != *(uint64_t *)seen || WSB_LOAD(&pool->stop);
}

static void *worker_main(void *arg)
{
    wsb_worker *self = (wsb_worker *)arg;
    wsb_pool *pool = self->pool;
    uint64_t seen = 0, ticket;
    for (;;) {
        if (!spin_until(pool, new_ticket, &seen)) {
            pthread_mutex_lock(&pool->lock);
            WSB_ADD_FETCH(&pool->sleepers, 1);
            /* the caller stores the ticket, then reads sleepers: one of the
             * two sees the other (sequentially consistent atomics) */
            while (!new_ticket(pool, &seen))
                pthread_cond_wait(&pool->wake, &pool->lock);
            WSB_ADD_FETCH(&pool->sleepers, -1);
            pthread_mutex_unlock(&pool->lock);
        }
        if (WSB_LOAD(&pool->stop))
            return NULL;
        seen = ticket = WSB_LOAD(&pool->ticket);
        if ((int)(ticket & 0xff) <= self->index)
            continue; /* not needed for this product */
        /* engaged: the caller waits for this worker, so the job stays valid */
        run_job(pool->job);
        if (WSB_ADD_FETCH(&pool->active, -1) == 0 && WSB_LOAD(&pool->caller_waiting)) {
            pthread_mutex_lock(&pool->lock);
            pthread_cond_signal(&pool->done);
            pthread_mutex_unlock(&pool->lock);
        }
    }
}

static int workers_done(wsb_pool *pool, void *arg)
{
    (void)arg;
    return WSB_LOAD(&pool->active) == 0;
}

/* Runs the job with the calling thread and up to blocks - 1 workers; returns
 * when every engaged worker has finished with it. */
static void pool_run(wsb_pool *pool, wsb_job *job, int64_t blocks)
{
    int engaged = blocks - 1 < pool->workers ? (int)(blocks - 1) : pool->workers;
    uint64_t generation = (WSB_LOAD(&pool->ticket) >> 8) + 1;
    WSB_STORE(&pool->active, engaged);
    pool->job = job;
    WSB_STORE(&pool->ticket, (generation << 8) | (uint64_t)engaged);
    if (WSB_LOAD(&pool->sleepers)) {
        pthread_mutex_lock(&pool->lock);
        pthread_cond_broadcast(&pool->wake);
        pthread_mutex_unlock(&pool->lock);
    }
    run_job(job);
    if (!spin_until(pool, workers_done, NULL)) {
        pthread_mutex_lock(&pool->lock);
        WSB_STORE(&pool->caller_waiting, 1);
        while (WSB_LOAD(&pool->active))
            pthread_cond_wait(&pool->done, &pool->lock);
        WSB_STORE(&pool->caller_waiting, 0);
        pthread_mutex_unlock(&pool->lock);
    }
}

static void stop_workers(wsb_pool *pool, int count)
{
    int index;
    pthread_mutex_lock(&pool->lock);
    WSB_STORE(&pool->stop, 1);
    pthread_cond_broadcast(&pool->wake);
    pthread_mutex_unlock(&pool->lock);
    for (index = 0; index < count; index++)
        pthread_join(pool->threads[index], NULL);
}

static void free_pool(wsb_pool *pool)
{
    pthread_mutex_destroy(&pool->lock);
    pthread_mutex_destroy(&pool->busy);
    pthread_cond_destroy(&pool->wake);
    pthread_cond_destroy(&pool->done);
    free(pool->threads);
    free(pool->args);
    free(pool);
}

void *wsb_pool_create(int threads, int64_t spin_ns)
{
    wsb_pool *pool;
    sigset_t all, saved;
    int index, wanted = threads - 1;
    if (wanted < 1)
        return NULL;
    if (wanted > WSB_MAX_WORKERS)
        wanted = WSB_MAX_WORKERS;
    pool = (wsb_pool *)calloc(1, sizeof *pool);
    if (!pool)
        return NULL;
    pool->threads = (pthread_t *)calloc((size_t)wanted, sizeof *pool->threads);
    pool->args = (wsb_worker *)calloc((size_t)wanted, sizeof *pool->args);
    if (!pool->threads || !pool->args) {
        free(pool->threads);
        free(pool->args);
        free(pool);
        return NULL;
    }
    if (pthread_mutex_init(&pool->lock, NULL)) {
        free(pool->threads);
        free(pool->args);
        free(pool);
        return NULL;
    }
    if (pthread_mutex_init(&pool->busy, NULL)) {
        pthread_mutex_destroy(&pool->lock);
        free(pool->threads);
        free(pool->args);
        free(pool);
        return NULL;
    }
    if (pthread_cond_init(&pool->wake, NULL)) {
        pthread_mutex_destroy(&pool->busy);
        pthread_mutex_destroy(&pool->lock);
        free(pool->threads);
        free(pool->args);
        free(pool);
        return NULL;
    }
    if (pthread_cond_init(&pool->done, NULL)) {
        pthread_cond_destroy(&pool->wake);
        pthread_mutex_destroy(&pool->busy);
        pthread_mutex_destroy(&pool->lock);
        free(pool->threads);
        free(pool->args);
        free(pool);
        return NULL;
    }
    pool->pid = getpid();
    pool->spin_ns = spin_ns > 0 ? spin_ns : 0;
    /* the workers block every signal: they never run Python code */
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &saved);
    for (index = 0; index < wanted; index++) {
        pool->args[index].pool = pool;
        pool->args[index].index = index;
        if (pthread_create(&pool->threads[index], NULL, worker_main, &pool->args[index]))
            break; /* fewer threads */
    }
    pthread_sigmask(SIG_SETMASK, &saved, NULL);
    pool->workers = index;
    if (!index) {
        free_pool(pool);
        return NULL;
    }
    return pool;
}

/* Threads that work on a product: the workers and the calling thread. */
int wsb_pool_threads(void *handle)
{
    return handle ? ((wsb_pool *)handle)->workers + 1 : 1;
}

/* Waits for the product in progress, stops and joins the workers and frees
 * the pool. Does nothing in a child process after fork(). The caller makes
 * sure no other call uses the pool during or after this one. */
void wsb_pool_destroy(void *handle)
{
    wsb_pool *pool = (wsb_pool *)handle;
    if (!pool || getpid() != pool->pid)
        return;
    pthread_mutex_lock(&pool->busy);
    stop_workers(pool, pool->workers);
    pthread_mutex_unlock(&pool->busy);
    free_pool(pool);
}

/* Runs `job` (of `blocks` blocks) on the pool when it is free and there are
 * at least two blocks, else in the calling thread alone. */
static void run_product(void *handle, wsb_job *job, int64_t blocks)
{
    wsb_pool *pool = (wsb_pool *)handle;
    if (pool && blocks >= 2 && getpid() == pool->pid && !pthread_mutex_trylock(&pool->busy)) {
        pool_run(pool, job, blocks);
        pthread_mutex_unlock(&pool->busy);
        return;
    }
    job->block = job->rows; /* one block: the plain kernels over every row */
    run_job(job);
}

#else /* no pool: the products run in the calling thread */

void *wsb_pool_create(int threads, int64_t spin_ns)
{
    (void)threads;
    (void)spin_ns;
    return NULL;
}

int wsb_pool_threads(void *handle)
{
    (void)handle;
    return 1;
}

void wsb_pool_destroy(void *handle)
{
    (void)handle;
}

static void run_product(void *handle, wsb_job *job, int64_t blocks)
{
    (void)handle;
    (void)blocks;
    job->block = job->rows;
    run_job(job);
}

#endif

/* Rows (items) per block of about block_macs multiply-adds, at least one;
 * *blocks receives the number of blocks. */
static int64_t rows_per_block(int64_t rows, int64_t macs_per_row, int64_t block_macs,
                              int64_t *blocks)
{
    int64_t block = macs_per_row > 0 ? block_macs / macs_per_row : rows;
    if (block < 1)
        block = 1;
    *blocks = rows ? (rows + block - 1) / block : 0;
    return block;
}

/*
 * The parts of a matrix of `rows` rows: part p starts at parts[p] (any
 * address: the kernels read the weights byte by byte or with unaligned
 * loads, except F32 and F64, which need their natural alignment) and holds
 * the rows [part_ends[p - 1], part_ends[p]), from 0 for the first part. The
 * ends must rise strictly to `rows` (a matrix of no rows reads nothing).
 * One part is a contiguous matrix; more let a matrix stacked from separate
 * tensors (fused products) use each tensor where it already is, in a
 * memory-mapped file for one. Returns 0 or -1.
 */
static int check_parts(int dtype, const void *const *parts, const int64_t *part_ends,
                       int64_t part_count, int64_t rows)
{
    int64_t p, previous = 0;
    uintptr_t align = dtype == WSB_F64 ? sizeof(double) : dtype == WSB_F32 ? sizeof(float) : 1;
    if (part_count < 1 || !parts || !part_ends)
        return -1;
    if (!rows) /* nothing to read */
        return 0;
    for (p = 0; p < part_count; p++) {
        if (!parts[p] || part_ends[p] <= previous || ((uintptr_t)parts[p] & (align - 1)))
            return -1;
        previous = part_ends[p];
    }
    return previous == rows ? 0 : -1;
}

/*
 * wsb_matvec of every row of the matrix in parts (see check_parts), on the
 * pool (NULL: the calling thread) in blocks of about block_macs
 * multiply-adds; a product of fewer than two blocks runs in the calling
 * thread. Returns 0, or -1 like wsb_matvec or for bad parts.
 */
int wsb_pool_matvec(void *handle, int simd, int dtype, const void *const *parts,
                    const int64_t *part_ends, int64_t part_count, const double *x,
                    const double *bias, double *out, int64_t rows, int64_t cols,
                    int64_t block_macs)
{
    wsb_job job;
    int64_t blocks;
    if (check_matvec(simd, dtype, parts, x, out, rows, cols, 0, rows)
        || check_parts(dtype, parts, part_ends, part_count, rows))
        return -1;
    memset(&job, 0, sizeof job);
    job.kind = WSB_JOB_MATVEC;
    job.simd = simd;
    job.dtype = dtype;
    job.parts = (const unsigned char *const *)parts;
    job.part_ends = part_ends;
    job.x = x;
    job.count = 1;
    job.bias = bias;
    job.out = out;
    job.rows = rows;
    job.cols = cols;
    job.block = rows_per_block(rows, cols, block_macs, &blocks);
    run_product(handle, &job, blocks);
    return 0;
}

/* wsb_matmul of every row of the matrix in parts, split like
 * wsb_pool_matvec. Returns 0, or -1 like wsb_matmul or for bad parts. */
int wsb_pool_matmul(void *handle, int simd, int dtype, const void *const *parts,
                    const int64_t *part_ends, int64_t part_count, const double *xs,
                    int64_t count, const double *bias, double *out, int64_t rows, int64_t cols,
                    int64_t block_macs)
{
    wsb_job job;
    int64_t blocks;
    if (check_matmul(simd, dtype, parts, xs, count, out, rows, cols, 0, rows)
        || check_parts(dtype, parts, part_ends, part_count, rows))
        return -1;
    if (count == 0 || rows == 0)
        return 0;
    memset(&job, 0, sizeof job);
    job.kind = WSB_JOB_MATMUL;
    job.simd = simd;
    job.dtype = dtype;
    job.parts = (const unsigned char *const *)parts;
    job.part_ends = part_ends;
    job.x = xs;
    job.count = count;
    job.bias = bias;
    job.out = out;
    job.rows = rows;
    job.cols = cols;
    job.block = rows_per_block(rows, cols * count, block_macs, &blocks);
    run_product(handle, &job, blocks);
    return WSB_LOAD(&job.failed) ? -1 : 0;
}

/*
 * The fast product (see "Fast mode"): out[v * rows + r] = row r of w times
 * xs[v] with int8 activations, for the block dtypes only, split like
 * wsb_pool_matmul (the matrix in parts). Returns 0, -1 for bad arguments (or
 * a plain dtype) or -2 for no memory.
 */
int wsb_pool_matmul_q8(void *handle, int simd, int dtype, const void *const *parts,
                       const int64_t *part_ends, int64_t part_count, const double *xs,
                       int64_t count, const double *bias, double *out, int64_t rows,
                       int64_t cols, int64_t block_macs)
{
    wsb_job job;
    wsb_q8 act;
    int64_t blocks, v, size = block_size(dtype);
    int failed;
    if (!size || check_matmul(simd, dtype, parts, xs, count, out, rows, cols, 0, rows)
        || check_parts(dtype, parts, part_ends, part_count, rows))
        return -1;
    if (count == 0 || rows == 0)
        return 0;
    act.block = size;
    act.q = (signed char *)malloc((size_t)(count * cols) + 1);
    act.d = (double *)malloc(sizeof(double) * (size_t)(count * (cols / size)) + 1);
    act.bsum = (int16_t *)malloc(sizeof(int16_t) * (size_t)(count * (cols / 16)) + 1);
    if (!act.q || !act.d || !act.bsum) {
        free(act.q);
        free(act.d);
        free(act.bsum);
        return -2;
    }
    for (v = 0; v < count; v++)
        quantize_q8(xs + v * cols, cols, size, act.q + v * cols, act.d + v * (cols / size),
                    act.bsum + v * (cols / 16));
    memset(&job, 0, sizeof job);
    job.kind = WSB_JOB_Q8;
    job.simd = simd;
    job.dtype = dtype;
    job.parts = (const unsigned char *const *)parts;
    job.part_ends = part_ends;
    job.act = &act;
    job.count = count;
    job.bias = bias;
    job.out = out;
    job.rows = rows;
    job.cols = cols;
    job.block = rows_per_block(rows, cols * count, block_macs, &blocks);
    run_product(handle, &job, blocks);
    failed = WSB_LOAD(&job.failed);
    free(act.q);
    free(act.d);
    free(act.bsum);
    return failed ? -2 : 0;
}

/*
 * wsb_attend_heads of every item (count * kv_heads), split like
 * wsb_pool_matvec by the average multiply-adds of an item. Every query must
 * attend at least one position (0 <= starts[j] < lengths[j]). Returns 0, -1
 * for bad arguments or -2 for no memory, like wsb_attend_heads.
 */
int wsb_pool_attend_heads(void *handle, const double *q, const double *const *keys,
                          const double *const *values, double *out, int64_t count,
                          int64_t heads, int64_t kv_heads, int64_t head_dim,
                          const int64_t *starts, const int64_t *lengths, double scale,
                          double softcap, int64_t block_macs)
{
    wsb_job job;
    int64_t query, blocks, items, spans = 0, longest = 1;
    if (check_attend_heads(q, keys, values, out, count, heads, kv_heads, head_dim, starts,
                           lengths))
        return -1;
    for (query = 0; query < count; query++) {
        int64_t span = lengths[query] - starts[query];
        if (starts[query] < 0 || span < 1)
            return -1;
        if (span > longest)
            longest = span;
        spans += span;
    }
    items = count * kv_heads;
    memset(&job, 0, sizeof job);
    job.kind = WSB_JOB_ATTEND;
    job.x = q;
    job.out = out;
    job.rows = items;
    job.keys = keys;
    job.values = values;
    job.heads = heads;
    job.kv_heads = kv_heads;
    job.head_dim = head_dim;
    job.longest = longest;
    job.starts = starts;
    job.lengths = lengths;
    job.scale = scale;
    job.softcap = softcap;
    /* scores and weighted values: 2 * head_dim multiply-adds per query head
     * and position */
    job.block = rows_per_block(items, 2 * heads * head_dim * spans / items, block_macs,
                               &blocks);
    run_product(handle, &job, blocks);
    return WSB_LOAD(&job.failed) ? -2 : 0;
}
