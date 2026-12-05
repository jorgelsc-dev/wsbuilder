/*
 * Native kernels of wsbuilder.accel, compiled on demand with the system C
 * compiler (see accel.py) and loaded with ctypes. Plain C99, libm only.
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
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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

#define WSB_ABI_VERSION 6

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
#endif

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
            acc8(&lo, &hi, _mm256_loadu_ps(values + k), xs + k);
    }
    store8(acc, lo, hi);
    return sum8(acc);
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
    for (r = row_start; r < row_end; r++) {
        const unsigned char *row = base + stride * r;
        double value;
        switch (dtype) {
        case WSB_F32: value = dot_f32_avx2((const float *)row, x, cols); break;
        case WSB_F64: value = dot_f64_avx2((const double *)row, x, cols); break;
        case WSB_F16: value = dot_f16_avx2(row, x, cols); break;
        case WSB_BF16: value = dot_bf16_avx2(row, x, cols); break;
        case WSB_Q8_0: value = dot_q8_0_avx2(row, x, cols); break;
        case WSB_Q4_0: value = dot_q4_0_avx2(row, x, cols); break;
        default: value = dot_blocks_avx2(row, x, cols, size, bytes, decode); break;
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
int wsb_matvec(int simd, int dtype, const void *weights, const double *x, const double *bias,
               double *out, int64_t rows, int64_t cols, int64_t row_start, int64_t row_end)
{
    const unsigned char *base = (const unsigned char *)weights;
    int64_t stride = row_bytes(dtype, cols);
    int64_t r;
    if (stride < 0 || row_start < 0 || row_end > rows || row_start > row_end || !f16_ready
        || !weights || !x || !out || simd < WSB_SIMD_NONE || simd > simd_supported)
        return -1;
    if (block_size(dtype) && cols % block_size(dtype))
        return -1;
#ifdef WSB_X86_SIMD
    if (simd == WSB_SIMD_AVX2) {
        matvec_avx2(dtype, base, stride, x, bias, out, cols, row_start, row_end);
        return 0;
    }
#endif
    for (r = row_start; r < row_end; r++) {
        const unsigned char *row = base + stride * r;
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
int wsb_matmul(int simd, int dtype, const void *weights, const double *xs, int64_t count,
               const double *bias, double *out, int64_t rows, int64_t cols,
               int64_t row_start, int64_t row_end)
{
    const unsigned char *base = (const unsigned char *)weights;
    int64_t stride = row_bytes(dtype, cols);
    double *decoded = NULL;
    double result[WSB_GROUP];
    int64_t r, v;
    int k;
    if (stride < 0 || count < 0 || row_start < 0 || row_end > rows || row_start > row_end
        || !f16_ready || !weights || (count && (!xs || !out)) || simd < WSB_SIMD_NONE
        || simd > simd_supported)
        return -1;
    if (block_size(dtype) && cols % block_size(dtype))
        return -1;
    if (count == 0 || row_start == row_end)
        return 0;
    if (dtype != WSB_F64) {
        decoded = (double *)malloc(sizeof(double) * (size_t)(cols > 0 ? cols : 1));
        if (!decoded)
            return -1;
    }
    for (r = row_start; r < row_end; r++) {
        const double *w = (const double *)(base + stride * r);
        if (decoded) {
#ifdef WSB_X86_SIMD
            if (simd == WSB_SIMD_AVX2)
                decode_row_avx2(dtype, base + stride * r, decoded, cols);
            else
#endif
                decode_row(dtype, base + stride * r, decoded, cols);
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
 * Attention of a whole layer in one call (ABI 6): `count` queries (a prompt
 * batch, or one token) over the `kv_heads` KV heads of the cache. Work item
 * w = query * kv_heads + KV head; items [item_start, item_end) are computed,
 * each by wsb_attend (one query, the `group` query heads of one KV head), so
 * the arithmetic and its order are those of one wsb_attend call per query
 * and KV head, and disjoint ranges can run on different threads.
 *   q, out:          count x heads x head_dim
 *   keys[h]/values[h]: the cache rows of KV head h, head_dim values per position
 *   query j attends positions [starts[j], lengths[j]) (causal mask, window).
 */
int wsb_attend_heads(const double *q, const double *const *keys, const double *const *values,
                     double *out, int64_t count, int64_t heads, int64_t kv_heads,
                     int64_t head_dim, const int64_t *starts, const int64_t *lengths,
                     double scale, double softcap, int64_t item_start, int64_t item_end)
{
    int64_t group, item, longest = 1;
    double *scores;
    int code = 0;
    if (count < 1 || heads < 1 || kv_heads < 1 || heads % kv_heads || head_dim < 1
        || item_start < 0 || item_start > item_end || item_end > count * kv_heads
        || !q || !keys || !values || !out || !starts || !lengths)
        return -1;
    group = heads / kv_heads;
    for (item = item_start; item < item_end; item++) {
        int64_t query = item / kv_heads;
        int64_t span = lengths[query] - starts[query];
        if (span > longest)
            longest = span;
    }
    scores = malloc((size_t)longest * sizeof *scores);
    if (!scores)
        return -2;
    for (item = item_start; item < item_end && !code; item++) {
        int64_t query = item / kv_heads;
        int64_t head = item % kv_heads;
        int64_t offset = (query * heads + head * group) * head_dim;
        code = wsb_attend(q + offset, keys[head], values[head], out + offset, scores, group,
                          head_dim, starts[query], lengths[query], scale, softcap);
    }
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
