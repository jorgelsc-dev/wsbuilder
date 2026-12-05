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
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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

#define WSB_ABI_VERSION 3

static float f16_table[65536];
static int f16_ready = 0;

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

/* Fills the half-float table; call once before the kernels (not thread-safe). */
void wsb_init(void)
{
    uint32_t index;
    if (f16_ready)
        return;
    for (index = 0; index < 65536u; index++)
        f16_table[index] = half_to_float((uint16_t)index);
    f16_ready = 1;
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

/*
 * out[r] = dot(row r of w, x) (+ bias[r]) for rows [row_start, row_end).
 * bias may be NULL. Returns 0, or -1 for an unknown dtype or bad arguments.
 */
int wsb_matvec(int dtype, const void *weights, const double *x, const double *bias,
               double *out, int64_t rows, int64_t cols, int64_t row_start, int64_t row_end)
{
    const unsigned char *base = (const unsigned char *)weights;
    int64_t stride = row_bytes(dtype, cols);
    int64_t r;
    if (stride < 0 || row_start < 0 || row_end > rows || row_start > row_end || !f16_ready
        || !weights || !x || !out)
        return -1;
    if (block_size(dtype) && cols % block_size(dtype))
        return -1;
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

/*
 * out[v * rows + r] = dot(row r of w, xs[v]) (+ bias[r]) for the `count`
 * vectors xs[v] = xs + v * cols and rows [row_start, row_end): wsb_matvec of
 * each vector, bit for bit. bias may be NULL. Returns 0, or -1 for an unknown
 * dtype, bad arguments or no memory.
 */
int wsb_matmul(int dtype, const void *weights, const double *xs, int64_t count,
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
        || !f16_ready || !weights || (count && (!xs || !out)))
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
            decode_row(dtype, base + stride * r, decoded, cols);
            w = decoded;
        }
        for (v = 0; v < count; v += WSB_GROUP) {
            int64_t group = count - v < WSB_GROUP ? count - v : WSB_GROUP;
            const double *x = xs + v * cols;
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
