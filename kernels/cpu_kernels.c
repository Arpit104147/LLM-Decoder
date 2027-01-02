/*
 * Fused C11 + OpenMP + AVX2/AVX-VNNI Quantized Linear Kernels for LLM-Decoder (kernels/cpu_kernels.c).
 *
 * Supports the 4 dominant GGUF weight formats directly on raw memory-mapped bytes (ZERO FP32 base cache):
 *   - Q4_0 (block  32,  18 B)  fwd + bwd_x
 *   - Q8_0 (block  32,  34 B)  fwd + bwd_x
 *   - Q4_K (block 256, 144 B)  fwd + bwd_x
 *   - Q6_K (block 256, 210 B)  fwd + bwd_x
 *
 * Hybrid P/E-core safe OpenMP scheduling: schedule(guided, 4) across rows.
 */
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <immintrin.h>
#include <omp.h>

static inline float fp16_to_fp32(uint16_t h) {
#ifdef __F16C__
    return _cvtsh_ss(h);
#else
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            out = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
#endif
}

static inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline int32_t dot_u8_i8_32(__m256i wu, __m256i xi) {
#ifdef __AVXVNNI__
    __m256i d32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, xi);
#else
    __m256i d16 = _mm256_maddubs_epi16(wu, xi);
    __m256i d32 = _mm256_madd_epi16(d16, _mm256_set1_epi16(1));
#endif
    return hsum_epi32_avx2(d32);
}

static inline int32_t dot_i8_i8_32(__m256i a, __m256i b) {
    /* Exact signed int8 x int8 via sign trick: |a| is unsigned in [0, 127], sign(b, a) flips b when a < 0 */
    __m256i abs_a = _mm256_sign_epi8(a, a);
    __m256i sb = _mm256_sign_epi8(b, a);
    return dot_u8_i8_32(abs_a, sb);
}

static inline void fmadd_u8_bias8_32(float *dst, __m256i wu, float scale, float bias) {
    /* dst[0..31] += scale * (float)wu[0..31] + bias */
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256 vbias = _mm256_set1_ps(bias);
    __m128i lo128 = _mm256_castsi256_si128(wu);
    __m128i hi128 = _mm256_extracti128_si256(wu, 1);

    __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo128));
    __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo128, 8)));
    __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi128));
    __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi128, 8)));

    _mm256_storeu_ps(dst + 0,  _mm256_add_ps(_mm256_loadu_ps(dst + 0),  _mm256_fmadd_ps(vscale, f0, vbias)));
    _mm256_storeu_ps(dst + 8,  _mm256_add_ps(_mm256_loadu_ps(dst + 8),  _mm256_fmadd_ps(vscale, f1, vbias)));
    _mm256_storeu_ps(dst + 16, _mm256_add_ps(_mm256_loadu_ps(dst + 16), _mm256_fmadd_ps(vscale, f2, vbias)));
    _mm256_storeu_ps(dst + 24, _mm256_add_ps(_mm256_loadu_ps(dst + 24), _mm256_fmadd_ps(vscale, f3, vbias)));
}

static inline void fmadd_i8_32(float *dst, __m256i wi, float scale) {
    const __m256 vscale = _mm256_set1_ps(scale);
    __m128i lo128 = _mm256_castsi256_si128(wi);
    __m128i hi128 = _mm256_extracti128_si256(wi, 1);

    __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128));
    __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo128, 8)));
    __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128));
    __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi128, 8)));

    _mm256_storeu_ps(dst + 0,  _mm256_fmadd_ps(vscale, f0, _mm256_loadu_ps(dst + 0)));
    _mm256_storeu_ps(dst + 8,  _mm256_fmadd_ps(vscale, f1, _mm256_loadu_ps(dst + 8)));
    _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(vscale, f2, _mm256_loadu_ps(dst + 16)));
    _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(vscale, f3, _mm256_loadu_ps(dst + 24)));
}

typedef struct {
    float d;
    int32_t sum_q;
    int8_t qs[32];
} q8_act_blk;

static q8_act_blk *alloc_q8_acts(const float *X, int M, int K, int n_threads) {
    const int nb = K / 32;
    size_t nbytes = (size_t)M * (size_t)nb * sizeof(q8_act_blk);
    size_t aligned = ((nbytes + 63u) / 64u) * 64u;
    q8_act_blk *Xq = (q8_act_blk *)aligned_alloc(64, aligned ? aligned : 64);
    if (!Xq) return NULL;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int m = 0; m < M; ++m) {
        const float *xrow = X + (size_t)m * K;
        q8_act_blk *orow = Xq + (size_t)m * nb;
        for (int b = 0; b < nb; ++b) {
            const float *xb = xrow + b * 32;
            int non_finite = 0;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float xval = xb[i];
                if (!isfinite(xval)) { non_finite = 1; break; }
                float v = fabsf(xval);
                if (v > amax) amax = v;
            }
            if (non_finite) {
                orow[b].d = NAN;
                orow[b].sum_q = 0;
                memset(orow[b].qs, 0, 32);
                continue;
            }
            float d = amax / 127.0f;
            float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            int32_t sq = 0;
            for (int i = 0; i < 32; ++i) {
                int q = (int)lrintf(xb[i] * id);
                if (q > 127) q = 127;
                else if (q < -127) q = -127;
                orow[b].qs[i] = (int8_t)q;
                sq += q;
            }
            orow[b].d = d;
            orow[b].sum_q = sq;
        }
    }
    return Xq;
}

static inline __m256i unpack_q4_32(const uint8_t *qs16) {
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    __m128i p = _mm_loadu_si128((const __m128i *)qs16);
    __m256i both = _mm256_inserti128_si256(_mm256_castsi128_si256(p), _mm_srli_epi16(p, 4), 1);
    return _mm256_and_si256(both, low_mask);
}

/* ================================================================ Q4_0 */

void q4_0_gemm_fwd(const float *X, const uint8_t *W_q4, float *Y, int M, int N, int K, int n_threads) {
    const int nb = K / 32;
    const size_t row_bytes = (size_t)nb * 18;
    q8_act_blk *Xq = alloc_q8_acts(X, M, K, n_threads);
    if (!Xq) return;

    #pragma omp parallel for num_threads(n_threads) schedule(guided, 4)
    for (int n = 0; n < N; ++n) {
        const uint8_t *wrow = W_q4 + (size_t)n * row_bytes;
        int m0 = 0;
        for (; m0 + 3 < M; m0 += 4) {
            const q8_act_blk *x0 = Xq + (size_t)(m0 + 0) * nb;
            const q8_act_blk *x1 = Xq + (size_t)(m0 + 1) * nb;
            const q8_act_blk *x2 = Xq + (size_t)(m0 + 2) * nb;
            const q8_act_blk *x3 = Xq + (size_t)(m0 + 3) * nb;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const uint8_t *blk = wrow + (size_t)b * 18;
                uint16_t dh;
                memcpy(&dh, blk, 2);
                float dw = fp16_to_fp32(dh);
                __m256i wu = unpack_q4_32(blk + 2);
                if (isnan(x0[b].d)) a0 = NAN;
                else if (!isnan(a0)) {
                    int32_t d0 = dot_u8_i8_32(wu, _mm256_loadu_si256((const __m256i *)x0[b].qs)) - 8 * x0[b].sum_q;
                    a0 += (dw * x0[b].d) * (float)d0;
                }
                if (isnan(x1[b].d)) a1 = NAN;
                else if (!isnan(a1)) {
                    int32_t d1 = dot_u8_i8_32(wu, _mm256_loadu_si256((const __m256i *)x1[b].qs)) - 8 * x1[b].sum_q;
                    a1 += (dw * x1[b].d) * (float)d1;
                }
                if (isnan(x2[b].d)) a2 = NAN;
                else if (!isnan(a2)) {
                    int32_t d2 = dot_u8_i8_32(wu, _mm256_loadu_si256((const __m256i *)x2[b].qs)) - 8 * x2[b].sum_q;
                    a2 += (dw * x2[b].d) * (float)d2;
                }
                if (isnan(x3[b].d)) a3 = NAN;
                else if (!isnan(a3)) {
                    int32_t d3 = dot_u8_i8_32(wu, _mm256_loadu_si256((const __m256i *)x3[b].qs)) - 8 * x3[b].sum_q;
                    a3 += (dw * x3[b].d) * (float)d3;
                }
            }
            Y[(size_t)(m0 + 0) * N + n] = a0;
            Y[(size_t)(m0 + 1) * N + n] = a1;
            Y[(size_t)(m0 + 2) * N + n] = a2;
            Y[(size_t)(m0 + 3) * N + n] = a3;
        }
        for (int m = m0; m < M; ++m) {
            const q8_act_blk *xm = Xq + (size_t)m * nb;
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                if (isnan(xm[b].d)) { acc = NAN; break; }
                const uint8_t *blk = wrow + (size_t)b * 18;
                uint16_t dh;
                memcpy(&dh, blk, 2);
                float dw = fp16_to_fp32(dh);
                __m256i wu = unpack_q4_32(blk + 2);
                __m256i xi = _mm256_loadu_si256((const __m256i *)xm[b].qs);
                int32_t dot = dot_u8_i8_32(wu, xi) - 8 * xm[b].sum_q;
                acc += (dw * xm[b].d) * (float)dot;
            }
            Y[(size_t)m * N + n] = acc;
        }
    }
    free(Xq);
}

static inline void fmadd_u8_bias8_4x32(
    float *dst0, float *dst1, float *dst2, float *dst3,
    int mc, __m256i wu, const float sc[4], const float bi[4]
) {
    /* Unpack 32 uint8 weights -> 4x8 float32 registers ONCE, then FMADD into up to 4 gradient rows! */
    __m128i lo16 = _mm256_castsi256_si128(wu);
    __m128i hi16 = _mm256_extracti128_si256(wu, 1);
    __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo16));
    __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo16, 8)));
    __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi16));
    __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi16, 8)));
    float *dsts[4] = {dst0, dst1, dst2, dst3};
    for (int r = 0; r < mc; ++r) {
        if (sc[r] == 0.0f && bi[r] == 0.0f) continue;
        __m256 vs = _mm256_set1_ps(sc[r]);
        __m256 vb = _mm256_set1_ps(bi[r]);
        float *d = dsts[r];
        _mm256_storeu_ps(d +  0, _mm256_add_ps(_mm256_loadu_ps(d +  0), _mm256_fmadd_ps(w0, vs, vb)));
        _mm256_storeu_ps(d +  8, _mm256_add_ps(_mm256_loadu_ps(d +  8), _mm256_fmadd_ps(w1, vs, vb)));
        _mm256_storeu_ps(d + 16, _mm256_add_ps(_mm256_loadu_ps(d + 16), _mm256_fmadd_ps(w2, vs, vb)));
        _mm256_storeu_ps(d + 24, _mm256_add_ps(_mm256_loadu_ps(d + 24), _mm256_fmadd_ps(w3, vs, vb)));
    }
}

static inline void fmadd_i8_4x32(
    float *dst0, float *dst1, float *dst2, float *dst3,
    int mc, __m256i wi, const float sc[4]
) {
    __m128i lo16 = _mm256_castsi256_si128(wi);
    __m128i hi16 = _mm256_extracti128_si256(wi, 1);
    __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16));
    __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8)));
    __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16));
    __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8)));
    float *dsts[4] = {dst0, dst1, dst2, dst3};
    for (int r = 0; r < mc; ++r) {
        if (sc[r] == 0.0f) continue;
        __m256 vs = _mm256_set1_ps(sc[r]);
        float *d = dsts[r];
        _mm256_storeu_ps(d +  0, _mm256_fmadd_ps(w0, vs, _mm256_loadu_ps(d +  0)));
        _mm256_storeu_ps(d +  8, _mm256_fmadd_ps(w1, vs, _mm256_loadu_ps(d +  8)));
        _mm256_storeu_ps(d + 16, _mm256_fmadd_ps(w2, vs, _mm256_loadu_ps(d + 16)));
        _mm256_storeu_ps(d + 24, _mm256_fmadd_ps(w3, vs, _mm256_loadu_ps(d + 24)));
    }
}

void q4_0_gemm_bwd_x(const float *G, const uint8_t *W_q4, float *dX, int M, int N, int K, int n_threads) {
    const int nb = K / 32;
    const size_t row_bytes = (size_t)nb * 18;
    if (M <= 0 || N <= 0) return;
    const int n_tiles = (M + 3) / 4;
    #pragma omp parallel for num_threads(n_threads) schedule(guided, 1)
    for (int ti = 0; ti < n_tiles; ++ti) {
        int m0 = ti * 4;
        int mc = (m0 + 4 <= M) ? 4 : (M - m0);
        int bad[4] = {0, 0, 0, 0};
        float *dx[4] = {NULL, NULL, NULL, NULL};
        for (int r = 0; r < mc; ++r) {
            dx[r] = dX + (size_t)(m0 + r) * K;
            const float *gr = G + (size_t)(m0 + r) * N;
            for (int n = 0; n < N; ++n) { if (!isfinite(gr[n])) { bad[r] = 1; break; } }
            if (bad[r]) { for (int k = 0; k < K; ++k) dx[r][k] = NAN; }
            else memset(dx[r], 0, (size_t)K * sizeof(float));
        }
        int any_good = 0;
        for (int r = 0; r < mc; ++r) if (!bad[r]) any_good = 1;
        if (!any_good) continue;
        for (int n = 0; n < N; ++n) {
            float gv[4] = {0, 0, 0, 0};
            int nz = 0;
            for (int r = 0; r < mc; ++r) {
                if (!bad[r]) { gv[r] = G[(size_t)(m0 + r) * N + n]; if (gv[r] != 0.0f) nz = 1; }
            }
            if (!nz) continue;
            const uint8_t *wrow = W_q4 + (size_t)n * row_bytes;
            for (int b = 0; b < nb; ++b) {
                const uint8_t *blk = wrow + (size_t)b * 18;
                uint16_t dh; memcpy(&dh, blk, 2);
                float dw = fp16_to_fp32(dh);
                float sc[4], bi[4];
                for (int r = 0; r < mc; ++r) { sc[r] = gv[r] * dw; bi[r] = -8.0f * sc[r]; }
                __m256i wu = unpack_q4_32(blk + 2);
                int off = b * 32;
                fmadd_u8_bias8_4x32(
                    dx[0] ? dx[0] + off : NULL, dx[1] ? dx[1] + off : NULL,
                    dx[2] ? dx[2] + off : NULL, dx[3] ? dx[3] + off : NULL,
                    mc, wu, sc, bi
                );
            }
        }
    }
}

/* ================================================================ Q8_0 (4xM tiled fwd + bwd_x) */

void q8_0_gemm_fwd(const float *X, const uint8_t *W_q8, float *Y, int M, int N, int K, int n_threads) {
    const int nb = K / 32;
    const size_t row_bytes = (size_t)nb * 34;
    q8_act_blk *Xq = alloc_q8_acts(X, M, K, n_threads);
    if (!Xq) return;

    #pragma omp parallel for num_threads(n_threads) schedule(guided, 4)
    for (int n = 0; n < N; ++n) {
        const uint8_t *wrow = W_q8 + (size_t)n * row_bytes;
        int m0 = 0;
        for (; m0 + 3 < M; m0 += 4) {
            const q8_act_blk *x0 = Xq + (size_t)(m0 + 0) * nb;
            const q8_act_blk *x1 = Xq + (size_t)(m0 + 1) * nb;
            const q8_act_blk *x2 = Xq + (size_t)(m0 + 2) * nb;
            const q8_act_blk *x3 = Xq + (size_t)(m0 + 3) * nb;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const uint8_t *blk = wrow + (size_t)b * 34;
                uint16_t dh; memcpy(&dh, blk, 2);
                float dw = fp16_to_fp32(dh);
                __m256i wi = _mm256_loadu_si256((const __m256i *)(blk + 2));
                if (isnan(x0[b].d)) a0 = NAN; else if (!isnan(a0)) a0 += (dw * x0[b].d) * (float)dot_i8_i8_32(wi, _mm256_loadu_si256((const __m256i *)x0[b].qs));
                if (isnan(x1[b].d)) a1 = NAN; else if (!isnan(a1)) a1 += (dw * x1[b].d) * (float)dot_i8_i8_32(wi, _mm256_loadu_si256((const __m256i *)x1[b].qs));
                if (isnan(x2[b].d)) a2 = NAN; else if (!isnan(a2)) a2 += (dw * x2[b].d) * (float)dot_i8_i8_32(wi, _mm256_loadu_si256((const __m256i *)x2[b].qs));
                if (isnan(x3[b].d)) a3 = NAN; else if (!isnan(a3)) a3 += (dw * x3[b].d) * (float)dot_i8_i8_32(wi, _mm256_loadu_si256((const __m256i *)x3[b].qs));
            }
            Y[(size_t)(m0 + 0) * N + n] = a0; Y[(size_t)(m0 + 1) * N + n] = a1;
            Y[(size_t)(m0 + 2) * N + n] = a2; Y[(size_t)(m0 + 3) * N + n] = a3;
        }
        for (int m = m0; m < M; ++m) {
            const q8_act_blk *xm = Xq + (size_t)m * nb;
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                if (isnan(xm[b].d)) { acc = NAN; break; }
                const uint8_t *blk = wrow + (size_t)b * 34;
                uint16_t dh; memcpy(&dh, blk, 2);
                acc += (fp16_to_fp32(dh) * xm[b].d) * (float)dot_i8_i8_32(_mm256_loadu_si256((const __m256i *)(blk + 2)), _mm256_loadu_si256((const __m256i *)xm[b].qs));
            }
            Y[(size_t)m * N + n] = acc;
        }
    }
    free(Xq);
}

void q8_0_gemm_bwd_x(const float *G, const uint8_t *W_q8, float *dX, int M, int N, int K, int n_threads) {
    const int nb = K / 32;
    const size_t row_bytes = (size_t)nb * 34;
    if (M <= 0 || N <= 0) return;
    const int n_tiles = (M + 3) / 4;
    #pragma omp parallel for num_threads(n_threads) schedule(guided, 1)
    for (int ti = 0; ti < n_tiles; ++ti) {
        int m0 = ti * 4;
        int mc = (m0 + 4 <= M) ? 4 : (M - m0);
        int bad[4] = {0, 0, 0, 0};
        float *dx[4] = {NULL, NULL, NULL, NULL};
        for (int r = 0; r < mc; ++r) {
            dx[r] = dX + (size_t)(m0 + r) * K;
            const float *gr = G + (size_t)(m0 + r) * N;
            for (int n = 0; n < N; ++n) { if (!isfinite(gr[n])) { bad[r] = 1; break; } }
            if (bad[r]) { for (int k = 0; k < K; ++k) dx[r][k] = NAN; }
            else memset(dx[r], 0, (size_t)K * sizeof(float));
        }
        int any_good = 0;
        for (int r = 0; r < mc; ++r) if (!bad[r]) any_good = 1;
        if (!any_good) continue;
        for (int n = 0; n < N; ++n) {
            float gv[4] = {0, 0, 0, 0};
            int nz = 0;
            for (int r = 0; r < mc; ++r) {
                if (!bad[r]) { gv[r] = G[(size_t)(m0 + r) * N + n]; if (gv[r] != 0.0f) nz = 1; }
            }
            if (!nz) continue;
            const uint8_t *wrow = W_q8 + (size_t)n * row_bytes;
            for (int b = 0; b < nb; ++b) {
                const uint8_t *blk = wrow + (size_t)b * 34;
                uint16_t dh; memcpy(&dh, blk, 2);
                float dw = fp16_to_fp32(dh);
                float sc[4];
                for (int r = 0; r < mc; ++r) sc[r] = gv[r] * dw;
                __m256i wi = _mm256_loadu_si256((const __m256i *)(blk + 2));
                int off = b * 32;
                fmadd_i8_4x32(
                    dx[0] ? dx[0] + off : NULL, dx[1] ? dx[1] + off : NULL,
                    dx[2] ? dx[2] + off : NULL, dx[3] ? dx[3] + off : NULL,
                    mc, wi, sc
                );
            }
        }
    }
}

/* ================================================================ Q4_K (super-block 256, 144 B) */

static inline void unpack_q4k_scales(const uint8_t *sc12, uint8_t sc[8], uint8_t mn[8]) {
    for (int j = 0; j < 4; ++j) {
        sc[j] = sc12[j] & 63u;
        mn[j] = sc12[j + 4] & 63u;
    }
    for (int j = 4; j < 8; ++j) {
        sc[j] = (uint8_t)((sc12[j + 4] & 0x0Fu) | ((sc12[j - 4] >> 6) << 4));
        mn[j] = (uint8_t)((sc12[j + 4] >> 4)    | ((sc12[j]     >> 6) << 4));
    }
}

void q4_k_gemm_fwd(const float *X, const uint8_t *W_q4k, float *Y, int M, int N, int K, int n_threads) {
    const int nsb = K / 256;
    const int nb32 = K / 32;
    const size_t row_bytes = (size_t)nsb * 144;
    q8_act_blk *Xq = alloc_q8_acts(X, M, K, n_threads);
    if (!Xq) return;

    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    #pragma omp parallel for num_threads(n_threads) schedule(guided, 4)
    for (int n = 0; n < N; ++n) {
        const uint8_t *wrow = W_q4k + (size_t)n * row_bytes;
        for (int m = 0; m < M; ++m) {
            const q8_act_blk *xm = Xq + (size_t)m * nb32;
            float acc = 0.0f;
            for (int sb = 0; sb < nsb; ++sb) {
                const uint8_t *blk = wrow + (size_t)sb * 144;
                uint16_t dh, dmh;
                memcpy(&dh, blk, 2);
                memcpy(&dmh, blk + 2, 2);
                float d = fp16_to_fp32(dh);
                float dmin = fp16_to_fp32(dmh);
                uint8_t sc[8], mn[8];
                unpack_q4k_scales(blk + 4, sc, mn);
                const uint8_t *qs = blk + 16;
                for (int c = 0; c < 4; ++c) {
                    const q8_act_blk *x0 = &xm[sb * 8 + c * 2];
                    const q8_act_blk *x1 = &xm[sb * 8 + c * 2 + 1];
                    if (isnan(x0->d) || isnan(x1->d)) { acc = NAN; sb = nsb; break; }
                    __m256i raw = _mm256_loadu_si256((const __m256i *)(qs + c * 32));
                    __m256i q_lo = _mm256_and_si256(raw, low_mask);
                    __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), low_mask);
                    int32_t dot0 = dot_u8_i8_32(q_lo, _mm256_loadu_si256((const __m256i *)x0->qs));
                    int32_t dot1 = dot_u8_i8_32(q_hi, _mm256_loadu_si256((const __m256i *)x1->qs));
                    acc += x0->d * (d * (float)sc[c * 2]     * (float)dot0 - dmin * (float)mn[c * 2]     * (float)x0->sum_q);
                    acc += x1->d * (d * (float)sc[c * 2 + 1] * (float)dot1 - dmin * (float)mn[c * 2 + 1] * (float)x1->sum_q);
                }
            }
            Y[(size_t)m * N + n] = acc;
        }
    }
    free(Xq);
}

void q4_k_gemm_bwd_x(const float *G, const uint8_t *W_q4k, float *dX, int M, int N, int K, int n_threads) {
    const int nsb = K / 256;
    const size_t row_bytes = (size_t)nsb * 144;
    if (M <= 0 || N <= 0) return;
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const int n_tiles = (M + 3) / 4;
    #pragma omp parallel for num_threads(n_threads) schedule(guided, 1)
    for (int ti = 0; ti < n_tiles; ++ti) {
        int m0 = ti * 4;
        int mc = (m0 + 4 <= M) ? 4 : (M - m0);
        int bad[4] = {0, 0, 0, 0};
        float *dx[4] = {NULL, NULL, NULL, NULL};
        for (int r = 0; r < mc; ++r) {
            dx[r] = dX + (size_t)(m0 + r) * K;
            const float *gr = G + (size_t)(m0 + r) * N;
            for (int n = 0; n < N; ++n) { if (!isfinite(gr[n])) { bad[r] = 1; break; } }
            if (bad[r]) { for (int k = 0; k < K; ++k) dx[r][k] = NAN; }
            else memset(dx[r], 0, (size_t)K * sizeof(float));
        }
        int any_good = 0;
        for (int r = 0; r < mc; ++r) if (!bad[r]) any_good = 1;
        if (!any_good) continue;
        for (int n = 0; n < N; ++n) {
            float gv[4] = {0, 0, 0, 0};
            int nz = 0;
            for (int r = 0; r < mc; ++r) {
                if (!bad[r]) { gv[r] = G[(size_t)(m0 + r) * N + n]; if (gv[r] != 0.0f) nz = 1; }
            }
            if (!nz) continue;
            const uint8_t *wrow = W_q4k + (size_t)n * row_bytes;
            for (int sb = 0; sb < nsb; ++sb) {
                const uint8_t *blk = wrow + (size_t)sb * 144;
                uint16_t dh, dmh;
                memcpy(&dh, blk, 2); memcpy(&dmh, blk + 2, 2);
                float d_base = fp16_to_fp32(dh), dmin_base = fp16_to_fp32(dmh);
                uint8_t sc[8], mn[8];
                unpack_q4k_scales(blk + 4, sc, mn);
                const uint8_t *qs = blk + 16;
                for (int c = 0; c < 4; ++c) {
                    __m256i raw = _mm256_loadu_si256((const __m256i *)(qs + c * 32));
                    __m256i q_lo = _mm256_and_si256(raw, low_mask);
                    __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), low_mask);
                    float s0[4], b0[4], s1[4], b1[4];
                    for (int r = 0; r < mc; ++r) {
                        s0[r] = gv[r] * d_base * (float)sc[c * 2];
                        b0[r] = -gv[r] * dmin_base * (float)mn[c * 2];
                        s1[r] = gv[r] * d_base * (float)sc[c * 2 + 1];
                        b1[r] = -gv[r] * dmin_base * (float)mn[c * 2 + 1];
                    }
                    int o0 = sb * 256 + c * 64, o1 = o0 + 32;
                    fmadd_u8_bias8_4x32(
                        dx[0] ? dx[0] + o0 : NULL, dx[1] ? dx[1] + o0 : NULL,
                        dx[2] ? dx[2] + o0 : NULL, dx[3] ? dx[3] + o0 : NULL,
                        mc, q_lo, s0, b0
                    );
                    fmadd_u8_bias8_4x32(
                        dx[0] ? dx[0] + o1 : NULL, dx[1] ? dx[1] + o1 : NULL,
                        dx[2] ? dx[2] + o1 : NULL, dx[3] ? dx[3] + o1 : NULL,
                        mc, q_hi, s1, b1
                    );
                }
            }
        }
    }
}

/* ================================================================ Q6_K (super-block 256, 210 B) */

static inline float hsum_ps_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x1));
    return _mm_cvtss_f32(s);
}

static inline void unpack_q6_k_sb(const uint8_t *blk, float *w256) {
    const uint8_t *ql = blk;
    const uint8_t *qh = blk + 128;
    const int8_t *sc = (const int8_t *)(blk + 192);
    uint16_t dh;
    memcpy(&dh, blk + 208, 2);
    const float d = fp16_to_fp32(dh);
    for (int half = 0; half < 2; ++half) {
        const uint8_t *ql0 = ql + half * 64;
        const uint8_t *qh0 = qh + half * 32;
        const int8_t *sc0 = sc + half * 8;
        float *w0 = w256 + half * 128;
        for (int l = 0; l < 32; ++l) {
            int is = l >> 4;
            float ds0 = d * (float)sc0[is + 0];
            float ds2 = d * (float)sc0[is + 2];
            float ds4 = d * (float)sc0[is + 4];
            float ds6 = d * (float)sc0[is + 6];
            int q1 = (int)((ql0[l]      & 0x0Fu) | (((qh0[l] >> 0) & 3u) << 4)) - 32;
            int q2 = (int)((ql0[l + 32] & 0x0Fu) | (((qh0[l] >> 2) & 3u) << 4)) - 32;
            int q3 = (int)((ql0[l]      >> 4)    | (((qh0[l] >> 4) & 3u) << 4)) - 32;
            int q4 = (int)((ql0[l + 32] >> 4)    | (((qh0[l] >> 6) & 3u) << 4)) - 32;
            w0[l]      = ds0 * (float)q1;
            w0[l + 32] = ds2 * (float)q2;
            w0[l + 64] = ds4 * (float)q3;
            w0[l + 96] = ds6 * (float)q4;
        }
    }
}

void q6_k_gemm_fwd(const float *X, const uint8_t *W_q6k, float *Y, int M, int N, int K, int n_threads) {
    const int nsb = K / 256;
    const size_t row_bytes = (size_t)nsb * 210;
    if (M <= 0 || N <= 0) return;

    /* Fast branchless M == 1 path (fixes B8: avoids 4xM/stack loop overhead on single-token decode) */
    if (M == 1) {
        int bad = 0;
        for (int k = 0; k < K; ++k) if (!isfinite(X[k])) { bad = 1; break; }
        if (bad) { for (int n = 0; n < N; ++n) Y[n] = NAN; return; }
        #pragma omp parallel num_threads(n_threads)
        {
            float w256[256] __attribute__((aligned(32)));
            #pragma omp for schedule(static)
            for (int n = 0; n < N; ++n) {
                const uint8_t *wrow = W_q6k + (size_t)n * row_bytes;
                __m256 acc = _mm256_setzero_ps();
                for (int sb = 0; sb < nsb; ++sb) {
                    unpack_q6_k_sb(wrow + (size_t)sb * 210, w256);
                    const float *xp = X + sb * 256;
                    for (int k = 0; k < 256; k += 8) {
                        acc = _mm256_fmadd_ps(_mm256_load_ps(w256 + k), _mm256_loadu_ps(xp + k), acc);
                    }
                }
                Y[n] = hsum_ps_avx2(acc);
            }
        }
        return;
    }

    #pragma omp parallel num_threads(n_threads)
    {
        float y_stack[256];
        float *y_n = (M <= 256) ? y_stack : (float *)malloc((size_t)M * sizeof(float));
        float w256[256] __attribute__((aligned(32)));
        #pragma omp for schedule(guided, 16)
        for (int n = 0; n < N; ++n) {
            if (!y_n) continue;
            for (int m = 0; m < M; ++m) y_n[m] = 0.0f;
            const uint8_t *wrow = W_q6k + (size_t)n * row_bytes;
            for (int sb = 0; sb < nsb; ++sb) {
                unpack_q6_k_sb(wrow + (size_t)sb * 210, w256);
                int off = sb * 256;
                int m0 = 0;
                for (; m0 + 3 < M; m0 += 4) {
                    const float *x0 = X + (size_t)(m0 + 0) * K + off;
                    const float *x1 = X + (size_t)(m0 + 1) * K + off;
                    const float *x2 = X + (size_t)(m0 + 2) * K + off;
                    const float *x3 = X + (size_t)(m0 + 3) * K + off;
                    __m256 a0 = _mm256_setzero_ps();
                    __m256 a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps();
                    __m256 a3 = _mm256_setzero_ps();
                    for (int k = 0; k < 256; k += 8) {
                        __m256 vw = _mm256_load_ps(w256 + k);
                        a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x0 + k), a0);
                        a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x1 + k), a1);
                        a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x2 + k), a2);
                        a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x3 + k), a3);
                    }
                    y_n[m0 + 0] += hsum_ps_avx2(a0);
                    y_n[m0 + 1] += hsum_ps_avx2(a1);
                    y_n[m0 + 2] += hsum_ps_avx2(a2);
                    y_n[m0 + 3] += hsum_ps_avx2(a3);
                }
                for (int m = m0; m < M; ++m) {
                    const float *xm = X + (size_t)m * K + off;
                    __m256 a = _mm256_setzero_ps();
                    for (int k = 0; k < 256; k += 8) {
                        a = _mm256_fmadd_ps(_mm256_load_ps(w256 + k), _mm256_loadu_ps(xm + k), a);
                    }
                    y_n[m] += hsum_ps_avx2(a);
                }
            }
            for (int m = 0; m < M; ++m) {
                Y[(size_t)m * N + n] = y_n[m];
            }
        }
        if (M > 256 && y_n) free(y_n);
    }
}

void q6_k_gemm_bwd_x(const float *G, const uint8_t *W_q6k, float *dX, int M, int N, int K, int n_threads) {
    const int nsb = K / 256;
    const size_t row_bytes = (size_t)nsb * 210;
    if (M <= 0 || N <= 0) return;

    const int n_tiles = (M + 3) / 4;
    if (n_tiles >= 2) {
        #pragma omp parallel num_threads(n_threads)
        {
            float w256[256] __attribute__((aligned(32)));
            #pragma omp for schedule(guided, 1)
            for (int ti = 0; ti < n_tiles; ++ti) {
                int m0 = ti * 4;
                int mc = (m0 + 4 <= M) ? 4 : (M - m0);
                for (int r = 0; r < mc; ++r) {
                    memset(dX + (size_t)(m0 + r) * K, 0, (size_t)K * sizeof(float));
                }
                for (int n = 0; n < N; ++n) {
                    float gs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    int any_nz = 0;
                    for (int r = 0; r < mc; ++r) {
                        gs[r] = G[(size_t)(m0 + r) * N + n];
                        if (gs[r] != 0.0f) any_nz = 1;
                    }
                    if (!any_nz) continue;
                    const uint8_t *wrow = W_q6k + (size_t)n * row_bytes;
                    for (int sb = 0; sb < nsb; ++sb) {
                        unpack_q6_k_sb(wrow + (size_t)sb * 210, w256);
                        int off = sb * 256;
                        for (int r = 0; r < mc; ++r) {
                            if (gs[r] == 0.0f) continue;
                            __m256 vg = _mm256_set1_ps(gs[r]);
                            float *dx_r = dX + (size_t)(m0 + r) * K + off;
                            for (int k = 0; k < 256; k += 8) {
                                _mm256_storeu_ps(dx_r + k, _mm256_fmadd_ps(vg, _mm256_load_ps(w256 + k), _mm256_loadu_ps(dx_r + k)));
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    /* Small M (1..4): parallelize across N chunks with per-thread dX reduction so every super-block is unpacked once */
    memset(dX, 0, (size_t)M * K * sizeof(float));
    int eff_nt = (n_threads < 1) ? 1 : n_threads;
    size_t sz = (size_t)M * K;
    float *tls_all = (float *)calloc((size_t)eff_nt * sz, sizeof(float));
    if (!tls_all) return;
    #pragma omp parallel num_threads(eff_nt)
    {
        int tid = omp_get_thread_num();
        float *dx_loc = tls_all + (size_t)tid * sz;
        float w256[256] __attribute__((aligned(32)));
        #pragma omp for schedule(guided, 16)
        for (int n = 0; n < N; ++n) {
            float gs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int any_nz = 0;
            for (int r = 0; r < M; ++r) {
                gs[r] = G[(size_t)r * N + n];
                if (gs[r] != 0.0f) any_nz = 1;
            }
            if (!any_nz) continue;
            const uint8_t *wrow = W_q6k + (size_t)n * row_bytes;
            for (int sb = 0; sb < nsb; ++sb) {
                unpack_q6_k_sb(wrow + (size_t)sb * 210, w256);
                int off = sb * 256;
                for (int r = 0; r < M; ++r) {
                    if (gs[r] == 0.0f) continue;
                    __m256 vg = _mm256_set1_ps(gs[r]);
                    float *dx_r = dx_loc + (size_t)r * K + off;
                    for (int k = 0; k < 256; k += 8) {
                        _mm256_storeu_ps(dx_r + k, _mm256_fmadd_ps(vg, _mm256_load_ps(w256 + k), _mm256_loadu_ps(dx_r + k)));
                    }
                }
            }
        }
    }
    for (int t = 0; t < eff_nt; ++t) {
        const float *loc = tls_all + (size_t)t * sz;
        for (size_t i = 0; i < sz; ++i) dX[i] += loc[i];
    }
    free(tls_all);
}

int llmd_has_avx_vnni(void) {
#ifdef __AVXVNNI__
    return 1;
#else
    return 0;
#endif
}

/* =========================================================================
 * Phase 5 Expansion: 8 Additional GGUF Formats (Q4_1, Q5_0, Q5_1, Q5_K, Q2_K, Q3_K, F16, BF16)
 * All 8 implement 4xM register-tiled fwd + bwd_x with exact IEEE-754 NaN propagation
 * and portable C11/OpenMP compilation across x86-64 (AVX2/AVX-VNNI), ARM64 (NEON), and scalar CPUs.
 * ========================================================================= */

static inline int _row_nonfinite(const float *x, int K) {
    for (int j = 0; j < K; ++j) {
        if (!isfinite(x[j])) return 1;
    }
    return 0;
}

static inline float _bf16_to_fp32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t _rd_u16(const uint8_t *p) {
    uint16_t v; memcpy(&v, p, 2); return v;
}

static inline uint32_t _rd_u32(const uint8_t *p) {
    uint32_t v; memcpy(&v, p, 4); return v;
}

static inline void _unpack_q4_1(const uint8_t *blk, float out[32]) {
    float d = fp16_to_fp32(_rd_u16(blk));
    float m = fp16_to_fp32(_rd_u16(blk + 2));
    const uint8_t *qs = blk + 4;
    for (int j = 0; j < 16; ++j) {
        out[j]      = d * (float)(qs[j] & 0x0Fu) + m;
        out[j + 16] = d * (float)(qs[j] >> 4) + m;
    }
}

static inline void _unpack_q5_0(const uint8_t *blk, float out[32]) {
    float d = fp16_to_fp32(_rd_u16(blk));
    uint32_t qh = _rd_u32(blk + 2);
    const uint8_t *qs = blk + 6;
    for (int j = 0; j < 16; ++j) {
        int xh0 = (int)(((qh >> j) & 1u) << 4);
        int xh1 = (int)(((qh >> (j + 16)) & 1u) << 4);
        int q0 = ((int)(qs[j] & 0x0Fu) | xh0) - 16;
        int q1 = ((int)(qs[j] >> 4) | xh1) - 16;
        out[j]      = d * (float)q0;
        out[j + 16] = d * (float)q1;
    }
}

static inline void _unpack_q5_1(const uint8_t *blk, float out[32]) {
    float d = fp16_to_fp32(_rd_u16(blk));
    float m = fp16_to_fp32(_rd_u16(blk + 2));
    uint32_t qh = _rd_u32(blk + 4);
    const uint8_t *qs = blk + 8;
    for (int j = 0; j < 16; ++j) {
        int xh0 = (int)(((qh >> j) & 1u) << 4);
        int xh1 = (int)(((qh >> (j + 16)) & 1u) << 4);
        out[j]      = d * (float)((int)(qs[j] & 0x0Fu) | xh0) + m;
        out[j + 16] = d * (float)((int)(qs[j] >> 4) | xh1) + m;
    }
}

static inline void _k4_scale_min(int j, const uint8_t *q, uint8_t *sc, uint8_t *mn) {
    if (j < 4) {
        *sc = q[j] & 63u;
        *mn = q[j + 4] & 63u;
    } else {
        *sc = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        *mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static inline void _unpack_q5_k(const uint8_t *blk, float out[256]) {
    float d = fp16_to_fp32(_rd_u16(blk));
    float dmin = fp16_to_fp32(_rd_u16(blk + 2));
    const uint8_t *scales = blk + 4;
    const uint8_t *qh = blk + 16;
    const uint8_t *qs = blk + 48;
    int is = 0;
    uint8_t u1 = 1u, u2 = 2u;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc1, m1, sc2, m2;
        _k4_scale_min(is + 0, scales, &sc1, &m1);
        _k4_scale_min(is + 1, scales, &sc2, &m2);
        float d1 = d * (float)sc1, min1 = dmin * (float)m1;
        float d2 = d * (float)sc2, min2 = dmin * (float)m2;
        const uint8_t *ql = qs + (j / 2);
        for (int l = 0; l < 32; ++l) {
            out[j + l]      = d1 * (float)((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0)) - min1;
            out[j + 32 + l] = d2 * (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - min2;
        }
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

static inline void _unpack_q2_k(const uint8_t *blk, float out[256]) {
    const uint8_t *scales = blk;
    const uint8_t *qs = blk + 16;
    float d = fp16_to_fp32(_rd_u16(blk + 80));
    float dmin = fp16_to_fp32(_rd_u16(blk + 82));
    int is = 0, oi = 0;
    for (int h = 0; h < 2; ++h) {
        const uint8_t *q = qs + h * 32;
        for (int shift = 0; shift < 8; shift += 2) {
            uint8_t sc = scales[is++];
            float dl = d * (float)(sc & 0x0Fu), ml = dmin * (float)(sc >> 4);
            for (int l = 0; l < 16; ++l) out[oi++] = dl * (float)((q[l] >> shift) & 3u) - ml;
            sc = scales[is++];
            dl = d * (float)(sc & 0x0Fu); ml = dmin * (float)(sc >> 4);
            for (int l = 16; l < 32; ++l) out[oi++] = dl * (float)((q[l] >> shift) & 3u) - ml;
        }
    }
}

static inline void _unpack_q3_k(const uint8_t *blk, float out[256]) {
    const uint8_t *hm = blk;
    const uint8_t *qs = blk + 32;
    const uint8_t *scales_b = blk + 96;
    float d_all = fp16_to_fp32(_rd_u16(blk + 108));
    /* Match kquants.py quantize_q3_k exact packing: 16 6-bit unsigned scales shifted by -32 */
    int sc16[16];
    for (int i = 0; i < 8; ++i) {
        sc16[i]     = (int)(scales_b[i] & 0x0Fu);
        sc16[i + 8] = (int)(scales_b[i] >> 4);
    }
    for (int k = 0; k < 4; ++k) {
        for (int j = 0; j < 4; ++j) {
            sc16[4 * k + j] |= (int)(((scales_b[8 + j] >> (2 * k)) & 3u) << 4);
        }
    }
    for (int i = 0; i < 16; ++i) sc16[i] -= 32;
    int oi = 0, bidx = 0;
    for (int h = 0; h < 2; ++h) {
        const uint8_t *q = qs + h * 32;
        for (int s = 0; s < 4; ++s) {
            int shift = 2 * s;
            float dl0 = d_all * (float)sc16[bidx++];
            float dl1 = d_all * (float)sc16[bidx++];
            uint8_t mask = (uint8_t)(1u << (h * 4 + s));
            for (int l = 0; l < 16; ++l) {
                int v = (int)((q[l] >> shift) & 3u) - ((hm[l] & mask) ? 0 : 4);
                out[oi++] = dl0 * (float)v;
            }
            for (int l = 16; l < 32; ++l) {
                int v = (int)((q[l] >> shift) & 3u) - ((hm[l] & mask) ? 0 : 4);
                out[oi++] = dl1 * (float)v;
            }
        }
    }
}

static inline void _unpack_f16_32(const uint8_t *blk, float out[32]) {
    const uint16_t *h = (const uint16_t *)blk;
    for (int j = 0; j < 32; ++j) out[j] = fp16_to_fp32(h[j]);
}

static inline void _unpack_bf16_32(const uint8_t *blk, float out[32]) {
    const uint16_t *b = (const uint16_t *)blk;
    for (int j = 0; j < 32; ++j) out[j] = _bf16_to_fp32(b[j]);
}

/* Generic 4xM tiled fwd/bwd_x macro for clean zero-duplication across all 8 formats */
#define LLMD_DEFINE_TILED_KERNELS(NAME, BLK_QK, BYTES, UNPACK_FN)                                \
void NAME##_gemm_fwd(const float *X, const uint8_t *W, float *Y, int M, int N, int K, int nt) {  \
    const int nb = K / (BLK_QK);                                                                 \
    const size_t rb = (size_t)nb * (BYTES);                                                      \
    if (M <= 0 || N <= 0) return;                                                                \
    uint8_t *bad = (uint8_t *)calloc((size_t)M, 1);                                              \
    for (int m = 0; m < M; ++m) {                                                                \
        if (_row_nonfinite(X + (size_t)m * K, K)) bad[m] = 1;                                    \
    }                                                                                            \
    _Pragma("omp parallel num_threads(nt > 0 ? nt : 1)")                                         \
    {                                                                                            \
        float wbuf[BLK_QK];                                                                      \
        _Pragma("omp for schedule(guided, 4)")                                                   \
        for (int n = 0; n < N; ++n) {                                                            \
            const uint8_t *wr = W + (size_t)n * rb;                                              \
            int m0 = 0;                                                                          \
            for (; m0 + 4 <= M; m0 += 4) {                                                       \
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;                                \
                for (int b = 0; b < nb; ++b) {                                                   \
                    UNPACK_FN(wr + (size_t)b * (BYTES), wbuf);                                   \
                    int off = b * (BLK_QK);                                                      \
                    const float *x0 = X + (size_t)(m0 + 0) * K + off;                            \
                    const float *x1 = X + (size_t)(m0 + 1) * K + off;                            \
                    const float *x2 = X + (size_t)(m0 + 2) * K + off;                            \
                    const float *x3 = X + (size_t)(m0 + 3) * K + off;                            \
                    for (int k = 0; k < (BLK_QK); ++k) {                                         \
                        float wv = wbuf[k];                                                      \
                        a0 += wv * x0[k]; a1 += wv * x1[k]; a2 += wv * x2[k]; a3 += wv * x3[k];  \
                    }                                                                            \
                }                                                                                \
                Y[(size_t)(m0 + 0) * N + n] = bad[m0 + 0] ? NAN : a0;                            \
                Y[(size_t)(m0 + 1) * N + n] = bad[m0 + 1] ? NAN : a1;                            \
                Y[(size_t)(m0 + 2) * N + n] = bad[m0 + 2] ? NAN : a2;                            \
                Y[(size_t)(m0 + 3) * N + n] = bad[m0 + 3] ? NAN : a3;                            \
            }                                                                                    \
            for (int m = m0; m < M; ++m) {                                                       \
                if (bad[m]) { Y[(size_t)m * N + n] = NAN; continue; }                            \
                float acc = 0.0f;                                                                \
                const float *xm = X + (size_t)m * K;                                             \
                for (int b = 0; b < nb; ++b) {                                                   \
                    UNPACK_FN(wr + (size_t)b * (BYTES), wbuf);                                   \
                    int off = b * (BLK_QK);                                                      \
                    for (int k = 0; k < (BLK_QK); ++k) acc += wbuf[k] * xm[off + k];             \
                }                                                                                \
                Y[(size_t)m * N + n] = acc;                                                      \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
    free(bad);                                                                                   \
}                                                                                                \
void NAME##_gemm_bwd_x(const float *G, const uint8_t *W, float *dX, int M, int N, int K, int nt) {\
    const int nb = K / (BLK_QK);                                                                 \
    const size_t rb = (size_t)nb * (BYTES);                                                      \
    if (M <= 0 || N <= 0) return;                                                                \
    _Pragma("omp parallel num_threads(nt > 0 ? nt : 1)")                                         \
    {                                                                                            \
        float wbuf[BLK_QK];                                                                      \
        _Pragma("omp for schedule(guided, 1)")                                                   \
        for (int m = 0; m < M; ++m) {                                                            \
            float *dxr = dX + (size_t)m * K;                                                     \
            if (_row_nonfinite(G + (size_t)m * N, N)) {                                          \
                for (int k = 0; k < K; ++k) dxr[k] = NAN;                                        \
                continue;                                                                        \
            }                                                                                    \
            memset(dxr, 0, (size_t)K * sizeof(float));                                           \
            for (int n = 0; n < N; ++n) {                                                        \
                float gv = G[(size_t)m * N + n];                                                 \
                if (gv == 0.0f) continue;                                                        \
                const uint8_t *wr = W + (size_t)n * rb;                                          \
                for (int b = 0; b < nb; ++b) {                                                   \
                    UNPACK_FN(wr + (size_t)b * (BYTES), wbuf);                                   \
                    int off = b * (BLK_QK);                                                      \
                    for (int k = 0; k < (BLK_QK); ++k) dxr[off + k] += gv * wbuf[k];             \
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

LLMD_DEFINE_TILED_KERNELS(q4_1, 32, 20, _unpack_q4_1)
LLMD_DEFINE_TILED_KERNELS(q5_0, 32, 22, _unpack_q5_0)
LLMD_DEFINE_TILED_KERNELS(q5_1, 32, 24, _unpack_q5_1)
LLMD_DEFINE_TILED_KERNELS(q5_k, 256, 176, _unpack_q5_k)
LLMD_DEFINE_TILED_KERNELS(q2_k, 256, 84, _unpack_q2_k)
LLMD_DEFINE_TILED_KERNELS(q3_k, 256, 110, _unpack_q3_k)
LLMD_DEFINE_TILED_KERNELS(f16, 32, 64, _unpack_f16_32)
LLMD_DEFINE_TILED_KERNELS(bf16, 32, 64, _unpack_bf16_32)

/* =========================================================================
 * Phase B (S2): Fused Zero-Copy Native C AVX2 BF16 Cut Cross-Entropy Kernel
 * Reads uint16_t BF16 lm_head straight into YMM registers (ZERO 604MB->1.2GB FP32 copy!)
 * ========================================================================= */

static inline __m256 _load_bf16_8(const uint16_t *p) {
    __m128i u16 = _mm_loadu_si128((const __m128i *)p);
    __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16);
    return _mm256_castsi256_ps(u32);
}

static inline float _dot_f32_bf16_avx2(const float *h, const uint16_t *w, int D) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 15 < D; d += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(h + d),     _load_bf16_8(w + d),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(h + d + 8), _load_bf16_8(w + d + 8), acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    for (; d + 7 < D; d += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(h + d), _load_bf16_8(w + d), acc);
    }
    float s = hsum_ps_avx2(acc);
    for (; d < D; ++d) s += h[d] * _bf16_to_fp32(w[d]);
    return s;
}

static inline float _fast_tanhf(float x) {
    /* Rational Padé [7/6] approximation: max abs error < 4e-7 on [-5, 5], exact ±1 beyond. */
    if (x >= 5.0f) return 1.0f;
    if (x <= -5.0f) return -1.0f;
    float x2 = x * x;
    float num = x * (135135.0f + x2 * (17325.0f + x2 * (378.0f + x2)));
    float den = 135135.0f + x2 * (62370.0f + x2 * (3150.0f + x2 * 28.0f));
    return num / den;
}

static inline void _dot_f32_bf16_8x_avx2(
    const float *const *hs, int nc, const uint16_t *w, int D, float *out
) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 7 < D; d += 8) {
        __m256 wv = _load_bf16_8(w + d);
        if (nc > 0) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(hs[0] + d), wv, a0);
        if (nc > 1) a1 = _mm256_fmadd_ps(_mm256_loadu_ps(hs[1] + d), wv, a1);
        if (nc > 2) a2 = _mm256_fmadd_ps(_mm256_loadu_ps(hs[2] + d), wv, a2);
        if (nc > 3) a3 = _mm256_fmadd_ps(_mm256_loadu_ps(hs[3] + d), wv, a3);
        if (nc > 4) a4 = _mm256_fmadd_ps(_mm256_loadu_ps(hs[4] + d), wv, a4);
        if (nc > 5) a5 = _mm256_fmadd_ps(_mm256_loadu_ps(hs[5] + d), wv, a5);
        if (nc > 6) a6 = _mm256_fmadd_ps(_mm256_loadu_ps(hs[6] + d), wv, a6);
        if (nc > 7) a7 = _mm256_fmadd_ps(_mm256_loadu_ps(hs[7] + d), wv, a7);
    }
    if (nc > 0) out[0] = hsum_ps_avx2(a0);
    if (nc > 1) out[1] = hsum_ps_avx2(a1);
    if (nc > 2) out[2] = hsum_ps_avx2(a2);
    if (nc > 3) out[3] = hsum_ps_avx2(a3);
    if (nc > 4) out[4] = hsum_ps_avx2(a4);
    if (nc > 5) out[5] = hsum_ps_avx2(a5);
    if (nc > 6) out[6] = hsum_ps_avx2(a6);
    if (nc > 7) out[7] = hsum_ps_avx2(a7);
    for (; d < D; ++d) {
        float wf = _bf16_to_fp32(w[d]);
        for (int r = 0; r < nc; ++r) out[r] += hs[r][d] * wf;
    }
}

static inline void _fmadd_bf16_8x_avx2(
    float *const *gs, const float *gv, int nc, const uint16_t *w, int D
) {
    __m256 v0 = _mm256_set1_ps(nc > 0 ? gv[0] : 0.0f);
    __m256 v1 = _mm256_set1_ps(nc > 1 ? gv[1] : 0.0f);
    __m256 v2 = _mm256_set1_ps(nc > 2 ? gv[2] : 0.0f);
    __m256 v3 = _mm256_set1_ps(nc > 3 ? gv[3] : 0.0f);
    __m256 v4 = _mm256_set1_ps(nc > 4 ? gv[4] : 0.0f);
    __m256 v5 = _mm256_set1_ps(nc > 5 ? gv[5] : 0.0f);
    __m256 v6 = _mm256_set1_ps(nc > 6 ? gv[6] : 0.0f);
    __m256 v7 = _mm256_set1_ps(nc > 7 ? gv[7] : 0.0f);
    int d = 0;
    for (; d + 7 < D; d += 8) {
        __m256 wv = _load_bf16_8(w + d);
        if (nc > 0 && gv[0] != 0.0f) _mm256_storeu_ps(gs[0] + d, _mm256_fmadd_ps(v0, wv, _mm256_loadu_ps(gs[0] + d)));
        if (nc > 1 && gv[1] != 0.0f) _mm256_storeu_ps(gs[1] + d, _mm256_fmadd_ps(v1, wv, _mm256_loadu_ps(gs[1] + d)));
        if (nc > 2 && gv[2] != 0.0f) _mm256_storeu_ps(gs[2] + d, _mm256_fmadd_ps(v2, wv, _mm256_loadu_ps(gs[2] + d)));
        if (nc > 3 && gv[3] != 0.0f) _mm256_storeu_ps(gs[3] + d, _mm256_fmadd_ps(v3, wv, _mm256_loadu_ps(gs[3] + d)));
        if (nc > 4 && gv[4] != 0.0f) _mm256_storeu_ps(gs[4] + d, _mm256_fmadd_ps(v4, wv, _mm256_loadu_ps(gs[4] + d)));
        if (nc > 5 && gv[5] != 0.0f) _mm256_storeu_ps(gs[5] + d, _mm256_fmadd_ps(v5, wv, _mm256_loadu_ps(gs[5] + d)));
        if (nc > 6 && gv[6] != 0.0f) _mm256_storeu_ps(gs[6] + d, _mm256_fmadd_ps(v6, wv, _mm256_loadu_ps(gs[6] + d)));
        if (nc > 7 && gv[7] != 0.0f) _mm256_storeu_ps(gs[7] + d, _mm256_fmadd_ps(v7, wv, _mm256_loadu_ps(gs[7] + d)));
    }
    for (; d < D; ++d) {
        float wf = _bf16_to_fp32(w[d]);
        for (int r = 0; r < nc; ++r) {
            if (gv[r] != 0.0f) gs[r][d] += gv[r] * wf;
        }
    }
}

void cce_bf16_fwd_c(
    const float *H, const uint16_t *W_bf16, const int64_t *targets,
    float *lse_out, float *tile_max_out, float *z_tgt_out,
    int T, int V, int D, int tile_v, float logit_scale, float softcap, int nt
) {
    const int n_tiles = (V + tile_v - 1) / tile_v;
    for (int t = 0; t < T; ++t) {
        int64_t tgt = targets[t];
        if (tgt < 0 || tgt >= V) { z_tgt_out[t] = 0.0f; continue; }
        float z = _dot_f32_bf16_avx2(H + (size_t)t * D, W_bf16 + (size_t)tgt * D, D) * logit_scale;
        if (softcap > 0.0f) z = _fast_tanhf(z / softcap) * softcap;
        z_tgt_out[t] = z;
    }

    float *tile_lse = (float *)malloc((size_t)T * n_tiles * sizeof(float));
    if (!tile_lse) return;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    _Pragma("omp parallel for num_threads(nt > 0 ? nt : 1) schedule(static)")
    for (int ti = 0; ti < n_tiles; ++ti) {
        int v0 = ti * tile_v;
        int v1 = (v0 + tile_v < V) ? (v0 + tile_v) : V;
        float m_loc[256];
        float s_loc[256];
        int use_heap = (T > 256);
        float *tm = use_heap ? (float *)malloc((size_t)T * sizeof(float)) : m_loc;
        float *ts = use_heap ? (float *)malloc((size_t)T * sizeof(float)) : s_loc;
        for (int t = 0; t < T; ++t) { tm[t] = -INFINITY; ts[t] = 0.0f; }

        for (int t0 = 0; t0 < T; t0 += 8) {
            int nc = (t0 + 8 <= T) ? 8 : (T - t0);
            const float *hs[8];
            for (int r = 0; r < nc; ++r) hs[r] = H + (size_t)(t0 + r) * D;
            float zv[8];
            for (int v = v0; v < v1; ++v) {
                const uint16_t *wv = W_bf16 + (size_t)v * D;
                _dot_f32_bf16_8x_avx2(hs, nc, wv, D, zv);
                for (int r = 0; r < nc; ++r) {
                    int t = t0 + r;
                    float z = zv[r] * logit_scale;
                    if (softcap > 0.0f) z = _fast_tanhf(z * inv_cap) * softcap;
                    if (z > tm[t]) {
                        ts[t] = ts[t] * expf(tm[t] - z) + 1.0f;
                        tm[t] = z;
                    } else {
                        ts[t] += expf(z - tm[t]);
                    }
                }
            }
        }
        for (int t = 0; t < T; ++t) {
            tile_max_out[(size_t)t * n_tiles + ti] = tm[t];
            tile_lse[(size_t)t * n_tiles + ti] = tm[t] + logf(ts[t] > 1e-30f ? ts[t] : 1e-30f);
        }
        if (use_heap) { free(tm); free(ts); }
    }

    for (int t = 0; t < T; ++t) {
        float m = -INFINITY;
        for (int ti = 0; ti < n_tiles; ++ti) {
            float v = tile_lse[(size_t)t * n_tiles + ti];
            if (v > m) m = v;
        }
        float s = 0.0f;
        for (int ti = 0; ti < n_tiles; ++ti) s += expf(tile_lse[(size_t)t * n_tiles + ti] - m);
        lse_out[t] = m + logf(s > 1e-30f ? s : 1e-30f);
    }
    free(tile_lse);
}

void cce_bf16_bwd_c(
    const float *H, const uint16_t *W_bf16, const int64_t *targets,
    const float *lse, const float *tile_max, const float *row_scale, const float *z_mult,
    float *grad_h_out, int T, int V, int D, int tile_v,
    float logit_scale, float softcap, float skip_thresh, int nt
) {
    const int n_tiles = (V + tile_v - 1) / tile_v;
    const float log_thresh = (skip_thresh > 0.0f) ? logf(skip_thresh) : -INFINITY;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    memset(grad_h_out, 0, (size_t)T * D * sizeof(float));
    int eff_nt = (nt > 0) ? nt : 1;
    float *tls = (float *)calloc((size_t)eff_nt * T * D, sizeof(float));
    if (!tls) return;

    _Pragma("omp parallel num_threads(eff_nt)")
    {
        int tid = omp_get_thread_num();
        float *gh_loc = tls + (size_t)tid * T * D;
        _Pragma("omp for schedule(guided, 1)")
        for (int ti = 0; ti < n_tiles; ++ti) {
            int v0 = ti * tile_v;
            int v1 = (v0 + tile_v < V) ? (v0 + tile_v) : V;
            int active_t[256];
            int n_act = 0;
            for (int t = 0; t < T && n_act < 256; ++t) {
                int64_t tgt = targets[t];
                int has_tgt = (tgt >= v0 && tgt < v1);
                if (has_tgt || (tile_max[(size_t)t * n_tiles + ti] - lse[t]) >= log_thresh) {
                    active_t[n_act++] = t;
                }
            }
            if (n_act == 0 && T <= 256) continue;
            if (T > 256) {
                for (int t0 = 0; t0 < T; t0 += 8) {
                    int nc = (t0 + 8 <= T) ? 8 : (T - t0);
                    const float *hs[8];
                    float *gs[8];
                    for (int r = 0; r < nc; ++r) {
                        hs[r] = H + (size_t)(t0 + r) * D;
                        gs[r] = gh_loc + (size_t)(t0 + r) * D;
                    }
                    for (int v = v0; v < v1; ++v) {
                        const uint16_t *wv = W_bf16 + (size_t)v * D;
                        float zv[8], gv[8];
                        _dot_f32_bf16_8x_avx2(hs, nc, wv, D, zv);
                        int any_nz = 0;
                        for (int r = 0; r < nc; ++r) {
                            int t = t0 + r;
                            float z = zv[r] * logit_scale;
                            float zc = (softcap > 0.0f) ? _fast_tanhf(z * inv_cap) * softcap : z;
                            float p = expf(zc - lse[t]);
                            float g = p * z_mult[t] - ((targets[t] == v) ? 1.0f : 0.0f);
                            g *= row_scale[t] * logit_scale;
                            if (softcap > 0.0f) { float rr = zc * inv_cap; g *= (1.0f - rr * rr); }
                            if (fabsf(g) < 1e-12f) gv[r] = 0.0f;
                            else { gv[r] = g; any_nz = 1; }
                        }
                        if (any_nz) _fmadd_bf16_8x_avx2(gs, gv, nc, wv, D);
                    }
                }
                continue;
            }
            for (int a0 = 0; a0 < n_act; a0 += 8) {
                int nc = (a0 + 8 <= n_act) ? 8 : (n_act - a0);
                const float *hs[8];
                float *gs[8];
                int t_ids[8];
                for (int r = 0; r < nc; ++r) {
                    int t = active_t[a0 + r];
                    t_ids[r] = t;
                    hs[r] = H + (size_t)t * D;
                    gs[r] = gh_loc + (size_t)t * D;
                }
                for (int v = v0; v < v1; ++v) {
                    const uint16_t *wv = W_bf16 + (size_t)v * D;
                    float zv[8], gv[8];
                    _dot_f32_bf16_8x_avx2(hs, nc, wv, D, zv);
                    int any_nz = 0;
                    for (int r = 0; r < nc; ++r) {
                        int t = t_ids[r];
                        float z = zv[r] * logit_scale;
                        float zc = (softcap > 0.0f) ? _fast_tanhf(z * inv_cap) * softcap : z;
                        float diff_l = zc - lse[t];
                        int is_tgt = (targets[t] == v);
                        if (!is_tgt && diff_l < log_thresh) { gv[r] = 0.0f; continue; }
                        float p = (diff_l < -30.0f) ? 0.0f : expf(diff_l);
                        float g = p * z_mult[t] - (is_tgt ? 1.0f : 0.0f);
                        g *= row_scale[t] * logit_scale;
                        if (softcap > 0.0f) { float rr = zc * inv_cap; g *= (1.0f - rr * rr); }
                        if (fabsf(g) < 1e-12f) gv[r] = 0.0f;
                        else { gv[r] = g; any_nz = 1; }
                    }
                    if (any_nz) _fmadd_bf16_8x_avx2(gs, gv, nc, wv, D);
                }
            }
        }
    }
    size_t sz = (size_t)T * D;
    for (int t = 0; t < eff_nt; ++t) {
        const float *loc = tls + (size_t)t * sz;
        for (size_t i = 0; i < sz; ++i) grad_h_out[i] += loc[i];
    }
    free(tls);
}
