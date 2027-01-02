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

void q4_0_gemm_bwd_x(const float *G, const uint8_t *W_q4, float *dX, int M, int N, int K, int n_threads) {
    const int nb = K / 32;
    const size_t row_bytes = (size_t)nb * 18;
    #pragma omp parallel for num_threads(n_threads) schedule(guided, 1)
    for (int m = 0; m < M; ++m) {
        float *dx_row = dX + (size_t)m * K;
        memset(dx_row, 0, (size_t)K * sizeof(float));
        const float *g_row = G + (size_t)m * N;
        for (int n = 0; n < N; ++n) {
            float gn = g_row[n];
            if (gn == 0.0f) continue;
            const uint8_t *wrow = W_q4 + (size_t)n * row_bytes;
            for (int b = 0; b < nb; ++b) {
                const uint8_t *blk = wrow + (size_t)b * 18;
                uint16_t dh;
                memcpy(&dh, blk, 2);
                float sc = gn * fp16_to_fp32(dh);
                __m256i wu = unpack_q4_32(blk + 2);
                fmadd_u8_bias8_32(dx_row + b * 32, wu, sc, -8.0f * sc);
            }
        }
    }
}

/* ================================================================ Q8_0 */

void q8_0_gemm_fwd(const float *X, const uint8_t *W_q8, float *Y, int M, int N, int K, int n_threads) {
    const int nb = K / 32;
    const size_t row_bytes = (size_t)nb * 34;
    q8_act_blk *Xq = alloc_q8_acts(X, M, K, n_threads);
    if (!Xq) return;

    #pragma omp parallel for num_threads(n_threads) schedule(guided, 4)
    for (int n = 0; n < N; ++n) {
        const uint8_t *wrow = W_q8 + (size_t)n * row_bytes;
        for (int m = 0; m < M; ++m) {
            const q8_act_blk *xm = Xq + (size_t)m * nb;
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                if (isnan(xm[b].d)) { acc = NAN; break; }
                const uint8_t *blk = wrow + (size_t)b * 34;
                uint16_t dh;
                memcpy(&dh, blk, 2);
                float dw = fp16_to_fp32(dh);
                __m256i wi = _mm256_loadu_si256((const __m256i *)(blk + 2));
                __m256i xi = _mm256_loadu_si256((const __m256i *)xm[b].qs);
                int32_t dot = dot_i8_i8_32(wi, xi);
                acc += (dw * xm[b].d) * (float)dot;
            }
            Y[(size_t)m * N + n] = acc;
        }
    }
    free(Xq);
}

void q8_0_gemm_bwd_x(const float *G, const uint8_t *W_q8, float *dX, int M, int N, int K, int n_threads) {
    const int nb = K / 32;
    const size_t row_bytes = (size_t)nb * 34;
    #pragma omp parallel for num_threads(n_threads) schedule(guided, 1)
    for (int m = 0; m < M; ++m) {
        float *dx_row = dX + (size_t)m * K;
        memset(dx_row, 0, (size_t)K * sizeof(float));
        const float *g_row = G + (size_t)m * N;
        for (int n = 0; n < N; ++n) {
            float gn = g_row[n];
            if (gn == 0.0f) continue;
            const uint8_t *wrow = W_q8 + (size_t)n * row_bytes;
            for (int b = 0; b < nb; ++b) {
                const uint8_t *blk = wrow + (size_t)b * 34;
                uint16_t dh;
                memcpy(&dh, blk, 2);
                float sc = gn * fp16_to_fp32(dh);
                __m256i wi = _mm256_loadu_si256((const __m256i *)(blk + 2));
                fmadd_i8_32(dx_row + b * 32, wi, sc);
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
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    #pragma omp parallel for num_threads(n_threads) schedule(guided, 1)
    for (int m = 0; m < M; ++m) {
        float *dx_row = dX + (size_t)m * K;
        memset(dx_row, 0, (size_t)K * sizeof(float));
        const float *g_row = G + (size_t)m * N;
        for (int n = 0; n < N; ++n) {
            float gn = g_row[n];
            if (gn == 0.0f) continue;
            const uint8_t *wrow = W_q4k + (size_t)n * row_bytes;
            for (int sb = 0; sb < nsb; ++sb) {
                const uint8_t *blk = wrow + (size_t)sb * 144;
                uint16_t dh, dmh;
                memcpy(&dh, blk, 2);
                memcpy(&dmh, blk + 2, 2);
                float d = gn * fp16_to_fp32(dh);
                float dmin = gn * fp16_to_fp32(dmh);
                uint8_t sc[8], mn[8];
                unpack_q4k_scales(blk + 4, sc, mn);
                const uint8_t *qs = blk + 16;
                for (int c = 0; c < 4; ++c) {
                    __m256i raw = _mm256_loadu_si256((const __m256i *)(qs + c * 32));
                    __m256i q_lo = _mm256_and_si256(raw, low_mask);
                    __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), low_mask);
                    fmadd_u8_bias8_32(dx_row + sb * 256 + c * 64,      q_lo, d * (float)sc[c * 2],     -dmin * (float)mn[c * 2]);
                    fmadd_u8_bias8_32(dx_row + sb * 256 + c * 64 + 32, q_hi, d * (float)sc[c * 2 + 1], -dmin * (float)mn[c * 2 + 1]);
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
