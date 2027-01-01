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
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float v = fabsf(xb[i]);
                if (v > amax) amax = v;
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
        for (int m = 0; m < M; ++m) {
            const q8_act_blk *xm = Xq + (size_t)m * nb;
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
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
                    __m256i raw = _mm256_loadu_si256((const __m256i *)(qs + c * 32));
                    __m256i q_lo = _mm256_and_si256(raw, low_mask);
                    __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), low_mask);
                    const q8_act_blk *x0 = &xm[sb * 8 + c * 2];
                    const q8_act_blk *x1 = &xm[sb * 8 + c * 2 + 1];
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

void q6_k_gemm_fwd(const float *X, const uint8_t *W_q6k, float *Y, int M, int N, int K, int n_threads) {
    const int nsb = K / 256;
    const size_t row_bytes = (size_t)nsb * 210;
    #pragma omp parallel for num_threads(n_threads) schedule(guided, 4)
    for (int n = 0; n < N; ++n) {
        const uint8_t *wrow = W_q6k + (size_t)n * row_bytes;
        for (int m = 0; m < M; ++m) {
            const float *xm = X + (size_t)m * K;
            float acc = 0.0f;
            for (int sb = 0; sb < nsb; ++sb) {
                const uint8_t *blk = wrow + (size_t)sb * 210;
                const uint8_t *ql = blk;
                const uint8_t *qh = blk + 128;
                const int8_t *sc = (const int8_t *)(blk + 192);
                uint16_t dh;
                memcpy(&dh, blk + 208, 2);
                float d = fp16_to_fp32(dh);
                float sb_acc = 0.0f;
                for (int half = 0; half < 2; ++half) {
                    const uint8_t *ql0 = ql + half * 64;
                    const uint8_t *qh0 = qh + half * 32;
                    const int8_t *sc0 = sc + half * 8;
                    const float *x0 = xm + sb * 256 + half * 128;
                    for (int l = 0; l < 32; ++l) {
                        int is = l >> 4;
                        int q1 = (int)((ql0[l] & 0x0Fu) | (((qh0[l] >> 0) & 3u) << 4)) - 32;
                        int q2 = (int)((ql0[l + 32] & 0x0Fu) | (((qh0[l] >> 2) & 3u) << 4)) - 32;
                        int q3 = (int)((ql0[l] >> 4) | (((qh0[l] >> 4) & 3u) << 4)) - 32;
                        int q4 = (int)((ql0[l + 32] >> 4) | (((qh0[l] >> 6) & 3u) << 4)) - 32;
                        sb_acc += (float)(sc0[is + 0] * q1) * x0[l]
                                + (float)(sc0[is + 2] * q2) * x0[l + 32]
                                + (float)(sc0[is + 4] * q3) * x0[l + 64]
                                + (float)(sc0[is + 6] * q4) * x0[l + 96];
                    }
                }
                acc += d * sb_acc;
            }
            Y[(size_t)m * N + n] = acc;
        }
    }
}

void q6_k_gemm_bwd_x(const float *G, const uint8_t *W_q6k, float *dX, int M, int N, int K, int n_threads) {
    const int nsb = K / 256;
    const size_t row_bytes = (size_t)nsb * 210;
    #pragma omp parallel for num_threads(n_threads) schedule(guided, 1)
    for (int m = 0; m < M; ++m) {
        float *dx_row = dX + (size_t)m * K;
        memset(dx_row, 0, (size_t)K * sizeof(float));
        const float *g_row = G + (size_t)m * N;
        for (int n = 0; n < N; ++n) {
            float gn = g_row[n];
            if (gn == 0.0f) continue;
            const uint8_t *wrow = W_q6k + (size_t)n * row_bytes;
            for (int sb = 0; sb < nsb; ++sb) {
                const uint8_t *blk = wrow + (size_t)sb * 210;
                const uint8_t *ql = blk;
                const uint8_t *qh = blk + 128;
                const int8_t *sc = (const int8_t *)(blk + 192);
                uint16_t dh;
                memcpy(&dh, blk + 208, 2);
                float d = gn * fp16_to_fp32(dh);
                for (int half = 0; half < 2; ++half) {
                    const uint8_t *ql0 = ql + half * 64;
                    const uint8_t *qh0 = qh + half * 32;
                    const int8_t *sc0 = sc + half * 8;
                    float *dx0 = dx_row + sb * 256 + half * 128;
                    for (int l = 0; l < 32; ++l) {
                        int is = l >> 4;
                        int q1 = (int)((ql0[l] & 0x0Fu) | (((qh0[l] >> 0) & 3u) << 4)) - 32;
                        int q2 = (int)((ql0[l + 32] & 0x0Fu) | (((qh0[l] >> 2) & 3u) << 4)) - 32;
                        int q3 = (int)((ql0[l] >> 4) | (((qh0[l] >> 4) & 3u) << 4)) - 32;
                        int q4 = (int)((ql0[l + 32] >> 4) | (((qh0[l] >> 6) & 3u) << 4)) - 32;
                        dx0[l]      += (d * (float)sc0[is + 0]) * (float)q1;
                        dx0[l + 32] += (d * (float)sc0[is + 2]) * (float)q2;
                        dx0[l + 64] += (d * (float)sc0[is + 4]) * (float)q3;
                        dx0[l + 96] += (d * (float)sc0[is + 6]) * (float)q4;
                    }
                }
            }
        }
    }
}

int llmd_has_avx_vnni(void) {
#ifdef __AVXVNNI__
    return 1;
#else
    return 0;
#endif
}
