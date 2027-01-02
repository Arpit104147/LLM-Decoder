/*
 * Multi-Threaded C11 + OpenMP + AVX2/F16C Block Quantizer for LLM-Decoder (kernels/quant_kernels.c).
 *
 * Implements fast, AWQ-saliency-aware GGUF block encoders for the 5 hottest merge/export formats:
 *   - Q4_0 (block  32,  18 B): 7-multiplier scale grid + closed-form d* polish + optional 1-step AdaRound
 *   - Q8_0 (block  32,  34 B): optimal symmetric scale (with optional saliency polish)
 *   - Q4_K (block 256, 144 B): 21-point sub-block asymmetric search + 6-bit packed scales/mins
 *   - Q5_K (block 256, 176 B): 21-point sub-block asymmetric search + 5th high-bit packing
 *   - Q6_K (block 256, 210 B): 21-point sub-block symmetric search + 6-bit packing
 *
 * Zero external dependencies beyond libc/libm/libgomp. Compiles identically with -mavx2 -mf16c or portable C11.
 */
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <omp.h>
#ifdef __F16C__
#include <immintrin.h>
#endif

static inline uint16_t fp32_to_fp16(float f) {
#ifdef __F16C__
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round_bit = (mant >> (shift - 1)) & 1u;
        uint32_t sticky = (mant & ((1u << (shift - 1)) - 1u)) != 0u;
        uint32_t hm = mant >> shift;
        if (round_bit && (sticky || (hm & 1u))) hm++;
        return (uint16_t)(sign | hm);
    } else if (exp >= 31) {
        if (((x >> 23) & 0xFFu) == 0xFFu && mant != 0)
            return (uint16_t)(sign | 0x7E00u | (mant >> 13));
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t round_bit = (mant >> 12) & 1u;
    uint32_t sticky = (mant & 0x0FFFu) != 0u;
    uint32_t hm = mant >> 13;
    if (round_bit && (sticky || (hm & 1u))) {
        hm++;
        if (hm == 1024u) { hm = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | hm);
#endif
}

static inline float fp16_to_fp32(uint16_t h) {
#ifdef __F16C__
    return _cvtsh_ss(h);
#else
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) out = s;
        else {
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

static inline int clip_int(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline uint16_t round_fp16(float f, float *out_f) {
    uint16_t h = fp32_to_fp16(f);
    *out_f = fp16_to_fp32(h);
    return h;
}

/* --------------------------------------------------------- Q4_0 (32 -> 18 B) */
void quant_q4_0_awq_c(
    const float *W, const float *imp, uint8_t *out,
    int n_blocks, int do_adaround, int n_threads
) {
    static const float mults[7] = {0.86f, 0.90f, 0.94f, 0.98f, 1.00f, 1.04f, 1.08f};
    if (n_threads < 1) n_threads = 1;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int b = 0; b < n_blocks; ++b) {
        const float *v = W + (size_t)b * 32;
        const float *sw = imp ? (imp + (size_t)b * 32) : NULL;
        uint8_t *dst = out + (size_t)b * 18;

        float amax = 0.0f;
        float w_eff[32];
        for (int i = 0; i < 32; ++i) {
            float a = fabsf(v[i]);
            if (a > amax) amax = a;
            w_eff[i] = (sw && sw[i] > 1e-12f) ? sw[i] : (sw ? 1e-12f : 1.0f);
        }
        if (amax == 0.0f) {
            dst[0] = 0; dst[1] = 0;
            memset(dst + 2, 0x88, 16);
            continue;
        }

        int8_t best_q[32];
        uint16_t best_dh = 0;
        float best_df = 0.0f;
        double best_err = 1e300;

        /* Include gguf standard base scale (signed max / -8) plus 7-multiplier AWQ grid */
        int imax = 0;
        float signed_max = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = fabsf(v[i]);
            if (a > fabsf(signed_max)) { signed_max = v[i]; imax = i; }
        }
        (void)imax;

        float cands[8];
        cands[0] = signed_max / -8.0f;
        for (int m = 0; m < 7; ++m) cands[m + 1] = (amax / 7.5f) * mults[m];

        for (int ci = 0; ci < 8; ++ci) {
            float df;
            uint16_t dh = round_fp16(cands[ci], &df);
            if (!isfinite(df) || df == 0.0f) continue;
            float inv = 1.0f / df;
            int8_t q[32];
            for (int i = 0; i < 32; ++i) {
                q[i] = (int8_t)clip_int((int)lrintf(v[i] * inv), -8, 7);
            }
            if (sw && ci > 0) {
                double num = 0.0, den = 0.0;
                for (int i = 0; i < 32; ++i) {
                    double w = (double)w_eff[i];
                    double qd = (double)q[i];
                    num += w * (double)v[i] * qd;
                    den += w * qd * qd;
                }
                if (den > 1e-12) {
                    float dp = (float)(num / den);
                    if (dp < 0.0f) dp = 0.0f;
                    float dp_f;
                    uint16_t dp_h = round_fp16(dp, &dp_f);
                    if (dp_f > 0.0f) { df = dp_f; dh = dp_h; }
                }
            }
            double err = 0.0;
            for (int i = 0; i < 32; ++i) {
                double diff = (double)q[i] * (double)df - (double)v[i];
                err += (double)w_eff[i] * diff * diff;
            }
            if (err < best_err) {
                best_err = err;
                best_df = df;
                best_dh = dh;
                memcpy(best_q, q, 32);
            }
        }

        if (do_adaround && best_df != 0.0f) {
            int j_star = 0;
            double max_wres = -1.0;
            double resid_star = 0.0;
            for (int i = 0; i < 32; ++i) {
                double r = (double)v[i] - (double)best_q[i] * (double)best_df;
                double wr = r * r * (double)w_eff[i];
                if (wr > max_wres) { max_wres = wr; j_star = i; resid_star = r; }
            }
            int dir = (resid_star > 0.0) ? 1 : ((resid_star < 0.0) ? -1 : 0);
            if (dir != 0) {
                int8_t q_try[32];
                memcpy(q_try, best_q, 32);
                q_try[j_star] = (int8_t)clip_int((int)q_try[j_star] + dir, -8, 7);
                double num = 0.0, den = 0.0;
                for (int i = 0; i < 32; ++i) {
                    double w = (double)w_eff[i];
                    double qd = (double)q_try[i];
                    num += w * (double)v[i] * qd;
                    den += w * qd * qd;
                }
                float d_try = best_df;
                uint16_t dh_try = best_dh;
                if (den > 1e-12) {
                    float dp = (float)(num / den);
                    if (dp < 0.0f) dp = 0.0f;
                    float dp_f;
                    uint16_t dp_h = round_fp16(dp, &dp_f);
                    if (dp_f > 0.0f) { d_try = dp_f; dh_try = dp_h; }
                }
                double err_try = 0.0;
                for (int i = 0; i < 32; ++i) {
                    double diff = (double)q_try[i] * (double)d_try - (double)v[i];
                    err_try += (double)w_eff[i] * diff * diff;
                }
                if (err_try < best_err) {
                    best_dh = dh_try;
                    memcpy(best_q, q_try, 32);
                }
            }
        }

        memcpy(dst, &best_dh, 2);
        for (int j = 0; j < 16; ++j) {
            uint8_t lo = (uint8_t)(best_q[j] + 8) & 0x0Fu;
            uint8_t hi = (uint8_t)(best_q[j + 16] + 8) & 0x0Fu;
            dst[2 + j] = (uint8_t)(lo | (hi << 4));
        }
    }
}

/* --------------------------------------------------------- Q8_0 (32 -> 34 B) */
void quant_q8_0_c(
    const float *W, const float *imp, uint8_t *out,
    int n_blocks, int n_threads
) {
    if (n_threads < 1) n_threads = 1;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int b = 0; b < n_blocks; ++b) {
        const float *v = W + (size_t)b * 32;
        const float *sw = imp ? (imp + (size_t)b * 32) : NULL;
        uint8_t *dst = out + (size_t)b * 34;

        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = fabsf(v[i]);
            if (a > amax) amax = a;
        }
        if (amax == 0.0f) {
            memset(dst, 0, 34);
            continue;
        }
        float df;
        uint16_t dh = round_fp16(amax / 127.0f, &df);
        float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
        int8_t best_q[32];
        for (int i = 0; i < 32; ++i) best_q[i] = (int8_t)clip_int((int)lrintf(v[i] * inv), -127, 127);

        if (sw) {
            static const float alphas[3] = {0.88f, 0.92f, 0.96f};
            double best_err = 0.0;
            for (int i = 0; i < 32; ++i) {
                double w = (sw[i] > 1e-12f) ? (double)sw[i] : 1e-12;
                double diff = (double)best_q[i] * (double)df - (double)v[i];
                best_err += w * diff * diff;
            }
            for (int ai = 0; ai < 3; ++ai) {
                float df_t;
                uint16_t dh_t = round_fp16((amax * alphas[ai]) / 127.0f, &df_t);
                if (df_t <= 0.0f) continue;
                float inv_t = 1.0f / df_t;
                int8_t q_t[32];
                double err_t = 0.0;
                for (int i = 0; i < 32; ++i) {
                    int8_t qv = (int8_t)clip_int((int)lrintf(v[i] * inv_t), -127, 127);
                    q_t[i] = qv;
                    double w = (sw[i] > 1e-12f) ? (double)sw[i] : 1e-12;
                    double diff = (double)qv * (double)df_t - (double)v[i];
                    err_t += w * diff * diff;
                }
                if (err_t < best_err) {
                    best_err = err_t;
                    dh = dh_t;
                    memcpy(best_q, q_t, 32);
                }
            }
        }
        memcpy(dst, &dh, 2);
        memcpy(dst + 2, best_q, 32);
    }
}

/* ----------------------------------------------------- K-Quant Sub-Block Helpers */
static void min_quant_sub(const float *x, const float *sw, int len, int nmax, float *out_sc, float *out_mn) {
    float xmin = 0.0f, xmax = x[0];
    for (int i = 0; i < len; ++i) {
        if (x[i] < xmin) xmin = x[i];
        if (x[i] > xmax) xmax = x[i];
    }
    if (xmin > 0.0f) xmin = 0.0f;
    float rng = xmax - xmin;
    if (rng <= 0.0f) { *out_sc = 0.0f; *out_mn = 0.0f; return; }
    float base = rng / (float)nmax;
    float best_sc = base;
    double best_err = 1e300;
    for (int c = 0; c <= 20; ++c) {
        float f = 0.80f + 0.02f * (float)c;
        float sc = base * f;
        float inv = 1.0f / sc;
        double err = 0.0;
        for (int i = 0; i < len; ++i) {
            int q = clip_int((int)lrintf((x[i] - xmin) * inv), 0, nmax);
            double diff = (double)q * (double)sc + (double)xmin - (double)x[i];
            double w = sw ? ((sw[i] > 1e-12f) ? (double)sw[i] : 1e-12) : 1.0;
            err += w * diff * diff;
        }
        if (err < best_err) { best_err = err; best_sc = sc; }
    }
    *out_sc = best_sc;
    *out_mn = -xmin;
}

static void sym_quant_sub(const float *x, const float *sw, int len, int nmax, float *out_sc) {
    float mx = 0.0f;
    for (int i = 0; i < len; ++i) {
        if (fabsf(x[i]) > fabsf(mx)) mx = x[i];
    }
    if (mx == 0.0f) { *out_sc = 0.0f; return; }
    float base = -mx / (float)nmax;
    float best_sc = base;
    double best_err = 1e300;
    for (int c = 0; c <= 20; ++c) {
        float f = 0.80f + 0.02f * (float)c;
        float sc = base * f;
        if (sc == 0.0f) continue;
        float inv = 1.0f / sc;
        double err = 0.0;
        for (int i = 0; i < len; ++i) {
            int q = clip_int((int)lrintf(x[i] * inv), -nmax, nmax - 1);
            double diff = (double)q * (double)sc - (double)x[i];
            double w = sw ? ((sw[i] > 1e-12f) ? (double)sw[i] : 1e-12) : 1.0;
            err += w * diff * diff;
        }
        if (err < best_err) { best_err = err; best_sc = sc; }
    }
    *out_sc = best_sc;
}

static inline void pack_k4_scales(const uint8_t sc[8], const uint8_t m[8], uint8_t out[12]) {
    for (int j = 0; j < 4; ++j) {
        out[j]     = (uint8_t)((sc[j] & 63u) | ((sc[j + 4] >> 4) << 6));
        out[4 + j] = (uint8_t)((m[j] & 63u)  | ((m[j + 4] >> 4) << 6));
        out[8 + j] = (uint8_t)((sc[j + 4] & 0x0Fu) | ((m[j + 4] & 0x0Fu) << 4));
    }
}

/* ------------------------------------------------------- Q4_K (256 -> 144 B) */
void quant_q4_k_c(
    const float *W, const float *imp, uint8_t *out,
    int n_blocks, int n_threads
) {
    if (n_threads < 1) n_threads = 1;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int b = 0; b < n_blocks; ++b) {
        const float *x = W + (size_t)b * 256;
        const float *sw = imp ? (imp + (size_t)b * 256) : NULL;
        uint8_t *dst = out + (size_t)b * 144;

        float scale[8], mn[8];
        float max_s = 0.0f, max_m = 0.0f;
        for (int g = 0; g < 8; ++g) {
            min_quant_sub(x + g * 32, sw ? (sw + g * 32) : NULL, 32, 15, &scale[g], &mn[g]);
            if (scale[g] > max_s) max_s = scale[g];
            if (mn[g] > max_m) max_m = mn[g];
        }
        float df, dmf;
        uint16_t dh = round_fp16(max_s / 63.0f, &df);
        uint16_t dmh = round_fp16(max_m / 63.0f, &dmf);
        uint8_t sc[8], m[8], q[256];
        for (int g = 0; g < 8; ++g) {
            sc[g] = (uint8_t)clip_int((int)lrintf((df > 0.0f) ? (scale[g] / df) : 0.0f), 0, 63);
            m[g]  = (uint8_t)clip_int((int)lrintf((dmf > 0.0f) ? (mn[g] / dmf) : 0.0f), 0, 63);
            float eff_s = df * (float)sc[g];
            float eff_m = dmf * (float)m[g];
            float inv_s = (eff_s != 0.0f) ? (1.0f / eff_s) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                int qv = (eff_s != 0.0f) ? clip_int((int)lrintf((x[g * 32 + i] + eff_m) * inv_s), 0, 15) : 0;
                q[g * 32 + i] = (uint8_t)qv;
            }
        }
        memcpy(dst, &dh, 2);
        memcpy(dst + 2, &dmh, 2);
        pack_k4_scales(sc, m, dst + 4);
        uint8_t *qs = dst + 16;
        for (int c = 0; c < 4; ++c) {
            for (int i = 0; i < 32; ++i) {
                qs[c * 32 + i] = (uint8_t)(q[c * 64 + i] | (q[c * 64 + 32 + i] << 4));
            }
        }
    }
}

/* ------------------------------------------------------- Q5_K (256 -> 176 B) */
void quant_q5_k_c(
    const float *W, const float *imp, uint8_t *out,
    int n_blocks, int n_threads
) {
    if (n_threads < 1) n_threads = 1;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int b = 0; b < n_blocks; ++b) {
        const float *x = W + (size_t)b * 256;
        const float *sw = imp ? (imp + (size_t)b * 256) : NULL;
        uint8_t *dst = out + (size_t)b * 176;

        float scale[8], mn[8];
        float max_s = 0.0f, max_m = 0.0f;
        for (int g = 0; g < 8; ++g) {
            min_quant_sub(x + g * 32, sw ? (sw + g * 32) : NULL, 32, 31, &scale[g], &mn[g]);
            if (scale[g] > max_s) max_s = scale[g];
            if (mn[g] > max_m) max_m = mn[g];
        }
        float df, dmf;
        uint16_t dh = round_fp16(max_s / 63.0f, &df);
        uint16_t dmh = round_fp16(max_m / 63.0f, &dmf);
        uint8_t sc[8], m[8], q[256];
        for (int g = 0; g < 8; ++g) {
            sc[g] = (uint8_t)clip_int((int)lrintf((df > 0.0f) ? (scale[g] / df) : 0.0f), 0, 63);
            m[g]  = (uint8_t)clip_int((int)lrintf((dmf > 0.0f) ? (mn[g] / dmf) : 0.0f), 0, 63);
            float eff_s = df * (float)sc[g];
            float eff_m = dmf * (float)m[g];
            float inv_s = (eff_s != 0.0f) ? (1.0f / eff_s) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                int qv = (eff_s != 0.0f) ? clip_int((int)lrintf((x[g * 32 + i] + eff_m) * inv_s), 0, 31) : 0;
                q[g * 32 + i] = (uint8_t)qv;
            }
        }
        memcpy(dst, &dh, 2);
        memcpy(dst + 2, &dmh, 2);
        pack_k4_scales(sc, m, dst + 4);
        uint8_t *qh = dst + 16;
        uint8_t *qs = dst + 48;
        memset(qh, 0, 32);
        for (int c = 0; c < 4; ++c) {
            for (int i = 0; i < 32; ++i) {
                uint8_t lo = q[c * 64 + i];
                uint8_t hi = q[c * 64 + 32 + i];
                qs[c * 32 + i] = (uint8_t)((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
                qh[i] |= (uint8_t)((((lo >> 4) & 1u) << (2 * c)) | (((hi >> 4) & 1u) << (2 * c + 1)));
            }
        }
    }
}

/* ------------------------------------------------------- Q6_K (256 -> 210 B) */
void quant_q6_k_c(
    const float *W, const float *imp, uint8_t *out,
    int n_blocks, int n_threads
) {
    if (n_threads < 1) n_threads = 1;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int b = 0; b < n_blocks; ++b) {
        const float *x = W + (size_t)b * 256;
        const float *sw = imp ? (imp + (size_t)b * 256) : NULL;
        uint8_t *dst = out + (size_t)b * 210;

        float scale[16];
        float amax = 0.0f;
        for (int g = 0; g < 16; ++g) {
            sym_quant_sub(x + g * 16, sw ? (sw + g * 16) : NULL, 16, 32, &scale[g]);
            float a = fabsf(scale[g]);
            if (a > amax) amax = a;
        }
        float df;
        uint16_t dh = round_fp16(amax / 128.0f, &df);
        int8_t sc[16];
        uint8_t u[256];
        for (int g = 0; g < 16; ++g) {
            sc[g] = (int8_t)clip_int((int)lrintf((df > 0.0f) ? (scale[g] / df) : 0.0f), -128, 127);
            float eff = df * (float)sc[g];
            float inv = (eff != 0.0f) ? (1.0f / eff) : 0.0f;
            for (int i = 0; i < 16; ++i) {
                int qv = (eff != 0.0f) ? clip_int((int)lrintf(x[g * 16 + i] * inv), -32, 31) : 0;
                u[g * 16 + i] = (uint8_t)(qv + 32);
            }
        }
        uint8_t *ql = dst;
        uint8_t *qh = dst + 128;
        for (int half = 0; half < 2; ++half) {
            int o = half * 128;
            for (int i = 0; i < 32; ++i) {
                uint8_t q1 = u[o + i], q2 = u[o + 32 + i], q3 = u[o + 64 + i], q4 = u[o + 96 + i];
                ql[half * 64 + i]      = (uint8_t)((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
                ql[half * 64 + 32 + i] = (uint8_t)((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4));
                qh[half * 32 + i]      = (uint8_t)((q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6));
            }
        }
        memcpy(dst + 192, sc, 16);
        memcpy(dst + 208, &dh, 2);
    }
}
