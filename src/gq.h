/* SPDX-License-Identifier: Apache-2.0 */
/* gq.h - GEMV kernels for the ggml weight formats of unsloth's DeepSeek-V4.1-Flash-1214
 * UD-IQ1_M (from the UD-Q2_K_XL engine; IQ1_S, Q5_K GEMV and IQ4_NL rows new).
 *
 *   F32 / BF16  router, hyper-connection mixes / compressor, indexer projections
 *   Q8_0        shared expert (layers 0-26), token embedding, DSpark trunk
 *   Q6_K        attention, lm_head, engram kv projection
 *   Q5_K        shared expert (layers 27-39)
 *   IQ4_NL      engram table (row lookup only)
 *   IQ1_S / IQ2_XXS / IQ2_XS              expert gate, up
 *   IQ1_S / IQ2_XXS / IQ2_S / IQ2_XS      expert down
 *   IQ3_XXS / IQ3_S / IQ4_XS / MXFP4      other quants; MXFP4 all DSpark experts
 *
 * Every *_rows kernel forms each weight exactly as ggml's dequantize_row_* does and uses
 * ONE accumulation scheme: element i goes to lane i%16 of accumulator (i/16)%4, then a
 * fixed reduction tree. So a fused row equals dequantise-then-ds_f32_rows to the bit, and
 * results do not depend on how rows are split over threads or ranks. */
#ifndef DS_GQ_H
#define DS_GQ_H

#include <stddef.h>
#include <stdint.h>

/* ggml type ids, as stored in GGUF tensor infos */
enum { DS_F32 = 0, DS_F16 = 1, DS_Q8_0 = 8, DS_Q5_K = 13, DS_Q6_K = 14, DS_IQ2_XXS = 16, DS_IQ2_XS = 17,
       DS_IQ3_XXS = 18, DS_IQ1_S = 19, DS_IQ4_NL = 20, DS_IQ3_S = 21, DS_IQ2_S = 22, DS_IQ4_XS = 23,
       DS_BF16 = 30, DS_MXFP4 = 39,
       /* engine-internal layouts (same bytes, repacked at load by ds_repack) */
       DS_IQ1_SR = 1019, DS_IQ2_XXSR = 1016 };

#define DS_QK 256

/* Bytes of one row of `in` weights of ggml type t; 0 if unsupported or not a block multiple. */
static inline size_t ds_row_bytes(int t, int64_t in)
{
    switch (t) {
    case DS_F32:     return (size_t)in * 4;
    case DS_F16:
    case DS_BF16:    return (size_t)in * 2;
    case DS_Q8_0:    return in % 32 ? 0 : (size_t)in / 32 * 34;
    case DS_Q5_K:    return in % DS_QK ? 0 : (size_t)in / DS_QK * 176;
    case DS_Q6_K:    return in % DS_QK ? 0 : (size_t)in / DS_QK * 210;
    case DS_IQ2_XXS:
    case DS_IQ2_XXSR: return in % DS_QK ? 0 : (size_t)in / DS_QK * 66;
    case DS_IQ2_XS:  return in % DS_QK ? 0 : (size_t)in / DS_QK * 74;
    case DS_IQ2_S:   return in % DS_QK ? 0 : (size_t)in / DS_QK * 82;
    case DS_IQ3_XXS: return in % DS_QK ? 0 : (size_t)in / DS_QK * 98;
    case DS_IQ3_S:   return in % DS_QK ? 0 : (size_t)in / DS_QK * 110;
    case DS_IQ4_XS:  return in % DS_QK ? 0 : (size_t)in / DS_QK * 136;
    case DS_IQ1_S:
    case DS_IQ1_SR:  return in % DS_QK ? 0 : (size_t)in / DS_QK * 50;
    case DS_IQ4_NL:  return in % 32 ? 0 : (size_t)in / 32 * 18;
    case DS_MXFP4:   return in % 32 ? 0 : (size_t)in / 32 * 17;
    default:         return 0;
    }
}

const char *ds_type_name(int t);

/* prefetch distances in bytes ahead of the weight stream; ds_gq_init reads DS_PF, DS_PF_IQ */
extern int ds_pf, ds_pf_iq;
/* per-thread epoch the caller bumps whenever activation buffers may have changed (every sync):
 * kernels may reuse per-activation preparation within one epoch (0: never) */
extern __thread unsigned ds_gq_epoch;
/* end of the caller's contiguous run of rows (NULL: each call's own rows): the int8 kernels'
 * prefetches stop there instead of at each call's last row */
extern __thread const void *ds_pf_run;
void ds_gq_init(void);

/* Dequantise n weights (a block multiple) of type t to fp32, exactly as ggml does. */
void ds_dequant(int t, const void *src, float *dst, int64_t n);

/* Repack `bytes` of rows of type *t in place into the engine's faster layout of the same size, if
 * it has one (IQ1_S -> DS_IQ1_SR, IQ2_XXS -> DS_IQ2_XXSR: ordered by step, the block scales first
 * in each row, see gq.c); whole rows of `in` weights; updates *t. */
void ds_repack(int *t, void *p, size_t bytes, int in);

/* y[o] = W[o] . x for o in [o0, o1); W points at row 0, rows of `in` weights of type t.
 * in must be a multiple of 64 (and of the type's block). */
void ds_rows(int t, float *y, const float *x, const void *W, int in, int o0, int o1);

/* T <= DS_MAXT tokens at once: Y[k][o] = W[o] . X[k], each row read once for all tokens; per
 * token bit-identical to ds_rows (the Kimi K3 *_rows_q8_P scheme) */
#define DS_MAXT 8
void ds_rows_P(int t, float *const *Y, const float *const *X, int T, const void *W, int in, int o0, int o1);

/* fp32 to Q8_0 (n % 32 == 0): per 32 weights d = amax / 127 (fp16), q = round(x / d) */
void ds_quant_q80(const float *x, void *dst, int64_t n);

/* int8 activations (DS_ACT_Q8): xq[n] and one scale per 256 (dx[n/256]), n % 256 == 0.
 * Faster integer kernels, deterministic, NOT bit-identical to the fp32 ones. */
void ds_quant_x(int8_t *xq, float *dx, const float *x, int n);
/* 1 when ds_rows_q8 supports type t in this build (AVX-512 VNNI). */
int  ds_have_q8(int t);
void ds_rows_q8(int t, float *y, const int8_t *xq, const float *dx, const void *W, int in,
                int o0, int o1);
void ds_rows_q8_P(int t, float *const *Y, const int8_t *const *XQ, const float *const *DX, int T,
                  const void *W, int in, int o0, int o1);

#endif /* DS_GQ_H */
