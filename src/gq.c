/* SPDX-License-Identifier: Apache-2.0 */
/* gq.c - see gq.h. Q8_0 / IQ2_XS / IQ3_XXS kernels ported from the Kimi K3 engine
 * (libxsmm/kimi-k3-in-c, src/core/k3_gq.c); Q6_K, IQ4_XS, F32, BF16 rows new. */
#include "gq.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "ggml_iq_grids.h"

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#define DS_AVX512 1
#include <immintrin.h>
#endif
#if defined(DS_AVX512) && defined(__AVX512VNNI__)
#define DS_VNNI 1
#endif

typedef struct { uint16_t d; int8_t qs[32]; } __attribute__((packed)) BQ80;
typedef struct { uint16_t d, dmin; uint8_t scales[12], qh[32], qs[128]; } __attribute__((packed)) BQ5K;
typedef struct { uint8_t ql[128], qh[64]; int8_t scales[16]; uint16_t d; } __attribute__((packed)) BQ6K;
typedef struct { uint16_t d; uint16_t qs[DS_QK / 8]; uint8_t sc[DS_QK / 32]; } __attribute__((packed)) BIQ2XS;
typedef struct { uint16_t d; uint8_t qs[3 * DS_QK / 8]; } __attribute__((packed)) BIQ3XXS;
typedef struct { uint16_t d, scales_h; uint8_t scales_l[4], qs[128]; } __attribute__((packed)) BIQ4XS;
typedef struct { uint16_t d; uint16_t qs[DS_QK / 8]; } __attribute__((packed)) BIQ2XXS;
typedef struct { uint16_t d; uint8_t qs[DS_QK / 4], qh[DS_QK / 32], scales[DS_QK / 32]; } __attribute__((packed)) BIQ2S;
typedef struct { uint16_t d; uint8_t qs[DS_QK / 4], qh[DS_QK / 32], signs[DS_QK / 8], scales[DS_QK / 64]; } __attribute__((packed)) BIQ3S;
typedef struct { uint8_t e; uint8_t qs[16]; } __attribute__((packed)) BMXFP4;
typedef struct { uint16_t d; uint8_t qs[DS_QK / 8]; uint16_t qh[DS_QK / 32]; } __attribute__((packed)) BIQ1S;
typedef struct { uint16_t d; uint8_t qs[16]; } __attribute__((packed)) BIQ4NL;
_Static_assert(sizeof(BQ80) == 34, "q8_0");
_Static_assert(sizeof(BQ5K) == 176, "q5_K");
_Static_assert(sizeof(BQ6K) == 210, "q6_K");
_Static_assert(sizeof(BIQ2XS) == 74, "iq2_xs");
_Static_assert(sizeof(BIQ3XXS) == 98, "iq3_xxs");
_Static_assert(sizeof(BIQ4XS) == 136, "iq4_xs");
_Static_assert(sizeof(BIQ2XXS) == 66, "iq2_xxs");
_Static_assert(sizeof(BIQ2S) == 82, "iq2_s");
_Static_assert(sizeof(BIQ3S) == 110, "iq3_s");
_Static_assert(sizeof(BMXFP4) == 17, "mxfp4");
_Static_assert(sizeof(BIQ1S) == 50, "iq1_s");
_Static_assert(sizeof(BIQ4NL) == 18, "iq4_nl");

/* prefetch distances (bytes): dense rows, and the expert streams (short, scattered);
 * DS_PF / DS_PF_IQ override them (see ds_gq_init) */
int ds_pf = 1024, ds_pf_iq = 1024;   /* GNR sweep (job 423102) best */
__thread unsigned ds_gq_epoch;
__thread const void *ds_pf_run;
#define DS_PF ds_pf
#define DS_PF_IQ ds_pf_iq

void ds_gq_init(void)
{
    if (getenv("DS_PF")) ds_pf = atoi(getenv("DS_PF"));
    if (getenv("DS_PF_IQ")) ds_pf_iq = atoi(getenv("DS_PF_IQ"));
}

const char *ds_type_name(int t)
{
    switch (t) {
    case DS_F32: return "F32"; case DS_F16: return "F16"; case DS_BF16: return "BF16";
    case DS_Q8_0: return "Q8_0"; case DS_Q5_K: return "Q5_K"; case DS_Q6_K: return "Q6_K";
    case DS_IQ2_XS: return "IQ2_XS"; case DS_IQ3_XXS: return "IQ3_XXS"; case DS_IQ4_XS: return "IQ4_XS";
    case DS_IQ2_XXS: return "IQ2_XXS"; case DS_IQ2_S: return "IQ2_S"; case DS_IQ3_S: return "IQ3_S";
    case DS_MXFP4: return "MXFP4"; case DS_IQ1_S: return "IQ1_S"; case DS_IQ4_NL: return "IQ4_NL";
    case DS_IQ1_SR: return "IQ1_S/r"; case DS_IQ2_XXSR: return "IQ2_XXS/r";
    default: return "?";
    }
}

static inline float h2f(uint16_t h)
{
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    union { uint32_t u; float f; } v;
    if (e == 0) {
        v.f = ldexpf((float)m, -24);
        v.u |= s;
        return v.f;
    }
    v.u = s | (e == 31 ? 0x7f800000u | (m << 13) : ((e + 112) << 23) | (m << 13));
    return v.f;
#endif
}

static inline float bf2f(uint16_t h)
{
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)h << 16;
    return v.f;
}

/* ggml_e8m0_to_fp32_half: 2^(x - 128), the MXFP4 block scale (codes are 2 x E2M1) */
static inline float e8m0h(uint8_t x)
{
    union { uint32_t u; float f; } v;
    v.u = x < 2 ? 0x00200000u << x : (uint32_t)(x - 1) << 23;
    return v.f;
}

/* ------------------------------------------------------------- reference dequant */
static void deq_q80(const BQ80 *b, float *y)
{
    const float d = h2f(b->d);
    for (int j = 0; j < 32; j++) y[j] = b->qs[j] * d;
}

static inline void scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m)
{
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

static void deq_q5k(const BQ5K *b, float *y)
{
    const uint8_t *ql = b->qs, *qh = b->qh;
    const float d = h2f(b->d), min = h2f(b->dmin);
    int is = 0;
    uint8_t sc, m, u1 = 1, u2 = 2;
    for (int j = 0; j < DS_QK; j += 64) {
        scale_min_k4(is + 0, b->scales, &sc, &m);
        const float d1 = d * sc, m1 = min * m;
        scale_min_k4(is + 1, b->scales, &sc, &m);
        const float d2 = d * sc, m2 = min * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
        ql += 32; is += 2;
        u1 <<= 2; u2 <<= 2;
    }
}

static void deq_q6k(const BQ6K *b, float *y)
{
    const float d = h2f(b->d);
    const uint8_t *ql = b->ql, *qh = b->qh;
    const int8_t *sc = b->scales;
    for (int n = 0; n < DS_QK; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = d * sc[is + 0] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
        }
        y += 128; ql += 64; qh += 32; sc += 8;
    }
}

static void deq_iq2xs(const BIQ2XS *b, float *y)
{
    const float d = h2f(b->d);
    float db[2];
    for (int ib32 = 0; ib32 < DS_QK / 32; ++ib32) {
        db[0] = d * (0.5f + (b->sc[ib32] & 0xf)) * 0.25f;
        db[1] = d * (0.5f + (b->sc[ib32] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = b->qs[4 * ib32 + l];
            const uint8_t *grid = (const uint8_t *)(iq2xs_grid + (q & 511));
            const uint8_t signs = ksigns_iq2xs[q >> 9];
            for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
    }
}

static void deq_iq3xxs(const BIQ3XXS *b, float *y)
{
    const float d = h2f(b->d);
    const uint8_t *qs = b->qs, *sas = b->qs + DS_QK / 4;
    for (int ib32 = 0; ib32 < DS_QK / 32; ++ib32) {
        uint32_t aux;
        memcpy(&aux, sas + 4 * ib32, 4);
        const float db = d * (0.5f + (aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = ksigns_iq2xs[(aux >> 7 * l) & 127];
            const uint8_t *g1 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 0]);
            const uint8_t *g2 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 1]);
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db * g1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                y[j + 4] = db * g2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 8;
    }
}

static inline float iq4xs_dl(const BIQ4XS *b, int ib)
{
    const int ls = ((b->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((b->scales_h >> 2 * ib) & 3) << 4);
    return h2f(b->d) * (ls - 32);
}

static void deq_iq4xs(const BIQ4XS *b, float *y)
{
    const uint8_t *qs = b->qs;
    for (int ib = 0; ib < DS_QK / 32; ++ib) {
        const float dl = iq4xs_dl(b, ib);
        for (int j = 0; j < 16; ++j) {
            y[j + 0] = dl * kvalues_iq4nl[qs[j] & 0xf];
            y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
        }
        y += 32;
        qs += 16;
    }
}

static void deq_iq2xxs(const BIQ2XXS *b, float *y)
{
    const float d = h2f(b->d);
    uint32_t aux32[2];
    const uint8_t *aux8 = (const uint8_t *)aux32;
    for (int ib32 = 0; ib32 < DS_QK / 32; ++ib32) {
        memcpy(aux32, b->qs + 4 * ib32, 2 * sizeof(uint32_t));
        const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t *grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
            const uint8_t signs = ksigns_iq2xs[(aux32[1] >> 7 * l) & 127];
            for (int j = 0; j < 8; ++j) y[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
    }
}

static void deq_iq2s(const BIQ2S *b, float *y)
{
    const float d = h2f(b->d);
    const uint8_t *qs = b->qs, *qh = b->qh, *signs = b->qs + DS_QK / 8;
    for (int ib32 = 0; ib32 < DS_QK / 32; ++ib32) {
        const float db[2] = { d * (0.5f + (b->scales[ib32] & 0xf)) * 0.25f, d * (0.5f + (b->scales[ib32] >> 4)) * 0.25f };
        for (int l = 0; l < 4; ++l) {
            const uint8_t *grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8 - 2 * l) & 0x300)));
            for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
        qs += 4;
        signs += 4;
    }
}

static void deq_iq3s(const BIQ3S *b, float *y)
{
    const float d = h2f(b->d);
    const uint8_t *qs = b->qs, *qh = b->qh, *signs = b->signs;
    for (int ib32 = 0; ib32 < DS_QK / 32; ib32 += 2) {
        for (int h = 0; h < 2; h++) {
            const float db = d * (1 + 2 * (h ? b->scales[ib32 / 2] >> 4 : b->scales[ib32 / 2] & 0xf));
            for (int l = 0; l < 4; ++l) {
                const uint8_t *g1 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 0] | ((qh[h] << (8 - 2 * l)) & 256)));
                const uint8_t *g2 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 1] | ((qh[h] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * g1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db * g2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
            signs += 4;
        }
        qh += 2;
    }
}

static void deq_mxfp4(const BMXFP4 *b, float *y)
{
    const float d = e8m0h(b->e);
    for (int j = 0; j < 16; ++j) {
        y[j] = kvalues_fp4[b->qs[j] & 0x0F] * d;
        y[j + 16] = kvalues_fp4[b->qs[j] >> 4] * d;
    }
}

/* IQ1_S: per 32 weights a 3-bit scale (2s + 1), a +-1/8 shift and 4 grid indices of 11 bits
 * into the {-1, 0, 1}^8 grid: w = d (2s + 1) (g + delta) */
#define IQ1S_DELTA 0.125f
static void deq_iq1s(const BIQ1S *b, float *y)
{
    const float d = h2f(b->d);
    const uint8_t *qs = b->qs;
    for (int ib = 0; ib < DS_QK / 32; ++ib) {
        const uint16_t qh = b->qh[ib];
        const float dl = d * (2 * ((qh >> 12) & 7) + 1);
        const float delta = qh & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int l = 0; l < 4; ++l) {
            const int8_t *grid = (const int8_t *)(iq1s_grid + (qs[l] | (((qh >> 3 * l) & 7) << 8)));
            for (int j = 0; j < 8; ++j) y[j] = dl * (grid[j] + delta);
            y += 8;
        }
        qs += 4;
    }
}

/* DS_IQ1_SR: an IQ1_S block with its 32 grid index bytes ordered by step: qs[8 j + b] = index of
 * group j of 32-block b (ggml: qs[4 b + j]); d and qh as in ggml. Step j's eight groups then
 * cover the same lanes (two per 32-block) of every 64-weight vector, so a lane keeps one block
 * scale for the whole 256 (see iq1sr_row_q8_g). */
static void iq1sr_unpack(const BIQ1S *r, BIQ1S *c)
{
    c->d = r->d;
    memcpy(c->qh, r->qh, sizeof c->qh);
    for (int b = 0; b < 8; b++)
        for (int j = 0; j < 4; j++) c->qs[4 * b + j] = r->qs[8 * j + b];
}

/* rows of the /r layouts: the nb fp16 block scales first, then the nb blocks without them (the
 * kernels convert a row's scales once instead of per block) */
#define RH_MAXNB 64
static void row_hdr_pack(unsigned char *row, int nb, int bsz)
{
    unsigned char tmp[RH_MAXNB * 66];
    memcpy(tmp, row, (size_t)nb * bsz);
    for (int i = 0; i < nb; i++) {
        memcpy(row + 2 * i, tmp + (size_t)i * bsz, 2);
        memcpy(row + 2 * nb + (size_t)i * (bsz - 2), tmp + (size_t)i * bsz + 2, bsz - 2);
    }
}
static void row_hdr_block(const unsigned char *row, int nb, int bsz, int i, void *blk)
{
    memcpy(blk, row + 2 * i, 2);
    memcpy((unsigned char *)blk + 2, row + 2 * nb + (size_t)i * (bsz - 2), bsz - 2);
}

void ds_repack(int *t, void *p, size_t bytes, int in)
{
    const int nb = in / DS_QK;
    if (in % DS_QK || nb > RH_MAXNB || (*t != DS_IQ2_XXS && *t != DS_IQ1_S)) return;
    const int bsz = *t == DS_IQ2_XXS ? (int)sizeof(BIQ2XXS) : (int)sizeof(BIQ1S);
    if (*t == DS_IQ2_XXS) {
        BIQ2XXS *b = (BIQ2XXS *)p;
        for (size_t i = 0; i < bytes / sizeof(BIQ2XXS); i++) {
            uint8_t c[64], r[64];
            memcpy(c, b[i].qs, 64);
            uint64_t sw[4] = { 0, 0, 0, 0 };
            for (int g = 0; g < 8; g++) {
                uint32_t w;
                memcpy(&w, c + 8 * g + 4, 4);
                for (int j = 0; j < 4; j++) {
                    r[8 * j + g] = c[8 * g + j];
                    sw[j] |= (uint64_t)((w >> 7 * j) & 127) << 7 * g;
                }
                sw[g / 2] |= (uint64_t)(w >> 28) << (56 + 4 * (g % 2));
            }
            memcpy(r + 32, sw, 32);
            memcpy(b[i].qs, r, 64);
        }
        *t = DS_IQ2_XXSR;
    } else {
        BIQ1S *b = (BIQ1S *)p;
        for (size_t i = 0; i < bytes / sizeof(BIQ1S); i++) {
            uint8_t q[32];
            for (int bb = 0; bb < 8; bb++)
                for (int j = 0; j < 4; j++) q[8 * j + bb] = b[i].qs[4 * bb + j];
            memcpy(b[i].qs, q, 32);
        }
        *t = DS_IQ1_SR;
    }
    for (size_t o = 0; o + (size_t)nb * bsz <= bytes; o += (size_t)nb * bsz) row_hdr_pack((unsigned char *)p + o, nb, bsz);
}

/* DS_IQ2_XXSR: an IQ2_XXS block ordered by step, same 66 bytes: qs bytes 8 j + g = grid index of
 * group j of 32-block g (ggml: 8 g + j); qword j of bytes 32..63 = the 7-bit sign fields of
 * group j of the blocks 0..7 at bits 7 g, the 4-bit scales of blocks 2 j, 2 j + 1 at bits 56, 60.
 * One multishift + table lookup gives step j's 64 sign bits as qword j, the scales one vector per
 * 256 (see iq2xxsr_row_q8_g). */
static void iq2xxsr_unpack(const BIQ2XXS *r, BIQ2XXS *c)
{
    const uint8_t *q = (const uint8_t *)r->qs;
    uint8_t o[64];
    uint64_t sw[4];
    memcpy(sw, q + 32, 32);
    for (int g = 0; g < 8; g++) {
        uint32_t w = (uint32_t)((sw[g / 2] >> (56 + 4 * (g % 2))) & 15) << 28;
        for (int j = 0; j < 4; j++) {
            o[8 * g + j] = q[8 * j + g];
            w |= (uint32_t)((sw[j] >> 7 * g) & 127) << 7 * j;
        }
        memcpy(o + 8 * g + 4, &w, 4);
    }
    c->d = r->d;
    memcpy(c->qs, o, 64);
}

static void deq_iq4nl(const BIQ4NL *b, float *y)
{
    const float d = h2f(b->d);
    for (int j = 0; j < 16; ++j) {
        y[j] = d * kvalues_iq4nl[b->qs[j] & 0xf];
        y[j + 16] = d * kvalues_iq4nl[b->qs[j] >> 4];
    }
}

void ds_dequant(int t, const void *src, float *dst, int64_t n)
{
    const unsigned char *p = (const unsigned char *)src;
    switch (t) {
    case DS_F32: memcpy(dst, src, (size_t)n * 4); break;
    case DS_F16: for (int64_t i = 0; i < n; i++) dst[i] = h2f(((const uint16_t *)src)[i]); break;
    case DS_BF16: for (int64_t i = 0; i < n; i++) dst[i] = bf2f(((const uint16_t *)src)[i]); break;
    case DS_Q8_0: for (int64_t i = 0; i < n / 32; i++) deq_q80((const BQ80 *)p + i, dst + i * 32); break;
    case DS_Q5_K: for (int64_t i = 0; i < n / DS_QK; i++) deq_q5k((const BQ5K *)p + i, dst + i * DS_QK); break;
    case DS_Q6_K: for (int64_t i = 0; i < n / DS_QK; i++) deq_q6k((const BQ6K *)p + i, dst + i * DS_QK); break;
    case DS_IQ2_XS: for (int64_t i = 0; i < n / DS_QK; i++) deq_iq2xs((const BIQ2XS *)p + i, dst + i * DS_QK); break;
    case DS_IQ3_XXS: for (int64_t i = 0; i < n / DS_QK; i++) deq_iq3xxs((const BIQ3XXS *)p + i, dst + i * DS_QK); break;
    case DS_IQ4_XS: for (int64_t i = 0; i < n / DS_QK; i++) deq_iq4xs((const BIQ4XS *)p + i, dst + i * DS_QK); break;
    case DS_IQ2_XXS: for (int64_t i = 0; i < n / DS_QK; i++) deq_iq2xxs((const BIQ2XXS *)p + i, dst + i * DS_QK); break;
    case DS_IQ2_S: for (int64_t i = 0; i < n / DS_QK; i++) deq_iq2s((const BIQ2S *)p + i, dst + i * DS_QK); break;
    case DS_IQ3_S: for (int64_t i = 0; i < n / DS_QK; i++) deq_iq3s((const BIQ3S *)p + i, dst + i * DS_QK); break;
    case DS_MXFP4: for (int64_t i = 0; i < n / 32; i++) deq_mxfp4((const BMXFP4 *)p + i, dst + i * 32); break;
    case DS_IQ1_S: for (int64_t i = 0; i < n / DS_QK; i++) deq_iq1s((const BIQ1S *)p + i, dst + i * DS_QK); break;
    case DS_IQ1_SR:   /* one row */
        for (int64_t i = 0; i < n / DS_QK; i++) {
            BIQ1S rb, c;
            row_hdr_block(p, (int)(n / DS_QK), (int)sizeof(BIQ1S), (int)i, &rb);
            iq1sr_unpack(&rb, &c);
            deq_iq1s(&c, dst + i * DS_QK);
        }
        break;
    case DS_IQ2_XXSR:   /* one row */
        for (int64_t i = 0; i < n / DS_QK; i++) {
            BIQ2XXS rb, c;
            row_hdr_block(p, (int)(n / DS_QK), (int)sizeof(BIQ2XXS), (int)i, &rb);
            iq2xxsr_unpack(&rb, &c);
            deq_iq2xxs(&c, dst + i * DS_QK);
        }
        break;
    case DS_IQ4_NL: for (int64_t i = 0; i < n / 32; i++) deq_iq4nl((const BIQ4NL *)p + i, dst + i * 32); break;
    default: memset(dst, 0, (size_t)n * 4); break;
    }
}

/* ------------------------------------------- portable path: the same lane scheme */
/* acc[c][l] holds elements i with (i/16)%4 == c, i%16 == l; the reduction is v512_sum's tree. */
static float red64(float a[4][16])
{
    float s[16], h[8], q[4];
    for (int l = 0; l < 16; l++) s[l] = (a[0][l] + a[1][l]) + (a[2][l] + a[3][l]);
    for (int l = 0; l < 8; l++) h[l] = s[l] + s[l + 8];
    for (int l = 0; l < 4; l++) q[l] = h[l] + h[l + 4];
    return (q[0] + q[2]) + (q[1] + q[3]);
}

static void rows_scalar(int t, float *y, const float *x, const void *W, int in, int o0, int o1)
{
    const int blk = t == DS_F32 || t == DS_BF16 || t == DS_F16 ? 64 : t == DS_Q8_0 || t == DS_MXFP4 || t == DS_IQ4_NL ? 32 : DS_QK;
    const size_t rb = ds_row_bytes(t, in), bb = rb / (size_t)(in / blk);
    float w[DS_QK];
    for (int o = o0; o < o1; o++) {
        const unsigned char *row = (const unsigned char *)W + (size_t)o * rb;
        float a[4][16] = { { 0 } };
        for (int i = 0; i < in; i += blk) {
            ds_dequant(t, row + (size_t)(i / blk) * bb, w, blk);
            for (int j = 0; j < blk; j++) a[((i + j) >> 4) & 3][(i + j) & 15] = fmaf(w[j], x[i + j], a[((i + j) >> 4) & 3][(i + j) & 15]);
        }
        y[o] = red64(a);
    }
}

#if defined(DS_AVX512)
static inline float v512_sum(const __m512 a[4])
{
    const __m512 s = _mm512_add_ps(_mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3]));
    const __m256 h = _mm256_add_ps(_mm512_castps512_ps256(s),
        _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s), 1)));
    __m128 q = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
    q = _mm_add_ps(q, _mm_movehl_ps(q, q));
    q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 1));
    return _mm_cvtss_f32(q);
}

#define I8X16(w, k) _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32((w), (k))))

/* Multi-token rows (the Kimi K3 k3_*_rows_q8_P scheme): a *_row_g decodes one row once and
 * feeds G <= GMAX tokens' accumulators, per token in exactly the single-token order; the
 * single-token kernels are its G = 1 case, so any T gives the T = 1 result bit for bit. */
#define GMAX 4
#define AI static inline __attribute__((always_inline))
#define GDISPATCH(fn, ...) do { if (G == 4) fn(__VA_ARGS__, 4); else if (G == 3) fn(__VA_ARGS__, 3); \
                                else if (G == 2) fn(__VA_ARGS__, 2); else fn(__VA_ARGS__, 1); } while (0)
#define ZEROG(a) for (int g_ = 0; g_ < G; g_++) for (int k_ = 0; k_ < 4; k_++) (a)[g_][k_] = _mm512_setzero_ps()
#define DEF_ROWS_P(name, rowfn, RT, ty)                                                        \
static void name(float *const *Y, const float *const *X, int T, const void *W, int in, int o0, int o1) \
{                                                                                              \
    const size_t rb = ds_row_bytes(ty, in);                                                    \
    for (int o = o0; o < o1; o++) {                                                            \
        const RT *r = (const RT *)((const unsigned char *)W + (size_t)o * rb);                 \
        for (int t = 0; t < T; t += GMAX) {                                                    \
            const int G = T - t < GMAX ? T - t : GMAX;                                         \
            GDISPATCH(rowfn, Y + t, X + t, r, in, o);                                          \
        }                                                                                      \
    }                                                                                          \
}

AI void f32_row_g(float *const *Y, const float *const *X, const float *w, int in, int o, const int G)
{
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += 64) {
        _mm_prefetch((const char *)(w + i) + DS_PF, _MM_HINT_T0);
        _mm_prefetch((const char *)(w + i) + DS_PF + 64, _MM_HINT_T0);
        _mm_prefetch((const char *)(w + i) + DS_PF + 128, _MM_HINT_T0);
        _mm_prefetch((const char *)(w + i) + DS_PF + 192, _MM_HINT_T0);
        for (int k = 0; k < 4; k++) {
            const __m512 wv = _mm512_loadu_ps(w + i + 16 * k);
            for (int g = 0; g < G; g++) a[g][k] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(X[g] + i + 16 * k), a[g][k]);
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

AI void bf16_row_g(float *const *Y, const float *const *X, const uint16_t *w, int in, int o, const int G)
{
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += 64)
        for (int k = 0; k < 4; k++) {
            const __m512 wv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256((const __m256i *)(w + i + 16 * k))), 16));
            for (int g = 0; g < G; g++) a[g][k] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(X[g] + i + 16 * k), a[g][k]);
        }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

AI void q80_row_g(float *const *Y, const float *const *X, const BQ80 *b, int in, int o, const int G)
{
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += 64, b += 2) {
        _mm_prefetch((const char *)b + DS_PF, _MM_HINT_T0);
        _mm_prefetch((const char *)b + DS_PF + 64, _MM_HINT_T0);
        for (int k = 0; k < 4; k++) {
            const BQ80 *bk = b + (k >> 1);
            const __m512 w = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                _mm_loadu_si128((const __m128i *)(bk->qs + 16 * (k & 1))))), _mm512_set1_ps(h2f(bk->d)));
            for (int g = 0; g < G; g++) a[g][k] = _mm512_fmadd_ps(w, _mm512_loadu_ps(X[g] + i + 16 * k), a[g][k]);
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

/* 128 Q6_K codes (half a block) as two vectors of 64 int8 values q - 32, in order */
static inline void q6k_half(const uint8_t *ql, const uint8_t *qh, __m512i *q0, __m512i *q1)
{
    const __m512i m4 = _mm512_set1_epi8(0x0F), m2 = _mm512_set1_epi8(0x03), o32 = _mm512_set1_epi8(32);
    const __m512i L = _mm512_loadu_si512((const void *)ql);
    const __m256i h = _mm256_loadu_si256((const __m256i *)qh);
    const __m512i H = _mm512_inserti64x4(_mm512_castsi256_si512(h), h, 1);
    /* weights 0-31 take qh bits 0-1, 32-63 bits 2-3, 64-95 bits 4-5, 96-127 bits 6-7 */
    const __m512i c01 = _mm512_inserti64x4(_mm512_set1_epi16(0), _mm256_set1_epi16(2), 1);
    const __m512i c23 = _mm512_inserti64x4(_mm512_set1_epi16(4), _mm256_set1_epi16(6), 1);
    const __m512i hl = _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi16(H, c01), m2), 4);
    const __m512i hh = _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi16(H, c23), m2), 4);
    *q0 = _mm512_sub_epi8(_mm512_or_si512(_mm512_and_si512(L, m4), hl), o32);
    *q1 = _mm512_sub_epi8(_mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(L, 4), m4), hh), o32);
}

AI void q6k_row_g(float *const *Y, const float *const *X, const BQ6K *b, int in, int o, const int G)
{
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch((const char *)b + DS_PF, _MM_HINT_T0);
        _mm_prefetch((const char *)b + DS_PF + 64, _MM_HINT_T0);
        _mm_prefetch((const char *)b + DS_PF + 128, _MM_HINT_T0);
        _mm_prefetch((const char *)b + DS_PF + 192, _MM_HINT_T0);
        const float d = h2f(b->d);
        for (int h = 0; h < 2; h++) {
            __m512i q[2];
            q6k_half(b->ql + 64 * h, b->qh + 32 * h, &q[0], &q[1]);
#define Q6K_K(k) do {                                                                                     \
                const __m512 w = _mm512_mul_ps(I8X16(q[(k) >> 2], (k) & 3), _mm512_set1_ps(d * b->scales[8 * h + (k)])); \
                for (int g = 0; g < G; g++)                                                               \
                    a[g][(k) & 3] = _mm512_fmadd_ps(w, _mm512_loadu_ps(X[g] + i + 128 * h + 16 * (k)), a[g][(k) & 3]); \
            } while (0)
            Q6K_K(0); Q6K_K(1); Q6K_K(2); Q6K_K(3); Q6K_K(4); Q6K_K(5); Q6K_K(6); Q6K_K(7);
#undef Q6K_K
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

AI void iq4xs_row_g(float *const *Y, const float *const *X, const BIQ4XS *b, int in, int o, const int G)
{
    const __m128i kv = _mm_loadu_si128((const __m128i *)kvalues_iq4nl), m4 = _mm_set1_epi8(0x0F);
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch((const char *)b + DS_PF_IQ, _MM_HINT_T0);
        _mm_prefetch((const char *)b + DS_PF_IQ + 64, _MM_HINT_T0);
        _mm_prefetch((const char *)b + DS_PF_IQ + 128, _MM_HINT_T0);
        for (int ib = 0; ib < 8; ib++) {
            const __m128i q = _mm_loadu_si128((const __m128i *)(b->qs + 16 * ib));
            const __m128i vl = _mm_shuffle_epi8(kv, _mm_and_si128(q, m4));
            const __m128i vh = _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
            const __m512 dl = _mm512_set1_ps(iq4xs_dl(b, ib));
            const __m512 wl = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(vl)), dl);
            const __m512 wh = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(vh)), dl);
            const int c = (2 * ib) & 3;
            for (int g = 0; g < G; g++) {
                const float *xb = X[g] + i + 32 * ib;
                a[g][c] = _mm512_fmadd_ps(wl, _mm512_loadu_ps(xb), a[g][c]);
                a[g][c + 1] = _mm512_fmadd_ps(wh, _mm512_loadu_ps(xb + 16), a[g][c + 1]);
            }
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

/* 64 int8 weights from 8 iq2_xs words: grid magnitudes, negated where the sign bit
 * (7 stored, the 8th their parity) is set. */
static inline __m512i iq2xs_mag(const uint16_t *q)
{
    const __m128i qw = _mm_loadu_si128((const __m128i *)q);
    return _mm512_i32gather_epi64(_mm256_cvtepu16_epi32(_mm_and_si128(qw, _mm_set1_epi16(511))),
                                  (const void *)iq2xs_grid, 8);
}

#if defined(__GFNI__)
/* gf2p8affine: output bit i is the parity of (row i & byte), row i being matrix byte 7-i. */
#define DS_GF_ROW(i, r) ((uint64_t)(r) << (8 * (7 - (i))))
static const uint64_t GF_IQ2 = DS_GF_ROW(0, 0x02) | DS_GF_ROW(1, 0x04) | DS_GF_ROW(2, 0x08) |
    DS_GF_ROW(3, 0x10) | DS_GF_ROW(4, 0x20) | DS_GF_ROW(5, 0x40) | DS_GF_ROW(6, 0x80) | DS_GF_ROW(7, 0xFE);
static const uint64_t GF_SGN7 = DS_GF_ROW(0, 0x01) | DS_GF_ROW(1, 0x02) | DS_GF_ROW(2, 0x04) |
    DS_GF_ROW(3, 0x08) | DS_GF_ROW(4, 0x10) | DS_GF_ROW(5, 0x20) | DS_GF_ROW(6, 0x40) | DS_GF_ROW(7, 0x7F);
#endif

static inline __mmask64 iq2xs_neg(const uint16_t *q)
{
#if defined(__GFNI__)
    const __m128i hi = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)q),
                                        _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1));
    return _cvtu64_mask64((uint64_t)_mm_cvtsi128_si64(
        _mm_gf2p8affine_epi64_epi8(hi, _mm_set1_epi64x((long long)GF_IQ2), 0)));
#else
    const __m128i s7 = _mm_srli_epi16(_mm_loadu_si128((const __m128i *)q), 9);
    __m128i p = _mm_xor_si128(s7, _mm_srli_epi16(s7, 4));
    p = _mm_xor_si128(p, _mm_srli_epi16(p, 2));
    p = _mm_xor_si128(p, _mm_srli_epi16(p, 1));
    const __m128i sb = _mm_or_si128(s7, _mm_slli_epi16(_mm_and_si128(p, _mm_set1_epi16(1)), 7));
    return _cvtu64_mask64((uint64_t)_mm_cvtsi128_si64(_mm_cvtepi16_epi8(sb)));
#endif
}

static inline __m512i iq3xxs_mag(const uint8_t *qs)
{
    return _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)qs)),
                                  (const void *)iq3xxs_grid, 4);
}

static inline __mmask64 iq3xxs_neg(uint32_t a0, uint32_t a1)
{
#if defined(__GFNI__) && defined(__BMI2__)
    const uint64_t s = _pdep_u64(a0 & 0x0FFFFFFFu, 0x7F7F7F7Full) |
                       (_pdep_u64(a1 & 0x0FFFFFFFu, 0x7F7F7F7Full) << 32);
    return _cvtu64_mask64((uint64_t)_mm_cvtsi128_si64(
        _mm_gf2p8affine_epi64_epi8(_mm_cvtsi64_si128((long long)s), _mm_set1_epi64x((long long)GF_SGN7), 0)));
#else
    const __m256i s7 = _mm256_and_si256(
        _mm256_srlv_epi32(_mm256_setr_epi32(a0, a0, a0, a0, a1, a1, a1, a1),
                          _mm256_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21)),
        _mm256_set1_epi32(127));
    __m256i p = _mm256_xor_si256(s7, _mm256_srli_epi32(s7, 4));
    p = _mm256_xor_si256(p, _mm256_srli_epi32(p, 2));
    p = _mm256_xor_si256(p, _mm256_srli_epi32(p, 1));
    const __m256i sb = _mm256_or_si256(s7, _mm256_slli_epi32(_mm256_and_si256(p, _mm256_set1_epi32(1)), 7));
    return _cvtu64_mask64((uint64_t)_mm_cvtsi128_si64(_mm256_cvtepi32_epi8(sb)));
#endif
}

AI void iq2xs_row_g(float *const *Y, const float *const *X, const BIQ2XS *b, int in, int o, const int G)
{
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch((const char *)b + DS_PF_IQ, _MM_HINT_T0);
        _mm_prefetch((const char *)b + DS_PF_IQ + 64, _MM_HINT_T0);
        const float d = h2f(b->d);
        for (int j = 0; j < 4; j++) {
            const __m512i mag = iq2xs_mag(b->qs + 8 * j);
            const __m512i w = _mm512_mask_sub_epi8(mag, iq2xs_neg(b->qs + 8 * j), _mm512_setzero_si512(), mag);
            const uint8_t s0 = b->sc[2 * j], s1 = b->sc[2 * j + 1];
            const float db0 = d * (0.5f + (s0 & 0xf)) * 0.25f, db1 = d * (0.5f + (s0 >> 4)) * 0.25f;
            const float db2 = d * (0.5f + (s1 & 0xf)) * 0.25f, db3 = d * (0.5f + (s1 >> 4)) * 0.25f;
            const __m512 w0 = _mm512_mul_ps(I8X16(w, 0), _mm512_set1_ps(db0)), w1 = _mm512_mul_ps(I8X16(w, 1), _mm512_set1_ps(db1));
            const __m512 w2 = _mm512_mul_ps(I8X16(w, 2), _mm512_set1_ps(db2)), w3 = _mm512_mul_ps(I8X16(w, 3), _mm512_set1_ps(db3));
            for (int g = 0; g < G; g++) {
                const float *xj = X[g] + i + 64 * j;
                a[g][0] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xj + 0), a[g][0]);
                a[g][1] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xj + 16), a[g][1]);
                a[g][2] = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xj + 32), a[g][2]);
                a[g][3] = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xj + 48), a[g][3]);
            }
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

AI void iq3xxs_row_g(float *const *Y, const float *const *X, const BIQ3XXS *b, int in, int o, const int G)
{
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch((const char *)b + DS_PF_IQ, _MM_HINT_T0);
        _mm_prefetch((const char *)b + DS_PF_IQ + 64, _MM_HINT_T0);
        const float d = h2f(b->d);
        const uint8_t *sas = b->qs + DS_QK / 4;
        for (int j = 0; j < 4; j++) {
            uint32_t a0, a1;
            memcpy(&a0, sas + 8 * j, 4);
            memcpy(&a1, sas + 8 * j + 4, 4);
            const __m512i mag = iq3xxs_mag(b->qs + 16 * j);
            const __m512i w = _mm512_mask_sub_epi8(mag, iq3xxs_neg(a0, a1), _mm512_setzero_si512(), mag);
            const float db0 = d * (0.5f + (a0 >> 28)) * 0.5f, db1 = d * (0.5f + (a1 >> 28)) * 0.5f;
            const __m512 w0 = _mm512_mul_ps(I8X16(w, 0), _mm512_set1_ps(db0)), w1 = _mm512_mul_ps(I8X16(w, 1), _mm512_set1_ps(db0));
            const __m512 w2 = _mm512_mul_ps(I8X16(w, 2), _mm512_set1_ps(db1)), w3 = _mm512_mul_ps(I8X16(w, 3), _mm512_set1_ps(db1));
            for (int g = 0; g < G; g++) {
                const float *xj = X[g] + i + 64 * j;
                a[g][0] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xj + 0), a[g][0]);
                a[g][1] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xj + 16), a[g][1]);
                a[g][2] = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xj + 32), a[g][2]);
                a[g][3] = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xj + 48), a[g][3]);
            }
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

/* IQ2_XXS: per 32 weights 4 grid bytes, then 4 x 7 sign bits and a 4-bit scale (the IQ3_XXS sign
 * word); 8 grid indices -> 64 magnitudes by one gather */
static inline __m512i iq2xxs_mag(const uint8_t *p)
{
    const __m128i ix = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)p),
                                        _mm_setr_epi8(0, 1, 2, 3, 8, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1));
    return _mm512_i32gather_epi64(_mm256_cvtepu8_epi32(ix), (const void *)iq2xxs_grid, 8);
}

/* IQ2_S: 10-bit indices of 8 groups of 8 (two 32-blocks): qs bytes | 2 bits of qh per group */
static inline __m512i iq2s_mag(const uint8_t *qs, const uint8_t *qh)
{
    const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)qs));
    const __m256i h = _mm256_setr_epi32(qh[0], qh[0], qh[0], qh[0], qh[1], qh[1], qh[1], qh[1]);
    const __m256i hi = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(h, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6)),
                                                          _mm256_set1_epi32(3)), 8);
    return _mm512_i32gather_epi64(_mm256_or_si256(lo, hi), (const void *)iq2s_grid, 8);
}

/* IQ3_S: 9-bit indices of 16 groups of 4 (two 32-blocks): qs bytes | one bit of qh per group */
static inline __m512i iq3s_mag(const uint8_t *qs, const uint8_t *qh)
{
    const __m512i lo = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)qs));
    const __m512i h = _mm512_inserti64x4(_mm512_set1_epi32(qh[0]), _mm256_set1_epi32(qh[1]), 1);
    const __m512i hi = _mm512_slli_epi32(_mm512_and_si512(_mm512_srlv_epi32(h, _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7,
                                                          0, 1, 2, 3, 4, 5, 6, 7)), _mm512_set1_epi32(1)), 8);
    return _mm512_i32gather_epi32(_mm512_or_si512(lo, hi), (const void *)iq3s_grid, 4);
}

static inline __mmask64 load_mask64(const uint8_t *p)
{
    uint64_t m;
    memcpy(&m, p, 8);
    return _cvtu64_mask64(m);
}

AI void iq2xxs_row_g(float *const *Y, const float *const *X, const BIQ2XXS *b, int in, int o, const int G)
{
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch((const char *)b + DS_PF_IQ, _MM_HINT_T0);
        _mm_prefetch((const char *)b + DS_PF_IQ + 64, _MM_HINT_T0);
        const float d = h2f(b->d);
        for (int j = 0; j < 4; j++) {
            const uint8_t *p = (const uint8_t *)(b->qs + 8 * j);
            uint32_t a0, a1;
            memcpy(&a0, p + 4, 4);
            memcpy(&a1, p + 12, 4);
            const __m512i mag = iq2xxs_mag(p);
            const __m512i w = _mm512_mask_sub_epi8(mag, iq3xxs_neg(a0, a1), _mm512_setzero_si512(), mag);
            const float db0 = d * (0.5f + (a0 >> 28)) * 0.25f, db1 = d * (0.5f + (a1 >> 28)) * 0.25f;
            const __m512 w0 = _mm512_mul_ps(I8X16(w, 0), _mm512_set1_ps(db0)), w1 = _mm512_mul_ps(I8X16(w, 1), _mm512_set1_ps(db0));
            const __m512 w2 = _mm512_mul_ps(I8X16(w, 2), _mm512_set1_ps(db1)), w3 = _mm512_mul_ps(I8X16(w, 3), _mm512_set1_ps(db1));
            for (int g = 0; g < G; g++) {
                const float *xj = X[g] + i + 64 * j;
                a[g][0] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xj + 0), a[g][0]);
                a[g][1] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xj + 16), a[g][1]);
                a[g][2] = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xj + 32), a[g][2]);
                a[g][3] = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xj + 48), a[g][3]);
            }
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

AI void iq2s_row_g(float *const *Y, const float *const *X, const BIQ2S *b, int in, int o, const int G)
{
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch((const char *)b + DS_PF_IQ, _MM_HINT_T0);
        _mm_prefetch((const char *)b + DS_PF_IQ + 64, _MM_HINT_T0);
        const float d = h2f(b->d);
        for (int j = 0; j < 4; j++) {
            const __m512i mag = iq2s_mag(b->qs + 8 * j, b->qh + 2 * j);
            const __m512i w = _mm512_mask_sub_epi8(mag, load_mask64(b->qs + DS_QK / 8 + 8 * j), _mm512_setzero_si512(), mag);
            const uint8_t s0 = b->scales[2 * j], s1 = b->scales[2 * j + 1];
            const float db0 = d * (0.5f + (s0 & 0xf)) * 0.25f, db1 = d * (0.5f + (s0 >> 4)) * 0.25f;
            const float db2 = d * (0.5f + (s1 & 0xf)) * 0.25f, db3 = d * (0.5f + (s1 >> 4)) * 0.25f;
            const __m512 w0 = _mm512_mul_ps(I8X16(w, 0), _mm512_set1_ps(db0)), w1 = _mm512_mul_ps(I8X16(w, 1), _mm512_set1_ps(db1));
            const __m512 w2 = _mm512_mul_ps(I8X16(w, 2), _mm512_set1_ps(db2)), w3 = _mm512_mul_ps(I8X16(w, 3), _mm512_set1_ps(db3));
            for (int g = 0; g < G; g++) {
                const float *xj = X[g] + i + 64 * j;
                a[g][0] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xj + 0), a[g][0]);
                a[g][1] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xj + 16), a[g][1]);
                a[g][2] = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xj + 32), a[g][2]);
                a[g][3] = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xj + 48), a[g][3]);
            }
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

AI void iq3s_row_g(float *const *Y, const float *const *X, const BIQ3S *b, int in, int o, const int G)
{
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch((const char *)b + DS_PF_IQ, _MM_HINT_T0);
        _mm_prefetch((const char *)b + DS_PF_IQ + 64, _MM_HINT_T0);
        const float d = h2f(b->d);
        for (int j = 0; j < 4; j++) {
            const __m512i mag = iq3s_mag(b->qs + 16 * j, b->qh + 2 * j);
            const __m512i w = _mm512_mask_sub_epi8(mag, load_mask64(b->signs + 8 * j), _mm512_setzero_si512(), mag);
            const float db0 = d * (1 + 2 * (b->scales[j] & 0xf)), db1 = d * (1 + 2 * (b->scales[j] >> 4));
            const __m512 w0 = _mm512_mul_ps(I8X16(w, 0), _mm512_set1_ps(db0)), w1 = _mm512_mul_ps(I8X16(w, 1), _mm512_set1_ps(db0));
            const __m512 w2 = _mm512_mul_ps(I8X16(w, 2), _mm512_set1_ps(db1)), w3 = _mm512_mul_ps(I8X16(w, 3), _mm512_set1_ps(db1));
            for (int g = 0; g < G; g++) {
                const float *xj = X[g] + i + 64 * j;
                a[g][0] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xj + 0), a[g][0]);
                a[g][1] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xj + 16), a[g][1]);
                a[g][2] = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xj + 32), a[g][2]);
                a[g][3] = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xj + 48), a[g][3]);
            }
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

/* MXFP4: 64 weights (two 32-blocks) per step, codes by vpshufb into the 2 x E2M1 table */
AI void mxfp4_row_g(float *const *Y, const float *const *X, const BMXFP4 *b, int in, int o, const int G)
{
    const __m128i kv = _mm_loadu_si128((const __m128i *)kvalues_fp4), m4 = _mm_set1_epi8(0x0F);
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += 64, b += 2) {
        _mm_prefetch((const char *)b + DS_PF_IQ, _MM_HINT_T0);
        for (int k = 0; k < 2; k++) {
            const __m128i q = _mm_loadu_si128((const __m128i *)b[k].qs);
            const __m512 dv = _mm512_set1_ps(e8m0h(b[k].e));
            const __m512 wl = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(kv, _mm_and_si128(q, m4)))), dv);
            const __m512 wh = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(q, 4), m4)))), dv);
            for (int g = 0; g < G; g++) {
                const float *xb = X[g] + i + 32 * k;
                a[g][2 * k] = _mm512_fmadd_ps(wl, _mm512_loadu_ps(xb), a[g][2 * k]);
                a[g][2 * k + 1] = _mm512_fmadd_ps(wh, _mm512_loadu_ps(xb + 16), a[g][2 * k + 1]);
            }
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

/* IQ1_S: the 8 grid rows of 64 weights (32-blocks 2j, 2j+1): 11-bit indices = qs byte | 3 bits
 * of the block's qh word, one gather of 8 qwords of int8 {-1, 0, 1} */
static inline __m512i iq1s_grid64(const uint8_t *qs, const uint16_t *qh)
{
    const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)qs));
    const __m256i h = _mm256_setr_epi32(qh[0], qh[0], qh[0], qh[0], qh[1], qh[1], qh[1], qh[1]);
    const __m256i hi = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(h, _mm256_setr_epi32(0, 3, 6, 9, 0, 3, 6, 9)),
                                                          _mm256_set1_epi32(7)), 8);
    return _mm512_i32gather_epi64(_mm256_or_si256(lo, hi), (const void *)iq1s_grid, 8);
}

AI void iq1s_row_g(float *const *Y, const float *const *X, const BIQ1S *b, int in, int o, const int G)
{
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch((const char *)b + DS_PF_IQ, _MM_HINT_T0);
        const float d = h2f(b->d);
        for (int j = 0; j < 4; j++) {
            const uint16_t h0 = b->qh[2 * j], h1 = b->qh[2 * j + 1];
            const __m512i g8 = iq1s_grid64(b->qs + 8 * j, b->qh + 2 * j);
            const __m512 dl0 = _mm512_set1_ps(d * (2 * ((h0 >> 12) & 7) + 1)), dl1 = _mm512_set1_ps(d * (2 * ((h1 >> 12) & 7) + 1));
            const __m512 e0 = _mm512_set1_ps(h0 & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA), e1 = _mm512_set1_ps(h1 & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA);
            const __m512 w0 = _mm512_mul_ps(_mm512_add_ps(I8X16(g8, 0), e0), dl0), w1 = _mm512_mul_ps(_mm512_add_ps(I8X16(g8, 1), e0), dl0);
            const __m512 w2 = _mm512_mul_ps(_mm512_add_ps(I8X16(g8, 2), e1), dl1), w3 = _mm512_mul_ps(_mm512_add_ps(I8X16(g8, 3), e1), dl1);
            for (int g = 0; g < G; g++) {
                const float *xj = X[g] + i + 64 * j;
                a[g][0] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xj + 0), a[g][0]);
                a[g][1] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xj + 16), a[g][1]);
                a[g][2] = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xj + 32), a[g][2]);
                a[g][3] = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xj + 48), a[g][3]);
            }
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

/* Q5_K: 64 unsigned 5-bit codes of step j (sub-blocks 2j, 2j+1): low / high nibbles of 32 qs
 * bytes with qh bits 2j / 2j+1 on top, in weight order */
static inline __m512i q5k_codes64(const uint8_t *qs, __m256i qh, int j)
{
    const __m256i m4 = _mm256_set1_epi8(0x0F), one = _mm256_set1_epi8(1);
    const __m256i L = _mm256_loadu_si256((const __m256i *)qs);
    const __m256i lo = _mm256_or_si256(_mm256_and_si256(L, m4),
                                       _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2 * j), one), 4));
    const __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(L, 4), m4),
                                       _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2 * j + 1), one), 4));
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

AI void q5k_row_g(float *const *Y, const float *const *X, const BQ5K *b, int in, int o, const int G)
{
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch((const char *)b + DS_PF, _MM_HINT_T0);
        _mm_prefetch((const char *)b + DS_PF + 64, _MM_HINT_T0);
        _mm_prefetch((const char *)b + DS_PF + 128, _MM_HINT_T0);
        const float d = h2f(b->d), mn = h2f(b->dmin);
        const __m256i qh = _mm256_loadu_si256((const __m256i *)b->qh);
        for (int j = 0; j < 4; j++) {
            uint8_t sc, m;
            scale_min_k4(2 * j, b->scales, &sc, &m);
            const __m512 d1 = _mm512_set1_ps(d * sc), m1 = _mm512_set1_ps(mn * m);
            scale_min_k4(2 * j + 1, b->scales, &sc, &m);
            const __m512 d2 = _mm512_set1_ps(d * sc), m2 = _mm512_set1_ps(mn * m);
            const __m512i u = q5k_codes64(b->qs + 32 * j, qh, j);
            const __m512 w0 = _mm512_sub_ps(_mm512_mul_ps(d1, I8X16(u, 0)), m1), w1 = _mm512_sub_ps(_mm512_mul_ps(d1, I8X16(u, 1)), m1);
            const __m512 w2 = _mm512_sub_ps(_mm512_mul_ps(d2, I8X16(u, 2)), m2), w3 = _mm512_sub_ps(_mm512_mul_ps(d2, I8X16(u, 3)), m2);
            for (int g = 0; g < G; g++) {
                const float *xj = X[g] + i + 64 * j;
                a[g][0] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xj + 0), a[g][0]);
                a[g][1] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xj + 16), a[g][1]);
                a[g][2] = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xj + 32), a[g][2]);
                a[g][3] = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xj + 48), a[g][3]);
            }
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

static void f32_rows_P(float *const *Y, const float *const *X, int T, const void *W, int in, int o0, int o1)
{
    for (int o = o0; o < o1; o++) {
        const float *r = (const float *)W + (size_t)o * in;
        for (int t = 0; t < T; t += GMAX) {
            const int G = T - t < GMAX ? T - t : GMAX;
            GDISPATCH(f32_row_g, Y + t, X + t, r, in, o);
        }
    }
}
DEF_ROWS_P(bf16_rows_P, bf16_row_g, uint16_t, DS_BF16)
DEF_ROWS_P(q80_rows_P, q80_row_g, BQ80, DS_Q8_0)
DEF_ROWS_P(q6k_rows_P, q6k_row_g, BQ6K, DS_Q6_K)
DEF_ROWS_P(iq4xs_rows_P, iq4xs_row_g, BIQ4XS, DS_IQ4_XS)
DEF_ROWS_P(iq2xs_rows_P, iq2xs_row_g, BIQ2XS, DS_IQ2_XS)
DEF_ROWS_P(iq3xxs_rows_P, iq3xxs_row_g, BIQ3XXS, DS_IQ3_XXS)
DEF_ROWS_P(iq2xxs_rows_P, iq2xxs_row_g, BIQ2XXS, DS_IQ2_XXS)
DEF_ROWS_P(iq2s_rows_P, iq2s_row_g, BIQ2S, DS_IQ2_S)
DEF_ROWS_P(iq3s_rows_P, iq3s_row_g, BIQ3S, DS_IQ3_S)
DEF_ROWS_P(mxfp4_rows_P, mxfp4_row_g, BMXFP4, DS_MXFP4)
DEF_ROWS_P(iq1s_rows_P, iq1s_row_g, BIQ1S, DS_IQ1_S)
/* exact path of the repacked layout: each row back to ggml order (the fp32 kernels' lane scheme) */
static void iq1sr_rows_P(float *const *Y, const float *const *X, int T, const void *W, int in, int o0, int o1)
{
    const size_t rb = ds_row_bytes(DS_IQ1_SR, in);
    BIQ1S c[64];
    for (int o = o0; o < o1; o++) {
        const unsigned char *r = (const unsigned char *)W + (size_t)o * rb;
        for (int i = 0; i < in / DS_QK; i++) {
            BIQ1S rb1;
            row_hdr_block(r, in / DS_QK, (int)sizeof(BIQ1S), i, &rb1);
            iq1sr_unpack(&rb1, &c[i]);
        }
        for (int t = 0; t < T; t += GMAX) {
            const int G = T - t < GMAX ? T - t : GMAX;
            GDISPATCH(iq1s_row_g, Y + t, X + t, c, in, o);
        }
    }
}
static void iq2xxsr_rows_P(float *const *Y, const float *const *X, int T, const void *W, int in, int o0, int o1)
{
    const size_t rb = ds_row_bytes(DS_IQ2_XXSR, in);
    BIQ2XXS c[64];
    for (int o = o0; o < o1; o++) {
        const unsigned char *r = (const unsigned char *)W + (size_t)o * rb;
        for (int i = 0; i < in / DS_QK; i++) {
            BIQ2XXS rb1;
            row_hdr_block(r, in / DS_QK, (int)sizeof(BIQ2XXS), i, &rb1);
            iq2xxsr_unpack(&rb1, &c[i]);
        }
        for (int t = 0; t < T; t += GMAX) {
            const int G = T - t < GMAX ? T - t : GMAX;
            GDISPATCH(iq2xxs_row_g, Y + t, X + t, c, in, o);
        }
    }
}
DEF_ROWS_P(q5k_rows_P, q5k_row_g, BQ5K, DS_Q5_K)
#endif /* DS_AVX512 */

void ds_rows_P(int t, float *const *Y, const float *const *X, int T, const void *W, int in, int o0, int o1)
{
#if defined(DS_AVX512)
    if (in % 64 == 0) switch (t) {
    case DS_F32:     f32_rows_P(Y, X, T, W, in, o0, o1); return;
    case DS_BF16:    bf16_rows_P(Y, X, T, W, in, o0, o1); return;
    case DS_Q8_0:    q80_rows_P(Y, X, T, W, in, o0, o1); return;
    case DS_Q6_K:    q6k_rows_P(Y, X, T, W, in, o0, o1); return;
    case DS_IQ2_XS:  iq2xs_rows_P(Y, X, T, W, in, o0, o1); return;
    case DS_IQ3_XXS: iq3xxs_rows_P(Y, X, T, W, in, o0, o1); return;
    case DS_IQ4_XS:  iq4xs_rows_P(Y, X, T, W, in, o0, o1); return;
    case DS_IQ2_XXS: iq2xxs_rows_P(Y, X, T, W, in, o0, o1); return;
    case DS_IQ2_S:   iq2s_rows_P(Y, X, T, W, in, o0, o1); return;
    case DS_IQ3_S:   iq3s_rows_P(Y, X, T, W, in, o0, o1); return;
    case DS_MXFP4:   mxfp4_rows_P(Y, X, T, W, in, o0, o1); return;
    case DS_IQ1_S:   iq1s_rows_P(Y, X, T, W, in, o0, o1); return;
    case DS_IQ1_SR:  if (in <= 64 * DS_QK) { iq1sr_rows_P(Y, X, T, W, in, o0, o1); return; } break;
    case DS_IQ2_XXSR: if (in <= 64 * DS_QK) { iq2xxsr_rows_P(Y, X, T, W, in, o0, o1); return; } break;
    case DS_Q5_K:    q5k_rows_P(Y, X, T, W, in, o0, o1); return;
    default: break;
    }
#endif
    for (int k = 0; k < T; k++) rows_scalar(t, Y[k], X[k], W, in, o0, o1);
}

void ds_rows(int t, float *y, const float *x, const void *W, int in, int o0, int o1)
{
    ds_rows_P(t, &y, &x, 1, W, in, o0, o1);
}

/* ------------------------------------------------------------ int8 activations */
void ds_quant_q80(const float *x, void *dst, int64_t n)
{
    BQ80 *b = (BQ80 *)dst;
    for (int64_t i = 0; i < n / 32; i++) {
        const float *xb = x + i * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(xb[j]));
        const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
#if defined(__F16C__)
        b[i].d = _cvtss_sh(d, 0);
#else
        b[i].d = 0;
#endif
        for (int j = 0; j < 32; j++) b[i].qs[j] = (int8_t)lrintf(xb[j] * id);
    }
}

void ds_quant_x(int8_t *xq, float *dx, const float *x, int n)
{
    for (int b = 0; b < n / DS_QK; b++) {
        const float *xb = x + (size_t)b * DS_QK;
#if defined(DS_AVX512)
        __m512 m = _mm512_setzero_ps();
        for (int j = 0; j < DS_QK; j += 16) m = _mm512_max_ps(m, _mm512_abs_ps(_mm512_loadu_ps(xb + j)));
        const float amax = _mm512_reduce_max_ps(m);
#else
        float amax = 0.0f;
        for (int j = 0; j < DS_QK; j++) amax = fmaxf(amax, fabsf(xb[j]));
#endif
        const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        dx[b] = d;
#if defined(DS_AVX512)
        const __m512 vi = _mm512_set1_ps(id);
        for (int j = 0; j < DS_QK; j += 16)
            _mm_storeu_si128((__m128i *)(xq + (size_t)b * DS_QK + j),
                             _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xb + j), vi))));
#else
        for (int j = 0; j < DS_QK; j++) xq[(size_t)b * DS_QK + j] = (int8_t)lrintf(xb[j] * id);
#endif
    }
}

#if defined(DS_VNNI)
/* the int8 kernels' weight prefetches stop at the last line of the call's rows (ds_rows_q8_P):
 * no stream past the range (scattered expert rows: whole prefetch distances of wasted bytes) */
static __thread const char *ds_pf_lim;
static inline const char *pfc(const char *p) { return (uintptr_t)p < (uintptr_t)ds_pf_lim ? p : ds_pf_lim; }
#define DEF_ROWS_Q8_P(name, rowfn, RT, ty)                                                     \
static void name(float *const *Y, const int8_t *const *XQ, const float *const *DX, int T,     \
                 const void *W, int in, int o0, int o1)                                       \
{                                                                                              \
    const size_t rb = ds_row_bytes(ty, in);                                                    \
    for (int o = o0; o < o1; o++) {                                                            \
        const RT *r = (const RT *)((const unsigned char *)W + (size_t)o * rb);                 \
        for (int t = 0; t < T; t += GMAX) {                                                    \
            const int G = T - t < GMAX ? T - t : GMAX;                                         \
            GDISPATCH(rowfn, Y + t, XQ + t, DX + t, r, in, o);                                 \
        }                                                                                      \
    }                                                                                          \
}

/* icx 2026.0 crashes (post-RA physreg copy) on these kernels: gcc only */
#if defined(__AVX512VBMI__) && !defined(__INTEL_LLVM_COMPILER)
#define DS_XXS_V 1
/* IQ2_XXS / IQ3_XXS side data of a whole block in a few vector ops instead of ~25 scalar uops per
 * 64 weights: the 8 sign/scale words (one per 32-block, as the low or high dword of qword q =
 * 32-block q) give the 32 sign bytes by vpmultishiftqb (the 7-bit fields) + vpermi2b (ksigns);
 * per 64 weights j a vpermb spreads its 8 sign bytes over the 64 lanes and vptestmb against the
 * lane's bit makes the mask; the (2s + 1) scales by vpermd. DS_XXS_V=0: the scalar path. */
int ds_xxs_v = 1, ds_xmemo = 1;
static uint8_t xs_spread[4][64] __attribute__((aligned(64))), xs_bit[64] __attribute__((aligned(64)));
static uint8_t xs_ix2[4][64] __attribute__((aligned(64)));
static int32_t xs_scix[4][16] __attribute__((aligned(64)));

__attribute__((constructor)) static void xxs_init(void)
{
    for (int j = 0; j < 4; j++) {
        for (int k = 0; k < 64; k++) {
            xs_spread[j][k] = (uint8_t)(8 * (2 * j + k / 32) + (k % 32) / 8);
            /* IQ2_XXS grid index of weights 8m.. of j: qs byte 8 (2j + m/4) + m%4, as a dword */
            xs_ix2[j][k] = (uint8_t)(k % 4 == 0 && k < 32 ? 8 * (2 * j + (k / 4) / 4) + (k / 4) % 4 : 0);
        }
        for (int l = 0; l < 16; l++) xs_scix[j][l] = 2 * (2 * j + l / 8);
    }
    for (int k = 0; k < 64; k++) xs_bit[k] = (uint8_t)(1u << (k % 8));
    if (getenv("DS_XXS_V")) ds_xxs_v = atoi(getenv("DS_XXS_V"));
    if (getenv("DS_XMEMO")) ds_xmemo = atoi(getenv("DS_XMEMO"));
}

/* sign bytes from qwords whose bits [off, off + 28) hold the four 7-bit fields */
static inline __m512i xxs_signs(__m512i w, long long ctl)
{
    const __m512i f = _mm512_multishift_epi64_epi8(_mm512_set1_epi64(ctl), w);
    return _mm512_permutex2var_epi8(_mm512_load_si512(ksigns_iq2xs), f, _mm512_load_si512(ksigns_iq2xs + 64));
}
#define XXS_CTL_LO 0x00000000150E0700LL   /* fields at bits 0, 7, 14, 21 */
#define XXS_CTL_HI 0x00000000352E2720LL   /* at 32, 39, 46, 53 */
static inline __mmask64 xxs_neg(__m512i S, int j)
{
    return _mm512_test_epi8_mask(_mm512_permutexvar_epi8(_mm512_load_si512(xs_spread[j]), S), _mm512_load_si512(xs_bit));
}
static inline __m512i xxs_scales(__m512i SC, int j)
{
    return _mm512_permutexvar_epi32(_mm512_load_si512(xs_scix[j]), SC);
}
#endif

AI void iq2xs_row_q8_g(float *const *Y, const int8_t *const *XQ, const float *const *DX, const BIQ2XS *b,
                       int in, int o, const int G)
{
    const __m128i m4 = _mm_set1_epi8(0xf);
    __m512 facc[GMAX];
    for (int g = 0; g < G; g++) facc[g] = _mm512_setzero_ps();
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch(pfc((const char *)b + DS_PF_IQ), _MM_HINT_T0);
        _mm_prefetch(pfc((const char *)b + DS_PF_IQ + 64), _MM_HINT_T0);
        /* lane c: 2*s+1 of 16-weight chunk c */
        const __m128i s = _mm_loadl_epi64((const __m128i *)b->sc);
        const __m128i nib = _mm_unpacklo_epi8(_mm_and_si128(s, m4), _mm_and_si128(_mm_srli_epi16(s, 4), m4));
        const __m512i sc = _mm512_cvtepu8_epi32(_mm_add_epi8(_mm_add_epi8(nib, nib), _mm_set1_epi8(1)));
        __m512i iacc[GMAX];
        for (int g = 0; g < G; g++) iacc[g] = _mm512_setzero_si512();
        for (int j = 0; j < 4; j++) {
            const uint16_t *q = b->qs + 8 * j;
            const __mmask64 neg = iq2xs_neg(q);
            const __m512i mag = iq2xs_mag(q);
            const __m512i scj = _mm512_permutexvar_epi32(_mm512_setr_epi32(4*j, 4*j, 4*j, 4*j, 4*j+1, 4*j+1, 4*j+1, 4*j+1,
                                    4*j+2, 4*j+2, 4*j+2, 4*j+2, 4*j+3, 4*j+3, 4*j+3, 4*j+3), sc);
            for (int g = 0; g < G; g++) {
                const __m512i xv = _mm512_loadu_si512((const void *)(XQ[g] + i + 64 * j));
                const __m512i xs = _mm512_mask_sub_epi8(xv, neg, _mm512_setzero_si512(), xv);
                /* |dp| <= 4*43*127 fits int16, so vpdpwssd with (scale, 0) is dp*scale */
                iacc[g] = _mm512_dpwssd_epi32(iacc[g], _mm512_dpbusd_epi32(_mm512_setzero_si512(), mag, xs), scj);
            }
        }
        const float d = h2f(b->d);
        for (int g = 0; g < G; g++)
            facc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[g]), _mm512_set1_ps(d * DX[g][i / DS_QK] * 0.125f), facc[g]);
    }
    for (int g = 0; g < G; g++) Y[g][o] = _mm512_reduce_add_ps(facc[g]);
}

AI void iq3xxs_row_q8_g(float *const *Y, const int8_t *const *XQ, const float *const *DX, const BIQ3XXS *b,
                        int in, int o, const int G)
{
    __m512 facc[GMAX];
    for (int g = 0; g < G; g++) facc[g] = _mm512_setzero_ps();
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch(pfc((const char *)b + DS_PF_IQ), _MM_HINT_T0);
        _mm_prefetch(pfc((const char *)b + DS_PF_IQ + 64), _MM_HINT_T0);
        const uint8_t *sas = b->qs + DS_QK / 4;
        __m512i iacc[GMAX];
        for (int g = 0; g < G; g++) iacc[g] = _mm512_setzero_si512();
#if defined(DS_XXS_V)
        if (ds_xxs_v) {
            const __m512i w = _mm512_cvtepu32_epi64(_mm256_loadu_si256((const __m256i *)sas));
            const __m512i S = xxs_signs(w, XXS_CTL_LO);
            const __m512i SC = _mm512_add_epi64(_mm512_slli_epi64(_mm512_srli_epi64(w, 28), 1), _mm512_set1_epi64(1));
            for (int j = 0; j < 4; j++) {
                const __mmask64 neg = xxs_neg(S, j);
                const __m512i mag = iq3xxs_mag(b->qs + 16 * j);
                const __m512i sv = xxs_scales(SC, j);
                for (int g = 0; g < G; g++) {
                    const __m512i xv = _mm512_loadu_si512((const void *)(XQ[g] + i + 64 * j));
                    const __m512i xs = _mm512_mask_sub_epi8(xv, neg, _mm512_setzero_si512(), xv);
                    /* |dp| <= 4*62*127 fits int16: the scales through vpdpwssd (same integers) */
                    iacc[g] = _mm512_dpwssd_epi32(iacc[g], _mm512_dpbusd_epi32(_mm512_setzero_si512(), mag, xs), sv);
                }
            }
        } else
#endif
        for (int j = 0; j < 4; j++) {
            uint32_t a0, a1;
            memcpy(&a0, sas + 8 * j, 4);
            memcpy(&a1, sas + 8 * j + 4, 4);
            const __mmask64 neg = iq3xxs_neg(a0, a1);
            const __m512i mag = iq3xxs_mag(b->qs + 16 * j);
            const int s0 = 2 * (int)(a0 >> 28) + 1, s1 = 2 * (int)(a1 >> 28) + 1;
            const __m512i sv = _mm512_setr_epi32(s0, s0, s0, s0, s0, s0, s0, s0, s1, s1, s1, s1, s1, s1, s1, s1);
            for (int g = 0; g < G; g++) {
                const __m512i xv = _mm512_loadu_si512((const void *)(XQ[g] + i + 64 * j));
                const __m512i xs = _mm512_mask_sub_epi8(xv, neg, _mm512_setzero_si512(), xv);
                iacc[g] = _mm512_add_epi32(iacc[g], _mm512_mullo_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), mag, xs), sv));
            }
        }
        const float d = h2f(b->d);
        for (int g = 0; g < G; g++)
            facc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[g]), _mm512_set1_ps(d * DX[g][i / DS_QK] * 0.25f), facc[g]);
    }
    for (int g = 0; g < G; g++) Y[g][o] = _mm512_reduce_add_ps(facc[g]);
}

/* 64 weights (two 32-blocks) per step: codebook values by vpshufb, |w| x sign-applied x by
 * vpdpbusd, the 6-bit block scales (ls - 32) as integers, d * dx once per 256 */
AI void iq4xs_row_q8_g(float *const *Y, const int8_t *const *XQ, const float *const *DX, const BIQ4XS *b,
                       int in, int o, const int G)
{
    const __m512i kv = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)kvalues_iq4nl));
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m512 facc[GMAX];
    for (int g = 0; g < G; g++) facc[g] = _mm512_setzero_ps();
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch(pfc((const char *)b + DS_PF_IQ), _MM_HINT_T0);
        _mm_prefetch(pfc((const char *)b + DS_PF_IQ + 64), _MM_HINT_T0);
        _mm_prefetch(pfc((const char *)b + DS_PF_IQ + 128), _MM_HINT_T0);
        __m512i iacc[GMAX];
        for (int g = 0; g < G; g++) iacc[g] = _mm512_setzero_si512();
        for (int j = 0; j < 4; j++) {
            const __m256i q = _mm256_loadu_si256((const __m256i *)(b->qs + 32 * j));
            const __m512i lh = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q, m4)),
                                                  _mm256_and_si256(_mm256_srli_epi16(q, 4), m4), 1);
            /* [lo0 lo1 hi0 hi1] -> [lo0 hi0 lo1 hi1]: weights 64j .. 64j+63 in order */
            const __m512i w = _mm512_shuffle_epi8(kv, _mm512_shuffle_i64x2(lh, lh, _MM_SHUFFLE(3, 1, 2, 0)));
            const __mmask64 neg = _mm512_movepi8_mask(w);
            const __m512i aw = _mm512_abs_epi8(w);
            const int ib = 2 * j;
            const int s0 = (((b->scales_l[ib / 2] >> 0) & 0xf) | (((b->scales_h >> 2 * ib) & 3) << 4)) - 32;
            const int s1 = (((b->scales_l[ib / 2] >> 4) & 0xf) | (((b->scales_h >> 2 * (ib + 1)) & 3) << 4)) - 32;
            const __m512i sv = _mm512_setr_epi32(s0, s0, s0, s0, s0, s0, s0, s0, s1, s1, s1, s1, s1, s1, s1, s1);
            for (int g = 0; g < G; g++) {
                const __m512i xv = _mm512_loadu_si512((const void *)(XQ[g] + i + 64 * j));
                const __m512i xs = _mm512_mask_sub_epi8(xv, neg, _mm512_setzero_si512(), xv);
                iacc[g] = _mm512_add_epi32(iacc[g], _mm512_mullo_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), aw, xs), sv));
            }
        }
        const float d = h2f(b->d);
        for (int g = 0; g < G; g++)
            facc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[g]), _mm512_set1_ps(d * DX[g][i / DS_QK]), facc[g]);
    }
    for (int g = 0; g < G; g++) Y[g][o] = _mm512_reduce_add_ps(facc[g]);
}

/* Q6_K: the codes u = q + 32 are unsigned 6-bit, so vpdpbusd takes them as they are; the
 * offset comes off per 4-lane group as 32 * (sum of those 4 x), precomputed once per call
 * (s32x). |sum (u - 32) x| per lane <= 4*32*128 fits int16, so the int8 per-16 scales go
 * through vpdpwssd with (scale, 0) pairs. */
#define Q6K_MAXIN 8192
AI void q6k_row_q8_g(float *const *Y, const int8_t *const *XQ, const float *const *DX, const int32_t *const *S32,
                     const BQ6K *b, int in, int o, const int G)
{
    const __m512i m4 = _mm512_set1_epi8(0x0F), m2 = _mm512_set1_epi8(0x03), lo16 = _mm512_set1_epi32(0xFFFF);
    const __m512i c01 = _mm512_inserti64x4(_mm512_set1_epi16(0), _mm256_set1_epi16(2), 1);
    const __m512i c23 = _mm512_inserti64x4(_mm512_set1_epi16(4), _mm256_set1_epi16(6), 1);
    __m512 facc[GMAX];
    for (int g = 0; g < G; g++) facc[g] = _mm512_setzero_ps();
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch(pfc((const char *)b + DS_PF), _MM_HINT_T0);
        _mm_prefetch(pfc((const char *)b + DS_PF + 64), _MM_HINT_T0);
        _mm_prefetch(pfc((const char *)b + DS_PF + 128), _MM_HINT_T0);
        _mm_prefetch(pfc((const char *)b + DS_PF + 192), _MM_HINT_T0);
        /* the 16 int8 scales as int32, high halves cleared for vpdpwssd */
        const __m512i sc = _mm512_and_si512(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)b->scales)), lo16);
        __m512i iacc[GMAX];
        for (int g = 0; g < G; g++) iacc[g] = _mm512_setzero_si512();
        for (int h = 0; h < 2; h++) {
            const __m512i L = _mm512_loadu_si512((const void *)(b->ql + 64 * h));
            const __m256i hq = _mm256_loadu_si256((const __m256i *)(b->qh + 32 * h));
            const __m512i Hq = _mm512_inserti64x4(_mm512_castsi256_si512(hq), hq, 1);
            const __m512i u[2] = {
                _mm512_or_si512(_mm512_and_si512(L, m4), _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi16(Hq, c01), m2), 4)),
                _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(L, 4), m4), _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi16(Hq, c23), m2), 4)) };
            for (int qi = 0; qi < 2; qi++) {
                const int j = 2 * h + qi, x0 = i + 64 * j;
                const __m512i scj = _mm512_permutexvar_epi32(_mm512_setr_epi32(4*j, 4*j, 4*j, 4*j, 4*j+1, 4*j+1, 4*j+1, 4*j+1,
                                        4*j+2, 4*j+2, 4*j+2, 4*j+2, 4*j+3, 4*j+3, 4*j+3, 4*j+3), sc);
                for (int g = 0; g < G; g++) {
                    const __m512i dp = _mm512_sub_epi32(
                        _mm512_dpbusd_epi32(_mm512_setzero_si512(), u[qi], _mm512_loadu_si512((const void *)(XQ[g] + x0))),
                        _mm512_load_si512((const void *)(S32[g] + x0 / 4)));
                    iacc[g] = _mm512_dpwssd_epi32(iacc[g], dp, scj);
                }
            }
        }
        const float d = h2f(b->d);
        for (int g = 0; g < G; g++)
            facc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[g]), _mm512_set1_ps(d * DX[g][i / DS_QK]), facc[g]);
    }
    for (int g = 0; g < G; g++) Y[g][o] = _mm512_reduce_add_ps(facc[g]);
}

/* Q6_K: the codes u = q + 32 are unsigned 6-bit, so vpdpbusd takes them as they are; the
 * offset comes off per 4-lane group as 32 * (sum of those 4 x), precomputed once per call
 * and token (s32x). |sum (u - 32) x| per lane <= 4*32*128 fits int16, so the int8 per-16
 * scales go through vpdpwssd with (scale, 0) pairs. */
static void q6k_rows_q8_P(float *const *Y, const int8_t *const *XQ, const float *const *DX, int T,
                          const void *W, int in, int o0, int o1)
{
    const size_t rb = ds_row_bytes(DS_Q6_K, in);
    int32_t s32x[DS_MAXT][Q6K_MAXIN / 4] __attribute__((aligned(64)));
    const int32_t *S32[DS_MAXT];
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < in; i += 64)
            _mm512_store_si512((void *)(s32x[t] + i / 4), _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(32),
                                                                    _mm512_loadu_si512((const void *)(XQ[t] + i))));
        S32[t] = s32x[t];
    }
    for (int o = o0; o < o1; o++) {
        const BQ6K *r = (const BQ6K *)((const unsigned char *)W + (size_t)o * rb);
        for (int t = 0; t < T; t += GMAX) {
            const int G = T - t < GMAX ? T - t : GMAX;
            GDISPATCH(q6k_row_q8_g, Y + t, XQ + t, DX + t, S32 + t, r, in, o);
        }
    }
}

/* Q8_0: |w| x sign-applied x by vpdpbusd, two 32-blocks per 64, each block's d * dx in fp32 */
AI void q80_row_q8_g(float *const *Y, const int8_t *const *XQ, const float *const *DX, const BQ80 *b,
                     int in, int o, const int G)
{
    __m512 facc[GMAX];
    for (int g = 0; g < G; g++) facc[g] = _mm512_setzero_ps();
    for (int i = 0; i < in; i += 64, b += 2) {
        _mm_prefetch(pfc((const char *)b + DS_PF), _MM_HINT_T0);
        _mm_prefetch(pfc((const char *)b + DS_PF + 64), _MM_HINT_T0);
        const __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)b[0].qs)),
                                             _mm256_loadu_si256((const __m256i *)b[1].qs), 1);
        const __mmask64 neg = _mm512_movepi8_mask(w);
        const __m512i aw = _mm512_abs_epi8(w);
        const float d0 = h2f(b[0].d), d1 = h2f(b[1].d);
        for (int g = 0; g < G; g++) {
            const __m512i xv = _mm512_loadu_si512((const void *)(XQ[g] + i));
            const __m512i xs = _mm512_mask_sub_epi8(xv, neg, _mm512_setzero_si512(), xv);
            const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), aw, xs);
            const float s = DX[g][i / DS_QK];
            const __m512 dv = _mm512_insertf32x8(_mm512_set1_ps(d0 * s), _mm256_set1_ps(d1 * s), 1);
            facc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), dv, facc[g]);
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = _mm512_reduce_add_ps(facc[g]);
}

/* per-16-weight scales (2s + 1) of a 64-weight step j, one per 4 lanes, from 16 nibble scales */
static inline __m512i nib_scales4(const __m512i sc, int j)
{
    return _mm512_permutexvar_epi32(_mm512_setr_epi32(4*j, 4*j, 4*j, 4*j, 4*j+1, 4*j+1, 4*j+1, 4*j+1,
                                    4*j+2, 4*j+2, 4*j+2, 4*j+2, 4*j+3, 4*j+3, 4*j+3, 4*j+3), sc);
}

static inline __m512i lanes8_2(int s0, int s1)
{
    return _mm512_inserti64x4(_mm512_set1_epi32(s0), _mm256_set1_epi32(s1), 1);
}


/* IQ2_XXS: |dp| <= 4*43*127 fits int16, so the (2s + 1) scales go through vpdpwssd */
AI void iq2xxs_row_q8_g(float *const *Y, const int8_t *const *XQ, const float *const *DX, const BIQ2XXS *b,
                        int in, int o, const int G)
{
    __m512 facc[GMAX];
    for (int g = 0; g < G; g++) facc[g] = _mm512_setzero_ps();
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch(pfc((const char *)b + DS_PF_IQ), _MM_HINT_T0);
        _mm_prefetch(pfc((const char *)b + DS_PF_IQ + 64), _MM_HINT_T0);
        __m512i iacc[GMAX];
        for (int g = 0; g < G; g++) iacc[g] = _mm512_setzero_si512();
#if defined(DS_XXS_V)
        if (ds_xxs_v) {
            const __m512i q = _mm512_loadu_si512((const void *)b->qs);
            const __m512i S = xxs_signs(q, XXS_CTL_HI);
            const __m512i SC = _mm512_add_epi64(_mm512_slli_epi64(_mm512_srli_epi64(q, 60), 1), _mm512_set1_epi64(1));
            for (int j = 0; j < 4; j++) {
                const __mmask64 neg = xxs_neg(S, j);
                const __m512i ix = _mm512_maskz_permutexvar_epi8(0x1111111111111111ULL, _mm512_load_si512(xs_ix2[j]), q);
                const __m512i mag = _mm512_i32gather_epi64(_mm512_castsi512_si256(ix), (const void *)iq2xxs_grid, 8);
                const __m512i sv = xxs_scales(SC, j);
                for (int g = 0; g < G; g++) {
                    const __m512i xv = _mm512_loadu_si512((const void *)(XQ[g] + i + 64 * j));
                    const __m512i xs = _mm512_mask_sub_epi8(xv, neg, _mm512_setzero_si512(), xv);
                    iacc[g] = _mm512_dpwssd_epi32(iacc[g], _mm512_dpbusd_epi32(_mm512_setzero_si512(), mag, xs), sv);
                }
            }
        } else
#endif
        for (int j = 0; j < 4; j++) {
            const uint8_t *p = (const uint8_t *)(b->qs + 8 * j);
            uint32_t a0, a1;
            memcpy(&a0, p + 4, 4);
            memcpy(&a1, p + 12, 4);
            const __mmask64 neg = iq3xxs_neg(a0, a1);
            const __m512i mag = iq2xxs_mag(p);
            const __m512i sv = lanes8_2(2 * (int)(a0 >> 28) + 1, 2 * (int)(a1 >> 28) + 1);
            for (int g = 0; g < G; g++) {
                const __m512i xv = _mm512_loadu_si512((const void *)(XQ[g] + i + 64 * j));
                const __m512i xs = _mm512_mask_sub_epi8(xv, neg, _mm512_setzero_si512(), xv);
                iacc[g] = _mm512_dpwssd_epi32(iacc[g], _mm512_dpbusd_epi32(_mm512_setzero_si512(), mag, xs), sv);
            }
        }
        const float d = h2f(b->d);
        for (int g = 0; g < G; g++)
            facc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[g]), _mm512_set1_ps(d * DX[g][i / DS_QK] * 0.125f), facc[g]);
    }
    for (int g = 0; g < G; g++) Y[g][o] = _mm512_reduce_add_ps(facc[g]);
}

AI void iq2s_row_q8_g(float *const *Y, const int8_t *const *XQ, const float *const *DX, const BIQ2S *b,
                      int in, int o, const int G)
{
    const __m128i m4 = _mm_set1_epi8(0xf);
    __m512 facc[GMAX];
    for (int g = 0; g < G; g++) facc[g] = _mm512_setzero_ps();
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch(pfc((const char *)b + DS_PF_IQ), _MM_HINT_T0);
        _mm_prefetch(pfc((const char *)b + DS_PF_IQ + 64), _MM_HINT_T0);
        const __m128i s = _mm_loadl_epi64((const __m128i *)b->scales);
        const __m128i nib = _mm_unpacklo_epi8(_mm_and_si128(s, m4), _mm_and_si128(_mm_srli_epi16(s, 4), m4));
        const __m512i sc = _mm512_cvtepu8_epi32(_mm_add_epi8(_mm_add_epi8(nib, nib), _mm_set1_epi8(1)));
        __m512i iacc[GMAX];
        for (int g = 0; g < G; g++) iacc[g] = _mm512_setzero_si512();
        for (int j = 0; j < 4; j++) {
            const __mmask64 neg = load_mask64(b->qs + DS_QK / 8 + 8 * j);
            const __m512i mag = iq2s_mag(b->qs + 8 * j, b->qh + 2 * j);
            const __m512i scj = nib_scales4(sc, j);
            for (int g = 0; g < G; g++) {
                const __m512i xv = _mm512_loadu_si512((const void *)(XQ[g] + i + 64 * j));
                const __m512i xs = _mm512_mask_sub_epi8(xv, neg, _mm512_setzero_si512(), xv);
                iacc[g] = _mm512_dpwssd_epi32(iacc[g], _mm512_dpbusd_epi32(_mm512_setzero_si512(), mag, xs), scj);
            }
        }
        const float d = h2f(b->d);
        for (int g = 0; g < G; g++)
            facc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[g]), _mm512_set1_ps(d * DX[g][i / DS_QK] * 0.125f), facc[g]);
    }
    for (int g = 0; g < G; g++) Y[g][o] = _mm512_reduce_add_ps(facc[g]);
}

/* IQ3_S: magnitudes <= 15, |dp| <= 4*15*127; per-32 scales (1 + 2s) through vpdpwssd */
AI void iq3s_row_q8_g(float *const *Y, const int8_t *const *XQ, const float *const *DX, const BIQ3S *b,
                      int in, int o, const int G)
{
    __m512 facc[GMAX];
    for (int g = 0; g < G; g++) facc[g] = _mm512_setzero_ps();
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch(pfc((const char *)b + DS_PF_IQ), _MM_HINT_T0);
        _mm_prefetch(pfc((const char *)b + DS_PF_IQ + 64), _MM_HINT_T0);
        __m512i iacc[GMAX];
        for (int g = 0; g < G; g++) iacc[g] = _mm512_setzero_si512();
        for (int j = 0; j < 4; j++) {
            const __mmask64 neg = load_mask64(b->signs + 8 * j);
            const __m512i mag = iq3s_mag(b->qs + 16 * j, b->qh + 2 * j);
            const __m512i sv = lanes8_2(1 + 2 * (b->scales[j] & 0xf), 1 + 2 * (b->scales[j] >> 4));
            for (int g = 0; g < G; g++) {
                const __m512i xv = _mm512_loadu_si512((const void *)(XQ[g] + i + 64 * j));
                const __m512i xs = _mm512_mask_sub_epi8(xv, neg, _mm512_setzero_si512(), xv);
                iacc[g] = _mm512_dpwssd_epi32(iacc[g], _mm512_dpbusd_epi32(_mm512_setzero_si512(), mag, xs), sv);
            }
        }
        const float d = h2f(b->d);
        for (int g = 0; g < G; g++)
            facc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[g]), _mm512_set1_ps(d * DX[g][i / DS_QK]), facc[g]);
    }
    for (int g = 0; g < G; g++) Y[g][o] = _mm512_reduce_add_ps(facc[g]);
}

/* MXFP4: 64 weights (two 32-blocks) per step: codes by vpshufb, |w| x sign-applied x by vpdpbusd,
 * each block's power-of-two scale times dx in fp32 on its 8 lanes */
AI void mxfp4_row_q8_g(float *const *Y, const int8_t *const *XQ, const float *const *DX, const BMXFP4 *b,
                       int in, int o, const int G)
{
    const __m512i kv = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)kvalues_fp4));
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m512 facc[GMAX];
    for (int g = 0; g < G; g++) facc[g] = _mm512_setzero_ps();
    for (int i = 0; i < in; i += 64, b += 2) {
        _mm_prefetch(pfc((const char *)b + DS_PF_IQ), _MM_HINT_T0);
        const __m256i q = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)b[0].qs)),
                                                  _mm_loadu_si128((const __m128i *)b[1].qs), 1);
        const __m512i lh = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q, m4)),
                                              _mm256_and_si256(_mm256_srli_epi16(q, 4), m4), 1);
        /* [lo0 lo1 hi0 hi1] -> [lo0 hi0 lo1 hi1]: weights i .. i+63 in order */
        const __m512i w = _mm512_shuffle_epi8(kv, _mm512_shuffle_i64x2(lh, lh, _MM_SHUFFLE(3, 1, 2, 0)));
        const __mmask64 neg = _mm512_movepi8_mask(w);
        const __m512i aw = _mm512_abs_epi8(w);
        const float d0 = e8m0h(b[0].e), d1 = e8m0h(b[1].e);
        for (int g = 0; g < G; g++) {
            const __m512i xv = _mm512_loadu_si512((const void *)(XQ[g] + i));
            const __m512i xs = _mm512_mask_sub_epi8(xv, neg, _mm512_setzero_si512(), xv);
            const float s = DX[g][i / DS_QK];
            const __m512 dv = _mm512_insertf32x8(_mm512_set1_ps(d0 * s), _mm256_set1_ps(d1 * s), 1);
            facc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), aw, xs)), dv, facc[g]);
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = _mm512_reduce_add_ps(facc[g]);
}

DEF_ROWS_Q8_P(iq2xs_rows_q8_P, iq2xs_row_q8_g, BIQ2XS, DS_IQ2_XS)
DEF_ROWS_Q8_P(iq2xxs_rows_q8_P, iq2xxs_row_q8_g, BIQ2XXS, DS_IQ2_XXS)
DEF_ROWS_Q8_P(iq2s_rows_q8_P, iq2s_row_q8_g, BIQ2S, DS_IQ2_S)
DEF_ROWS_Q8_P(iq3s_rows_q8_P, iq3s_row_q8_g, BIQ3S, DS_IQ3_S)
DEF_ROWS_Q8_P(mxfp4_rows_q8_P, mxfp4_row_q8_g, BMXFP4, DS_MXFP4)
DEF_ROWS_Q8_P(iq3xxs_rows_q8_P, iq3xxs_row_q8_g, BIQ3XXS, DS_IQ3_XXS)
DEF_ROWS_Q8_P(iq4xs_rows_q8_P, iq4xs_row_q8_g, BIQ4XS, DS_IQ4_XS)
DEF_ROWS_Q8_P(q80_rows_q8_P, q80_row_q8_g, BQ80, DS_Q8_0)

/* Kernels that also need the sums of every 4 activations (s4 << 16: the high word of each lane,
 * per call and token): */
#define S4_MAXIN 8192
#define DEF_ROWS_Q8_S4_P(name, rowfn, RT, ty)                                                  \
static void name(float *const *Y, const int8_t *const *XQ, const float *const *DX, int T,     \
                 const void *W, int in, int o0, int o1)                                       \
{                                                                                              \
    const size_t rb = ds_row_bytes(ty, in);                                                    \
    int32_t s4x[DS_MAXT][S4_MAXIN / 4] __attribute__((aligned(64)));                           \
    const int32_t *S4[DS_MAXT];                                                                \
    for (int t = 0; t < T; t++) {                                                              \
        for (int i = 0; i < in; i += 64)                                                       \
            _mm512_store_si512((void *)(s4x[t] + i / 4), _mm512_slli_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), \
                               _mm512_set1_epi8(1), _mm512_loadu_si512((const void *)(XQ[t] + i))), 16)); \
        S4[t] = s4x[t];                                                                        \
    }                                                                                          \
    for (int o = o0; o < o1; o++) {                                                            \
        const RT *r = (const RT *)((const unsigned char *)W + (size_t)o * rb);                 \
        for (int t = 0; t < T; t += GMAX) {                                                    \
            const int G = T - t < GMAX ? T - t : GMAX;                                         \
            GDISPATCH(rowfn, Y + t, XQ + t, DX + t, S4 + t, r, in, o);                         \
        }                                                                                      \
    }                                                                                          \
}

/* IQ1_S: codes u = g + 1 in {0, 1, 2} gathered from a biased copy of the grid, Σ u x by vpdpbusd,
 * (2s + 1) on dp by vpdpwssd; the shift Σ (delta - 1) x of a 32-block from its activation sum
 * (per call and token), one vpdpwssd per 256 weights: 8 (2s + 1) Σ (g + delta) x =
 * 8 (2s + 1) Σ u x + (+-1 - 8) (2s + 1) Σ x; 1/8 and d * dx once per 256 */
static uint64_t iq1s_gridu[2048] __attribute__((aligned(64)));
__attribute__((constructor)) static void iq1s_init(void)
{
    for (int k = 0; k < 2048; k++) {
        uint64_t v = 0;
        for (int j = 0; j < 8; j++) v |= (uint64_t)(uint8_t)((int8_t)(iq1s_grid[k] >> 8 * j) + 1) << 8 * j;
        iq1s_gridu[k] = v;
    }
}

#define S32_MAXIN 8192

AI void iq1s_row_q8_g(float *const *Y, const int8_t *const *XQ, const float *const *DX, const int32_t *const *S32,
                      const BIQ1S *b, int in, int o, const int G)
{
    const __m512i gq = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m512i rl3 = _mm512_setr_epi32(8, 5, 2, 31, 8, 5, 2, 31, 8, 5, 2, 31, 8, 5, 2, 31), m700 = _mm512_set1_epi32(0x700);
    const __m512i sel[4] = { lanes8_2(0, 1), lanes8_2(2, 3), lanes8_2(4, 5), lanes8_2(6, 7) };
#define IQ1S_S8(t) (8 * (2 * ((t) & 7) + 1))
#define IQ1S_C2(t) ((((t) & 8 ? -1 : 1) - 8) * (2 * ((t) & 7) + 1) & 0xFFFF)
    const __m512i lut_s8 = _mm512_setr_epi32(IQ1S_S8(0), IQ1S_S8(1), IQ1S_S8(2), IQ1S_S8(3), IQ1S_S8(4), IQ1S_S8(5), IQ1S_S8(6), IQ1S_S8(7),
                                             IQ1S_S8(8), IQ1S_S8(9), IQ1S_S8(10), IQ1S_S8(11), IQ1S_S8(12), IQ1S_S8(13), IQ1S_S8(14), IQ1S_S8(15));
    const __m512i lut_c2 = _mm512_setr_epi32(IQ1S_C2(0), IQ1S_C2(1), IQ1S_C2(2), IQ1S_C2(3), IQ1S_C2(4), IQ1S_C2(5), IQ1S_C2(6), IQ1S_C2(7),
                                             IQ1S_C2(8), IQ1S_C2(9), IQ1S_C2(10), IQ1S_C2(11), IQ1S_C2(12), IQ1S_C2(13), IQ1S_C2(14), IQ1S_C2(15));
#undef IQ1S_S8
#undef IQ1S_C2
    __m512 facc[GMAX];
    for (int g = 0; g < G; g++) facc[g] = _mm512_setzero_ps();
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch(pfc((const char *)b + DS_PF_IQ), _MM_HINT_T0);
        /* grid indices of the 32 groups as dwords (groups 0-15, 16-31), scales, shift coefficients */
        const __m512i q32 = _mm512_castsi256_si512(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)b->qh)));
        __m512i I[2];
        for (int h = 0; h < 2; h++) {
            const __m512i qd = _mm512_permutexvar_epi32(_mm512_add_epi32(gq, _mm512_set1_epi32(4 * h)), q32);
            /* field l of the qh word (bits 3l..3l+2) to bits 8-10: rotate left by 8 - 3l (l = 3: by 31) */
            I[h] = _mm512_ternarylogic_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(b->qs + 16 * h))),
                                             _mm512_rolv_epi32(qd, rl3), m700, 0xF8);
        }
        /* qh bits 12-15 (scale, sign of delta) -> 8 (2s + 1) and (+-1 - 8) (2s + 1) by table */
        const __m512i top = _mm512_srli_epi32(q32, 12);
        const __m512i S8 = _mm512_permutexvar_epi32(top, lut_s8);
        const __m256i C2 = _mm512_castsi512_si256(_mm512_permutexvar_epi32(top, lut_c2));
        __m512i iacc[GMAX], iac2[GMAX];
        __m256i dacc[GMAX];
        for (int g = 0; g < G; g++) {
            iacc[g] = iac2[g] = _mm512_setzero_si512();
            dacc[g] = _mm256_dpwssd_epi32(_mm256_setzero_si256(), _mm256_load_si256((const __m256i *)(S32[g] + i / 32)), C2);
        }
        /* two accumulator chains: the vpdpwssd latency, not the gather, bounds one chain */
        for (int j = 0; j < 4; j += 2) {
            const __m512i u0 = _mm512_i32gather_epi64(_mm512_castsi512_si256(I[j >> 1]), (const void *)iq1s_gridu, 8);
            const __m512i u1 = _mm512_i32gather_epi64(_mm512_extracti64x4_epi64(I[j >> 1], 1), (const void *)iq1s_gridu, 8);
            const __m512i cv0 = _mm512_permutexvar_epi32(sel[j], S8), cv1 = _mm512_permutexvar_epi32(sel[j + 1], S8);
            for (int g = 0; g < G; g++) {
                iacc[g] = _mm512_dpwssd_epi32(iacc[g], _mm512_dpbusd_epi32(_mm512_setzero_si512(), u0,
                                              _mm512_loadu_si512((const void *)(XQ[g] + i + 64 * j))), cv0);
                iac2[g] = _mm512_dpwssd_epi32(iac2[g], _mm512_dpbusd_epi32(_mm512_setzero_si512(), u1,
                                              _mm512_loadu_si512((const void *)(XQ[g] + i + 64 * j + 64))), cv1);
            }
        }
        const float d = h2f(b->d);
        for (int g = 0; g < G; g++)
            facc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_add_epi32(iacc[g], iac2[g]), _mm512_zextsi256_si512(dacc[g]))),
                                      _mm512_set1_ps(d * DX[g][i / DS_QK] * 0.125f), facc[g]);
    }
    for (int g = 0; g < G; g++) Y[g][o] = _mm512_reduce_add_ps(facc[g]);
}

/* the activation sum of every 32-block (int32, fits int16 for vpdpwssd), per call and token */
static void iq1s_rows_q8_P(float *const *Y, const int8_t *const *XQ, const float *const *DX, int T,
                           const void *W, int in, int o0, int o1)
{
    const size_t rb = ds_row_bytes(DS_IQ1_S, in);
    int32_t s32x[DS_MAXT][S32_MAXIN / 32] __attribute__((aligned(64)));
    const int32_t *S32[DS_MAXT];
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < in; i += 64) {
            __m512i v = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(1), _mm512_loadu_si512((const void *)(XQ[t] + i)));
            v = _mm512_add_epi32(v, _mm512_shuffle_epi32(v, _MM_PERM_BADC));
            v = _mm512_add_epi32(v, _mm512_shuffle_epi32(v, _MM_PERM_CDAB));
            v = _mm512_add_epi32(v, _mm512_shuffle_i32x4(v, v, _MM_SHUFFLE(2, 3, 0, 1)));
            s32x[t][i / 32] = _mm512_cvtsi512_si32(v);
            s32x[t][i / 32 + 1] = _mm_cvtsi128_si32(_mm512_extracti32x4_epi32(v, 2));
        }
        S32[t] = s32x[t];
    }
    for (int o = o0; o < o1; o++) {
        const BIQ1S *r = (const BIQ1S *)((const unsigned char *)W + (size_t)o * rb);
        for (int t = 0; t < T; t += GMAX) {
            const int G = T - t < GMAX ? T - t : GMAX;
            GDISPATCH(iq1s_row_q8_g, Y + t, XQ + t, DX + t, S32 + t, r, in, o);
        }
    }
}

typedef struct { uint8_t qs[DS_QK / 8]; uint16_t qh[DS_QK / 32]; } __attribute__((packed)) BIQ1SB;   /* /r body: 48 */
typedef struct { uint16_t qs[DS_QK / 8]; } BIQ2XXSB;                                               /* /r body: 64 */

/* d * dx / 8 of a /r row's nb blocks for G tokens (the header's fp16 scales, 16 at a time) */
AI void rh_scales(float (*dd)[RH_MAXNB], const uint16_t *hd, const float *const *DX, int nb, const int G)
{
    for (int ib = 0; ib < nb; ib += 16) {
        const __mmask16 m = nb - ib >= 16 ? (__mmask16)0xFFFF : (__mmask16)((1u << (nb - ib)) - 1);
        const __m512 d = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(m, hd + ib));
        for (int g = 0; g < G; g++)
            _mm512_mask_storeu_ps(dd[g] + ib, m, _mm512_mul_ps(_mm512_mul_ps(d, _mm512_maskz_loadu_ps(m, DX[g] + ib)), _mm512_set1_ps(0.125f)));
    }
}

/* IQ1_SR (the step-ordered layout): step j's gather of the groups j of the eight 32-blocks puts
 * block b in lanes 2b, 2b+1, so with the activations permuted the same way once per call, one
 * vpdpbusd per 64 weights accumulates straight into per-block lanes for all four steps and the
 * (2s + 1) scales go on once per 256 (one vpdpwssd, |lane| <= 4064 fits int16): no per-64 scale
 * permute or vpdpwssd. Same integers as IQ1_S per block, fp32 lanes summed in another order. */
AI void iq1sr_row_q8_g(float *const *Y, const int8_t *const *XP, const float *const *DX, const int32_t *const *S32,
                       const unsigned char *row, int in, int o, const int G)
{
    const int nb = in / DS_QK;
    const BIQ1SB *b = (const BIQ1SB *)(row + 2 * nb);
    float dd[GMAX][RH_MAXNB] __attribute__((aligned(64)));
    rh_scales(dd, (const uint16_t *)row, DX, nb, G);
    const __m512i dup = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7);
    const __m512i pair = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    /* field l of a block's qh word to bits 8-10: rotate left by 8 - 3l (steps 0, 1 | 2, 3) */
    const __m512i rl01 = _mm512_setr_epi32(8, 8, 8, 8, 8, 8, 8, 8, 5, 5, 5, 5, 5, 5, 5, 5);
    const __m512i rl23 = _mm512_setr_epi32(2, 2, 2, 2, 2, 2, 2, 2, 31, 31, 31, 31, 31, 31, 31, 31);
    const __m512i m700 = _mm512_set1_epi32(0x700);
#define IQ1S_S8(t) (8 * (2 * ((t) & 7) + 1))
#define IQ1S_C2(t) ((((t) & 8 ? -1 : 1) - 8) * (2 * ((t) & 7) + 1) & 0xFFFF)
    const __m512i lut_s8 = _mm512_setr_epi32(IQ1S_S8(0), IQ1S_S8(1), IQ1S_S8(2), IQ1S_S8(3), IQ1S_S8(4), IQ1S_S8(5), IQ1S_S8(6), IQ1S_S8(7),
                                             IQ1S_S8(8), IQ1S_S8(9), IQ1S_S8(10), IQ1S_S8(11), IQ1S_S8(12), IQ1S_S8(13), IQ1S_S8(14), IQ1S_S8(15));
    const __m512i lut_c2 = _mm512_setr_epi32(IQ1S_C2(0), IQ1S_C2(1), IQ1S_C2(2), IQ1S_C2(3), IQ1S_C2(4), IQ1S_C2(5), IQ1S_C2(6), IQ1S_C2(7),
                                             IQ1S_C2(8), IQ1S_C2(9), IQ1S_C2(10), IQ1S_C2(11), IQ1S_C2(12), IQ1S_C2(13), IQ1S_C2(14), IQ1S_C2(15));
#undef IQ1S_S8
#undef IQ1S_C2
    __m512 facc[GMAX];
    for (int g = 0; g < G; g++) facc[g] = _mm512_setzero_ps();
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch(pfc((const char *)b + DS_PF_IQ), _MM_HINT_T0);
        const __m512i q32 = _mm512_castsi256_si512(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)b->qh)));
        const __m512i qd = _mm512_permutexvar_epi32(dup, q32);
        const __m512i I0 = _mm512_ternarylogic_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)b->qs)),
                                                     _mm512_rolv_epi32(qd, rl01), m700, 0xF8);
        const __m512i I1 = _mm512_ternarylogic_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(b->qs + 16))),
                                                     _mm512_rolv_epi32(qd, rl23), m700, 0xF8);
        const __m512i u0 = _mm512_i32gather_epi64(_mm512_castsi512_si256(I0), (const void *)iq1s_gridu, 8);
        const __m512i u1 = _mm512_i32gather_epi64(_mm512_extracti64x4_epi64(I0, 1), (const void *)iq1s_gridu, 8);
        const __m512i u2 = _mm512_i32gather_epi64(_mm512_castsi512_si256(I1), (const void *)iq1s_gridu, 8);
        const __m512i u3 = _mm512_i32gather_epi64(_mm512_extracti64x4_epi64(I1, 1), (const void *)iq1s_gridu, 8);
        const __m512i top = _mm512_srli_epi32(q32, 12);
        const __m512i CV = _mm512_permutexvar_epi32(pair, _mm512_permutexvar_epi32(top, lut_s8));
        const __m256i C2 = _mm512_castsi512_si256(_mm512_permutexvar_epi32(top, lut_c2));
        for (int g = 0; g < G; g++) {
            const int8_t *xp = XP[g] + i;
            const __m512i a = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), u0, _mm512_load_si512((const void *)xp)),
                                                  u2, _mm512_load_si512((const void *)(xp + 128)));
            const __m512i c = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), u1, _mm512_load_si512((const void *)(xp + 64))),
                                                  u3, _mm512_load_si512((const void *)(xp + 192)));
            const __m256i dl = _mm256_dpwssd_epi32(_mm256_setzero_si256(), _mm256_load_si256((const __m256i *)(S32[g] + i / 32)), C2);
            const __m512i blk = _mm512_dpwssd_epi32(_mm512_zextsi256_si512(dl), _mm512_add_epi32(a, c), CV);
            facc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(blk), _mm512_set1_ps(dd[g][i / DS_QK]), facc[g]);
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = _mm512_reduce_add_ps(facc[g]);
}

/* per token: the 32-block activation sums and the activations in step order (lane L of step j of
 * a 256: bytes 4 (8 (L / 2) + (L % 2) + 2 j) ..), shared by the step-ordered layouts. Kept per
 * thread while the activation pointer and the caller's sync epoch (ds_gq_epoch, 0: no reuse)
 * stay the same. */
static void xstep_prep(const int8_t *const *XQ, int T, int in, const int8_t **XP, const int32_t **S32)
{
    static __thread int32_t s32x[DS_MAXT][S32_MAXIN / 32] __attribute__((aligned(64)));
    static __thread int8_t xp[DS_MAXT][S32_MAXIN] __attribute__((aligned(64)));
    static __thread const int8_t *mx[DS_MAXT];
    static __thread unsigned mep[DS_MAXT];
    static __thread int min_[DS_MAXT];
    __m512i pidx[4];
    for (int j = 0; j < 4; j++) {
        int32_t v[16];
        for (int L = 0; L < 16; L++) v[L] = (8 * (L / 2) + (L % 2) + 2 * j) & 31;
        pidx[j] = _mm512_loadu_si512((const void *)v);
    }
    for (int t = 0; t < T; t++) {
        S32[t] = s32x[t];
        XP[t] = xp[t];
        if (ds_xmemo && ds_gq_epoch && mx[t] == XQ[t] && mep[t] == ds_gq_epoch && min_[t] == in) continue;
        mx[t] = XQ[t];
        mep[t] = ds_gq_epoch;
        min_[t] = in;
        for (int i = 0; i < in; i += 64) {
            __m512i v = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(1), _mm512_loadu_si512((const void *)(XQ[t] + i)));
            v = _mm512_add_epi32(v, _mm512_shuffle_epi32(v, _MM_PERM_BADC));
            v = _mm512_add_epi32(v, _mm512_shuffle_epi32(v, _MM_PERM_CDAB));
            v = _mm512_add_epi32(v, _mm512_shuffle_i32x4(v, v, _MM_SHUFFLE(2, 3, 0, 1)));
            s32x[t][i / 32] = _mm512_cvtsi512_si32(v);
            s32x[t][i / 32 + 1] = _mm_cvtsi128_si32(_mm512_extracti32x4_epi32(v, 2));
        }
        for (int i = 0; i < in; i += DS_QK) {
            const int8_t *x = XQ[t] + i;
            const __m512i a0 = _mm512_loadu_si512((const void *)x), a1 = _mm512_loadu_si512((const void *)(x + 64));
            const __m512i a2 = _mm512_loadu_si512((const void *)(x + 128)), a3 = _mm512_loadu_si512((const void *)(x + 192));
            for (int j = 0; j < 4; j++)
                _mm512_store_si512((void *)(xp[t] + i + 64 * j),
                                   _mm512_mask_blend_epi32(0xFF00, _mm512_permutex2var_epi32(a0, pidx[j], a1),
                                                           _mm512_permutex2var_epi32(a2, pidx[j], a3)));
        }
    }
}

static void iq1sr_rows_q8_P(float *const *Y, const int8_t *const *XQ, const float *const *DX, int T,
                            const void *W, int in, int o0, int o1)
{
    const size_t rb = ds_row_bytes(DS_IQ1_SR, in);
    const int32_t *S32[DS_MAXT];
    const int8_t *XP[DS_MAXT];
    xstep_prep(XQ, T, in, XP, S32);
    for (int o = o0; o < o1; o++) {
        const unsigned char *r = (const unsigned char *)W + (size_t)o * rb;
        for (int t = 0; t < T; t += GMAX) {
            const int G = T - t < GMAX ? T - t : GMAX;
            GDISPATCH(iq1sr_row_q8_g, Y + t, XP + t, DX + t, S32 + t, r, in, o);
        }
    }
}

/* IQ2_XXSR (the step-ordered IQ2_XXS layout): step j gathers group j of the eight 32-blocks into
 * lanes 2b, 2b + 1 of block b, its 64 sign bits are qword j of one multishift + vpermt2b per 256
 * (kmovq from memory, no per-step permute + test), the step-ordered activations make a lane's
 * block constant, so the four vpdpbusd accumulate straight into per-block lanes and the (2s + 1)
 * scales go on once per 256 (vpmulld): no per-64 scale permute or vpdpwssd. Same integers per
 * block as IQ2_XXS, fp32 lane sums in another order. */
AI void iq2xxsr_row_q8_g(float *const *Y, const int8_t *const *XP, const float *const *DX, const unsigned char *row,
                         int in, int o, const int G)
{
    const int nb = in / DS_QK;
    const BIQ2XXSB *b = (const BIQ2XXSB *)(row + 2 * nb);
    float dd[GMAX][RH_MAXNB] __attribute__((aligned(64)));
    rh_scales(dd, (const uint16_t *)row, DX, nb, G);
    const __m512i ks0 = _mm512_load_si512(ksigns_iq2xs), ks1 = _mm512_load_si512(ksigns_iq2xs + 64);
    const __m256i ctl = _mm256_set1_epi64x(0x312A231C150E0700LL);   /* fields at bits 0, 7, .., 49 */
    /* lanes 4 j .. 4 j + 3: dword 2 j (scale byte of qword j, times 2), low nibble for blocks 2 j */
    const __m512i scix = _mm512_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6);
    const __m512i scsh = _mm512_setr_epi32(0, 0, 4, 4, 0, 0, 4, 4, 0, 0, 4, 4, 0, 0, 4, 4);
    const __m512i m1e = _mm512_set1_epi32(0x1E), one = _mm512_set1_epi32(1);
    __m512 facc[GMAX];
    uint64_t sg[4] __attribute__((aligned(32)));
    for (int g = 0; g < G; g++) facc[g] = _mm512_setzero_ps();
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch(pfc((const char *)b + DS_PF_IQ), _MM_HINT_T0);
        _mm_prefetch(pfc((const char *)b + DS_PF_IQ + 64), _MM_HINT_T0);
        const uint8_t *q = (const uint8_t *)b->qs;
        const __m256i qs = _mm256_loadu_si256((const __m256i *)(q + 32));
        const __m512i f = _mm512_zextsi256_si512(_mm256_multishift_epi64_epi8(ctl, qs));
        _mm256_store_si256((__m256i *)sg, _mm512_castsi512_si256(_mm512_permutex2var_epi8(ks0, f, ks1)));
        /* (2 s + 1) per lane: the byte at bit 55 shifted down (bit 0 = a sign bit, cleared) */
        const __m512i sc = _mm512_srlv_epi32(_mm512_permutexvar_epi32(scix, _mm512_zextsi256_si512(_mm256_srli_epi64(qs, 55))), scsh);
        const __m512i SCV = _mm512_ternarylogic_epi32(sc, m1e, one, 0xEA);   /* (sc & 0x1E) | 1 */
        __m512i iacc[GMAX];
        for (int g = 0; g < G; g++) iacc[g] = _mm512_setzero_si512();
        for (int j = 0; j < 4; j++) {
            const __mmask64 neg = _load_mask64((__mmask64 *)&sg[j]);
            const __m512i mag = _mm512_i32gather_epi64(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(q + 8 * j))),
                                                       (const void *)iq2xxs_grid, 8);
            for (int g = 0; g < G; g++) {
                const __m512i xv = _mm512_load_si512((const void *)(XP[g] + i + 64 * j));
                iacc[g] = _mm512_dpbusd_epi32(iacc[g], mag, _mm512_mask_sub_epi8(xv, neg, _mm512_setzero_si512(), xv));
            }
        }
        for (int g = 0; g < G; g++)
            facc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_mullo_epi32(iacc[g], SCV)), _mm512_set1_ps(dd[g][i / DS_QK]), facc[g]);
    }
    for (int g = 0; g < G; g++) Y[g][o] = _mm512_reduce_add_ps(facc[g]);
}

static void iq2xxsr_rows_q8_P(float *const *Y, const int8_t *const *XQ, const float *const *DX, int T,
                              const void *W, int in, int o0, int o1)
{
    const size_t rb = ds_row_bytes(DS_IQ2_XXSR, in);
    const int32_t *S32[DS_MAXT];
    const int8_t *XP[DS_MAXT];
    xstep_prep(XQ, T, in, XP, S32);
    for (int o = o0; o < o1; o++) {
        const unsigned char *r = (const unsigned char *)W + (size_t)o * rb;
        for (int t = 0; t < T; t += GMAX) {
            const int G = T - t < GMAX ? T - t : GMAX;
            GDISPATCH(iq2xxsr_row_q8_g, Y + t, XP + t, DX + t, r, in, o);
        }
    }
}

/* Q5_K: unsigned 5-bit codes by vpdpbusd (|dp| <= 4*31*128 fits int16), the 6-bit scales and
 * mins as (value, 0) pairs through vpdpwssd on dp and s4; d * dx and dmin * dx once per 256 */
AI void q5k_row_q8_g(float *const *Y, const int8_t *const *XQ, const float *const *DX, const int32_t *const *S4,
                     const BQ5K *b, int in, int o, const int G)
{
    __m512 facc[GMAX];
    for (int g = 0; g < G; g++) facc[g] = _mm512_setzero_ps();
    for (int i = 0; i < in; i += DS_QK, b++) {
        _mm_prefetch(pfc((const char *)b + DS_PF), _MM_HINT_T0);
        _mm_prefetch(pfc((const char *)b + DS_PF + 64), _MM_HINT_T0);
        _mm_prefetch(pfc((const char *)b + DS_PF + 128), _MM_HINT_T0);
        uint8_t sc[8], mn[8];
        for (int k = 0; k < 8; k++) scale_min_k4(k, b->scales, &sc[k], &mn[k]);
        const __m256i qh = _mm256_loadu_si256((const __m256i *)b->qh);
        __m512i isc[GMAX], imn[GMAX];
        for (int g = 0; g < G; g++) isc[g] = imn[g] = _mm512_setzero_si512();
        for (int j = 0; j < 4; j++) {
            const __m512i u = q5k_codes64(b->qs + 32 * j, qh, j);
            const __m512i sv = lanes8_2(sc[2 * j], sc[2 * j + 1]), mv = lanes8_2(mn[2 * j] << 16, mn[2 * j + 1] << 16);
            for (int g = 0; g < G; g++) {
                const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, _mm512_loadu_si512((const void *)(XQ[g] + i + 64 * j)));
                isc[g] = _mm512_dpwssd_epi32(isc[g], dp, sv);
                imn[g] = _mm512_dpwssd_epi32(imn[g], _mm512_load_si512((const void *)(S4[g] + (i + 64 * j) / 4)), mv);
            }
        }
        const float d = h2f(b->d), dm = h2f(b->dmin);
        for (int g = 0; g < G; g++) {
            facc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isc[g]), _mm512_set1_ps(d * DX[g][i / DS_QK]), facc[g]);
            facc[g] = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(imn[g]), _mm512_set1_ps(dm * DX[g][i / DS_QK]), facc[g]);
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = _mm512_reduce_add_ps(facc[g]);
}

DEF_ROWS_Q8_S4_P(q5k_rows_q8_P, q5k_row_q8_g, BQ5K, DS_Q5_K)
#endif /* DS_VNNI */

int ds_have_q8(int t)
{
#if defined(DS_VNNI)
    return t == DS_IQ2_XS || t == DS_IQ3_XXS || t == DS_IQ4_XS || t == DS_Q6_K || t == DS_Q8_0 ||
           t == DS_IQ2_XXS || t == DS_IQ2_S || t == DS_IQ3_S || t == DS_MXFP4 || t == DS_IQ1_S || t == DS_Q5_K ||
           t == DS_IQ1_SR || t == DS_IQ2_XXSR;
#else
    (void)t;
    return 0;
#endif
}

void ds_rows_q8_P(int t, float *const *Y, const int8_t *const *XQ, const float *const *DX, int T,
                  const void *W, int in, int o0, int o1)
{
#if defined(DS_VNNI)
    {
        const char *lim = (const char *)W + (size_t)o1 * ds_row_bytes(t, in);
        ds_pf_lim = (ds_pf_run && (uintptr_t)ds_pf_run > (uintptr_t)lim ? (const char *)ds_pf_run : lim) - 64;
    }
    if (t == DS_IQ2_XS) { iq2xs_rows_q8_P(Y, XQ, DX, T, W, in, o0, o1); return; }
    if (t == DS_IQ3_XXS) { iq3xxs_rows_q8_P(Y, XQ, DX, T, W, in, o0, o1); return; }
    if (t == DS_IQ4_XS) { iq4xs_rows_q8_P(Y, XQ, DX, T, W, in, o0, o1); return; }
    if (t == DS_Q6_K && in <= Q6K_MAXIN) { q6k_rows_q8_P(Y, XQ, DX, T, W, in, o0, o1); return; }
    if (t == DS_Q8_0) { q80_rows_q8_P(Y, XQ, DX, T, W, in, o0, o1); return; }
    if (t == DS_IQ2_XXS) { iq2xxs_rows_q8_P(Y, XQ, DX, T, W, in, o0, o1); return; }
    if (t == DS_IQ2_S) { iq2s_rows_q8_P(Y, XQ, DX, T, W, in, o0, o1); return; }
    if (t == DS_IQ3_S) { iq3s_rows_q8_P(Y, XQ, DX, T, W, in, o0, o1); return; }
    if (t == DS_MXFP4) { mxfp4_rows_q8_P(Y, XQ, DX, T, W, in, o0, o1); return; }
    if (t == DS_IQ1_S && in <= S32_MAXIN) { iq1s_rows_q8_P(Y, XQ, DX, T, W, in, o0, o1); return; }
    if (t == DS_IQ1_SR && in <= S32_MAXIN) { iq1sr_rows_q8_P(Y, XQ, DX, T, W, in, o0, o1); return; }
    if (t == DS_IQ2_XXSR && in <= S32_MAXIN) { iq2xxsr_rows_q8_P(Y, XQ, DX, T, W, in, o0, o1); return; }
    if (t == DS_Q5_K && in <= S4_MAXIN) { q5k_rows_q8_P(Y, XQ, DX, T, W, in, o0, o1); return; }
#endif
    (void)t; (void)Y; (void)XQ; (void)DX; (void)T; (void)W; (void)in; (void)o0; (void)o1;
}

void ds_rows_q8(int t, float *y, const int8_t *xq, const float *dx, const void *W, int in, int o0, int o1)
{
    ds_rows_q8_P(t, &y, &xq, &dx, 1, W, in, o0, o1);
}
