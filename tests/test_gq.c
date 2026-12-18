/* SPDX-License-Identifier: Apache-2.0 */
/* test_gq.c - every fused kernel == dequantise then the fp32 kernel, to the bit; the int8
 * kernels within a small relative error. Random but valid blocks. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gq.h"

static unsigned long long rs = 88172645463325252ull;
static unsigned rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (unsigned)rs; }
static float frnd(void) { return (float)(rnd() % 20001) / 10000.0f - 1.0f; }

static void fill(int t, unsigned char *p, int rows, int in)
{
    const size_t rb = ds_row_bytes(t, in);
    for (size_t i = 0; i < rb * rows; i++) p[i] = (unsigned char)rnd();
    int bb = 0, nd = 0, off[2] = { 0, 0 };
    switch (t) {
    case DS_Q8_0: bb = 34; nd = 1; break;
    case DS_Q5_K: bb = 176; nd = 2; off[1] = 2; break;
    case DS_Q6_K: bb = 210; nd = 1; off[0] = 208; break;
    case DS_IQ2_XS: bb = 74; nd = 1; break;
    case DS_IQ3_XXS: bb = 98; nd = 1; break;
    case DS_IQ4_XS: bb = 136; nd = 1; break;
    case DS_IQ2_XXS: case DS_IQ2_XXSR: bb = 66; nd = 1; break;
    case DS_IQ2_S: bb = 82; nd = 1; break;
    case DS_IQ3_S: bb = 110; nd = 1; break;
    case DS_IQ1_S: case DS_IQ1_SR: bb = 50; nd = 1; break;
    case DS_IQ4_NL: bb = 18; nd = 1; break;
    case DS_MXFP4:   /* E8M0 scales 2^-10 .. 2^-3 */
        for (size_t b = 0; b < rb * rows / 17; b++) p[b * 17] = (unsigned char)(118 + rnd() % 8);
        return;
    case DS_F32: for (size_t i = 0; i < (size_t)rows * in; i++) ((float *)p)[i] = frnd(); return;
    case DS_BF16:
        for (size_t i = 0; i < (size_t)rows * in; i++) {
            const float f = frnd();
            uint32_t u;
            memcpy(&u, &f, 4);
            ((uint16_t *)p)[i] = (uint16_t)(u >> 16);
        }
        return;
    }
    for (size_t b = 0; b < rb * rows / bb; b++)
        for (int k = 0; k < nd; k++) {
            const uint16_t h = (uint16_t)(0x2000 + rnd() % 0x400);   /* ~0.008-0.016 */
            memcpy(p + b * bb + off[k], &h, 2);
        }
}

int main(void)
{
    const int types[] = { DS_F32, DS_BF16, DS_Q8_0, DS_Q5_K, DS_Q6_K, DS_IQ1_S, DS_IQ1_SR, DS_IQ2_XS, DS_IQ3_XXS, DS_IQ4_XS,
                          DS_IQ2_XXS, DS_IQ2_XXSR, DS_IQ2_S, DS_IQ3_S, DS_MXFP4, DS_IQ4_NL };
    const int ins[] = { 256, 2304, 4608 };
    const int rows = 37;
    int fails = 0;
    for (size_t ti = 0; ti < sizeof types / sizeof *types; ti++)
        for (size_t ii = 0; ii < sizeof ins / sizeof *ins; ii++) {
            const int t = types[ti], in = ins[ii];
            const size_t rb = ds_row_bytes(t, in);
            unsigned char *W = (unsigned char *)malloc(rb * rows);
            float *Wf = (float *)malloc(sizeof(float) * (size_t)rows * in), *x = (float *)malloc(sizeof(float) * in);
            float y[64], yr[64], yq[64];
            fill(t, W, rows, in);
            /* the repacked layouts: ggml blocks repacked; results against the ggml type's kernels */
            unsigned char *Wo = NULL;
            const int src = t == DS_IQ1_SR ? DS_IQ1_S : t == DS_IQ2_XXSR ? DS_IQ2_XXS : -1;
            if (src >= 0) {
                int tt = src;
                Wo = (unsigned char *)malloc(rb * rows);
                memcpy(Wo, W, rb * rows);
                ds_repack(&tt, W, rb * rows, in);
                if (tt != t) { printf("repack failed\n"); return 1; }
            }
            for (int i = 0; i < in; i++) x[i] = frnd();
            for (int r = 0; r < rows; r++) ds_dequant(t, W + (size_t)r * rb, Wf + (size_t)r * in, in);
            ds_rows(t, y, x, W, in, 0, rows);
            ds_rows(DS_F32, yr, x, Wf, in, 0, rows);
            int bad = memcmp(y, yr, sizeof(float) * rows) != 0;
            /* row split must not matter */
            ds_rows(t, yq, x, W, in, 0, 5);
            ds_rows(t, yq, x, W, in, 5, rows);
            bad |= memcmp(y, yq, sizeof(float) * rows) != 0;
            double q8err = 0;
            /* T tokens per row read: every token bit-identical to its single-token result */
            float *XT[DS_MAXT], *YT[DS_MAXT], ys[64];
            for (int k = 0; k < DS_MAXT; k++) {
                XT[k] = (float *)malloc(sizeof(float) * in);
                YT[k] = (float *)malloc(sizeof(float) * 64);
                for (int i = 0; i < in; i++) XT[k][i] = frnd();
            }
            for (int T = 1; T <= DS_MAXT; T++) {
                ds_rows_P(t, YT, (const float *const *)XT, T, W, in, 0, rows);
                for (int k = 0; k < T; k++) {
                    ds_rows(t, ys, XT[k], W, in, 0, rows);
                    bad |= memcmp(ys, YT[k], sizeof(float) * rows) != 0;
                }
            }
            if (ds_have_q8(t)) {
                int8_t *XQ[DS_MAXT];
                float *DX[DS_MAXT];
                for (int k = 0; k < DS_MAXT; k++) {
                    XQ[k] = (int8_t *)malloc(in);
                    DX[k] = (float *)malloc(sizeof(float) * 64);
                    ds_quant_x(XQ[k], DX[k], XT[k], in);
                }
                for (int T = 1; T <= DS_MAXT; T++) {
                    ds_rows_q8_P(t, YT, (const int8_t *const *)XQ, (const float *const *)DX, T, W, in, 0, rows);
                    for (int k = 0; k < T; k++) {
                        ds_rows_q8(t, ys, XQ[k], DX[k], W, in, 0, rows);
                        bad |= memcmp(ys, YT[k], sizeof(float) * rows) != 0;
                    }
                }
                for (int k = 0; k < DS_MAXT; k++) { free(XQ[k]); free(DX[k]); }
            }
            for (int k = 0; k < DS_MAXT; k++) { free(XT[k]); free(YT[k]); }
            if (ds_have_q8(t)) {
                int8_t *xq = (int8_t *)malloc(in);
                float dx[64];
                ds_quant_x(xq, dx, x, in);
                ds_rows_q8(t, yq, xq, dx, W, in, 0, rows);
                double num = 0, den = 0;
                for (int r = 0; r < rows; r++) { num += (yq[r] - yr[r]) * (yq[r] - yr[r]); den += yr[r] * yr[r]; }
                q8err = sqrt(num / den);
                bad |= q8err > 2e-2;
                free(xq);
            }
            if (Wo) {
                /* exact path bit-identical to the ggml type; int8 the same integers, fp32 lane sums reordered */
                float y1[64], ys1[64], ysr[64];
                ds_rows(src, y1, x, Wo, in, 0, rows);
                bad |= memcmp(y1, y, sizeof(float) * rows) != 0;
                int8_t *xq = (int8_t *)malloc(in);
                float dx[64];
                ds_quant_x(xq, dx, x, in);
                ds_rows_q8(src, ys1, xq, dx, Wo, in, 0, rows);
                ds_rows_q8(t, ysr, xq, dx, W, in, 0, rows);
                /* against the rows' largest output: a cancelling row's fp32 error is the partials' */
                double md = 0, ym = 1e-30;
                for (int r = 0; r < rows; r++) { md = fmax(md, fabs(ys1[r] - ysr[r])); ym = fmax(ym, fabs(ys1[r])); }
                md /= ym;
                bad |= md > 2e-6;
                printf("  %s int8 vs %s int8: max diff / max |y| %.2e\n", ds_type_name(t), ds_type_name(src), md);
                free(xq);
                free(Wo);
            }
            printf("%-8s in %5d: fused == dequant+f32, T-token == 1-token %s%s", ds_type_name(t), in, bad ? "FAIL" : "ok",
                   ds_have_q8(t) ? "" : "\n");
            if (ds_have_q8(t)) printf(", int8 rel err %.2e\n", q8err);
            fails += bad;
            free(W); free(Wf); free(x);
        }
    printf(fails ? "test_gq: %d FAILED\n" : "test_gq: all passed\n", fails);
    return fails != 0;
}
