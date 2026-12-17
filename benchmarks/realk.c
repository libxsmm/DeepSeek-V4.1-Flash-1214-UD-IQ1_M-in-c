/* realk - kernels on real weights: for every expert tensor of the given layers, rows of expert e
 * against an input vector x (a float32 file of [in] values, e.g. a spec dump row, or gaussian):
 * fp32 kernel and int8 kernel vs a float64 dot of the dequantized row.
 *   realk MODEL.gguf LAYERS(e.g. 2,14,30) [X5120.f32] [EXPERT]
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gguf.h"
#include "gq.h"

static void run(const DsGguf *g, const char *name, const float *xin, int e)
{
    const DsTensor *t = ds_gguf_find(g, name);
    if (!t) return;
    const int in = (int)t->ne[0], rows = (int)t->ne[1], nr = rows < 256 ? rows : 256;
    const size_t rb = ds_row_bytes(t->type, in);
    unsigned char *w = malloc(rb * nr);
    ds_gguf_read(g, t->shard, t->off + (int64_t)e * rows * (int64_t)rb, (int64_t)(rb * nr), w);
    float *x = malloc(sizeof(float) * in), *dx = malloc(sizeof(float) * (in / 256)), *wr = malloc(sizeof(float) * in);
    int8_t *xq = malloc(in);
    if (xin) memcpy(x, xin, sizeof(float) * in);
    else for (int i = 0; i < in; i++) x[i] = (float)(sin(i * 12.9898) * 43758.5453 - floor(sin(i * 12.9898) * 43758.5453) - 0.5);
    for (int c = 0; c < in / 256; c++) ds_quant_x(xq + c * 256, dx + c, x + c * 256, 256);
    float *y32 = malloc(sizeof(float) * nr), *y8 = malloc(sizeof(float) * nr);
    const float *X[1] = { x };
    float *Y[1] = { y32 };
    ds_rows_P(t->type, Y, X, 1, w, in, 0, nr);
    const int8_t *XQ[1] = { xq };
    const float *DX[1] = { dx };
    Y[0] = y8;
    const int q8 = ds_have_q8(t->type);
    if (q8) ds_rows_q8_P(t->type, Y, XQ, DX, 1, w, in, 0, nr);
    double e32 = 0, e8 = 0, n2 = 0, e8x = 0;
    for (int r = 0; r < nr; r++) {
        ds_dequant(t->type, w + rb * r, wr, in);
        double ref = 0, refq = 0;
        for (int i = 0; i < in; i++) { ref += (double)wr[i] * x[i]; refq += (double)wr[i] * xq[i] * dx[i / 256]; }
        e32 += (y32[r] - ref) * (y32[r] - ref);
        if (q8) { e8 += (y8[r] - ref) * (y8[r] - ref); e8x += (y8[r] - refq) * (y8[r] - refq); }
        n2 += ref * ref;
    }
    printf("%-34s %-8s in %5d e%3d  fp32 rel %.2e   int8 rel %.2e (vs quantized-x exact %.2e)\n", name, ds_type_name(t->type), in, e,
           sqrt(e32 / n2), q8 ? sqrt(e8 / n2) : NAN, q8 ? sqrt(e8x / n2) : NAN);
    free(w); free(x); free(dx); free(wr); free(xq); free(y32); free(y8);
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: realk MODEL.gguf LAYERS [X.f32] [EXPERT]\n"); return 2; }
    DsGguf g;
    if (ds_gguf_open(&g, argv[1])) return 1;
    float *x = NULL;
    if (argc > 3 && strcmp(argv[3], "-")) {
        FILE *f = fopen(argv[3], "rb");
        x = malloc(sizeof(float) * 5120);
        if (!f || fread(x, sizeof(float), 5120, f) != 5120) { fprintf(stderr, "bad x\n"); return 1; }
        fclose(f);
    }
    const int e = argc > 4 ? atoi(argv[4]) : 0;
    for (char *s = strtok(argv[2], ","); s; s = strtok(NULL, ",")) {
        const int il = atoi(s);
        const char *nm[] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_shexp", "ffn_down_shexp", "attn_q_b", "attn_output_b" };
        for (int k = 0; k < 7; k++) {
            char name[128];
            snprintf(name, sizeof name, "blk.%d.%s.weight", il, nm[k]);
            const DsTensor *t = ds_gguf_find(&g, name);
            run(&g, name, t && t->ne[0] == 5120 ? x : NULL, k < 3 ? e : 0);
        }
    }
    ds_gguf_close(&g);
    return 0;
}
