/* SPDX-License-Identifier: Apache-2.0 */
/* forward.c - decode state and the forward sweep over 1..DS_MAXT tokens, tensor parallel over the
 * thread groups (one per NUMA node; the Kimi K3 / Inkling-2 TP-per-SNC layout in one process).
 *
 * Every group keeps its own node-local replica of the activations and of every cache (window KV,
 * compressor rings, compressed rows, index keys), and synchronizes only within itself
 * (ds_group_barrier). Group g computes q heads [h0, h1) end to end (projection, RoPE, attention,
 * inverse RoPE) and a share of the rows of every other matrix; gathers move the sliced results
 * between groups (a ready flag per group, sequence numbered, then one pull of every other
 * group's slice into the local replica). Small sequential pieces (norm statistics, Sinkhorn
 * mixes, compressor pooling, top-k) are computed redundantly by every group (or thread) from the
 * same inputs, in the same order.
 *
 * A sweep of T tokens (speculative verify, prefill) reads every weight row once for all T and
 * every routed expert once for the tokens that chose it. All state is positional (rings of
 * window KV and compressor inputs, compressed rows by group index, the token history), so
 * stepping back up to DS_MAXT positions is free: ds_state_set_pos.
 *
 * Elementwise work runs on 256-element chunks owned by one thread of the group; every reduction is
 * a sum of per-chunk partials in chunk order; attention partials are fixed key chunks merged in
 * order. Rows, chunks, heads and tokens per sweep do not change any arithmetic, so the output is
 * bit-identical for any thread, group or sweep size. The executable spec is tools/ds41_ref.py
 * (validated against llama.cpp). */
#define _GNU_SOURCE

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ds41.h"
#include "gq.h"
#include "par.h"
#include "team.h"

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

int ds_prof_on;
double ds_prof_work[DS_PROF_MAXT][DS_PROF_PAD] __attribute__((aligned(64)));
double ds_prof_wait[DS_PROF_MAXT][DS_PROF_PAD] __attribute__((aligned(64)));
const char *const ds_prof_name[DSP_N] = {
    "embed", "engram", "attn mix+norm", "q_a/kv proj", "qr/kv/compress", "q_b/index q", "index top-k",
    "attention", "wo_a/wo_b", "ffn mix+norm", "router", "experts+shared up", "experts down", "lm_head"
};

/* mix partials of an hc chunk in MIX_SPLIT cache lines, one per mix item (one writer per line in
 * every replica): rows k at 16 (k / MIXR) + k % MIXR, |x|^2 at MIXSS (after the first item's rows) */
#define MIX_SPLIT 2
#define MIXR (DS_MIX / MIX_SPLIT)
#define MIXS (16 * MIX_SPLIT)
#define MIXO(k) (16 * ((k) / MIXR) + (k) % MIXR)
#define MIXSS MIXR
_Static_assert(DS_MIX % MIX_SPLIT == 0 && MIXR < 16, "mix item rows + |x|^2 per line");
#define AK 32            /* keys per attention task chunk at most (DS_AK: 8..32) */
#define AKMIN 8
#define HB 8             /* q heads per attention task (at most: fewer when tasks < threads) */
#define PB 8             /* gate/up pairs per item */
#define RKC 8            /* router row parts at most (each a multiple of 64 inputs) */
enum { GA_PROJ, GA_IQ, GA_O, GA_OA, GA_AO, GA_RL, GA_ACT, GA_Y, GA_EKV, NGATH };

/* per-token buffers ([DS_MAXT][size] each; a token's view offsets them by t * size) */
#define TOKF(X) X(xs) X(xx) X(xn) X(qa) X(qr) X(kvr) X(ckv) X(cgt) X(kb) X(iw) X(q) X(iq) X(o) X(oa) X(ao) X(rl) \
                X(act) X(y) X(ekv) X(erow) X(mixp) X(stE) X(est) X(dxn) X(dqr) X(doq) X(doa) X(dact) X(der) X(sc)
#define TOKQ(X) X(xnq) X(qrq) X(oq) X(oaq) X(actq) X(erq) X(cand)
typedef struct {
#define DECLF(f) float *f;
#define DECLQ(f) int8_t *f;
    TOKF(DECLF)
    TOKQ(DECLQ)
    int *sel;                            /* [DS_MAXT][topk]: selected compressed rows, ascending */
    int *nsel;                           /* [DS_MAXT] */
    float *apart;                        /* attention partials [heads][DS_MAXT][maxck][D + 2] */
    float **win;                         /* [L] -> [cap][D]: window K (= V) rows, slot p % cap */
    float **comp, **ik;                  /* [L] (kv sources) -> [ctx / ratio + 1][D], [..][ID] */
    float **cring;                       /* [L] (ratio-2 sources) -> [cap][2][D]: compressor kv, score inputs, slot p % cap */
} GBuf;
typedef struct {
#define DECLS(f) size_t f;
    TOKF(DECLS) TOKQ(DECLS)
} TokStride;

struct DsState {
    int ctx, pos, slack, cap, maxck;
    int *toks;                           /* token at every position (engram history) */
    GBuf gb[DS_MAXG];
    TokStride ts;
    float *logits;
    uint64_t step;
    DsFlag *sy[DS_MAXG];                 /* per group, on its node: gather flags [NGATH], arrivals [NGATH] */
};

static GBuf tview(const DsState *s, int g, int t)
{
    GBuf v = s->gb[g];
#define OFFT(f) v.f += (size_t)t * s->ts.f;
    TOKF(OFFT) TOKQ(OFFT)
    return v;
}

int ds_state_pos(const DsState *s) { return s->pos; }
int ds_state_ctx(const DsState *s) { return s->ctx; }
void ds_state_set_pos(DsState *s, int pos) { s->pos = pos; }
void ds_state_reset(DsState *s) { s->pos = 0; }

typedef struct { char *p; size_t used, cap; } Arena;
static void *bump(Arena *a, size_t n)
{
    n = (n + 63) / 64 * 64;
    if (a->used + n > a->cap) return NULL;
    void *r = a->p + a->used;
    a->used += n;
    return r;
}

DsState *ds_state_new(const DsModel *m, int ctx) { return ds_state_new_slack(m, ctx, 0); }

DsState *ds_state_new_slack(const DsModel *m, int ctx, int swa_slack)
{
    DsState *s = NULL;
    if (posix_memalign((void **)&s, 64, sizeof *s)) return NULL;   /* 64-byte aligned members */
    memset(s, 0, sizeof *s);
    const int L = m->L, E = m->E, D = m->D, HD = m->H * m->D, nch = E / CH, nfc = DS_HC * nch;
    s->ctx = ctx;
    s->slack = swa_slack;
    s->cap = m->swa + (swa_slack > DS_MAXT ? swa_slack : DS_MAXT);
    if (s->cap > ctx + DS_MAXT) s->cap = ctx + DS_MAXT;
    s->maxck = (m->swa + m->topk + AKMIN - 1) / AKMIN + 1;
    s->toks = (int *)calloc((size_t)ctx + DS_MAXT, sizeof(int));
    s->logits = (float *)ds_alloc_node(sizeof(float) * (size_t)m->nv, -1);
    TokStride *ts = &s->ts;
    ts->xs = (size_t)DS_HC * E; ts->xx = ts->xn = ts->ao = ts->y = E;
    ts->qa = ts->qr = m->QL; ts->kvr = ts->ckv = ts->cgt = ts->kb = D; ts->iw = 64;
    ts->q = ts->o = HD; ts->iq = (size_t)m->IH * m->ID; ts->oa = (size_t)m->G * m->OL; ts->rl = (size_t)m->NE * RKC;
    ts->act = (size_t)(m->K + 1) * m->F; ts->ekv = (size_t)(DS_HC + 1) * E; ts->erow = (size_t)(m->ecols ? m->ecols : 1) * (m->pd ? m->pd : CH);
    ts->mixp = (size_t)nfc * MIXS; ts->stE = nch; ts->est = (size_t)3 * nfc;
    ts->dxn = nch; ts->dqr = m->QL / CH; ts->doq = HD / CH; ts->doa = ts->oa / CH + 1; ts->dact = ts->act / CH; ts->der = ts->erow / CH;
    ts->sc = (size_t)ctx + DS_MAXT;
    ts->xnq = E; ts->qrq = m->QL; ts->oq = HD; ts->oaq = ts->oa; ts->actq = ts->act; ts->erq = ts->erow; ts->cand = (size_t)ctx + DS_MAXT;
    size_t per_tok = 0;
#define SUMF(f) per_tok += ((ts->f * sizeof(float) + 63) / 64 * 64);
#define SUMQ(f) per_tok += ((ts->f + 63) / 64 * 64);
    TOKF(SUMF) TOKQ(SUMQ)
    int nhg = 0;
    for (int g = 0; g < ds_g.ng; g++) if (m->h1[g] - m->h0[g] > nhg) nhg = m->h1[g] - m->h0[g];
    const size_t napart = (size_t)nhg * DS_MAXT * s->maxck * (D + 2);
    for (int g = 0; g < ds_g.ng; g++) {
        GBuf *b = &s->gb[g];
        size_t kvb = 0;
        for (int il = 0; il < L; il++) {
            const DsLayer *l = &m->layer[il];
            kvb += (size_t)s->cap * D * 4 + 64;
            if (l->kv_src == il) {
                const size_t nr = (size_t)ctx / l->ratio + DS_MAXT + 1;
                kvb += nr * (D + m->ID) * 4 + 128;
                if (l->ratio > 1) kvb += (size_t)s->cap * 2 * D * 4 + 64;
            }
        }
        Arena a = { NULL, 0, per_tok * DS_MAXT + 64 * 64 + napart * 4 + kvb + 4 * ((size_t)L * sizeof(float *) + 64) +
                             (size_t)DS_MAXT * (m->topk + 1) * sizeof(int) + 4096 };
        a.p = (char *)ds_alloc_node(a.cap, ds_g.node[g]);
        if (!a.p) return NULL;
        memset(a.p, 0, a.cap);
#define ALLOCF(f) b->f = (float *)bump(&a, sizeof(float) * ts->f * DS_MAXT);
#define ALLOCQ(f) b->f = (int8_t *)bump(&a, ts->f * DS_MAXT);
        TOKF(ALLOCF) TOKQ(ALLOCQ)
        s->sy[g] = (DsFlag *)bump(&a, sizeof(DsFlag) * (NGATH + 5));
        b->sel = (int *)bump(&a, sizeof(int) * (size_t)DS_MAXT * m->topk);
        b->nsel = (int *)bump(&a, sizeof(int) * DS_MAXT);
        b->apart = (float *)bump(&a, sizeof(float) * napart);
        b->win = (float **)bump(&a, (size_t)L * sizeof(float *));
        b->comp = (float **)bump(&a, (size_t)L * sizeof(float *));
        b->ik = (float **)bump(&a, (size_t)L * sizeof(float *));
        b->cring = (float **)bump(&a, (size_t)L * sizeof(float *));
        if (!b->cring) { fprintf(stderr, "ds41: state arena too small\n"); return NULL; }
        for (int il = 0; il < L; il++) {
            const DsLayer *l = &m->layer[il];
            b->win[il] = (float *)bump(&a, sizeof(float) * (size_t)s->cap * D);
            if (l->kv_src == il) {
                const size_t nr = (size_t)ctx / l->ratio + DS_MAXT + 1;
                b->comp[il] = (float *)bump(&a, sizeof(float) * nr * D);
                b->ik[il] = (float *)bump(&a, sizeof(float) * nr * m->ID);
                if (l->ratio > 1) b->cring[il] = (float *)bump(&a, sizeof(float) * s->cap * 2 * D);
            }
            if (!b->win[il] || (l->kv_src == il && !b->ik[il])) { fprintf(stderr, "ds41: state arena too small\n"); return NULL; }
        }
    }
    return s;
}

void ds_state_free(DsState *s)
{
    (void)s;   /* process lifetime */
}

/* ------------------------------------------------------------------ helpers */
float ds_dotf(const float *a, const float *b, int n)
{
#if defined(__AVX512F__)
    if (n % 64 == 0) {
        __m512 c[4] = { _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps() };
        for (int i = 0; i < n; i += 64)
            for (int k = 0; k < 4; k++) c[k] = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16 * k), _mm512_loadu_ps(b + i + 16 * k), c[k]);
        const __m512 s = _mm512_add_ps(_mm512_add_ps(c[0], c[1]), _mm512_add_ps(c[2], c[3]));
        const __m256 h = _mm256_add_ps(_mm512_castps512_ps256(s), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s), 1)));
        __m128 q = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
        q = _mm_add_ps(q, _mm_movehl_ps(q, q));
        q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 1));
        return _mm_cvtss_f32(q);
    }
#endif
    float acc = 0.0f;
    for (int i = 0; i < n; i++) acc = fmaf(a[i], b[i], acc);
    return acc;
}
#define dotf ds_dotf

static inline float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

int ds_sync_off, ds_push, ds_push_nt;

/* adjacent pairs of the last 2 * nr2 values of x rotated by pos * f (sign -1: inverse); the
 * cos / sin of the last (pos, f) kept per thread (same values, no double trig per call) */
static void rope_tail(float *x, int n, int nr2, int pos, const float *f, float sign)
{
    static __thread const float *mf;
    static __thread int mpos = -1, mn;
    static __thread float mc[512], ms[512];   /* nr2 <= D / 2 <= 512 */
    if (f != mf || pos != mpos || nr2 > mn) {
        for (int i = 0; i < nr2; i++) {
            const double ang = (double)pos * f[i];
            mc[i] = (float)cos(ang);
            ms[i] = (float)sin(ang);
        }
        mf = f;
        mpos = pos;
        mn = nr2;
    }
    float *t = x + n - 2 * nr2;
    for (int i = 0; i < nr2; i++) {
        const float c = mc[i], sn = sign * ms[i];
        const float a = t[2 * i], b = t[2 * i + 1];
        t[2 * i] = a * c - b * sn;
        t[2 * i + 1] = a * sn + b * c;
    }
}

/* y = x / rms(x) * w over n values (n % 64 == 0) */
static void rmsnorm(float *y, const float *x, const float *w, int n, float eps)
{
    const float iv = 1.0f / sqrtf(dotf(x, x, n) / (float)n + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * iv * w[i];
}

/* pre / post / comb of a hyper-connection mix from the chunk partials (every thread, same order) */
static void hc_coef(const DsModel *m, const float *mixp, int nfc, const float *scale, const float *base,
                    float *pre, float *post, float *comb)
{
    float mx[DS_MIX], ss = 0.0f;
    for (int k = 0; k < DS_MIX; k++) mx[k] = 0.0f;
    for (int c = 0; c < nfc; c++) {
        ss += mixp[(size_t)c * MIXS + MIXSS];
        for (int k = 0; k < DS_MIX; k++) mx[k] += mixp[(size_t)c * MIXS + MIXO(k)];
    }
    const float rs = 1.0f / sqrtf(ss / (float)(nfc * CH) + m->eps), e = m->hc_eps;
    for (int j = 0; j < DS_HC; j++) {
        pre[j] = sigm(mx[j] * rs * scale[0] + base[j]) + e;
        post[j] = 2.0f * sigm(mx[DS_HC + j] * rs * scale[1] + base[DS_HC + j]);
    }
    float c[DS_HC][DS_HC];
    for (int j = 0; j < DS_HC; j++) {
        float mmax = -INFINITY, sum = 0.0f;
        for (int k = 0; k < DS_HC; k++) {
            c[j][k] = mx[2 * DS_HC + j * DS_HC + k] * rs * scale[2] + base[2 * DS_HC + j * DS_HC + k];
            mmax = fmaxf(mmax, c[j][k]);
        }
        for (int k = 0; k < DS_HC; k++) { c[j][k] = expf(c[j][k] - mmax); sum += c[j][k]; }
        for (int k = 0; k < DS_HC; k++) c[j][k] = c[j][k] / sum + e;
    }
    for (int it = 0; it < m->iters; it++) {
        if (it > 0)
            for (int j = 0; j < DS_HC; j++) {
                float r = 0.0f;
                for (int k = 0; k < DS_HC; k++) r += c[j][k];
                for (int k = 0; k < DS_HC; k++) c[j][k] /= r + e;
            }
        for (int k = 0; k < DS_HC; k++) {
            float cs = 0.0f;
            for (int j = 0; j < DS_HC; j++) cs += c[j][k];
            for (int j = 0; j < DS_HC; j++) c[j][k] /= cs + e;
        }
    }
    for (int j = 0; j < DS_HC; j++)
        for (int k = 0; k < DS_HC; k++) comb[j * DS_HC + k] = c[j][k];
}

/* chunk c of the flattened hc stream: mix partials k0..k1 (chunk-major fn rows . x), with k0 == 0 also |x|^2 */
static void mix_rows(const float *fn, const float *xs, int c, int k0, int k1, float *mixp)
{
    const float *x = xs + (size_t)c * CH;
    for (int k = k0; k < k1; k++) mixp[(size_t)c * MIXS + MIXO(k)] = dotf(fn + ((size_t)c * DS_MIX + k) * CH, x, CH);
    if (k0 == 0) mixp[(size_t)c * MIXS + MIXSS] = dotf(x, x, CH);
}
static void mix_part(const float *fn, const float *xs, int c, float *mixp)
{
    mix_rows(fn, xs, c, 0, DS_MIX, mixp);
}

/* the mix partials of every (token, copy-chunk, row half) item, spread over all threads of
 * all groups and pushed to every group's replicas */
static void mix_items(const DsModel *m, const float *fn, GBuf *bt, int T, int nfc, int tid,
                      const ptrdiff_t *rp_mixp, int g)
{
    (void)m;
    const int nt = omp_get_num_threads(), n = T * nfc * MIX_SPLIT;
    /* item x to thread x * nt / n: spread over the groups */
    for (int x = (int)(((long)tid * n + nt - 1) / nt); x < n && (long)x * nt / n == tid; x++) {
        const int t = x / (nfc * MIX_SPLIT), c = x / MIX_SPLIT % nfc, s = x % MIX_SPLIT;
        const int k0 = DS_MIX * s / MIX_SPLIT, k1 = DS_MIX * (s + 1) / MIX_SPLIT;
        mix_rows(fn, bt[t].xs, c, k0, k1, bt[t].mixp);
        push_rows(rp_mixp, g, bt[t].mixp + (size_t)c * MIXS + MIXO(k0), sizeof(float) * (size_t)(k1 - k0 + (s == 0)));
    }
}

/* hc_post of chunk [i0, i0 + CH) of every copy: xs_k = post_k * out + sum_j comb_jk xs_j */
static void hc_post_chunk(float *xs, const float *out, int E, int i0, const float *post, const float *comb)
{
    for (int i = 0; i < CH; i++) {
        float rr[DS_HC], nv[DS_HC];
        for (int h = 0; h < DS_HC; h++) rr[h] = xs[(size_t)h * E + i0 + i];
        for (int k = 0; k < DS_HC; k++) {
            float a = post[k] * out[i];
            for (int j = 0; j < DS_HC; j++) a += comb[j * DS_HC + k] * rr[j];
            nv[k] = a;
        }
        for (int h = 0; h < DS_HC; h++) xs[(size_t)h * E + i0 + i] = nv[h];
    }
}

/* chunk c of the copies collapsed with pre (NULL: copy 0) into xx, and its |xx|^2 partial; with wn
 * (norm folding) also xn = xx * wn and its int8 copy, the 1/rms going onto the GEMV outputs */
static void collapse_chunk(GBuf *v, int E, int c, const float *pre, const float *wn, int q8)
{
    const int i0 = c * CH;
    float *xx = v->xx + i0;
    const float *xs = v->xs;
    if (!pre) memcpy(xx, xs + i0, sizeof(float) * CH);
    else for (int i = 0; i < CH; i++) {
        float a = 0.0f;
        for (int h = 0; h < DS_HC; h++) a += pre[h] * xs[(size_t)h * E + i0 + i];
        xx[i] = a;
    }
    v->stE[c] = dotf(xx, xx, CH);
    if (wn) {
        for (int i = 0; i < CH; i++) v->xn[i0 + i] = xx[i] * wn[i0 + i];
        if (q8) ds_quant_x(v->xnq + i0, v->dxn + c, v->xn + i0, CH);
    }
}

/* the k best (score desc, index asc) of sc[0..n) into out, ascending index */
static int cmp_int(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }
static inline int better(const float *sc, int a, int b) { return sc[a] > sc[b] || (sc[a] == sc[b] && a < b); }
static int topk_sel(const float *sc, int n, int k, int *out)
{
    if (k >= n) {
        for (int i = 0; i < n; i++) out[i] = i;
        return n;
    }
    /* min-heap of the k best so far, root = worst */
    int nh = 0;
    for (int i = 0; i < n; i++) {
        if (nh < k) {
            int j = nh++;
            out[j] = i;
            while (j > 0 && better(sc, out[(j - 1) / 2], out[j])) { const int p = (j - 1) / 2, x = out[p]; out[p] = out[j]; out[j] = x; j = p; }
        } else if (better(sc, i, out[0])) {
            out[0] = i;
            int j = 0;
            for (;;) {
                const int l = 2 * j + 1, r = l + 1;
                int w = j;
                if (l < k && better(sc, out[w], out[l])) w = l;
                if (r < k && better(sc, out[w], out[r])) w = r;
                if (w == j) break;
                const int x = out[w]; out[w] = out[j]; out[j] = x; j = w;
            }
        }
    }
    qsort(out, (size_t)k, sizeof(int), cmp_int);
    return k;
}

/* engram hash rows of token position p (module e) */
static void engram_ids(const DsModel *m, const int *toks, int p, int e, uint32_t *ids)
{
    uint64_t tk[DS_MAXNG];
    int blocked = 0;
    for (int s = 0; s < m->ngram; s++) {
        int c = -1;
        if (p - s >= 0) {
            const int t = toks[p - s];
            c = t >= 0 && t < m->ntmap ? m->tmap[t] : -1;
        }
        blocked = blocked || c < 0;
        tk[s] = (uint64_t)(blocked ? m->pad : c);
    }
    const uint64_t *mu = m->emult + (size_t)e * m->ngram;
    uint64_t rolling = tk[0] * mu[0];
    for (int o = 1; o < m->ngram; o++) {
        rolling ^= tk[o] * mu[o];
        for (int h = 0; h < m->nhg; h++) {
            const int col = (o - 1) * m->nhg + h, ci = e * m->ecols + col;
            ids[col] = (uint32_t)(rolling % m->eprime[ci]) + m->eoff[ci];
        }
    }
}

/* int8 activations: q8_tr for the trunk (attention, shared expert, engram, lm_head), q8_ex for the
 * routed experts; q8_mode when either needs the quantized FFN / attention input */
static int q8_mode = -1, q8_tr, q8_ex, nfold, qpriv, iq_cost, mixdef, ak = AK, item_cut, dyn_tail, arrive_bar;

/* time per weight byte of a type's int8 GEMV relative to Q8_0 = 100 (GNR, one SNC domain streaming:
 * benchmarks/roofs.sh) */
static int tcost(int t)
{
    switch (t) {
    case DS_Q8_0: case DS_Q6_K: case DS_F32: case DS_BF16: return 100;
    case DS_Q5_K: return 106;
    case DS_IQ1_S: return 153;
    case DS_IQ1_SR: return 147;
    case DS_IQ2_XXS: return 139;
    case DS_IQ2_XXSR: return 121;
    case DS_IQ2_XS: return 119;
    case DS_IQ2_S: return 124;
    default: return 130;
    }
}
#define DS_QLMAX 2048
enum { TQ_PROJ = 2, TQ_QB = 4, TQ_WOA = 8, TQ_WOB = 16, TQ_SH = 32, TQ_HEAD = 64, TQ_ENG = 128, TQ_ALL = 254 };

/* INK-style per-phase profiler */
#define TICK(ph) do { if (ds_prof_on) { const double t_ = ds_now(); ds_prof_work[tid][ph] += t_ - tp_; tp_ = t_; } } while (0)
#define SYNC(ph) do { if (ds_prof_on) { const double t_ = ds_now(); ds_prof_work[tid][ph] += t_ - tp_; gsync(&me); \
                      tp_ = ds_now(); ds_prof_wait[tid][ph] += tp_ - t_; TREV(ph, 0, t_, tp_); } else gsync(&me); } while (0)
/* DS_TRACE=step (with DS_PROF): every sync of that forward step, per thread: phase, layer, arrival,
 * release (seconds from the step start), dumped to DS_TRACE_FILE (ds41_trace.bin) */
#define TRMAX 4096
typedef struct { double ta, tr; short ph, il, kind, pad; } TrEv;
static TrEv tr_ev[DS_PROF_MAXT][TRMAX];
static int tr_n[DS_PROF_MAXT], ds_trace_step = -2;
#define TREV(ph, kind_, a_, r_) do { if (trc && tr_n[tid] >= 0 && tr_n[tid] < TRMAX) \
        tr_ev[tid][tr_n[tid]++] = (TrEv){ (a_) - tr0, (r_) - tr0, (short)(ph), (short)trl, (short)(kind_), 0 }; } while (0)
#define OFF(field) offsetof(GBuf, field)
/* arm the wait-time prefetch with this thread's rows of jobs pj[0..n) */
#define PFJ(pj, n) do { ds_pf_reset(); if (ds_pfw) ds_run_jobs(pj, n, 0, &me); } while (0)
/* a gather straight after this thread's writes (no barrier before) of nb_ buffers */
#define GATHERV(ph, k, nb_, bo, l, h, nsg_, st) do { if (ds_prof_on) { const double t_ = ds_now(); ds_prof_work[tid][ph] += t_ - tp_; tp_ = t_; } \
                      const double t_ = ds_prof_on ? ds_now() : 0; narr++; \
                      if (ds_push) arrive_wait(s, k, seq++, (uint64_t)narr * me.n, &me); \
                      else gather_a(s, k, nb_, bo, l, h, nsg_, st, seq++, (uint64_t)narr * me.n, &me); \
                      if (ds_prof_on) { tp_ = ds_now(); ds_prof_wait[tid][ph] += tp_ - t_; TREV(ph, 1, t_, tp_); } } while (0)

/* push mode: the producers already wrote every group's replica; arrive, the last arrival of the
 * group publishes its flag, then wait for all groups' flags (own: the group's writes are done) */
/* with DS_ARRIVE_BAR, floats [lo, hi) of base[t] that rank 0 pushes after the group barrier and
 * before publishing (pub_set before the gather; small fields written by many threads) */
static __thread struct { const ptrdiff_t *rp; float *base[DS_MAXT]; int T, lo, hi; } pub;
static void pub_set(const ptrdiff_t *rp, float *const *base, int T, int lo, int hi)
{
    pub.rp = rp;
    for (int t = 0; t < T; t++) pub.base[t] = base[t];
    pub.T = T; pub.lo = lo; pub.hi = hi;
}
static void arrive_wait(DsState *s, int k, uint64_t seq, uint64_t target, const Me *me)
{
    const int G = ds_g.ng, g = me->g;
    ds_gq_epoch++;
    if (ds_sync_off) return;
    if (G == 1) { gsync(me); pub.rp = NULL; return; }
    if (ds_push_nt) _mm_sfence();
    if (arrive_bar) {
        /* DS_ARRIVE_BAR: the group barrier is the arrival (no contended counter), rank 0 publishes */
        gsync(me);
        if (me->r == 0) {
            if (pub.rp)
                for (int t = 0; t < pub.T; t++) push_rows(pub.rp, g, pub.base[t] + pub.lo, sizeof(float) * (size_t)(pub.hi - pub.lo));
            __atomic_store_n(&s->sy[g][k].v, seq, __ATOMIC_RELEASE);
        }
        pub.rp = NULL;
    } else if (__atomic_add_fetch(&s->sy[g][NGATH].v, 1, __ATOMIC_ACQ_REL) == target)
        __atomic_store_n(&s->sy[g][k].v, seq, __ATOMIC_RELEASE);
    for (int h = 0; h < G; h++)
        while ((int64_t)(__atomic_load_n(&s->sy[h][k].v, __ATOMIC_ACQUIRE) - seq) < 0) ds_spin();
}

/* byte offsets of a GBuf field's replicas (relative to group 0's) for push_rows */
static void reps(ptrdiff_t *rp, const DsState *s, size_t bo)
{
    for (int h = 0; h < ds_g.ng; h++)
        rp[h] = *(char *const *)((const char *)&s->gb[h] + bo) - *(char *const *)((const char *)&s->gb[0] + bo);
}

/* after a group barrier: floats [lo, hi) of base[t] to the other replicas, whole cache lines split
 * over the group's threads (per-item pushes of a few floats false-share lines across sockets) */
static void group_push(const Me *me, const ptrdiff_t *rp, int g, float *const *base, int T, int lo, int hi)
{
    for (int t = 0; t < T; t++) {
        const uintptr_t a = (uintptr_t)(base[t] + lo), e = (uintptr_t)(base[t] + hi), l0 = a & ~(uintptr_t)63;
        const long nl = (long)((e - l0 + 63) / 64), c0 = nl * me->r / me->n, c1 = nl * (me->r + 1) / me->n;
        if (c0 >= c1) continue;
        uintptr_t p = l0 + 64 * (uintptr_t)c0, z = l0 + 64 * (uintptr_t)c1;
        if (p < a) p = a;
        if (z > e) z = e;
        push_rows(rp, g, (const void *)p, z - p);
    }
}

static void gather_a(DsState *s, int k, int ns, const size_t *boff, const int *const *lo, const int *const *hi,
                     const int *nseg, const int *stride, uint64_t seq, uint64_t target, const Me *me)
{
    float *buf[8][DS_MAXG];
    DsGSeg sg[8];
    for (int i = 0; i < ns; i++) {
        for (int h = 0; h < ds_g.ng; h++) buf[i][h] = *(float *const *)((const char *)&s->gb[h] + boff[i]);
        sg[i] = (DsGSeg){ buf[i], lo[i], hi[i], nseg[i], stride[i] };
    }
    ds_gather_v(s->sy, k, NGATH, target, sg, ns, seq, me);
}

void ds_run_jobs(const Job *j, int n, int T, const Me *me)
{
    const int g = me->g;
    size_t total = 0;
    for (int i = 0; i < n; i++) total += (size_t)ds_mat_rows(j[i].w, g) * j[i].w->rb;
    const size_t lo = total * (size_t)me->r / (size_t)me->n, hi = total * (size_t)(me->r + 1) / (size_t)me->n;
    size_t base = 0;
    for (int i = 0; i < n; i++) {
        const DsMat *w = j[i].w;
        const int nr = ds_mat_rows(w, g);
        const size_t sz = (size_t)nr * w->rb;
        if (base + sz > lo && base < hi) {
            const long r0 = lo <= base ? 0 : (long)((lo - base + w->rb - 1) / w->rb);
            long r1 = hi >= base + sz ? nr : (long)((hi - base + w->rb - 1) / w->rb);
            if (r1 > nr) r1 = nr;
            if (T == 0) {   /* arm the wait-time prefetch of these rows instead */
                if (r0 < r1) ds_pf_add(w->gp[g] + ((size_t)j[i].e * nr + r0) * w->rb, (size_t)(r1 - r0) * w->rb);
                base += sz;
                continue;
            }
            const unsigned char *W = w->gp[g] + (size_t)j[i].e * nr * w->rb;
            float *y[DS_MAXT];
            for (int t = 0; t < T; t++) y[t] = j[i].Y[t] + w->lo[g];
            if (r0 < r1) {
                if (j[i].XQ) ds_rows_q8_P(w->type, y, j[i].XQ, j[i].XD, T, W, w->in, (int)r0, (int)r1);
                else ds_rows_P(w->type, y, j[i].X, T, W, w->in, (int)r0, (int)r1);
                if (j[i].sc)
                    for (int t = 0; t < T; t++)
                        if (j[i].sc[t] != 1.0f) for (long r = r0; r < r1; r++) y[t][r] *= j[i].sc[t];
                for (int t = 0; t < T; t++) push_rows(j[i].rep, g, y[t] + r0, sizeof(float) * (size_t)(r1 - r0));
            }
        }
        base += sz;
    }
}


void ds_gather_v(DsFlag *const *sy, int k, int ka, uint64_t target, const DsGSeg *sg, int ns, uint64_t seq, const Me *me)
{
    static int bar = -1;
    if (bar < 0) bar = getenv("DS_GATHER_BAR") ? atoi(getenv("DS_GATHER_BAR")) : 0;
    ds_gq_epoch++;
    const int G = ds_g.ng, g = me->g;
    if (ds_sync_off) return;
    if (G == 1) { gsync(me); return; }
    if (bar) {
        /* DS_GATHER_BAR=1: the group barrier says the slice is complete, rank 0 publishes it;
         * 2: rank 0 also waits for the other groups' flags, so one thread per group spins on them */
        gsync(me);
        if (me->r == 0) {
            __atomic_store_n(&sy[g][k].v, seq, __ATOMIC_RELEASE);
            if (bar == 2)
                for (int h = 0; h < G; h++)
                    while ((int64_t)(__atomic_load_n(&sy[h][k].v, __ATOMIC_ACQUIRE) - seq) < 0) ds_spin();
        }
        if (bar == 2) gsync(me);
    } else if (__atomic_add_fetch(&sy[g][ka].v, 1, __ATOMIC_ACQ_REL) == target)
        __atomic_store_n(&sy[g][k].v, seq, __ATOMIC_RELEASE);
    long tot = 0;
    for (int i = 0; i < ns; i++)
        for (int h = 0; h < G; h++) if (h != g) tot += (long)(sg[i].hi[h] - sg[i].lo[h]) * sg[i].nseg;
    const long a = tot * me->r / me->n, bnd = tot * (me->r + 1) / me->n;
    long base = 0;
    for (int i = 0; i < ns && base < bnd; i++)
        for (int h = 0; h < G && base < bnd; h++) {
            if (h == g) continue;
            const DsGSeg *sv = &sg[i];
            const long n = (long)(sv->hi[h] - sv->lo[h]) * sv->nseg;
            if (base + n > a && n > 0) {
                while ((int64_t)(__atomic_load_n(&sy[h][k].v, __ATOMIC_ACQUIRE) - seq) < 0) ds_spin();
                const float *src = sv->buf[h];
                float *d = sv->buf[g];
                const long x0 = a > base ? a - base : 0, x1 = bnd < base + n ? bnd - base : n;
                const int len = sv->hi[h] - sv->lo[h];
                for (long x = x0; x < x1;) {
                    const long j = x / len, o = x % len, c = (len - o) < (x1 - x) ? (len - o) : (x1 - x);
                    const size_t at = (size_t)j * sv->stride + sv->lo[h] + o;
                    memcpy(d + at, src + at, sizeof(float) * (size_t)c);
                    x += c;
                }
            }
            base += n;
        }
    gsync(me);
}

/* SwiGLU of pair rows [2 f0, 2 f1) (local) of expert e for T tokens: A[t][lo + f] (pairs interleaved);
 * the projections times sc[t] (the folded 1/rms) before the activation */
static void pair_act(const DsMat *w, int e, int g, int f0, int f1, int T, const float *const *X, const int8_t *const *XQ,
                     const float *const *XD, float *const *A, const float *sc, float c, const ptrdiff_t *rp)
{
    float buf[DS_MAXT][64];
    const int nr = ds_mat_rows(w, g);
    ds_pf_run = w->gp[g] + ((size_t)e * nr + 2 * (size_t)f1) * w->rb;
    for (int fa = f0; fa < f1; fa += 32) {
        const int fb = fa + 32 < f1 ? fa + 32 : f1;
        const unsigned char *W = w->gp[g] + ((size_t)e * nr + 2 * (size_t)fa) * w->rb;
        float *Y[DS_MAXT];
        for (int t = 0; t < T; t++) Y[t] = buf[t];
        if (XQ) ds_rows_q8_P(w->type, Y, XQ, XD, T, W, w->in, 0, 2 * (fb - fa));
        else ds_rows_P(w->type, Y, X, T, W, w->in, 0, 2 * (fb - fa));
        for (int t = 0; t < T; t++)
            if (sc[t] != 1.0f)
                for (int f = 0; f < 2 * (fb - fa); f++) buf[t][f] *= sc[t];
        for (int t = 0; t < T; t++)
            for (int f = fa; f < fb; f++) {
                const float gt = fminf(buf[t][2 * (f - fa)], c), u = fminf(fmaxf(buf[t][2 * (f - fa) + 1], -c), c);
                A[t][w->lo[g] + f] = gt / (1.0f + expf(-gt)) * u;
            }
        for (int t = 0; t < T; t++) push_rows(rp, g, A[t] + w->lo[g] + fa, sizeof(float) * (size_t)(fb - fa));
    }
    ds_pf_run = NULL;
}

/* ------------------------------------------------------------------ forward */
/* blk: DSpark draft block at positions pos.. (not committed): queries see the last committed
 * window rows (positions < pos) and every block row, which stay out of the ring */
static int fwd(const DsModel *m, DsState *s, const int *tok, int T, float *const *lrow, float *taps, int blk)
{
    const int E = m->E, H = m->H, D = m->D, QL = m->QL, F = m->F, K = m->K, NR2 = m->NR / 2, ID = m->ID, IH = m->IH;
    const int HD = H * D, nch = E / CH, nfc = DS_HC * nch, G = ds_g.ng, pos = s->pos, HDG = H / m->G * D;
    /* DS_RKC: router row parts (power of 2 up to RKC): 64 rows a group leave 1 or 2 whole rows per thread;
     * 8 parts: -0.06 ms/tok on GNR, but the reassociated logits flip near-tie routes (int8 KL vs the
     * spec 0.089 -> 0.121 on the 29-token prompt), so 1 by default (bit-identical to the row kernel) */
    int rkc = getenv("DS_RKC") ? atoi(getenv("DS_RKC")) : 1;
    if (rkc < 1 || rkc > RKC) rkc = RKC;
    while (rkc > 1 && E % (64 * rkc)) rkc /= 2;
    if (T < 1 || T > DS_MAXT || pos + T > s->ctx) return -1;
    for (int t = 0; t < T; t++) if (tok[t] < 0 || tok[t] >= m->nv) return -1;
    if (q8_mode < 0) {
        const int all = !(getenv("DS_Q8") && atoi(getenv("DS_Q8")) == 0);
        /* DS_TRUNK_Q8: 0 off, 1 all (default), or a mask of TQ_* parts */
        q8_tr = all ? (getenv("DS_TRUNK_Q8") ? atoi(getenv("DS_TRUNK_Q8")) : 1) : 0;
        if (q8_tr == 1) q8_tr = TQ_ALL;
        q8_ex = all && !(getenv("DS_EXPERT_Q8") && atoi(getenv("DS_EXPERT_Q8")) == 0);
        q8_mode = q8_tr || q8_ex;
        ds_sync_off = getenv("DS_SYNC_OFF") && atoi(getenv("DS_SYNC_OFF")) > 0;
        /* DS_NORM_FOLD=0: separate norm passes (one barrier more each) instead of 1/rms on the outputs */
        nfold = !(getenv("DS_NORM_FOLD") && atoi(getenv("DS_NORM_FOLD")) == 0);
        /* DS_QR_PRIV=0: q_a normed once per token, a barrier before q_b */
        qpriv = m->QL <= DS_QLMAX && !(getenv("DS_QR_PRIV") && atoi(getenv("DS_QR_PRIV")) == 0);
        /* DS_IQ_COST: extra time per byte of the scattered routed rows over the shared expert's
         * contiguous ones, in percent, on top of the per-type tcost */
        ds_push = !(getenv("DS_PUSH") && atoi(getenv("DS_PUSH")) == 0);
        /* DS_MIXDEF=0: hyper-connection mix partials by the chunk owners of each group (every group
         * reads all of fn) instead of spread over all threads during the next GEMV phase */
        mixdef = ds_push && !(getenv("DS_MIXDEF") && atoi(getenv("DS_MIXDEF")) == 0);
        if (getenv("DS_AK")) ak = atoi(getenv("DS_AK"));
        ak = ak < AKMIN ? AKMIN : ak > AK ? AK : ak;
        iq_cost = getenv("DS_IQ_COST") ? atoi(getenv("DS_IQ_COST")) : 150;   /* GNR sweep 100..175 */
        /* DS_ITEM_CUT=0: gate/up items whole, owned by the thread their cost starts in */
        item_cut = !(getenv("DS_ITEM_CUT") && atoi(getenv("DS_ITEM_CUT")) == 0);
        /* DS_DYN_TAIL: percent of the gate/up cost at the end claimed dynamically within the group
         * (same results; 100 = all, slower: one contended counter) */
        dyn_tail = getenv("DS_DYN_TAIL") ? atoi(getenv("DS_DYN_TAIL")) : 20;   /* GNR sweep 0..35 */
        dyn_tail = dyn_tail < 0 ? 0 : dyn_tail > 100 ? 100 : dyn_tail;
        /* DS_PFW: KB of the next weight phase each thread prefetches into L2 while it waits (0 off) */
        ds_pfw = (size_t)(getenv("DS_PFW") ? atoi(getenv("DS_PFW")) : 512) << 10;
        arrive_bar = !(getenv("DS_ARRIVE_BAR") && atoi(getenv("DS_ARRIVE_BAR")) == 0);
        ds_trace_step = getenv("DS_TRACE") ? atoi(getenv("DS_TRACE")) : -2;
        /* DS_PUSH_NT=1: pushed rows to the other groups' replicas by streaming stores */
        ds_push_nt = getenv("DS_PUSH_NT") && atoi(getenv("DS_PUSH_NT")) > 0;
    }
    for (int t = 0; t < T; t++) s->toks[pos + t] = tok[t];
    int tapi[DS_MAXL];
    for (int il = 0; il < m->L; il++) tapi[il] = -1;
    for (int i = 0; taps && i < m->ntarget; i++) if (m->target[i] >= 0 && m->target[i] < m->L) tapi[m->target[i]] = i;
    /* slices of the row-split matrices, by group */
    const DsLayer *l0 = &m->layer[0];
    int alo[DS_MAXG], ahi[DS_MAXG], dlo[DS_MAXG], dhi[DS_MAXG], qlo[DS_MAXG], qhi[DS_MAXG], olo[DS_MAXG], ohi[DS_MAXG];
    int elo[DS_MAXG], ehi[DS_MAXG], nlo[DS_MAXG], nhi[DS_MAXG], flo[DS_MAXG], fhi[DS_MAXG], ilo[DS_MAXG], ihi[DS_MAXG];
    int iqlo[DS_MAXG], iqhi[DS_MAXG], klo[DS_MAXG], khi[DS_MAXG];
    for (int g = 0; g < G; g++) {
        alo[g] = l0->wq_a.lo[g]; ahi[g] = l0->wq_a.hi[g];
        dlo[g] = l0->wkv.lo[g]; dhi[g] = l0->wkv.hi[g];
        qlo[g] = m->h0[g] * D; qhi[g] = m->h1[g] * D;
        olo[g] = l0->wo_a[0].lo[g]; ohi[g] = l0->wo_a[0].hi[g];
        elo[g] = l0->wo_b.lo[g]; ehi[g] = l0->wo_b.hi[g];
        nlo[g] = l0->router.lo[g]; nhi[g] = l0->router.hi[g];
        flo[g] = l0->gate_up.lo[g]; fhi[g] = l0->gate_up.hi[g];
        ilo[g] = m->IH * g / G; ihi[g] = m->IH * (g + 1) / G;
        iqlo[g] = 0; iqhi[g] = 0; klo[g] = 0; khi[g] = 0;
    }
    for (int il = 0; il < m->L; il++) {
        const DsLayer *l = &m->layer[il];
        if (l->topk_src == il)
            for (int g = 0; g < G; g++) { iqlo[g] = l->iwq.lo[g]; iqhi[g] = l->iwq.hi[g]; ilo[g] = l->iproj.lo[g]; ihi[g] = l->iproj.hi[g]; }
        if (l->engram >= 0)
            for (int g = 0; g < G; g++) { klo[g] = l->ekv.lo[g]; khi[g] = l->ekv.hi[g]; }
    }
    const uint64_t seq0 = ++s->step * 4096;
    for (int g = 0; g < G; g++)
        for (int k = NGATH; k < NGATH + 5; k++) s->sy[g][k].v = 0;
    const double tr0 = ds_now();
    ptrdiff_t rp_qa[DS_MAXG], rp_kvr[DS_MAXG], rp_ckv[DS_MAXG], rp_cgt[DS_MAXG], rp_iw[DS_MAXG], rp_iq[DS_MAXG], rp_o[DS_MAXG];
    ptrdiff_t rp_oq[DS_MAXG], rp_doq[DS_MAXG], rp_oa[DS_MAXG], rp_ao[DS_MAXG], rp_rl[DS_MAXG], rp_act[DS_MAXG], rp_y[DS_MAXG], rp_ekv[DS_MAXG];
    reps(rp_qa, s, OFF(qa)); reps(rp_kvr, s, OFF(kvr)); reps(rp_ckv, s, OFF(ckv)); reps(rp_cgt, s, OFF(cgt)); reps(rp_iw, s, OFF(iw));
    reps(rp_iq, s, OFF(iq)); reps(rp_o, s, OFF(o)); reps(rp_oq, s, OFF(oq)); reps(rp_doq, s, OFF(doq)); reps(rp_oa, s, OFF(oa));
    reps(rp_ao, s, OFF(ao)); reps(rp_rl, s, OFF(rl)); reps(rp_act, s, OFF(act)); reps(rp_y, s, OFF(y)); reps(rp_ekv, s, OFF(ekv));
    ptrdiff_t rp_mixp[DS_MAXG];
    reps(rp_mixp, s, OFF(mixp));

#pragma omp parallel
    {
        const int tid = ds_tid();
        const Me me = { ds_g.grp[tid], ds_g.rank[tid], ds_g.nth[ds_g.grp[tid]] };
        const int g = me.g;
        int narr = 0, xx_pre = 0;
        static __thread float qrl[DS_MAXT][DS_QLMAX] __attribute__((aligned(64))), dqrl[DS_MAXT][DS_QLMAX / CH];
        static __thread int8_t qrql[DS_MAXT][DS_QLMAX] __attribute__((aligned(64)));
        GBuf bt[DS_MAXT];
        for (int t = 0; t < T; t++) bt[t] = tview(s, g, t);
        const GBuf *b = &bt[0];              /* the token-independent buffers */
        double tp_ = ds_prof_on ? ds_now() : 0;
        const int trc = ds_prof_on && s->step == (uint64_t)ds_trace_step;
        int trl = -1;
        if (ds_prof_on && ds_trace_step >= 0 && !tr_n[tid]) { memset(tr_ev[tid], 0, sizeof tr_ev[tid]); tr_n[tid] = -1; }
        if (trc) tr_n[tid] = 0;
        uint64_t seq = seq0;
        const int nhg = m->h1[g] - m->h0[g];
        float pre_prev[DS_MAXT][DS_HC], pre_a[DS_MAXT][DS_HC], post_a[DS_MAXT][DS_HC], comb_a[DS_MAXT][DS_HC * DS_HC];
        float pre_f[DS_MAXT][DS_HC], post_f[DS_MAXT][DS_HC], comb_f[DS_MAXT][DS_HC * DS_HC];
#define P(p) DS_P(m, g, p)
        /* embedding: own chunks of the row into all hc copies; layer 0's attention mix partials */
        for (int x = 0; x < T * nch; x++)
            if (own(x, T * nch, &me)) {
                const int t = x / nch, c = x % nch;
                float *xs = bt[t].xs;
                ds_dequant(m->embd.type, m->embd.gp[0] + (size_t)tok[t] * m->embd.rb + (size_t)c * (m->embd.rb / nch), xs + c * CH, CH);
                for (int h = 1; h < DS_HC; h++) memcpy(xs + (size_t)h * E + c * CH, xs + c * CH, sizeof(float) * CH);
            }
        SYNC(DSP_EMBED);
        if (l0->engram < 0)
            for (int x = 0; x < T * nfc; x++)
                if (own(x, T * nfc, &me)) {
                    const int t = x / nfc, c = x % nfc;
                    mix_part(P(l0->hc_attn_fn), bt[t].xs, c, bt[t].mixp);
                }
        SYNC(DSP_EMBED);

        for (int il = 0; il < m->L; il++) {
            const DsLayer *l = &m->layer[il];
            const int r = l->ratio;
            const float *fr = m->freqs[r];
            trl = il;
            /* ---- engram: hashed rows, their kv projection, gated into every copy */
            if (l->engram >= 0) {
                const int pd = m->pd, nrow = m->ecols;
                const int erq = (q8_tr & TQ_ENG) && ds_have_q8(l->ekv.type);
                for (int x = 0; x < T * nrow; x++)
                    if (own(x, T * nrow, &me)) {
                        const int t = x / nrow, col = x % nrow;
                        uint32_t ids[DS_MAXEH];
                        engram_ids(m, s->toks, pos + t, l->engram, ids);
                        float *dst = bt[t].erow + (size_t)col * pd;
                        ds_dequant(m->etab.type, m->etab.gp[0] + (size_t)ids[col] * m->etab.rb, dst, pd);
                        if (erq)
                            for (int c = 0; c < pd / CH; c++)
                                ds_quant_x(bt[t].erq + (size_t)col * pd + c * CH, bt[t].der + (size_t)col * pd / CH + c, dst + c * CH, CH);
                    }
                SYNC(DSP_ENGRAM);
                {
                    const float *X[DS_MAXT], *XD[DS_MAXT];
                    const int8_t *XQ[DS_MAXT];
                    float *Y[DS_MAXT];
                    for (int t = 0; t < T; t++) { X[t] = bt[t].erow; XQ[t] = bt[t].erq; XD[t] = bt[t].der; Y[t] = bt[t].ekv; }
                    Job jb[1] = { { &l->ekv, 0, X, erq ? XQ : NULL, XD, Y, NULL, rp_ekv } };
                    ds_run_jobs(jb, 1, T, &me);
                }
                {
                    const size_t bo[1] = { OFF(ekv) };
                    const int *lo_[1] = { klo }, *hi_[1] = { khi }, ns_[1] = { T }, st_[1] = { (int)s->ts.ekv };
                    GATHERV(DSP_ENGRAM, GA_EKV, 1, bo, lo_, hi_, ns_, st_);
                }
                /* partials per (token, copy, chunk): x.key.gate, |x|^2, |key|^2 */
                const float *gw = P(l->egate);
                for (int x = 0; x < T * nfc; x++)
                    if (own(x, T * nfc, &me)) {
                        const int t = x / nfc, c = x % nfc, h = c / nch, i0 = (c % nch) * CH;
                        const float *xv = bt[t].xs + (size_t)h * E + i0, *kv = bt[t].ekv + (size_t)h * E + i0, *gv = gw + (size_t)h * E + i0;
                        float xg[CH];
                        for (int i = 0; i < CH; i++) xg[i] = xv[i] * gv[i];
                        bt[t].est[c] = dotf(xg, kv, CH);
                        bt[t].est[nfc + c] = dotf(xv, xv, CH);
                        bt[t].est[2 * nfc + c] = dotf(kv, kv, CH);
                    }
                SYNC(DSP_ENGRAM);
                for (int x = 0; x < T * nfc; x++)
                    if (own(x, T * nfc, &me)) {
                        const int t = x / nfc, c = x % nfc, h = c / nch, i0 = (c % nch) * CH;
                        const float *est = bt[t].est;
                        float a = 0, bx = 0, bk = 0;
                        for (int cc = h * nch; cc < (h + 1) * nch; cc++) { a += est[cc]; bx += est[nfc + cc]; bk += est[2 * nfc + cc]; }
                        const float dot = a / sqrtf(bx / (float)E + m->eps) / sqrtf(bk / (float)E + m->eps) / sqrtf((float)E);
                        const float gate = sigm(copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot));
                        float *xv = bt[t].xs + (size_t)h * E + i0;
                        const float *val = bt[t].ekv + (size_t)DS_HC * E + i0;
                        for (int i = 0; i < CH; i++) xv[i] += gate * val[i];
                        mix_part(P(l->hc_attn_fn), bt[t].xs, c, bt[t].mixp);
                    }
                SYNC(DSP_ENGRAM);
            }
            /* DSpark target features: mean of the copies of the layer input, from group 0 */
            if (tapi[il] >= 0 && g == 0)
                for (int x = 0; x < T * nch; x++)
                    if (own(x, T * nch, &me)) {
                        const int t = x / nch, c = x % nch;
                        float *dst = taps + ((size_t)t * m->ntarget + tapi[il]) * E + c * CH;
                        const float *xs = bt[t].xs + c * CH;
                        for (int i = 0; i < CH; i++) dst[i] = ((xs[i] + xs[E + i]) + (xs[2 * E + i] + xs[3 * E + i])) * 0.25f;
                    }
            /* ---- attention mix (every thread; deferred: its partials are formed during q_b),
             * collapse with the previous pre-mix, norm partials */
            const int adef = mixdef && xx_pre;
            if (!adef)
                for (int t = 0; t < T; t++)
                    hc_coef(m, bt[t].mixp, nfc, P(l->hc_attn_scale), P(l->hc_attn_base), pre_a[t], post_a[t], comb_a[t]);
            if (!xx_pre) {
                for (int x = 0; x < T * nch; x++)
                    if (own(x, T * nch, &me)) {
                        const int t = x / nch, c = x % nch;
                        collapse_chunk(&bt[t], E, c, il == 0 ? NULL : pre_prev[t], nfold ? P(l->attn_norm) : NULL, q8_mode);
                    }
                SYNC(DSP_MIX);
            }
            float ivn[DS_MAXT];
            for (int t = 0; t < T; t++) ivn[t] = nfold ? 1.0f / sqrtf(red(bt[t].stE, 0, nch) / (float)E + m->eps) : 1.0f;
            if (!nfold) {
                for (int x = 0; x < T * nch; x++)
                    if (own(x, T * nch, &me)) {
                        const int t = x / nch, c = x % nch, i0 = c * CH;
                        const float iv = 1.0f / sqrtf(red(bt[t].stE, 0, nch) / (float)E + m->eps);
                        const float *wn = P(l->attn_norm);
                        for (int i = i0; i < i0 + CH; i++) bt[t].xn[i] = bt[t].xx[i] * iv * wn[i];
                        if (q8_mode) ds_quant_x(bt[t].xnq + i0, bt[t].dxn + c, bt[t].xn + i0, CH);
                    }
                SYNC(DSP_MIX);
            }
            /* ---- q_a, kv, compressor and indexer-weight projections (row slices) */
            {
                const float *X[DS_MAXT], *XD[DS_MAXT];
                const int8_t *XQ[DS_MAXT];
                float *Y[5][DS_MAXT];
                for (int t = 0; t < T; t++) {
                    X[t] = bt[t].xn; XQ[t] = bt[t].xnq; XD[t] = bt[t].dxn;
                    Y[0][t] = bt[t].qa; Y[1][t] = bt[t].kvr; Y[2][t] = bt[t].ckv; Y[3][t] = bt[t].cgt; Y[4][t] = bt[t].iw;
                }
#define XQS(w, part) ((q8_tr & (part)) && ds_have_q8((w).type) ? XQ : NULL)
                Job jb[5];
                int nj = 0;
                jb[nj++] = (Job){ &l->wq_a, 0, X, XQS(l->wq_a, TQ_PROJ), XD, Y[0], ivn, rp_qa };
                jb[nj++] = (Job){ &l->wkv, 0, X, XQS(l->wkv, TQ_PROJ), XD, Y[1], ivn, rp_kvr };
                if (l->kv_src == il) {
                    jb[nj++] = (Job){ &l->cwkv, 0, X, XQS(l->cwkv, TQ_PROJ), XD, Y[2], ivn, rp_ckv };
                    if (r > 1) jb[nj++] = (Job){ &l->cwgate, 0, X, XQS(l->cwgate, TQ_PROJ), XD, Y[3], ivn, rp_cgt };
                }
                if (l->topk_src == il) jb[nj++] = (Job){ &l->iproj, 0, X, XQS(l->iproj, TQ_PROJ), XD, Y[4], ivn, rp_iw };
                ds_run_jobs(jb, nj, T, &me);
                size_t bo[5];
                const int *lo_[5], *hi_[5];
                int ns_[5], st_[5], nb = 0;
#define SEG(f, l_, h_) do { bo[nb] = OFF(f); lo_[nb] = l_; hi_[nb] = h_; ns_[nb] = T; st_[nb] = (int)s->ts.f; nb++; } while (0)
                SEG(qa, alo, ahi);
                SEG(kvr, dlo, dhi);
                if (l->kv_src == il) {
                    SEG(ckv, dlo, dhi);
                    if (r > 1) SEG(cgt, dlo, dhi);
                }
                if (l->topk_src == il) SEG(iw, ilo, ihi);
#undef SEG
                {
                    const Job pj[2] = { { .w = &l->wq_b }, { .w = &l->iwq } };
                    PFJ(pj, l->topk_src == il ? 2 : 1);
                }
                GATHERV(DSP_PROJ, GA_PROJ, nb, bo, lo_, hi_, ns_, st_);
            }
            /* ---- per token: q_a norm (+ int8), window K into the ring, compressor inputs and rows */
            float *win = b->win[il];
            const int cap = s->cap;
            const int src = l->kv_src;
            for (int x = 0; x < T * 2; x++)
                if (own(x, T * 2, &me)) {
                    const int t = x / 2, p = pos + t;
                    GBuf *v = &bt[t];
                    if (x % 2 == 0) {
                        if (!qpriv) {
                            rmsnorm(v->qr, v->qa, P(l->q_norm), QL, m->eps);
                            if (q8_tr & TQ_QB)
                                for (int c = 0; c < QL / CH; c++) ds_quant_x(v->qrq + c * CH, v->dqr + c, v->qr + c * CH, CH);
                        }
                    } else {
                        float *kr = blk ? v->kb : win + (size_t)(p % cap) * D;
                        rmsnorm(kr, v->kvr, P(l->kv_norm), D, m->eps);
                        rope_tail(kr, D, NR2, p, fr, 1.0f);
                        if (src == il) {
                            if (r == 1) {
                                float *cr = b->comp[il] + (size_t)p * D, *kk = b->ik[il] + (size_t)p * ID, lat[1024];
                                rmsnorm(lat, v->ckv, P(l->cnorm), D, m->eps);
                                const float *Xl[1] = { lat };
                                float *Yl[1] = { kk };
                                ds_rows_P(l->iwk.type, Yl, Xl, 1, l->iwk.gp[g], D, 0, ID);
                                rmsnorm(kk, kk, P(l->iknorm), ID, m->eps);
                                rope_tail(kk, ID, NR2, p, fr, 1.0f);
                                memcpy(cr, lat, sizeof(float) * D);
                                rope_tail(cr, D, NR2, p, fr, 1.0f);
                            } else {
                                float *rs = b->cring[il] + (size_t)(p % cap) * 2 * D;
                                memcpy(rs, v->ckv, sizeof(float) * D);
                                memcpy(rs + D, v->cgt, sizeof(float) * D);
                            }
                        }
                    }
                }
            if (src == il && r > 1) {
                if (T > 1) SYNC(DSP_QKV);
                /* a group of r positions completes at p: softmax-pooled over its slots, normed (by the
                 * thread that wrote p's slot: no barrier needed for one token) */
                for (int t = 0; t < T; t++)
                    if (own(2 * t + 1, T * 2, &me) && (pos + t + 1) % r == 0) {
                        const int p = pos + t, j = p / r;
                        float lat[1024];
                        for (int i = 0; i < D; i++) {
                            float mx = -INFINITY, sum = 0.0f, acc = 0.0f, e[8];
                            for (int k = 0; k < r; k++) mx = fmaxf(mx, b->cring[il][(size_t)((p + 1 - r + k) % cap) * 2 * D + D + i]);
                            for (int k = 0; k < r; k++) { e[k] = expf(b->cring[il][(size_t)((p + 1 - r + k) % cap) * 2 * D + D + i] - mx); sum += e[k]; }
                            for (int k = 0; k < r; k++) acc += b->cring[il][(size_t)((p + 1 - r + k) % cap) * 2 * D + i] * (e[k] / sum);
                            lat[i] = acc;
                        }
                        rmsnorm(lat, lat, P(l->cnorm), D, m->eps);
                        float *kk = b->ik[il] + (size_t)j * ID;
                        const float *Xl[1] = { lat };
                        float *Yl[1] = { kk };
                        ds_rows_P(l->iwk.type, Yl, Xl, 1, l->iwk.gp[g], D, 0, ID);
                        rmsnorm(kk, kk, P(l->iknorm), ID, m->eps);
                        rope_tail(kk, ID, NR2, p + 1 - r, fr, 1.0f);
                        float *cr = b->comp[il] + (size_t)j * D;
                        memcpy(cr, lat, sizeof(float) * D);
                        rope_tail(cr, D, NR2, p + 1 - r, fr, 1.0f);
                    }
            }
            if (!qpriv) SYNC(DSP_QKV);
            /* ---- q_b of this group's heads, the indexer queries (row slices); with qpriv every
             * thread norms (and quantizes) q_a itself instead of a barrier after one thread did */
            {
                const float *X[DS_MAXT], *XD[DS_MAXT];
                const int8_t *XQ[DS_MAXT];
                float *Y[2][DS_MAXT];
                for (int t = 0; t < T; t++) { X[t] = bt[t].qr; XQ[t] = bt[t].qrq; XD[t] = bt[t].dqr; Y[0][t] = bt[t].q; Y[1][t] = bt[t].iq; }
                if (adef) mix_items(m, P(l->hc_attn_fn), bt, T, nfc, tid, rp_mixp, g);
                if (qpriv)
                    for (int t = 0; t < T; t++) {
                        rmsnorm(qrl[t], bt[t].qa, P(l->q_norm), QL, m->eps);
                        if (q8_tr & TQ_QB)
                            for (int c = 0; c < QL / CH; c++) ds_quant_x(qrql[t] + c * CH, dqrl[t] + c, qrl[t] + c * CH, CH);
                        X[t] = qrl[t]; XQ[t] = qrql[t]; XD[t] = dqrl[t];
                    }
                Job jb[2] = { { &l->wq_b, 0, X, XQS(l->wq_b, TQ_QB), XD, Y[0], NULL, NULL }, { &l->iwq, 0, X, XQS(l->iwq, TQ_QB), XD, Y[1], NULL, rp_iq } };
                const int idx = l->topk_src == il;
                ds_run_jobs(jb, idx ? 2 : 1, T, &me);
                {
                    Job pj[8];
                    for (int k = 0; k < m->G; k++) pj[k] = (Job){ .w = &l->wo_a[k] };
                    PFJ(pj, m->G);
                }
                if (idx) {
                    const size_t bo[1] = { OFF(iq) };
                    const int *lo_[1] = { iqlo }, *hi_[1] = { iqhi }, ns_[1] = { T }, st_[1] = { (int)s->ts.iq };
                    GATHERV(DSP_QB, GA_IQ, 1, bo, lo_, hi_, ns_, st_);
                } else {
                    SYNC(DSP_QB);
                }
            }
            /* ---- indexer: scores of the visible compressed rows (only when the top-k selects) and top-k */
            if (r && l->topk_src == il) {
                const float *ks = b->ik[src];
                const float wsc = 1.0f / sqrtf((float)(ID * IH));
                const int cs = m->cand_src;
                int need[DS_MAXT], nck[DS_MAXT], off[DS_MAXT + 1];
                off[0] = 0;
                for (int t = 0; t < T; t++) {
                    const int n = (pos + t + 1) / r;
                    const int nb = cs >= 0 ? (n + m->cand_bs - 1) / m->cand_bs : 0;
                    need[t] = n > m->topk || (il == cs && nb > m->cand_blocks);
                    nck[t] = need[t] ? (n + 63) / 64 : 0;
                    off[t + 1] = off[t] + nck[t];
                }
                for (int x = 0; x < off[T]; x++)
                    if (own(x, off[T], &me)) {
                        int t = 0;
                        while (x >= off[t + 1]) t++;
                        const int n = (pos + t + 1) / r, j0 = (x - off[t]) * 64, j1 = j0 + 64 < n ? j0 + 64 : n;
                        float qv[64][256];
                        for (int h = 0; h < IH; h++) {
                            memcpy(qv[h], bt[t].iq + (size_t)h * ID, sizeof(float) * ID);
                            rope_tail(qv[h], ID, NR2, pos + t, fr, 1.0f);
                        }
                        const float *wv = bt[t].iw;
                        for (int j = j0; j < j1; j++) {
                            float a = 0.0f;
                            for (int h = 0; h < IH; h++) a += fmaxf(dotf(qv[h], ks + (size_t)j * ID, ID), 0.0f) * (wv[h] * wsc);
                            bt[t].sc[j] = (il > cs && cs >= 0 && !bt[t].cand[j]) ? -INFINITY : a;
                        }
                    }
                SYNC(DSP_INDEX);
                for (int t = 0; t < T; t++)
                    if (own(t, T, &me)) {
                        const int n = (pos + t + 1) / r;
                        if (il == cs) {
                            /* candidate blocks: best position per block, the newest block pinned, the top blocks kept */
                            const int bs = m->cand_bs, nb = (n + bs - 1) / bs;
                            if (nb <= m->cand_blocks) memset(bt[t].cand, 1, (size_t)n);
                            else {
                                float *bm = (float *)malloc(sizeof(float) * (size_t)nb);
                                int *kept = (int *)malloc(sizeof(int) * (size_t)m->cand_blocks);
                                for (int k = 0; k < nb; k++) {
                                    float mx = -INFINITY;
                                    for (int j = k * bs; j < (k + 1) * bs && j < n; j++) mx = fmaxf(mx, bt[t].sc[j]);
                                    bm[k] = mx;
                                }
                                bm[(n - 1) / bs] = INFINITY;
                                const int nk = topk_sel(bm, nb, m->cand_blocks, kept);
                                memset(bt[t].cand, 0, (size_t)n);
                                for (int k = 0; k < nk; k++)
                                    if (bm[kept[k]] > -INFINITY)
                                        for (int j = kept[k] * bs; j < (kept[k] + 1) * bs && j < n; j++) bt[t].cand[j] = 1;
                                free(kept);
                                free(bm);
                            }
                        }
                        b->nsel[t] = need[t] ? topk_sel(bt[t].sc, n, m->topk, b->sel + (size_t)t * m->topk)
                                             : topk_sel(NULL, n, n, b->sel + (size_t)t * m->topk);
                    }
                SYNC(DSP_INDEX);
            }
            /* ---- attention of this group's heads: tasks (token, head block, chunk of AK keys) over
             * [window positions ascending | selected compressed rows ascending]; partial max, exp-sum
             * and weighted sum per head, merged in chunk order with the sink */
            int nk[DS_MAXT], nw[DS_MAXT], ckn[DS_MAXT], off[DS_MAXT + 1], nckt = 0;
            for (int t = 0; t < T; t++) {
                const int p = pos + t;
                nw[t] = blk ? (pos < m->swa ? pos : m->swa) : p + 1 < m->swa ? p + 1 : m->swa;
                nk[t] = nw[t] + (blk ? T : r ? b->nsel[t] : 0);
                ckn[t] = (nk[t] + ak - 1) / ak;
                nckt += ckn[t];
            }
            int hbs = HB;
            while (hbs > 1 && nckt * ((nhg + hbs - 1) / hbs) < me.n) hbs /= 2;
            const int nhb = (nhg + hbs - 1) / hbs;
            off[0] = 0;
            for (int t = 0; t < T; t++) off[t + 1] = off[t] + ckn[t] * nhb;
            /* tasks, then (after the barrier) merges, claimed from the group's counter (this layer's
             * parity; every thread's last claim fails once per loop, so the merges start at off[T] + n) */
            uint64_t *actr = &s->sy[g][NGATH + 3 + (il & 1)].v;
            if (me.r == 0) __atomic_store_n(&s->sy[g][NGATH + 3 + ((il + 1) & 1)].v, 0, __ATOMIC_RELAXED);
            {
                const float ksc = 1.0f / sqrtf((float)D);
                const float *cmp = r ? b->comp[src] : NULL;
                for (int x; (x = (int)__atomic_fetch_add(actr, 1, __ATOMIC_RELAXED)) < off[T];) {
                        int t = 0;
                        while (x >= off[t + 1]) t++;
                        const int rem = x - off[t], hb = rem / ckn[t], ck = rem % ckn[t], p = pos + t;
                        const int ha = hb * hbs, hz = ha + hbs < nhg ? ha + hbs : nhg;
                        const int k0 = ck * ak, k1 = k0 + ak < nk[t] ? k0 + ak : nk[t];
                        const float *kp[AK];
                        for (int k = k0; k < k1; k++)
                            kp[k - k0] = blk ? (k < nw[t] ? win + (size_t)((pos - nw[t] + k) % cap) * D : bt[k - nw[t]].kb)
                                       : k < nw[t] ? win + (size_t)((p - nw[t] + 1 + k) % cap) * D
                                                   : cmp + (size_t)b->sel[(size_t)t * m->topk + (k - nw[t])] * D;
                        for (int hh = ha; hh < hz; hh++) {
                            float qv[1024], sv[AK], acc[1024];
                            memcpy(qv, bt[t].q + (size_t)(m->h0[g] + hh) * D, sizeof(float) * D);
                            rope_tail(qv, D, NR2, p, fr, 1.0f);
                            float mx = -INFINITY, sum = 0.0f;
                            for (int k = 0; k < k1 - k0; k++) { sv[k] = dotf(qv, kp[k], D) * ksc; mx = fmaxf(mx, sv[k]); }
                            for (int i = 0; i < D; i++) acc[i] = 0.0f;
                            for (int k = 0; k < k1 - k0; k++) {
                                const float e = expf(sv[k] - mx);
                                sum += e;
                                const float *kv = kp[k];
                                for (int i = 0; i < D; i++) acc[i] += e * kv[i];
                            }
                            float *pp = b->apart + (((size_t)hh * DS_MAXT + t) * s->maxck + ck) * (D + 2);
                            pp[0] = mx;
                            pp[1] = sum;
                            memcpy(pp + 2, acc, sizeof(float) * D);
                        }
                    }
            }
            SYNC(DSP_ATTN);
            /* merge items (head, token, 256-slice): the rope tail must fall inside the last slice */
            const int nsl = D % CH == 0 && 2 * NR2 <= CH ? D / CH : 1, sw = D / nsl;
            /* wo_a reads only the int8 copy: the fp32 o stays in the producing group */
            int oq_only = (q8_tr & TQ_WOA) && D % CH == 0;
            for (int k = 0; k < m->G; k++) oq_only = oq_only && ds_have_q8(l->wo_a[k].type);
            for (int x; (x = (int)__atomic_fetch_add(actr, 1, __ATOMIC_RELAXED) - (off[T] + me.n)) < nhg * T * nsl;) {
                    const int hh = x / (T * nsl), t = x / nsl % T, i0 = x % nsl * sw, h = m->h0[g] + hh, p = pos + t;
                    const float *pp = b->apart + ((size_t)hh * DS_MAXT + t) * s->maxck * (D + 2);
                    float mxa = -INFINITY;
                    for (int c = 0; c < ckn[t]; c++) mxa = fmaxf(mxa, pp[(size_t)c * (D + 2)]);
                    float sa = expf(P(l->sinks)[h] - mxa), *oh = bt[t].o + (size_t)h * D;
                    for (int i = i0; i < i0 + sw; i++) oh[i] = 0.0f;
                    for (int c = 0; c < ckn[t]; c++) {
                        const float *pc = pp + (size_t)c * (D + 2), f = expf(pc[0] - mxa);
                        sa += pc[1] * f;
                        for (int i = i0; i < i0 + sw; i++) oh[i] += pc[2 + i] * f;
                    }
                    const float iv = 1.0f / sa;
                    for (int i = i0; i < i0 + sw; i++) oh[i] *= iv;
                    if (i0 + sw == D) rope_tail(oh, D, NR2, p, fr, -1.0f);
                    push_rows(oq_only ? NULL : rp_o, g, oh + i0, sizeof(float) * (size_t)sw);
                    if ((q8_tr & TQ_WOA) && D % CH == 0) {
                        for (int c = i0 / CH; c < (i0 + sw) / CH; c++)
                            ds_quant_x(bt[t].oq + (size_t)h * D + c * CH, bt[t].doq + ((size_t)h * D + c * CH) / CH, oh + c * CH, CH);
                        push_rows(rp_oq, g, bt[t].oq + (size_t)h * D + i0, (size_t)sw);
                    }
                }
            if ((q8_tr & TQ_WOA) && D % CH == 0 && ds_push) {
                float *dq[DS_MAXT];
                for (int t = 0; t < T; t++) dq[t] = bt[t].doq;
                if (arrive_bar) pub_set(rp_doq, dq, T, m->h0[g] * D / CH, m->h1[g] * D / CH);
                else {
                    SYNC(DSP_ATTN);
                    group_push(&me, rp_doq, g, dq, T, m->h0[g] * D / CH, m->h1[g] * D / CH);
                }
            }
            {
                /* the int8 copy travels as float units (4 values each), its scales per 256 */
                int q4lo[DS_MAXG], q4hi[DS_MAXG], qslo[DS_MAXG], qshi[DS_MAXG];
                for (int h = 0; h < G; h++) { q4lo[h] = qlo[h] / 4; q4hi[h] = qhi[h] / 4; qslo[h] = qlo[h] / CH; qshi[h] = qhi[h] / CH; }
                const size_t bo[3] = { OFF(o), OFF(oq), OFF(doq) };
                const int *lo_[3] = { qlo, q4lo, qslo }, *hi_[3] = { qhi, q4hi, qshi }, ns_[3] = { T, T, T };
                const int st_[3] = { (int)s->ts.o, (int)(s->ts.oq / 4), (int)s->ts.doq };
                const int o0 = oq_only;
                GATHERV(DSP_ATTN, GA_O, (q8_tr & TQ_WOA) && D % CH == 0 ? 3 - o0 : 1, bo + o0, lo_ + o0, hi_ + o0, ns_ + o0, st_ + o0);
            }
            if ((q8_tr & TQ_WOA) && D % CH) {
                /* heads narrower than a 256-block: every group quantizes the gathered o */
                for (int x = 0; x < T * (HD / CH); x++)
                    if (own(x, T * (HD / CH), &me)) {
                        const int t = x / (HD / CH), c = x % (HD / CH);
                        ds_quant_x(bt[t].oq + c * CH, bt[t].doq + c, bt[t].o + c * CH, CH);
                    }
                SYNC(DSP_ATTN);
            }
            /* ---- grouped low-rank output: o-group k of o into its rows of oa, then wo_b */
            {
                const float *X[8][DS_MAXT], *XD[8][DS_MAXT];
                const int8_t *XQ[8][DS_MAXT];
                float *Y[8][DS_MAXT];
                Job jb[8];
                for (int k = 0; k < m->G; k++) {
                    for (int t = 0; t < T; t++) {
                        X[k][t] = bt[t].o + (size_t)k * HDG; XQ[k][t] = bt[t].oq + (size_t)k * HDG; XD[k][t] = bt[t].doq + (size_t)k * HDG / CH;
                        Y[k][t] = bt[t].oa + (size_t)k * m->OL;
                    }
                    jb[k] = (Job){ &l->wo_a[k], 0, X[k], (q8_tr & TQ_WOA) && ds_have_q8(l->wo_a[k].type) ? XQ[k] : NULL, XD[k], Y[k], NULL, rp_oa };
                }
                ds_run_jobs(jb, m->G, T, &me);
                {
                    const Job pj[1] = { { .w = &l->wo_b } };
                    PFJ(pj, 1);
                }
                const size_t bo[1] = { OFF(oa) };
                const int *lo_[1] = { olo }, *hi_[1] = { ohi }, ns_[1] = { T * m->G }, st_[1] = { m->OL };
                GATHERV(DSP_WO, GA_OA, 1, bo, lo_, hi_, ns_, st_);
            }
            const int GOL = m->G * m->OL;
            if ((q8_tr & TQ_WOB) && ds_have_q8(l->wo_b.type)) {
                for (int x = 0; x < T * (GOL / CH); x++)
                    if (own(x, T * (GOL / CH), &me)) {
                        const int t = x / (GOL / CH), c = x % (GOL / CH);
                        ds_quant_x(bt[t].oaq + c * CH, bt[t].doa + c, bt[t].oa + c * CH, CH);
                    }
                SYNC(DSP_WO);
            }
            {
                const float *X[DS_MAXT], *XD[DS_MAXT];
                const int8_t *XQ[DS_MAXT];
                float *Y[DS_MAXT];
                for (int t = 0; t < T; t++) { X[t] = bt[t].oa; XQ[t] = bt[t].oaq; XD[t] = bt[t].doa; Y[t] = bt[t].ao; }
                Job jb[1] = { { &l->wo_b, 0, X, XQS(l->wo_b, TQ_WOB), XD, Y, NULL, rp_ao } };
                ds_run_jobs(jb, 1, T, &me);
                {
                    const Job pj[1] = { { .w = &l->router } };
                    PFJ(pj, 1);
                }
                const size_t bo[1] = { OFF(ao) };
                const int *lo_[1] = { elo }, *hi_[1] = { ehi }, ns_[1] = { T }, st_[1] = { (int)s->ts.ao };
                GATHERV(DSP_WO, GA_AO, 1, bo, lo_, hi_, ns_, st_);
            }
            if (adef)
                for (int t = 0; t < T; t++)
                    hc_coef(m, bt[t].mixp, nfc, P(l->hc_attn_scale), P(l->hc_attn_base), pre_a[t], post_a[t], comb_a[t]);
            /* ---- hc_post of the attention output, by chunk owner: the FFN mix partials of the new
             * stream's four copies of the chunk (deferred: formed during gate/up) and its collapse
             * with this layer's attention pre-mix */
            for (int x = 0; x < T * nch; x++)
                if (own(x, T * nch, &me)) {
                    const int t = x / nch, c = x % nch, i0 = c * CH;
                    hc_post_chunk(bt[t].xs, bt[t].ao + i0, E, i0, post_a[t], comb_a[t]);
                    if (!mixdef)
                        for (int h = 0; h < DS_HC; h++) mix_part(P(l->hc_ffn_fn), bt[t].xs, h * nch + c, bt[t].mixp);
                    collapse_chunk(&bt[t], E, c, pre_a[t], nfold ? P(l->ffn_norm) : NULL, q8_mode);
                }
            SYNC(DSP_FMIX);
            if (!mixdef)
                for (int t = 0; t < T; t++)
                    hc_coef(m, bt[t].mixp, nfc, P(l->hc_ffn_scale), P(l->hc_ffn_base), pre_f[t], post_f[t], comb_f[t]);
            float ivf[DS_MAXT];
            for (int t = 0; t < T; t++) ivf[t] = nfold ? 1.0f / sqrtf(red(bt[t].stE, 0, nch) / (float)E + m->eps) : 1.0f;
            if (!nfold) {
                for (int x = 0; x < T * nch; x++)
                    if (own(x, T * nch, &me)) {
                        const int t = x / nch, c = x % nch, i0 = c * CH;
                        const float iv = 1.0f / sqrtf(red(bt[t].stE, 0, nch) / (float)E + m->eps);
                        const float *wn = P(l->ffn_norm);
                        for (int i = i0; i < i0 + CH; i++) bt[t].xn[i] = bt[t].xx[i] * iv * wn[i];
                        if (q8_mode) ds_quant_x(bt[t].xnq + i0, bt[t].dxn + c, bt[t].xn + i0, CH);
                    }
                SYNC(DSP_FMIX);
            }
            /* ---- router logits (rows); the shared expert runs with the routed ones */
            const int eq = q8_ex && ds_have_q8(l->gate_up.type), sq = (q8_tr & TQ_SH) && ds_have_q8(l->sh_gu.type);
            {
                /* units of (row, 1/rkc of the row); partial dots [e][kc], summed in kc order by the routing */
                const int nrl = nhi[g] - nlo[g], nu = nrl * rkc, KC = E / rkc;
                for (int x = 0; x < nu; x++)
                    if (own(x, nu, &me)) {
                        const int e = x / rkc, kc = x % rkc;
                        const float *w = (const float *)l->router.gp[g] + (size_t)e * E + (size_t)kc * KC;
                        for (int t = 0; t < T; t++) {
                            float *d = bt[t].rl + (size_t)(nlo[g] + e) * rkc + kc;
                            *d = ds_dotf(bt[t].xn + (size_t)kc * KC, w, KC);
                            if (rkc == 1) {   /* whole rows: the routing's score, once here instead of by every thread */
                                float v = 0.0f;
                                v += *d;
                                v *= ivf[t];
                                *d = sqrtf(v > 20.0f ? v : log1pf(expf(v)));
                            }
                        }
                    }
                if (ds_push) {
                    float *rl[DS_MAXT];
                    for (int t = 0; t < T; t++) rl[t] = bt[t].rl;
                    if (arrive_bar) pub_set(rp_rl, rl, T, nlo[g] * rkc, nhi[g] * rkc);
                    else {
                        SYNC(DSP_ROUTER);
                        group_push(&me, rp_rl, g, rl, T, nlo[g] * rkc, nhi[g] * rkc);
                    }
                }
                if (T == 1 && ds_pfw) {
                    /* the shared expert pairs this thread will own (the item split depends on the
                     * number of selected experts only, K for one token) */
                    const int nf = fhi[g] - flo[g];
                    const size_t cs = l->sh_gu.rb * (size_t)tcost(l->sh_gu.type),
                                 cr = l->gate_up.rb * (size_t)tcost(l->gate_up.type) * (size_t)iq_cost / 100,
                                 tot = (size_t)nf * (cs + (size_t)K * cr);
                    const size_t blo = tot * (size_t)me.r / (size_t)me.n, bhi = tot * (size_t)(me.r + 1) / (size_t)me.n;
                    const long f0 = (long)((blo + cs - 1) / cs), f1l = (long)((bhi + cs - 1) / cs), f1 = f1l < nf ? f1l : nf;
                    ds_pf_reset();
                    if (f0 < f1) ds_pf_add(l->sh_gu.gp[g] + 2 * (size_t)f0 * l->sh_gu.rb, 2 * (size_t)(f1 - f0) * l->sh_gu.rb);
                }
                int rlo[DS_MAXG], rhi[DS_MAXG];
                for (int h = 0; h < G; h++) { rlo[h] = nlo[h] * rkc; rhi[h] = nhi[h] * rkc; }
                const size_t bo[1] = { OFF(rl) };
                const int *lo_[1] = { rlo }, *hi_[1] = { rhi }, ns_[1] = { T }, st_[1] = { (int)s->ts.rl };
                GATHERV(DSP_ROUTER, GA_RL, 1, bo, lo_, hi_, ns_, st_);
            }
            /* ---- routing (every thread): sqrt-softplus scores, biased top-K, normalized weights */
            int sel[DS_MAXT][DS_MAX_TOPK];
            float wt[DS_MAXT][DS_MAX_TOPK];
            {
                const float *pb = P(l->probs_b);
                for (int t = 0; t < T; t++) {
                    const float *lg = bt[t].rl;
                    float sc[1024], pr[1024];
                    for (int e = 0; e < m->NE; e++) {
                        if (rkc == 1) pr[e] = lg[e];
                        else {
                            float x = 0.0f;
                            for (int kc = 0; kc < rkc; kc++) x += lg[(size_t)e * rkc + kc];
                            x *= ivf[t];
                            pr[e] = sqrtf(x > 20.0f ? x : log1pf(expf(x)));
                        }
                        sc[e] = pr[e] + pb[e];
                    }
                    int ix[DS_MAX_TOPK];
                    topk_sel(sc, m->NE, K, ix);
                    /* topk_sel returns ascending ids; the order of the sum follows the selection rank */
                    for (int a = 0; a < K; a++)
                        for (int c = a + 1; c < K; c++)
                            if (better(sc, ix[c], ix[a])) { const int z = ix[a]; ix[a] = ix[c]; ix[c] = z; }
                    float sum = 0.0f;
                    for (int k = 0; k < K; k++) { sel[t][k] = ix[k]; wt[t][k] = pr[ix[k]]; sum += wt[t][k]; }
                    for (int k = 0; k < K; k++) wt[t][k] = (m->wnorm && K > 1 ? wt[t][k] / sum : wt[t][k]) * m->wscale;
                }
            }
            /* ---- gate+up: items (unique expert, PB pairs) for every token that chose it, plus the
             * shared expert (u = nue, every token, slot K) */
            int ue[DS_MAXT * DS_MAX_TOPK], nue = 0, ut[DS_MAXT * DS_MAX_TOPK + 1][DS_MAXT], un[DS_MAXT * DS_MAX_TOPK + 1], uk[DS_MAXT * DS_MAX_TOPK + 1][DS_MAXT];
            for (int t = 0; t < T; t++)
                for (int k = 0; k < K; k++) {
                    int u = 0;
                    while (u < nue && ue[u] != sel[t][k]) u++;
                    if (u == nue) { ue[nue] = sel[t][k]; un[nue] = 0; nue++; }
                    ut[u][un[u]] = t;
                    uk[u][un[u]] = k;
                    un[u]++;
                }
            un[nue] = T;
            for (int t = 0; t < T; t++) { ut[nue][t] = t; uk[nue][t] = K; }
            if (mixdef) mix_items(m, P(l->hc_ffn_fn), bt, T, nfc, tid, rp_mixp, g);
            {
                /* items owned by weight cost: bytes times the type's time per byte (tcost), the routed
                 * rows' scattered reads weighted iq_cost % more: thread r takes the items starting
                 * in its share */
                const int nf = fhi[g] - flo[g], nfb = (nf + PB - 1) / PB, nit = (nue + 1) * nfb;
                const size_t cs = l->sh_gu.rb * (size_t)tcost(l->sh_gu.type),
                             cr = l->gate_up.rb * (size_t)tcost(l->gate_up.type) * (size_t)iq_cost / 100,
                             tot = (size_t)nf * (cs + (size_t)nue * cr);
#define ITEM_AT(x) ((x) < nfb ? (size_t)((x) % nfb) * PB * cs : (size_t)nf * cs + ((size_t)((x) / nfb - 1) * nf + (size_t)((x) % nfb) * PB) * cr)
                /* dyn_tail % of the cost at the end: whole items claimed from the group's counter (this
                 * layer's parity; rank 0 clears the other one, last used a layer ago and next used after
                 * this layer's barriers); the head split statically by cost */
                int xd = nit;
                if (dyn_tail) {
                    const size_t cut = tot / 100 * (size_t)(100 - dyn_tail);
                    xd = 0;
                    while (xd < nit && ITEM_AT(xd) < cut) xd++;
                }
                const size_t tots = xd < nit ? ITEM_AT(xd) : tot;
                const size_t blo = tots * (size_t)me.r / (size_t)me.n, bhi = tots * (size_t)(me.r + 1) / (size_t)me.n;
                uint64_t *ctr = &s->sy[g][NGATH + 1 + (il & 1)].v;
                if (dyn_tail && me.r == 0) __atomic_store_n(&s->sy[g][NGATH + 1 + ((il + 1) & 1)].v, 0, __ATOMIC_RELAXED);
                int pu = -1, pf0 = 0, pf1 = 0;   /* this thread's pending run of consecutive pairs of one expert */
#define RUN_FLUSH() do { if (pu >= 0) {                                                                         \
                        const float *X[DS_MAXT], *XD[DS_MAXT];                                                  \
                        const int8_t *XQ[DS_MAXT];                                                              \
                        float *A[DS_MAXT], scu[DS_MAXT];                                                        \
                        for (int i = 0; i < un[pu]; i++) {                                                      \
                            const int t = ut[pu][i];                                                            \
                            X[i] = bt[t].xn; XQ[i] = bt[t].xnq; XD[i] = bt[t].dxn; A[i] = bt[t].act + (size_t)uk[pu][i] * F; \
                            scu[i] = ivf[t];                                                                    \
                        }                                                                                       \
                        if (pu == nue) pair_act(&l->sh_gu, 0, g, pf0, pf1, T, X, sq ? XQ : NULL, XD, A, scu, l->clamp_s, rp_act); \
                        else pair_act(&l->gate_up, ue[pu], g, pf0, pf1, un[pu], X, eq ? XQ : NULL, XD, A, scu, l->clamp_e, rp_act); \
                        pu = -1; } } while (0)
                for (int x = 0, dyn = 0; x < nit; x = dyn ? xd + (int)__atomic_fetch_add(ctr, 1, __ATOMIC_RELAXED) : x + 1) {
                    if (!dyn && x == xd) {
                        dyn = 1;
                        x = xd + (int)__atomic_fetch_add(ctr, 1, __ATOMIC_RELAXED);
                        if (x >= nit) break;
                    }
                    const int u = (x / nfb + nue) % (nue + 1);
                    int f0 = (x % nfb) * PB, f1 = f0 + PB < nf ? f0 + PB : nf;
                    const size_t at = ITEM_AT(x);
                    if (dyn) {
                    } else if (item_cut) {
                        /* the pairs whose cost starts in this thread's share (items cut at its bounds) */
                        const size_t c = x < nfb ? cs : cr, end = at + (size_t)(f1 - f0) * c;
                        if (end <= blo || at >= bhi) continue;
                        const int k0 = at >= blo ? 0 : (int)((blo - at + c - 1) / c), k1 = end <= bhi ? f1 - f0 : (int)((bhi - at + c - 1) / c);
                        f1 = f0 + k1;
                        f0 += k0;
                        if (f0 >= f1) continue;
                    } else if (at < blo || at >= bhi) continue;
                    if (pu == u && f0 == pf1) { pf1 = f1; continue; }
                    RUN_FLUSH();
                    pu = u; pf0 = f0; pf1 = f1;
                }
                RUN_FLUSH();
#undef RUN_FLUSH
#undef ITEM_AT
                const size_t bo[1] = { OFF(act) };
                const int *lo_[1] = { flo }, *hi_[1] = { fhi }, ns_[1] = { T * (K + 1) }, st_[1] = { F };
                if (ds_pfw) {
                    const int ne_ = ehi[g] - elo[g];
                    const int r0 = (int)((long)ne_ * me.r / me.n), r1 = (int)((long)ne_ * (me.r + 1) / me.n);
                    ds_pf_reset();
                    for (int u = 0; u < nue; u++)
                        ds_pf_add(l->down.gp[g] + ((size_t)ue[u] * ne_ + r0) * l->down.rb, (size_t)(r1 - r0) * l->down.rb);
                    ds_pf_add(l->sh_down.gp[g] + (size_t)r0 * l->sh_down.rb, (size_t)(r1 - r0) * l->sh_down.rb);
                }
                GATHERV(DSP_EXP_UP, GA_ACT, 1, bo, lo_, hi_, ns_, st_);
            }
            const int dq = q8_ex && ds_have_q8(l->down.type), dsq = (q8_tr & TQ_SH) && ds_have_q8(l->sh_down.type);
            if (dq || dsq) {
                const int na = (K + 1) * F / CH;
                for (int x = 0; x < T * na; x++)
                    if (own(x, T * na, &me)) {
                        const int t = x / na, c = x % na;
                        ds_quant_x(bt[t].actq + c * CH, bt[t].dact + c, bt[t].act + c * CH, CH);
                    }
                SYNC(DSP_EXP_UP);
            }
            /* ---- down: this thread's rows of the group slice, every expert, the weighted sum in
             * selection order plus the shared expert */
            {
                const int ne_ = ehi[g] - elo[g];
                const int r0 = (int)((long)ne_ * me.r / me.n), r1 = (int)((long)ne_ * (me.r + 1) / me.n);
                for (int ra = r0; ra < r1; ra += 64) {
                    const int rz = ra + 64 < r1 ? ra + 64 : r1;
                    float part[DS_MAXT][DS_MAX_TOPK + 1][64];
                    for (int u = 0; u < nue; u++) {
                        const float *X[DS_MAXT], *XD[DS_MAXT];
                        const int8_t *XQ[DS_MAXT];
                        float *Y[DS_MAXT];
                        for (int i = 0; i < un[u]; i++) {
                            const int t = ut[u][i], k = uk[u][i];
                            X[i] = bt[t].act + (size_t)k * F; XQ[i] = bt[t].actq + (size_t)k * F; XD[i] = bt[t].dact + (size_t)k * F / CH;
                            Y[i] = part[t][k];
                        }
                        const unsigned char *W = l->down.gp[g] + ((size_t)ue[u] * ne_ + ra) * l->down.rb;
                        if (dq) ds_rows_q8_P(l->down.type, Y, XQ, XD, un[u], W, F, 0, rz - ra);
                        else ds_rows_P(l->down.type, Y, X, un[u], W, F, 0, rz - ra);
                    }
                    {
                        const float *X[DS_MAXT], *XD[DS_MAXT];
                        const int8_t *XQ[DS_MAXT];
                        float *Y[DS_MAXT];
                        for (int t = 0; t < T; t++) {
                            X[t] = bt[t].act + (size_t)K * F; XQ[t] = bt[t].actq + (size_t)K * F; XD[t] = bt[t].dact + (size_t)K * F / CH;
                            Y[t] = part[t][K];
                        }
                        const unsigned char *W = l->sh_down.gp[g] + (size_t)ra * l->sh_down.rb;
                        if (dsq) ds_rows_q8_P(l->sh_down.type, Y, XQ, XD, T, W, F, 0, rz - ra);
                        else ds_rows_P(l->sh_down.type, Y, X, T, W, F, 0, rz - ra);
                    }
                    for (int t = 0; t < T; t++)
                        for (int i = 0; i < rz - ra; i++) {
                            float a = 0.0f;
                            for (int k = 0; k < K; k++) a += wt[t][k] * part[t][k][i];
                            bt[t].y[elo[g] + ra + i] = a + part[t][K][i];
                        }
                    for (int t = 0; t < T; t++) push_rows(rp_y, g, bt[t].y + elo[g] + ra, sizeof(float) * (size_t)(rz - ra));
                }
                const size_t bo[1] = { OFF(y) };
                const int *lo_[1] = { elo }, *hi_[1] = { ehi }, ns_[1] = { T }, st_[1] = { (int)s->ts.y };
                if (ds_pfw) {
                    const DsLayer *ln_ = il + 1 < m->L ? &m->layer[il + 1] : NULL;
                    if (!ln_) {
                        const Job pj[1] = { { .w = &m->out } };
                        PFJ(pj, 1);
                    } else if (ln_->engram >= 0) {
                        const Job pj[1] = { { .w = &ln_->ekv } };
                        PFJ(pj, 1);
                    } else {
                        const Job pj[2] = { { .w = &ln_->wq_a }, { .w = &ln_->wkv } };
                        PFJ(pj, 2);
                    }
                }
                GATHERV(DSP_EXP_DOWN, GA_Y, 1, bo, lo_, hi_, ns_, st_);
            }
            /* ---- hc_post of the FFN output, by chunk owner: the next layer's attention mix partials
             * and its collapse with this pre-mix (or the final collapse) unless an engram comes first */
            if (mixdef)
                for (int t = 0; t < T; t++)
                    hc_coef(m, bt[t].mixp, nfc, P(l->hc_ffn_scale), P(l->hc_ffn_base), pre_f[t], post_f[t], comb_f[t]);
            for (int t = 0; t < T; t++) memcpy(pre_prev[t], pre_f[t], sizeof pre_f[t]);
            const DsLayer *ln = il + 1 < m->L ? &m->layer[il + 1] : NULL;
            xx_pre = !ln || ln->engram < 0;
            for (int x = 0; x < T * nch; x++)
                if (own(x, T * nch, &me)) {
                    const int t = x / nch, c = x % nch, i0 = c * CH;
                    hc_post_chunk(bt[t].xs, bt[t].y + i0, E, i0, post_f[t], comb_f[t]);
                    if (xx_pre) {
                        if (ln && !mixdef)
                            for (int h = 0; h < DS_HC; h++) mix_part(P(ln->hc_attn_fn), bt[t].xs, h * nch + c, bt[t].mixp);
                        collapse_chunk(&bt[t], E, c, pre_f[t], nfold ? (ln ? P(ln->attn_norm) : P(m->out_norm)) : NULL, q8_mode);
                    }
                }
            SYNC(DSP_EXP_DOWN);
        }
        /* ---- final norm (the collapse with the last pre-mix came with the last hc_post), lm_head */
        float ivo[DS_MAXT];
        for (int t = 0; t < T; t++) ivo[t] = nfold ? 1.0f / sqrtf(red(bt[t].stE, 0, nch) / (float)E + m->eps) : 1.0f;
        if (!nfold) {
            for (int x = 0; x < T * nch; x++)
                if (own(x, T * nch, &me)) {
                    const int t = x / nch, c = x % nch, i0 = c * CH;
                    const float iv = 1.0f / sqrtf(red(bt[t].stE, 0, nch) / (float)E + m->eps);
                    const float *wn = P(m->out_norm);
                    for (int i = i0; i < i0 + CH; i++) bt[t].xn[i] = bt[t].xx[i] * iv * wn[i];
                    if (q8_mode) ds_quant_x(bt[t].xnq + i0, bt[t].dxn + c, bt[t].xn + i0, CH);
                }
            SYNC(DSP_HEAD);
        }
        {
            int wt_[DS_MAXT], nw_ = 0;
            float sw_[DS_MAXT];
            for (int t = 0; t < T; t++) if (lrow && lrow[t]) { sw_[nw_] = ivo[t]; wt_[nw_++] = t; }
            if (nw_ > 0) {
                const float *X[DS_MAXT], *XD[DS_MAXT];
                const int8_t *XQ[DS_MAXT];
                float *Y[DS_MAXT];
                for (int i = 0; i < nw_; i++) { const int t = wt_[i]; X[i] = bt[t].xn; XQ[i] = bt[t].xnq; XD[i] = bt[t].dxn; Y[i] = lrow[t]; }
                Job jb[1] = { { &m->out, 0, X, (q8_tr & TQ_HEAD) && ds_have_q8(m->out.type) ? XQ : NULL, XD, Y, sw_, NULL } };
                ds_run_jobs(jb, 1, nw_, &me);
            }
        }
        TICK(DSP_HEAD);
        ds_team_barrier();
#undef P
#undef XQS
    }
    if (ds_prof_on && s->step == (uint64_t)ds_trace_step) {
        const char *fn = getenv("DS_TRACE_FILE") ? getenv("DS_TRACE_FILE") : "ds41_trace.bin";
        FILE *f = fopen(fn, "wb");
        if (f) {
            const int nt = omp_get_max_threads();
            fwrite(&nt, sizeof nt, 1, f);
            for (int t = 0; t < nt; t++) {
                const int hd[4] = { t, ds_g.grp[t], ds_g.rank[t], tr_n[t] > 0 ? tr_n[t] : 0 };
                fwrite(hd, sizeof hd, 1, f);
                fwrite(tr_ev[t], sizeof(TrEv), (size_t)hd[3], f);
            }
            fclose(f);
            fprintf(stderr, "trace of step %d: %s\n", ds_trace_step, fn);
        }
    }
    if (!blk) s->pos = pos + T;
    return 0;
}

int ds_forward_n(const DsModel *m, DsState *s, const int *tok, int T, float *const *lrow, float *taps)
{
    return fwd(m, s, tok, T, lrow, taps, 0);
}

int ds_forward_block(const DsModel *m, DsState *s, int pos, const int *tok, int T, float *const *lrow)
{
    const int p0 = s->pos;
    s->pos = pos;
    const int rc = fwd(m, s, tok, T, lrow, NULL, 1);
    s->pos = p0;
    return rc;
}

/* DSpark context: the target features of committed positions pos0 .. pos0 + n - 1 through fc and
 * enc_norm (main_x), then every stage's kv_norm(wkv(main_x)), roped, into its window ring */
int ds_draft_inject(const DsModel *m, DsState *s, const float *taps, int n, int pos0)
{
    const int E = m->E, D = m->D, nch = E / CH, G = ds_g.ng, NR2 = m->NR / 2, nf = m->ntarget * E;
    if (n < 1 || n > DS_MAXT || m->L > 3 || !m->is_draft) return -1;
    int elo[DS_MAXG], ehi[DS_MAXG], dlo[DS_MAXG], dhi[DS_MAXG];
    for (int g = 0; g < G; g++) {
        elo[g] = m->fc.lo[g]; ehi[g] = m->fc.hi[g];
        dlo[g] = m->layer[0].wkv.lo[g]; dhi[g] = m->layer[0].wkv.hi[g];
    }
    const uint64_t seq0 = ++s->step * 4096;
    for (int g = 0; g < G; g++) s->sy[g][NGATH].v = 0;
    ptrdiff_t rp_xx[DS_MAXG], rp_kvr[DS_MAXG], rp_ckv[DS_MAXG], rp_cgt[DS_MAXG];
    reps(rp_xx, s, OFF(xx)); reps(rp_kvr, s, OFF(kvr)); reps(rp_ckv, s, OFF(ckv)); reps(rp_cgt, s, OFF(cgt));
#pragma omp parallel
    {
        const int tid = ds_tid();
        const Me me = { ds_g.grp[tid], ds_g.rank[tid], ds_g.nth[ds_g.grp[tid]] };
        const int g = me.g;
        int narr = 0;
        uint64_t seq = seq0;
        double tp_ = 0;
        const int trc = 0, trl = -1;
        const double tr0 = 0;
        GBuf bt[DS_MAXT];
        for (int t = 0; t < n; t++) bt[t] = tview(s, g, t);
#define P(p) DS_P(m, g, p)
        {
            const float *X[DS_MAXT];
            float *Y[DS_MAXT];
            for (int t = 0; t < n; t++) { X[t] = taps + (size_t)t * nf; Y[t] = bt[t].xx; }
            Job jb[1] = { { &m->fc, 0, X, NULL, NULL, Y, NULL, rp_xx } };
            ds_run_jobs(jb, 1, n, &me);
            const size_t bo[1] = { OFF(xx) };
            const int *lo_[1] = { elo }, *hi_[1] = { ehi }, ns_[1] = { n }, st_[1] = { (int)s->ts.xx };
            GATHERV(DSP_PROJ, GA_AO, 1, bo, lo_, hi_, ns_, st_);
        }
        for (int x = 0; x < n * nch; x++)
            if (own(x, n * nch, &me)) {
                const int t = x / nch, c = x % nch;
                bt[t].stE[c] = dotf(bt[t].xx + c * CH, bt[t].xx + c * CH, CH);
            }
        SYNC(DSP_PROJ);
        for (int x = 0; x < n * nch; x++)
            if (own(x, n * nch, &me)) {
                const int t = x / nch, c = x % nch, i0 = c * CH;
                const float iv = 1.0f / sqrtf(red(bt[t].stE, 0, nch) / (float)E + m->eps);
                const float *wn = P(m->enc_norm);
                for (int i = i0; i < i0 + CH; i++) bt[t].xn[i] = bt[t].xx[i] * iv * wn[i];
            }
        SYNC(DSP_PROJ);
        {
            const float *X[DS_MAXT];
            float *Y[3][DS_MAXT];
            for (int t = 0; t < n; t++) { X[t] = bt[t].xn; Y[0][t] = bt[t].kvr; Y[1][t] = bt[t].ckv; Y[2][t] = bt[t].cgt; }
            Job jb[3];
            for (int il = 0; il < m->L; il++) jb[il] = (Job){ &m->layer[il].wkv, 0, X, NULL, NULL, Y[il], NULL, il == 0 ? rp_kvr : il == 1 ? rp_ckv : rp_cgt };
            ds_run_jobs(jb, m->L, n, &me);
            const size_t bo[3] = { OFF(kvr), OFF(ckv), OFF(cgt) };
            const int *lo_[3] = { dlo, dlo, dlo }, *hi_[3] = { dhi, dhi, dhi }, ns_[3] = { n, n, n };
            const int st_[3] = { (int)s->ts.kvr, (int)s->ts.ckv, (int)s->ts.cgt };
            GATHERV(DSP_QKV, GA_PROJ, m->L, bo, lo_, hi_, ns_, st_);
        }
        for (int x = 0; x < n * m->L; x++)
            if (own(x, n * m->L, &me)) {
                const int t = x / m->L, il = x % m->L, p = pos0 + t;
                const float *src = il == 0 ? bt[t].kvr : il == 1 ? bt[t].ckv : bt[t].cgt;
                float *kr = s->gb[g].win[il] + (size_t)(p % s->cap) * D;
                rmsnorm(kr, src, P(m->layer[il].kv_norm), D, m->eps);
                rope_tail(kr, D, NR2, p, m->freqs[0], 1.0f);
            }
        SYNC(DSP_QKV);
#undef P
    }
    return 0;
}

const float *ds_forward(const DsModel *m, DsState *s, int token)
{
    float *lr[1] = { s->logits };
    return ds_forward_n(m, s, &token, 1, lr, NULL) ? NULL : s->logits;
}

void ds_argmax_rows(float *const *rows, int T, int n, int *out)
{
    const int nt = omp_get_max_threads();
    int bi[1024][DS_MAXT];
    float bv[1024][DS_MAXT];
#pragma omp parallel
    {
        const int tid = omp_get_thread_num(), p = omp_get_num_threads();
        for (int t = 0; t < T; t++) {
            const long a = (long)n * tid / p, z = (long)n * (tid + 1) / p;
            int b = (int)a;
            for (long i = a + 1; i < z; i++) if (rows[t][i] > rows[t][b]) b = (int)i;
            bi[tid][t] = b;
            bv[tid][t] = a < z ? rows[t][b] : -INFINITY;
        }
    }
    for (int t = 0; t < T; t++) {
        int b = bi[0][t];
        float v = bv[0][t];
        for (int k = 1; k < nt; k++) if (bv[k][t] > v) { v = bv[k][t]; b = bi[k][t]; }
        out[t] = b;
    }
}
