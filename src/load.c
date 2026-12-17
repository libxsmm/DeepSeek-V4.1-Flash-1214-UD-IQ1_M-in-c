/* SPDX-License-Identifier: Apache-2.0 */
/* load.c - thread groups (one per NUMA node), the GGUF weight loader and the per-group
 * weight slices of the tensor-parallel layout (see forward.c). From the Inkling-2 engine. */
#define _GNU_SOURCE

#include <fcntl.h>
#include <math.h>
#include <numa.h>
#include <numaif.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "ds41.h"
#include "gq.h"
#include "team.h"

/* ------------------------------------------------------------------ groups */
DsGroups ds_g;

void ds_groups_init(void)
{
    static int done;
    if (done) return;
    done = 1;
    const int nth = omp_get_max_threads();
    int node_of[1024];
    const int ng_env = getenv("DS_GROUPS") ? atoi(getenv("DS_GROUPS")) : 0;
    const int flat = ng_env == 1;
#pragma omp parallel
    node_of[omp_get_thread_num()] = flat || numa_available() < 0 ? -1 : numa_node_of_cpu(sched_getcpu());
    /* DS_GROUPS=k >= 2: k equal groups with no NUMA binding (tests group-count invariance) */
    if (ng_env >= 2)
        for (int t = 0; t < nth && t < 1024; t++) node_of[t] = -2 - (int)((long)t * ng_env / nth);
    memset(&ds_g, 0, sizeof ds_g);
    for (int t = 0; t < nth && t < 1024; t++) {
        int g = 0;
        while (g < ds_g.ng && ds_g.node[g] != node_of[t]) g++;
        if (g == ds_g.ng) {
            if (ds_g.ng == DS_MAXG) g = DS_MAXG - 1;
            else { ds_g.node[g] = node_of[t]; ds_g.ng++; }
        }
        ds_g.grp[t] = g;
        ds_g.rank[t] = ds_g.nth[g]++;
    }
    /* DS_GROUP_W=w0,w1,...: percent weights of the groups' slices (a group's share is its thread
     * count times its weight; on GNR the first SNC domain of each socket streams slower) */
    int gw[DS_MAXG];
    for (int g = 0; g < DS_MAXG; g++) gw[g] = 100;
    if (getenv("DS_GROUP_W")) {
        const char *p = getenv("DS_GROUP_W");
        for (int g = 0; g < DS_MAXG && *p; g++) {
            char *e;
            const long v = strtol(p, &e, 10);
            if (e == p) break;
            gw[g] = v < 10 ? 10 : v > 1000 ? 1000 : (int)v;
            p = *e ? e + 1 : e;
        }
    }
    for (int g = 0; g < ds_g.ng; g++) ds_g.wt[g] = ds_g.nth[g] * gw[g];
    for (int g = 0; g < ds_g.ng; g++) ds_g.cum[g + 1] = ds_g.cum[g] + ds_g.wt[g];
    for (int g = 0; g < ds_g.ng; g++)
        if (ds_g.node[g] >= 0) {
            void *p = ds_alloc_node(ds_group_barrier_bytes(), ds_g.node[g]);
            if (p) { memset(p, 0, ds_group_barrier_bytes()); ds_group_barrier_place(g, p); }
        }
    printf("ds41: %d threads in %d group(s):", nth, ds_g.ng);
    for (int g = 0; g < ds_g.ng; g++) printf(" node %d x%d", ds_g.node[g], ds_g.nth[g]);
    printf("\n");
}

void *ds_alloc_node(size_t n, int node)
{
    const size_t a = (size_t)2 << 20, sz = n ? (n + a - 1) / a * a : a;
    void *p = NULL;
    if (posix_memalign(&p, a, sz)) return NULL;
    madvise(p, sz, MADV_HUGEPAGE);
    if (node >= 0) {
        unsigned long mask[16] = { 0 };
        mask[node / 64] |= 1ul << (node % 64);
        if (mbind(p, sz, MPOL_BIND, mask, 1024, 0)) perror("mbind");
    }
    return p;
}

/* pages interleaved over the groups' nodes (the engram table: read by every group) */
static void *alloc_interleave(size_t n)
{
    const size_t a = (size_t)2 << 20, sz = n ? (n + a - 1) / a * a : a;
    void *p = NULL;
    if (posix_memalign(&p, a, sz)) return NULL;
    madvise(p, sz, MADV_HUGEPAGE);
    unsigned long mask[16] = { 0 };
    int any = 0;
    for (int g = 0; g < ds_g.ng; g++)
        if (ds_g.node[g] >= 0) { mask[ds_g.node[g] / 64] |= 1ul << (ds_g.node[g] % 64); any = 1; }
    if (any && mbind(p, sz, MPOL_INTERLEAVE, mask, 1024, 0)) perror("mbind");
    return p;
}

/* ------------------------------------------------------------------ slicing */
/* [lo, hi) of n items for group g by the groups' thread shares */
static void share(int n, int *lo, int *hi)
{
    for (int g = 0; g < ds_g.ng; g++) {
        lo[g] = (int)((long)n * ds_g.cum[g] / ds_g.cum[ds_g.ng]);
        hi[g] = (int)((long)n * ds_g.cum[g + 1] / ds_g.cum[ds_g.ng]);
    }
}

/* every group a full copy on its node */
static void whole(int n, int *lo, int *hi)
{
    for (int g = 0; g < ds_g.ng; g++) { lo[g] = 0; hi[g] = n; }
}

/* ------------------------------------------------------------------ load */
static const DsTensor *find(DsModel *m, const char *name, int optional)
{
    const DsTensor *t = ds_gguf_find(&m->g, name);
    if (!t && !optional) fprintf(stderr, "ds41: missing tensor %s\n", name);
    return t;
}

static int check(const DsTensor *t, int64_t ne0, int64_t ne1, int64_t ne2)
{
    if (t->ne[0] != ne0 || t->ne[1] != ne1 || t->ne[2] != ne2 || t->ne[3] != 1) {
        fprintf(stderr, "ds41: %s has shape [%lld %lld %lld %lld], want [%lld %lld %lld]\n", t->name,
                (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3],
                (long long)ne0, (long long)ne1, (long long)ne2);
        return -1;
    }
    if (t->nbytes < 0) { fprintf(stderr, "ds41: %s: unsupported type %d\n", t->name, t->type); return -1; }
    return 0;
}

/* byte ranges of tensors not yet read, each feeding one matrix; load_flush reads them all at once */
#define MAXPEND 8192
static struct { DsMat *w; const DsTensor *t; int64_t off; size_t nbytes; int half; } pend[MAXPEND];
static int npend;

static int add_pend(DsModel *m, DsMat *w, const DsTensor *t, int64_t off, size_t nbytes, int half)
{
    if (npend == MAXPEND) { fprintf(stderr, "ds41: too many tensors\n"); return -1; }
    pend[npend].w = w;
    pend[npend].t = t;
    pend[npend].off = off;
    pend[npend].nbytes = nbytes;
    pend[npend].half = half;
    npend++;
    m->bytes += nbytes;
    return 0;
}

/* Allocate matrix w: `out` rows of `in` weights x nexp; group g gets rows [lo[g], hi[g]) (lo == NULL:
 * one unsplit copy; interleave: that copy's pages over the groups' nodes). With pair (out = 2F), the
 * units are f in [0, F) and each f brings gate row f and up row f. */
static int alloc_mat(DsMat *w, int type, int in, int out, int nexp, const int *lo, const int *hi, int pair, int interleave)
{
    if (!ds_row_bytes(type, in)) { fprintf(stderr, "ds41: type %s has no kernel for rows of %d\n", ds_type_name(type), in); return -1; }
    memset(w, 0, sizeof *w);
    w->type = type; w->in = in; w->out = out; w->nexp = nexp;
    w->pair = pair ? out / 2 : 0;
    w->rb = ds_row_bytes(type, in);
    w->ng = lo ? ds_g.ng : 1;
    for (int g = 0; g < w->ng; g++) {
        w->lo[g] = lo ? lo[g] : 0;
        w->hi[g] = lo ? hi[g] : (pair ? out / 2 : out);
        const int node = lo && ds_g.node[g] >= 0 ? ds_g.node[g] : -1;
        const size_t sz = (size_t)ds_mat_rows(w, g) * w->rb * nexp;
        w->gp[g] = (unsigned char *)(interleave ? alloc_interleave(sz) : ds_alloc_node(sz, node));
        if (!w->gp[g]) return -1;
    }
    return 0;
}

static int load_mat(DsModel *m, DsMat *w, const char *name, int in, int out, int nexp, const int *lo, const int *hi)
{
    const DsTensor *t = find(m, name, 0);
    if (!t || check(t, in, out, nexp) || alloc_mat(w, t->type, in, out, nexp, lo, hi, 0, 0)) return -1;
    return add_pend(m, w, t, t->off, (size_t)t->nbytes, 0);
}

/* gate and up tensors [in, F, nexp] of the same type into one pair-interleaved matrix */
static int load_pair(DsModel *m, DsMat *w, const char *gname, const char *uname, int in, int F, int nexp,
                     const int *lo, const int *hi)
{
    const DsTensor *tg = find(m, gname, 0), *tu = find(m, uname, 0);
    if (!tg || !tu || check(tg, in, F, nexp) || check(tu, in, F, nexp)) return -1;
    if (tg->type != tu->type) { fprintf(stderr, "ds41: %s and %s differ in type\n", gname, uname); return -1; }
    if (alloc_mat(w, tg->type, in, 2 * F, nexp, lo, hi, 1, 0)) return -1;
    return add_pend(m, w, tg, tg->off, (size_t)tg->nbytes, 0) || add_pend(m, w, tu, tu->off, (size_t)tu->nbytes, 1);
}

/* Read every pending range in one parallel pass: fixed-size chunks of all ranges spread over all
 * threads (many reads in flight on NFS), each row copied to every group whose slice holds it. */
#define LCHUNK ((size_t)8 << 20)
static int load_flush(DsModel *m)
{
    const double t0 = ds_now();
    size_t nb = 0, *cum = (size_t *)malloc(sizeof(size_t) * (npend + 1));
    cum[0] = 0;
    for (int i = 0; i < npend; i++) {
        nb += pend[i].nbytes;
        cum[i + 1] = cum[i] + (pend[i].nbytes + LCHUNK - 1) / LCHUNK;
    }
    int bad = 0;
#pragma omp parallel reduction(| : bad)
    {
        unsigned char *buf = (unsigned char *)malloc(LCHUNK);
#pragma omp for schedule(dynamic, 1)
        for (size_t ci = 0; ci < cum[npend]; ci++) {
            int i = 0;
            while (ci >= cum[i + 1]) i++;
            const DsMat *w = pend[i].w;
            const size_t total = pend[i].nbytes, b0 = (ci - cum[i]) * LCHUNK;
            const size_t n = total - b0 < LCHUNK ? total - b0 : LCHUNK;
            if (!buf || ds_gguf_read(&m->g, pend[i].t->shard, pend[i].off + (int64_t)b0, (int64_t)n, buf)) { bad = 1; continue; }
            const size_t rpe = w->pair ? (size_t)w->pair : (size_t)w->out;
            size_t row = b0 / w->rb;
            for (size_t p = row * w->rb; p < b0 + n; row++, p += w->rb) {
                const int e = (int)(row / rpe), u = (int)(row % rpe), half = pend[i].half;
                /* a row may straddle the chunk boundary: copy the part inside this chunk */
                const size_t s0 = p < b0 ? b0 - p : 0, s1 = p + w->rb > b0 + n ? b0 + n - p : w->rb;
                for (int g = 0; g < w->ng; g++) {
                    if (u < w->lo[g] || u >= w->hi[g]) continue;
                    const size_t lr = w->pair ? 2 * (size_t)(u - w->lo[g]) + (size_t)half : (size_t)(u - w->lo[g]);
                    unsigned char *dst = w->gp[g] + ((size_t)e * ds_mat_rows(w, g) + lr) * w->rb;
                    memcpy(dst + s0, buf + (p + s0 - b0), s1 - s0);
                }
            }
        }
        free(buf);
    }
    const double t1 = ds_now();
    printf("ds41: %d tensor ranges, %.2f GB in %.1f s (%.2f GB/s)\n", npend, nb / 1e9, t1 - t0, nb / 1e9 / (t1 - t0));
    free(cum);
    npend = 0;
    if (bad) fprintf(stderr, "ds41: weight read failed\n");
    return bad ? -1 : 0;
}

/* Small tensors (norms, hyper-connection mixes, sinks, engram gates, expert bias) go to one arena,
 * dequantized to fp32; after loading it is copied to every group's node and forward reads them
 * through DS_P(m, g, ptr). */
static char *arena;
static size_t arena_used, arena_cap;

static float *load_f32(DsModel *m, const char *name, int64_t ne0, int64_t ne1, int optional)
{
    const DsTensor *t = find(m, name, optional);
    if (!t) return NULL;
    if (check(t, ne0, ne1, 1)) return NULL;
    const size_t sz = ((size_t)(ne0 * ne1) * sizeof(float) + 63) / 64 * 64;
    if (arena_used + sz > arena_cap) { fprintf(stderr, "ds41: small-tensor arena full\n"); return NULL; }
    void *raw = malloc((size_t)t->nbytes);
    float *f = (float *)(arena + arena_used);
    if (!raw || ds_gguf_read(&m->g, t->shard, t->off, t->nbytes, raw)) { free(raw); return NULL; }
    ds_dequant(t->type, raw, f, ne0 * ne1);
    free(raw);
    arena_used += sz;
    m->bytes += (size_t)t->nbytes;
    return f;
}

#define LF(dst, name, n0, n1) do { if (!((dst) = load_f32(m, name, n0, n1, 0))) return -1; } while (0)

static const DsKv *arr(const DsGguf *g, const char *key, int64_t minlen)
{
    char full[192];
    snprintf(full, sizeof full, "%s.%s", g->arch, key);
    const DsKv *v = ds_gguf_kv(g, full);
    if (!v || v->vt != DS_GV_ARR || !v->a || v->na < minlen) return NULL;
    return v;
}

static int in_arr(const DsKv *a, int x)
{
    for (int64_t i = 0; a && i < a->na; i++) if (a->a[i] == x) return 1;
    return 0;
}

/* rope frequencies of the attention (ratio 0: base, no YaRN) and compressed layers (YaRN) */
static float *rope_freqs(const DsModel *m, int yarn)
{
    const int n = m->NR;
    const double base = yarn ? m->comp_base : m->base;
    float *f = (float *)malloc(sizeof(float) * (size_t)(n / 2));
    double low = 0, high = 0;
    if (yarn) {
        const double cl = n * log(m->yorig / (m->bfast * 2 * M_PI)) / (2 * log(base));
        const double ch = n * log(m->yorig / (m->bslow * 2 * M_PI)) / (2 * log(base));
        low = floor(cl) > 0 ? floor(cl) : 0;
        high = ceil(ch) < n - 1 ? ceil(ch) : n - 1;
    }
    for (int i = 0; i < n / 2; i++) {
        double fr = 1.0 / pow(base, (double)(2 * i) / n);
        if (yarn) {
            double ramp = (i - low) / (high - low > 1e-3 ? high - low : 1e-3);
            ramp = ramp < 0 ? 0 : ramp > 1 ? 1 : ramp;
            const double smooth = 1 - ramp;
            fr = fr / m->yf * (1 - smooth) + fr * smooth;
        }
        f[i] = (float)fr;
    }
    return f;
}

/* every layer's matrices and small tensors, sliced over the groups */
static int load_layers(DsModel *m)
{
    const int E = m->E, H = m->H, D = m->D, QL = m->QL, G = ds_g.ng;
    int qlo[DS_MAXG], qhi[DS_MAXG], alo[DS_MAXG], ahi[DS_MAXG], dlo[DS_MAXG], dhi[DS_MAXG], ilo[DS_MAXG], ihi[DS_MAXG];
    int iqlo[DS_MAXG], iqhi[DS_MAXG], olo[DS_MAXG], ohi[DS_MAXG], elo[DS_MAXG], ehi[DS_MAXG], nlo[DS_MAXG], nhi[DS_MAXG];
    int flo[DS_MAXG], fhi[DS_MAXG], klo[DS_MAXG], khi[DS_MAXG], wlo[DS_MAXG], whi[DS_MAXG];
    for (int gg = 0; gg < G; gg++) { qlo[gg] = m->h0[gg] * D; qhi[gg] = m->h1[gg] * D; }
    share(QL, alo, ahi);
    share(D, dlo, dhi);
    share(m->IH, ilo, ihi);
    share(m->IH * m->ID, iqlo, iqhi);
    share(m->OL, olo, ohi);
    share(E, elo, ehi);
    share(m->NE, nlo, nhi);
    share(m->F, flo, fhi);
    share(E * (DS_HC + 1), klo, khi);
    whole(m->ID, wlo, whi);
    const int HDG = H / m->G * D;
    for (int il = 0; il < m->L; il++) {
        DsLayer *l = &m->layer[il];
        char n[160], n2[160];
#define NM(s) (snprintf(n, sizeof n, "blk.%d.%s", il, s), n)
#define NM2(s) (snprintf(n2, sizeof n2, "blk.%d.%s", il, s), n2)
        if (load_mat(m, &l->wq_a, NM("attn_q_a.weight"), E, QL, 1, alo, ahi) ||
            load_mat(m, &l->wq_b, NM("attn_q_b.weight"), QL, H * D, 1, qlo, qhi) ||
            load_mat(m, &l->wkv, NM("attn_kv.weight"), E, D, 1, dlo, dhi) ||
            load_mat(m, &l->wo_b, NM("attn_output_b.weight"), m->G * m->OL, E, 1, elo, ehi) ||
            load_mat(m, &l->router, NM("ffn_gate_inp.weight"), E, m->NE, 1, nlo, nhi) ||
            load_pair(m, &l->gate_up, NM("ffn_gate_exps.weight"), NM2("ffn_up_exps.weight"), E, m->F, m->NE, flo, fhi) ||
            load_mat(m, &l->down, NM("ffn_down_exps.weight"), m->F, E, m->NE, elo, ehi) ||
            load_pair(m, &l->sh_gu, NM("ffn_gate_shexp.weight"), NM2("ffn_up_shexp.weight"), E, m->F, 1, flo, fhi) ||
            load_mat(m, &l->sh_down, NM("ffn_down_shexp.weight"), m->F, E, 1, elo, ehi))
            return -1;
        /* the grouped low-rank output: o-group k is rows [k OL, (k + 1) OL) of one [H D / G, G OL] tensor */
        const DsTensor *ta = find(m, NM("attn_output_a.weight"), 0);
        if (!ta || check(ta, HDG, (int64_t)m->G * m->OL, 1)) return -1;
        for (int k = 0; k < m->G; k++) {
            if (alloc_mat(&l->wo_a[k], ta->type, HDG, m->OL, 1, olo, ohi, 0, 0)) return -1;
            const size_t rb = l->wo_a[k].rb;
            if (add_pend(m, &l->wo_a[k], ta, ta->off + (int64_t)((size_t)k * m->OL * rb), (size_t)m->OL * rb, 0)) return -1;
        }
        if (l->kv_src == il) {
            if (load_mat(m, &l->cwkv, NM("attn_compressor_kv.weight"), E, D, 1, dlo, dhi) ||
                (l->ratio > 1 && load_mat(m, &l->cwgate, NM("attn_compressor_gate.weight"), E, D, 1, dlo, dhi)) ||
                load_mat(m, &l->iwk, NM("indexer.attn_k.weight"), D, m->ID, 1, wlo, whi))
                return -1;
            LF(l->cnorm, NM("attn_compressor_norm.weight"), D, 1);
            LF(l->iknorm, NM("indexer.k_norm.weight"), m->ID, 1);
        }
        if (l->topk_src == il) {
            if (load_mat(m, &l->iwq, NM("indexer.attn_q_b.weight"), QL, m->IH * m->ID, 1, iqlo, iqhi) ||
                load_mat(m, &l->iproj, NM("indexer.proj.weight"), E, m->IH, 1, ilo, ihi))
                return -1;
        }
        if (l->engram >= 0) {
            if (load_mat(m, &l->ekv, NM("engram_kv.weight"), m->ecols * m->pd, E * (DS_HC + 1), 1, klo, khi)) return -1;
            LF(l->egate, NM("engram_gate.weight"), E, DS_HC);
        }
        LF(l->attn_norm, NM("attn_norm.weight"), E, 1);
        LF(l->q_norm, NM("attn_q_a_norm.weight"), QL, 1);
        LF(l->kv_norm, NM("attn_kv_a_norm.weight"), D, 1);
        LF(l->sinks, NM("attn_sinks.weight"), H, 1);
        LF(l->hc_attn_fn, NM("hc_attn_fn.weight"), DS_HC * E, DS_MIX);
        LF(l->hc_attn_base, NM("hc_attn_base.weight"), DS_MIX, 1);
        LF(l->hc_attn_scale, NM("hc_attn_scale.weight"), 3, 1);
        LF(l->hc_ffn_fn, NM("hc_ffn_fn.weight"), DS_HC * E, DS_MIX);
        LF(l->hc_ffn_base, NM("hc_ffn_base.weight"), DS_MIX, 1);
        LF(l->hc_ffn_scale, NM("hc_ffn_scale.weight"), 3, 1);
        LF(l->ffn_norm, NM("ffn_norm.weight"), E, 1);
        LF(l->probs_b, NM("exp_probs_b.bias"), m->NE, 1);
#undef NM
#undef NM2
    }
    return 0;
}

/* routed expert matrices into the engine's repacked layouts (ds_repack); DS_REPACK bits: 1 IQ1_S,
 * 2 IQ2_XXS (default 3; 0 keeps ggml's) */
static void repack(DsModel *m)
{
    const int rp = getenv("DS_REPACK") ? atoi(getenv("DS_REPACK")) : 3;
    if (!rp) return;
    for (int il = 0; il < m->L; il++) {
        DsMat *ws[2] = { &m->layer[il].gate_up, &m->layer[il].down };
        for (int k = 0; k < 2; k++) {
            DsMat *w = ws[k];
            if (!(w->type == DS_IQ1_S && (rp & 1)) && !(w->type == DS_IQ2_XXS && (rp & 2))) continue;
            const int t0 = w->type;
            int t1 = t0;
            for (int g = 0; g < w->ng; g++) {
                const size_t bb = ds_row_bytes(t0, DS_QK), nb = (size_t)ds_mat_rows(w, g) * w->rb * (size_t)w->nexp / bb;
                const long nch = (long)((nb + 16383) / 16384);
                unsigned char *p = w->gp[g];
#pragma omp parallel for schedule(dynamic, 1)
                for (long c = 0; c < nch; c++) {
                    const size_t b0 = nb * (size_t)c / (size_t)nch, b1 = nb * (size_t)(c + 1) / (size_t)nch;
                    int tt = t0;
                    ds_repack(&tt, p + b0 * bb, (b1 - b0) * bb);
                }
            }
            ds_repack(&t1, NULL, 0);
            w->type = t1;
        }
    }
}

/* hc mix weights [DS_MIX][DS_HC E] to chunk-major [DS_HC E / 256][DS_MIX][256]: one chunk's rows contiguous */
static void mix_chunk_major(float *fn, int fin)
{
    float *t = (float *)malloc(sizeof(float) * (size_t)fin * DS_MIX);
    for (int c = 0; c < fin / 256; c++)
        for (int k = 0; k < DS_MIX; k++) memcpy(t + ((size_t)c * DS_MIX + k) * 256, fn + (size_t)k * fin + (size_t)c * 256, 256 * sizeof(float));
    memcpy(fn, t, sizeof(float) * (size_t)fin * DS_MIX);
    free(t);
}

/* read every pending range, then a node-local copy of the small-tensor arena per group */
static int finish(DsModel *m)
{
    if (load_flush(m)) return -1;
    repack(m);
    for (int il = 0; il < m->L; il++) {
        if (m->layer[il].hc_attn_fn) mix_chunk_major(m->layer[il].hc_attn_fn, DS_HC * m->E);
        if (m->layer[il].hc_ffn_fn) mix_chunk_major(m->layer[il].hc_ffn_fn, DS_HC * m->E);
    }
    for (int gg = 0; gg < ds_g.ng; gg++) {
        char *rep = (char *)ds_alloc_node(arena_used, ds_g.node[gg]);
        if (!rep) return -1;
        memcpy(rep, arena, arena_used);
        m->sp_off[gg] = rep - arena;
    }
    return 0;
}

int ds_model_load(DsModel *m, const char *path)
{
    memset(m, 0, sizeof *m);
    ds_gq_init();
    ds_groups_init();
    if (ds_gguf_open(&m->g, path)) return -1;
    DsGguf *g = &m->g;
    /* DS_DROP_CACHE=1: evict the shards from the page cache, for cold-load measurements */
    if (getenv("DS_DROP_CACHE") && atoi(getenv("DS_DROP_CACHE")) > 0)
        for (int i = 0; i < g->nshard; i++) posix_fadvise(g->fd[i], 0, 0, POSIX_FADV_DONTNEED);
    if (strcmp(g->arch, "deepseek41")) { fprintf(stderr, "ds41: architecture '%s', want deepseek41\n", g->arch); return -1; }
#define NUM(k, d) ds_gguf_num(g, k, d)
    m->L = (int)NUM("block_count", 0);
    m->E = (int)NUM("embedding_length", 0);
    m->H = (int)NUM("attention.head_count", 0);
    m->D = (int)NUM("attention.key_length", 0);
    m->NR = (int)NUM("rope.dimension_count", 0);
    m->QL = (int)NUM("attention.q_lora_rank", 0);
    m->G = (int)NUM("attention.output_group_count", 0);
    m->OL = (int)NUM("attention.output_lora_rank", 0);
    m->NE = (int)NUM("expert_count", 0);
    m->K = (int)NUM("expert_used_count", 0);
    m->F = (int)NUM("expert_feed_forward_length", 0);
    m->IH = (int)NUM("attention.indexer.head_count", 0);
    m->ID = (int)NUM("attention.indexer.key_length", 0);
    m->topk = (int)NUM("attention.indexer.top_k", 0);
    m->swa = (int)NUM("attention.sliding_window", 0);
    m->cand_src = (int)NUM("attention.indexer.candidate_source_layer", -1);
    m->cand_blocks = (int)NUM("attention.indexer.candidate_top_k_blocks", 0);
    m->cand_bs = (int)NUM("attention.indexer.candidate_block_size", 0);
    m->iters = (int)NUM("hyper_connection.sinkhorn_iterations", 0);
    m->eps = (float)NUM("attention.layer_norm_rms_epsilon", 0);
    m->hc_eps = (float)NUM("hyper_connection.epsilon", 0);
    m->wscale = (float)NUM("expert_weights_scale", 1.0);
    m->wnorm = (int)NUM("expert_weights_norm", 0);
    m->base = (float)NUM("rope.freq_base", 10000);
    m->comp_base = (float)NUM("attention.compress_rope_freq_base", 0);
    m->yf = (float)NUM("rope.scaling.factor", 1);
    m->yorig = (int)NUM("rope.scaling.original_context_length", 0);
    m->bfast = (float)NUM("rope.scaling.yarn_beta_fast", 32);
    m->bslow = (float)NUM("rope.scaling.yarn_beta_slow", 1);
    const int HC = (int)NUM("hyper_connection.count", 0);
    const DsKv *ratios = arr(g, "attention.compress_ratios", m->L), *kvs = arr(g, "attention.kv_source_layers", 0);
    const DsKv *idxs = arr(g, "attention.indexer.source_layers", 0), *ce = arr(g, "swiglu_clamp_exp", m->L);
    const DsKv *cs = arr(g, "swiglu_clamp_shexp", m->L);
    if (m->L <= 0 || m->L > DS_MAXL || m->E <= 0 || m->E % 256 || m->H <= 0 || m->D <= 0 || m->D % 64 || m->NR <= 0 ||
        m->NR > m->D || m->NR % 2 || m->QL % 256 || m->G <= 0 || m->G > 8 || m->H % m->G || (m->H / m->G * m->D) % 256 ||
        m->OL <= 0 || m->NE <= 0 || m->NE > 1024 || m->K <= 0 || m->K > DS_MAX_TOPK || m->K > m->NE ||
        m->F <= 0 || m->F % 256 || m->IH <= 0 || m->ID <= 0 || m->ID % 64 || m->ID < m->NR || m->topk <= 0 || m->swa <= 0 ||
        m->iters < 1 || m->eps <= 0 || HC != DS_HC || !ratios || !kvs || !idxs || !ce || m->comp_base <= 0 || m->yorig <= 0) {
        fprintf(stderr, "ds41: metadata does not describe a usable deepseek41 model\n");
        return -1;
    }
    const int E = m->E, H = m->H, D = m->D, QL = m->QL, G = ds_g.ng;
    m->layer = (DsLayer *)calloc((size_t)m->L, sizeof(DsLayer));
    if (!m->layer) return -1;
    /* each compressed layer reads the KV / top-k of the latest source layer at or before it */
    int lk = -1, li = -1;
    for (int il = 0; il < m->L; il++) {
        DsLayer *l = &m->layer[il];
        l->ratio = (int)ratios->a[il];
        lk = in_arr(kvs, il) ? il : lk;
        li = in_arr(idxs, il) ? il : li;
        l->kv_src = l->topk_src = -1;
        l->engram = -1;
        l->clamp_e = (float)ce->af[il];
        l->clamp_s = cs ? (float)cs->af[il] : l->clamp_e;
        if (l->ratio < 0 || l->ratio > 2) { fprintf(stderr, "ds41: layer %d compress ratio %d\n", il, l->ratio); return -1; }
        if (l->ratio) {
            if (lk < 0 || li < lk || m->layer[lk].ratio != l->ratio || m->layer[li].ratio != l->ratio) {
                fprintf(stderr, "ds41: layer %d: ratio %d without a matching kv / index source\n", il, l->ratio);
                return -1;
            }
            l->kv_src = lk;
            l->topk_src = li;
        }
    }
    if (m->cand_src >= m->L || (m->cand_src >= 0 && (m->layer[m->cand_src].topk_src != m->cand_src || m->cand_bs <= 0 || m->cand_blocks <= 0))) {
        fprintf(stderr, "ds41: invalid candidate selection\n");
        return -1;
    }
    /* engram: hash constants of every module back to back */
    const DsKv *el = arr(g, "ple.layers", 0);
    if (el && el->na > 0) {
        m->ne = (int)el->na;
        m->ngram = (int)NUM("ple.ngram_size", 0);
        m->nhg = (int)NUM("ple.heads_per_ngram", 0);
        m->pd = (int)NUM("embedding_length_per_layer_input", 0);
        m->ecols = (m->ngram - 1) * m->nhg;
        const DsKv *mu = arr(g, "ple.layer_multipliers", (int64_t)m->ne * m->ngram), *of = arr(g, "ple.head_offsets", (int64_t)m->ne * m->ecols);
        const DsKv *pr = arr(g, "ple.head_vocab_sizes", (int64_t)m->ne * m->ecols), *tm = arr(g, "engram.token_map", 1);
        const int pad = (int)NUM("engram.pad_token_id", 2);
        if (m->ngram < 2 || m->ngram > DS_MAXNG || m->ecols > DS_MAXEH || m->pd % 256 || !mu || !of || !pr || !tm ||
            m->ne * m->ngram > DS_MAXL * DS_MAXNG || pad < 0 || pad >= tm->na) {
            fprintf(stderr, "ds41: engram metadata is inconsistent\n");
            return -1;
        }
        for (int i = 0; i < m->ne * m->ngram; i++) m->emult[i] = (uint64_t)mu->a[i];
        int64_t nrows = 0;
        for (int i = 0; i < m->ne * m->ecols; i++) {
            if (pr->a[i] < 2 || of->a[i] < 0 || of->a[i] + pr->a[i] > INT32_MAX) { fprintf(stderr, "ds41: engram bucket range\n"); return -1; }
            m->eprime[i] = (uint32_t)pr->a[i];
            m->eoff[i] = (uint32_t)of->a[i];
            if (of->a[i] + pr->a[i] > nrows) nrows = of->a[i] + pr->a[i];
        }
        m->ntmap = (int)tm->na;
        m->tmap = (int32_t *)malloc(sizeof(int32_t) * (size_t)m->ntmap);
        for (int i = 0; i < m->ntmap; i++) m->tmap[i] = (int32_t)tm->a[i];
        m->pad = m->tmap[pad];
        for (int e = 0; e < m->ne; e++) {
            const int il = (int)el->a[e];
            if (il < 0 || il >= m->L || (e && il <= el->a[e - 1])) { fprintf(stderr, "ds41: engram layer %d\n", il); return -1; }
            m->layer[il].engram = e;
        }
        const DsTensor *t = find(m, "per_layer_token_embd.weight", 0);
        if (!t || t->ne[0] != m->pd || t->ne[1] < nrows || t->nbytes < 0) { fprintf(stderr, "ds41: engram table\n"); return -1; }
        if (alloc_mat(&m->etab, t->type, m->pd, (int)t->ne[1], 1, NULL, NULL, 0, 1) || add_pend(m, &m->etab, t, t->off, (size_t)t->nbytes, 0))
            return -1;
    }
    const DsKv *tl = arr(g, "dspark.target_layers", 0);
    for (int i = 0; tl && i < tl->na && i < 8; i++) m->target[m->ntarget++] = (int)tl->a[i];
    const DsTensor *tout = find(m, "output.weight", 0);
    if (!tout) return -1;
    m->nv = (int)tout->ne[1];
    if (G > H) { fprintf(stderr, "ds41: %d groups but only %d heads\n", G, H); return -1; }
    /* heads by thread count (largest remainder): GNR SNC nodes have 42 or 43 cores */
    {
        int nh[DS_MAXG], left = H;
        for (int gg = 0; gg < G; gg++) { nh[gg] = (int)((long)H * ds_g.wt[gg] / ds_g.cum[G]); left -= nh[gg]; }
        while (left-- > 0) {
            int best = 0;
            long br = -1;
            for (int gg = 0; gg < G; gg++) {
                const long rem = (long)H * ds_g.wt[gg] - (long)nh[gg] * ds_g.cum[G];
                if (rem > br) { br = rem; best = gg; }
            }
            nh[best]++;
        }
        for (int gg = 0; gg < G; gg++) { m->h0[gg] = gg ? m->h1[gg - 1] : 0; m->h1[gg] = m->h0[gg] + nh[gg]; }
    }
    int vlo[DS_MAXG], vhi[DS_MAXG];
    share(m->nv, vlo, vhi);
    arena_cap = (size_t)512 << 20;
    arena = (char *)malloc(arena_cap);
    arena_used = 0;
    m->freqs[0] = rope_freqs(m, 0);
    m->freqs[1] = m->freqs[2] = rope_freqs(m, 1);
    if (load_mat(m, &m->embd, "token_embd.weight", E, m->nv, 1, NULL, NULL) ||
        load_mat(m, &m->out, "output.weight", E, m->nv, 1, vlo, vhi))
        return -1;
    LF(m->out_norm, "output_norm.weight", E, 1);
    if (load_layers(m)) return -1;
    if (finish(m)) return -1;
    printf("ds41: %s | layers %d E %d heads %d x %d (rope %d) q_lora %d o %dx%d | experts %d top%d ff %d | swa %d topk %d | "
           "engram %d x %d cols | vocab %d | %.2f GB\n", g->arch, m->L, E, H, D, m->NR, QL, m->G, m->OL, m->NE, m->K, m->F,
           m->swa, m->topk, m->ne, m->ecols, m->nv, m->bytes / 1e9);
    return 0;
}

int ds_draft_load(DsModel *m, const DsModel *t, const char *path)
{
    memset(m, 0, sizeof *m);
    if (ds_gguf_open(&m->g, path)) return -1;
    DsGguf *g = &m->g;
    if (strcmp(g->arch, "dflash")) { fprintf(stderr, "ds41: draft architecture '%s', want dflash\n", g->arch); return -1; }
    m->is_draft = 1;
    m->L = (int)NUM("block_count", 0);
    m->E = (int)NUM("embedding_length", 0);
    m->H = (int)NUM("attention.head_count", 0);
    m->D = (int)NUM("attention.key_length", 0);
    m->NR = (int)NUM("rope.dimension_count", 0);
    m->QL = (int)NUM("attention.q_lora_rank", 0);
    m->G = (int)NUM("attention.output_group_count", 0);
    m->OL = (int)NUM("attention.output_lora_rank", 0);
    m->NE = (int)NUM("expert_count", 0);
    m->K = (int)NUM("expert_used_count", 0);
    m->F = (int)NUM("expert_feed_forward_length", 0);
    m->swa = (int)NUM("attention.sliding_window", 0);
    m->iters = (int)NUM("hyper_connection.sinkhorn_iterations", 0);
    m->eps = (float)NUM("attention.layer_norm_rms_epsilon", 0);
    m->hc_eps = (float)NUM("hyper_connection.epsilon", 0);
    m->wscale = (float)NUM("expert_weights_scale", 1.0);
    m->wnorm = (int)NUM("expert_weights_norm", 0);
    m->base = (float)NUM("rope.freq_base", 10000);
    m->block = (int)NUM("block_size", 0);
    m->noise = (int)ds_gguf_num(&t->g, "dspark.noise_token_id", -1);
    m->topk = DS_MAXT;   /* attention key chunks: window + block */
    m->cand_src = -1;
    const DsKv *ce = arr(g, "swiglu_clamp_exp", m->L), *cs = arr(g, "swiglu_clamp_shexp", m->L), *ratios = arr(g, "attention.compress_ratios", m->L);
    const DsKv *tl = arr(g, "target_layers", 1);
    if (m->L <= 0 || m->L > DS_MAXL || m->E != t->E || m->H != t->H || m->D != t->D || m->NR != t->NR || m->QL != t->QL ||
        m->G != t->G || m->OL != t->OL || m->K <= 0 || m->K > DS_MAX_TOPK || m->NE < m->K || m->F % 256 || m->swa <= 0 ||
        m->iters < 1 || m->eps <= 0 || m->block < 2 || m->noise < 0 || m->noise >= t->nv || !ce || !tl ||
        (int)NUM("hyper_connection.count", 0) != DS_HC) {
        fprintf(stderr, "ds41: draft metadata does not match the target\n");
        return -1;
    }
    for (int i = 0; i < tl->na && i < 8; i++) m->target[m->ntarget++] = (int)tl->a[i];
    if (m->ntarget != t->ntarget) { fprintf(stderr, "ds41: draft target layers differ from the target's\n"); return -1; }
    m->layer = (DsLayer *)calloc((size_t)m->L, sizeof(DsLayer));
    if (!m->layer) return -1;
    for (int il = 0; il < m->L; il++) {
        DsLayer *l = &m->layer[il];
        if (ratios && ratios->a[il]) { fprintf(stderr, "ds41: draft layer %d is compressed\n", il); return -1; }
        l->kv_src = l->topk_src = l->engram = -1;
        l->clamp_e = (float)ce->af[il];
        l->clamp_s = cs ? (float)cs->af[il] : l->clamp_e;
    }
    m->nv = t->nv;
    m->embd = t->embd;
    m->out = t->out;
    memcpy(m->h0, t->h0, sizeof m->h0);
    memcpy(m->h1, t->h1, sizeof m->h1);
    m->freqs[0] = m->freqs[1] = m->freqs[2] = rope_freqs(m, 0);
    arena_cap = (size_t)128 << 20;
    arena = (char *)malloc(arena_cap);
    arena_used = 0;
    int elo[DS_MAXG], ehi[DS_MAXG], vlo[DS_MAXG], vhi[DS_MAXG];
    share(m->E, elo, ehi);
    share(m->nv, vlo, vhi);
    const DsTensor *w1 = find(m, "markov_w1.weight", 0);
    if (!w1) return -1;
    const int MR = (int)w1->ne[0];
    if (load_mat(m, &m->fc, "fc.weight", m->ntarget * m->E, m->E, 1, elo, ehi) ||
        load_mat(m, &m->mk1, "markov_w1.weight", MR, m->nv, 1, NULL, NULL) ||
        load_mat(m, &m->mk2, "markov_w2.weight", MR, m->nv, 1, vlo, vhi))
        return -1;
    if (!(m->out_norm = load_f32(m, "output_norm.weight", m->E, 1, 0)) ||
        !(m->enc_norm = load_f32(m, "enc.output_norm.weight", m->E, 1, 0)))
        return -1;
    m->conf = load_f32(m, "conf_proj.weight", m->E + MR, 1, 1);
    if (load_layers(m) || finish(m)) return -1;
    printf("ds41: draft %s | %d stages, experts %d top%d, block %d, noise %d, markov rank %d | %.2f GB\n", g->arch, m->L,
           m->NE, m->K, m->block, m->noise, MR, m->bytes / 1e9);
    return 0;
}

void ds_model_free(DsModel *m)
{
    /* process-lifetime weights; only the file handles are released */
    ds_gguf_close(&m->g);
}
