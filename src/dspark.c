/* SPDX-License-Identifier: Apache-2.0 */
/* dspark.c - the DSpark drafter of DeepSeek-V4.1 (GGUF arch "dflash", DeepSeek's mtp.0..2; the
 * Kimi K3 k3_dspark / Inkling-2 design): three full DSV4.1 stages (hyper-connections, window
 * attention, 128-expert MoE) on a block [anchor, noise, ...] that sees the committed window
 * through K rows injected from the target's features (mean of the hc copies of layers 37-39,
 * fc + enc_norm, each stage's wkv), then the target's lm_head under the draft's output norm and a
 * Markov head: draft k = argmax(logits_k + W2 W1[token k-1]), a chain from the anchor.
 * The stages run on the target's group machinery (ds_forward_block); drafts are only proposals,
 * the verify sweep decides, so the output stays the target's greedy decode. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dspark.h"
#include "gq.h"
#include "par.h"
#include "team.h"

struct DsDraft {
    DsModel m;
    DsState *s;
    float *rows, *bias;
    long blocks, drafted;
    double t_ctx, t_draft;
};

DsDraft *ds_draft_open(const DsModel *t, const char *path, int ctx)
{
    DsDraft *d = (DsDraft *)calloc(1, sizeof *d);
    if (!d || ds_draft_load(&d->m, t, path)) return NULL;
    /* full-context window slack: the injected rows of every committed position stay (free rewinds) */
    if (!(d->s = ds_state_new_slack(&d->m, ctx + DS_MAXT, ctx))) return NULL;
    d->rows = (float *)ds_alloc_node(sizeof(float) * (size_t)DS_MAXT * d->m.nv, -1);
    d->bias = (float *)ds_alloc_node(sizeof(float) * (size_t)d->m.nv, -1);
    return d->rows && d->bias ? d : NULL;
}

int ds_draft_block(const DsDraft *d) { return d->m.block; }

void ds_draft_stats(const DsDraft *d, long *blocks, long *drafted, double *t_ctx, double *t_draft)
{
    *blocks = d->blocks; *drafted = d->drafted; *t_ctx = d->t_ctx; *t_draft = d->t_draft;
}

int ds_draft_context(DsDraft *d, const float *taps, int n, int pos0)
{
    const double a = ds_now();
    for (int i = 0; i < n; i += DS_MAXT) {
        const int k = n - i < DS_MAXT ? n - i : DS_MAXT;
        if (ds_draft_inject(&d->m, d->s, taps + (size_t)i * d->m.ntarget * d->m.E, k, pos0 + i)) return -1;
    }
    d->t_ctx += ds_now() - a;
    return 0;
}

int ds_draft_propose(DsDraft *d, int anchor, int pos0, int nd, int *out)
{
    const DsModel *m = &d->m;
    if (nd < 1) return 0;
    if (nd > m->block - 1) nd = m->block - 1;
    const double a = ds_now();
    int tok[DS_MAXT];
    float *lr[DS_MAXT];
    const int T = m->block < DS_MAXT ? m->block : DS_MAXT;
    tok[0] = anchor;
    for (int t = 1; t < T; t++) tok[t] = m->noise;
    for (int t = 0; t < T; t++) lr[t] = t < nd ? d->rows + (size_t)t * m->nv : NULL;
    if (ds_forward_block(m, d->s, pos0, tok, T, lr)) return -1;
    /* the Markov chain: each step's bias over the vocabulary (row slices), argmax over all threads */
    const int nv = m->nv, MR = m->mk1.in, nt = omp_get_max_threads();
    static float pv[1024][16];
    static int pi[1024][16];
    int prev = anchor;
#pragma omp parallel
    {
        const int tid = ds_tid();
        const Me me = { ds_g.grp[tid], ds_g.rank[tid], ds_g.nth[ds_g.grp[tid]] };
        float e[1024];
        for (int k = 0; k < nd; k++) {
            const int pt = prev;
            ds_dequant(m->mk1.type, m->mk1.gp[0] + (size_t)pt * m->mk1.rb, e, MR);
            const float *X[1] = { e };
            float *Y[1] = { d->bias };
            Job jb[1] = { { &m->mk2, 0, X, NULL, NULL, Y, NULL, NULL } };
            ds_run_jobs(jb, 1, 1, &me);
            ds_team_barrier();
            const long i0 = (long)nv * tid / nt, i1 = (long)nv * (tid + 1) / nt;
            const float *lg = d->rows + (size_t)k * nv;
            float bv = -INFINITY;
            int bi = (int)i0;
            for (long i = i0; i < i1; i++) {
                const float v = lg[i] + d->bias[i];
                if (v > bv) { bv = v; bi = (int)i; }
            }
            pv[tid][0] = bv;
            pi[tid][0] = bi;
            ds_team_barrier();
            float best = pv[0][0];
            int bt = pi[0][0];
            for (int q = 1; q < nt; q++) if (pv[q][0] > best) { best = pv[q][0]; bt = pi[q][0]; }
            if (tid == 0) { out[k] = bt; prev = bt; }
            ds_team_barrier();
        }
    }
    d->blocks++;
    d->drafted += nd;
    d->t_draft += ds_now() - a;
    return nd;
}
