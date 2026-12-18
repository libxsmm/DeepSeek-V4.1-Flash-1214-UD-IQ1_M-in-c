/* SPDX-License-Identifier: Apache-2.0 */
/* main.c - ds41 CLI: greedy decode from token ids.
 *
 *   ds41 MODEL.gguf --ids 1,2,3 [--gen N] [--ctx N] [--all OUT] [--logits OUT] [--taps OUT]
 *                   [--dspark DRAFT.gguf [--dspark-n N]]
 *   ds41 MODEL.gguf --serve SOCKET [--serve-ctx N] [--dspark DRAFT.gguf [--dspark-n N]]
 *
 * --all OUT     OUT.all.f32: logits of every prompt position [n_prompt][n_vocab]
 * --logits OUT  OUT.f32: logits after the prompt; OUT.f32.<s>: after greedy step s
 * --taps OUT    OUT.taps.f32: DSpark target features of every prompt position [n][ntarget][E]
 * --serve       compute backend for llama-server (LLAMA_REMOTE_BACKEND=SOCKET), see serve.c
 * --dspark      speculative greedy decode with the DSpark drafter, N drafts per verify sweep
 * DS_PROF=1     per-phase decode profile; DS_Q8=0 exact fp32 activations (default int8 on VNNI)
 * DS_PREFILL_T  prompt tokens per sweep (1..DS_MAXT); DS_BENCH_T=1 sweep cost by T */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ds41.h"
#include "dspark.h"
#include "gq.h"
#include "team.h"

static void write_f32(const char *path, const float *p, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(p, sizeof(float), n, f) != n) fprintf(stderr, "write %s failed\n", path);
    if (f) fclose(f);
}

static int argmax(const float *x, int n)
{
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

/* weight bytes streamed per token, by profile phase, summed over the groups' slices */
static double mat_bytes(const DsMat *w, int nexp)
{
    double b = 0;
    if (!w->gp[0]) return 0;
    for (int g = 0; g < w->ng && w->gp[g]; g++) b += (double)ds_mat_rows(w, g) * w->rb * nexp;
    return b;
}

static void phase_bytes(const DsModel *m, double *b)
{
    for (int k = 0; k < DSP_N; k++) b[k] = 0;
    for (int il = 0; il < m->L; il++) {
        const DsLayer *l = &m->layer[il];
        b[DSP_ENGRAM] += mat_bytes(&l->ekv, 1);
        b[DSP_PROJ] += mat_bytes(&l->wq_a, 1) + mat_bytes(&l->wkv, 1) + mat_bytes(&l->cwkv, 1) + mat_bytes(&l->cwgate, 1) + mat_bytes(&l->iproj, 1);
        b[DSP_QB] += mat_bytes(&l->wq_b, 1) + mat_bytes(&l->iwq, 1);
        for (int k = 0; k < m->G; k++) b[DSP_WO] += mat_bytes(&l->wo_a[k], 1);
        b[DSP_WO] += mat_bytes(&l->wo_b, 1);
        b[DSP_ROUTER] += mat_bytes(&l->router, 1);
        /* ds_mat_rows of an expert tensor counts one expert's rows */
        b[DSP_EXP_UP] += mat_bytes(&l->gate_up, m->K) + mat_bytes(&l->sh_gu, 1);
        b[DSP_EXP_DOWN] += mat_bytes(&l->down, m->K) + mat_bytes(&l->sh_down, 1);
    }
    b[DSP_HEAD] = mat_bytes(&m->out, 1);
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL.gguf --ids 1,2,3 [--gen N] [--ctx N] [--all OUT] [--logits OUT] [--taps OUT]\n", argv[0]);
        return 2;
    }
    const char *path = argv[1], *ids = NULL, *all = NULL, *lgo = NULL, *tpo = NULL, *dsp = NULL, *serve = NULL;
    int gen = 8, ctx = 4096, dsp_n = 3, serve_ctx = 16384;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--ids")) ids = argv[i + 1];
        else if (!strcmp(argv[i], "--gen")) gen = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--ctx")) ctx = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--all")) all = argv[i + 1];
        else if (!strcmp(argv[i], "--logits")) lgo = argv[i + 1];
        else if (!strcmp(argv[i], "--taps")) tpo = argv[i + 1];
        else if (!strcmp(argv[i], "--dspark")) dsp = argv[i + 1];
        else if (!strcmp(argv[i], "--serve")) serve = argv[i + 1];
        else if (!strcmp(argv[i], "--serve-ctx")) serve_ctx = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--dspark-n")) dsp_n = atoi(argv[i + 1]);
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    if (serve) {
        DsModel m;
        const double t0 = ds_now();
        if (ds_model_load(&m, path)) return 1;
        printf("load %.1f s, %d threads\n", ds_now() - t0, omp_get_max_threads());
        /* full-context window slack: a rewind may reach back to any position */
        DsState *s = ds_state_new_slack(&m, serve_ctx, serve_ctx);
        if (!s) return 1;
        DsDraft *dr = dsp ? ds_draft_open(&m, dsp, serve_ctx) : NULL;
        if (dsp && !dr) return 1;
        return ds_serve(&m, s, serve, dr, dsp_n);
    }
    if (!ids) { fprintf(stderr, "--ids or --serve is required\n"); return 2; }
    int np = 0, *tok = (int *)malloc(sizeof(int) * (strlen(ids) + 1));
    for (const char *p = ids; *p;) {
        tok[np++] = (int)strtol(p, (char **)&p, 10);
        if (*p == ',') p++;
    }
    if (np < 1) { fprintf(stderr, "--ids: no token ids\n"); return 2; }
    ds_prof_on = getenv("DS_PROF") && atoi(getenv("DS_PROF")) > 0;

    DsModel m;
    const double t0 = ds_now();
    if (ds_model_load(&m, path)) return 1;
    const double t1 = ds_now();
    printf("load %.1f s, %d threads\n", t1 - t0, omp_get_max_threads());
    if (np + gen > ctx) ctx = np + gen;
    if (dsp) ctx += DS_MAXT;
    DsState *s = ds_state_new(&m, ctx);
    if (!s) return 1;
    DsDraft *dr = NULL;
    if (dsp) {
        if (!(dr = ds_draft_open(&m, dsp, ctx))) return 1;
        if (dsp_n < 1) dsp_n = 1;
        if (dsp_n > ds_draft_block(dr) - 1) dsp_n = ds_draft_block(dr) - 1;
        if (dsp_n > DS_MAXT - 1) dsp_n = DS_MAXT - 1;
    }
    float *alll = all ? (float *)malloc(sizeof(float) * (size_t)np * m.nv) : NULL;
    float *taps = (float *)malloc(sizeof(float) * (size_t)DS_MAXT * (m.ntarget + 1) * m.E);
    float *tapall = tpo ? (float *)malloc(sizeof(float) * (size_t)np * (m.ntarget + 1) * m.E) : NULL;
    int pt = getenv("DS_PREFILL_T") ? atoi(getenv("DS_PREFILL_T")) : DS_MAXT;
    if (pt < 1) pt = 1;
    if (pt > DS_MAXT) pt = DS_MAXT;
    float *rows = (float *)malloc(sizeof(float) * (size_t)DS_MAXT * m.nv);

    const float *lg = NULL;
    const double t2 = ds_now();
    for (int i = 0; i < np; i += pt) {
        const int n = np - i < pt ? np - i : pt;
        float *lr[DS_MAXT];
        for (int t = 0; t < n; t++) lr[t] = all || i + t == np - 1 ? rows + (size_t)t * m.nv : NULL;
        if (ds_forward_n(&m, s, tok + i, n, lr, tpo || dr ? taps : NULL) != 0) { fprintf(stderr, "forward failed at %d\n", i); return 1; }
        if (dr && ds_draft_context(dr, taps, n, i) != 0) { fprintf(stderr, "draft context failed at %d\n", i); return 1; }
        for (int t = 0; t < n; t++) if (all) memcpy(alll + (size_t)(i + t) * m.nv, lr[t], sizeof(float) * m.nv);
        if (tpo) memcpy(tapall + (size_t)i * m.ntarget * m.E, taps, sizeof(float) * (size_t)n * m.ntarget * m.E);
        if (i + n == np) lg = lr[n - 1];
    }
    const double t3 = ds_now();
    char p[1024];
    if (all) { snprintf(p, sizeof p, "%s.all.f32", all); write_f32(p, alll, (size_t)np * m.nv); }
    if (tpo) { snprintf(p, sizeof p, "%s.taps.f32", tpo); write_f32(p, tapall, (size_t)np * m.ntarget * m.E); }
    if (lgo) { snprintf(p, sizeof p, "%s.f32", lgo); write_f32(p, lg, (size_t)m.nv); }
    printf("prompt %d tokens in %.3f s (%.1f ms/tok)\n", np, t3 - t2, 1e3 * (t3 - t2) / np);
    memset(ds_prof_work, 0, sizeof ds_prof_work);
    memset(ds_prof_wait, 0, sizeof ds_prof_wait);
    printf("greedy:");
    fflush(stdout);
    double td = 0;
    if (dr) {
        /* speculative greedy decode: draft from the pending token y at pos, verify [y, d...] in
         * one sweep, keep the agreeing prefix and the target's next token, feed the draft the
         * committed positions, rewind the rest (free: positional state) */
        int y = argmax(lg, m.nv), done = 1, pos = np;
        long nblk = 0, nacc = 0, nprop = 0, ndr = 0;
        double tsw = 0, tac = 0;
        /* DS_ADAPT=0: always dsp_n drafts; else up to dsp_n, chosen per step */
        const int adapt = !(getenv("DS_ADAPT") && atoi(getenv("DS_ADAPT")) == 0);
        printf(" %d", y);
        const double a = ds_now();
        while (done < gen) {
            int dft[DS_MAXT], tt[DS_MAXT];
            const int want = adapt ? ds_draft_choose(dr, dsp_n) : dsp_n;
            const double t0 = ds_now();
            const int nd = want > 0 ? ds_draft_propose(dr, y, pos, want, dft) : 0;
            const double tdft = ds_now() - t0;
            const int n = nd > 0 ? nd : 0;
            nprop += n > 0;
            ndr += n;
            float *lr[DS_MAXT];
            tt[0] = y;
            for (int t = 0; t < n; t++) tt[t + 1] = dft[t];
            for (int t = 0; t <= n; t++) lr[t] = rows + (size_t)t * m.nv;
            const double ts = ds_now();
            if (ds_forward_n(&m, s, tt, n + 1, lr, taps) != 0) { fprintf(stderr, "\nverify failed\n"); return 1; }
            const double tq = ds_now();
            int am[DS_MAXT], acc = 0;
            ds_argmax_rows(lr, n + 1, m.nv, am);
            while (acc < n && am[acc] == dft[acc]) acc++;
            tsw += tq - ts;
            if (adapt) ds_draft_feedback(dr, n, acc, tdft, tq - ts);
            tac += ds_now() - tq;
            if (ds_draft_context(dr, taps, acc + 1, pos) != 0) { fprintf(stderr, "\ndraft context failed\n"); return 1; }
            pos += acc + 1;
            ds_state_set_pos(s, pos);
            nblk++; nacc += acc;
            for (int t = 0; t < acc && done < gen; t++, done++) printf(" %d", dft[t]);
            y = am[acc];
            if (done < gen) { printf(" %d", y); done++; }
            fflush(stdout);
        }
        td = ds_now() - a;
        long bl, dd;
        double tc, tdr;
        ds_draft_stats(dr, &bl, &dd, &tc, &tdr);
        printf("\ndspark: %ld steps, %ld with drafts (%.2f drafts each, max %d), %.2f accepted/draft step (%.1f%%), %.2f tokens/sweep, "
               "draft %.2f ms/block (markov %.2f), context %.2f ms/step, verify sweep %.2f ms/step, accept %.2f ms/step\n", nblk, nprop,
               nprop ? (double)ndr / nprop : 0.0, dsp_n, nprop ? (double)nacc / nprop : 0.0, ndr ? 100.0 * nacc / ndr : 0.0,
               (double)(nacc + nblk) / nblk, bl ? 1e3 * tdr / bl : 0.0, bl ? 1e3 * ds_draft_markov_time(dr) / bl : 0.0,
               1e3 * tc / nblk, 1e3 * tsw / nblk, 1e3 * tac / nblk);
        gen = done;
    }
    for (int stp = 0; !dr && stp < gen; stp++) {
        const int nx = argmax(lg, m.nv);
        printf(" %d", nx);
        fflush(stdout);
        if (stp == gen - 1) break;
        const double a = ds_now();
        lg = ds_forward(&m, s, nx);
        td += ds_now() - a;
        if (getenv("DS_STEPT")) fprintf(stderr, "step %d %.3f ms\n", stp + 1, 1e3 * (ds_now() - a));
        if (!lg) { fprintf(stderr, "\nforward failed\n"); return 1; }
        if (lgo) { snprintf(p, sizeof p, "%s.f32.%d", lgo, stp + 1); write_f32(p, lg, (size_t)m.nv); }
    }
    printf("\n");
    if (gen > 1) {
        const double ms = 1e3 * td / (gen - 1);
        printf("decode %d tokens: %.2f ms/tok (%.2f tok/s)\n", gen - 1, ms, 1e3 / ms);
        if (ds_prof_on) {
            const int nt = omp_get_max_threads(), n = gen - 1;
            double tw = 0, by[DSP_N], tb = 0;
            phase_bytes(&m, by);
            printf("profile (ms/tok): phase, wall = work+wait of thread 0, slowest thread's work (tid/group), mean work, mean wait,\n"
                   "  weight GB/token, GB/s over wall and over the slowest thread's work\n");
            for (int k = 0; k < DSP_N; k++) {
                double mx = 0, sw = 0, sx = 0;
                int at = 0;
                for (int t = 0; t < nt; t++) {
                    if (ds_prof_work[t][k] > mx) { mx = ds_prof_work[t][k]; at = t; }
                    sw += ds_prof_work[t][k];
                    sx += ds_prof_wait[t][k];
                }
                const double wall = ds_prof_work[0][k] + ds_prof_wait[0][k];
                tw += wall;
                tb += by[k];
                printf("  %-16s wall %6.3f  max-work %6.3f (t%3d g%d)  mean-work %6.3f  mean-wait %6.3f", ds_prof_name[k],
                       1e3 * wall / n, 1e3 * mx / n, at, ds_g.grp[at], 1e3 * sw / nt / n, 1e3 * sx / nt / n);
                if (by[k] > 0 && wall > 0) printf("  %5.3f GB  %6.0f / %6.0f GB/s", by[k] / 1e9, by[k] * n / wall / 1e9, by[k] * n / mx / 1e9);
                /* group means: imbalance between groups vs within one */
                double gs[DS_MAXG] = { 0 }, gmn = 1e30, gmx = 0;
                for (int t = 0; t < nt; t++) gs[ds_g.grp[t]] += ds_prof_work[t][k];
                for (int g = 0; g < ds_g.ng; g++) {
                    const double v = gs[g] / ds_g.nth[g];
                    gmn = v < gmn ? v : gmn;
                    gmx = v > gmx ? v : gmx;
                }
                if (ds_g.ng > 1 && mx > 0) printf("  groups %.3f..%.3f", 1e3 * gmn / n, 1e3 * gmx / n);
                printf("\n");
                /* DS_PROF_T=k: the k slowest threads of the phase (tid g/rank work) */
                const int kt = getenv("DS_PROF_T") ? atoi(getenv("DS_PROF_T")) : 0;
                if (kt > 0 && mx > 0) {
                    char used[1024] = { 0 };
                    printf("     slowest:");
                    for (int i = 0; i < kt && i < nt; i++) {
                        int b = -1;
                        for (int t = 0; t < nt; t++) if (!used[t] && (b < 0 || ds_prof_work[t][k] > ds_prof_work[b][k])) b = t;
                        used[b] = 1;
                        printf(" t%d g%d/r%d %.3f", b, ds_g.grp[b], ds_g.rank[b], 1e3 * ds_prof_work[b][k] / n);
                    }
                    printf("\n");
                }
            }
            printf("  %-16s wall %6.3f  %.3f GB/token  %.0f GB/s\n", "total", 1e3 * tw / n, tb / 1e9, tb * n / tw / 1e9);
        }
    }
    /* DS_BENCH_T=1: the cost of one sweep of T = 1..DS_MAXT tokens at the current position
     * (a speculative verify), each followed by a free rewind */
    if (getenv("DS_BENCH_T") && atoi(getenv("DS_BENCH_T")) > 0) {
        const int p0 = ds_state_pos(s), reps = 5;
        int tt[DS_MAXT];
        for (int t = 0; t < DS_MAXT; t++) tt[t] = tok[t % np];
        for (int T = 1; T <= DS_MAXT && p0 + T <= ds_state_ctx(s); T++) {
            float *lr[DS_MAXT];
            for (int t = 0; t < T; t++) lr[t] = rows + (size_t)t * m.nv;
            double best = 1e30;
            for (int r = 0; r < reps; r++) {
                const double a = ds_now();
                ds_forward_n(&m, s, tt, T, lr, NULL);
                const double d = ds_now() - a;
                if (d < best) best = d;
                ds_state_set_pos(s, p0);
            }
            printf("sweep T=%d: %.2f ms (%.2f ms/token)\n", T, 1e3 * best, 1e3 * best / T);
        }
    }
    ds_state_free(s);
    ds_model_free(&m);
    return 0;
}
