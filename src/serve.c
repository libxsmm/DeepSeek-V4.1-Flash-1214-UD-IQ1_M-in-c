/* SPDX-License-Identifier: Apache-2.0 */
/* serve.c - compute backend for an external front end: llama.cpp with the remote-backend
 * patch (LLAMA_REMOTE_BACKEND=<socket>) keeps the tokenizer, chat template, sampling and
 * HTTP; every decode comes here. One client at a time on a UNIX socket.
 * Protocol (little endian), shared with kimi-k3-in-c and inkling-2-small-in-c: request u32 op,
 * u32 n, i32 pos0, u32 n_out
 *   INFO      -> i32 vocab, i32 n_ctx, i32 n_embd, i32 cached, i32 min_pos
 *   DECODE    i32 ids[n], u8 want[n] -> i32 status, i32 min_pos, then n_out * vocab floats
 *   TRUNCATE  pos0 -> i32 status (0 ok), i32 cached, i32 min_pos
 *   RESET     -> i32 status
 * One sequence, appended in order. The state is allocated with a full-context window slack, so
 * every piece of it is positional (window and compressor rings, compressed rows by group, the
 * token history): a rewind to any earlier position is a position change, min_pos stays 0.
 *
 * With a DSpark draft (the Kimi K3 / Inkling-2 serve path): a one-token decode at the end drafts
 * a block and verifies it in the same sweep; the accepted tokens' logits are held, and a following
 * decode of exactly that token at that position is answered from them without a forward. The
 * client's sampler stays in charge: any other request first rewinds the engine to what the
 * client has seen, so the output is the plain decode's. */
#define _GNU_SOURCE

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "dspark.h"
#include "gq.h"
#include "ds41.h"
#include "team.h"

enum { OP_INFO = 1, OP_DECODE = 2, OP_TRUNCATE = 3, OP_RESET = 4 };

static int io(int fd, void *p, size_t n, int wr)
{
    char *c = (char *)p;
    while (n > 0) {
        const ssize_t k = wr ? write(fd, c, n) : read(fd, c, n);
        if (k <= 0) {
            if (k < 0 && errno == EINTR) continue;
            return -1;
        }
        c += k;
        n -= (size_t)k;
    }
    return 0;
}

typedef struct {
    const DsModel *m;
    DsState *st;
    DsDraft *dr;
    float *taps, *tmp;                   /* [DS_MAXT][ntarget][E]; [DS_MAXT][nv] */
    int *ids;                            /* token at every computed position */
} Srv;

/* forward ids[p0 .. p0 + n) from the current position in sweeps of DS_MAXT, feeding the draft
 * its context; rows gets the wanted tokens' logits (nv each) */
static int feed(Srv *v, int n, const uint8_t *want, float *rows)
{
    const DsModel *m = v->m;
    const int p0 = ds_state_pos(v->st);
    size_t k = 0;
    for (int i = 0; i < n; i += DS_MAXT) {
        const int T = n - i < DS_MAXT ? n - i : DS_MAXT;
        float *lr[DS_MAXT];
        for (int t = 0; t < T; t++) lr[t] = want && want[i + t] ? v->tmp + (size_t)t * m->nv : NULL;
        if (ds_forward_n(m, v->st, v->ids + p0 + i, T, lr, v->dr ? v->taps : NULL) != 0) return -1;
        if (v->dr && ds_draft_context(v->dr, v->taps, T, p0 + i) != 0) return -1;
        for (int t = 0; t < T; t++)
            if (lr[t]) memcpy(rows + (k++) * m->nv, lr[t], sizeof(float) * (size_t)m->nv);
    }
    return 0;
}

int ds_serve(const DsModel *m, DsState *st, const char *path, DsDraft *dr, int spec_n)
{
    Srv v;
    memset(&v, 0, sizeof v);
    v.m = m;
    v.st = st;
    const int ctx = ds_state_ctx(st);
    if (getenv("DS_SERVE_SPEC") && atoi(getenv("DS_SERVE_SPEC")) == 0) spec_n = 0;
    const int adapt = !(getenv("DS_ADAPT") && atoi(getenv("DS_ADAPT")) == 0);
    if (dr) {
        v.dr = dr;
        v.taps = (float *)malloc(sizeof(float) * (size_t)DS_MAXT * m->ntarget * m->E);
        if (spec_n > ds_draft_block(dr) - 1) spec_n = ds_draft_block(dr) - 1;
        if (spec_n > DS_MAXT - 1) spec_n = DS_MAXT - 1;
    } else {
        spec_n = 0;
    }
    v.tmp = (float *)malloc(sizeof(float) * (size_t)DS_MAXT * m->nv);
    v.ids = (int *)malloc(sizeof(int) * (size_t)ctx);
    int *rid = (int *)malloc(sizeof(int) * (size_t)ctx);
    uint8_t *want = (uint8_t *)malloc((size_t)ctx);
    float *rows = NULL;
    size_t rows_cap = 0;
    ds_state_reset(st);
    const int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un a;
    memset(&a, 0, sizeof a);
    a.sun_family = AF_UNIX;
    snprintf(a.sun_path, sizeof a.sun_path, "%s", path);
    unlink(path);
    if (lfd < 0 || bind(lfd, (struct sockaddr *)&a, sizeof a) != 0 || listen(lfd, 1) != 0) {
        fprintf(stderr, "serve: cannot listen on %s: %s\n", path, strerror(errno));
        return 1;
    }
    printf("serving on %s: %d positions, vocab %d", path, ctx, m->nv);
    if (spec_n) printf(", DSpark drafts %d per block", spec_n);
    printf("\n");
    fflush(stdout);
    int cfd = -1, vis = 0;               /* vis: positions the client has seen; drafts may lie beyond */
    const float *la = NULL;              /* la[j]: logits after position la_base + j */
    int la_base = 0;
    long n_req = 0, n_tok = 0, n_spec = 0, n_acc = 0, n_hit = 0;
    double t_busy = 0, t_batch = 0, t_verify = 0;
    for (;;) {
        uint32_t hdr[4];
        while (cfd < 0) {
            cfd = accept(lfd, NULL, NULL);
            if (cfd >= 0) printf("serve: client connected\n"), fflush(stdout);
        }
        if (io(cfd, hdr, sizeof hdr, 0) != 0) {
            close(cfd);
            cfd = -1;
            printf("serve: client gone after %ld requests, %ld tokens, %.1f s busy, batches %.1f s", n_req, n_tok, t_busy, t_batch);
            if (n_spec) {
                long bl, dd;
                double tc, td;
                ds_draft_stats(dr, &bl, &dd, &tc, &td);
                printf("; DSpark %ld blocks, %.2f accepted/block, %ld answered from drafts, draft %.2f ms/block, "
                       "verify+context %.2f ms/block", n_spec, (double)n_acc / n_spec, n_hit, 1e3 * td / bl, 1e3 * t_verify / n_spec);
            }
            printf("\n");
            fflush(stdout);
            if (getenv("DS_SERVE_ONCE")) break;
            continue;
        }
        const uint32_t op = hdr[0], n = hdr[1], n_out = hdr[3];
        const int32_t pos0 = (int32_t)hdr[2];
        const double t0 = ds_now();
        if (op == OP_INFO) {
            const int32_t r[5] = { m->nv, ctx, m->E, vis, 0 };
            io(cfd, (void *)r, sizeof r, 1);
        } else if (op == OP_RESET || (op == OP_TRUNCATE && pos0 <= 0)) {
            ds_state_reset(st);
            vis = 0;
            la = NULL;
            const int32_t r[3] = { 0, 0, 0 };
            io(cfd, (void *)r, op == OP_RESET ? 4 : 12, 1);
        } else if (op == OP_TRUNCATE) {
            if (pos0 < vis) {
                la = NULL;
                vis = pos0;
                ds_state_set_pos(st, pos0);
            }
            const int32_t r[3] = { 0, vis, 0 };
            io(cfd, (void *)r, sizeof r, 1);
        } else if (op == OP_DECODE) {
            if (n == 0 || n > (uint32_t)ctx || io(cfd, rid, (size_t)n * 4, 0) || io(cfd, want, n, 0)) {
                close(cfd); cfd = -1;
                continue;
            }
            int32_t status = 0;
            uint32_t nw = 0;
            for (uint32_t i = 0; i < n; i++) {
                nw += want[i] != 0;
                if (rid[i] < 0 || rid[i] >= m->nv) status = -4;
            }
            if (nw != n_out) status = -4;
            if (pos0 < 0 || pos0 + (int)n > ctx) status = -3;
            if (status == 0 && pos0 == 0 && vis > 0) { ds_state_reset(st); vis = 0; la = NULL; }   /* a fresh prompt */
            if (status == 0 && pos0 > vis) status = -2;
            if ((size_t)(n_out ? n_out : 1) * m->nv > rows_cap) {
                free(rows);
                rows_cap = (size_t)(n_out > (uint32_t)DS_MAXT ? n_out : DS_MAXT) * m->nv;
                rows = (float *)malloc(rows_cap * sizeof(float));
                la = NULL;
            }
            const float *out = rows;
            const int cur = ds_state_pos(st);
            if (status == 0 && n == 1 && n_out == 1 && pos0 == vis && vis < cur && la && vis >= la_base &&
                rid[0] == v.ids[vis]) {
                out = la + (size_t)(vis - la_base) * m->nv;      /* drafted and verified */
                vis++;
                n_hit++;
            } else if (status == 0) {
                la = NULL;
                if (pos0 < cur) ds_state_set_pos(st, pos0);
                vis = pos0;
            }
            int handled = status != 0 || out != rows;
            const int one = !handled && spec_n > 0 && n == 1 && n_out == 1 && pos0 + spec_n + 1 <= ctx;
            const int sn = one ? (adapt ? ds_draft_choose(dr, spec_n) : spec_n) : 0;
            if (sn > 0) {
                int d[DS_MAXT];
                const double tv = ds_now();
                const int nd = ds_draft_propose(dr, rid[0], pos0, sn, d);
                const double tvd = ds_now();
                if (nd > 0) {
                    int tt[DS_MAXT];
                    float *lr[DS_MAXT];
                    tt[0] = rid[0];
                    for (int t = 0; t < nd; t++) tt[t + 1] = d[t];
                    for (int t = 0; t <= nd; t++) lr[t] = v.tmp + (size_t)t * m->nv;
                    memcpy(v.ids + pos0, tt, sizeof(int) * (size_t)(nd + 1));
                    if (ds_forward_n(m, st, tt, nd + 1, lr, v.taps) != 0) status = -5;
                    int acc = 0, am[DS_MAXT];
                    if (status == 0) ds_argmax_rows(lr, nd, m->nv, am);
                    while (status == 0 && acc < nd && am[acc] == d[acc]) acc++;
                    if (status == 0) {
                        ds_state_set_pos(st, pos0 + acc + 1);
                        if (ds_draft_context(dr, v.taps, acc + 1, pos0) != 0) status = -5;
                        for (int t = 0; t <= acc; t++) memcpy(rows + (size_t)t * m->nv, lr[t], sizeof(float) * (size_t)m->nv);
                    }
                    if (status != 0) { ds_state_reset(st); vis = 0; }
                    else {
                        la = rows + m->nv;
                        la_base = pos0 + 1;
                        vis = pos0 + 1;
                        n_spec++; n_acc += acc;
                    }
                    t_verify += ds_now() - tv;
                    if (adapt && status == 0) ds_draft_feedback(dr, nd, acc, tvd - tv, ds_now() - tvd);
                    handled = 1;
                }
            }
            if (!handled) {
                memcpy(v.ids + pos0, rid, (size_t)n * sizeof(int));
                const double tb = ds_now();
                if (feed(&v, (int)n, want, rows) != 0) { ds_state_reset(st); vis = 0; status = -5; }
                else {
                    if (one && adapt) ds_draft_feedback(dr, 0, 0, 0.0, ds_now() - tb);
                    vis = pos0 + (int)n;
                    if (n > 1) t_batch += ds_now() - tb;
                }
            }
            if (status == 0) n_tok += n;
            const int32_t r[2] = { status, 0 };
            if (io(cfd, (void *)r, sizeof r, 1) == 0 && status == 0)
                io(cfd, (void *)out, (size_t)n_out * m->nv * sizeof(float), 1);
        } else {
            fprintf(stderr, "serve: unknown op %u\n", op);
            close(cfd); cfd = -1;
            continue;
        }
        n_req++;
        t_busy += ds_now() - t0;
    }
    close(lfd);
    unlink(path);
    return 0;
}
