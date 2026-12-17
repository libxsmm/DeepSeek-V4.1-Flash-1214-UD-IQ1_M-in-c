/* SPDX-License-Identifier: Apache-2.0 */
/* par.h - the thread-group machinery shared by the target forward and the DSpark drafter:
 * a thread's place in its group, group barriers, chunk ownership, GEMV jobs over the
 * group's row slices, and the flag-based gather of row-sliced results between groups. */
#ifndef DS_PAR_H
#define DS_PAR_H

#include <stdint.h>

#include "gq.h"
#include "ds41.h"
#include "team.h"

#define CH 256           /* elementwise work and int8 activation blocks: 256-element chunks */

typedef struct { int g, r, n; } Me;   /* group, rank in it, its size */

/* DS_SYNC_OFF=1: timing experiment only (wrong results): no group barriers, no gathers */
extern int ds_sync_off;
/* DS_PUSH (default 1): producers write their rows into every group's replica and a gather only
 * waits for the groups' flags; 0: each group pulls the others' slices */
extern int ds_push;
static inline void gsync(const Me *me) { if (!ds_sync_off) ds_group_barrier(me->g, me->r, me->n); }
static inline int own(int c, int nch, const Me *me) { return (int)((long)c * me->n / nch) == me->r; }
static inline Me ds_me(void)
{
    const int tid = ds_tid();
    const Me me = { ds_g.grp[tid], ds_g.rank[tid], ds_g.nth[ds_g.grp[tid]] };
    return me;
}

/* sum of the nch chunk partials of statistic s, in chunk order */
static inline float red(const float *st, int s, int nch)
{
    float a = 0.0f;
    for (int c = 0; c < nch; c++) a += st[(size_t)s * nch + c];
    return a;
}

/* deterministic dot: the GEMV lane scheme, n % 64 == 0 */
float ds_dotf(const float *a, const float *b, int n);

/* GEMV jobs over the group's slices for T tokens: thread r of the group computes the rows
 * whose first byte lies in its share of the slices' bytes, each row read once for all T;
 * token t's outputs land at Y[t][lo + local row], times sc[t] (sc NULL: 1). */
typedef struct {
    const DsMat *w; int e;
    const float *const *X; const int8_t *const *XQ; const float *const *XD;   /* XQ NULL: fp32 X */
    float *const *Y; const float *sc;
    const ptrdiff_t *rep;        /* NULL, or the output field's replica offsets: rows pushed to all groups */
} Job;
void ds_run_jobs(const Job *j, int n, int T, const Me *me);

/* n bytes at p (in group g's replica of a field) to the same place in every other group's */
static inline void push_rows(const ptrdiff_t *rep, int g, const void *p, size_t n)
{
    if (!rep || !ds_push || !n) return;
    for (int h = 0; h < ds_g.ng; h++)
        if (h != g) __builtin_memcpy((char *)p + (rep[h] - rep[g]), p, n);
}

/* A gather of several buffers under one flag, without a barrier before: every thread of the
 * group calls it once its own writes are done; the arrival that brings sy[g][ka] to target
 * publishes this group's slices as sy[g][k] = seq (sy[g][ka] counts every gather of the group, so target = calls
 * so far x group size); then the other groups' slices (nseg segments [lo + j*stride, hi +
 * j*stride) each) are pulled from their replicas buf[h] into ours. Ends with a group barrier. */
typedef struct { uint64_t v; char pad[56]; } DsFlag;
typedef struct { float *const *buf; const int *lo, *hi; int nseg, stride; } DsGSeg;
void ds_gather_v(DsFlag *const *sy, int k, int ka, uint64_t target, const DsGSeg *sg, int ns, uint64_t seq,
                 const Me *me);

#endif /* DS_PAR_H */
