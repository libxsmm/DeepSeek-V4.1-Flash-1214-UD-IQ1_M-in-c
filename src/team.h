/* SPDX-License-Identifier: Apache-2.0 */
/* team.h - SPMD threading: one OpenMP region per forward step; every thread runs the same
 * code, takes its share of each loop by thread id (ds_split) and meets the others only at
 * ds_sync. Outside a region the team is one thread and the same code is the serial path. */
#ifndef DS_TEAM_H
#define DS_TEAM_H

#include <immintrin.h>
#include <omp.h>
#include <stddef.h>
#include <time.h>

/* wait-time prefetch: byte ranges (the thread's rows of the next weight phase) that its barrier
 * and gather spins pull into L2 two lines per iteration instead of only pausing */
#define DS_PFQ 16
typedef struct { const char *p, *e; } DsPfRange;
extern __thread DsPfRange ds_pfq[DS_PFQ];
extern __thread int ds_pfn, ds_pfi;
extern __thread size_t ds_pfleft;
extern size_t ds_pfw;   /* bytes per arming at most (DS_PFW, 0 off) */
static inline void ds_pf_reset(void) { ds_pfn = ds_pfi = 0; ds_pfleft = ds_pfw; }
static inline void ds_pf_add(const void *p, size_t n)
{
    if (n > ds_pfleft) n = ds_pfleft;
    if (!n || ds_pfn == DS_PFQ) return;
    ds_pfq[ds_pfn].p = (const char *)p;
    ds_pfq[ds_pfn].e = (const char *)p + n;
    ds_pfn++;
    ds_pfleft -= n;
}
static inline void ds_spin(void)
{
    if (ds_pfi < ds_pfn) {
        DsPfRange *r = &ds_pfq[ds_pfi];
        _mm_prefetch(r->p, _MM_HINT_T1);
        _mm_prefetch(r->p + 64, _MM_HINT_T1);
        if ((r->p += 128) >= r->e) ds_pfi++;
    } else
        __builtin_ia32_pause();
}

void ds_team_barrier(void);
/* barrier among the n threads of group g; me = rank in the group */
void ds_group_barrier(int g, int me, int n);
/* group g's barrier lines in caller-provided zeroed memory (on the group's node) */
size_t ds_group_barrier_bytes(void);
void ds_group_barrier_place(int g, void *zeroed);

static inline int  ds_tid(void)  { return omp_get_thread_num(); }
static inline int  ds_nth(void)  { return omp_get_num_threads(); }
static inline void ds_sync(void) { ds_team_barrier(); }

/* this thread's contiguous, balanced part [lo, hi) of n items */
static inline void ds_split(long n, long *lo, long *hi)
{
    const int t = ds_tid(), p = ds_nth();
    *lo = n * t / p;
    *hi = n * (t + 1) / p;
}

static inline double ds_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

#endif /* DS_TEAM_H */
