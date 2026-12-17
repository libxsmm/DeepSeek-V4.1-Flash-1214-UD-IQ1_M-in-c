/* SPDX-License-Identifier: Apache-2.0 */
/* bench_sync.c - costs of the forward's synchronization on the bound threads and NUMA groups:
 * team barrier, group barrier, and the flag-based cross-group gather of a row-sliced vector
 * (each group writes its slice of n floats, then pulls the others'), back to back.
 *   OMP_NUM_THREADS=256 OMP_PLACES=cores OMP_PROC_BIND=close bench_sync [iters] [n] */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ds41.h"
#include "par.h"

int main(int argc, char **argv)
{
    const int iters = argc > 1 ? atoi(argv[1]) : 20000, n = argc > 2 ? atoi(argv[2]) : 5120;
    ds_groups_init();
    const int G = ds_g.ng;
    DsFlag *sy[DS_MAXG];
    float *buf[DS_MAXG];
    int lo[DS_MAXG], hi[DS_MAXG];
    for (int g = 0; g < G; g++) {
        sy[g] = ds_alloc_node(2 * sizeof(DsFlag), ds_g.node[g]);
        memset(sy[g], 0, 2 * sizeof(DsFlag));
        buf[g] = ds_alloc_node(sizeof(float) * (size_t)n, ds_g.node[g]);
        memset(buf[g], 0, sizeof(float) * (size_t)n);
        lo[g] = (int)((long)n * g / G);
        hi[g] = (int)((long)n * (g + 1) / G);
    }
    double tt = 0, tg = 0, tx = 0, tp = 0, tb = 0;
#pragma omp parallel
    {
        const Me me = ds_me();
        for (int w = 0; w < 1000; w++) ds_team_barrier();
        const double t0 = ds_now();
        for (int i = 0; i < iters; i++) ds_team_barrier();
        const double t1 = ds_now();
        for (int i = 0; i < iters; i++) gsync(&me);
        ds_team_barrier();
        const double t2 = ds_now();
        const DsGSeg sg = { buf, lo, hi, 1, n };
        for (int i = 0; i < iters; i++) {
            const int a = lo[me.g] + (int)((long)(hi[me.g] - lo[me.g]) * me.r / me.n);
            const int b = lo[me.g] + (int)((long)(hi[me.g] - lo[me.g]) * (me.r + 1) / me.n);
            for (int k = a; k < b; k++) buf[me.g][k] = (float)(i + k);
            ds_gather_v(sy, 0, 1, (uint64_t)(i + 1) * (uint64_t)me.n, &sg, 1, (uint64_t)i + 1, &me);
        }
        ds_team_barrier();
        const double t3 = ds_now();
        /* push-mode gather (the forward's arrive_wait): group arrival counter, the last arrival
         * publishes the group's flag, everyone waits for all groups' flags */
        for (int i = 0; i < iters; i++) {
            const uint64_t seq = (uint64_t)iters + i + 1;
            if (__atomic_add_fetch(&sy[me.g][1].v, 1, __ATOMIC_ACQ_REL) == (uint64_t)(iters + i + 1) * (uint64_t)me.n)
                __atomic_store_n(&sy[me.g][0].v, seq, __ATOMIC_RELEASE);
            for (int h = 0; h < G; h++)
                while ((int64_t)(__atomic_load_n(&sy[h][0].v, __ATOMIC_ACQUIRE) - seq) < 0) __builtin_ia32_pause();
        }
        ds_team_barrier();
        const double t4 = ds_now();
        /* the same with the group barrier as the arrival and rank 0 publishing */
        for (int i = 0; i < iters; i++) {
            const uint64_t seq = 2 * (uint64_t)iters + i + 1;
            gsync(&me);
            if (me.r == 0) __atomic_store_n(&sy[me.g][0].v, seq, __ATOMIC_RELEASE);
            for (int h = 0; h < G; h++)
                while ((int64_t)(__atomic_load_n(&sy[h][0].v, __ATOMIC_ACQUIRE) - seq) < 0) __builtin_ia32_pause();
        }
        ds_team_barrier();
        const double t5 = ds_now();
        if (ds_tid() == 0) { tt = (t1 - t0) / iters; tg = (t2 - t1) / iters; tx = (t3 - t2) / iters; tp = (t4 - t3) / iters; tb = (t5 - t4) / iters; }
    }
    printf("threads %3d groups %d  team barrier %.2f us  group barrier %.2f us  gather of %d floats %.2f us  "
           "push arrive+wait %.2f us  group barrier+publish+wait %.2f us\n",
           omp_get_max_threads(), G, tt * 1e6, tg * 1e6, n, tx * 1e6, tp * 1e6, tb * 1e6);
    return 0;
}
