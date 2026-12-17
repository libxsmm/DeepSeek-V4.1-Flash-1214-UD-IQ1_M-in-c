/* SPDX-License-Identifier: Apache-2.0 */
/* team.c - dissemination barrier (from the Kimi K3 engine): in round r thread i raises the
 * flag of thread (i + 2^r) mod n and waits for its own; log2(n) one-line handoffs instead
 * of a central counter (0.9 us at 64 threads vs 3.8 us for GOMP). Epochs only grow, so a
 * stale flag never releases a later barrier; every thread must call it equally often. */
#include "team.h"

__thread DsPfRange ds_pfq[DS_PFQ];
__thread int ds_pfn, ds_pfi;
__thread size_t ds_pfleft;
size_t ds_pfw;

#define BAR_MAXT   512
#define BAR_ROUNDS 9
typedef struct { unsigned v; char pad[60]; } BarLine;
static BarLine bar_flag[BAR_MAXT][BAR_ROUNDS];
static BarLine bar_epoch[BAR_MAXT];

void ds_team_barrier(void)
{
    const int n = omp_get_num_threads();
    if (n <= 1) return;
    if (n > BAR_MAXT || n != omp_get_max_threads()) {
#pragma omp barrier
        return;
    }
    const int me = omp_get_thread_num();
    const unsigned e = ++bar_epoch[me].v;
    for (int r = 0, d = 1; d < n; r++, d <<= 1) {
        __atomic_store_n(&bar_flag[(me + d) % n][r].v, e, __ATOMIC_RELEASE);
        while ((int)(__atomic_load_n(&bar_flag[me][r].v, __ATOMIC_ACQUIRE) - e) < 0)
            __builtin_ia32_pause();
    }
}

/* the same dissemination barrier among the n threads of one group (ranks 0..n-1) */
#define GBAR_MAXG 16
static BarLine gbar_flag[GBAR_MAXG][BAR_MAXT][BAR_ROUNDS];
static BarLine gbar_epoch[GBAR_MAXG][BAR_MAXT];
/* placed lines (flags, then epochs) on the group's node; static BSS can share a huge page
 * homed on one node among all groups */
static BarLine *gbar_mem[GBAR_MAXG];

size_t ds_group_barrier_bytes(void) { return sizeof(BarLine) * BAR_MAXT * (BAR_ROUNDS + 1); }
void ds_group_barrier_place(int g, void *zeroed) { if (g < GBAR_MAXG) gbar_mem[g] = (BarLine *)zeroed; }

void ds_group_barrier(int g, int me, int n)
{
    if (n <= 1) return;
    BarLine *fl = gbar_mem[g] ? gbar_mem[g] : &gbar_flag[g][0][0];
    BarLine *ep = gbar_mem[g] ? gbar_mem[g] + BAR_MAXT * BAR_ROUNDS : &gbar_epoch[g][0];
    const unsigned e = ++ep[me].v;
    for (int r = 0, d = 1; d < n; r++, d <<= 1) {
        __atomic_store_n(&fl[((me + d) % n) * BAR_ROUNDS + r].v, e, __ATOMIC_RELEASE);
        while ((int)(__atomic_load_n(&fl[me * BAR_ROUNDS + r].v, __ATOMIC_ACQUIRE) - e) < 0)
            ds_spin();
    }
}
