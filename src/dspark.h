/* SPDX-License-Identifier: Apache-2.0 */
/* dspark.h - the DSpark block drafter for speculative decode (see dspark.c). */
#ifndef DS_DSPARK_H
#define DS_DSPARK_H

#include "ds41.h"

typedef struct DsDraft DsDraft;

/* Load the draft GGUF (arch dflash, DeepSeek-V4.1 DSpark) against target t; ctx positions. */
DsDraft *ds_draft_open(const DsModel *t, const char *path, int ctx);
/* tokens per trained block: at most block - 1 drafts per proposal */
int ds_draft_block(const DsDraft *d);
/* Feed n committed positions pos0.. : taps [n][ntarget][E] from ds_forward_n. 0 = ok. */
int ds_draft_context(DsDraft *d, const float *taps, int n, int pos0);
/* Draft nd tokens following anchor at position pos0 (positions < pos0 fed through
 * ds_draft_context); out[i] proposes position pos0 + 1 + i. Returns nd, or -1. */
int ds_draft_propose(DsDraft *d, int anchor, int pos0, int nd, int *out);
void ds_draft_stats(const DsDraft *d, long *blocks, long *drafted, double *t_ctx, double *t_draft);
double ds_draft_markov_time(const DsDraft *d);
/* adaptive draft length: the number of drafts (0..nmax) with the most expected tokens per time,
 * from the measured acceptance per depth and the draft / verify costs fed back after each step */
int ds_draft_choose(DsDraft *d, int nmax);
void ds_draft_feedback(DsDraft *d, int n, int acc, double t_draft, double t_verify);

#endif /* DS_DSPARK_H */
