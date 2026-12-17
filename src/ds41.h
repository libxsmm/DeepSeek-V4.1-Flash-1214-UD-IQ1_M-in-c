/* SPDX-License-Identifier: Apache-2.0 */
/* ds41.h - DeepSeek-V4.1 ("deepseek41" GGUF arch) inference engine: model, state, forward. */
#ifndef DS41_H
#define DS41_H

#include <stddef.h>
#include <stdint.h>

#include "gguf.h"

#define DS_MAX_TOPK   16
#define DS_MAXG       16
#define DS_MAXL       64
#define DS_HC         4                /* hyper-connection copies (the kernels assume 4) */
#define DS_MIX        ((2 + DS_HC) * DS_HC)
#define DS_MAXNG      8                /* engram n-gram size */
#define DS_MAXEH      64               /* engram hash columns per layer */

/* A weight matrix in its ggml layout: nexp experts x out rows x `in` weights of `type`.
 * Group g (one per NUMA node) holds rows [lo[g], hi[g]) of every expert at gp[g], on its own
 * node. With pair = F (expert gate+up, rows [0,F) gate, [F,2F) up, from two tensors), group g
 * holds f in [lo, hi) as interleaved pairs (gate f, up f), so one thread computes both rows of a
 * pair. ng = 1, lo = 0, hi = out: one unsplit copy (on no particular node). */
typedef struct {
    int type, in, out, nexp, ng, pair;
    size_t rb;                       /* bytes per row */
    int lo[DS_MAXG], hi[DS_MAXG];
    unsigned char *gp[DS_MAXG];
} DsMat;

static inline int ds_mat_rows(const DsMat *w, int g) { return (w->hi[g] - w->lo[g]) * (w->pair ? 2 : 1); }

/* thread groups: DS_GROUPS=0 (default) one per NUMA node of the bound threads, 1 = flat */
typedef struct {
    int ng, node[DS_MAXG], nth[DS_MAXG], cum[DS_MAXG + 1], wt[DS_MAXG];
    int grp[1024], rank[1024];       /* by OpenMP thread id */
} DsGroups;
extern DsGroups ds_g;
void ds_groups_init(void);

typedef struct {
    int ratio, kv_src, topk_src, engram;  /* compress ratio; source layers (-1: none); engram module or -1 */
    DsMat wq_a, wq_b, wkv, wo_a[8], wo_b;
    DsMat cwkv, cwgate, iwk, iwq, iproj;  /* compressor / indexer (kv / index source layers) */
    DsMat ekv;                             /* engram kv projection */
    DsMat router, gate_up, down, sh_gu, sh_down;
    float *attn_norm, *q_norm, *kv_norm, *sinks, *cnorm, *iknorm;
    float *hc_attn_fn, *hc_attn_base, *hc_attn_scale, *hc_ffn_fn, *hc_ffn_base, *hc_ffn_scale;
    float *egate;                          /* [HC][E] */
    float *ffn_norm, *probs_b;
    float clamp_e, clamp_s;
} DsLayer;

typedef struct {
    int L, E, H, D, NR, QL, G, OL, NE, K, F, IH, ID, topk, swa, nv;
    int cand_src, cand_blocks, cand_bs, iters;
    float eps, hc_eps, wscale, base, comp_base, yf, bfast, bslow;
    int wnorm, yorig;
    /* engram */
    int ne, ngram, nhg, pd, ecols, pad;    /* modules, n-gram size, heads per n-gram, row dim, hash cols */
    uint64_t emult[DS_MAXL * DS_MAXNG];
    uint32_t eprime[DS_MAXL * DS_MAXEH], eoff[DS_MAXL * DS_MAXEH];
    int32_t *tmap;
    int ntmap;
    int ntarget, target[8];                /* DSpark target layers */
    DsMat embd, out, etab;                 /* etab: engram table, unsplit, interleaved over the nodes */
    float *out_norm;
    float *freqs[3];                       /* rope frequencies [NR / 2] by compress ratio 0, 1, 2 */
    DsLayer *layer;
    int h0[DS_MAXG], h1[DS_MAXG];          /* q heads per group */
    ptrdiff_t sp_off[DS_MAXG];             /* small fp32 tensors: group g's node-local copy */
    size_t bytes;                          /* resident weight bytes */
    /* DSpark draft (arch dflash): the stages are layers (ratio 0, no engram); embd / out are the
     * target's. fc + enc_norm project the target features, mk1 / mk2 the Markov head. */
    int is_draft, block, noise;
    DsMat fc, mk1, mk2;
    float *enc_norm, *conf;
    DsGguf g;
} DsModel;

/* group g's node-local copy of a small fp32 tensor */
#define DS_P(m, g, p) ((p) ? (const float *)((const char *)(p) + (m)->sp_off[g]) : (const float *)0)

void *ds_alloc_node(size_t n, int node);   /* 2 MB aligned, huge pages, NOT zeroed; node < 0: anywhere */

int  ds_model_load(DsModel *m, const char *path);
/* the DSpark draft GGUF (arch dflash) against target t: shares t's embedding and lm_head */
int  ds_draft_load(DsModel *d, const DsModel *t, const char *path);
void ds_model_free(DsModel *m);

typedef struct DsState DsState;

DsState *ds_state_new(const DsModel *m, int ctx);
/* swa_slack: extra sliding-window KV slots, so the state can rewind up to that many positions */
DsState *ds_state_new_slack(const DsModel *m, int ctx, int swa_slack);
void     ds_state_free(DsState *s);
int      ds_state_pos(const DsState *s);
int      ds_state_ctx(const DsState *s);
void     ds_state_reset(DsState *s);
/* Rewind to an earlier position: free within the last DS_MAXT positions (every cache and the
 * compressor states are positional rings) */
void     ds_state_set_pos(DsState *s, int pos);

/* T <= DS_MAXT tokens at the next T positions in one sweep (weights and each routed expert read
 * once for all of them); per token bit-identical to T single-token sweeps. lrow[t] (nv floats)
 * gets token t's logits unless lrow or lrow[t] is NULL. taps (or NULL): [T][ntarget][E], the
 * DSpark target features (mean over the hc copies of the target layers' inputs). 0 = ok. */
int ds_forward_n(const DsModel *m, DsState *s, const int *tok, int T, float *const *lrow, float *taps);
/* DSpark draft (d = ds_draft_load model, s its state): T block tokens at positions pos.. against
 * the injected window (positions < pos); logits of token t into lrow[t]; nothing is committed */
int ds_forward_block(const DsModel *d, DsState *s, int pos, const int *tok, int T, float *const *lrow);
/* DSpark context: target features taps [n][ntarget][E] of committed positions pos0 .. pos0 + n - 1 */
int ds_draft_inject(const DsModel *d, DsState *s, const float *taps, int n, int pos0);
/* compute backend for llama.cpp's remote-backend patch on a UNIX socket (serve.c); with a DSpark
 * draft (or NULL), single-token decodes draft spec_n tokens and verify them in one sweep */
struct DsDraft;
int ds_serve(const DsModel *m, DsState *s, const char *path, struct DsDraft *dr, int spec_n);
/* one token; returns the logits [nv] (or NULL on error) */
const float *ds_forward(const DsModel *m, DsState *s, int token);
/* out[r] = argmax of rows[r][0..n) for r < T (the first maximum), over all threads */
void ds_argmax_rows(float *const *rows, int T, int n, int *out);

/* DS_PROF=1: per thread and phase, work and barrier-wait seconds */
enum { DSP_EMBED, DSP_ENGRAM, DSP_MIX, DSP_PROJ, DSP_QKV, DSP_QB, DSP_INDEX, DSP_ATTN, DSP_WO, DSP_FMIX,
       DSP_ROUTER, DSP_EXP_UP, DSP_EXP_DOWN, DSP_HEAD, DSP_N };
#define DS_PROF_MAXT 1024
#define DS_PROF_PAD  16
extern int ds_prof_on;
extern double ds_prof_work[DS_PROF_MAXT][DS_PROF_PAD], ds_prof_wait[DS_PROF_MAXT][DS_PROF_PAD];
extern const char *const ds_prof_name[DSP_N];

#endif /* DS41_H */
