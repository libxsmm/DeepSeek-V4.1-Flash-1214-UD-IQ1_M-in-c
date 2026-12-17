/* SPDX-License-Identifier: Apache-2.0 */
/* gguf.h - GGUF reader (multi-shard). Adapted from the Kimi K3 engine's k3_gguf.
 *
 * A file is [magic][u32 version][u64 n_tensors][u64 n_kv][kv...][tensor infos...][pad to
 * general.alignment][data]. NAME-0000k-of-0000N.gguf shards each have their own header.
 * ne[0] is the innermost axis: a matrix with ne = [in, out] is `out` rows of `in` weights.
 * Every count, length and offset read from a file is bounded before use. */
#ifndef DS_GGUF_H
#define DS_GGUF_H

#include <stdint.h>

typedef struct {
    char   *name;
    int     shard, type, ndim;
    int64_t ne[4];
    int64_t off;            /* absolute byte offset within its shard */
    int64_t nbytes;         /* -1 when the ggml type is not one this engine reads */
} DsTensor;

enum { DS_GV_U8, DS_GV_I8, DS_GV_U16, DS_GV_I16, DS_GV_U32, DS_GV_I32, DS_GV_F32,
       DS_GV_BOOL, DS_GV_STR, DS_GV_ARR, DS_GV_U64, DS_GV_I64, DS_GV_F64 };

typedef struct {
    char    *key;
    int      vt, at;        /* value type; element type of arrays */
    int64_t  i;
    double   f;             /* every numeric value, also integers */
    char    *s;
    int64_t *a;             /* numeric arrays of at most DS_GGUF_MAXARR elements */
    double  *af;            /* the same array as doubles (exact for float arrays) */
    int64_t  na;
} DsKv;

#define DS_GGUF_MAXARR 262144

typedef struct {
    int        nshard;
    int       *fd;
    char     **path;
    DsTensor  *t;
    int        nt;
    int32_t   *bucket;
    int        nbucket;
    DsKv      *kv;          /* metadata of the first shard */
    int        nkv;
    char       arch[64];
} DsGguf;

int  ds_gguf_open(DsGguf *g, const char *path);   /* any shard; 0 = ok */
void ds_gguf_close(DsGguf *g);
const DsTensor *ds_gguf_find(const DsGguf *g, const char *name);
const DsKv     *ds_gguf_kv(const DsGguf *g, const char *key);
/* "<arch>.<key>": numeric value, or def when absent */
double ds_gguf_num(const DsGguf *g, const char *key, double def);
/* Bytes [off, off + n) of a shard into dst (parallel preads when called outside a team). 0 = ok. */
int ds_gguf_read(const DsGguf *g, int shard, int64_t off, int64_t n, void *dst);

#endif /* DS_GGUF_H */
