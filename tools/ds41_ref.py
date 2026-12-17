#!/usr/bin/env python3
"""Float64 numpy reference forward of a deepseek41 GGUF (the executable spec of the C engine).

    ds41_ref.py MODEL.gguf OUT --ids 1,2,3 [--taps]

Writes OUT.all.f32: logits [n_tokens][n_vocab] (float32) of every position (one token per step,
the decode recurrence), and with --taps OUT.taps.f32: [n_tokens][n_target_layers][n_embd], the
DSpark target features (mean over the hyper-connection copies of the target layers' inputs).

Mirrors llama.cpp src/models/deepseek41.cpp (ggml-org master) and DeepSeek's inference/model.py
without its fp8 / fp4 activation fake-quantization: hyper-connections (4 copies, Sinkhorn mixes,
the pre-mix lagging one sublayer), MQA latent attention over a sliding window plus top-k
compressed rows (ratio 2 or 1, compressed by kv source layers, selected by index source layers
with a two-level candidate selection), inverse RoPE on the output, grouped low-rank output,
engram n-gram hash memory, sqrt-softplus routed MoE with clamped SwiGLU plus a shared expert.
Only for small models: every weight is dequantized to float64.
"""
import argparse
import math
import re
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(__file__), "..", "..", "llama.cpp-dsv41", "gguf-py")))
import gguf  # noqa: E402
from gguf.quants import dequantize  # noqa: E402


class LazyExperts:
    """expert e of a [n_exp, rows, cols] tensor dequantized on first use (real-model runs)"""

    def __init__(self, t, shape):
        self.t, self.shape, self.cache = t, shape, {}

    def __getitem__(self, e):
        e = int(e)
        if e not in self.cache:
            self.cache[e] = dequantize(np.asarray(self.t.data[e]), self.t.tensor_type).reshape(self.shape[1:])
        return self.cache[e]


class Model:
    def __init__(self, path):
        r = gguf.GGUFReader(path)
        self.kv = {f.name: f.contents() for f in r.fields.values() if not f.name.startswith("tokenizer.")}
        self.t = {t.name: t for t in r.tensors}
        # split GGUF: the other shards' tensors (NAME-0000k-of-0000N.gguf)
        mt = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
        if mt:
            for k in range(1, int(mt.group(3)) + 1):
                sp = f"{mt.group(1)}-{k:05d}-of-{mt.group(3)}.gguf"
                if sp != path:
                    self.t.update({t.name: t for t in gguf.GGUFReader(sp).tensors})
        self.cache = {}
        g = lambda k, d=None: self.kv.get("deepseek41." + k, d)  # noqa: E731
        self.L, self.E, self.H = g("block_count"), g("embedding_length"), g("attention.head_count")
        self.D, self.NR, self.QL = g("attention.key_length"), g("rope.dimension_count"), g("attention.q_lora_rank")
        self.G, self.OL = g("attention.output_group_count"), g("attention.output_lora_rank")
        self.NE, self.K = g("expert_count"), g("expert_used_count")
        self.wscale, self.wnorm = g("expert_weights_scale"), g("expert_weights_norm")
        self.clamp_e, self.clamp_s = g("swiglu_clamp_exp"), g("swiglu_clamp_shexp")
        self.eps, self.swa = g("attention.layer_norm_rms_epsilon"), g("attention.sliding_window")
        self.IH, self.ID, self.topk = g("attention.indexer.head_count"), g("attention.indexer.key_length"), g("attention.indexer.top_k")
        self.ratio = g("attention.compress_ratios")[: self.L]
        self.comp_base, self.base = g("attention.compress_rope_freq_base"), g("rope.freq_base")
        self.yf, self.yorig = g("rope.scaling.factor"), g("rope.scaling.original_context_length")
        self.bfast, self.bslow = g("rope.scaling.yarn_beta_fast"), g("rope.scaling.yarn_beta_slow")
        self.HC, self.iters, self.hc_eps = g("hyper_connection.count"), g("hyper_connection.sinkhorn_iterations"), g("hyper_connection.epsilon")
        kv_src_l, idx_src_l = g("attention.kv_source_layers"), g("attention.indexer.source_layers")
        self.cand_src = g("attention.indexer.candidate_source_layer", -1)
        self.cand_blocks, self.cand_bs = g("attention.indexer.candidate_top_k_blocks", 0), g("attention.indexer.candidate_block_size", 0)
        # each compressed layer reads the KV / top-k of the latest source layer at or before it
        self.kv_src, self.topk_src = [-1] * self.L, [-1] * self.L
        lk = li = -1
        for il in range(self.L):
            lk = il if il in kv_src_l else lk
            li = il if il in idx_src_l else li
            if self.ratio[il]:
                self.kv_src[il], self.topk_src[il] = lk, li
        self.e_layers = list(g("ple.layers", []))
        self.ng, self.nhg, self.pd = g("ple.ngram_size", 0), g("ple.heads_per_ngram", 0), g("embedding_length_per_layer_input", 0)
        self.mult = [int(x) for x in g("ple.layer_multipliers", [])]
        self.offs = [int(x) for x in g("ple.head_offsets", [])]
        self.primes = [int(x) for x in g("ple.head_vocab_sizes", [])]
        self.tmap = [int(x) for x in g("engram.token_map", [])]
        self.pad = self.tmap[g("engram.pad_token_id", 2)] if self.tmap else 0
        self.targets = list(g("dspark.target_layers", []))
        self.nv = int(self.t["output.weight"].shape[1])
        self.freqs = {r: self.rope_freqs(r) for r in set(self.ratio)}

    def W(self, name):
        if name not in self.cache:
            t = self.t[name]
            shape = [int(x) for x in reversed(t.shape)]
            if len(shape) == 3 and "_exps" in name:
                self.cache[name] = LazyExperts(t, shape)
            else:
                # float32 storage (dequantized values are float32-exact); the math upcasts to float64
                self.cache[name] = dequantize(t.data, t.tensor_type).reshape(shape)
        return self.cache[name]

    def has(self, name):
        return name in self.t

    def rope_freqs(self, ratio):
        n = self.NR
        base = self.comp_base if ratio else self.base
        f = 1.0 / base ** (np.arange(0, n, 2, dtype=np.float64) / n)
        if ratio:   # YaRN on the compressed-attention layers only
            corr = lambda rot: n * math.log(self.yorig / (rot * 2 * math.pi)) / (2 * math.log(base))  # noqa: E731
            low, high = max(math.floor(corr(self.bfast)), 0), min(math.ceil(corr(self.bslow)), n - 1)
            ramp = np.clip((np.arange(n // 2) - low) / max(high - low, 1e-3), 0, 1)
            smooth = 1 - ramp
            f = f / self.yf * (1 - smooth) + f * smooth
        return f


def rms(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def rope(x, pos, freqs, inverse=False):
    """adjacent pairs of the last 2*len(freqs) dims of x[..., d], rotated by pos * freqs"""
    n = 2 * len(freqs)
    y = x.copy()
    a, b = x[..., -n::2], x[..., -n + 1::2]
    c, s = np.cos(pos * freqs), np.sin(pos * freqs)
    if inverse:
        s = -s
    y[..., -n::2] = a * c - b * s
    y[..., -n + 1::2] = a * s + b * c
    return y


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class State:
    def __init__(self, m):
        self.win = [dict() for _ in range(m.L)]          # pos -> window kv row
        self.comp = [[] for _ in range(m.L)]              # kv source: compressed rows (roped)
        self.ik = [[] for _ in range(m.L)]                # kv source: index keys (roped)
        self.cst = [None] * m.L                           # ratio-2 source: (kv_state, score_state)
        self.toks = []


def hc_mixes(m, X, b):
    flat = X.reshape(-1)
    mixes = (m.W(b + "_fn.weight") @ flat) / math.sqrt(np.mean(flat * flat) + m.eps)
    sc, base, hc = m.W(b + "_scale.weight"), m.W(b + "_base.weight"), m.HC
    pre = sigmoid(mixes[:hc] * sc[0] + base[:hc]) + m.hc_eps
    post = 2 * sigmoid(mixes[hc:2 * hc] * sc[1] + base[hc:2 * hc])
    comb = (mixes[2 * hc:] * sc[2] + base[2 * hc:]).reshape(hc, hc)    # [src j][dst k]
    comb = np.exp(comb - comb.max(1, keepdims=True))
    comb = comb / comb.sum(1, keepdims=True) + m.hc_eps
    comb = comb / (comb.sum(0, keepdims=True) + m.hc_eps)
    for _ in range(m.iters - 1):
        comb = comb / (comb.sum(1, keepdims=True) + m.hc_eps)
        comb = comb / (comb.sum(0, keepdims=True) + m.hc_eps)
    return pre, post, comb


def hc_post(x, R, post, comb):
    return post[:, None] * x[None, :] + comb.T @ R


def engram(m, il, X, toks, pos):
    e = m.e_layers.index(il)
    ng, nh = m.ng, m.nhg
    ncols = (ng - 1) * nh
    tk, blocked = [], False
    for s in range(ng):
        if s == 0:
            c = m.tmap[toks[pos]] if 0 <= toks[pos] < len(m.tmap) else -1
        else:
            c = m.tmap[toks[pos - s]] if pos - s >= 0 else -1
        blocked = blocked or c < 0
        tk.append(m.pad if blocked else c)
    mult = m.mult[e * ng:(e + 1) * ng]
    ids = []
    rolling = tk[0] * mult[0]
    for o in range(1, ng):
        rolling ^= tk[o] * mult[o]
        for h in range(nh):
            col = e * ncols + (o - 1) * nh + h
            ids.append(rolling % m.primes[col] + m.offs[col])
    t = m.t["per_layer_token_embd.weight"]
    rb = t.data.shape[-1]
    raw = np.asarray(t.data).reshape(-1, rb)
    rows = dequantize(raw[ids], t.tensor_type).astype(np.float64).reshape(-1)
    kv = m.W(f"blk.{il}.engram_kv.weight") @ rows
    E, hc = m.E, m.HC
    key, val = kv[:hc * E].reshape(hc, E), kv[hc * E:]
    gw = m.W(f"blk.{il}.engram_gate.weight")
    Y = X.copy()
    for h in range(hc):
        xn = X[h] / math.sqrt(np.mean(X[h] ** 2) + m.eps)
        kn = key[h] / math.sqrt(np.mean(key[h] ** 2) + m.eps)
        dot = float(np.sum(xn * kn * gw[h])) / math.sqrt(E)
        g = sigmoid(math.copysign(math.sqrt(max(abs(dot), 1e-6)), dot))
        Y[h] = X[h] + g * val
    return Y


def compressor(m, st, il, x, pos):
    b = f"blk.{il}."
    r = m.ratio[il]
    kvp = m.W(b + "attn_compressor_kv.weight") @ x
    if r == 1:
        return rms(kvp, m.W(b + "attn_compressor_norm.weight"), m.eps)
    sc = m.W(b + "attn_compressor_gate.weight") @ x
    if st.cst[il] is None:
        st.cst[il] = (np.zeros((r, m.D)), np.full((r, m.D), -np.inf))
    kst, sst = st.cst[il]
    kst[pos % r], sst[pos % r] = kvp, sc
    if (pos + 1) % r:
        return None
    w = np.exp(sst - sst.max(0, keepdims=True))
    w /= w.sum(0, keepdims=True)
    return rms((kst * w).sum(0), m.W(b + "attn_compressor_norm.weight"), m.eps)


def select_blocks(m, score, n):
    bs = m.cand_bs
    nb = (n + bs - 1) // bs
    bmax = np.array([score[k * bs:min((k + 1) * bs, n)].max() for k in range(nb)])
    bmax[(n - 1) // bs] = np.inf
    order = np.argsort(-bmax, kind="stable")[:min(m.cand_blocks, nb)]
    keep = np.zeros(n, dtype=bool)
    for k in order:
        if bmax[k] > -np.inf:
            keep[k * bs:min((k + 1) * bs, n)] = True
    return keep


def attention(m, st, sh, il, x, pos, dp=lambda n, v: None):
    b = f"blk.{il}."
    H, D, r = m.H, m.D, m.ratio[il]
    fr = m.freqs[r]
    qr = rms(m.W(b + "attn_q_a.weight") @ x, m.W(b + "attn_q_a_norm.weight"), m.eps)
    q = rope((m.W(b + "attn_q_b.weight") @ qr).reshape(H, D), pos, fr)
    kv = rope(rms(m.W(b + "attn_kv.weight") @ x, m.W(b + "attn_kv_a_norm.weight"), m.eps), pos, fr)
    st.win[il][pos] = kv
    dp(f"q-{il}", q)
    dp(f"kv-{il}", kv)
    dp(f"qr_norm-{il}", qr)
    keys = [st.win[il][p] for p in range(max(0, pos - m.swa + 1), pos + 1)]
    if r:
        src = m.kv_src[il]
        if src == il:
            lat = compressor(m, st, il, x, pos)
            if lat is not None:
                gpos = pos + 1 - r
                ik = rms(m.W(b + "indexer.attn_k.weight") @ lat, m.W(b + "indexer.k_norm.weight"), m.eps)
                st.ik[il].append(rope(ik, gpos, fr))
                st.comp[il].append(rope(lat, gpos, fr))
        n = (pos + 1) // r
        if m.topk_src[il] == il:
            sel = []
            if n:
                iq = rope((m.W(b + "indexer.attn_q_b.weight") @ qr).reshape(m.IH, m.ID), pos, fr)
                wts = (m.W(b + "indexer.proj.weight") @ x) / math.sqrt(m.ID * m.IH)
                Kx = np.array(st.ik[src][:n])
                score = (np.maximum(iq @ Kx.T, 0) * wts[:, None]).sum(0)
                if il == m.cand_src:
                    sh["cand"] = select_blocks(m, score, n)
                elif 0 <= m.cand_src < il:
                    score = np.where(sh["cand"][:n], score, -np.inf)
                k = min(m.topk, n)
                sel = sorted(int(i) for i in np.argsort(-score, kind="stable")[:k])
            sh["topk"] = sel
        keys += [st.comp[src][i] for i in sh["topk"]]
    Kt = np.array(keys)
    sink = m.W(b + "attn_sinks.weight")
    s = (q @ Kt.T) / math.sqrt(D)
    mx = s.max(1, keepdims=True)
    p = np.exp(s - mx)
    o = (p @ Kt) / (p.sum(1, keepdims=True) + np.exp(sink[:, None] - mx))
    dp(f"attn_raw-{il}", o)
    o = rope(o, pos, fr, inverse=True)
    dp(f"attn_derope-{il}", o)
    og = o.reshape(m.G, -1)
    wa = m.W(b + "attn_output_a.weight").reshape(m.G, m.OL, -1)
    oa = np.einsum("grd,gd->gr", wa, og).reshape(-1)
    return m.W(b + "attn_output_b.weight") @ oa


def ffn(m, il, x):
    b = f"blk.{il}."
    lg = m.W(b + "ffn_gate_inp.weight") @ x
    probs = np.sqrt(np.logaddexp(0, lg))
    sel = np.argsort(-(probs + m.W(b + "exp_probs_b.bias")), kind="stable")[:m.K]
    w = probs[sel]
    if m.wnorm and m.K > 1:
        w = w / w.sum()
    w = w * m.wscale

    def mlp(g, u, d, c):
        g, u = np.minimum(g @ x, c), np.clip(u @ x, -c, c)
        return d @ (g / (1 + np.exp(-g)) * u)

    ce, cs = m.clamp_e[il], m.clamp_s[il]
    G, U, Dn = m.W(b + "ffn_gate_exps.weight"), m.W(b + "ffn_up_exps.weight"), m.W(b + "ffn_down_exps.weight")
    y = sum(wi * mlp(G[e], U[e], Dn[e], ce) for wi, e in zip(w, sel))
    return y + mlp(m.W(b + "ffn_gate_shexp.weight"), m.W(b + "ffn_up_shexp.weight"), m.W(b + "ffn_down_shexp.weight"), cs)


def step(m, st, tok, pos, taps=None, dump=None):
    def dp(name, v):
        if dump is not None:
            dump.setdefault(name, []).append(np.array(v))
    st.toks.append(tok)
    emb = m.t["token_embd.weight"]
    x0 = dequantize(np.asarray(emb.data)[tok:tok + 1], emb.tensor_type).astype(np.float64).reshape(-1)
    X = np.tile(x0, (m.HC, 1))
    sh = {}
    pre_prev = None
    for il in range(m.L):
        b = f"blk.{il}."
        if il in m.e_layers:
            X = engram(m, il, X, st.toks, pos)
            dp(f"engram_out-{il}", X)
        if taps is not None and il in m.targets:
            taps.append(X.mean(0))
        R = X
        pre_a, post_a, comb_a = hc_mixes(m, X, b + "hc_attn")
        x = X[0] if pre_prev is None else pre_prev @ X
        x = rms(x, m.W(b + "attn_norm.weight"), m.eps)
        dp(f"attn_norm-{il}", x)
        a = attention(m, st, sh, il, x, pos, dp)
        dp(f"attn_out-{il}", a)
        X = hc_post(a, R, post_a, comb_a)
        dp(f"hc_attn_post-{il}", X)
        R = X
        pre_f, post_f, comb_f = hc_mixes(m, X, b + "hc_ffn")
        x = rms(pre_a @ X, m.W(b + "ffn_norm.weight"), m.eps)
        dp(f"ffn_norm-{il}", x)
        y = ffn(m, il, x)
        dp(f"ffn_out-{il}", y)
        X = hc_post(y, R, post_f, comb_f)
        dp(f"l_out-{il}", X)
        pre_prev = pre_f
    x = rms(pre_prev @ X, m.W("output_norm.weight"), m.eps)
    dp("result_norm", x)
    return m.W("output.weight") @ x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--taps", action="store_true")
    ap.add_argument("--dump", action="store_true", help="intermediates OUT.t.<llama.cpp name>.f32 [n_tokens][...]")
    a = ap.parse_args()
    m = Model(a.model)
    st = State(m)
    ids = [int(x) for x in a.ids.split(",")]
    lg, tp = [], []
    dump = {} if a.dump else None
    for pos, tok in enumerate(ids):
        t = [] if a.taps else None
        lg.append(step(m, st, tok, pos, t, dump))
        if a.taps:
            tp.append(np.array(t))
    for k, v in (dump or {}).items():
        np.asarray(v, dtype=np.float32).tofile(f"{a.out}.t.{k}.f32")
    lg = np.array(lg)
    lg.astype(np.float32).tofile(a.out + ".all.f32")
    if a.taps:
        np.array(tp, dtype=np.float32).tofile(a.out + ".taps.f32")
    print("argmax per position:", " ".join(str(int(x)) for x in lg.argmax(-1)))


if __name__ == "__main__":
    main()
