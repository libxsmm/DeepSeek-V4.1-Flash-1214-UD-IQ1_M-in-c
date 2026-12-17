#!/usr/bin/env python3
"""Write a tiny DeepSeek-V4.1 (arch "deepseek41") GGUF with random weights and the real tensor graph.

Every tensor has the name and ggml type family it has in unsloth's UD-Q2_K_XL: Q8_0 / Q6_K trunk,
IQ2_XS / IQ2_XXS / IQ2_S / IQ3_XXS gate+up, IQ2_XXS / IQ3_XXS / IQ3_S / MXFP4 down, Q8_0 embedding,
Q6_K lm_head and engram projection, Q5_K engram table, BF16 compressor / indexer, F32 small tensors.
The structure is kept: hyper-connections, window + compressed (ratio 2 and 1) attention with
kv / index source layers and a candidate source, engram layers, grouped low-rank output.

    ds41_tiny.py OUT.gguf [--tok SHARD1.gguf] [--vocab N] [--seed S] [--embd E]

--tok copies the tokenizer.* metadata and the engram token map of a real shard 1 (so llama.cpp
can load the model; vocab = that tokenizer's size). Without it the vocabulary is --vocab tokens
and a random token map; only the C engine and ds41_ref.py read the file.
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(__file__), "..", "..", "llama.cpp-dsv41", "gguf-py")))
import gguf  # noqa: E402
from gguf import GGMLQuantizationType as Q  # noqa: E402
from gguf import GGUFValueType as VT  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

ARCH = "deepseek41"
# bytes per block, weights per block, byte offsets of the fp16 block scales
QINFO = {
    Q.Q8_0: (34, 32, (0,)),
    Q.Q5_K: (176, 256, (0, 2)),
    Q.Q6_K: (210, 256, (208,)),
    Q.IQ2_XXS: (66, 256, (0,)),
    Q.IQ2_XS: (74, 256, (0,)),
    Q.IQ2_S: (82, 256, (0,)),
    Q.IQ3_XXS: (98, 256, (0,)),
    Q.IQ3_S: (110, 256, (0,)),
}

CFG = dict(
    n_layer=12, n_embd=256, n_head=4, head_dim=128, n_rot=32, q_lora=256, o_groups=2, o_lora=128,
    n_ff=256, n_expert=16, n_expert_used=4, idx_head=16, idx_dim=64, idx_topk=8, n_swa=8,
    compress=[0, 0, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1], kv_src=[2, 4, 6], idx_src=[2, 4, 6, 8, 10],
    cand_src=6, cand_blocks=3, cand_bs=4, engram_layers=[1, 5], ngram=4, ngram_heads=2, ple_dim=256,
    engram_vocab=1000, cvocab=400, hc=4, sinkhorn=20, hc_eps=1e-6, eps=1e-20, clamp=0.8,
    rope_base=10000.0, comp_rope_base=160000.0, yarn_factor=16.0, yarn_orig=4096, wscale=1.5,
    dspark_targets=[9, 10, 11],
    # (gate/up type, down type) per layer: every expert format of the real quant
    experts=[(Q.IQ2_XS, Q.MXFP4), (Q.IQ2_XS, Q.IQ2_XXS), (Q.IQ2_XXS, Q.IQ2_XXS), (Q.IQ2_XXS, Q.IQ3_XXS),
             (Q.IQ2_XXS, Q.MXFP4), (Q.IQ2_S, Q.IQ3_XXS), (Q.IQ2_S, Q.IQ3_S), (Q.IQ2_S, Q.IQ3_S),
             (Q.IQ3_XXS, Q.IQ3_XXS), (Q.IQ3_XXS, Q.IQ3_S), (Q.IQ3_XXS, Q.MXFP4), (Q.IQ3_XXS, Q.IQ3_XXS)],
    q6k_from=8,   # trunk Q8_0 below this layer, Q6_K from it (layers 0-26 / 27-39 in the real quant)
)


def quant_random(rng, rows, cols, qt, rms):
    """rows x cols weights of type qt as uint8 [rows, row_bytes], dequantized RMS ~ rms."""
    if qt == Q.MXFP4:
        assert cols % 32 == 0
        nb = rows * cols // 32
        blocks = rng.integers(0, 256, size=(nb, 17), dtype=np.uint8)
        # codes are 2 x E2M1 (rms ~6.2 for random nibbles), scale 2^(e - 128)
        e = np.clip(np.round(128 + np.log2(rms / 6.2) + rng.uniform(-1, 1, nb)), 1, 254)
        blocks[:, 0] = e.astype(np.uint8)
        return blocks.reshape(rows, -1)
    bb, bw, doffs = QINFO[qt]
    assert cols % bw == 0
    nb = rows * cols // bw
    blocks = rng.integers(0, 256, size=(nb, bb), dtype=np.uint8)
    base = rng.uniform(0.5, 1.5, size=nb).astype(np.float32)
    for o in doffs:
        blocks[:, o:o + 2] = base.astype(np.float16).view(np.uint8).reshape(nb, 2)
    w = dequantize(blocks.reshape(rows, -1), qt)
    cur = float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
    s = rms / cur
    for o in doffs:
        d = blocks[:, o:o + 2].copy().view(np.float16).astype(np.float32).reshape(nb) * s
        blocks[:, o:o + 2] = d.astype(np.float16).view(np.uint8).reshape(nb, 2)
    return blocks.reshape(rows, -1)


def primes_above(start, n):
    out, c = [], start
    while len(out) < n:
        c += 1
        if c > 1 and all(c % p for p in range(2, int(c ** 0.5) + 1)):
            out.append(c)
    return out


class Tiny:
    def __init__(self, path, rng, as_f32=False, arch=ARCH):
        self.w = gguf.GGUFWriter(path, arch)
        self.rng = rng
        self.as_f32 = as_f32

    def f32(self, name, ggml_shape, arr):
        self.w.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32).reshape(tuple(reversed(ggml_shape))))

    def q(self, name, ggml_shape, qt, rms):
        """ggml_shape = [in, out, (n_expert)]: rows of `in` weights."""
        rows = int(np.prod(ggml_shape[1:]))
        b = quant_random(self.rng, rows, ggml_shape[0], qt, rms)
        if self.as_f32 and name != "per_layer_token_embd.weight":
            self.f32(name, ggml_shape, dequantize(b, qt))
            return
        b = b.reshape(tuple(reversed(ggml_shape[1:])) + (b.shape[-1],))
        self.w.add_tensor(name, b, raw_dtype=qt)

    def bf16(self, name, ggml_shape, arr):
        a = np.ascontiguousarray(arr, dtype=np.float32).reshape(tuple(reversed(ggml_shape)))
        u = a.view(np.uint32)
        r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
        if self.as_f32:
            self.f32(name, ggml_shape, (r.astype(np.uint32) << 16).view(np.float32))
            return
        self.w.add_tensor(name, r.view(np.uint8).reshape(a.shape[:-1] + (a.shape[-1] * 2,)), raw_dtype=Q.BF16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tok", help="real shard 1 to copy the tokenizer and engram token map from")
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--embd", type=int, default=CFG["n_embd"], help="embedding length (multiple of 256)")
    ap.add_argument("--f32", action="store_true", help="store every weight but the engram table as F32 (same values)")
    ap.add_argument("--draft", help="also write a tiny DSpark drafter GGUF here")
    a = ap.parse_args()
    c = dict(CFG, n_embd=a.embd)
    rng = np.random.default_rng(a.seed)

    tok_fields, token_map, cvocab = [], None, c["cvocab"]
    if a.tok:
        r = gguf.GGUFReader(a.tok)
        for f in r.fields.values():
            if f.name.startswith("tokenizer."):
                vt = f.types[0]
                sub = f.types[1] if vt == VT.ARRAY else None
                tok_fields.append((f.name, f.contents(), vt, sub))
        nv = len(r.fields["tokenizer.ggml.tokens"].data)
        token_map = np.array(r.fields[f"{ARCH}.engram.token_map"].contents(), dtype=np.int64)
        cvocab = int(r.fields[f"{ARCH}.engram.compressed_vocab_size"].contents())
    else:
        nv = a.vocab
        token_map = rng.integers(0, cvocab, size=nv)

    t = Tiny(a.out, rng, a.f32)
    w = t.w
    L, E, H, D, NR = c["n_layer"], c["n_embd"], c["n_head"], c["head_dim"], c["n_rot"]
    QL, G, OL, F, NE = c["q_lora"], c["o_groups"], c["o_lora"], c["n_ff"], c["n_expert"]
    IH, ID, HC = c["idx_head"], c["idx_dim"], c["hc"]
    NG, NHG, PD = c["ngram"], c["ngram_heads"], c["ple_dim"]
    ncols = (NG - 1) * NHG
    ne = len(c["engram_layers"])
    p = ARCH
    w.add_string("general.name", "DeepSeek-V4.1-Tiny")
    w.add_uint32(f"{p}.block_count", L)
    w.add_uint32(f"{p}.context_length", 1 << 20)
    w.add_uint32(f"{p}.embedding_length", E)
    w.add_uint32(f"{p}.attention.head_count", H)
    w.add_uint32(f"{p}.attention.head_count_kv", 1)
    w.add_string(f"{p}.rope.scaling.type", "yarn")
    w.add_float32(f"{p}.rope.scaling.factor", c["yarn_factor"])
    w.add_uint32(f"{p}.rope.scaling.original_context_length", c["yarn_orig"])
    w.add_float32(f"{p}.rope.scaling.yarn_beta_fast", 32.0)
    w.add_float32(f"{p}.rope.scaling.yarn_beta_slow", 1.0)
    w.add_float32(f"{p}.rope.freq_base", c["rope_base"])
    w.add_float32(f"{p}.attention.layer_norm_rms_epsilon", c["eps"])
    w.add_uint32(f"{p}.expert_count", NE)
    w.add_uint32(f"{p}.expert_used_count", c["n_expert_used"])
    w.add_uint32(f"{p}.expert_gating_func", 4)
    w.add_uint32(f"{p}.attention.key_length", D)
    w.add_uint32(f"{p}.attention.value_length", D)
    w.add_uint32(f"{p}.rope.dimension_count", NR)
    w.add_uint32(f"{p}.attention.q_lora_rank", QL)
    w.add_uint32(f"{p}.attention.sliding_window", c["n_swa"])
    w.add_uint32(f"{p}.expert_feed_forward_length", F)
    w.add_uint32(f"{p}.expert_shared_count", 1)
    w.add_float32(f"{p}.expert_weights_scale", c["wscale"])
    w.add_bool(f"{p}.expert_weights_norm", True)
    w.add_key_value(f"{p}.swiglu_clamp_exp", [c["clamp"]] * L, VT.ARRAY, VT.FLOAT32)
    w.add_key_value(f"{p}.swiglu_clamp_shexp", [c["clamp"]] * L, VT.ARRAY, VT.FLOAT32)
    w.add_uint32(f"{p}.attention.indexer.head_count", IH)
    w.add_uint32(f"{p}.attention.indexer.key_length", ID)
    w.add_uint32(f"{p}.attention.indexer.top_k", c["idx_topk"])
    w.add_uint32(f"{p}.attention.output_group_count", G)
    w.add_uint32(f"{p}.attention.output_lora_rank", OL)
    w.add_key_value(f"{p}.attention.compress_ratios", c["compress"] + [0, 0, 0], VT.ARRAY, VT.UINT32)
    w.add_float32(f"{p}.attention.compress_rope_freq_base", c["comp_rope_base"])
    w.add_uint32(f"{p}.hyper_connection.count", HC)
    w.add_uint32(f"{p}.hyper_connection.sinkhorn_iterations", c["sinkhorn"])
    w.add_float32(f"{p}.hyper_connection.epsilon", c["hc_eps"])
    w.add_uint32(f"{p}.embedding_length_out", HC * E)
    w.add_key_value(f"{p}.attention.kv_source_layers", c["kv_src"], VT.ARRAY, VT.UINT32)
    w.add_key_value(f"{p}.attention.indexer.source_layers", c["idx_src"], VT.ARRAY, VT.UINT32)
    w.add_int32(f"{p}.attention.indexer.candidate_source_layer", c["cand_src"])
    w.add_uint32(f"{p}.attention.indexer.candidate_top_k_blocks", c["cand_blocks"])
    w.add_uint32(f"{p}.attention.indexer.candidate_block_size", c["cand_bs"])
    # engram: n-gram hash constants, prime bucket ranges back to back in one table
    bound = ((1 << 63) - 1) // cvocab // 2
    mult = [int(v) * 2 + 1 for v in rng.integers(0, bound, size=ne * NG, dtype=np.int64)]
    primes = primes_above(c["engram_vocab"] - 1, ne * ncols)
    offs = list(np.cumsum([0] + primes[:-1]).astype(int))
    nrows = (offs[-1] + primes[-1] + 255) // 256 * 256
    w.add_key_value(f"{p}.ple.layers", c["engram_layers"], VT.ARRAY, VT.UINT32)
    w.add_uint32(f"{p}.ple.ngram_size", NG)
    w.add_uint32(f"{p}.ple.heads_per_ngram", NHG)
    w.add_uint32(f"{p}.embedding_length_per_layer_input", PD)
    w.add_key_value(f"{p}.ple.layer_multipliers", mult, VT.ARRAY, VT.UINT64)
    w.add_key_value(f"{p}.ple.head_offsets", [int(x) for x in offs], VT.ARRAY, VT.UINT64)
    w.add_key_value(f"{p}.ple.head_vocab_sizes", primes, VT.ARRAY, VT.UINT64)
    w.add_uint32(f"{p}.hash_layer_count", 0)
    w.add_uint32(f"{p}.engram.vocab_size", c["engram_vocab"])
    w.add_uint32(f"{p}.engram.pad_token_id", 2)
    w.add_uint32(f"{p}.engram.compressed_vocab_size", cvocab)
    w.add_key_value(f"{p}.engram.token_map", [int(x) for x in token_map], VT.ARRAY, VT.INT32)
    w.add_uint32(f"{p}.dspark.block_size", 5)
    w.add_uint32(f"{p}.dspark.noise_token_id", nv - 1)
    w.add_key_value(f"{p}.dspark.target_layers", c["dspark_targets"], VT.ARRAY, VT.UINT32)
    w.add_uint32(f"{p}.dspark.markov_rank", 256)
    w.add_uint32(f"{p}.dspark.expert_count", NE)
    w.add_uint32(f"{p}.dspark.expert_used_count", 2)
    for name, val, vt, sub in tok_fields:
        w.add_key_value(name, val, vt, sub)

    s_in = 1.0 / math.sqrt(E)
    norm = lambda n: 1.0 + 0.1 * rng.standard_normal(n)  # noqa: E731
    mix = (2 + HC) * HC

    t.q("token_embd.weight", [E, nv], Q.Q8_0, 1.0)
    t.q("output.weight", [E, nv], Q.Q6_K, 2.0 * s_in)
    t.f32("output_norm.weight", [E], norm(E))
    t.q("per_layer_token_embd.weight", [PD, nrows], Q.Q5_K, 1.0)
    for il in range(L):
        b = f"blk.{il}."
        tq = Q.Q6_K if il >= c["q6k_from"] else Q.Q8_0
        r = c["compress"][il]
        t.f32(b + "attn_norm.weight", [E], norm(E))
        t.f32(b + "attn_sinks.weight", [H], rng.standard_normal(H))
        t.q(b + "attn_q_a.weight", [E, QL], tq, s_in)
        t.f32(b + "attn_q_a_norm.weight", [QL], norm(QL))
        # large q / kv so the attention is far from uniform
        t.q(b + "attn_q_b.weight", [QL, H * D], tq, 3.0 / math.sqrt(QL))
        t.q(b + "attn_kv.weight", [E, D], tq, s_in)
        t.f32(b + "attn_kv_a_norm.weight", [D], 2.0 * norm(D))
        t.q(b + "attn_output_a.weight", [H * D // G, G * OL], tq, 1.0 / math.sqrt(H * D // G))
        t.q(b + "attn_output_b.weight", [G * OL, E], tq, 1.0 / math.sqrt(G * OL))
        for k in ("attn", "ffn"):
            t.f32(b + f"hc_{k}_fn.weight", [HC * E, mix], rng.standard_normal((mix, HC * E)) / math.sqrt(HC * E))
            t.f32(b + f"hc_{k}_base.weight", [mix], rng.standard_normal(mix) * 0.5)
            t.f32(b + f"hc_{k}_scale.weight", [3], rng.uniform(0.5, 2.0, 3))
        if il in c["kv_src"]:
            t.bf16(b + "attn_compressor_kv.weight", [E, D], rng.standard_normal((D, E)) * s_in)
            t.f32(b + "attn_compressor_norm.weight", [D], norm(D))
            if r > 1:
                t.bf16(b + "attn_compressor_gate.weight", [E, D], rng.standard_normal((D, E)) * 2 * s_in)
            t.bf16(b + "indexer.attn_k.weight", [D, ID], rng.standard_normal((ID, D)) / math.sqrt(D))
            t.f32(b + "indexer.k_norm.weight", [ID], norm(ID))
        if il in c["idx_src"]:
            t.bf16(b + "indexer.attn_q_b.weight", [QL, IH * ID], rng.standard_normal((IH * ID, QL)) / math.sqrt(QL))
            t.bf16(b + "indexer.proj.weight", [E, IH], rng.standard_normal((IH, E)) * s_in)
        if il in c["engram_layers"]:
            t.q(b + "engram_kv.weight", [ncols * PD, E * (HC + 1)], Q.Q6_K, 2.0 / math.sqrt(ncols * PD))
            t.f32(b + "engram_gate.weight", [E, HC], norm(HC * E).reshape(HC, E))
        t.f32(b + "ffn_gate_inp.weight", [E, NE], rng.standard_normal((NE, E)) * s_in)
        t.f32(b + "exp_probs_b.bias", [NE], rng.standard_normal(NE) * 0.3)
        t.f32(b + "exp_probs_b_vl.bias", [NE], rng.standard_normal(NE) * 0.3)
        t.f32(b + "ffn_norm.weight", [E], norm(E))
        tgu, tdn = c["experts"][il]
        t.q(b + "ffn_gate_exps.weight", [E, F, NE], tgu, 2.0 * s_in)
        t.q(b + "ffn_up_exps.weight", [E, F, NE], tgu, 2.0 * s_in)
        t.q(b + "ffn_down_exps.weight", [F, E, NE], tdn, 1.0 / math.sqrt(F))
        t.q(b + "ffn_gate_shexp.weight", [E, F], tq, 2.0 * s_in)
        t.q(b + "ffn_up_shexp.weight", [E, F], tq, 2.0 * s_in)
        t.q(b + "ffn_down_shexp.weight", [F, E], tq, 1.0 / math.sqrt(F))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.out}: vocab {nv}, {L} layers, engram table {nrows} rows")
    if a.draft:
        write_draft(a.draft, c, np.random.default_rng(a.seed + 1), nv)


def write_draft(path, c, rng, nv):
    """A tiny DSpark drafter (arch dflash): 3 window-only stages, MXFP4 experts, fc over the
    target features, Markov head; borrows the target's embedding and lm_head."""
    t = Tiny(path, rng, arch="dflash")
    w = t.w
    E, H, D, NR, QL, G, OL, F = c["n_embd"], c["n_head"], c["head_dim"], c["n_rot"], c["q_lora"], c["o_groups"], c["o_lora"], c["n_ff"]
    HC, NS, NE, MR, nt = c["hc"], 3, 8, 256, len(c["dspark_targets"])
    p = "dflash"
    w.add_uint32(f"{p}.block_count", NS)
    w.add_uint32(f"{p}.context_length", 1 << 20)
    w.add_uint32(f"{p}.embedding_length", E)
    w.add_uint32(f"{p}.feed_forward_length", F)
    w.add_uint32(f"{p}.attention.head_count", H)
    w.add_uint32(f"{p}.attention.head_count_kv", 1)
    w.add_uint32(f"{p}.attention.key_length", D)
    w.add_uint32(f"{p}.attention.value_length", D)
    w.add_uint32(f"{p}.rope.dimension_count", NR)
    w.add_float32(f"{p}.rope.freq_base", c["rope_base"])
    w.add_float32(f"{p}.attention.layer_norm_rms_epsilon", c["eps"])
    w.add_uint32(f"{p}.attention.q_lora_rank", QL)
    w.add_uint32(f"{p}.attention.sliding_window", c["n_swa"])
    w.add_uint32(f"{p}.expert_count", NE)
    w.add_uint32(f"{p}.expert_used_count", 3)
    w.add_uint32(f"{p}.expert_feed_forward_length", F)
    w.add_uint32(f"{p}.expert_shared_count", 1)
    w.add_float32(f"{p}.expert_weights_scale", c["wscale"])
    w.add_bool(f"{p}.expert_weights_norm", True)
    w.add_uint32(f"{p}.expert_gating_func", 4)
    w.add_key_value(f"{p}.swiglu_clamp_exp", [c["clamp"]] * NS, VT.ARRAY, VT.FLOAT32)
    w.add_key_value(f"{p}.swiglu_clamp_shexp", [c["clamp"]] * NS, VT.ARRAY, VT.FLOAT32)
    w.add_uint32(f"{p}.attention.output_group_count", G)
    w.add_uint32(f"{p}.attention.output_lora_rank", OL)
    w.add_key_value(f"{p}.attention.compress_ratios", [0] * NS, VT.ARRAY, VT.UINT32)
    w.add_uint32(f"{p}.hyper_connection.count", HC)
    w.add_uint32(f"{p}.hyper_connection.sinkhorn_iterations", c["sinkhorn"])
    w.add_float32(f"{p}.hyper_connection.epsilon", c["hc_eps"])
    w.add_bool(f"{p}.hyper_connection.single_pass", True)
    w.add_uint32(f"{p}.block_size", 5)
    w.add_key_value(f"{p}.target_layers", c["dspark_targets"], VT.ARRAY, VT.UINT32)
    w.add_bool(f"{p}.sample_from_anchor", True)
    w.add_bool(f"{p}.has_confidence_head", True)
    s_in = 1.0 / math.sqrt(E)
    norm = lambda n: 1.0 + 0.1 * rng.standard_normal(n)  # noqa: E731
    mix = (2 + HC) * HC
    t.q("fc.weight", [nt * E, E], Q.Q8_0, 1.0 / math.sqrt(nt * E))
    t.f32("enc.output_norm.weight", [E], norm(E))
    t.f32("output_norm.weight", [E], norm(E))
    t.bf16("markov_w1.weight", [MR, nv], rng.standard_normal((nv, MR)))
    t.bf16("markov_w2.weight", [MR, nv], rng.standard_normal((nv, MR)) * 0.5 / math.sqrt(MR))
    t.f32("conf_proj.weight", [E + MR, 1], rng.standard_normal(E + MR) * 0.05)
    for il in range(NS):
        b = f"blk.{il}."
        t.f32(b + "attn_norm.weight", [E], norm(E))
        t.f32(b + "attn_sinks.weight", [H], rng.standard_normal(H))
        t.q(b + "attn_q_a.weight", [E, QL], Q.Q8_0, s_in)
        t.f32(b + "attn_q_a_norm.weight", [QL], norm(QL))
        t.q(b + "attn_q_b.weight", [QL, H * D], Q.Q8_0, 3.0 / math.sqrt(QL))
        t.q(b + "attn_kv.weight", [E, D], Q.Q8_0, s_in)
        t.f32(b + "attn_kv_a_norm.weight", [D], 2.0 * norm(D))
        t.q(b + "attn_output_a.weight", [H * D // G, G * OL], Q.Q8_0, 1.0 / math.sqrt(H * D // G))
        t.q(b + "attn_output_b.weight", [G * OL, E], Q.Q8_0, 1.0 / math.sqrt(G * OL))
        for k in ("attn", "ffn"):
            t.f32(b + f"hc_{k}_fn.weight", [HC * E, mix], rng.standard_normal((mix, HC * E)) / math.sqrt(HC * E))
            t.f32(b + f"hc_{k}_base.weight", [mix], rng.standard_normal(mix) * 0.5)
            t.f32(b + f"hc_{k}_scale.weight", [3], rng.uniform(0.5, 2.0, 3))
        t.f32(b + "ffn_gate_inp.weight", [E, NE], rng.standard_normal((NE, E)) * s_in)
        t.f32(b + "exp_probs_b.bias", [NE], rng.standard_normal(NE) * 0.3)
        t.f32(b + "ffn_norm.weight", [E], norm(E))
        t.q(b + "ffn_gate_exps.weight", [E, F, NE], Q.MXFP4, 2.0 * s_in)
        t.q(b + "ffn_up_exps.weight", [E, F, NE], Q.MXFP4, 2.0 * s_in)
        t.q(b + "ffn_down_exps.weight", [F, E, NE], Q.MXFP4, 1.0 / math.sqrt(F))
        t.q(b + "ffn_gate_shexp.weight", [E, F], Q.Q8_0, 2.0 * s_in)
        t.q(b + "ffn_up_shexp.weight", [E, F], Q.Q8_0, 2.0 * s_in)
        t.q(b + "ffn_down_shexp.weight", [F, E], Q.Q8_0, 1.0 / math.sqrt(F))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {path}: DSpark draft, {NS} stages, {NE} experts")


if __name__ == "__main__":
    main()
