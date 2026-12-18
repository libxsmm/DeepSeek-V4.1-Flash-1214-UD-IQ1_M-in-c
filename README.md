# DeepSeek-V4.1-Flash-1214-UD-IQ1_M-in-c

DeepSeek-V4.1-Flash (1214) inference in C for x86-64 CPUs, for the 1-bit dynamic quantization
[unsloth/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF)
`UD-IQ1_M`. It reads the GGUF directly: no BLAS, no framework, no GPU. It is the
[UD-Q2_K_XL engine](https://github.com/libxsmm/DeepSeek-V4.1-Flash-1214-in-c) plus the kernels for
the 1-bit dynamic types (IQ1_S, Q5_K, IQ4_NL) and step-ordered weight layouts for IQ1_S and IQ2_XXS.

* Decode: one process, tensor parallel over the NUMA nodes (one thread group per SNC domain), int8
  VNNI kernels for every weight type, single-token and multi-token (T <= 8) sweeps.
* DSpark speculative decoding (`--dspark`), serve mode for a llama.cpp front end (`--serve`).
* An exact fp32 path (`DS_Q8=0`) matching a float64 numpy spec of the model.

## Results (2-socket Xeon 6 "Granite Rapids", 2 x 128 cores, SNC3, 6 NUMA nodes)

| Model | Engine decode (ms/token) | tok/s | Weights read per token |
|---|---|---|---|
| UD-IQ1_M (this repo) | 10.3-10.4 per step (median), 10.7 mean of 63 | ~96 | 8.79 GB |
| UD-Q2_K_XL ([sister repo](https://github.com/libxsmm/DeepSeek-V4.1-Flash-1214-in-c)) | 11.6 (median), 11.9 mean of 63 | ~86 | 10.60 GB |
| llama.cpp, UD-IQ1_M, 128 threads | 120 | 8.35 | |

29-token prompt, greedy, 256 threads. With DSpark (`--dspark-n` adaptive) a coding prompt
decodes at 9.3 ms/token (107.6 tok/s) through the CLI.

Accuracy on the 29-token prompt against the float64 spec (`tools/ds41_ref.py`):

* Exact path (`DS_Q8=0`): KL 1.8e-12, no argmax change.
* Int8 path (default): KL 0.08-0.15 on the first 29 positions (llama.cpp: 0.088). Those
  positions flip near-tie expert routes under any fp32 perturbation. Teacher-forced over 200
  further positions, the int8 path is at KL 0.006-0.008 against the exact path.

## Build

```sh
make -j BUILD=build-gnr BIN=bin-gnr          # bin-gnr/ds41, -march=native: build on the CPU you run on
make -j BUILD=build-gnr BIN=bin-gnr test     # kernel tests + tiny-model tests (no real weights needed)
```

gcc (or icx) with OpenMP and libnuma; AVX-512 with VNNI is needed for the int8 kernels (an fp32
AVX-512 path and a portable scalar path exist). `-ffp-contract=off` is part of the Makefile: the
bit-exactness gates depend on it.

## Get the model

```sh
hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF --include "UD-IQ1_M/*" "dspark-*.gguf" --local-dir MODELS
```

## Run

```sh
export OMP_NUM_THREADS=256 OMP_PROC_BIND=close OMP_PLACES=cores    # one thread per physical core
bin-gnr/ds41 MODELS/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf \
    --ids 1,2,3,... --gen 128                                       # token ids of the prompt
bin-gnr/ds41 MODEL.gguf --ids ... --gen 128 --dspark MODELS/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf
bin-gnr/ds41 MODEL.gguf --serve SOCKET --serve-ctx 16384 [--dspark DRAFT.gguf]
```

`--ids` takes token ids (for example from llama.cpp's `llama-tokenize`); `--all OUT` / `--logits OUT`
write fp32 logits of every / the last position. `--serve` speaks the llama.cpp remote-backend
protocol (v2) used by the kimi-k3-in-c llama.cpp front end.

## Best known methods

* **One thread per physical core, close binding, SNC on.** The engine forms one thread group per NUMA
  node of the bound threads; every group keeps node-local copies of the activations and caches, and
  the weights are row-sliced so each group streams only its own node's memory. `numactl` is not
  needed. Hyper-threads do not help.
* **Weights in memory.** Load copies the GGUF into node-bound pages (about 250 GB for UD-IQ1_M on 6
  nodes); keep the model on a local disk or in page cache for fast loads (`DS_DROP_CACHE=1` evicts
  the shards first, for cold-load measurements).
* **Defaults are the GNR-tuned ones.** Useful switches:

| Variable | Default | Meaning |
|---|---|---|
| `DS_Q8` | 1 | 0: exact fp32 path (spec-matching), 1: int8 activations on the VNNI kernels |
| `DS_REPACK` | 3 | bit 1: IQ1_S, bit 2: IQ2_XXS repacked at load into the step-ordered layouts (0: ggml layout) |
| `DS_PFW` | 512 | KB of next-phase weights prefetched into L2 while a thread waits at a barrier |
| `DS_PF`, `DS_PF_IQ` | 1024 | weight prefetch distance (bytes) of the dense / i-quant kernels |
| `DS_DYN_TAIL` | 20 | % of the gate/up cost claimed dynamically at the end of the phase |
| `DS_IQ_COST` | 150 | relative per-byte cost of the routed rows in the gate/up item split |
| `DS_ADAPT` | 1 | DSpark: draft length chosen per step from measured acceptance and costs |
| `DS_GROUPS` | 0 | 0: one group per NUMA node, 1: flat, k >= 2: k equal groups (tests) |

* **Profiling.** `DS_PROF=1` prints per-phase wall / work / wait and GB/s; `DS_PROF_T=k` lists the k
  slowest threads per phase (`work/thrmap.py` maps them by group and rank); `DS_STEPT=1` prints every
  decode step's time; `DS_TRACE=step` dumps a sync timeline for `tools/trace.py`.
* **Checking accuracy.** `--all OUT` with `DS_Q8=0` against `tools/ds41_ref.py`, compared with
  `tools/cmp_logits.py --vocab 129280`. Judge int8 changes on many teacher-forced positions (see
  `work/runs/long/ev229.ids`): the first positions of a short prompt are dominated by near-tie routes.
* **Kernel roofs.** `benchmarks/roofs.sh` (per kernel at L2, SNC, socket and node scope),
  `benchmarks/kbench.c`, `work/perfk.sh` (perf port counts), `work/bsync.sh` (barrier and gather costs).

## Layout

| Path | Contents |
|---|---|
| `src/gq.c`, `src/gq.h` | GEMV kernels of every type (fp32 exact, int8 VNNI), the step-ordered layouts |
| `src/forward.c` | decode state and the forward sweep, tensor parallel over the groups |
| `src/load.c` | GGUF loader, groups, node-bound slices, load-time repacking |
| `src/dspark.c`, `src/serve.c` | DSpark drafter, serve mode |
| `src/team.c`, `src/par.h` | barriers, gathers, wait-time prefetch |
| `tools/` | float64 spec, tiny-model generator, logit comparison, trace analysis |
| `work/` | the cluster scripts, runs and demo used during development (Slurm, GNR) |

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE) (`third_party/ggml_iq_grids.h`: ggml
codebooks, MIT).
