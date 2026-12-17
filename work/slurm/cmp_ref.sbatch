#!/bin/bash
#SBATCH -J dsv41-cmp
#SBATCH -p gnrap
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 04:00:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-in-c/work/logs/%x-%j.out
# Real model: llama.cpp reference logits + greedy tokens, then the engine on the same ids, on one
# socket (128 cores, its 3 SNC nodes: one thread group each). Exact fp32 and int8 activations.
set -uo pipefail
ROOT=/data/nfs_home/egeorgan/kimi3_server/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-in-c
LL=/data/nfs_home/egeorgan/kimi3_server/llama.cpp-dsv41/build-gnr/bin
MODEL=/scratch/egeorgan/models/DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf
export PATH=/data/nfs_home/egeorgan/bitnet/BitNet/miniforge3/bin:$PATH
OUT=$ROOT/work/runs/cmp-$SLURM_JOB_ID
mkdir -p "$OUT"
cd "$ROOT"
hostname; lscpu | grep -E "Model name|NUMA node"; numactl -H | grep -E "available|size"; cat /sys/kernel/mm/transparent_hugepage/enabled; sysctl kernel.numa_balancing
make -j64 BUILD=build-gnr BIN=bin-gnr bin-gnr/ds41 2>&1 | grep -E " error|warning: [^‘]" || true
PROMPT=${PROMPT:-The capital of France is}
GEN=${GEN:-16}
if [[ -z "${REFDIR:-}" ]]; then
    echo "== llama.cpp reference (whole node, interleaved)"
    # DS_LL_NO_REPACK: the CPU repack buffers leave a DSV4 graph node without a backend (GGML_ASSERT cur_backend_id)
    DS_LL_NO_REPACK=1 /usr/bin/time -v numactl --interleave=all $LL/dsv41_logits "$MODEL" "$OUT/ref" --prompt "$PROMPT" --gen $GEN --threads 128 \
        2>"$OUT/ref.err" | tee "$OUT/ref.txt"
    grep -E "Maximum resident|Elapsed" "$OUT/ref.err" || true
    REF=$OUT/ref
else
    REF=$REFDIR/ref
fi
IDS=$(paste -sd, "$REF.ids")
[[ -n "$IDS" && -f $REF.f32 ]] || { echo "no llama.cpp reference"; exit 1; }
run() {   # label env...
    local lab=$1; shift
    echo "== engine $lab ($*), ids $IDS"
    env OMP_NUM_THREADS=128 OMP_PROC_BIND=close OMP_PLACES=cores DS_PROF=1 "$@" \
        bin-gnr/ds41 "$MODEL" --ids "$IDS" --gen $GEN --logits "$OUT/$lab" > "$OUT/$lab.txt" 2>&1
    grep -E "groups|ranges|load|prompt|greedy|decode|error|failed" "$OUT/$lab.txt"
    python3 tools/cmp_logits.py "$REF.f32" "$OUT/$lab.f32" | tail -2
    for s in 1 2 3 4 5 6 7; do [[ -f $REF.f32.$s && -f $OUT/$lab.f32.$s ]] && python3 tools/cmp_logits.py "$REF.f32.$s" "$OUT/$lab.f32.$s" | head -1; done
}
for cfg in ${CONFIGS:-exact q8 ex8}; do
    case $cfg in
        exact) run exact DS_Q8=0 ;;
        q8)    run q8 ;;
        ex8)   run ex8 DS_TRUNK_Q8=0 ;;
    esac
done
