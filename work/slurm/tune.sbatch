#!/bin/bash
#SBATCH -J dsv41-tune
#SBATCH -p gnrap
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 06:00:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-in-c/work/logs/%x-%j.out
# One allocation for everything (the node is shared with CI): llama.cpp reference, engine
# correctness, decode profile on 1 and 2 sockets (gcc and icx + Intel OpenMP), sync-off, group
# layout, prefetch sweep, kernel roofs, DSpark. STEPS selects a subset.
set -uo pipefail
ROOT=/data/nfs_home/egeorgan/kimi3_server/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-in-c
LL=/data/nfs_home/egeorgan/kimi3_server/llama.cpp-dsv41/build-gnr/bin
M=/scratch/egeorgan/models/DeepSeek-V4.1-Flash-1214-GGUF
MODEL=$M/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf
DRAFT=${DRAFT:-$M/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf}
export PATH=/data/nfs_home/egeorgan/bitnet/BitNet/miniforge3/bin:$PATH
OUT=$ROOT/work/runs/tune-$SLURM_JOB_ID
mkdir -p "$OUT"
cd "$ROOT"
hostname; lscpu | grep -E "Model name|NUMA node"; cat /sys/kernel/mm/transparent_hugepage/enabled; sysctl kernel.numa_balancing
make -j64 BUILD=build-gnr BIN=bin-gnr bin-gnr/ds41 2>&1 | grep -E " error|warning: [^‘]" || true
(
    set +u
    source /swtools/intel/2026.0/oneapi-vars.sh > /dev/null 2>&1 || source /swtools/intel/setvars.sh > /dev/null 2>&1
    make -j64 CC=icx BUILD=build-icx BIN=bin-icx \
        CFLAGS="-O3 -march=native -qopenmp -ffp-contract=off -fno-fast-math -std=gnu11 -g" \
        LDLIBS="-qopenmp -lnuma -lm" bin-icx/ds41 2>&1 | grep -E " error|rror:" || true
)
ICXENV=$(set +u; source /swtools/intel/2026.0/oneapi-vars.sh > /dev/null 2>&1; echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH")
STEPS=${STEPS:-ref cmp perf pf spec roofs}
has() { [[ " $STEPS " == *" $1 "* ]]; }
PROMPT=${PROMPT:-The capital of France is}
GEN=${GEN:-32}

REF=${REFDIR:-$(ls -d work/runs/*/ref.f32 2>/dev/null | tail -1 | xargs -r dirname)}/ref
if has ref || [[ ! -f $REF.f32 ]]; then
    echo "== llama.cpp reference (whole node, interleaved)"
    # DS_LL_NO_REPACK: the CPU repack buffers leave a DSV4 graph node without a backend
    DS_LL_NO_REPACK=1 /usr/bin/time -v numactl --interleave=all $LL/dsv41_logits "$MODEL" "$OUT/ref" \
        --prompt "$PROMPT" --gen 16 --threads 256 2>"$OUT/ref.err" | tee "$OUT/ref.txt"
    grep -E "Maximum resident|Elapsed" "$OUT/ref.err" || true
    REF=$OUT/ref
fi
IDS=$(paste -sd, "$REF.ids" 2>/dev/null)
[[ -n "$IDS" && -f $REF.f32 ]] || { echo "no llama.cpp reference"; tail -20 "$OUT/ref.err"; exit 1; }
echo "ref $REF ids $IDS"

run() {   # label threads [bin] env...
    local lab=$1 nt=$2 b=bin-gnr; shift 2
    if [[ ${1:-} == icx ]]; then b="env $ICXENV KMP_BLOCKTIME=infinite bin-icx"; shift; fi
    env OMP_NUM_THREADS=$nt OMP_PROC_BIND=close OMP_PLACES=cores DS_PROF=1 "$@" \
        $b/ds41 "$MODEL" --ids "$IDS" --gen $GEN --logits "$OUT/$lab" ${ARGS:-} > "$OUT/$lab.txt" 2>&1
    echo "== $lab ($nt threads $b) $*"
    grep -E "groups|load|prompt|decode|dspark:|error|failed|Segm" "$OUT/$lab.txt"
}
cmpref() { python3 tools/cmp_logits.py "$REF.f32" "$OUT/$1.f32" | tail -2; }

if has cmp; then
    run n2_exact 256 DS_Q8=0; cmpref n2_exact; grep "^greedy" "$OUT/n2_exact.txt"; grep "^greedy" "$REF.txt" 2>/dev/null || cat "$REF.ids" | head -c 300
    run n2_q8 256; cmpref n2_q8; grep "^greedy" "$OUT/n2_q8.txt"
    run n2_ex8 256 DS_TRUNK_Q8=0; cmpref n2_ex8
    sed -n '/^profile/,$p' "$OUT/n2_q8.txt"
fi
if has perf; then
    run s1_q8 128; sed -n '/^profile/,$p' "$OUT/s1_q8.txt"
    run n2_q8_icx 256 icx; cmpref n2_q8_icx
    run s1_q8_icx 128 icx
    run n2_syncoff 256 DS_SYNC_OFF=1
    run n2_g2 256 DS_GROUPS=2
    run n2_ht 512 OMP_PLACES=threads
fi
if has pf; then
    for pf in ${PFS:-0 512 1024 2048}; do
        for pfiq in ${PFIQS:-0 1024 2048 4096}; do
            r=$(OMP_NUM_THREADS=256 OMP_PROC_BIND=close OMP_PLACES=cores DS_PF=$pf DS_PF_IQ=$pfiq \
                bin-gnr/ds41 "$MODEL" --ids "$IDS" --gen $GEN | grep "^decode")
            echo "PF=$pf PF_IQ=$pfiq $r"
        done
    done
fi
if has spec; then
    G=${SGEN:-128}
    GEN=$G run sp_plain 256 DS_PROF=0
    for n in ${NS:-3 2 4}; do
        GEN=$G ARGS="--dspark $DRAFT --dspark-n $n" run sp_ds$n 256 DS_PROF=0
        if cmp -s <(grep "^greedy:" "$OUT/sp_plain.txt") <(grep "^greedy:" "$OUT/sp_ds$n.txt"); then
            echo "ds$n: tokens identical to plain greedy"
        else
            echo "ds$n: TOKENS DIFFER from plain greedy"
        fi
    done
fi
if has roofs; then
    benchmarks/roofs.sh 8 2>&1 | tee "$OUT/roofs.txt"
fi
