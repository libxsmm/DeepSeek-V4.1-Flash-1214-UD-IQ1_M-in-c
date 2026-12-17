#!/bin/bash
#SBATCH -J dsv41-spec
#SBATCH -p gnrap
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 02:00:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-in-c/work/logs/%x-%j.out
# One socket (128 cores, 3 SNC groups): plain greedy decode vs DSpark speculative decode with the
# official 1214 drafter; the token streams must be identical; acceptance and ms/token per n.
set -uo pipefail
ROOT=/data/nfs_home/egeorgan/kimi3_server/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-in-c
M=/scratch/egeorgan/models/DeepSeek-V4.1-Flash-1214-GGUF
MODEL=$M/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf
DRAFT=${DRAFT:-$M/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf}
cd "$ROOT"
OUT=$ROOT/work/runs/spec-$SLURM_JOB_ID
mkdir -p "$OUT"
hostname; cat /sys/kernel/mm/transparent_hugepage/enabled; sysctl kernel.numa_balancing
make -j64 BUILD=build-gnr BIN=bin-gnr bin-gnr/ds41 2>&1 | grep -E " error" || true
IDS=${IDS:-$(paste -sd, $(ls work/runs/cmp-*/ref.ids | tail -1))}
[[ -n "$IDS" ]] || { echo "no prompt ids"; exit 1; }
GEN=${GEN:-128}
run() {   # label env...
    local lab=$1; shift
    env OMP_NUM_THREADS=128 OMP_PROC_BIND=close OMP_PLACES=cores "$@" \
        bin-gnr/ds41 "$MODEL" --ids "$IDS" --gen $GEN ${ARGS:-} > "$OUT/$lab.txt" 2>&1
    echo "== $lab $*"
    grep -E "dspark:|load|prompt|decode|error|failed" "$OUT/$lab.txt"
    grep "^greedy:" "$OUT/$lab.txt" | head -c 300; echo
}
run plain
for n in ${NS:-3 2 4}; do
    ARGS="--dspark $DRAFT --dspark-n $n" run ds$n
    if cmp -s <(grep "^greedy:" "$OUT/plain.txt") <(grep "^greedy:" "$OUT/ds$n.txt"); then
        echo "ds$n: tokens identical to plain greedy"
    else
        echo "ds$n: TOKENS DIFFER from plain greedy"
    fi
done
