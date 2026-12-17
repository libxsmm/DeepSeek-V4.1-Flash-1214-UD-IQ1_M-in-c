#!/bin/bash
#SBATCH -J dsv41-iq1m
#SBATCH -p gnrap
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 1-00:00:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-in-c/work/logs/%x-%j.out
# First UD-IQ1_M allocation on GNR: kernel roofs (no model needed), then once the download is
# complete: llama.cpp all-position reference logits + decode speed on the 29-token prompt, the
# engine configs of tune2 (accuracy rows vs llama.cpp and the float64 spec), DSpark; then the
# node is held while work/HOLD exists (srun --overlap --jobid follow-ups).
set -uo pipefail
ROOT=/data/nfs_home/egeorgan/kimi3_server/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-in-c
M=/scratch/egeorgan/models/DeepSeek-V4.1-Flash-1214-GGUF
MODEL=$M/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf
DRAFT=$M/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf
LL=/data/nfs_home/egeorgan/kimi3_server/llama.cpp-dsv41/build-gnr/bin
export PATH=/data/nfs_home/egeorgan/bitnet/BitNet/miniforge3/bin:$PATH
OUT=$ROOT/work/runs/iq1m-$SLURM_JOB_ID
SNAP=$ROOT/work/snap-$SLURM_JOB_ID
mkdir -p "$OUT" "$SNAP"
cd "$ROOT"
git log --oneline -1
git archive HEAD | tar -x -C "$SNAP"
make -C "$SNAP" -j64 BUILD=build BIN=bin bin/ds41 bin/test_gq 2>&1 | grep -E " error|warning: [^‘]" || true
B=$SNAP/bin/ds41
hostname; lscpu | grep -E "Model name|NUMA node\(s\)"; cat /sys/kernel/mm/transparent_hugepage/enabled
$SNAP/bin/test_gq | tail -1

echo "== kernel roofs"
"$SNAP/benchmarks/roofs.sh" 8 > "$OUT/roofs.txt" 2>&1
cat "$OUT/roofs.txt"

echo "== waiting for the model $(date +%T)"
while :; do
    n=$(ls $M/UD-IQ1_M/*.gguf 2>/dev/null | wc -l)
    [[ $n == 5 ]] && ! ls $M/.cache/huggingface/download/UD-IQ1_M/*.incomplete > /dev/null 2>&1 && break
    sleep 60
done
date +%T; ls -l $M/UD-IQ1_M
# page cache warm-up (the engine and llama.cpp both mmap the shards)
cat $M/UD-IQ1_M/*.gguf > /dev/null

IDS=$(paste -sd, work/runs/long/unsloth.ids)
echo "== llama.cpp reference (all positions, greedy 32)"
DS_LL_NO_REPACK=1 /usr/bin/time -v numactl --interleave=all $LL/dsv41_logits "$MODEL" "$OUT/ll" --ids "$IDS" --all --gen 32 --threads 128 \
    2> "$OUT/ll.err" | tee "$OUT/ll.txt" | tail -3
grep -E "Maximum resident|Elapsed" "$OUT/ll.err" || true
echo "== llama.cpp decode speed"
for t in 128 256; do
    numactl --interleave=all $LL/llama-bench -m "$MODEL" -p 0 -n 32 -t $t --repack 0 -r 1 2>&1 | grep -E "^\|.*tg|error" || true
done

GEN=${GEN:-64}
run() {   # label threads env...
    local lab=$1 nt=$2; shift 2
    env OMP_NUM_THREADS=$nt OMP_PROC_BIND=close OMP_PLACES=cores DS_PROF=1 "$@" \
        $B "$MODEL" --ids "$IDS" --gen $GEN --all "$OUT/$lab" ${ARGS:-} > "$OUT/$lab.txt" 2>&1
    echo "== $lab ($nt threads) $*"
    grep -E "load|prompt|decode|dspark:|error|failed|Segm" "$OUT/$lab.txt"
    [[ -f $OUT/$lab.all.f32 ]] && python3 tools/cmp_logits.py "$OUT/ll.all.f32" "$OUT/$lab.all.f32" | tail -1
    [[ -f $OUT/$lab.all.f32 && -f work/runs/long/spec.all.f32 ]] && python3 tools/cmp_logits.py work/runs/long/spec.all.f32 "$OUT/$lab.all.f32" | tail -1
}
for cfg in ${CONFIGS:-n2_q8 n2_exact n2_ex8 s1_q8}; do
    case $cfg in
        n2_q8)    run $cfg 256 ;;
        n2_exact) run $cfg 256 DS_Q8=0 ;;
        n2_ex8)   run $cfg 256 DS_TRUNK_Q8=0 ;;
        s1_q8)    run $cfg 128 ;;
    esac
done
sed -n '/^profile/,$p' "$OUT/n2_q8.txt"
GEN=128 ARGS="--dspark $DRAFT --dspark-n 3" run sp_ds3 256 DS_PROF=0
GEN=128 run sp_plain 256 DS_PROF=0
cmp -s <(grep "^greedy:" "$OUT/sp_plain.txt") <(grep "^greedy:" "$OUT/sp_ds3.txt") && echo "ds3: tokens identical" || echo "ds3: TOKENS DIFFER"
touch "$ROOT/work/HOLD"
echo "holding the node (rm $ROOT/work/HOLD to release)"
while [[ -f $ROOT/work/HOLD ]]; do sleep 20; done
