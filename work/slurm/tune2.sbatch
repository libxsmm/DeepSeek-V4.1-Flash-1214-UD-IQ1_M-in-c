#!/bin/bash
#SBATCH -J dsv41-tune
#SBATCH -p gnrap
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 06:00:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-in-c/work/logs/%x-%j.out
# Engine decode tuning on GNR (2 sockets = 6 SNC groups, and 1 socket), built from a snapshot of
# the committed tree (edits during the queue wait cannot break the build). Accuracy rows: every
# position of the 29-token prompt (work/runs/long) for comparison with the float64 spec. At the
# end the allocation is held while work/HOLD exists, for srun --overlap --jobid follow-ups.
set -uo pipefail
ROOT=/data/nfs_home/egeorgan/kimi3_server/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-in-c
M=/scratch/egeorgan/models/DeepSeek-V4.1-Flash-1214-GGUF
MODEL=$M/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf
DRAFT=$M/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf
export PATH=/data/nfs_home/egeorgan/bitnet/BitNet/miniforge3/bin:$PATH
OUT=$ROOT/work/runs/tune-$SLURM_JOB_ID
SNAP=$ROOT/work/snap-$SLURM_JOB_ID
mkdir -p "$OUT" "$SNAP"
cd "$ROOT"
git log --oneline -1
git archive HEAD | tar -x -C "$SNAP"
make -C "$SNAP" -j64 BUILD=build BIN=bin bin/ds41 2>&1 | grep -E " error|warning: [^‘]" || true
B=$SNAP/bin/ds41
hostname; cat /sys/kernel/mm/transparent_hugepage/enabled
IDS=$(paste -sd, work/runs/long/unsloth.ids)
GEN=${GEN:-64}
run() {   # label threads env...
    local lab=$1 nt=$2; shift 2
    env OMP_NUM_THREADS=$nt OMP_PROC_BIND=close OMP_PLACES=cores DS_PROF=1 "$@" \
        $B "$MODEL" --ids "$IDS" --gen $GEN --all "$OUT/$lab" ${ARGS:-} > "$OUT/$lab.txt" 2>&1
    echo "== $lab ($nt threads) $*"
    grep -E "load|prompt|decode|dspark:|error|failed|Segm" "$OUT/$lab.txt"
}
for cfg in ${CONFIGS:-n2_q8 n2_exact n2_ex8 n2_tq_noattn n2_nofold s1_q8 n2_syncoff}; do
    case $cfg in
        n2_q8)        run $cfg 256 ;;
        n2_exact)     run $cfg 256 DS_Q8=0 ;;
        n2_ex8)       run $cfg 256 DS_TRUNK_Q8=0 ;;
        n2_tq_noattn) run $cfg 256 DS_TRUNK_Q8=96 ;;
        n2_nofold)    run $cfg 256 DS_NORM_FOLD=0 DS_QR_PRIV=0 ;;
        s1_q8)        run $cfg 128 ;;
        n2_syncoff)   run $cfg 256 DS_SYNC_OFF=1 ;;
    esac
done
sed -n '/^profile/,$p' "$OUT/n2_q8.txt"
sed -n '/^profile/,$p' "$OUT/n2_exact.txt"
GEN=128 ARGS="--dspark $DRAFT --dspark-n 3" run sp_ds3 256 DS_PROF=0
GEN=128 run sp_plain 256 DS_PROF=0
cmp -s <(grep "^greedy:" "$OUT/sp_plain.txt") <(grep "^greedy:" "$OUT/sp_ds3.txt") && echo "ds3: tokens identical" || echo "ds3: TOKENS DIFFER"
touch "$ROOT/work/HOLD"
echo "holding the node (rm $ROOT/work/HOLD to release)"
while [[ -f $ROOT/work/HOLD ]]; do sleep 20; done
