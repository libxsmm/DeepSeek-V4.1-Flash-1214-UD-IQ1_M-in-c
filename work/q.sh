#!/bin/bash
# Quick engine runs on the held GNR allocation (srun --jobid=JOB --overlap -n1 work/q.sh ...):
# builds the working tree into work/snap-dev, then runs each config "label threads [ENV=V ...]"
# (configs separated by ';') on the 29-token prompt with the profiler.
set -uo pipefail
ROOT=/data/nfs_home/egeorgan/kimi3_server/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-in-c
MODEL=${MODEL:-/scratch/egeorgan/models/DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf}
S=$ROOT/work/snap-dev
mkdir -p "$S" "$ROOT/work/runs/dev"
rsync -ac --delete "$ROOT/src" "$ROOT/third_party" "$ROOT/Makefile" "$S/"
make -C "$S" -j64 BUILD=build BIN=bin bin/ds41 2>&1 | grep -E " error|warning: [^‘]" || true
IDS=${IDS:-$(paste -sd, "$ROOT/work/runs/long/unsloth.ids")}
IFS=';' read -ra CF <<< "$1"
for c in "${CF[@]}"; do
    read -ra a <<< "$c"
    lab=${a[0]} nt=${a[1]}
    env OMP_NUM_THREADS=$nt OMP_PROC_BIND=close OMP_PLACES=${PLACES:-cores} DS_PROF=1 "${a[@]:2}" \
        "$S/bin/ds41" "$MODEL" --ids "$IDS" --gen ${GEN:-64} ${ARGS:-} > "$ROOT/work/runs/dev/$lab.txt" 2>&1
    echo "== $lab ($nt) ${a[*]:2}"
    grep -E "^decode|dspark:|error|failed" "$ROOT/work/runs/dev/$lab.txt"
    [[ -n "${PROF:-}" ]] && sed -n '/^profile/,$p' "$ROOT/work/runs/dev/$lab.txt" | tail -n +3
done
