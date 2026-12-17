#!/bin/bash
#SBATCH -J dsv41-spec-long
#SBATCH -p emr
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 12:00:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-in-c/work/logs/%x-%j.out
# float64 numpy spec (tools/ds41_ref.py) of UD-IQ1_M on every position of the 29-token prompt
# (work/runs/long/unsloth.ids): the accuracy reference of the engine's exact and int8 modes.
set -uo pipefail
ROOT=/data/nfs_home/egeorgan/kimi3_server/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-in-c
MODEL=/scratch/egeorgan/models/DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf
cd "$ROOT"
hostname
IDS=$(paste -sd, work/runs/long/unsloth.ids)
/usr/bin/time -v /data/nfs_home/egeorgan/bitnet/BitNet/miniforge3/bin/python3 tools/ds41_ref.py "$MODEL" work/runs/long/spec --ids "$IDS" \
    > work/runs/long/spec.log 2>&1
tail -25 work/runs/long/spec.log
