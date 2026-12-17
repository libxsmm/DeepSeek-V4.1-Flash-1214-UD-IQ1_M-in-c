#!/bin/bash
# SNC0 (42 cores) streaming GB/s of the int8 IQ kernels vs the weight prefetch distance DS_PF_IQ
# (run on the GNR node: srun --jobid=JOB --overlap -n1 work/pfsweep.sh)
set -euo pipefail
cd "$(dirname "$0")/.."
make -s BUILD=build-kb BIN=bin-kb build-kb/gq.o
gcc -O3 -std=gnu11 -march=native -fopenmp -ffp-contract=off -Isrc -Ithird_party benchmarks/kbench.c build-kb/gq.o -o bin-kb/kbench -lnuma -lm
for k in ${KERNELS:-iq1_sr:5120 iq2_xxsr:5120 iq2_xs:2304 iq2_s:2304}; do
    IFS=: read -r ty in <<< "$k"
    for pf in ${PFS:-0 512 1024 2048 4096}; do
        echo -n "pf $pf  "
        DS_PF_IQ=$pf OMP_NUM_THREADS=42 OMP_PLACES=cores OMP_PROC_BIND=close numactl -N 0 -m 0 bin-kb/kbench "$ty" "$in" 4 q8
    done
done
