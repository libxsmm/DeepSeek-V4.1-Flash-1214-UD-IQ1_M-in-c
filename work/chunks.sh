#!/bin/bash
# streaming GB/s on one SNC domain vs rows per scattered chunk
cd "$(dirname "$0")/.."
make -s BUILD=build-kb BIN=bin-kb build-kb/gq.o
gcc -O3 -std=gnu11 -march=native -fopenmp -ffp-contract=off -Isrc -Ithird_party benchmarks/kbench.c build-kb/gq.o -o bin-kb/kbench -lnuma -lm
for k in ${KERNELS:-iq2_xxsr:5120 q8_0:5120 iq2_xxsr:2304}; do
  IFS=: read -r ty in <<< "$k"
  for c in 0 16 32 64 128 512; do
    echo -n "chunk $c  "; KB_CHUNK=$c OMP_NUM_THREADS=42 OMP_PLACES=cores OMP_PROC_BIND=close numactl -N 0 -m 0 bin-kb/kbench "$ty" "$in" 4 q8
  done
done
