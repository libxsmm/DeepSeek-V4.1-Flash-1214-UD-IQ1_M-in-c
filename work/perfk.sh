#!/bin/bash
# port/uop profile of one int8 kernel in L2 (kbench l2) on one core
cd "$(dirname "$0")/.."
make -s BUILD=build-kb BIN=bin-kb build-kb/gq.o
gcc -O3 -std=gnu11 -march=native -fopenmp -ffp-contract=off -Isrc -Ithird_party benchmarks/kbench.c build-kb/gq.o -o bin-kb/kbench -lnuma -lm
for k in ${KERNELS:-iq1_sr:5120 iq2_xxsr:5120}; do
  IFS=: read -r ty in <<< "$k"
  echo "== $ty $in"
  OMP_NUM_THREADS=1 perf stat -e cycles,instructions,uops_issued.any,uops_dispatched.port_0,uops_dispatched.port_1,uops_dispatched.port_2_3_10,uops_dispatched.port_5_11,uops_dispatched.port_6,mem_load_retired.l1_miss,cycle_activity.stalls_total,resource_stalls.scoreboard -- numactl -C 4 bin-kb/kbench l2 "$ty" "$in" q8 2>&1 | grep -vE "^$|Performance|seconds"
done
