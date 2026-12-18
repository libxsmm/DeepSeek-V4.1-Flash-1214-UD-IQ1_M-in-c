#!/bin/bash
cd "$(dirname "$0")/.."
make -s BUILD=build-kb BIN=bin-kb build-kb/team.o build-kb/load.o build-kb/gguf.o build-kb/gq.o build-kb/forward.o build-kb/dspark.o build-kb/serve.o 2>&1 | grep -v warning
gcc -O3 -march=native -fopenmp -std=gnu11 -Isrc -Ithird_party benchmarks/bench_sync.c build-kb/team.o build-kb/load.o build-kb/gguf.o build-kb/gq.o build-kb/forward.o build-kb/dspark.o build-kb/serve.o -o bin-kb/bench_sync -lnuma -lm 2>&1 | grep -E "error|undefined" | head
for f in 0 2 4 8 16 43; do echo -n "fan $f: "; DS_GBAR_FAN=$f OMP_NUM_THREADS=256 OMP_PLACES=cores OMP_PROC_BIND=close bin-kb/bench_sync 20000 5120 | tail -1; done
