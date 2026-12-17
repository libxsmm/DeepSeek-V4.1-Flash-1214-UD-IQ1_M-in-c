#!/bin/bash
# Weight-streaming roofs of the node, per decode kernel and production row length, at SNC,
# socket and node scope (one rank per SNC domain is the TP layout). Run on the compute node:
#   srun -p gnrap -n1 --exclusive benchmarks/roofs.sh [GB]
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p bin-kb && make -s BUILD=build-kb BIN=bin-kb build-kb/gq.o
gcc -O3 -std=gnu11 -march=native -fopenmp -ffp-contract=off -Isrc -Ithird_party benchmarks/kbench.c build-kb/gq.o -o bin-kb/kbench -lnuma -lm
GB=${1:-8}
cores_of() { lscpu -p=CORE,NODE | grep -v '^#' | awk -F, -v n="$1" '$2==n' | sort -u | wc -l; }
nodes=$(lscpu -p=NODE | grep -v '^#' | sort -u | wc -l)
sockets=$(lscpu -p=SOCKET | grep -v '^#' | sort -u | wc -l)
per_socket=$((nodes / sockets))
s0_nodes=$(seq -s, 0 $((per_socket - 1)))
s0_cores=$(lscpu -p=CORE,SOCKET | grep -v '^#' | awk -F, '$2==0' | sort -u | wc -l)
all_cores=$(lscpu -p=CORE | grep -v '^#' | sort -u | wc -l)
# DeepSeek-V4.1 UD-IQ1_M shapes: trunk rows of 5120 / 1280 / 8192, expert gate+up 5120, down 2304
K="${KERNELS:-roof:0 f32:5120 bf16:5120 q8_0:5120:q8 q5_k:5120:q8 q5_k:2304:q8 q6_k:5120:q8 q6_k:1280:q8 q6_k:8192:q8 iq1_s:5120 iq1_s:5120:q8 iq1_s:2304:q8 iq2_xxs:5120:q8 iq2_xxs:2304:q8 iq2_xs:5120:q8 iq2_xs:2304:q8 iq2_s:2304:q8}"
run() {   # label threads numactl-args...
    local lab=$1 nt=$2; shift 2
    for k in $K; do
        IFS=: read -r ty in q <<< "$k"
        echo -n "$lab  "
        if [[ $ty == roof ]]; then
            OMP_NUM_THREADS=$nt OMP_PLACES=cores OMP_PROC_BIND=close numactl "$@" bin-kb/kbench roof "$GB"
        else
            OMP_NUM_THREADS=$nt OMP_PLACES=cores OMP_PROC_BIND=close numactl "$@" bin-kb/kbench "$ty" "$in" "$GB" $q
        fi
    done
}
echo "== L2 (1 core) compute ceilings"
for k in $K; do IFS=: read -r ty in q <<< "$k"; [[ $ty == roof ]] || OMP_NUM_THREADS=1 numactl -C 0 bin-kb/kbench l2 "$ty" "$in" $q; done
run "SNC0 $(cores_of 0)c" "$(cores_of 0)" -N 0 -m 0
run "socket0 ${s0_cores}c" "$s0_cores" -N "$s0_nodes" --localalloc
run "node ${all_cores}c" "$all_cores" --localalloc
