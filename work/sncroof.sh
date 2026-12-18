#!/bin/bash
# streaming roof and a q8 kernel per SNC domain (are the domains equal?)
cd "$(dirname "$0")/.."
for n in 0 1 2 3 4 5; do
  c=$(lscpu -p=CPU,CORE,NODE | grep -v '^#' | awk -F, -v n=$n '$3==n' | sort -t, -k2,2 -u | cut -d, -f1 | paste -sd,)
  nc=$(echo $c | tr ',' '\n' | wc -l)
  echo -n "node $n ($nc cores) "; OMP_NUM_THREADS=$nc OMP_PROC_BIND=close OMP_PLACES="{$(echo $c | sed 's/,/},{/g')}" numactl -m $n bin-kb/kbench roof 4 | tr -s ' ' | cut -d' ' -f4-6 | tr '\n' ' '
  OMP_NUM_THREADS=$nc OMP_PROC_BIND=close OMP_PLACES="{$(echo $c | sed 's/,/},{/g')}" numactl -m $n bin-kb/kbench q8_0 5120 4 q8 | tr -s ' ' | cut -d' ' -f7-9
done
