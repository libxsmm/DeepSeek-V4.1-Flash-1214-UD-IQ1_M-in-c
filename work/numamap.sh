#!/bin/bash
cd /data/nfs_home/egeorgan/kimi3_server/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-in-c
M=/scratch/egeorgan/models/DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf
OMP_NUM_THREADS=256 OMP_PROC_BIND=close OMP_PLACES=cores work/snap-dev/bin/ds41 $M --ids 671,3980,294 --gen 2000 > /tmp/nm.log 2>&1 &
P=$!
sleep 25
python3 - $P <<'PY'
import sys, re, collections
tot = collections.Counter(); bind = collections.Counter()
for l in open(f"/proc/{sys.argv[1]}/numa_maps"):
    f = l.split()
    pol = f[1]
    hp = 2 << 20 if "kernelpagesize_kB=2048" in l else 4096
    for x in f[2:]:
        m = re.match(r"N(\d+)=(\d+)", x)
        if m:
            tot[int(m.group(1))] += int(m.group(2)) * hp
            bind[(pol.split(':')[0] + ':' + (pol.split(':')[1] if ':' in pol else ''), int(m.group(1)))] += int(m.group(2)) * hp
print("GB per node:", {k: round(v / 1e9, 1) for k, v in sorted(tot.items())})
for k, v in sorted(bind.items()):
    if v > 1e9: print(k, round(v / 1e9, 1))
PY
kill $P
