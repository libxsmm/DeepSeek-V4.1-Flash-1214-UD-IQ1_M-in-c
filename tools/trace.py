#!/usr/bin/env python3
"""Critical-path summary of a DS_TRACE timeline (forward.c): every thread passes the same syncs in
the same order, so event k lines up across threads. For each event: the slowest thread's work since
its previous release, the step from the previous release front, and which group arrived last.

    trace.py ds41_trace.bin [--per-layer]
"""
import collections
import struct
import sys

PH = ["embed", "engram", "attn mix+norm", "q_a/kv proj", "qr/kv/compress", "q_b/index q", "index top-k",
      "attention", "wo_a/wo_b", "ffn mix+norm", "router", "experts+shared up", "experts down", "lm_head"]


def load(path):
    d = open(path, "rb").read()
    (nt,), o = struct.unpack_from("<i", d, 0), 4
    th = []
    for _ in range(nt):
        t, g, r, n = struct.unpack_from("<4i", d, o)
        o += 16
        ev = [struct.unpack_from("<ddhhhh", d, o + 24 * i) for i in range(n)]
        o += 24 * n
        th.append((t, g, r, ev))
    return th


def main():
    th = load(sys.argv[1])
    n = min(len(e) for *_, e in th)
    if any(len(e) != n for *_, e in th):
        print("warning: event counts differ", collections.Counter(len(e) for *_, e in th))
    G = max(g for _, g, _, _ in th) + 1
    rel_prev = [0.0] * len(th)
    front = 0.0
    agg = collections.defaultdict(lambda: [0.0, 0.0, 0, collections.Counter()])   # phase,kind -> step, work, count, last group
    rows = []
    for k in range(n):
        ph, il, kind = th[0][3][k][2], th[0][3][k][3], th[0][3][k][4]
        work = [th[i][3][k][0] - rel_prev[i] for i in range(len(th))]
        arr = [th[i][3][k][0] for i in range(len(th))]
        rel = [th[i][3][k][1] for i in range(len(th))]
        imax = max(range(len(th)), key=lambda i: arr[i])
        newfront = max(rel)
        step = newfront - front
        a = agg[(ph, kind)]
        a[0] += step
        a[1] += max(work)
        a[2] += 1
        a[3][th[imax][1]] += 1
        rows.append((k, PH[ph] if ph < len(PH) else ph, il, kind, step * 1e6, max(work) * 1e6,
                     (max(arr) - min(arr)) * 1e6, (newfront - max(arr)) * 1e6, th[imax][1], th[imax][2]))
        front = newfront
        rel_prev = rel
    tot = front
    print(f"{len(th)} threads, {G} groups, {n} sync events, step {tot * 1e3:.3f} ms")
    print(f"{'phase':18s} kind  n   step ms  max-work ms  latency ms  last group (count)")
    sw = sl = 0.0
    for (ph, kind), (st, wk, c, lg) in sorted(agg.items(), key=lambda x: -x[1][0]):
        name = PH[ph] if ph < len(PH) else str(ph)
        sw += wk
        sl += st - wk
        print(f"{name:18s} {'gath' if kind else 'sync'} {c:4d} {st * 1e3:8.3f}  {wk * 1e3:9.3f}  {(st - wk) * 1e3:9.3f}   "
              + " ".join(f"g{g}:{v}" for g, v in sorted(lg.items())))
    print(f"total: step {tot * 1e3:.3f} ms = slowest-thread work {sw * 1e3:.3f} + sync/skew {sl * 1e3:.3f}")
    # per-group mean work by phase (systematically slower groups)
    work = collections.defaultdict(lambda: collections.defaultdict(list))
    for t, g, r, ev in th:
        prev, w = 0.0, collections.Counter()
        for k in range(n):
            w[ev[k][2]] += ev[k][0] - prev
            prev = ev[k][1]
        for ph, v in w.items():
            work[ph][g].append(v)
    print("mean work ms by group: " + "  ".join(f"g{g}" for g in range(G)))
    for ph in sorted(work, key=lambda p: -max(sum(v) / len(v) for v in work[p].values())):
        print(f"  {PH[ph] if ph < len(PH) else ph:18s}" + " ".join(f"{sum(work[ph][g]) / len(work[ph][g]) * 1e3:6.3f}" for g in range(G)))
    if "--per-layer" in sys.argv:
        print(" k   phase              il kind  step_us  maxwork_us  arr_spread_us  rel-after-last_us  last(g,r)")
        for r in rows:
            print(f"{r[0]:4d} {r[1]:18s} {r[2]:3d} {r[3]}  {r[4]:8.1f}  {r[5]:9.1f}  {r[6]:9.1f}  {r[7]:9.1f}   g{r[8]} r{r[9]}")


if __name__ == "__main__":
    main()
