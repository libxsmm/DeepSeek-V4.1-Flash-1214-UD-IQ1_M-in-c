#!/usr/bin/env python3
"""Exercise ds41 --serve over its UNIX socket like llama.cpp's remote backend does.

    serve_check.py SOCKET --ids 1,2,3 [--gen N] [--back K]

Decodes the prompt in one batch, N greedy one-token decodes, then truncates K positions back and
decodes the same tokens again: every logits row must match the first pass bit for bit (the state
is positional, so a rewind is a position change). Prints the greedy tokens; exit 1 on mismatch.
"""
import argparse
import socket
import struct
import sys

import numpy as np

OP_INFO, OP_DECODE, OP_TRUNCATE, OP_RESET = 1, 2, 3, 4


def rd(s, n):
    b = b""
    while len(b) < n:
        c = s.recv(n - len(b))
        if not c:
            raise EOFError
        b += c
    return b


def decode(s, nv, ids, pos0, want):
    s.sendall(struct.pack("<IIiI", OP_DECODE, len(ids), pos0, sum(want)))
    s.sendall(struct.pack(f"<{len(ids)}i", *ids) + bytes(want))
    st, _ = struct.unpack("<ii", rd(s, 8))
    if st != 0:
        raise RuntimeError(f"decode status {st}")
    return np.frombuffer(rd(s, 4 * nv * sum(want)), dtype=np.float32).reshape(-1, nv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sock")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--gen", type=int, default=24)
    ap.add_argument("--back", type=int, default=20)
    a = ap.parse_args()
    ids = [int(x) for x in a.ids.split(",")]
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(a.sock)
    s.sendall(struct.pack("<IIiI", OP_INFO, 0, 0, 0))
    nv, ctx, E, cached, minp = struct.unpack("<5i", rd(s, 20))
    print(f"info: vocab {nv} ctx {ctx} embd {E}")
    lg = decode(s, nv, ids, 0, [0] * (len(ids) - 1) + [1])
    toks, rows = list(ids), []
    for _ in range(a.gen):
        t = int(lg[-1].argmax())
        toks.append(t)
        lg = decode(s, nv, [t], len(toks) - 1, [1])
        rows.append(lg[-1].copy())
    print("greedy:", " ".join(str(t) for t in toks[len(ids):]))
    p = len(toks) - a.back
    s.sendall(struct.pack("<IIiI", OP_TRUNCATE, 0, p, 0))
    st, cached, minp = struct.unpack("<3i", rd(s, 12))
    bad = 0
    for q in range(p, len(toks)):
        lg = decode(s, nv, [toks[q]], q, [1])
        k = q - len(ids)
        if k >= 0 and not np.array_equal(lg[-1], rows[k]):
            bad += 1
    print(f"truncate to {p} (status {st}) and replay {len(toks) - p} tokens: {'identical' if not bad else f'{bad} rows DIFFER'}")
    s.close()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
