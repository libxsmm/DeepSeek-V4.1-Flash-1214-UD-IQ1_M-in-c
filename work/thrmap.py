import re, sys
L = open(sys.argv[1]).read().split("\n")
pat = sys.argv[2] if len(sys.argv) > 2 else r"q_b/index q|attention |experts\+shared up|router"
for i, l in enumerate(L):
    m = re.match(r"\s+(" + pat + ")", l)
    if not m: continue
    d = {(int(g), int(r)): float(w) * 1000 for t, g, r, w in re.findall(r"t(\d+) g(\d+)/r(\d+) ([\d.]+)", L[i + 1])}
    print("==", l.split("mean-wait")[0].strip())
    for g in range(8):
        ws = [d[(g, r)] for r in range(64) if (g, r) in d]
        if ws: print(f"g{g}:", " ".join(f"{w:4.0f}" for w in ws))
