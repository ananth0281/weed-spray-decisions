"""Read-only: how soil, crop and weed look in each band of each map (no training, no GPU)."""
from pathlib import Path
import sys, numpy as np, weed_transfer as T
from weed_stage12 import pool
root = T.tiles_root(Path(sys.argv[1] if len(sys.argv) > 1 else "/home/g700901/ananth/weed/data"))
out = []
for camp, (sensor, ms) in T.CAMP.items():
    for m in ms:
        d = T.load(root, sensor, m); ok, l, x = d["valid"], d["label"], d["img"]
        for name, v in (("soil", 0), ("crop", 1), ("weed", 2)):
            q = ok & (l == v); out.append(f"| {camp} | {m} | {name} | {int(q.sum())} | " + " | ".join(f"{x[b][q].mean():.0f}" for b in range(4)) + " |")
        R, N = x[0][ok], x[3][ok]; nd = (N - R) / np.maximum(N + R, 1); lab = l[ok]
        a = pool(ok, 25) >= 562; w = pool((l == 2) & ok, 25) > 0
        out.append(f"|  | {m} | NDVI-like: soil {nd[lab==0].mean():.2f}, crop {nd[lab==1].mean():.2f}, weed {nd[lab==2].mean():.2f}; weedy 25 cm cells {int((a&w).sum())} of {int(a.sum())} | | | | | |")
print("\n| Campaign | Map | Class | Pixels | R | G | RE | NIR |\n|---|---|---|---|---|---|---|---|\n" + "\n".join(out))
