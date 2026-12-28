"""Read-only check of how WeedMap tiles and labels are stored."""
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image

R = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/g700901/ananth/weed/data/weed/Tiles/RedEdge")

def show(p):
    im = Image.open(p); a = np.array(im)
    v, n = np.unique(a.reshape(-1, a.shape[-1]) if a.ndim == 3 else a.ravel(), axis=0 if a.ndim == 3 else None, return_counts=True)
    o = np.argsort(-n)[:5]
    print(f"  {p.relative_to(R)}: mode={im.mode} {a.dtype} {a.shape} min={a.min()} max={a.max()} different={len(v)}")
    print("     most common:", ", ".join(f"{np.asarray(v[i]).tolist()} x{n[i]}" for i in o))

for m in ("000", "001", "002", "004"):
    g = R / m / "groundtruth"
    N = len(list((R / m / "mask").glob("frame*.png")))
    imap, col, modes, best = Counter(), Counter(), Counter(), (0, 0)
    for i in range(N):
        im = Image.open(g / f"{m}_frame{i:04d}_GroundTruth_iMap.png"); a = np.array(im)
        modes["iMap " + im.mode] += 1
        for v, n in zip(*np.unique(a, return_counts=True)): imap[int(v)] += int(n)
        im = Image.open(g / f"{m}_frame{i:04d}_GroundTruth_color.png"); modes["color " + im.mode] += 1
        c = np.array(im.convert("RGB")).astype(int); r, gr, b = c[..., 0], c[..., 1], c[..., 2]
        red, green = int(((r > 127) & (gr < 100) & (b < 100)).sum()), int(((gr > 127) & (r < 100) & (b < 100)).sum())
        col["red"] += red; col["green"] += green; col["black"] += int((c.sum(-1) == 0).sum()); col["all"] += r.size
        if red > best[0]: best = (red, i)
    print(f"MAP {m}: {N} frames, modes {dict(modes)}")
    print("  iMap values (pixels):", dict(imap.most_common(8)))
    print("  colour labels (pixels):", dict(col))
    f = f"frame{best[1] or N // 2:04d}"
    print(f"  example {f}:")
    for p in sorted(g.glob(f"{m}_{f}*.png")) + [R / m / "mask" / f"{f}.png"]: show(p)
    if m in ("000", "001"):
        for b in ("R", "G", "B", "RE", "NIR", "RGB"):
            p = R / m / "tile" / b / f"{f}.png"
            if p.exists(): show(p)
