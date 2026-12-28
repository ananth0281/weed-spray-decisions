#!/usr/bin/env python3
"""One test: does a 10% missed-weed limit, set in one campaign, still hold in another?

Germany (000, 001, 002, 004) <-> Switzerland (006, 007), four shared bands: red, green, red-edge, NIR.
Maps 003 and 005 are never read; they stay closed for the final test.
"""
import argparse, csv, json, math, random, sys, time, zipfile
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
import segmentation_models_pytorch as smp
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from weed_stage12 import GRID, TH, TW, BLOCK, CROP, MAX_MISSED, TOPK, read, first_channel, seam_error, log

BANDS = ["R", "G", "RE", "NIR"]
CAMP = {"Germany": ("RedEdge", ["000", "001", "002", "004"]), "Switzerland": ("Sequoia", ["006", "007"])}
G = 25
LIMIT_MISSED, LIMIT_WASTE = 15.0, 20.0              # fixed before the run


def tiles_root(data):
    for p in sorted(data.rglob("RedEdge/000/groundtruth")): return p.parents[2]
    sys.exit(f"ERROR: no RedEdge/000/groundtruth under {data}")


def unpack(root, sensor, m):
    d = root / sensor / m
    if (d / "groundtruth").is_dir() and (d / "tile").is_dir(): return d
    z = root / sensor / f"{m}.zip"
    if not z.exists(): sys.exit(f"ERROR: {z} is missing")
    log("unpacking", z)
    with zipfile.ZipFile(z) as f:
        names = [n for n in f.namelist() if not n.startswith("__MACOSX")]
        f.extractall(d.parent if any(n.startswith(m + "/") for n in names) else d, names)
    if not (d / "groundtruth").is_dir(): sys.exit(f"ERROR: {z} has an unexpected layout: {names[:3]}")
    return d


def load(root, sensor, m):
    d = unpack(root, sensor, m); n = len(list((d / "mask").glob("frame*.png"))); names = [f"frame{i:04d}" for i in range(n)]
    band = {b: [first_channel(read(d / "tile" / b / f"{f}.png")) for f in names] for b in BANDS}
    white = [(lambda a: a if a.ndim == 2 else a.max(-1))(read(d / "mask" / f"{f}.png")) > 0 for f in names]
    image = [(band["G"][i] > 0) | (band["R"][i] > 0) for i in range(n)]
    same = np.mean([(w == i).mean() for w, i in zip(white, image)])
    if max(same, 1 - same) < 0.95: sys.exit(f"ERROR: map {m}: the mask does not match the image")
    valid = white if same > 0.5 else [~w for w in white]
    lab, bad = [], 0
    for f in names:
        l = first_channel(read(d / "groundtruth" / f"{m}_{f}_GroundTruth_iMap.png")).astype(np.int32)
        if not set(np.unique(l).tolist()) <= {0, 1, 2, 10000}: sys.exit(f"ERROR: map {m} {f}: labels {np.unique(l)}")
        l = np.where(l == 10000, 1, l); c = read(d / "groundtruth" / f"{m}_{f}_GroundTruth_color.png")
        c = np.repeat(c[..., None], 3, -1) if c.ndim == 2 else c[..., :3]
        bad += int(((c > 127) != np.stack([l == 2, l == 1, l < 0], -1)).any(-1).sum()); lab.append(l)
    if bad / (n * TH * TW) > 0.001: sys.exit(f"ERROR: map {m}: {bad} pixels differ between number and colour labels")
    tries = []
    for r in range(4, n // 4 + 1):
        if n % r == 0:
            for o in ("row", "col"):
                e, k = seam_error(band["G"], valid, r, n // r, o); tries.append((e if k else 1e9, r, n // r, o))
    tries.sort(); e, rows, cols, order = tries[0]
    if m in GRID and (rows, cols) != GRID[m]: sys.exit(f"ERROR: map {m}: found a {rows} x {cols} layout, expected {GRID[m]}")
    H, W = rows * TH, cols * TW
    img, label, ok = np.zeros((4, H, W), np.float32), np.zeros((H, W), np.uint8), np.zeros((H, W), bool)
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c if order == "row" else c * rows + r; s = np.s_[r*TH:(r+1)*TH, c*TW:(c+1)*TW]
            for b, q in enumerate(BANDS): img[b][s] = band[q][i]
            label[s] = lab[i]; ok[s] = valid[i]
    w, c = (label[ok] == 2).mean(), (label[ok] == 1).mean()
    log(f"map {m}: {rows} x {cols} {order}-wise (seam {e:.1f}, next best {tries[1][0]:.1f}); weed {100*w:.2f}%, crop {100*c:.2f}% of the field; "
        f"band means {[round(float(img[b][ok].mean()), 1) for b in range(4)]}")
    if w * ok.sum() < 1000 or c * ok.sum() < 1000: sys.exit(f"ERROR: map {m}: almost no weed or crop. Labels are being misread.")
    if tries[1][0] < 1.15 * e: log(f"WARNING: map {m}: layout is uncertain, check map_{m}.png")
    return dict(img=img, label=label, valid=ok)


def pick_blocks(m):
    H, W = m["label"].shape; info = []
    for y in range(0, H, BLOCK):
        for x in range(0, W, BLOCK):
            s = np.s_[y:y+BLOCK, x:x+BLOCK]; v = int(m["valid"][s].sum())
            if v >= 0.2 * BLOCK * BLOCK: info.append((((m["label"][s] == 2) & m["valid"][s]).sum() / v, y, x))
    info.sort()
    return [[y, x] for _, y, x in info[2::5]] or [[info[len(info)//2][1], info[len(info)//2][2]]]


def pixel_loss(z, t):
    z = z.float(); ce = F.cross_entropy(z, t, ignore_index=255); ok = t != 255
    p = z.softmax(1) * ok[:, None]; o = F.one_hot(torch.where(ok, t, 0), 3).permute(0, 3, 1, 2) * ok[:, None]
    return ce + (1 - (2 * (p * o).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + o.sum((0, 2, 3)) + 1)).mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True); p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); p.add_argument("--init")
    p.add_argument("--epochs", type=int, default=100); p.add_argument("--batch", type=int, default=16); p.add_argument("--steps", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3]); p.add_argument("--allow-cpu", action="store_true")
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and not a.allow_cpu: sys.exit("ERROR: PyTorch cannot see a GPU.")
    root = tiles_root(a.data); maps, blocks = {}, dict(json.loads((a.base / "validation_blocks.json").read_text())["top_left_yx"])
    for sensor, ms in CAMP.values():
        for m in ms:
            maps[m] = load(root, sensor, m)
            if m not in blocks: blocks[m] = pick_blocks(maps[m])
            v = maps[m]["img"][[0, 1, 1], ::6, ::6].transpose(1, 2, 0); v = np.clip(v / np.percentile(v[v > 0], 99), 0, 1) * 255
            l = maps[m]["label"][::6, ::6]; v[l == 1] = (0, 200, 0); v[l == 2] = (255, 0, 0)
            plt.imsave(a.out / f"map_{m}.png", v.astype(np.uint8))
    (a.out / "blocks.json").write_text(json.dumps(blocks))
    held = {m: np.zeros_like(maps[m]["valid"]) for m in maps}
    for m in maps:
        for y, x in blocks[m]: held[m][y:y+BLOCK, x:x+BLOCK] = True
    stats = {}
    for c, (_, ms) in CAMP.items():
        px = np.concatenate([maps[m]["img"][:, maps[m]["valid"] & ~held[m]][:, ::7] for m in ms], 1).astype(np.float64)
        stats[c] = (px.mean(1), px.std(1) + 1e-6); log(f"{c}: band mean {np.round(stats[c][0], 1).tolist()} std {np.round(stats[c][1], 1).tolist()}")
        if stats[c][1].min() < 0.5: sys.exit("ERROR: a band has no contrast")
    Y = {m: torch.from_numpy(np.where(maps[m]["valid"], maps[m]["label"], 255).astype(np.uint8)).to(dev) for m in maps}
    half = torch.float16 if dev == "cuda" else torch.float32
    def scaled(m, c):
        x = (maps[m]["img"] - stats[c][0][:, None, None].astype(np.float32)) / stats[c][1][:, None, None].astype(np.float32)
        x[:, ~maps[m]["valid"]] = 0; return torch.from_numpy(x).to(dev, half)

    def crops(ms):
        out = []
        for i, m in enumerate(ms):
            S = lambda q: (lambda s: (s[CROP:, CROP:] - s[:-CROP, CROP:] - s[CROP:, :-CROP] + s[:-CROP, :-CROP])[::16, ::16])(np.pad(np.cumsum(np.cumsum(q, 0, dtype=np.int64), 1), ((1, 0), (1, 0))))
            out += [(m, int(r)*16, int(c)*16) for r, c in np.argwhere((S(maps[m]["valid"]) >= .5*CROP*CROP) & (S(held[m]) == 0))]
        return out
    n_train = sum(int((maps[m]["valid"] & ~held[m]).sum()) for m in CAMP["Germany"][1])
    steps = a.steps or math.ceil(n_train / CROP**2 / a.batch)           # same number of steps for both campaigns

    @torch.no_grad()
    def predict(net, X, ms):
        net.eval(); P = 60
        for m in ms:
            H, W = Y[m].shape
            for y, x in blocks[m]:
                w = torch.zeros(1, 4, BLOCK+2*P, BLOCK+2*P, device=dev); y0, x0, y1, x1 = max(y-P, 0), max(x-P, 0), min(y+BLOCK+P, H), min(x+BLOCK+P, W)
                w[0, :, y0-y+P:y1-y+P, x0-x+P:x1-x+P] = X[m][:, y0:y1, x0:x1].float()
                with torch.autocast(dev, enabled=dev == "cuda"): z = net(w)
                t = torch.full((BLOCK, BLOCK), 255, dtype=torch.uint8, device=dev); yy, xx = min(y+BLOCK, H), min(x+BLOCK, W)
                t[:yy-y, :xx-x] = Y[m][y:yy, x:xx]; yield m, z.float().softmax(1)[0, :, P:-P, P:-P], t

    def measure(net, X, ms):
        cm = torch.zeros(3, 3, device=dev); sc = {k: [] for k in TOPK}; weed, blk, mp = [], [], []; n = BLOCK // G
        bins = torch.zeros(3, 15, device=dev, dtype=torch.float64); f = lambda q: q.reshape(n, G, n, G).permute(0, 2, 1, 3).reshape(n*n, G*G)
        for b, (m, p, t) in enumerate(predict(net, X, ms)):
            ok = t != 255; cm += torch.bincount(t[ok].long()*3 + p.argmax(0)[ok], minlength=9).reshape(3, 3)
            q = p[2][ok].double(); j = (q * 15).long().clamp(max=14)
            for r, v in enumerate((torch.ones_like(q), q, (t[ok] == 2).double())): bins[r].index_add_(0, j, v)
            tt = f(t); good = (tt != 255).sum(1) >= .9*G*G; top = f(torch.where(ok, p[2], torch.zeros_like(p[2]))).topk(max(TOPK), 1).values
            for k in TOPK: sc[k].append(top[:, :k].mean(1)[good].cpu().numpy())
            c = (tt == 2).any(1)[good].cpu().numpy(); weed.append(c); blk += [b]*len(c); mp += [m]*len(c)
        i = cm.diag() / (cm.sum(0) + cm.sum(1) - cm.diag()).clamp(min=1)
        return dict(iou=[float(v) for v in i], ece=float((bins[1] - bins[2]).abs().sum() / bins[0].sum()), score={k: np.concatenate(v) for k, v in sc.items()},
                    weed=np.concatenate(weed), blk=np.array(blk), mp=np.array(mp))

    def cut(s, w):
        pos = np.sort(s[w]); return float(pos[int(math.floor(MAX_MISSED * len(pos)))])

    def train(src, seed):
        ck = a.out / f"unet_r34_4band_{src}_seed{seed}.pt"; ms = CAMP[src][1]
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        net = smp.Unet("resnet34", encoder_weights=None, in_channels=4, classes=3)
        if a.init:
            sd = torch.load(a.init, map_location="cpu"); sd["conv1.weight"] = sd["conv1.weight"][:, [0, 1, 3, 4]] * 5 / 4   # R, G, RE, NIR
            net.encoder.load_state_dict(sd)
        net.to(dev)
        if not ck.exists():
            X = {m: scaled(m, src) for m in ms}; org = crops(ms); rng = random.Random(seed); best, t0, tmp = -1, time.time(), Path(str(ck) + ".tmp")
            opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=.01); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps*a.epochs)
            sca = torch.amp.GradScaler(dev, enabled=dev == "cuda")
            for ep in range(1, a.epochs+1):
                net.train(); run = 0
                for _ in range(steps):
                    xs, ys = [], []
                    for m, y, x in rng.choices(org, k=a.batch):
                        u, t = X[m][:, y:y+CROP, x:x+CROP].float(), Y[m][y:y+CROP, x:x+CROP].long()
                        if rng.random() < .5: u, t = u.flip(2), t.flip(1)
                        if rng.random() < .5: u, t = u.flip(1), t.flip(0)
                        q = rng.randrange(4); xs.append(torch.rot90(u, q, (1, 2)) * rng.uniform(.9, 1.1) + rng.uniform(-.1, .1)); ys.append(torch.rot90(t, q, (0, 1)))
                    with torch.autocast(dev, enabled=dev == "cuda"): z = net(torch.stack(xs))
                    l = pixel_loss(z, torch.stack(ys)); opt.zero_grad(set_to_none=True); sca.scale(l).backward(); sca.step(opt); sca.update(); sch.step(); run += l.item()
                if not math.isfinite(run): sys.exit("ERROR: the loss is not finite")
                if ep % 5 == 0 or ep == a.epochs:
                    i = measure(net, X, ms)["iou"][2]
                    if ep % 25 == 0 or ep == a.epochs: log(f"{src} seed {seed} epoch {ep}: loss {run/steps:.4f}, weed IoU {i:.4f} ({(time.time()-t0)/60:.1f} min)")
                    if i > best: best = i; torch.save(net.state_dict(), tmp)
            tmp.replace(ck)
        net.load_state_dict(torch.load(ck, map_location=dev)); return net

    rows, per_map, curves = [], [], []
    for src in CAMP:
        tgt = next(c for c in CAMP if c != src)
        for seed in a.seeds:
            net = train(src, seed); home = measure(net, {m: scaled(m, src) for m in CAMP[src][1]}, CAMP[src][1])
            k = min(TOPK, key=lambda q: (home["score"][q] >= cut(home["score"][q], home["weed"])).mean()); th = cut(home["score"][k], home["weed"])
            for name, where, norm in (("home", src, src), ("new, as is", tgt, src), ("new, images rescaled", tgt, tgt)):
                r = home if name == "home" else measure(net, {m: scaled(m, norm) for m in CAMP[where][1]}, CAMP[where][1])
                s, w = r["score"][k], r["weed"]; spray = s >= th; own = s >= cut(s, w); ids = np.unique(r["blk"]); boot = np.random.default_rng(0).integers(0, len(ids), (4000, len(ids)))
                miss = np.array([(w & ~spray)[r["blk"] == i].sum() for i in ids]); tot = np.array([w[r["blk"] == i].sum() for i in ids])
                lo, hi = np.percentile(100 * miss[boot].sum(1) / np.maximum(tot[boot].sum(1), 1), [2.5, 97.5])
                rows.append(dict(train=src, test=where, case=name, seed=seed, weed_iou=r["iou"][2], crop_iou=r["iou"][1], missed=100*(~spray[w]).mean(), lo=lo, hi=hi,
                                 sprayed=100*spray.mean(), weedy=100*w.mean(), waste=100*spray[~w].mean(), sprayed_if_retuned=100*own.mean(), waste_if_retuned=100*own[~w].mean(), ece=100*r["ece"]))
                for m in CAMP[where][1]:
                    q = r["mp"] == m
                    if w[q].any(): per_map.append(dict(train=src, case=name, map=m, seed=seed, missed=100*(~spray[q & w]).mean(), waste=100*spray[q & ~w].mean(), weedy_cells=int((q & w).sum())))
                z = rows[-1]; log(f"{src} -> {where} ({name}) seed {seed}: weed IoU {z['weed_iou']:.3f}, missed {z['missed']:.1f}%, clean cells sprayed {z['waste']:.1f}%")
    for f, d in (("results.csv", rows), ("per_map.csv", per_map)):
        with open(a.out / f, "w", newline="") as h: w = csv.DictWriter(h, d[0].keys()); w.writeheader(); w.writerows(d)

    sel = lambda src, case: [r for r in rows if r["train"] == src and r["case"] == case]; av = lambda q, c: float(np.mean([r[c] for r in q]))
    L = ["# Transfer test: does the 10% missed-weed limit hold in a new campaign?", "", f"U-Net ResNet-34, four shared bands, {len(a.seeds)} seeds, {G} cm cells. The threshold is set on the home campaign. Held-out blocks only; maps 003 and 005 not used.", "",
         "| Trained on | Tested on | Images | Weed IoU | Crop IoU | Missed weedy cells (%), target 10 | Range over seeds | Clean cells sprayed (%) | Clean sprayed if threshold is re-tuned (%) | Calibration error (%) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for src in CAMP:
        for case in ("home", "new, as is", "new, images rescaled"):
            q = sel(src, case); ms = [r["missed"] for r in q]
            L.append(f"| {src} | {q[0]['test']} | {case} | {av(q,'weed_iou'):.3f} | {av(q,'crop_iou'):.3f} | **{av(q,'missed'):.1f}** | {min(ms):.1f} to {max(ms):.1f} | {av(q,'waste'):.1f} | {av(q,'waste_if_retuned'):.1f} | {av(q,'ece'):.2f} |")
    L += ["", "## By map (mean of seeds)", "", "| Trained on | Images | Map | Weedy cells | Missed (%) | Clean sprayed (%) |", "|---|---|---|---|---|---|"]
    for key in dict.fromkeys((r["train"], r["case"], r["map"]) for r in per_map):
        q = [r for r in per_map if (r["train"], r["case"], r["map"]) == key]; L.append(f"| {key[0]} | {key[1]} | {key[2]} | {q[0]['weedy_cells']} | {av(q,'missed'):.1f} | {av(q,'waste'):.1f} |")
    main_q = sel("Germany", "new, images rescaled"); fail = all(r["missed"] >= LIMIT_MISSED or r["waste"] >= LIMIT_WASTE for r in main_q)
    weak = min(av(sel(c, "home"), "weed_iou") for c in CAMP) < 0.30
    L += ["", f"Rule (Germany to Switzerland, images rescaled, every seed): missed at least {LIMIT_MISSED:.0f}%, or clean cells sprayed at least {LIMIT_WASTE:.0f}%.",
          "**Decision: NONE YET. A home model is too weak (weed IoU below 0.30).**" if weak else "**Decision: CONTINUE. The limit set at home does not hold in the new campaign.**" if fail else "**Decision: STOP. The limit holds well enough in the new campaign, or fails in only some seeds.**"]
    (a.out / "transfer_report.md").write_text("\n".join(L) + "\n"); print("\n" + "\n".join(L) + "\n", flush=True); log("Finished.")


if __name__ == "__main__":
    main()
