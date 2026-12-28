#!/usr/bin/env python3
"""Final job for the evaluation paper. Three parts, each written to its own report section:

A. WeedMap Germany, test map 003 (opened here for the first time): pixel loss vs spray-cell loss (lambda 1.0, k 10).
B. WeedMap Switzerland, test map 005 (opened here for the first time): home model vs German model,
   with the home threshold, with a threshold re-tuned on 4 labelled Swiss blocks, and after fine-tuning on them.
C. WeedsGalore (maize, other camera), its own train/val/test split: pixel loss vs spray-cell loss, settings fixed beforehand.
Thresholds are always chosen on validation or labelled data, never on the test set.
"""
import argparse, csv, json, math, random, sys, time, traceback, zipfile
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
import segmentation_models_pytorch as smp
from PIL import Image
import weed_stage12 as S12
import weed_transfer2 as T2
from weed_stage12 import BLOCK, MAX_MISSED, log

COST_MISS, COST_WASTE, LAM = 5.0, 1.0, 1.0
dev = "cuda" if torch.cuda.is_available() else "cpu"
HALF = torch.float16 if dev == "cuda" else torch.float32


# ------------------------------------------------------------------ shared helpers
def cut(s, w):
    pos = np.sort(s[w]); return float(pos[int(math.floor(MAX_MISSED * len(pos)))])


def choose(score, weed, ks):
    """Rule and threshold that miss at most 10% of weedy cells while spraying least, from labelled data."""
    k = min(ks, key=lambda q: (score[q] >= cut(score[q], weed)).mean()); return k, cut(score[k], weed)


def boot(per_unit_a, per_unit_b, tot, n=4000):
    r = np.random.default_rng(0).integers(0, len(tot), (n, len(tot)))
    d = 100 * (per_unit_b[r].sum(1) - per_unit_a[r].sum(1)) / np.maximum(tot[r].sum(1), 1)
    return [float(v) for v in np.percentile(d, [2.5, 97.5])]


def pixel_loss(z, t):
    return T2.pixel_loss(z, t)


def cell_loss(z, t, g, k, oy, ox):
    p = z.float().softmax(1)[:, 2]; n = (z.shape[-1] - g) // g
    c = lambda q: q[:, oy:oy+n*g, ox:ox+n*g].reshape(-1, n, g, n, g).permute(0, 1, 3, 2, 4).reshape(-1, g*g)
    tt = c(t); ok = (tt != 255).sum(1) >= .9*g*g
    if not ok.any(): return z.sum() * 0
    tt = tt[ok]; s = (c(p)[ok] * (tt != 255)).topk(k, 1).values.mean(1).clamp(1e-6, 1-1e-6); y = (tt == 2).any(1).float()
    return -(COST_MISS * y * s.log() + COST_WASTE * (1 - y) * (1 - s).log()).mean()


def unet(nb, init=None, state=None, keep=None):
    net = smp.Unet("resnet34", encoder_weights=None, in_channels=nb, classes=3)
    if state is not None: net.load_state_dict(state if isinstance(state, dict) else torch.load(state, map_location="cpu"))
    elif init:
        sd = torch.load(init, map_location="cpu"); sd["conv1.weight"] = sd["conv1.weight"][:, keep] * 5 / len(keep); net.encoder.load_state_dict(sd)
    return net.to(dev)


@torch.no_grad()
def map_cells(net, X, Y, where, g, ks, skip=None):
    """Score g-pixel cells over 1000-pixel blocks of whole maps. Returns IoU, cell scores, cell labels, block of each cell."""
    net.eval(); P = 60; n = BLOCK // g; cm = torch.zeros(3, 3, device=dev); sc = {k: [] for k in ks}; weed, blk, mp = [], [], []
    f = lambda q: q.reshape(n, g, n, g).permute(0, 2, 1, 3).reshape(n*n, g*g)
    for m in where:
        H, W = Y[m].shape
        for y, x in where[m]:
            if skip and [y, x] in skip.get(m, []): continue
            w = torch.zeros(1, X[m].shape[0], BLOCK+2*P, BLOCK+2*P, device=dev); y0, x0, y1, x1 = max(y-P, 0), max(x-P, 0), min(y+BLOCK+P, H), min(x+BLOCK+P, W)
            w[0, :, y0-y+P:y1-y+P, x0-x+P:x1-x+P] = X[m][:, y0:y1, x0:x1].to(dev).float()
            with torch.autocast(dev, enabled=dev == "cuda"): pr = net(w).float().softmax(1)[0, :, P:-P, P:-P]
            t = torch.full((BLOCK, BLOCK), 255, dtype=torch.uint8, device=dev); yy, xx = min(y+BLOCK, H), min(x+BLOCK, W); t[:yy-y, :xx-x] = Y[m][y:yy, x:xx].to(dev)
            ok = t != 255
            if not ok.any(): continue
            cm += torch.bincount(t[ok].long()*3 + pr.argmax(0)[ok], minlength=9).reshape(3, 3)
            tt = f(t); good = (tt != 255).sum(1) >= .9*g*g; top = f(torch.where(ok, pr[2], torch.zeros_like(pr[2]))).topk(max(ks), 1).values
            for k in ks: sc[k].append(top[:, :k].mean(1)[good].cpu().numpy())
            c = (tt == 2).any(1)[good].cpu().numpy(); weed.append(c); blk += [len(weed)] * len(c); mp += [m] * len(c)
    i = cm.diag() / (cm.sum(0) + cm.sum(1) - cm.diag()).clamp(min=1)
    return dict(iou=[float(v) for v in i], score={k: np.concatenate(v) for k, v in sc.items()}, weed=np.concatenate(weed), blk=np.array(blk), mp=np.array(mp))


def apply(r, k, th):
    s, w = r["score"][k], r["weed"]; spray = s >= th
    return dict(weed_iou=r["iou"][2], crop_iou=r["iou"][1], miou=float(np.mean(r["iou"])), cells=len(w), weedy=int(w.sum()),
                missed=100*(~spray[w]).mean(), sprayed=100*spray.mean(), waste=100*spray[~w].mean())


def equal_area(rb, kb, thb, rn, kn):
    """New model sprays exactly as many test cells as the baseline; ranking only, no test labels used."""
    w = rb["weed"]; nb = int((rb["score"][kb] >= thb).sum())
    b = rb["score"][kb] >= thb; n = np.zeros(len(w), bool); n[np.argsort(-rn["score"][kn], kind="stable")[:nb]] = True
    ids = np.unique(rb["blk"]); hb = np.array([(b & w)[rb["blk"] == i].sum() for i in ids]); hn = np.array([(n & w)[rb["blk"] == i].sum() for i in ids])
    tot = np.array([w[rb["blk"] == i].sum() for i in ids]); lo, hi = boot(hb, hn, tot)
    return dict(sprayed=100*nb/len(w), base_missed=100*(~b[w]).mean(), new_missed=100*(~n[w]).mean(), gain=100*((~b[w]).mean()-(~n[w]).mean()), lo=lo, hi=hi)


def table(rows, keys, heads):
    L = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    for r in rows: L.append("| " + " | ".join(r[k] if isinstance(r[k], str) else f"{r[k]:.3f}" if "iou" in k else f"{r[k]:+.2f}" if k in ("gain", "lo", "hi") else f"{r[k]:.1f}" for k in keys) + " |")
    return L


def mean_row(rows, label, keys):
    return {**{k: float(np.mean([r[k] for r in rows])) for k in keys if not isinstance(rows[0][k], str)}, **{k: label for k in keys if isinstance(rows[0][k], str)}}


# ------------------------------------------------------------------ part A: Germany, test map 003
def load_rededge(root, m):
    """Five-band version of the checked loader (mask, labels, colour check, layout search)."""
    old = T2.BANDS; T2.BANDS = ["R", "G", "B", "RE", "NIR"]
    try:
        d = T2.unpack(root, "RedEdge", m); n = len(list((d / "mask").glob("frame*.png"))); names = [f"frame{i:04d}" for i in range(n)]
        band = {b: [S12.first_channel(S12.read(d / "tile" / b / f"{f}.png")) for f in names] for b in T2.BANDS}
        white = [(lambda a: a if a.ndim == 2 else a.max(-1))(S12.read(d / "mask" / f"{f}.png")) > 0 for f in names]
        image = [(band["G"][i] > 0) | (band["R"][i] > 0) for i in range(n)]; same = np.mean([(w == i).mean() for w, i in zip(white, image)])
        if max(same, 1 - same) < .95: sys.exit(f"ERROR: map {m}: the mask does not match the image")
        valid = white if same > .5 else [~w for w in white]; lab = []
        for f in names:
            l = S12.first_channel(S12.read(d / "groundtruth" / f"{m}_{f}_GroundTruth_iMap.png")).astype(np.int32)
            if not set(np.unique(l).tolist()) <= {0, 1, 2, 10000}: sys.exit(f"ERROR: map {m}: labels {np.unique(l)}")
            lab.append(np.where(l == 10000, 1, l))
        tries = sorted((S12.seam_error(band["G"], valid, r, n // r, o)[0], r, n // r, o) for r in range(4, n // 4 + 1) if n % r == 0 for o in ("row", "col"))
        e, rows, cols, order = tries[0]; H, W = rows * S12.TH, cols * S12.TW
        img, label, ok = np.zeros((5, H, W), np.float32), np.zeros((H, W), np.uint8), np.zeros((H, W), bool)
        for r in range(rows):
            for c in range(cols):
                i = r*cols + c if order == "row" else c*rows + r; s = np.s_[r*S12.TH:(r+1)*S12.TH, c*S12.TW:(c+1)*S12.TW]
                for b, q in enumerate(T2.BANDS): img[b][s] = band[q][i]
                label[s] = lab[i]; ok[s] = valid[i]
        log(f"map {m}: {rows} x {cols} {order}-wise (seam {e:.1f}, next best {tries[1][0]:.1f}); weed {100*(label[ok]==2).mean():.2f}%, crop {100*(label[ok]==1).mean():.2f}% of the field")
        if tries[1][0] < 1.15 * e: log(f"WARNING: map {m}: layout is uncertain, check map_{m}.png")
        return dict(img=img, label=label, valid=ok)
    finally:
        T2.BANDS = old


def part_a(a, out):
    root = T2.tiles_root(a.data); maps = {m: S12.load_map(root / "RedEdge", m) for m in S12.MAPS}
    vb = json.loads((a.base / "validation_blocks.json").read_text())["top_left_yx"]; val = {}
    for m in S12.MAPS:
        v = np.zeros_like(maps[m]["valid"])
        for y, x in vb[m]: v[y:y+BLOCK, x:x+BLOCK] = True
        val[m] = v
    mean, std = [], []
    for b in range(5):                                # identical to Stages 2 and 3
        px = np.concatenate([maps[m]["img"][b][maps[m]["valid"] & ~val[m]][::7].astype(np.float64) for m in S12.MAPS]); mean.append(px.mean()); std.append(px.std() + 1e-6)
    maps["003"] = load_rededge(root, "003"); T2_save(maps["003"], out / "map_003.png", [0, 1, 1])
    X, Y = {}, {}
    for m in maps:
        x = np.stack([(maps[m]["img"][b].astype(np.float32) - mean[b]) / std[b] for b in range(5)]); x[:, ~maps[m]["valid"]] = 0
        X[m] = torch.from_numpy(x).to(HALF); Y[m] = torch.from_numpy(np.where(maps[m]["valid"], maps[m]["label"], 255).astype(np.uint8))
    test = {"003": [[y, x] for y in range(0, Y["003"].shape[0], BLOCK) for x in range(0, Y["003"].shape[1], BLOCK) if maps["003"]["valid"][y:y+BLOCK, x:x+BLOCK].any()]}
    ks = S12.TOPK; rows, eq = [], []
    for s in a.seeds:
        res = {}
        for name, f in (("Pixel loss", a.base / f"unet_r34_pixel_seed{s}.pt"), ("Pixel + spray-cell loss", a.stage3 / f"unet_r34_cell_l{LAM}_k10_seed{s}.pt")):
            if not f.exists(): sys.exit(f"ERROR: {f} is missing")
            net = unet(5, state=f); v = map_cells(net, X, Y, {m: vb[m] for m in S12.MAPS}, 25, ks); k, th = choose(v["score"], v["weed"], ks)
            t = map_cells(net, X, Y, test, 25, ks); res[name] = (t, k, th)
            rows.append(dict(model=name, seed=str(s), **apply(t, k, th))); log(f"A seed {s} {name}: test weed IoU {rows[-1]['weed_iou']:.3f}, missed {rows[-1]['missed']:.1f}%, sprayed {rows[-1]['sprayed']:.1f}%")
        eq.append(dict(seed=str(s), **equal_area(*res["Pixel loss"], *res["Pixel + spray-cell loss"][:2])))
    keys = ["model", "seed", "weed_iou", "crop_iou", "miou", "missed", "sprayed", "waste"]
    L = ["## A. WeedMap Germany: test map 003", "", f"Models from Stages 2 and 3; rule and threshold chosen on the validation blocks for 10% missed. {rows[0]['cells']} test cells, {rows[0]['weedy']} weedy.", ""]
    L += table(rows + [mean_row([r for r in rows if r["model"] == n], n, keys) | {"seed": "mean"} for n in ("Pixel loss", "Pixel + spray-cell loss")], keys,
               ["Model", "Seed", "Weed IoU", "Crop IoU", "mIoU", "Missed weedy cells (%)", "Sprayed (%)", "Clean sprayed (%)"])
    L += ["", "Equal sprayed area (new model sprays as many test cells as the baseline):", ""]
    L += table(eq, ["seed", "sprayed", "base_missed", "new_missed", "gain", "lo", "hi"], ["Seed", "Sprayed (%)", "Missed, pixel (%)", "Missed, spray-cell (%)", "Fewer missed (points)", "95% low", "95% high"])
    return L, rows + eq


def T2_save(m, path, idx):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    v = m["img"][idx, ::6, ::6].transpose(1, 2, 0); v = np.clip(v / max(np.percentile(v[v > 0], 99), 1e-6), 0, 1) * 255; v[~m["valid"][::6, ::6]] = 0
    l = m["label"][::6, ::6]; v[l == 1] = (0, 200, 0); v[l == 2] = (255, 0, 0); plt.imsave(path, v.astype(np.uint8))


# ------------------------------------------------------------------ part B: Switzerland, test map 005
def part_b(a, out):
    root = T2.tiles_root(a.data); maps = {}
    for sensor, ms in T2.CAMP.values():
        for m in ms: maps[m] = T2.load(root, sensor, m)
    maps["005"] = T2.load(root, "Sequoia", "005"); T2_save(maps["005"], out / "map_005.png", [0, 1, 1])
    blocks = json.loads((a.transfer / "blocks.json").read_text()); X, Y = {}, {}
    for m in maps:
        x, ok = maps[m]["img"], maps[m]["valid"]; px = x[:, ok][:, ::7].astype(np.float64)
        x = (x - px.mean(1)[:, None, None].astype(np.float32)) / (px.std(1)[:, None, None].astype(np.float32) + 1e-6); x[:, ~ok] = 0
        X[m] = torch.from_numpy(x).to(dev, HALF); Y[m] = torch.from_numpy(np.where(ok, maps[m]["label"], 255).astype(np.uint8)).to(dev)
    full = lambda m: [[y, x] for y in range(0, Y[m].shape[0], BLOCK) for x in range(0, Y[m].shape[1], BLOCK) if maps[m]["valid"][y:y+BLOCK, x:x+BLOCK].any()]
    test = {"005": full("005")}; ks = S12.TOPK; rows = []
    for s in a.seeds:
        sw = unet(4, state=a.transfer / f"unet_r34_4band_Switzerland_plain_seed{s}.pt")
        h = map_cells(sw, X, Y, {m: blocks[m] for m in T2.CAMP["Switzerland"][1]}, 25, ks); k, th = choose(h["score"], h["weed"], ks)
        rows.append(dict(case="Swiss model, Swiss threshold (reference)", seed=str(s), **apply(map_cells(sw, X, Y, test, 25, ks), k, th)))
        de_state = torch.load(a.transfer / f"unet_r34_4band_Germany_plain_seed{s}.pt", map_location="cpu"); de = unet(4, state=de_state)
        h = map_cells(de, X, Y, {m: blocks[m] for m in T2.CAMP["Germany"][1]}, 25, ks); k, th = choose(h["score"], h["weed"], ks); t = map_cells(de, X, Y, test, 25, ks)
        rows.append(dict(case="German model, German threshold", seed=str(s), **apply(t, k, th)))
        rng = np.random.default_rng(100 + s)                                   # same choice of labelled blocks as the options job
        good = [(m, b) for m in T2.CAMP["Switzerland"][1] for b in full(m) if maps[m]["valid"][b[0]:b[0]+BLOCK, b[1]:b[1]+BLOCK].mean() > .6
                and ((maps[m]["label"][b[0]:b[0]+BLOCK, b[1]:b[1]+BLOCK] == 2) & maps[m]["valid"][b[0]:b[0]+BLOCK, b[1]:b[1]+BLOCK]).sum() > 500
                and ((maps[m]["label"][b[0]:b[0]+BLOCK, b[1]:b[1]+BLOCK] == 1) & maps[m]["valid"][b[0]:b[0]+BLOCK, b[1]:b[1]+BLOCK]).sum() > 500]
        chosen = [good[i] for i in rng.permutation(len(good))[:4]]; lab = {}
        for m, b in chosen: lab.setdefault(m, []).append(b)
        h = map_cells(de, X, Y, lab, 25, ks); k, th = choose(h["score"], h["weed"], ks)
        rows.append(dict(case="German model, threshold re-tuned on 4 Swiss blocks", seed=str(s), **apply(t, k, th)))
        org = [(m, y, x) for m in lab for y0, x0 in lab[m] for y in range(y0, min(y0+BLOCK, Y[m].shape[0]) - S12.CROP + 1, 16) for x in range(x0, min(x0+BLOCK, Y[m].shape[1]) - S12.CROP + 1, 16)
               if maps[m]["valid"][y:y+S12.CROP, x:x+S12.CROP].mean() >= .5]
        home = []
        for m in T2.CAMP["Germany"][1]:
            for y in range(0, Y[m].shape[0] - S12.CROP + 1, 64):
                for x in range(0, Y[m].shape[1] - S12.CROP + 1, 64):
                    if maps[m]["valid"][y:y+S12.CROP, x:x+S12.CROP].mean() >= .5 and not any(by <= y < by + BLOCK and bx <= x < bx + BLOCK for by, bx in blocks[m]): home.append((m, y, x))
        ft = train(unet(4, state=de_state), X, Y, org + home, a.ft_steps, s, list(range(4)), S12.CROP, a.batch)
        h = map_cells(ft, X, Y, lab, 25, ks); k, th = choose(h["score"], h["weed"], ks)
        rows.append(dict(case="German model fine-tuned on 4 Swiss blocks, threshold from them", seed=str(s), **apply(map_cells(ft, X, Y, test, 25, ks), k, th)))
        for r in rows[-4:]: log(f"B seed {s} {r['case']}: weed IoU {r['weed_iou']:.3f}, missed {r['missed']:.1f}%, clean sprayed {r['waste']:.1f}%")
    keys = ["case", "seed", "weed_iou", "crop_iou", "missed", "sprayed", "waste"]; cases = list(dict.fromkeys(r["case"] for r in rows))
    L = ["## B. WeedMap Switzerland: test map 005", "", f"Four shared bands, each map rescaled by itself. Labelled blocks come from maps 006 and 007 only. {rows[0]['cells']} test cells, {rows[0]['weedy']} weedy.",
         "Check map_005.png for grass, roads or trial plots before trusting this part; map 007 had them.", ""]
    L += table([mean_row([r for r in rows if r["case"] == c], c, keys) | {"seed": "mean"} for c in cases], keys, ["Case", "Seeds", "Weed IoU", "Crop IoU", "Missed weedy cells (%)", "Sprayed (%)", "Clean sprayed (%)"])
    L += ["", "Per seed:", ""] + table(rows, keys, ["Case", "Seed", "Weed IoU", "Crop IoU", "Missed (%)", "Sprayed (%)", "Clean sprayed (%)"])
    return L, rows


def train(net, X, Y, org, steps, seed, chans, crop, batch=16):
    rng = random.Random(seed); torch.manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=.01); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    sca = torch.amp.GradScaler(dev, enabled=dev == "cuda"); net.train()
    for _ in range(steps):
        xs, ys = [], []
        for m, y, x in rng.choices(org, k=batch):
            u, t = X[m][chans, y:y+crop, x:x+crop].float(), Y[m][y:y+crop, x:x+crop].long()
            if rng.random() < .5: u, t = u.flip(2), t.flip(1)
            if rng.random() < .5: u, t = u.flip(1), t.flip(0)
            q = rng.randrange(4); xs.append(torch.rot90(u, q, (1, 2)) * rng.uniform(.9, 1.1) + rng.uniform(-.1, .1)); ys.append(torch.rot90(t, q, (0, 1)))
        with torch.autocast(dev, enabled=dev == "cuda"): z = net(torch.stack(xs))
        l = pixel_loss(z, torch.stack(ys))
        if not math.isfinite(l.item()): sys.exit("ERROR: the loss is not finite")
        opt.zero_grad(set_to_none=True); sca.scale(l).backward(); sca.step(opt); sca.update(); sch.step()
    return net


# ------------------------------------------------------------------ part C: WeedsGalore
GAL_BANDS = ["R", "G", "B", "RE", "NIR"]; GAL_G = 100; GAL_KS = [16, 80, 160, 400]; GAL_K = 160; GAL_CROP = 416


def part_c(a, out):
    d = next(a.galore.rglob("splits")).parent; split = {n: (d / "splits" / f"{n}.txt").read_text().split() for n in ("train", "val", "test")}
    log(f"C: WeedsGalore splits {', '.join(f'{n} {len(v)}' for n, v in split.items())}")
    X, Y, counts = {}, {}, np.zeros(6, np.int64)
    for n, ids in split.items():
        for i in ids:
            day = i.split("_")[0]; f = d / day / "images"
            img = np.stack([np.array(Image.open(f / f"{i}_{b}.png")).astype(np.float32) for b in GAL_BANDS])
            lab = np.array(Image.open(d / day / "semantics" / f"{i}.png"))
            if img.shape[1:] != lab.shape or lab.max() > 5: sys.exit(f"ERROR: WeedsGalore {i}: image {img.shape}, labels up to {lab.max()}")
            counts += np.bincount(lab.ravel(), minlength=6)[:6]; X[i] = img; Y[i] = np.where(lab == 0, 0, np.where(lab == 1, 1, 2)).astype(np.uint8)
    log("C: label pixels by class 0-5: " + ", ".join(str(int(c)) for c in counts) + " (0 background, 1 maize, 2-5 weeds)")
    if counts[1] == 0 or counts[2:].sum() == 0: sys.exit("ERROR: WeedsGalore: no maize or no weed pixels")
    tr = np.stack([X[i] for i in split["train"]]); mean, std = tr.mean((0, 2, 3)), tr.std((0, 2, 3)) + 1e-6; del tr
    for i in X: X[i] = torch.from_numpy((X[i] - mean[:, None, None]) / std[:, None, None]).to(dev, HALF); Y[i] = torch.from_numpy(Y[i]).to(dev)

    @torch.no_grad()
    def tiles(net, ids):
        net.eval(); cm = torch.zeros(3, 3, device=dev); sc = {k: [] for k in GAL_KS}; weed, blk, day = [], [], []; n = 600 // GAL_G
        f = lambda q: q.reshape(n, GAL_G, n, GAL_G).permute(0, 2, 1, 3).reshape(n*n, GAL_G*GAL_G)
        for j, i in enumerate(ids):
            x = F.pad(X[i][None].float(), (4, 4, 4, 4), mode="reflect")
            with torch.autocast(dev, enabled=dev == "cuda"): pr = net(x).float().softmax(1)[0, :, 4:-4, 4:-4]
            t = Y[i]; cm += torch.bincount(t.long().ravel()*3 + pr.argmax(0).ravel(), minlength=9).reshape(3, 3)
            top = f(pr[2]).topk(max(GAL_KS), 1).values
            for k in GAL_KS: sc[k].append(top[:, :k].mean(1).cpu().numpy())
            c = (f(t) == 2).any(1).cpu().numpy(); weed.append(c); blk += [j]*len(c); day += [i.split("_")[0]]*len(c)
        io = cm.diag() / (cm.sum(0) + cm.sum(1) - cm.diag()).clamp(min=1)
        return dict(iou=[float(v) for v in io], score={k: np.concatenate(v) for k, v in sc.items()}, weed=np.concatenate(weed), blk=np.array(blk), mp=np.array(day))

    org = [(i, y, x) for i in split["train"] for y in range(0, 600 - GAL_CROP + 1, 23) for x in range(0, 600 - GAL_CROP + 1, 23)]
    Xs, Ys = {i: X[i] for i in X}, {i: Y[i] for i in Y}
    steps = a.gal_steps; rows, eq, per = [], [], []
    for s in a.seeds:
        res = {}
        for name, lam in (("Pixel loss", 0.0), ("Pixel + spray-cell loss", LAM)):
            ck = out / f"galore_unet_r34_{'cell' if lam else 'pixel'}_seed{s}.pt"
            if ck.exists(): net = unet(5, state=ck)
            else:
                net = unet(5, a.init, keep=[0, 1, 2, 3, 4]); best, per_ep = -1, max(1, steps // a.gal_checks)
                random.seed(s); np.random.seed(s); torch.manual_seed(s)
                rng, grid = random.Random(s), random.Random(s + 1000)
                opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=.01); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
                sca = torch.amp.GradScaler(dev, enabled=dev == "cuda"); t0 = time.time()
                for step in range(1, steps + 1):
                    net.train(); xs, ys = [], []
                    for i, y, x in rng.choices(org, k=a.batch):
                        u, t = Xs[i][:, y:y+GAL_CROP, x:x+GAL_CROP].float(), Ys[i][y:y+GAL_CROP, x:x+GAL_CROP].long()
                        if rng.random() < .5: u, t = u.flip(2), t.flip(1)
                        if rng.random() < .5: u, t = u.flip(1), t.flip(0)
                        q = rng.randrange(4); xs.append(torch.rot90(u, q, (1, 2)) * rng.uniform(.9, 1.1) + rng.uniform(-.1, .1)); ys.append(torch.rot90(t, q, (0, 1)))
                    with torch.autocast(dev, enabled=dev == "cuda"): z = net(torch.stack(xs))
                    tt = torch.stack(ys); l = pixel_loss(z, tt)
                    if lam: l = l + lam * cell_loss(z, tt, GAL_G, GAL_K, grid.randrange(GAL_CROP - 4*GAL_G + 1), grid.randrange(GAL_CROP - 4*GAL_G + 1))
                    if not math.isfinite(l.item()): sys.exit("ERROR: the loss is not finite")
                    opt.zero_grad(set_to_none=True); sca.scale(l).backward(); sca.step(opt); sca.update(); sch.step()
                    if step % per_ep == 0 or step == steps:
                        v = tiles(net, split["val"])["iou"][2]
                        if v > best: best = v; torch.save(net.state_dict(), str(ck) + ".tmp")
                log(f"C seed {s} {name}: best validation weed IoU {best:.3f} ({(time.time()-t0)/60:.1f} min)")
                Path(str(ck) + ".tmp").replace(ck); net = unet(5, state=ck)
            v = tiles(net, split["val"]); k, th = choose(v["score"], v["weed"], GAL_KS); t = tiles(net, split["test"]); res[name] = (t, k, th)
            rows.append(dict(model=name, seed=str(s), **apply(t, k, th)))
            for day in sorted(set(t["mp"])):
                q = t["mp"] == day; w = t["weed"][q]; sp = t["score"][k][q] >= th
                if w.any(): per.append(dict(model=name, seed=s, day=day, missed=100*(~sp[w]).mean(), waste=100*sp[~w].mean() if (~w).any() else float("nan")))
            log(f"C seed {s} {name}: test weed IoU {rows[-1]['weed_iou']:.3f}, missed {rows[-1]['missed']:.1f}%, sprayed {rows[-1]['sprayed']:.1f}%")
        eq.append(dict(seed=str(s), **equal_area(*res["Pixel loss"], *res["Pixel + spray-cell loss"][:2])))
    keys = ["model", "seed", "weed_iou", "crop_iou", "miou", "missed", "sprayed", "waste"]
    L = ["## C. WeedsGalore (maize, DJI P4 Multispectral): published test split", "",
         f"Five bands; maize = crop, all four weed classes = weed; 25 cm cells ({GAL_G} px). Spray-cell loss with lambda {LAM}, k {GAL_K} (same share of the cell as k 10 on WeedMap), costs 5 : 1, fixed before this run. "
         f"Rule and threshold chosen on the validation split. {rows[0]['cells']} test cells, {rows[0]['weedy']} weedy.", ""]
    L += table(rows + [mean_row([r for r in rows if r["model"] == n], n, keys) | {"seed": "mean"} for n in ("Pixel loss", "Pixel + spray-cell loss")], keys,
               ["Model", "Seed", "Weed IoU", "Crop IoU", "mIoU", "Missed weedy cells (%)", "Sprayed (%)", "Clean sprayed (%)"])
    L += ["", "Equal sprayed area:", ""] + table(eq, ["seed", "sprayed", "base_missed", "new_missed", "gain", "lo", "hi"], ["Seed", "Sprayed (%)", "Missed, pixel (%)", "Missed, spray-cell (%)", "Fewer missed (points)", "95% low", "95% high"])
    L += ["", "Missed weedy cells by flight date (mean of seeds):", "", "| Model | Date | Missed (%) | Clean sprayed (%) |", "|---|---|---|---|"]
    for key in dict.fromkeys((r["model"], r["day"]) for r in per):
        q = [r for r in per if (r["model"], r["day"]) == key]; L.append(f"| {key[0]} | {key[1]} | {np.mean([r['missed'] for r in q]):.1f} | {np.nanmean([r['waste'] for r in q]):.1f} |")
    return L, rows + eq


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True); p.add_argument("--galore", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True); p.add_argument("--stage3", type=Path, required=True); p.add_argument("--transfer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); p.add_argument("--init", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3]); p.add_argument("--batch", type=int, default=16)
    p.add_argument("--ft-steps", type=int, default=300); p.add_argument("--gal-steps", type=int, default=3000); p.add_argument("--gal-checks", type=int, default=20)
    p.add_argument("--parts", default="ABC"); p.add_argument("--allow-cpu", action="store_true")
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    if dev == "cpu" and not a.allow_cpu: sys.exit("ERROR: PyTorch cannot see a GPU.")
    if dev == "cuda": f, t = torch.cuda.mem_get_info(); log(f"GPU: {f/2**30:.1f} of {t/2**30:.1f} GB free at start")
    report, ok = ["# Final results for the evaluation paper", "", "Test data opened here for the first time; all thresholds come from validation or labelled data.", ""], True
    for part, fn in (("A", part_a), ("B", part_b), ("C", part_c)):
        if part not in a.parts: continue
        try:
            L, rows = fn(a, a.out); report += L + [""]
            with open(a.out / f"part_{part}.csv", "w", newline="") as h:
                ks = list(dict.fromkeys(k for r in rows for k in r)); w = csv.DictWriter(h, ks); w.writeheader(); w.writerows(rows)
        except SystemExit as e:
            ok = False; report += [f"## {part}. FAILED", "", f"{e}", ""]; log(f"Part {part} failed: {e}")
        except Exception:
            ok = False; tb = traceback.format_exc(); report += [f"## {part}. FAILED", "", "```", tb[-1500:], "```", ""]; log(f"Part {part} failed:\n{tb}")
        (a.out / "final_report.md").write_text("\n".join(report) + "\n")
    print("\n" + "\n".join(report), flush=True); log("Finished." if ok else "Finished, with a failed part: see the report.")


if __name__ == "__main__":
    main()
