#!/usr/bin/env python3
"""Stage 1 (count weed-free cells) and Stage 2 (U-Net baseline with a tuned threshold) on WeedMap, German maps.

Map 003 is the final test map. This script never reads it.
Stage 2 starts only if Stage 1 passes its limit.
"""
import argparse, csv, json, math, random, sys, time, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

MAPS = ["000", "001", "002", "004"]                 # 003 is kept closed
GRID = {"000": (17, 13), "001": (16, 11), "002": (18, 14), "004": (13, 9)}   # rows, columns of 360 x 480 tiles
TH, TW = 360, 480
BANDS = ["R", "G", "B", "RE", "NIR"]                # this order matches the ImageNet RGB weights
CELLS = [10, 25, 50]                                # pixels, about 1 cm each
BLOCK = 1000                                        # spatial block, about 10 m; all cell sizes divide it
CROP = 224
PASS_STAGE1 = 20.0                                  # % weed-free cells
MIN_WEED_IOU = 0.30                                 # below this the network is too weak to judge Stage 2
PASS_STAGE2 = 5.0                                   # extra sprayed area, percentage points
MAX_MISSED = 0.10
TOPK = [1, 5, 10, 25]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- data
def find_root(data):
    def search():
        for p in sorted(data.rglob("groundtruth")):
            m = p.parent
            if m.name == "000" and (m / "tile").is_dir() and (m / "mask").is_dir():
                return m.parent
    root = search()
    if root is None:
        zips = sorted(data.rglob("Tiles*.zip"))
        if not zips:
            sys.exit(f"ERROR: no RedEdge/000 folder and no Tiles.zip under {data}")
        log("Unpacking", zips[0])
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall(data)
        root = search()
    if root is None:
        sys.exit(f"ERROR: unpacked, but no 000 folder with tile, mask and groundtruth under {data}")
    return root


def read(path):
    if not path.exists():
        sys.exit(f"ERROR: missing file {path}")
    a = np.array(Image.open(path))
    if a.shape[:2] != (TH, TW):
        sys.exit(f"ERROR: {path} is {a.shape[:2]}, expected {(TH, TW)}")
    return a


def first_channel(a):
    return a if a.ndim == 2 else a[..., 0]


def seam_error(tiles, valid, rows, cols, order):
    """Mean jump across tile borders if the frames are laid out in this order."""
    idx = (lambda r, c: r * cols + c) if order == "row" else (lambda r, c: c * rows + r)
    total = n = 0
    for r in range(rows):
        for c in range(cols):
            i = idx(r, c)
            for r2, c2, e1, e2 in ((r, c + 1, np.s_[:, -1], np.s_[:, 0]), (r + 1, c, np.s_[-1, :], np.s_[0, :])):
                if r2 < rows and c2 < cols:
                    j = idx(r2, c2)
                    ok = valid[i][e1] & valid[j][e2]
                    total += np.abs(tiles[i][e1].astype(float) - tiles[j][e2].astype(float))[ok].sum()
                    n += ok.sum()
    return total / max(n, 1), int(n)


def load_map(root, m):
    rows, cols = GRID[m]
    n, d = rows * cols, root / m
    found = len(list((d / "mask").glob("frame*.png")))
    if found != n:
        sys.exit(f"ERROR: map {m} has {found} mask tiles, expected {n}")
    names = [f"frame{i:04d}" for i in range(n)]
    # In the real files the mask is white (255) where there is NO image, and black (0) inside the field.
    valid = [(lambda a: a if a.ndim == 2 else a.max(-1))(read(d / "mask" / f"{f}.png")) == 0 for f in names]
    band = {b: [first_channel(read(d / "tile" / b / f"{f}.png")) for f in names] for b in BANDS}
    lab = [first_channel(read(d / "groundtruth" / f"{m}_{f}_GroundTruth_iMap.png")).astype(np.int32) for f in names]

    values = sorted(set(np.unique(np.concatenate([np.unique(x) for x in lab])).tolist()))
    if not set(values) <= {0, 1, 2, 10000}:
        sys.exit(f"ERROR: map {m} has label values {values}, expected only 0, 1, 2, 10000")
    # In the real files crop is stored as 10000 (green in the colour label), not as 1. Weed is 2 (red).
    lab = [np.where(l == 10000, 1, l) for l in lab]
    # every pixel must agree with the colour label: weed red, crop green, everything else black
    bad = n_weed = n_crop = n_valid = 0
    for f, l in zip(names, lab):
        c = read(d / "groundtruth" / f"{m}_{f}_GroundTruth_color.png")
        c = np.repeat(c[..., None], 3, -1) if c.ndim == 2 else c[..., :3]
        hi = c > 127
        want = np.stack([l == 2, l == 1, np.zeros_like(l, bool)], -1)
        bad += int((hi != want).any(-1).sum())
    for v, l in zip(valid, lab):
        n_valid += int(v.sum()); n_weed += int(((l == 2) & v).sum()); n_crop += int(((l == 1) & v).sum())
    total = n * TH * TW
    if bad / total > 0.001:
        sys.exit(f"ERROR: map {m}: {bad} pixels differ between the number labels and the colour labels")
    # the image must be filled inside the field and empty outside it
    dark_in = sum(int(((band["G"][i] == 0) & (band["R"][i] == 0) & valid[i]).sum()) for i in range(n)) / max(n_valid, 1)
    fill_out = sum(int(((band["G"][i] > 0) & ~valid[i]).sum()) for i in range(n)) / max(total - n_valid, 1)
    log(f"map {m}: field covers {100*n_valid/total:.1f}% of the tiles; weed {100*n_weed/max(n_valid,1):.2f}%, crop {100*n_crop/max(n_valid,1):.2f}% of the field; "
        f"empty pixels inside the field {100*dark_in:.2f}%, image pixels outside it {100*fill_out:.2f}%")
    if n_valid < 0.05 * total or dark_in > 0.05 or fill_out > 0.05:
        sys.exit(f"ERROR: map {m}: the mask does not match the image. Nothing was counted.")
    if n_weed < 1000 or n_crop < 1000:
        sys.exit(f"ERROR: map {m}: almost no weed or crop pixels inside the field. The labels are being misread.")

    err = {o: seam_error(band["G"], valid, rows, cols, o) for o in ("row", "col")}
    order = min(err, key=lambda o: err[o][0])
    log(f"map {m}: labels {values}; seam error row={err['row'][0]:.2f} col={err['col'][0]:.2f} -> {order}-wise layout")
    if max(e[0] for e in err.values()) < 1.2 * err[order][0]:
        log(f"WARNING: map {m}: the two layouts are hard to tell apart; check results/map_{m}.png by eye")

    H, W = rows * TH, cols * TW
    img = np.zeros((len(BANDS), H, W), band["G"][0].dtype)
    label = np.zeros((H, W), np.uint8)
    ok = np.zeros((H, W), bool)
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c if order == "row" else c * rows + r
            s = np.s_[r*TH:(r+1)*TH, c*TW:(c+1)*TW]
            for b, name in enumerate(BANDS):
                img[b][s] = band[name][i]
            ok[s] = valid[i]
            label[s] = lab[i]
    return {"img": img, "label": label, "valid": ok, "order": order}


def pool(a, g):
    """Sum over g x g cells; incomplete cells at the edge are dropped."""
    h, w = a.shape[0] // g, a.shape[1] // g
    return a[:h*g, :w*g].reshape(h, g, w, g).sum((1, 3), dtype=np.int64)


def cells(m, g):
    area = pool(m["valid"], g)
    weed = pool((m["label"] == 2) & m["valid"], g)
    return area >= 0.9 * g * g, weed


def overview(m, path):
    s = 6
    im = np.stack([m["img"][i, ::s, ::s] for i in range(3)], -1).astype(float)
    v = m["valid"][::s, ::s]
    hi = np.percentile(im[v], 99) if v.any() else 1
    im = (np.clip(im / max(hi, 1e-6), 0, 1) * 255).astype(np.uint8)
    l = m["label"][::s, ::s]
    im[l == 1] = (0, 200, 0); im[l == 2] = (255, 0, 0)
    Image.fromarray(im).save(path)


def stage1(maps, out):
    rows = []
    sums = {}
    for name in MAPS + ["All"]:
        row = {"map": name}
        for g in CELLS:
            for rule, least in (("", 1), ("_strict", 10)):
                if name == "All":
                    n, free = (sum(sums[k, g, rule][i] for k in MAPS) for i in (0, 1))
                else:
                    ok, weed = cells(maps[name], g)
                    n, free = int(ok.sum()), int((ok & (weed < least)).sum())
                    sums[name, g, rule] = (n, free)
                row[f"cells_{g}cm"] = n
                row[f"weedfree_{g}cm{rule}_%"] = round(100 * free / max(n, 1), 1)
        rows.append(row)
    with open(out / "stage1_cells.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    total = rows[-1]
    main = next((g for g in (25, 10) if total[f"weedfree_{g}cm_%"] >= PASS_STAGE1), None)
    lines = ["# Stage 1 report: data check", "",
             "A cell is weed-free if it has no weed pixel. Strict rule: a cell counts as weedy only with 10 or more weed pixels.", "",
             "| Map | Valid 25 cm cells | Weed-free 10 cm (%) | 25 cm (%) | 50 cm (%) | Strict rule 10 / 25 / 50 cm (%) |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['map']} | {r['cells_25cm']} | " + " | ".join(str(r[f"weedfree_{g}cm_%"]) for g in CELLS)
                     + " | " + " / ".join(str(r[f"weedfree_{g}cm_strict_%"]) for g in CELLS) + " |")
    lines += ["", f"Limit: at least {PASS_STAGE1:.0f}% weed-free cells.",
              f"**Decision: CONTINUE with {main} cm as the main cell size.**" if main else
              "**Decision: STOP. Too few weed-free cells at 25 cm and at 10 cm.**"]
    (out / "stage1_report.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines) + "\n", flush=True)
    return main


def choose_blocks(maps, out):
    """Hold out about 20% of the 10 m blocks in every map, spread over low to high weed cover."""
    blocks = {}
    for name in MAPS:
        m = maps[name]; H, W = m["label"].shape; info = []
        for y in range(0, H, BLOCK):
            for x in range(0, W, BLOCK):
                s = np.s_[y:y+BLOCK, x:x+BLOCK]
                v = int(m["valid"][s].sum())
                if v >= 0.2 * BLOCK * BLOCK:
                    info.append((int(((m["label"][s] == 2) & m["valid"][s]).sum()) / v, y, x))
        info.sort()
        val = [[y, x] for _, y, x in info[2::5]] or [[info[len(info)//2][1], info[len(info)//2][2]]]
        blocks[name] = val
        log(f"map {name}: {len(val)} of {len(info)} blocks held out for validation")
    (out / "validation_blocks.json").write_text(json.dumps({"block_px": BLOCK, "top_left_yx": blocks}, indent=1))
    return blocks


# ---------------------------------------------------------------- stage 2
def stage2(maps, blocks, g, out, a):
    import torch, torch.nn.functional as F
    import segmentation_models_pytorch as smp
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and not a.allow_cpu:
        sys.exit("ERROR: PyTorch cannot see a GPU. Check the job partition and the CUDA build of PyTorch.")
    log("device:", torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")

    val_mask = {}
    for k in MAPS:
        v = np.zeros_like(maps[k]["valid"])
        for y, x in blocks[k]:
            v[y:y+BLOCK, x:x+BLOCK] = True
        val_mask[k] = v
    # normalise with training pixels only
    mean, std = [], []
    for b in range(len(BANDS)):
        px = np.concatenate([maps[k]["img"][b][maps[k]["valid"] & ~val_mask[k]][::7].astype(np.float64) for k in MAPS])
        mean.append(px.mean()); std.append(px.std() + 1e-6)
    log("band mean", np.round(mean, 2).tolist(), "std", np.round(std, 2).tolist())
    if min(std) < 0.5:
        sys.exit("ERROR: a band has no contrast, so the images are being misread. No training was started.")

    X, Y, origins, n_train = {}, {}, [], 0
    def box_sum(mask, size, step):
        S = np.pad(np.cumsum(np.cumsum(mask, 0, dtype=np.int64), 1), ((1, 0), (1, 0)))
        S = S[:, :]
        return (S[size:, size:] - S[:-size, size:] - S[size:, :-size] + S[:-size, :-size])[::step, ::step]
    for i, k in enumerate(MAPS):
        m = maps[k]
        x = np.stack([(m["img"][b].astype(np.float32) - mean[b]) / std[b] for b in range(len(BANDS))])
        x[:, ~m["valid"]] = 0
        X[k] = torch.from_numpy(x).to(dev, torch.float16 if dev == "cuda" else torch.float32)
        Y[k] = torch.from_numpy(np.where(m["valid"], m["label"], 255).astype(np.uint8)).to(dev)
        good = (box_sum(m["valid"], CROP, 16) >= 0.5 * CROP * CROP) & (box_sum(val_mask[k], CROP, 16) == 0)
        origins += [(i, int(r) * 16, int(c) * 16) for r, c in np.argwhere(good)]
        n_train += int((m["valid"] & ~val_mask[k]).sum())
    steps = a.steps or max(1, math.ceil(n_train / (CROP * CROP) / a.batch))
    log(f"{len(origins)} possible training crops; {steps} steps per epoch, {a.epochs} epochs")

    def batch(rng):
        xs, ys = [], []
        for i, y, x in rng.choices(origins, k=a.batch):
            k = MAPS[i]
            u, t = X[k][:, y:y+CROP, x:x+CROP].float(), Y[k][y:y+CROP, x:x+CROP].long()
            if rng.random() < .5: u, t = u.flip(2), t.flip(1)
            if rng.random() < .5: u, t = u.flip(1), t.flip(0)
            q = rng.randrange(4)
            u, t = torch.rot90(u, q, (1, 2)), torch.rot90(t, q, (0, 1))
            u = u * rng.uniform(.9, 1.1) + rng.uniform(-.1, .1)
            xs.append(u); ys.append(t)
        return torch.stack(xs), torch.stack(ys)

    def pixel_loss(z, t):
        z = z.float()
        ce = F.cross_entropy(z, t, ignore_index=255)
        ok = (t != 255)
        p = z.softmax(1) * ok[:, None]
        o = F.one_hot(torch.where(ok, t, 0), 3).permute(0, 3, 1, 2) * ok[:, None]
        dice = 1 - (2 * (p * o).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + o.sum((0, 2, 3)) + 1)
        return ce + dice.mean()

    PAD = 60                                        # 1000 + 2*60 = 1120, a multiple of 32
    @torch.no_grad()
    def predict(net):
        net.eval(); res = []
        for k in MAPS:
            H, W = Y[k].shape
            for y, x in blocks[k]:
                win = torch.zeros(1, len(BANDS), BLOCK + 2*PAD, BLOCK + 2*PAD, device=dev)
                y0, x0, y1, x1 = max(y-PAD, 0), max(x-PAD, 0), min(y+BLOCK+PAD, H), min(x+BLOCK+PAD, W)
                win[0, :, y0-y+PAD:y1-y+PAD, x0-x+PAD:x1-x+PAD] = X[k][:, y0:y1, x0:x1].float()
                with torch.autocast(dev, enabled=dev == "cuda"):
                    z = net(win)
                p = z.float().softmax(1)[0, :, PAD:-PAD, PAD:-PAD]
                t = torch.full((BLOCK, BLOCK), 255, dtype=torch.uint8, device=dev)
                yy, xx = min(y+BLOCK, H), min(x+BLOCK, W)
                t[:yy-y, :xx-x] = Y[k][y:yy, x:xx]
                res.append((k, y, x, p, t))
        return res

    def ious(res):
        cm = torch.zeros(3, 3, device=dev)
        for _, _, _, p, t in res:
            ok = t != 255
            cm += torch.bincount(t[ok].long() * 3 + p.argmax(0)[ok], minlength=9).reshape(3, 3)
        i = cm.diag() / (cm.sum(0) + cm.sum(1) - cm.diag()).clamp(min=1)
        return [float(v) for v in i]

    def cell_table(res):
        score, weedy, where = {k: [] for k in TOPK}, [], []
        n = BLOCK // g
        for b, (k, y, x, p, t) in enumerate(res):
            f = lambda q: q.reshape(n, g, n, g).permute(0, 2, 1, 3).reshape(n*n, g*g)
            tt = f(t); ok = (tt != 255).sum(1) >= 0.9 * g * g
            ww = f(torch.where(t != 255, p[2], torch.zeros_like(p[2])))
            top = ww.topk(min(max(TOPK), g*g), 1).values
            for kk in TOPK:
                score[kk].append(top[:, :kk].mean(1)[ok].cpu().numpy())
            weedy.append((tt == 2).any(1)[ok].cpu().numpy())
            where += [(b, int(i) // n, int(i) % n) for i in torch.nonzero(ok)[:, 0].cpu()]
        return {k: np.concatenate(v) for k, v in score.items()}, np.concatenate(weedy), where

    def operating_point(s, w):
        """Highest threshold that misses at most 10% of weedy cells."""
        pos = np.sort(s[w]); th = pos[int(math.floor(MAX_MISSED * len(pos)))]
        spray = s >= th
        return float(th), 100 * spray.mean(), 100 * (~spray[w]).mean(), 100 * spray[~w].mean()

    rows, curves = [], {}
    for seed in a.seeds:
        ck = out / f"unet_r34_pixel_seed{seed}.pt"
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        net = smp.Unet("resnet34", encoder_weights=None, in_channels=len(BANDS), classes=3)
        if a.init:
            net.encoder.load_state_dict(torch.load(a.init, map_location="cpu"))
        net.to(dev)
        if ck.exists():
            log(f"seed {seed}: already trained, loading {ck.name}")
        else:
            rng = random.Random(seed)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.01)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps * a.epochs)
            scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
            best, t0 = -1, time.time()
            for ep in range(1, a.epochs + 1):
                net.train(); run = 0
                for _ in range(steps):
                    u, t = batch(rng)
                    with torch.autocast(dev, enabled=dev == "cuda"):
                        z = net(u)
                    loss = pixel_loss(z, t)
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
                    run += loss.item()
                if ep % 5 == 0 or ep == a.epochs:
                    i = ious(predict(net))
                    log(f"seed {seed} epoch {ep}/{a.epochs} loss {run/steps:.4f} val weed IoU {i[2]:.4f} mIoU {np.mean(i):.4f} ({(time.time()-t0)/60:.1f} min)")
                    if i[2] > best:
                        best = i[2]; torch.save(net.state_dict(), str(ck) + ".tmp")
            Path(str(ck) + ".tmp").replace(ck)
        net.load_state_dict(torch.load(ck, map_location=dev))
        res = predict(net); i = ious(res); score, weedy, where = cell_table(res)
        if not weedy.any() or weedy.all():
            sys.exit("ERROR: validation blocks hold only one kind of cell; change the blocks")
        kbest = min(TOPK, key=lambda k: operating_point(score[k], weedy)[1])   # the baseline gets its best rule
        th, area, missed, waste = operating_point(score[kbest], weedy)
        need = 100 * (1 - MAX_MISSED) * weedy.mean()
        rows.append(dict(seed=seed, weed_iou=i[2], miou=float(np.mean(i)), top_k=kbest, threshold=th, missed=missed,
                         sprayed=area, needed=need, extra=area - need, clean_sprayed=waste))
        ths = np.unique(np.quantile(score[kbest], np.linspace(0, 1, 201)))
        curves[seed] = [(float(q), 100*(score[kbest] >= q).mean(), 100*(score[kbest][weedy] < q).mean()) for q in ths]
        if seed == a.seeds[0]:
            s = score[kbest]; miss = np.where(weedy & (s < th))[0]; was = np.where(~weedy & (s >= th))[0]
            r = np.random.default_rng(0)
            pick = [("missed weed", j) for j in r.permutation(miss)[:5]] + [("clean, sprayed", j) for j in r.permutation(was)[:5]]
            if pick:
                fig, ax = plt.subplots(2, 5, figsize=(13, 5.6))
                for q in ax.flat: q.axis("off")
                for q, (why, j) in zip(ax.flat, pick):
                    b, cy, cx = where[j]; k, y, x = res[b][:3]; e = 40
                    yy, xx = y + cy*g, x + cx*g; m = maps[k]
                    ya, xa = max(yy-e, 0), max(xx-e, 0)
                    v = np.stack([m["img"][c, ya:yy+g+e, xa:xx+g+e] for c in range(3)], -1).astype(float)
                    q.imshow(np.clip(v / max(np.percentile(v, 99), 1e-6), 0, 1))
                    l = m["label"][ya:yy+g+e, xa:xx+g+e] == 2
                    if l.any(): q.contour(l, [.5], colors="red", linewidths=.8)
                    q.add_patch(plt.Rectangle((xx-xa-.5, yy-ya-.5), g, g, fill=False, ec="yellow", lw=1.5))
                    q.set_title(f"{why}, map {k}", fontsize=9)
                fig.suptitle("Baseline mistakes: yellow = spray cell, red = labelled weed"); fig.tight_layout()
                fig.savefig(out / "stage2_mistakes.png", dpi=150); plt.close(fig)

    with open(out / "stage2_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    with open(out / "stage2_curves.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["seed", "threshold", "sprayed_area_%", "missed_weedy_cells_%"])
        for s, c in curves.items(): w.writerows([s, *q] for q in c)
    fig, ax = plt.subplots(figsize=(5.2, 4))
    for s, c in curves.items(): ax.plot([q[1] for q in c], [q[2] for q in c], label=f"seed {s}")
    ax.axhline(100*MAX_MISSED, color="grey", ls="--", lw=1)
    ax.set(xlabel="Sprayed area (% of cells)", ylabel="Missed weedy cells (%)", xlim=(0, 100), ylim=(0, 100))
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(out / "stage2_curve.png", dpi=200); plt.close(fig)

    avg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    lines = ["# Stage 2 report: baseline", "",
             f"U-Net, ResNet-34 ({'ImageNet' if a.init else 'RANDOM'} start), cross-entropy + Dice, {a.epochs} epochs. Validation blocks only; {g} cm cells.", "",
             "| Seed | Weed IoU | mIoU | Cells missed (%) | Sprayed area (%) | Area needed (%) | Extra area (points) | Clean cells sprayed (%) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows + [dict(avg, seed="Mean")]:
        lines.append(f"| {r['seed']} | {r['weed_iou']:.3f} | {r['miou']:.3f} | {r['missed']:.1f} | {r['sprayed']:.1f} | {r['needed']:.1f} | {r['extra']:.1f} | {r['clean_sprayed']:.1f} |")
    lines += ["", f"Limit: at least {PASS_STAGE2:.0f} points of extra area.",
              f"**Decision: NONE YET. Weed IoU is below {MIN_WEED_IOU:.2f}, so the training must be checked first.**" if avg["weed_iou"] < MIN_WEED_IOU else
              "**Decision: CONTINUE to Stage 3. The tuned baseline still wastes spray.**" if avg["extra"] >= PASS_STAGE2 else
              "**Decision: STOP. Threshold tuning already solves the problem.**"]
    (out / "stage2_report.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines) + "\n", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init", help="encoder weights saved by prepare_weights.py")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--allow-cpu", action="store_true")
    a = p.parse_args()
    if a.init and not Path(a.init).exists():
        sys.exit(f"ERROR: {a.init} not found. Run prepare_weights.py on the login node first.")
    a.out.mkdir(parents=True, exist_ok=True)
    root = find_root(a.data); log("Tiles found in", root)
    maps = {}
    for k in MAPS:
        maps[k] = load_map(root, k); overview(maps[k], a.out / f"map_{k}.png")
    g = stage1(maps, a.out)
    if g is None:
        log("Stopped after Stage 1. No training was started."); return
    stage2(maps, choose_blocks(maps, a.out), g, a.out, a)
    log("Finished.")


if __name__ == "__main__":
    main()
