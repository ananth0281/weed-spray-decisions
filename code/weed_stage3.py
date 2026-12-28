#!/usr/bin/env python3
"""Stage 3: the same U-Net as Stage 2, trained with pixel loss + spray-cell loss, compared at equal sprayed area.

Uses the Stage 2 models as the baseline. Map 003 is never read.
"""
import argparse, csv, json, math, random, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
import segmentation_models_pytorch as smp
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from weed_stage12 import MAPS, BANDS, BLOCK, CROP, MAX_MISSED, TOPK, find_root, load_map, log

G = 25                                              # cell size chosen in Stage 1
C_MISS, C_WASTE = 5.0, 1.0
FIRST = (0.5, 10)                                   # lambda, k: fixed before the run
TUNE = [(0.2, 10), (1.0, 10), (0.5, 5), (0.5, 25)]  # tried once, only if FIRST fails
PASS = 2.0                                          # points fewer missed weedy cells, in every seed
SIZES = [(1, 9), (10, 29), (30, 99), (100, 625)]


def cell_loss(z, t, k, oy, ox):
    """Weighted cross-entropy on 25 cm spray cells. Grid offset is random, so no fixed grid is learned."""
    p = z.float().softmax(1)[:, 2]
    n = (CROP - 25) // G
    cut = lambda q: q[:, oy:oy+n*G, ox:ox+n*G].reshape(-1, n, G, n, G).permute(0, 1, 3, 2, 4).reshape(-1, G*G)
    tt = cut(t); ok = (tt != 255).sum(1) >= 0.9 * G * G
    if not ok.any():
        return z.sum() * 0
    tt = tt[ok]; pp = cut(p)[ok] * (tt != 255)
    s = pp.topk(k, 1).values.mean(1).clamp(1e-6, 1 - 1e-6)
    y = (tt == 2).any(1).float()
    return -(C_MISS * y * s.log() + C_WASTE * (1 - y) * (1 - s).log()).mean()


def pixel_loss(z, t):                               # identical to Stage 2
    z = z.float()
    ce = F.cross_entropy(z, t, ignore_index=255)
    ok = (t != 255)
    p = z.softmax(1) * ok[:, None]
    o = F.one_hot(torch.where(ok, t, 0), 3).permute(0, 3, 1, 2) * ok[:, None]
    dice = 1 - (2 * (p * o).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + o.sum((0, 2, 3)) + 1)
    return ce + dice.mean()


class Work:
    def __init__(self, a):
        self.a = a
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        if self.dev == "cpu" and not a.allow_cpu:
            sys.exit("ERROR: PyTorch cannot see a GPU.")
        root = find_root(a.data); maps = {k: load_map(root, k) for k in MAPS}
        self.blocks = json.loads((a.base / "validation_blocks.json").read_text())["top_left_yx"]
        val = {}
        for k in MAPS:
            v = np.zeros_like(maps[k]["valid"])
            for y, x in self.blocks[k]: v[y:y+BLOCK, x:x+BLOCK] = True
            val[k] = v
        mean, std = [], []
        for b in range(len(BANDS)):
            px = np.concatenate([maps[k]["img"][b][maps[k]["valid"] & ~val[k]][::7].astype(np.float64) for k in MAPS])
            mean.append(px.mean()); std.append(px.std() + 1e-6)
        self.X, self.Y, self.origins, n_train = {}, {}, [], 0
        def box(mask, size, step):
            S = np.pad(np.cumsum(np.cumsum(mask, 0, dtype=np.int64), 1), ((1, 0), (1, 0)))
            return (S[size:, size:] - S[:-size, size:] - S[size:, :-size] + S[:-size, :-size])[::step, ::step]
        for i, k in enumerate(MAPS):
            m = maps[k]
            x = np.stack([(m["img"][b].astype(np.float32) - mean[b]) / std[b] for b in range(len(BANDS))])
            x[:, ~m["valid"]] = 0
            self.X[k] = torch.from_numpy(x).to(self.dev, torch.float16 if self.dev == "cuda" else torch.float32)
            self.Y[k] = torch.from_numpy(np.where(m["valid"], m["label"], 255).astype(np.uint8)).to(self.dev)
            good = (box(m["valid"], CROP, 16) >= 0.5 * CROP * CROP) & (box(val[k], CROP, 16) == 0)
            self.origins += [(i, int(r) * 16, int(c) * 16) for r, c in np.argwhere(good)]
            n_train += int((m["valid"] & ~val[k]).sum())
        self.steps = a.steps or max(1, math.ceil(n_train / (CROP * CROP) / a.batch))
        log(f"{len(self.origins)} possible crops, {self.steps} steps per epoch, {a.epochs} epochs")

    def net(self):
        return smp.Unet("resnet34", encoder_weights=None, in_channels=len(BANDS), classes=3).to(self.dev)

    def batch(self, rng):                           # identical to Stage 2
        xs, ys = [], []
        for i, y, x in rng.choices(self.origins, k=self.a.batch):
            k = MAPS[i]
            u, t = self.X[k][:, y:y+CROP, x:x+CROP].float(), self.Y[k][y:y+CROP, x:x+CROP].long()
            if rng.random() < .5: u, t = u.flip(2), t.flip(1)
            if rng.random() < .5: u, t = u.flip(1), t.flip(0)
            q = rng.randrange(4)
            u, t = torch.rot90(u, q, (1, 2)), torch.rot90(t, q, (0, 1))
            u = u * rng.uniform(.9, 1.1) + rng.uniform(-.1, .1)
            xs.append(u); ys.append(t)
        return torch.stack(xs), torch.stack(ys)

    @torch.no_grad()
    def predict(self, net):
        net.eval(); P = 60
        for k in MAPS:
            H, W = self.Y[k].shape
            for y, x in self.blocks[k]:
                win = torch.zeros(1, len(BANDS), BLOCK + 2*P, BLOCK + 2*P, device=self.dev)
                y0, x0, y1, x1 = max(y-P, 0), max(x-P, 0), min(y+BLOCK+P, H), min(x+BLOCK+P, W)
                win[0, :, y0-y+P:y1-y+P, x0-x+P:x1-x+P] = self.X[k][:, y0:y1, x0:x1].float()
                with torch.autocast(self.dev, enabled=self.dev == "cuda"):
                    z = net(win)
                t = torch.full((BLOCK, BLOCK), 255, dtype=torch.uint8, device=self.dev)
                yy, xx = min(y+BLOCK, H), min(x+BLOCK, W)
                t[:yy-y, :xx-x] = self.Y[k][y:yy, x:xx]
                yield k, z.float().softmax(1)[0, :, P:-P, P:-P], t

    def ious(self, net):
        cm = torch.zeros(3, 3, device=self.dev)
        for _, p, t in self.predict(net):
            ok = t != 255
            cm += torch.bincount(t[ok].long() * 3 + p.argmax(0)[ok], minlength=9).reshape(3, 3)
        i = cm.diag() / (cm.sum(0) + cm.sum(1) - cm.diag()).clamp(min=1)
        return [float(v) for v in i]

    def cells(self, net):
        score = {k: [] for k in TOPK}; weed, mp, blk = [], [], []
        n = BLOCK // G
        f = lambda q: q.reshape(n, G, n, G).permute(0, 2, 1, 3).reshape(n*n, G*G)
        for b, (k, p, t) in enumerate(self.predict(net)):
            tt = f(t); ok = (tt != 255).sum(1) >= 0.9 * G * G
            top = f(torch.where(t != 255, p[2], torch.zeros_like(p[2]))).topk(max(TOPK), 1).values
            for kk in TOPK: score[kk].append(top[:, :kk].mean(1)[ok].cpu().numpy())
            c = (tt == 2).sum(1)[ok].cpu().numpy()
            weed.append(c); mp += [k] * len(c); blk += [b] * len(c)
        return {k: np.concatenate(v) for k, v in score.items()}, np.concatenate(weed), np.array(mp), np.array(blk)

    def train(self, seed, lam, k, ck):
        a = self.a
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        net = smp.Unet("resnet34", encoder_weights=None, in_channels=len(BANDS), classes=3)
        if a.init: net.encoder.load_state_dict(torch.load(a.init, map_location="cpu"))
        net.to(self.dev)
        if not ck.exists():
            rng, grid = random.Random(seed), random.Random(seed + 1000)   # grid offsets do not change the crops
            opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.01)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.steps * a.epochs)
            sc = torch.amp.GradScaler(self.dev, enabled=self.dev == "cuda")
            best, t0, tmp = -1, time.time(), Path(str(ck) + ".tmp")
            for ep in range(1, a.epochs + 1):
                net.train(); rp = rc = 0
                for _ in range(self.steps):
                    u, t = self.batch(rng)
                    with torch.autocast(self.dev, enabled=self.dev == "cuda"):
                        z = net(u)
                    lp = pixel_loss(z, t); lc = cell_loss(z, t, k, grid.randrange(25), grid.randrange(25))
                    opt.zero_grad(set_to_none=True)
                    sc.scale(lp + lam * lc).backward(); sc.step(opt); sc.update(); sch.step()
                    rp += lp.item(); rc += lc.item()
                if not math.isfinite(rp + rc): sys.exit(f"ERROR: the loss became {rp + rc} at epoch {ep}")
                if ep % 5 == 0 or ep == a.epochs:
                    i = self.ious(net)
                    if ep % 25 == 0 or ep == a.epochs:
                        log(f"lambda {lam} k {k} seed {seed} epoch {ep}: pixel {rp/self.steps:.4f} cell {rc/self.steps:.4f} weed IoU {i[2]:.4f} ({(time.time()-t0)/60:.1f} min)")
                    if i[2] > best: best = i[2]; torch.save(net.state_dict(), tmp)
            tmp.replace(ck)
        net.load_state_dict(torch.load(ck, map_location=self.dev))
        return net


def spray_at(s, area):
    """Spray the highest-scoring cells, never more than the given number."""
    out = np.zeros(len(s), bool); out[np.argsort(-s, kind="stable")[:area]] = True
    return out


def best_rule(score, w):
    """Number of cells sprayed when at most 10% of weedy cells are missed, with the best of the k rules."""
    res = []
    for k in TOPK:
        pos = np.sort(score[k][w]); res.append((int((score[k] >= pos[int(math.floor(MAX_MISSED * len(pos)))]).sum()), k))
    return min(res)


def compare(B, N, seed):
    (sb, weed, mp, blk), (sn, weed2, _, _) = B, N
    assert np.array_equal(weed, weed2)
    w = weed > 0
    area, kb = best_rule(sb, w); area_n, kn = best_rule(sn, w)
    b, n = spray_at(sb[kb], area), spray_at(sn[kn], area)
    miss = lambda q, m: 100 * float((~q[m]).mean()) if m.any() else float("nan")
    row = dict(seed=seed, sprayed=100*area/len(w), base_missed=miss(b, w), new_missed=miss(n, w),
               new_area_same_missed=100*area_n/len(w), k_base=kb, k_new=kn)
    row["gain"] = row["base_missed"] - row["new_missed"]
    ids = np.unique(blk); nb = np.array([(b & w)[blk == i].sum() for i in ids]); nn = np.array([(n & w)[blk == i].sum() for i in ids])
    tot = np.array([w[blk == i].sum() for i in ids]); r = np.random.default_rng(0).integers(0, len(ids), (4000, len(ids)))
    d = 100 * (nn[r].sum(1) - nb[r].sum(1)) / np.maximum(tot[r].sum(1), 1)
    row["lo"], row["hi"] = (float(v) for v in np.percentile(d, [2.5, 97.5]))
    strict = weed >= 10
    detail = [("All weedy cells", int(w.sum()), miss(b, w), miss(n, w)), ("Strict: 10+ weed pixels", int(strict.sum()), miss(b, strict), miss(n, strict))]
    for lo, hi in SIZES:
        m = (weed >= lo) & (weed <= hi); detail.append((f"{lo}-{hi} weed pixels", int(m.sum()), miss(b, m), miss(n, m)))
    for k in MAPS:
        m = w & (mp == k); detail.append((f"Map {k}", int(m.sum()), miss(b, m), miss(n, m)))
    order_b, order_n = np.argsort(-sb[kb], kind="stable"), np.argsort(-sn[kn], kind="stable")
    curve = [100 * (1 - np.cumsum(w[o]) / w.sum()) for o in (order_b, order_n)]
    return row, detail, curve


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True); p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); p.add_argument("--init")
    p.add_argument("--epochs", type=int, default=100); p.add_argument("--batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=0); p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--allow-cpu", action="store_true")
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    need = [a.base / "validation_blocks.json", a.base / "stage2_results.csv"] + [a.base / f"unet_r34_pixel_seed{s}.pt" for s in a.seeds] + ([Path(a.init)] if a.init else [])
    for f in need:
        if not f.exists(): sys.exit(f"ERROR: {f} is missing")
    W = Work(a)
    old = {int(r["seed"]): r for r in csv.DictReader(open(a.base / "stage2_results.csv"))}
    base, base_iou = {}, {}
    for s in a.seeds:
        net = W.net(); net.load_state_dict(torch.load(a.base / f"unet_r34_pixel_seed{s}.pt", map_location=W.dev))
        i = W.ious(net); base[s] = W.cells(net); base_iou[s] = i[2]
        sp = 100 * best_rule(base[s][0], base[s][1] > 0)[0] / len(base[s][1])
        log(f"baseline seed {s}: weed IoU {i[2]:.4f} (Stage 2: {float(old[s]['weed_iou']):.4f}), sprayed {sp:.2f}% (Stage 2: {float(old[s]['sprayed']):.2f}%)")
        if abs(i[2] - float(old[s]["weed_iou"])) > 0.003 or abs(sp - float(old[s]["sprayed"])) > 0.3:
            sys.exit("ERROR: the Stage 2 baseline was not reproduced, so a comparison would not be fair.")

    def run(lam, k):
        rows, details, curves = [], [], []
        for s in a.seeds:
            net = W.train(s, lam, k, a.out / f"unet_r34_cell_l{lam}_k{k}_seed{s}.pt")
            i = W.ious(net); r, d, c = compare(base[s], W.cells(net), s)
            r.update(lam=lam, k=k, base_iou=base_iou[s], new_iou=i[2]); rows.append(r); details.append(d); curves.append(c)
            log(f"lambda {lam} k {k} seed {s}: missed {r['base_missed']:.2f}% -> {r['new_missed']:.2f}% at {r['sprayed']:.1f}% sprayed; weed IoU {base_iou[s]:.3f} -> {i[2]:.3f}")
        return rows, details, curves

    done = {FIRST: run(*FIRST)}
    ok = lambda q: min(r["gain"] for r in done[q][0]) >= PASS
    avg = lambda q, c: float(np.mean([r[c] for r in done[q][0]]))
    pick, tuned = FIRST, False
    if not ok(FIRST):
        log("The first setting did not pass. Trying the one planned tuning round."); tuned = True
        for q in TUNE: done[q] = run(*q)
        pick = max(done, key=lambda q: avg(q, "gain"))
    passed = ok(pick); rows, details, curves = done[pick]

    with open(a.out / "stage3_results.csv", "w", newline="") as f:
        allr = [r for q in done for r in done[q][0]]
        w = csv.DictWriter(f, allr[0].keys()); w.writeheader(); w.writerows(allr)
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    for j, (c, lab) in enumerate((("#555555", "Pixel loss only (Stage 2)"), ("#c2410c", "With spray-cell loss"))):
        for i, cv in enumerate(curves):
            y = cv[j]; ax.plot(100 * np.arange(1, len(y)+1) / len(y), y, color=c, lw=1.2, label=lab if i == 0 else None)
    ax.axvline(avg(pick, "sprayed"), color="grey", ls="--", lw=1)
    hi = avg(pick, "sprayed")
    ax.set(xlabel="Sprayed area (% of cells)", ylabel="Missed weedy cells (%)", xlim=(max(0, hi-15), min(100, hi+30)), ylim=(0, 40))
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(a.out / "stage3_curve.png", dpi=200); plt.close(fig)

    L = ["# Stage 3 report: spray-cell loss", "",
         f"Validation blocks only; {G} cm cells; costs {C_MISS:.0f} : {C_WASTE:.0f}. Reported setting: lambda = {pick[0]}, k = {pick[1]}" + (" (chosen in the tuning round)." if tuned else " (fixed before the run)."), "",
         "| Seed | Sprayed area (%) | Missed, baseline (%) | Missed, new loss (%) | Difference (points) | 95% interval | Area for 10% missed, new loss (%) | Weed IoU, baseline | Weed IoU, new |",
         "|---|---|---|---|---|---|---|---|---|"]
    keys = ["sprayed", "base_missed", "new_missed", "gain", "lo", "hi", "new_area_same_missed", "base_iou", "new_iou"]
    for r in rows + [dict({c: avg(pick, c) for c in keys}, seed="Mean")]:
        iv = f"{r['lo']:.2f} to {r['hi']:.2f}" if r["seed"] != "Mean" else "-"
        L.append(f"| {r['seed']} | {r['sprayed']:.1f} | {r['base_missed']:.2f} | {r['new_missed']:.2f} | {r['gain']:+.2f} | {iv} | {r['new_area_same_missed']:.1f} | {r['base_iou']:.3f} | {r['new_iou']:.3f} |")
    L += ["", "## All settings tried", "", "| lambda | k | Mean difference (points) | Worst seed (points) | Mean weed IoU |", "|---|---|---|---|---|"]
    for q in done: L.append(f"| {q[0]} | {q[1]} | {avg(q, 'gain'):+.2f} | {min(r['gain'] for r in done[q][0]):+.2f} | {avg(q, 'new_iou'):.3f} |")
    L += ["", "## Where weeds are missed (mean of seeds, equal sprayed area)", "", "| Group | Weedy cells | Missed, baseline (%) | Missed, new loss (%) |", "|---|---|---|---|"]
    for j in range(len(details[0])):
        L.append(f"| {details[0][j][0]} | {details[0][j][1]} | {np.mean([d[j][2] for d in details]):.1f} | {np.mean([d[j][3] for d in details]):.1f} |")
    L += ["", f"Limit: at least {PASS:.0f} points fewer missed weedy cells in every seed."]
    if passed and not tuned: L.append("**Decision: CONTINUE to Stage 4.**")
    elif passed: L.append("**Decision: CONTINUE to Stage 4, with care. The setting was chosen on the same blocks it is judged on.**")
    else: L.append("**Decision: STOP. The spray-cell loss does not beat the tuned baseline by the agreed limit.**")
    (a.out / "stage3_report.md").write_text("\n".join(L) + "\n"); print("\n" + "\n".join(L) + "\n", flush=True); log("Finished.")


if __name__ == "__main__":
    main()
