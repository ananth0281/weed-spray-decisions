#!/usr/bin/env python3
"""Which fix restores trust in a new campaign? One job, same test as weed_transfer2.py.

Options: (A) reference 4-band model, reused from results_transfer2; (B) red-edge + NIR only;
(C) the 4-band model fine-tuned on 1, 2 or 4 labelled blocks of the new campaign.
Threshold always set at home (10% missed). New-campaign cells inside the labelled blocks are never scored.
Maps 003 and 005 are never read.
"""
import argparse, csv, math, random, sys, time
from pathlib import Path
import numpy as np
import torch, segmentation_models_pytorch as smp
import weed_transfer2 as T
from weed_stage12 import BLOCK, CROP, MAX_MISSED, TOPK, log

CAMP, G = T.CAMP, T.G
LIMIT_MISSED, LIMIT_WASTE = T.LIMIT_MISSED, T.LIMIT_WASTE
ALL4, REDNIR = [0, 1, 2, 3], [2, 3]                 # order R, G, RE, NIR
SHOTS = [1, 2, 4]


def cut(s, w):
    pos = np.sort(s[w]); return float(pos[int(math.floor(MAX_MISSED * len(pos)))])
FT_STEPS = 300


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True); p.add_argument("--prev", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); p.add_argument("--init", required=True)
    p.add_argument("--epochs", type=int, default=100); p.add_argument("--batch", type=int, default=16); p.add_argument("--steps", type=int, default=0)
    p.add_argument("--ft-steps", type=int, default=FT_STEPS); p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3]); p.add_argument("--allow-cpu", action="store_true")
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and not a.allow_cpu: sys.exit("ERROR: PyTorch cannot see a GPU.")
    for s in a.seeds:
        for c in CAMP:
            f = a.prev / f"unet_r34_4band_{c}_plain_seed{s}.pt"
            if not f.exists(): sys.exit(f"ERROR: {f} is missing; it comes from the previous job")
    import json
    blocks = json.loads((a.prev / "blocks.json").read_text())
    root = T.tiles_root(a.data); maps = {}
    for sensor, ms in CAMP.values():
        for m in ms: maps[m] = T.load(root, sensor, m)
    held = {m: np.zeros_like(maps[m]["valid"]) for m in maps}
    for m in maps:
        for y, x in blocks[m]: held[m][y:y+BLOCK, x:x+BLOCK] = True
    full = {m: [[y, x] for y in range(0, maps[m]["label"].shape[0], BLOCK) for x in range(0, maps[m]["label"].shape[1], BLOCK)
                if maps[m]["valid"][y:y+BLOCK, x:x+BLOCK].any()] for m in maps}
    X = {}
    for m in maps:
        x, ok = maps[m]["img"], maps[m]["valid"]; px = x[:, ok][:, ::7].astype(np.float64)
        x = (x - px.mean(1)[:, None, None].astype(np.float32)) / (px.std(1)[:, None, None].astype(np.float32) + 1e-6); x[:, ~ok] = 0
        X[m] = torch.from_numpy(x).to(dev, torch.float16 if dev == "cuda" else torch.float32)
    Y = {m: torch.from_numpy(np.where(maps[m]["valid"], maps[m]["label"], 255).astype(np.uint8)).to(dev) for m in maps}

    def crops(ms, inside=None):
        out = []
        for m in ms:
            if inside is None:
                S = lambda q: (lambda s: (s[CROP:, CROP:] - s[:-CROP, CROP:] - s[CROP:, :-CROP] + s[:-CROP, :-CROP])[::16, ::16])(np.pad(np.cumsum(np.cumsum(q, 0, dtype=np.int64), 1), ((1, 0), (1, 0))))
                out += [(m, int(r)*16, int(c)*16) for r, c in np.argwhere((S(maps[m]["valid"]) >= .5*CROP*CROP) & (S(held[m]) == 0))]
            else:
                H, W = Y[m].shape
                for y0, x0 in inside.get(m, []):
                    for y in range(y0, min(y0 + BLOCK, H) - CROP + 1, 16):
                        for x in range(x0, min(x0 + BLOCK, W) - CROP + 1, 16):
                            if maps[m]["valid"][y:y+CROP, x:x+CROP].mean() >= .5: out.append((m, y, x))
        return out

    def net_for(chans, state=None):
        net = smp.Unet("resnet34", encoder_weights=None, in_channels=len(chans), classes=3)
        if state is None:
            sd = torch.load(a.init, map_location="cpu"); five = [0, 1, 3, 4]          # 5-band order R, G, B, RE, NIR
            sd["conv1.weight"] = sd["conv1.weight"][:, [five[c] for c in chans]] * 5 / len(chans); net.encoder.load_state_dict(sd)
        else:
            net.load_state_dict(state)
        return net.to(dev)

    def fit(net, chans, org, steps, epochs, seed, pick_on=None, ck=None):
        rng = random.Random(seed); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=.01); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps * epochs)
        sca = torch.amp.GradScaler(dev, enabled=dev == "cuda"); best, tmp = -1, Path(str(ck) + ".tmp") if ck else None
        for ep in range(1, epochs + 1):
            net.train(); run = 0
            for _ in range(steps):
                xs, ys = [], []
                for m, y, x in rng.choices(org, k=a.batch):
                    u, t = X[m][chans, y:y+CROP, x:x+CROP].float(), Y[m][y:y+CROP, x:x+CROP].long()
                    if rng.random() < .5: u, t = u.flip(2), t.flip(1)
                    if rng.random() < .5: u, t = u.flip(1), t.flip(0)
                    q = rng.randrange(4); xs.append(torch.rot90(u, q, (1, 2)) * rng.uniform(.9, 1.1) + rng.uniform(-.1, .1)); ys.append(torch.rot90(t, q, (0, 1)))
                with torch.autocast(dev, enabled=dev == "cuda"): z = net(torch.stack(xs))
                l = T.pixel_loss(z, torch.stack(ys)); opt.zero_grad(set_to_none=True); sca.scale(l).backward(); sca.step(opt); sca.update(); sch.step(); run += l.item()
            if not math.isfinite(run): sys.exit("ERROR: the loss is not finite")
            if pick_on and (ep % 5 == 0 or ep == epochs):
                i = measure(net, chans, pick_on[0], pick_on[1])["iou"][2]
                if i > best: best = i; torch.save(net.state_dict(), tmp)
        if pick_on: net.load_state_dict(torch.load(tmp, map_location=dev)); tmp.replace(ck)
        elif ck: torch.save(net.state_dict(), ck)
        return net

    @torch.no_grad()
    def measure(net, chans, ms, where, skip=None):
        net.eval(); P = 60; n = BLOCK // G; cm = torch.zeros(3, 3, device=dev); sc = {k: [] for k in TOPK}; weed, blk, mp = [], [], []
        f = lambda q: q.reshape(n, G, n, G).permute(0, 2, 1, 3).reshape(n*n, G*G)
        for m in ms:
            H, W = Y[m].shape
            for y, x in where[m]:
                w = torch.zeros(1, len(chans), BLOCK+2*P, BLOCK+2*P, device=dev); y0, x0, y1, x1 = max(y-P, 0), max(x-P, 0), min(y+BLOCK+P, H), min(x+BLOCK+P, W)
                w[0, :, y0-y+P:y1-y+P, x0-x+P:x1-x+P] = X[m][chans, y0:y1, x0:x1].float()
                with torch.autocast(dev, enabled=dev == "cuda"): pr = net(w).float().softmax(1)[0, :, P:-P, P:-P]
                t = torch.full((BLOCK, BLOCK), 255, dtype=torch.uint8, device=dev); yy, xx = min(y+BLOCK, H), min(x+BLOCK, W); t[:yy-y, :xx-x] = Y[m][y:yy, x:xx]
                if skip and [y, x] in skip.get(m, []): t[:] = 255
                ok = t != 255
                if not ok.any(): continue
                cm += torch.bincount(t[ok].long()*3 + pr.argmax(0)[ok], minlength=9).reshape(3, 3)
                tt = f(t); good = (tt != 255).sum(1) >= .9*G*G; top = f(torch.where(ok, pr[2], torch.zeros_like(pr[2]))).topk(max(TOPK), 1).values
                for k in TOPK: sc[k].append(top[:, :k].mean(1)[good].cpu().numpy())
                c = (tt == 2).any(1)[good].cpu().numpy(); weed.append(c); blk += [len(weed)]*len(c); mp += [m]*len(c)
        i = cm.diag() / (cm.sum(0) + cm.sum(1) - cm.diag()).clamp(min=1)
        return dict(iou=[float(v) for v in i], score={k: np.concatenate(v) for k, v in sc.items()}, weed=np.concatenate(weed), mp=np.array(mp))

    def judge(net, chans, src, tgt, skip=None):
        home = measure(net, chans, CAMP[src][1], blocks)
        k = min(TOPK, key=lambda q: (home["score"][q] >= cut(home["score"][q], home["weed"])).mean()); th = cut(home["score"][k], home["weed"])
        r = measure(net, chans, CAMP[tgt][1], full, skip); s, w = r["score"][k], r["weed"]; spray = s >= th; own = s >= cut(s, w)
        return dict(home_iou=home["iou"][2], weed_iou=r["iou"][2], crop_iou=r["iou"][1], weedy_cells=int(w.sum()), missed=100*(~spray[w]).mean(), waste=100*spray[~w].mean(),
                    waste_if_retuned=100*own[~w].mean(), maps={m: (100*(~spray[(r["mp"] == m) & w]).mean(), 100*spray[(r["mp"] == m) & ~w].mean()) for m in CAMP[tgt][1] if ((r["mp"] == m) & w).any()})

    n_train = sum(int((maps[m]["valid"] & ~held[m]).sum()) for m in CAMP["Germany"][1]); steps = a.steps or math.ceil(n_train / CROP**2 / a.batch)
    rows = []
    def add(opt, src, seed, r, shots=0):
        tgt = next(c for c in CAMP if c != src); r.update(option=opt, train=src, test=tgt, seed=seed, shots=shots); rows.append(r)
        log(f"{opt} {src}->{tgt} seed {seed}: home weed IoU {r['home_iou']:.3f}; new weed IoU {r['weed_iou']:.3f}, crop IoU {r['crop_iou']:.3f}, missed {r['missed']:.1f}%, clean sprayed {r['waste']:.1f}%")

    for src in CAMP:
        tgt = next(c for c in CAMP if c != src)
        for seed in a.seeds:
            ref = net_for(ALL4, torch.load(a.prev / f"unet_r34_4band_{src}_plain_seed{seed}.pt", map_location="cpu"))
            add("A: four bands", src, seed, judge(ref, ALL4, src, tgt))
            ck = a.out / f"unet_r34_rednir_{src}_seed{seed}.pt"
            if ck.exists(): rn = net_for(REDNIR, torch.load(ck, map_location="cpu"))
            else: rn = fit(net_for(REDNIR), REDNIR, crops(CAMP[src][1]), steps, a.epochs, seed, (CAMP[src][1], blocks), ck)
            add("B: red-edge + NIR", src, seed, judge(rn, REDNIR, src, tgt))
            rng = np.random.default_rng(100 + seed)
            good = [(m, b) for m in CAMP[tgt][1] for b in full[m] if (maps[m]["valid"][b[0]:b[0]+BLOCK, b[1]:b[1]+BLOCK].mean() > .6)
                    and ((maps[m]["label"][b[0]:b[0]+BLOCK, b[1]:b[1]+BLOCK] == 2) & maps[m]["valid"][b[0]:b[0]+BLOCK, b[1]:b[1]+BLOCK]).sum() > 500
                    and ((maps[m]["label"][b[0]:b[0]+BLOCK, b[1]:b[1]+BLOCK] == 1) & maps[m]["valid"][b[0]:b[0]+BLOCK, b[1]:b[1]+BLOCK]).sum() > 500]
            if len(good) < max(SHOTS): sys.exit(f"ERROR: only {len(good)} usable labelled blocks in {tgt}")
            chosen = [good[i] for i in rng.permutation(len(good))[:max(SHOTS)]]; skip = {}
            for m, b in chosen: skip.setdefault(m, []).append(b)          # the same cells are scored for 1, 2 and 4 blocks
            for k in SHOTS:
                use = {}
                for m, b in chosen[:k]: use.setdefault(m, []).append(b)
                base = torch.load(a.prev / f"unet_r34_4band_{src}_plain_seed{seed}.pt", map_location="cpu")
                ft = fit(net_for(ALL4, base), ALL4, crops(CAMP[tgt][1], use) + crops(CAMP[src][1]), a.ft_steps, 1, seed)   # mixes home and new crops
                add(f"C: fine-tuned, {k} block{'s' if k > 1 else ''}", src, seed, judge(ft, ALL4, src, tgt, skip), k)

    with open(a.out / "options.csv", "w", newline="") as h:
        keys = [k for k in rows[0] if k != "maps"]; w = csv.DictWriter(h, keys); w.writeheader(); w.writerows([{k: r[k] for k in keys} for r in rows])
    av = lambda q, c: float(np.mean([r[c] for r in q])); sel = lambda o, s: [r for r in rows if r["option"] == o and r["train"] == s]
    within = lambda q: all(r["missed"] < LIMIT_MISSED and r["waste"] < LIMIT_WASTE for r in q)
    opts = list(dict.fromkeys(r["option"] for r in rows))
    L = ["# Which fix restores trust in a new campaign?", "", f"{len(a.seeds)} seeds, {G} cm cells, threshold set at home for 10% missed. Fine-tuning: {a.ft_steps} steps from the four-band model; cells in the 4 chosen blocks are never scored.", "",
         "| Option | Trained on | Tested on | Home weed IoU | New weed IoU | New crop IoU | Missed weedy cells (%) | Range | Clean cells sprayed (%) | Range | Within limits, every seed |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for src in CAMP:
        for o in opts:
            q = sel(o, src); mi = [r["missed"] for r in q]; wa = [r["waste"] for r in q]
            L.append(f"| {o} | {src} | {q[0]['test']} | {av(q,'home_iou'):.3f} | {av(q,'weed_iou'):.3f} | {av(q,'crop_iou'):.3f} | **{av(q,'missed'):.1f}** | {min(mi):.1f} to {max(mi):.1f} | **{av(q,'waste'):.1f}** | {min(wa):.1f} to {max(wa):.1f} | {'yes' if within(q) else 'no'} |")
    L += ["", "## By map (mean of seeds): missed / clean sprayed (%)", "", "| Option | Trained on | " + " | ".join(f"Map {m}" for c in CAMP for m in CAMP[c][1]) + " |", "|---|---|" + "---|" * sum(len(v[1]) for v in CAMP.values())]
    for src in CAMP:
        for o in opts:
            q = sel(o, src); cells = []
            for c in CAMP:
                for m in CAMP[c][1]:
                    v = [r["maps"][m] for r in q if m in r["maps"]]
                    cells.append(f"{np.mean([x[0] for x in v]):.1f} / {np.mean([x[1] for x in v]):.1f}" if v else "")
            L.append(f"| {o} | {src} | " + " | ".join(cells) + " |")
    bands_fix = within(sel("B: red-edge + NIR", "Germany")) and within(sel("B: red-edge + NIR", "Switzerland"))
    need = next((k for k in SHOTS if within(sel(f"C: fine-tuned, {k} block{'s' if k > 1 else ''}", "Germany")) and within(sel(f"C: fine-tuned, {k} block{'s' if k > 1 else ''}", "Switzerland"))), None)
    L += ["", f"Limits in the new campaign: fewer than {LIMIT_MISSED:.0f}% of weedy cells missed and fewer than {LIMIT_WASTE:.0f}% of clean cells sprayed, in every seed and both directions."]
    if bands_fix: L.append("**Decision: PATH 1. Choosing red-edge and NIR is enough. The paper is about which bands transfer between cameras.**")
    elif need: L.append(f"**Decision: PATH 2. Band choice is not enough; {need} labelled block{'s' if need > 1 else ''} (about {need * 100} m²) restore the limits. The paper is about how little local labelling restores trust.**")
    else: L.append("**Decision: PATH 3. Neither fix restores the limits with up to 4 labelled blocks. The paper is about detecting when a weed map cannot be trusted.**")
    (a.out / "options_report.md").write_text("\n".join(L) + "\n"); print("\n" + "\n".join(L) + "\n", flush=True); log("Finished.")


if __name__ == "__main__":
    main()
