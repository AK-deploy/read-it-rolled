"""settings.py OUT.npz [PER] [SEED]: which one setting to use for every scroll. m7 alone is used: "both" won on the cubes of seed 11 and not on those of seed 12. Same cubes for every row, on PHerc0846A (crushed), PHerc0841 and PHerc1447.
Rows: what shows where the sheets run (ct, m7, or both together) x ink reader x depth window moved by -2, 0 or +2 layers. Nothing was trained on these scrolls.
Every value is ink at a point of a traced sheet, read from one cube. settings.py OUT.npz --report prints the table again; --few keeps only argus-v3 and the middle window; --ways asks whether reading mirrored letters as well helps, and whether m7 may see the cube in one go."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glob, contextlib
from iron import *
from quick import p1447, SB
from concurrent.futures import ThreadPoolExecutor
VOL["PHerc0846A"] = "20250728152254-9.362um-1.2m-113keV-masked.zarr"
READERS = {"argus-v3": "https://huggingface.co/ruiconte/argus-v3/resolve/main/argus-v3.pth", "argus-v3-rot": "https://huggingface.co/sgoutteb/argus-v3-rot/resolve/main/argus-v3-rot.pth", "reader-v4": "https://huggingface.co/domenicor046/reader-v4/resolve/main/reader-v4.pth"}
GEO = {"ct": 0., "m7": 1., "both": .5}; SHIFT = (-2, 0, 2); FEW = "--few" in sys.argv
if FEW: sys.argv.remove("--few"); READERS = {"argus-v3": READERS["argus-v3"]}; SHIFT = (0,)
WAYS = "--ways" in sys.argv        # letters read upright and turned by 180 degrees, against the same two readings plus both mirrored; m7 in 8 windows, against m7 on the whole cube at once
if WAYS: sys.argv.remove("--ways"); READERS = {"argus-v3": READERS["argus-v3"]}; SHIFT = (0,); GEO = {"m7": 1., "m7 whole": 1.}
TURNS = {"2 ways": ((), (1, 2)), "4 ways": ((), (1, 2), (1,), (2,))}


@torch.no_grad()
def read(geo, g, nets):
    """(reader, shift, S, T, T) ink on the surfaces of g, and where each is valid"""
    S = len(g["H"]); o = torch.zeros(len(TURNS) if WAYS else len(nets), len(SHIFT), *g["H"].shape, device=geo.dev); k = torch.zeros(len(SHIFT), *g["H"].shape, device=geo.dev)
    for i in range(0, S, 8):
        lay, ok = geo.layers_on(g, slice(i, i + 8), extra=2)
        for b, e in enumerate(SHIFT):
            l, m = (v[:, e + 2:e + 2 + geo.layers] for v in (lay, ok)); k[b, i:i + 8] = (m.float().mean(1) > .5).float()
            if not (m.float().mean((1, 2, 3)) > .02).any(): continue
            inp = L.fast_mad(l, m)[:, None]
            if WAYS:
                with torch.autocast("cuda", dtype=torch.float16): one = {t: torch.flip(torch.sigmoid(logits(nets[0], torch.flip(inp, tuple(d + 2 for d in t))).float()), t) for t in TURNS["4 ways"]}
                for a, t in enumerate(TURNS.values()): o[a, b, i:i + 8] = sum(one[q] for q in t) / len(t)
                continue
            with torch.autocast("cuda", dtype=torch.float16):
                for a, net in enumerate(nets): o[a, b, i:i + 8] = .5 * (torch.sigmoid(logits(net, inp).float()) + torch.flip(torch.sigmoid(logits(net, torch.flip(inp, (3, 4))).float()), (1, 2)))
    return o, k


def main():
    out = sys.argv[1]; per = int(sys.argv[2]) if len(sys.argv) > 2 else 6; rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 11); sets = []
    for f in sorted(glob.glob(CACHE + "/846a/*.npz")): d = np.load(f); sets.append(("PHerc0846A", os.path.basename(f)[:-4], d["zyx"].astype(np.float64), -d["n"].astype(np.float64), d["ink"] > 0))
    sets += [("PHerc0841", *b) for b in SB.points(CACHE + "/0841")] + [("PHerc1447", *b) for b in p1447()]; vols = {s: volume(s) for s in {a[0] for a in sets}}; jobs = []
    for sc, seg, Pz, n, y in sets:
        left = np.ones(len(Pz), bool)
        for _ in range(per):
            if left.sum() < 200: break
            c = Pz[rng.choice(np.flatnonzero(left))] + rng.uniform(-30, 30, 3); near = (np.abs(Pz - c) < 110).all(1); left &= ~(np.abs(Pz - c) < 60).all(1); jobs.append((sc, seg, np.round(c - P / 2).astype(int), Pz[near], n[near], y[near]))
    geo, M, nets, t0 = Iron(), Mark(), [], time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        for k, u in READERS.items(): nets.append(load_reader(get(u, f"{LIFT}/weights/{k}.pth"))[0].eval())
    R, D, Y, G, C = [], [], [], [], []
    with ThreadPoolExecutor(4) as ex:
        for k, ((sc, seg, st, Pz, n, y), crop) in enumerate(zip(jobs, ex.map(lambda j: read_crop(vols[j[0]], j[2]), jobs))):
            pz = torch.tensor(Pz - st - (P / 2 - .5)).cuda().float(); mk = {}; d = n.mean(0); row = []; off = []
            for name, a in GEO.items():
                geo.share = a; M.whole = name.endswith("whole")
                if a and M.whole not in mk: mk[M.whole] = F.interpolate(M(crop)[None, None], scale_factor=2, mode="trilinear")[0, 0]
                g = geo.sheets(crop, d / np.linalg.norm(d), mark=mk[M.whole] if a else None, passes=2); t = follow(g, pz); off.append([float((t.abs() < 3).float().mean()), float(t.abs().mean())] if len(t) > 200 else [np.nan] * 2)
                g = narrow(g, pz); p, ok = read(geo, g, nets)
                for b in range(len(SHIFT)): v, ins = at_points(g, [*p[:, b], ok[b]], pz); row.append(torch.where(ins & (v[-1] > .5), v[:-1] / v[-1].clamp_min(1e-3), torch.nan).cpu().numpy())
            R.append(np.stack(row).reshape(len(GEO), len(SHIFT), len(TURNS) if WAYS else len(nets), -1)); D.append(off); Y.append(y); G += [seg] * len(y); C += [k] * len(y)
            if k % 10 == 0: print(k, "of", len(jobs), round(time.time() - t0), "s", flush=True)
    np.savez_compressed(out, r=np.concatenate(R, -1).astype(np.float16), y=np.concatenate(Y), g=np.array(G), c=np.array(C), d=np.array(D)); report(out); print("SETTINGSDONE", flush=True)


def report(path, rounds=200):
    """mean AUC over the sheets of each scroll, then over the three scrolls; change against the first row with a 95% range from resampling whole cubes"""
    d = np.load(path); r, Y, G, C = d["r"].astype(np.float32), d["y"], d["g"], d["c"]; ok = np.isfinite(r).all((0, 1, 2)); r, Y, G, C = r[..., ok], Y[ok], G[ok], C[ok]; gi, si, rd = list(GEO), list(SHIFT), list(TURNS) if WAYS else list(READERS); mid = si.index(0); segs = [s for s in np.unique(G) if Y[G == s].sum() > 50 and (~Y[G == s]).sum() > 50]; sc = ["PHerc0846A" if "0846A" in s else "PHerc1447" if "1447" in s else "PHerc0841" for s in segs]
    rows = {f"{g} + {q}": r[a, mid, b] for a, g in enumerate(gi) for b, q in enumerate(rd)}
    for a, g in enumerate(gi if not FEW and not WAYS else ()): rows[f"{g} + argus-v3, 3 windows"] = r[a, :, 0].mean(0); rows[f"{g} + all readers"] = r[a, mid].mean(0); rows[f"{g} + all readers, 3 windows"] = r[a].mean((0, 1))
    if not WAYS: rows["mean of ct and m7 ink, argus-v3"] = r[[0, 1], mid, 0].mean(0)
    if not FEW and not WAYS: rows["mean of ct and m7 ink, all readers, 3 windows"] = r[[0, 1]].mean((0, 1, 2))
    names = list(rows); V = np.stack([rows[n] for n in names]); parts = [[np.flatnonzero(C == c) for c in np.unique(C[G == s])] for s in segs]
    def score(I): a = np.array([[auc(v[i][Y[i]], v[i][~Y[i]]) if Y[i].any() and (~Y[i]).any() else np.nan for i in I] for v in V]); return np.stack([np.nanmean(a[:, [k for k, q in enumerate(sc) if q == s]], 1) for s in sorted(set(sc))], 1)
    m = score([np.concatenate(p) for p in parts]); rng = np.random.default_rng(0); B = np.stack([score([np.concatenate([p[j] for j in rng.integers(len(p), size=len(p))]) for p in parts]) for _ in range(rounds)]); base = 0 if WAYS else names.index("m7 + argus-v3"); dm = m.mean(1) - m[base].mean(); db = B.mean(2) - B[:, base].mean(1)[:, None]
    print(f"{ok.sum()} of {len(ok)} points, {len(np.unique(C))} cubes, {len(segs)} sheets; columns: " + ", ".join(sorted(set(sc))) + ", mean, change against " + names[base] + " (95% range)")
    for k in np.argsort(-m.mean(1)): print(f"{names[k]:46s}", *(f"{v:.3f}" for v in m[k]), f"| {m[k].mean():.4f} {dm[k]:+.4f} ({np.percentile(db[:, k], 2.5):+.4f} to {np.percentile(db[:, k], 97.5):+.4f})", flush=True)
    sq = np.array([s for s in d["g"][np.unique(d["c"], return_index=True)[1]]]); print("on the traced sheet within 3 voxels:", {g: {s: round(float(np.nanmean(d["d"][[(s[-5:] in q) if s != "PHerc0841" else ("0846A" not in q and "1447" not in q) for q in sq], a, 0])), 3) for s in sorted(set(sc))} for a, g in enumerate(gi)})


if __name__ == "__main__": report(sys.argv[1]) if "--report" in sys.argv else main()
