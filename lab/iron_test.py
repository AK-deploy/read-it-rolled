"""iron_test.py OUT.npz [PER]: does a second pass keep the surfaces on their sheet, and does the same reader then see more ink?
Same cubes for every row: PHerc0846A (crushed; labels of HercUeNet), PHerc0841 and PHerc1447. The written side is taken from the traced sheet for all rows,
so only the surfaces differ. Nothing was trained on these scrolls."""
import sys
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iron import *
from quick import p1447, SB
import glob
from concurrent.futures import ThreadPoolExecutor
VOL["PHerc0846A"] = "20250728152254-9.362um-1.2m-113keV-masked.zarr"
WAYS = {"ct 1": dict(mark=0, passes=1), "ct 2": dict(mark=0, passes=2), "m7 1": dict(mark=1, passes=1), "m7 2": dict(mark=1, passes=2), "m7 3": dict(mark=1, passes=3), "m7 2 round": dict(mark=1, passes=2, sig2=(4., 4., 4.), smooth2=4.)}


def main():
    out = sys.argv[1]; per = int(sys.argv[2]) if len(sys.argv) > 2 else 6; rng = np.random.default_rng(11); sets = []
    for f in sorted(glob.glob(CACHE + "/846a/*.npz")): d = np.load(f); sets.append(("PHerc0846A", os.path.basename(f)[:-4], d["zyx"].astype(np.float64), -d["n"].astype(np.float64), d["ink"] > 0))
    sets += [("PHerc0841", *b) for b in SB.points(CACHE + "/0841")] + [("PHerc1447", *b) for b in p1447()]; vols = {s: volume(s) for s in {a[0] for a in sets}}; jobs = []
    for sc, seg, Pz, n, y in sets:
        left = np.ones(len(Pz), bool)
        for _ in range(per):
            if left.sum() < 200: break
            c = Pz[rng.choice(np.flatnonzero(left))] + rng.uniform(-30, 30, 3); near = (np.abs(Pz - c) < 110).all(1); left &= ~(np.abs(Pz - c) < 60).all(1); jobs.append((sc, seg, np.round(c - P / 2).astype(int), Pz[near], n[near], y[near]))
    geo, net, R, D, Y, G, C, t0 = Iron(), load_reader(f"{LIFT}/weights/argus-v3.pth")[0].eval(), {k: [] for k in WAYS}, {k: [] for k in WAYS}, [], [], [], time.time(); M = Mark()
    with ThreadPoolExecutor(3) as ex:
        for k, ((sc, seg, st, Pz, n, y), crop) in enumerate(zip(jobs, ex.map(lambda j: read_crop(vols[j[0]], j[2]), jobs))):
            pz = torch.tensor(Pz - st - (P / 2 - .5)).cuda().float(); nn = torch.tensor(np.ascontiguousarray(n)).cuda().float(); mk = F.interpolate(M(crop)[None, None], scale_factor=2, mode="trilinear")[0, 0]; d = n.mean(0)
            if k and "PHerc0846A" != sc and ((nn @ torch.tensor(d).cuda().float()) < 0).float().mean() > .2: print("mixed normals", seg)
            for name, kw in WAYS.items():
                kw = dict(kw); g = geo.sheets(crop, d / np.linalg.norm(d), mark=mk if kw.pop("mark") else None, **kw); D[name].append(follow(g, pz).cpu().numpy()); g = narrow(g, pz); p, ok = read_sheets(geo, g, net); v, ins = at_points(g, [p, ok], pz); R[name].append(torch.where(ins & (v[1] > .5), v[0] / v[1].clamp_min(1e-3), torch.nan).cpu().numpy())
            Y.append(y); G += [seg] * len(y); C += [k] * len(y)
            if k % 10 == 0: print(k, "of", len(jobs), round(time.time() - t0), "s", flush=True)
    Y, G, C = np.concatenate(Y), np.array(G), np.array(C); R = {k: np.concatenate(v) for k, v in R.items()}; ok = np.all([np.isfinite(v) for v in R.values()], 0); np.savez_compressed(out, y=Y, g=G, c=C, **{"r_" + k: v[None] for k, v in R.items()})
    sc = np.array([s.split("_")[0].split("-")[0] if s.startswith("PHerc") else "PHerc0841" for s in G])
    for name in WAYS:
        row = []
        for s in np.unique(sc):
            a = [auc(R[name][m & Y], R[name][m & ~Y]) for q in np.unique(G[sc == s]) for m in [ok & (G == q)] if Y[m].sum() > 50 and (~Y[m]).sum() > 50]; ids = [i for i, j in enumerate(jobs) if (j[0] == s)]; d = [D[name][i] for i in ids if len(D[name][i]) > 200]
            row.append(f"{s[-5:]} AUC {np.mean(a):.3f} on sheet {np.mean([(np.abs(t) < 3).mean() for t in d]):.3f} off {np.mean([np.abs(t).mean() for t in d]):.2f}")
        print(f"{name:11s}", " | ".join(row), flush=True)
    print("IRONDONE", ok.sum(), "of", len(Y), "points", len(jobs), "cubes")


if __name__ == "__main__": main()
