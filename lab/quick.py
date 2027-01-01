"""quick.py OUT.npz tag=ckpt ...: paired test on two scrolls that no tuning here ever sees.
PHerc0841: the 60,213 public points of villa PR #2877. PHerc1447: hand labels of windings w058 and w060 (YoussefMoNader).
Crops are drawn once with a fixed seed; each is read alone; all readers see the same crops and the same surfaces.
A tag that ends with _mirrored gets the same surfaces flipped left to right, so the reader sees mirrored letters."""
import sys
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geo import *
import tifffile, surface_benchmark_0841 as SB
from PIL import Image; Image.MAX_IMAGE_PIXELS = None
from concurrent.futures import ThreadPoolExecutor
OFF = [-12, -8, -4, -2, 0, 2, 4, 8, 12]


def normals(Pz):
    with np.errstate(invalid="ignore", divide="ignore"): n = np.cross(np.gradient(Pz, axis=1), np.gradient(Pz, axis=0)); return n / np.linalg.norm(n, axis=-1, keepdims=True)


def p1447():
    B = []; U = "https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/main/"
    for w in ("w058", "w060"):
        f = {n: get(U + f"{w}/{n}", f"{CACHE}/1447/{w}/{n}") for n in ("tifxyz/x.tif", "tifxyz/y.tif", "tifxyz/z.tif", "labels/inklabels.png", "labels/mask.png")}
        g = np.stack([tifffile.imread(f[f"tifxyz/{c}.tif"]).astype(np.float64) for c in "xyz"], -1); g[~(g[..., 2] > 0)] = np.nan; n = normals(g)
        ink, m = (np.asarray(Image.open(f[f"labels/{k}.png"]).convert("L"))[::4, ::4][:g.shape[0], :g.shape[1]] for k in ("inklabels", "mask"))
        g, n = g[:ink.shape[0], :ink.shape[1]], n[:ink.shape[0], :ink.shape[1]]; ok = (m > 0) & np.isfinite(g).all(-1) & np.isfinite(n).all(-1)
        B.append(("PHerc1447-" + w, g[ok][:, ::-1], n[ok][:, ::-1], ink[ok] > 127))
    return B


def main():
    out = sys.argv[1]; specs = [a.split("=", 1) for a in sys.argv[2:]]; geo = Geo(); rng = np.random.default_rng(7); per = int(os.environ.get("PER", 14))
    sets = [("PHerc0841", "umb_PHerc0841", SB.points(CACHE + "/0841")), ("PHerc1447", "umb_PHerc1447", p1447())]; jobs = []
    for sc, um, B in sets:
        cp = np.array(sorted((c["z"], c["x"], c["y"]) for c in json.load(open(f"{LIFT}/umbilicus/{um}.json"))["control_points"])); vol = volume(sc)
        for seg, Pz, n, y in B:
            left = np.ones(len(Pz), bool)
            for _ in range(per):
                if not left.any(): break
                c = Pz[rng.choice(np.flatnonzero(left))] + rng.uniform(-40, 40, 3); st = np.round(c - P / 2).astype(int); near = (np.abs(Pz - c) < 88).all(1); left &= ~(np.abs(Pz - c) < 70).all(1)
                z = c[0]; d = np.array([0, c[1] - np.interp(z, cp[:, 0], cp[:, 2]), c[2] - np.interp(z, cp[:, 0], cp[:, 1])])
                jobs.append((seg, vol, st, d / np.linalg.norm(d), Pz[near], n[near], y[near]))
    seen = {p: load_reader(p)[0].eval() for _, p in specs}; nets = [(t, seen[p]) for t, p in specs]; R = {t: [] for t, _ in nets}; Y = []; G = []; C = []; t0 = time.time()
    with ThreadPoolExecutor(3) as ex:
        for k, ((seg, _, st, d, Pz, n, y), crop) in enumerate(zip(jobs, ex.map(lambda j: read_crop(j[1], j[2]), jobs))):
            g = geo.sheets(crop, d); dev = geo.dev; pz = torch.tensor(Pz - st - (P / 2 - 0.5), device=dev).float(); nn = torch.tensor(n.copy(), device=dev).float()
            if (nn @ g["w"]).median() < 0: nn = -nn                                     # offsets count outwards, from recto to verso
            full = g; g = narrow(g, torch.cat([pz + o * nn for o in OFF]))
            if k == 0:                                                                   # the shortcut must not change the numbers
                a, b = (at_points(x, list(read_sheets(geo, x, nets[0][1])), pz) for x in (full, g)); i = a[1]; print("surfaces", len(full["H"]), "->", len(g["H"]), "largest change", float((a[0] - b[0])[:, i].abs().max()), bool((a[1] == b[1]).all()), flush=True)
            for t, net in nets:
                q = dict(g, u=-g["u"], H=torch.flip(g["H"], (2,))) if t.endswith("_mirrored") else g; p, ok = read_sheets(geo, q, net); f = []
                for o in OFF:
                    v, ins = at_points(q, [p, ok], pz + o * nn); f.append(torch.where(ins & (v[1] > 0.5), v[0] / v[1].clamp_min(1e-3), torch.nan))
                R[t].append(torch.stack(f).cpu().numpy())
            Y.append(y); G += [seg] * len(y); C += [k] * len(y)
            if k % 10 == 0: print(k, "of", len(jobs), round(time.time() - t0), "s", flush=True)
    Y = np.concatenate(Y); G = np.array(G); C = np.array(C); np.savez_compressed(out, y=Y, g=G, c=C, **{"r_" + t: np.concatenate(v, 1) for t, v in R.items()}); report(out)


def report(path):
    d = np.load(path); Y, G = d["y"], d["g"]; R = {k[2:]: d[k] for k in d.files if k.startswith("r_")}; ok = np.all([np.isfinite(v).all(0) for v in R.values()], 0)
    lo = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    if len(R) > 1: R["ALL mean"] = np.mean([R[k] for k in R], 0); R["ALL logit"] = np.mean([lo(R[k]) for k in R if k != "ALL mean"], 0)
    print("points", ok.sum(), "of", len(Y)); c = OFF.index(0)
    for t, v in R.items():
        row = []
        for s in np.unique(G):
            m = ok & (G == s)
            if Y[m].sum() > 50 and (~Y[m]).sum() > 50: row.append((s[-12:], round(auc(v[c][m & Y], v[c][m & ~Y]), 4)))
        m = ok & Y; prof = [round(float(v[i][m].mean()), 3) for i in range(len(OFF))]
        print(f"{t:16s} mean AUC {np.mean([a for _, a in row]):.4f}", row, "ink by depth", prof, flush=True)


if __name__ == "__main__": main()
