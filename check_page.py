"""check_page.py OUT_DIR SHEET: holds the pages of a slab against a sheet that people traced and labelled by hand.
SHEET is w058 or w060 (PHerc1447, YoussefMoNader) or w00, 896 or 405 (ends of PHerc0841 segment names, open data).
The traced sheet is used only here, after the pages are finished. Finds the page that lies on it and saves the label as it falls on that page."""
import sys
from leaf import *
import tifffile
from PIL import Image; Image.MAX_IMAGE_PIXELS = None


def normals(Pz):
    with np.errstate(invalid="ignore", divide="ignore"): n = np.cross(np.gradient(Pz, axis=1), np.gradient(Pz, axis=0)); return n / np.linalg.norm(n, axis=-1, keepdims=True)


def sheet1447(w):
    U = "https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/main/"; f = {n: get(U + f"{w}/{n}", f"{CACHE}/1447/{w}/{n}") for n in ("tifxyz/x.tif", "tifxyz/y.tif", "tifxyz/z.tif", "labels/inklabels.png", "labels/mask.png")}
    g = np.stack([tifffile.imread(f[f"tifxyz/{c}.tif"]).astype(np.float64) for c in "xyz"], -1); g[~(g[..., 2] > 0)] = np.nan; n = normals(g)
    ink, m = (np.asarray(Image.open(f[f"labels/{k}.png"]).convert("L"))[:g.shape[0] * 4, :g.shape[1] * 4] for k in ("inklabels", "mask")); return g[..., ::-1].copy(), n[..., ::-1].copy(), ink, m, 4


def up(a, k): return F.interpolate(torch.tensor(a.copy()).permute(2, 0, 1)[None].float(), scale_factor=k, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)


def traced(name, at):
    """voxel positions of the traced sheet near the slab, about one a voxel, with its ink label; only where people labelled"""
    near = lambda g: [slice(max(i.min() - 1, 0), i.max() + 2) for i in np.nonzero(np.abs(np.nan_to_num(g, nan=1e9) - at).max(-1) < 900)]
    if name in ("w058", "w060"):
        g, n, ink, m, k = sheet1447(name); a, b = near(g); p = up(g[a, b], k).numpy(); lab, msk = (q[a.start * k:a.stop * k, b.start * k:b.stop * k][:p.shape[0], :p.shape[1]] for q in (ink, m)); p = p[:lab.shape[0], :lab.shape[1]]; ok = np.isfinite(p).all(-1) & (msk > 0); return p[ok].astype(float), lab[ok] > 127
    import surface_benchmark_0841 as SB, zarr
    seg = [s for s in SB.TILES if s.endswith(name)][0]; c = CACHE + "/0841"; (A, sa), (B, _) = SB.mesh(seg, "2.403um", c), SB.mesh(seg, "9.366um", c); f = f"{c}/{seg}/labels.npz"
    if not os.path.exists(f): np.savez_compressed(f, **{k: np.asarray(zarr.open_array(f"{SB.S3}/segments/{seg}/{SB.LAB}/{k}.zarr/0", mode="r", storage_options={"anon": True})[:]) > 0 for k in ("inklabels", "supervision", "validation")})
    d = np.load(f); ink, sup = np.squeeze(d["inklabels"]), np.squeeze(d["supervision"]); B = B[..., ::-1]; a, b = near(B); H, W = A.shape[:2]; h, w = B.shape[:2]; st = np.nanmedian(np.linalg.norm(np.diff(B[a, b], axis=1), axis=-1)); fy, fx = np.meshgrid(np.arange(a.start, a.stop, 1 / st), np.arange(b.start, b.stop, 1 / st), indexing="ij"); p = SB.bil(B, fy, fx); y, x = (np.clip(np.rint(((q + .5) * (N / n) - .5) / sa).astype(int), 0, M - 1) for q, N, n, M in ((fy, H, h, ink.shape[0]), (fx, W, w, ink.shape[1]))); ok = np.isfinite(p).all(-1) & sup[y, x]; return p[ok], ink[y, x][ok]


def main():
    out, w = sys.argv[1:3]; d = np.load(out + "/pages.npz"); I, K, Hh, at = d["ink"], d["ok"], d["heights"], d["at"]; N = I.shape[1]; slab = Slab(str(d["scroll"]), at, N, 2 * int(round(float(-d["depth"][0]))) + 12, d["R"], d["B"]); p, y = traced(w, at); q = slab.place(p)
    v, u = np.round(q[:, 1] + N / 2 - .5).astype(int), np.round(q[:, 2] + N / 2 - .5).astype(int); k = (v >= 0) & (v < N) & (u >= 0) & (u < N) & (np.abs(q[:, 0]) < slab.n[0] / 2); c = np.zeros((3, N * N)); idx = v[k] * N + u[k]
    for r, t in enumerate((np.ones(k.sum()), q[k, 0], y[k].astype(float))): np.add.at(c[r], idx, t)
    bl = lambda x: F.avg_pool2d(torch.tensor(x).view(1, 1, N, N), 3, 1, 1)[0, 0].numpy(); cnt, hs, ls = (bl(x) for x in c); have = cnt > 0; z = np.where(have, hs / np.maximum(cnt, 1e-9), np.nan); L_ = np.where(have, ls / np.maximum(cnt, 1e-9), 0) > .5
    if have.mean() < .02: print(f"{w} does not pass through this slab\nCHECKDONE"); return
    full = lambda h: F.interpolate(torch.tensor(h)[None, None], size=(N, N), mode="bilinear", align_corners=False)[0, 0].numpy() - z
    off = [np.nanmedian(np.abs(z[::4, ::4][have[::4, ::4]] - (full(h) + z)[::4, ::4][have[::4, ::4]])) for h in Hh]; b = int(np.argmin(off)); e = full(Hh[b]); on = have & K[b]; close = on & (np.abs(e) < 4)
    print(f"{d['scroll']} {w}: page {b + 1} of {len(I)}; the traced sheet covers {have.mean():.0%} of the page; distance median {np.median(np.abs(e[on])):.1f} voxels, within 4 voxels on {close.sum() / on.sum():.0%}; labelled ink {L_[on].mean():.0%}", flush=True); A = d["cubes"] if "cubes" in d else None; s = I[b].astype(float); rows = [("read on the flat page", s)]
    if A is not None: rows += [("read in single cubes, then flattened", A[b].astype(float)), ("average of the two", (s + A[b]) / 2)]
    for name, v in rows: print(f"  {name}: ink AUC {auc(v[on & L_], v[on & ~L_]):.3f} on all of it, {auc(v[close & L_], v[close & ~L_]):.3f} within 4 voxels", flush=True)
    np.savez_compressed(out + f"/check_{w}.npz", page=b, label=(L_ * 255).astype(np.uint8), have=have, off=np.nan_to_num(e, nan=99).astype(np.float16)); print("CHECKDONE", flush=True)


if __name__ == "__main__": main()
