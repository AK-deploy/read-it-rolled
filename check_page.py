"""check_page.py OUT_DIR w058|w060: holds the pages of a PHerc1447 slab against a sheet that people traced and labelled by hand.
The traced sheet is used only here, after the pages are finished. Finds the page that lies on it, and saves the label as it falls on that page."""
import sys
from leaf import *
from show import sheet1447, up


def main():
    out, w = sys.argv[1:3]; d = np.load(out + "/pages.npz"); A = d["cubes"] if "cubes" in d else np.zeros(0); I, K, Hh, at = d["ink"], d["ok"], d["heights"], d["at"]; slab = Slab(str(d["scroll"]), at, d["ink"].shape[1], 2 * int(d["slice"].shape[0] // 2)); g, n, ink, m, k = sheet1447(w); near = np.abs(np.nan_to_num(g, nan=1e9) - at).max(-1) < 900; i, j = np.nonzero(near); a, b = slice(max(i.min() - 1, 0), i.max() + 2), slice(max(j.min() - 1, 0), j.max() + 2)
    p = up(g[a, b], k).numpy(); lab = ink[a.start * k:a.stop * k, b.start * k:b.stop * k][:p.shape[0], :p.shape[1]]; msk = m[a.start * k:a.stop * k, b.start * k:b.stop * k][:p.shape[0], :p.shape[1]]; p = p[:lab.shape[0], :lab.shape[1]]; ok = np.isfinite(p).all(-1) & (msk > 0); q = slab.place(p[ok].astype(float)); y = lab[ok] > 127; N = I.shape[1]
    v, u = np.round(q[:, 1] + N / 2 - .5).astype(int), np.round(q[:, 2] + N / 2 - .5).astype(int); k_ = (v >= 0) & (v < N) & (u >= 0) & (u < N) & (np.abs(q[:, 0]) < slab.n[0] / 2); c = np.zeros((3, N * N)); idx = v[k_] * N + u[k_]
    for r, t in enumerate((np.ones(k_.sum()), q[k_, 0], y[k_].astype(float))): np.add.at(c[r], idx, t)
    bl = lambda x: F.avg_pool2d(torch.tensor(x).view(1, 1, N, N), 3, 1, 1)[0, 0].numpy(); cnt, hs, ls = (bl(x) for x in c); have = cnt > 0; z = np.where(have, hs / np.maximum(cnt, 1e-9), np.nan); L_ = np.where(have, ls / np.maximum(cnt, 1e-9), 0) > .5
    off = []
    for h in Hh: e = F.interpolate(torch.tensor(h)[None, None], size=(N, N), mode="bilinear", align_corners=False)[0, 0].numpy() - z; off.append(np.nanmedian(np.abs(e)))
    b = int(np.argmin(off)); e = F.interpolate(torch.tensor(Hh[b])[None, None], size=(N, N), mode="bilinear", align_corners=False)[0, 0].numpy() - z; on = have & K[b]; close = on & (np.abs(e) < 4); s = I[b].astype(float)
    print(f"page {b + 1} of {len(I)} lies on {w}: the traced sheet covers {have.mean():.0%} of the page; distance median {np.nanmedian(np.abs(e[on])):.1f} voxels, within 4 voxels on {close.sum() / on.sum():.0%}; ink AUC on the whole overlap {auc(s[on & L_], s[on & ~L_]):.3f}, where within 4 voxels {auc(s[close & L_], s[close & ~L_]):.3f}; labelled ink {L_[on].mean():.0%}", flush=True)
    if len(A):
        mix = (s + A[b]) / 2
        for name, v in (("read cube by cube before flattening", A[b].astype(float)), ("average of the two", mix)): print(f"{name}: ink AUC on the whole overlap {auc(v[on & L_], v[on & ~L_]):.3f}, where within 4 voxels {auc(v[close & L_], v[close & ~L_]):.3f}", flush=True)
    print("CHECKDONE", flush=True)
    np.savez_compressed(out + f"/check_{w}.npz", page=b, label=(L_ * 255).astype(np.uint8), have=have, off=np.nan_to_num(e, nan=99).astype(np.float16))


if __name__ == "__main__": main()
