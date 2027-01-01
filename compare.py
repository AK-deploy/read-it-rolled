"""compare.py TEST.npz BASE NEW [SHEETS]: how much better NEW is than BASE on the points quick.py saved, with a 95% range.
AUC per traced sheet, then the mean over sheets. The range resamples whole crops (200 times), because neighbouring points are not independent."""
import sys, numpy as np
from scipy.stats import rankdata
d = np.load(sys.argv[1]); A, B = (d["r_" + k][d["r_" + k].shape[0] // 2] for k in sys.argv[2:4]); Y, G, C = d["y"], d["g"], d["c"]; ok = np.isfinite(A) & np.isfinite(B); A, B, Y, G, C = (v[ok] for v in (A, B, Y, G, C)); rng = np.random.default_rng(0)


def auc(v, y): r = rankdata(v); p = y.sum(); n = len(y) - p; return (r[y].sum() - p * (p + 1) / 2) / (p * n) if p and n else np.nan


F = sys.argv[4] if len(sys.argv) > 4 else ""; segs = np.array([s for s in np.unique(G) if F in s]); parts = {s: [np.flatnonzero(C == c) for c in np.unique(C[G == s])] for s in segs}; f = lambda I: np.array([[auc(A[i], Y[i]), auc(B[i], Y[i])] for i in I])
for s in segs: a, b = f([np.concatenate(parts[s])])[0]; each = f(parts[s]); print(f"{s:28s} crops {len(parts[s]):3d}  {sys.argv[2]} {a:.3f}  {sys.argv[3]} {b:.3f}  better in {int(np.nansum(each[:, 1] > each[:, 0]))} of {int(np.isfinite(each).all(1).sum())} crops")
m = np.nanmean(f([np.concatenate(parts[s]) for s in segs]), 0); D = [np.diff(np.nanmean(f([np.concatenate([parts[s][j] for j in rng.integers(len(parts[s]), size=len(parts[s]))]) for s in segs]), 0))[0] for _ in range(200)]
print(f"mean {m[0]:.4f} -> {m[1]:.4f}, change {m[1] - m[0]:+.4f}, 95% range {np.percentile(D, 2.5):+.4f} to {np.percentile(D, 97.5):+.4f}; {int(np.isin(G, segs).sum())} points, {len(np.unique(C[np.isin(G, segs)]))} crops")
