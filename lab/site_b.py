"""site_b.py OUT.npz [--report]: our 3D ink against the reading that the Greek Library Team published of Site B, a crushed sheet of PHerc. 358 that reaches into the judged third.
Same cubes, grid, blending and settings as volume.py; only cubes that touch the sheet are computed. The traced surface says where to look at the finished ink and is never shown to the program.
The reading was made by reader-v3 on that surface, so this is agreement between two programs. Window and pixel mapping as in ameyatanikella/vesuvius-3d-ink (validation/siteb.py, MIT)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import contextlib, hashlib, io, json, time, urllib.request
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
SITE = "https://raw.githubusercontent.com/l-pommeret/PHerc0358-first-letters/30375c2e46e6e355eb1838dfa915671218f57b49/submissions/04_2026-11-13_X5c/"
FILES = {"z.tif": ("PHerc0358_siteB_X5c.tifxyz/z.tif", "b718c6adeb239b397354c57b565a29aca67b3b567cf2a225987020d88dd7764c"), "y.tif": ("PHerc0358_siteB_X5c.tifxyz/y.tif", "12fd13d773e382d722536b1282a0e83f4dcb213d5d7d131b5b27f8a7dade44a0"),
         "x.tif": ("PHerc0358_siteB_X5c.tifxyz/x.tif", "ab093d4b3418ec9da972555c9491677c8f6f64fe92f466285dbbc51749d24437"), "ink.png": ("PHerc0358_siteB_F1_rangees_1_a_4_encre_seule.png", "82cbeafc72705eb776c5f2c25b4f9de7239e08664aec60864e8bcc41be13f232")}
Y, X, H, W = 1960, 1480, 1240, 2800; JUDGED, UM, K = 9829, 9.362, (-2, -1, 0, 1, 2)


def sheet(cache):
    """points of the traced sheet every 4 voxels, its normals, the published ink at them, and where both exist"""
    import tifffile; os.makedirs(cache, exist_ok=True)
    for k, (u, sha) in FILES.items():
        f = f"{cache}/{k}"
        if not os.path.exists(f): urllib.request.urlretrieve(SITE + u, f)
        assert hashlib.sha256(open(f, "rb").read()).hexdigest() == sha, k
    p = np.stack([tifffile.imread(f"{cache}/{c}.tif") for c in "zyx"], -1).astype(np.float32); n = np.cross(*np.gradient(p, axis=(0, 1))); l = np.linalg.norm(n, axis=-1); n /= np.maximum(l, 1e-6)[..., None]; g = (p > 0).all(-1) & (l > 1) & (l < 64)
    b = np.s_[Y // 4:(Y + H) // 4, X // 4:(X + W) // 4]; c = np.asarray(Image.open(f"{cache}/ink.png").convert("RGB"))[Y - 640:Y - 640 + H:4, X - 1120:X - 1120 + W:4]
    return p[b], n[b], 1 - c[..., 0] / 255., g[b] & (np.ptp(c, axis=-1) == 0)


def main():
    import volume as V, leaf; from leaf import torch, F, LIFT, ROOT, P, CACHE, read_crop
    p, n, ref, ok = sheet(CACHE + "/358b"); q = torch.tensor(p[ok][None] + np.array(K)[:, None, None] * n[ok][None]).cuda().float()      # (5, N, 3)
    with contextlib.redirect_stdout(io.StringIO()): net = leaf.load_reader(f"{LIFT}/weights/argus-v3.pth")[0].eval()
    cube, vol = V.Cube(net, leaf.Mark()), V.open_volume(json.load(open(ROOT + "/scrolls.json"))["PHerc0358"]["volume"]); cp = np.array(sorted((c["z"], c["y"], c["x"]) for c in json.load(open(ROOT + "/lift/umbilicus/umb_PHerc0358.json"))["control_points"]), float)
    a = np.unique(np.floor(p[ok] / 128).astype(int), axis=0); S = np.unique((a[:, None] - np.stack(np.meshgrid(*[(0, 1)] * 3, indexing="ij"), -1).reshape(-1, 3)).reshape(-1, 3), axis=0) * 128
    e = torch.arange(P).cuda() - (P - 1) / 2; e = torch.exp(-.5 * (e / (P * .1875)) ** 2); win = (e[:, None, None] * e[:, None] * e).clamp_min(1e-3); num = torch.zeros(q.shape[:2]).cuda(); den = torch.zeros_like(num); t0 = time.time(); done = 0
    with ThreadPoolExecutor(6) as ex:
        for k in range(0, len(S), 12):
            for st, cr in zip(S[k:k + 12], ex.map(lambda s: read_crop(vol, s), S[k:k + 12])):
                if np.count_nonzero(cr) < .05 * cr.size: continue
                d = np.array([0, *(st[1:] + P / 2 - [np.interp(st[0] + P / 2, cp[:, 0], cp[:, i]) for i in (1, 2)])]); ink = cube.one(np.ascontiguousarray(cr), d / np.linalg.norm(d)); w = win * cube.valid; done += 1
                r = (q - torch.tensor(st).cuda() - (P - 1) / 2) / (P / 2); at = lambda f: F.grid_sample(f[None, None], r.flip(-1)[None, None], mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0, 0]; num += at(ink * w); den += at(w)
            print(f"{k + 12} of {len(S)} cubes, {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(sys.argv[1], ink=(num / den.clamp_min(1e-3)).cpu().numpy().astype(np.float16), seen=(den > 1e-3).cpu().numpy(), ref=ref[ok].astype(np.float32), z=p[ok][:, 0], at=np.argwhere(ok).astype(np.int16), cubes=done, seconds=time.time() - t0); report(); print("SITEBDONE", flush=True)


def report():
    from scipy.stats import rankdata
    d = np.load(sys.argv[1]); v, s, ref, z = d["ink"].astype(np.float32).mean(0), d["seen"].all(0), d["ref"], d["z"]; print(int(d["cubes"]), "cubes,", round(float(d["seconds"]) / int(d["cubes"]), 2), "s each")
    for t, m in (("whole window", z > 0), ("below the judged third", z < JUDGED), ("judged third", z >= JUDGED)):
        y = ref[m] > .5; r = rankdata(v[m].astype(np.float64)); auc = (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()); print(f"{t}: {int(m.sum())} points, read {s[m].mean():.0%}, correlation {np.corrcoef(v[m], ref[m])[0, 1]:.3f}, AUC {auc:.3f} (ink: published value above one half, {y.mean():.0%})")


if __name__ == "__main__": report() if "--report" in sys.argv else main()
