"""pairs.py OUT_DIR N_CROPS [SEED]: training pairs, without any hand labelling.
Input : the 17 CT layers on a surface that the program itself guessed inside one crop (crooked, off the sheet, tilted).
Target: what three public readers (argus-v3, reader-v3, reader-v4) agree on at that spot on the properly traced sheet, from the open data,
        faded to zero as the guessed surface leaves the sheet, so that the student also learns to keep ink on its own sheet.
Only scrolls outside the tests are used, and nothing from the reserved third of a judged scroll (PHerc0800: z < 16198)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geo import *
from s3ls import ls
import tifffile
from concurrent.futures import ThreadPoolExecutor
TRAIN = {"PHerc0814": 1e9, "PHerc0009B": 1e9, "PHerc0343P": 1e9, "PHerc0800": 16198}; TAGS = ("argus-v3", "reader-v3", "reader-v4"); SEG = CACHE + "/seg"


def segment(scroll, seg):
    vid = VOL[scroll].split("-")[0]; keys = [k for k, _ in ls(f"{scroll}/segments/{seg}/ink-detection/")[0]]; maps = []
    for t in TAGS:
        k = [q for q in keys if t in q and vid in q and q.endswith(".tif")]
        if len(k) != 1: return None
        maps.append(get(k[0], f"{SEG}/{seg}/{t}.tif"))
    md = [p for p in ls(f"{scroll}/segments/{seg}/mesh/")[1] if f"-on-{vid}-" in p and "-t2" not in p]
    if len(md) != 1: return None
    g = np.stack([tifffile.imread(get(md[0] + f"{c}.tif", f"{SEG}/{seg}/{c}.tif")).astype(np.float32) for c in "zyx"], -1); g[~(g[..., 0] > 0)] = np.nan
    d = float(np.nanmedian(np.linalg.norm(np.diff(g[::3], axis=1), axis=-1)))
    if d < 3: q = int(round(6 / max(d, .5))); g = g[::q, ::q]; d *= q                                       # very fine meshes: one vertex in q is enough
    im = []
    for m in maps: a = np.squeeze(tifffile.imread(m)); np.save(m[:-4] + ".npy", a if a.dtype == np.uint8 else (a / max(a.max(), 1) * 255).astype(np.uint8)); del a; im.append(np.load(m[:-4] + ".npy", mmap_mode="r"))
    H, W = g.shape[:2]; sm = lambda a: F.interpolate(torch.tensor(np.array(a[::4, ::4]))[None, None].float(), size=(H, W), mode="area" if a.shape[0] > 4 * H else "bilinear")[0, 0].numpy() / 255
    return dict(scroll=scroll, seg=seg, xyz=g, t=im, f=int(np.clip(math.ceil(d / 1.4), 1, 24)), d=d, ink=np.mean([sm(a) for a in im], 0))


def patch(S, i, j, r):
    """fine points (about 1.4 voxels apart) and teacher values of the mesh around vertex (i, j)"""
    H, W = S["xyz"].shape[:2]; k = S["f"]; i0, i1, j0, j1 = max(i - r, 0), min(i + r, H), max(j - r, 0), min(j + r, W); g = torch.tensor(S["xyz"][i0:i1, j0:j1]).permute(2, 0, 1)[None]
    f = F.interpolate(torch.nan_to_num(g, nan=-1e6), scale_factor=k, mode="bilinear", align_corners=False)[0].permute(1, 2, 0); t = []     # a map spans the same page as the mesh
    for a in S["t"]:
        sy, sx = a.shape[0] / H, a.shape[1] / W; c = np.array(a[int(i0 * sy):max(int(i1 * sy), int(i0 * sy) + 1), int(j0 * sx):max(int(j1 * sx), int(j0 * sx) + 1)])
        t.append(F.interpolate(torch.tensor(c)[None, None].float() / 255, size=f.shape[:2], mode="bilinear", align_corners=False)[0, 0])
    return f, torch.stack(t)


def raster(geo, g, f, t, st):
    """height of the traced sheet and the teacher above every pixel of the crop's (v,u) frame"""
    T = geo.tile; q = f.to(geo.dev).reshape(-1, 3) - torch.tensor(st, device=geo.dev).float() - (P / 2 - 0.5); t = t.to(geo.dev).reshape(len(t), -1); k = (q.abs() < P / 2).all(1); q, t = q[k], t[:, k]
    if len(q) < 2000: return None
    a, b, c = q @ g["u"] + T / 2 - 0.5, q @ g["v"] + T / 2 - 0.5, q @ g["w"]; i, j = b.round().long(), a.round().long(); k = (i >= 0) & (i < T) & (j >= 0) & (j < T); idx = (i * T + j)[k]; c, t = c[k], t[:, k]
    add = lambda v: torch.zeros(T * T, device=geo.dev).index_add_(0, idx, v).view(1, 1, T, T); bl = lambda m: F.avg_pool2d(m, 5, 1, 2)
    n = bl(add(torch.ones_like(c))); m = bl(add(c)) / n.clamp_min(1e-6); sd = (bl(add(c * c)) / n.clamp_min(1e-6) - m * m).clamp_min(0).sqrt(); return m[0, 0], torch.stack([(bl(add(v)) / n.clamp_min(1e-6))[0, 0] for v in t]), ((n > 0) & (sd < 3))[0, 0]


def main():
    out, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0; os.makedirs(out, exist_ok=True); rng = np.random.default_rng(seed); geo = Geo(); argus = load_reader(f"{LIFT}/weights/argus-v3.pth")[0].eval()
    names = [(s, p.split("/")[-2]) for s in TRAIN for p in ls(f"{s}/segments/")[1]]
    def seg_(a):
        try: return segment(*a)
        except Exception as e: print("skip", a, type(e).__name__, str(e)[:80], flush=True)
    with ThreadPoolExecutor(4) as ex: S = [s for s in ex.map(seg_, names) if s is not None]
    print(len(S), "segments", "GB", round(sum(s["xyz"].nbytes + sum(a.nbytes for a in s["t"]) for s in S) / 1e9, 2), "factor", sorted({s["f"] for s in S}), {k: sum(s["scroll"] == k for s in S) for k in TRAIN}, flush=True); vols = {s: volume(s) for s in TRAIN}
    for s in S:
        s["r"] = int(math.ceil(150 / s["d"])) + 1; s["ok"] = np.isfinite(s["xyz"]).all(-1) & (s["xyz"][..., 0] < TRAIN[s["scroll"]] - 200)
    S = [s for s in S if s["ok"].sum() > 200]

    def draw(s, inked):
        m = s["ok"] & (s["ink"] > np.quantile(s["ink"][s["ok"]], 0.8)) if inked else s["ok"]; i, j = rng.choice(np.argwhere(m)); c = s["xyz"][i, j]; st = np.round(c + rng.uniform(-50, 50, 3) - P / 2).astype(int)
        if st[0] + P > TRAIN[s["scroll"]]: st[0] = int(TRAIN[s["scroll"]]) - P
        f, t = patch(s, i, j, s["r"]); a, b = f[:, f.shape[1] // 2], f[f.shape[0] // 2]; n = np.cross(np.nan_to_num((b[-1] - b[0]).numpy()), np.nan_to_num((a[-1] - a[0]).numpy())); return s, st, f, t, n

    def fetch(a): return a, read_crop(vols[a[0]["scroll"]], a[1])
    # which way each traced sheet faces: the direction in which argus-v3, run on our own surfaces, agrees with its published map
    with ThreadPoolExecutor(6) as ex:
        for s in S: s["vote"] = []
        for q, ((s, st, f, t, n), crop) in enumerate(ex.map(fetch, [draw(s, True) for s in S for _ in range(2)])):
            if q % 10 == 0: print("direction check", q, "of", 2 * len(S), flush=True)
            if not np.linalg.norm(n) > 0 or (crop > 0).mean() < .5: continue
            n = n / np.linalg.norm(n); r = []
            for sg in (1, -1):
                g = geo.sheets(crop, n * sg); R = raster(geo, g, f, t, st)
                if R is None: break
                h, tt, m = R; d = g["H"] - h[None]; b = int(((d.abs() < 3) & m[None]).float().mean((1, 2)).argmax()); b = min(max(b, 1), len(d) - 2); g["H"] = g["H"][b - 1:b + 2]; d = d[b - 1:b + 2]     # only the surfaces at the traced sheet
                p, ok = read_sheets(geo, g, argus, rot=False); k = d.abs().argmin(0, keepdim=True); m = m & (d.gather(0, k)[0].abs() < 3) & (ok.gather(0, k)[0] > .5)
                if m.sum() < 5000: break
                r.append(float(torch.corrcoef(torch.stack([p.gather(0, k)[0][m], tt[0][m]]))[0, 1]))
            if len(r) == 2: s["vote"].append(r)
    good = []
    for s in S:
        if not s["vote"]: continue
        v = np.mean(s["vote"], 0); s["sg"] = 1 if v[0] > v[1] else -1; print(s["scroll"], s["seg"][:24], "agreement", np.round(v, 2), flush=True)
        if max(v) > 0.45 and max(v) - min(v) > 0.15: good.append(s)
    print(len(good), "segments kept", flush=True); byS = {k: [s for s in good if s["scroll"] == k] for k in TRAIN}; byS = {k: v for k, v in byS.items() if v}; ks = sorted(byS); X, D, Y, K, rows = [], [], [], [], []; t0 = time.time(); part = 0
    def ahead(ex, fn, gen, n=12):
        from collections import deque
        q = deque()
        for a in gen:
            q.append(ex.submit(fn, a))
            if len(q) >= n: yield q.popleft().result()
        while q: yield q.popleft().result()
    todo = (draw(byS[ks[i % len(ks)]][rng.integers(len(byS[ks[i % len(ks)]]))], rng.random() < 0.75) for i in range(N))
    def flush():
        nonlocal part, X, D, Y, K
        if X: np.savez(f"{out}/part{part:03d}.npz", x=np.stack(X), d=np.stack(D), y=np.stack(Y), k=np.stack(K)); part += 1; X, D, Y, K = [], [], [], []
    with ThreadPoolExecutor(6) as ex:
        for q, ((s, st, f, t, n), crop) in enumerate(ahead(ex, fetch, todo)):
            if (crop > 0).mean() < .4 or not np.linalg.norm(n) > 0: continue
            g = geo.sheets(crop, n / np.linalg.norm(n) * s["sg"]); R = raster(geo, g, f, t, st)
            if R is None: continue
            h, tt, m = R; d = g["H"] - h[None]; near = ((d.abs() < 9) & m[None]).float().mean((1, 2)); best = int(((d.abs() < 2.5) & m[None]).float().mean((1, 2)).argmax())
            if near[best] < .15: continue
            o = [i for i in range(best - 3, best + 4) if 0 <= i < len(d) and i != best and near[i] > .1]; pick = [best] + list(rng.permutation(o)[:2])
            lay, ok = geo.layers_on(g, torch.tensor(pick, device=geo.dev))
            for b, i in enumerate(pick):
                X.append(torch.where(ok[b], lay[b].clamp(1, 255), 0).round().byte().cpu().numpy()); D.append((torch.where(m, d[i], 99.).clamp(-99, 99)).half().cpu().numpy()); Y.append((tt * 255).round().byte().cpu().numpy()); K.append(ks.index(s["scroll"]))
            rows.append([s["scroll"], s["seg"], *map(int, st)])
            if len(X) >= 120: flush()
            if q % 50 == 0: print(q, "of", N, round(time.time() - t0), "s", flush=True)
    flush(); json.dump(rows, open(f"{out}/regions.json", "w")); print("PAIRSDONE", len(rows), flush=True)


if __name__ == "__main__": main()
