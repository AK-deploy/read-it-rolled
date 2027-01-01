"""show.py OUT.png SET I J SIZE tag=ckpt ...: what each reader sees, without the mesh, on a labelled piece of a test scroll.
Crops on a fixed lattice are read alone and blended as in the full run; the traced sheet is used only to look the result up afterwards.
SET is w058, w060 (PHerc1447) or the last digits of a PHerc0841 segment; I J SIZE is a window in cells of the traced grid (SIZE 0: list the best windows)."""
import sys
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geo import *
from quick import normals
import tifffile
from PIL import Image, ImageDraw, ImageFont; Image.MAX_IMAGE_PIXELS = None


def sheet1447(w):
    U = "https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/main/"; f = {n: get(U + f"{w}/{n}", f"{CACHE}/1447/{w}/{n}") for n in ("tifxyz/x.tif", "tifxyz/y.tif", "tifxyz/z.tif", "labels/inklabels.png", "labels/mask.png")}
    g = np.stack([tifffile.imread(f[f"tifxyz/{c}.tif"]).astype(np.float64) for c in "xyz"], -1); g[~(g[..., 2] > 0)] = np.nan; n = normals(g)
    ink, m = (np.asarray(Image.open(f[f"labels/{k}.png"]).convert("L"))[:g.shape[0] * 4, :g.shape[1] * 4] for k in ("inklabels", "mask")); return g[..., ::-1].copy(), n[..., ::-1].copy(), ink, m, 4


def up(a, k): return F.interpolate(torch.tensor(a.copy()).permute(2, 0, 1)[None].float(), scale_factor=k, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)


def main():
    out, name, I, J, N = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6]); specs = [a.split("=", 1) for a in sys.argv[6:]]; g, n, ink, m, k = sheet1447(name); scroll = "PHerc1447"
    if N == 0:
        a = F.avg_pool2d(torch.tensor((ink > 127) & (m > 0)).float()[None, None], 800, 100)[0, 0]; v = F.avg_pool2d(torch.tensor(m > 0).float()[None, None], 800, 100)[0, 0]; s = a * (v > .8)
        for q in s.flatten().argsort(descending=True)[:12].tolist(): print("window", q // s.shape[1] * 25, q % s.shape[1] * 25, "ink", round(float(s.flatten()[q]), 3))
        return
    pts = up(g[I:I + N, J:J + N], k); nn = F.normalize(up(n[I:I + N, J:J + N], k), dim=-1); lab = ink[I * k:(I + N) * k, J * k:(J + N) * k]; msk = m[I * k:(I + N) * k, J * k:(J + N) * k]; H, W = pts.shape[:2]; Q = pts.reshape(-1, 3); ok = torch.isfinite(Q).all(1) & torch.isfinite(nn.reshape(-1, 3)).all(1)
    cp = np.array(sorted((c["z"], c["y"], c["x"]) for c in json.load(open(f"{LIFT}/umbilicus/umb_{scroll}.json"))["control_points"]), float); geo = Geo(); vol = volume(scroll); nets = [(t, load_reader(p)[0].eval()) for t, p in specs]
    sig = P * .1875; lat = torch.unique(torch.cat([((Q[ok] - o) / 128).floor() for o in (0, 128)]), dim=0) * 128; acc = {t: torch.zeros(len(Q)) for t, _ in nets}; ws = torch.zeros(len(Q)); ct = torch.zeros(len(Q)); cw = torch.zeros(len(Q)); cnt = 0; t0 = time.time()
    from concurrent.futures import ThreadPoolExecutor
    todo = []
    for st in lat.int().tolist():
        r = Q - torch.tensor(st) - (P / 2 - .5); w = torch.exp(-.5 * (r ** 2).sum(1) / sig ** 2) * (r.abs() < P / 2 - 1).all(1) * ok
        if (w > .05).sum() > 50: todo.append((st, r, w))
    with ThreadPoolExecutor(3) as ex:
        for (st, r, w), crop in zip(todo, ex.map(lambda a: read_crop(vol, a[0]), todo)):
            if (crop > 0).mean() < .05: continue
            z = st[0] + P / 2; d = np.array([0, st[1] + P / 2 - np.interp(z, cp[:, 0], cp[:, 1]), st[2] + P / 2 - np.interp(z, cp[:, 0], cp[:, 2])]); s = geo.sheets(crop, d / np.linalg.norm(d)); h = (w > 1e-3).nonzero()[:, 0]; pz = r[h].float().cuda(); nz = nn.reshape(-1, 3)[h].cuda()
            x = F.grid_sample(s["x"][None, None], (pz / (P / 2)).flip(-1)[None, None, None], align_corners=False)[0, 0, 0, 0]; ct[h] += x.cpu() * w[h]; cw[h] += w[h]; first = True
            s = narrow(s, torch.cat([pz + e * nz for e in (-2, 0, 2)]))
            for t, net in nets:
                p, o = read_sheets(geo, s, net); val = 0; wt = 0
                for e in (-2, 0, 2): v, ins = at_points(s, [p, o], pz + e * nz); good = ins & (v[1] > .5); val = val + torch.where(good, v[0] / v[1].clamp_min(1e-3), 0.); wt = wt + good.float()
                acc[t][h] += (val / wt.clamp_min(1)).cpu() * w[h] * (wt > 0).cpu()
                if first: ws[h] += w[h] * (wt > 0).cpu(); first = False
            cnt += 1
            if cnt % 10 == 0: print(cnt, "of", len(todo), "crops", round(time.time() - t0), "s", flush=True)
    im = {"CT": (ct / cw.clamp_min(1e-6)).view(H, W).numpy(), **{t: (255 * a / ws.clamp_min(1e-6)).view(H, W).numpy() for t, a in acc.items()}, "label": lab.astype(np.float32), "mask": msk.astype(np.float32)}; np.savez_compressed(out[:-4] + ".npz", **{a: b.clip(0, 255).astype(np.uint8) for a, b in im.items()})
    im["CT"] = (im["CT"] - 60) * 1.9; row = [Image.fromarray(v.clip(0, 255).astype(np.uint8)) for t, v in im.items() if t != "mask"]; S = Image.new("L", (len(row) * (W + 12) - 12, H), 255)
    for i, a in enumerate(row): S.paste(a, (i * (W + 12), 0))
    S.save(out); yy = torch.tensor(lab.copy() > 127).flatten(); mm = (torch.tensor(msk.copy() > 0).flatten() & (ws > 0)); print(H, W, cnt, "crops;", {t: round(auc(im[t].ravel()[(mm & yy).numpy()], im[t].ravel()[(mm & ~yy).numpy()]), 4) for t in acc}, "SHOWDONE", flush=True)


if __name__ == "__main__": main()
