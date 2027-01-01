"""leaf.py SCROLL Z Y X [--wide 1024] [--deep 256] [--out pages]: leaf through a rolled scroll without tracing it.

Takes a slab of CT around a voxel, WIDE x WIDE along the sheets and DEEP through them. The ink in it is read cube by cube (every cube on
its own). Then the whole slab is flattened and every depth is saved as a flat page, with the line it follows through the rolled slice."""
import argparse, contextlib, subprocess
from iron import *
from concurrent.futures import ThreadPoolExecutor
SCROLLS = {k: v["volume"].split("/volumes/")[1][:-2] for k, v in json.load(open(ROOT + "/scrolls.json")).items()}


class Press(Iron):
    def voxels(self, g, p, ok):
        """ink on the surfaces back to the voxels of the cube, and the weight of every voxel (the lift's own last step)"""
        T, S, H = self.tile, len(g["H"]), g["H"]; lo, hi = math.floor(float(H.min())) - 1, math.ceil(float(H.max())) + 2; wi = torch.arange(lo, hi, device=self.dev).float(); Hc = H.permute(1, 2, 0).reshape(-1, S).contiguous(); W = wi[None].expand(T * T, -1).contiguous(); j = torch.searchsorted(Hc, W).clamp(1, S - 1)
        h0, h1 = Hc.gather(1, j - 1), Hc.gather(1, j); t = ((W - h0) / (h1 - h0).clamp_min(1e-3)).clamp(0, 1); ins = ((W >= Hc[:, :1]) & (W <= Hc[:, -1:])).float(); R = []
        for m in (p, ok): m = m.permute(1, 2, 0).reshape(-1, S); R.append((m.gather(1, j - 1) * (1 - t) + m.gather(1, j) * t) * ins)
        R = torch.stack(R).reshape(2, T * T, len(wi)).transpose(1, 2).reshape(1, 2, len(wi), T, T); a = torch.arange(P, device=self.dev) - (P / 2 - .5); Q = torch.stack(torch.meshgrid(a, a, a, indexing="ij"), -1)
        co = torch.stack([Q @ g["u"] / (T / 2), Q @ g["v"] / (T / 2), 2 * (Q @ g["w"] - wi[0] + .5) / len(wi) - 1], -1)[None]; o = F.grid_sample(R, co, mode="bilinear", padding_mode="zeros", align_corners=False)[0]; k = g["x"] > 0; return o[0] * k, o[1] * k


class Slab:
    """a box of the scan turned so that its thin side runs across the sheets: axes w (through the sheets, outwards), v (down the page), u (along the line)"""
    def __init__(self, at, out, wide, deep):
        self.at = np.array(at, float); w = np.array([0, *out]) / np.linalg.norm(out); v = np.array([-1., 0, 0]); u = -np.cross(w, -v); self.R = np.stack([w, v, u / np.linalg.norm(u)]); self.n = (deep, wide, wide)

    def points(self, lo, hi, dev="cuda"):
        """voxel positions (zyx) of the slab's samples lo:hi"""
        a = [torch.arange(l, h, device=dev) + .5 - n / 2 for l, h, n in zip(lo, hi, self.n)]; A, B, C = torch.meshgrid(*a, indexing="ij"); R = torch.tensor(self.R, device=dev).float(); return A[..., None] * R[0] + B[..., None] * R[1] + C[..., None] * R[2] + torch.tensor(self.at, device=dev).float()

    def cubes(self, step=128):
        """corners of the cubes, every `step` voxels of the scan, that the slab passes through well inside"""
        c = self.points((0, 0, 0), self.n, "cpu")[::16, ::16, ::16].reshape(-1, 3).numpy(); k = np.unique(np.floor(c / step).astype(int), axis=0); S = {tuple(q - np.array(o)) for q in k for o in np.ndindex(2, 2, 2)}; S = sorted(S); n = [((c >= np.array(s) * step + 32) & (c < np.array(s) * step + P - 32)).all(1).sum() for s in S]; return [tuple(int(v) * step for v in s) for s, m in zip(S, n) if m > .04 * (P / 16) ** 3]


def read_slab(vol, slab, centre, press, net, mark, passes, rot, log=print):
    """CT, ink, sheet mark and validity in the slab's frame; cubes are read alone and averaged with a Gaussian window"""
    D, H, W = slab.n; z = lambda t=torch.float16: torch.zeros(slab.n, dtype=t, device="cuda"); ink, ws, mk, ct = z(torch.float32), z(torch.float32), z(torch.float32), z(torch.float32); mw = z(torch.float32); todo = slab.cubes(); t0 = time.time(); n = 0
    R = torch.tensor(slab.R).float().cuda(); at = torch.tensor(slab.at).float().cuda(); half = torch.tensor(slab.n).float().cuda() / 2
    with ThreadPoolExecutor(6) as ex:
        for k, (st, crop) in enumerate(zip(todo, ex.map(lambda o: read_crop(vol, np.array(o)), todo))):
            if (crop > 0).mean() < .05: continue
            d = np.array([0, *(np.array(st[1:]) + P / 2 - centre(st[0] + P / 2))]); m = F.interpolate(mark(crop)[None, None], scale_factor=2, mode="trilinear")[0, 0]; g = press.sheets(crop, d / np.linalg.norm(d), mark=m, passes=passes); p, ok = read_sheets(press, g, net, rot); v, w = press.voxels(g, p, ok); n += 1
            o = torch.tensor([[a, b, c] for a in (0, P) for b in (0, P) for c in (0, P)], device="cuda").float() + torch.tensor(st, device="cuda").float(); q = (o - at) @ R.T + half; lo = q.amin(0).floor().clamp_min(0).int().tolist(); hi = [min(int(b) + 1, c) for b, c in zip(q.amax(0).ceil().tolist(), slab.n)]      # the part of the slab this cube can touch
            if any(b <= a for a, b in zip(lo, hi)): continue
            e = slab.points(lo, hi) - torch.tensor(st, device="cuda").float() - (P / 2 - .5); ins = (e.abs() < P / 2 - .5).all(-1); win = torch.exp(-.5 * (e / 48) ** 2).prod(-1).clamp_min(1e-3) * ins; s = F.grid_sample(torch.stack([v, w, m, g["x"]])[None], (e / (P / 2)).flip(-1)[None], mode="bilinear", align_corners=False)[0]; a = tuple(slice(i, j) for i, j in zip(lo, hi))
            ink[a] += s[0] * win; ws[a] += s[1] * win; mk[a] += s[2] * win; ct[a] += s[3] * win; mw[a] += win
            if n % 10 == 0: log(f"{k + 1} of {len(todo)} cubes, {time.time() - t0:.0f} s")
    log(f"{n} cubes, {time.time() - t0:.0f} s"); mw.clamp_min_(1e-4); ok = ws > 1e-3; return ct.div_(mw).half(), ink.div_(ws.clamp_min_(1e-4)).half(), mk.div_(mw).half(), ok


def flatten(ct, mark, grid=8, step=4, outer=10, cg=40, lam=.05):
    """heights (S, H, W) above the slab's middle plane of surfaces that follow the sheets; the same least squares as in one cube, for a wide slab, done twice"""
    def slopes(c, m, sig, smooth):
        n, conf = directions(c.float(), m.float(), sig); n = n * torch.where(n[:1] < 0, -1., 1.); nw = n[0].clamp_min(.25); f = torch.stack([-n[2] / nw * conf, -n[1] / nw * conf, conf])
        return L.blur(f[:, None], smooth / 4)[:, 0]
    def solve(f, n):
        D, H, W = n; gh, gw = H // grid, W // grid; s = torch.arange(-D / 2 + 8, D / 2 - 7, step, device=f.device); h = s[:, None, None].expand(len(s), gh, gw).clone(); ys, xs = ((torch.arange(k, device=f.device) + .5) / k * 2 - 1 for k in (gh, gw)); Y, X = torch.meshgrid(ys, xs, indexing="ij"); anc = 1e-3
        for it in range(outer):
            q = torch.stack([X.expand_as(h), Y.expand_as(h), h / (D / 2)], -1)[None]; a = F.grid_sample(f[None], q, mode="bilinear", padding_mode="zeros", align_corners=False)[0]; c = a[2] + 1e-3; gu, gv = a[0] / a[2].clamp_min(1e-4), a[1] / a[2].clamp_min(1e-4); wu, wv = .5 * (c[:, :, 1:] + c[:, :, :-1]), .5 * (c[:, 1:] + c[:, :-1]); tu, tv = wu * .5 * (gu[:, :, 1:] + gu[:, :, :-1]) * grid, wv * .5 * (gv[:, 1:] + gv[:, :-1]) * grid
            def A(t):
                du, dv = wu * (t[:, :, 1:] - t[:, :, :-1]), wv * (t[:, 1:] - t[:, :-1]); o = anc * t - F.pad(du, (0, 1)) + F.pad(du, (1, 0)) - F.pad(dv, (0, 0, 0, 1)) + F.pad(dv, (0, 0, 1, 0))
                for d, m in ((1, gh), (2, gw)):
                    k = lam * (t.narrow(d, 2, m - 2) - 2 * t.narrow(d, 1, m - 2) + t.narrow(d, 0, m - 2)); o.narrow(d, 0, m - 2).add_(k); o.narrow(d, 1, m - 2).sub_(k, alpha=2); o.narrow(d, 2, m - 2).add_(k)
                return o
            b = anc * s[:, None, None] - F.pad(tu, (0, 1)) + F.pad(tu, (1, 0)) - F.pad(tv, (0, 0, 0, 1)) + F.pad(tv, (0, 0, 1, 0)); x = h.clone(); r = b - A(x); p = r.clone(); rs = (r * r).sum((1, 2), keepdim=True)
            for _ in range(cg): Ap = A(p); al = rs / (p * Ap).sum((1, 2), keepdim=True).clamp_min(1e-12); x = x + al * p; r = r - al * Ap; rn = (r * r).sum((1, 2), keepdim=True); p = r + rn / rs.clamp_min(1e-12) * p; rs = rn
            h = .3 * h + .7 * x if it < outer - 1 else x
        return s, F.interpolate(torch.cummax(h, 0)[0][None], size=(H, W), mode="bilinear", align_corners=False)[0]
    n = ct.shape; s, h = solve(slopes(ct, mark, (4., 4., 4.), 4.), n); t = torch.arange(n[0], device=ct.device) + .5 - n[0] / 2; h1 = at_depth(s, h, t); c2, m2 = press_flat(ct, h1), press_flat(mark, h1); s2, d = solve(slopes(c2, m2, (3., 12., 12.), 2.), n); return s2, torch.stack([torch.gather(h1, 0, i[None])[0] * (1 - f) + torch.gather(h1, 0, (i + 1)[None])[0] * f for k in d for p in [(k + n[0] / 2 - .5).clamp(0, n[0] - 1.001)] for i in [p.floor().long()] for f in [p - i]])


def at_depth(s, h, t):
    f = (t - s[0]) / (s[1] - s[0]); j = f.floor().clamp(0, len(s) - 2).long(); r = (f - j).clamp(0, 1)[:, None, None]; return h[j] * (1 - r) + h[j + 1] * r + ((t - s[0]).clamp_max(0) + (t - s[-1]).clamp_min(0))[:, None, None]


def press_flat(v, h):
    """v (D,H,W) sampled at the heights h (N,H,W)"""
    def part(h): D = v.shape[0]; p = h + D / 2 - .5; i = p.floor().long(); f = p - i; ok = (p >= 0) & (p <= D - 1); i = i.clamp(0, D - 2); return (torch.gather(v, 0, i).float() * (1 - f) + torch.gather(v, 0, i + 1).float() * f) * ok
    return part(h) if len(h) <= 16 else torch.cat([part(a).to(v.dtype) for a in h.split(16)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("scroll"); [ap.add_argument(k, type=int) for k in "zyx"]; ap.add_argument("--wide", type=int, default=1024); ap.add_argument("--deep", type=int, default=256); ap.add_argument("--out", default="pages"); ap.add_argument("--passes", type=int, default=2); ap.add_argument("--careful", action="store_true", help="read every sheet also upside down"); a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    VOL.update(SCROLLS); vol = volume(a.scroll); cp = np.array(sorted((c["z"], c["y"], c["x"]) for c in json.load(open(f"{ROOT}/lift/umbilicus/umb_{a.scroll}.json"))["control_points"]), float); centre = lambda z: np.array([np.interp(z, cp[:, 0], cp[:, 1]), np.interp(z, cp[:, 0], cp[:, 2])]); w = f"{LIFT}/weights/argus-v3.pth"
    if not os.path.exists(w): subprocess.run([sys.executable, f"{LIFT}/fetch_reader.py", w], check=True)
    with contextlib.redirect_stdout(io.StringIO()): net = load_reader(w)[0].eval()       # it prints its whole configuration
    press, mark = Press(), Mark(); slab = Slab((a.z, a.y, a.x), np.array([a.y, a.x]) - centre(a.z), a.wide, a.deep); ct, ink, mk, seen = read_slab(vol, slab, centre, press, net, mark, a.passes, a.careful, lambda m: print(m, flush=True)); t1 = time.time(); torch.cuda.empty_cache()
    with torch.no_grad():
        np.savez_compressed(f"{a.out}/slab.npz", ct=ct.byte().cpu().numpy(), ink=(ink * 255).byte().cpu().numpy(), mark=(mk * 255).byte().cpu().numpy(), seen=np.packbits(seen.cpu().numpy())); s, h = flatten(ct * seen, mk); t = torch.arange(float(s[0]), float(s[-1]), 3, device="cuda"); I, C, K, N = [], [], [], []; seen = seen.float()
        for d in t: hh = at_depth(s, h, d[None]); ok = press_flat(seen, hh)[0] > .5; I.append(((sum(press_flat(ink, hh + e)[0] for e in range(-2, 3)) / 5 * ok) * 255).byte().cpu().numpy()); C.append((sum(press_flat(ct, hh + e)[0] for e in (-1, 0, 1)) / 3 * ok).byte().cpu().numpy()); K.append(ok.cpu().numpy()); N.append(hh[0, a.wide // 2, ::8].cpu().numpy())
    c = a.wide // 2; np.savez_compressed(f"{a.out}/pages.npz", ink=np.stack(I), ct=np.stack(C), ok=np.stack(K), lines=np.stack(N), depth=t.cpu().numpy(), slice=ct[:, c].byte().cpu().numpy(), slice_ink=(ink[:, c] * 255).byte().cpu().numpy(), at=[a.z, a.y, a.x], R=slab.R, heights=torch.stack([at_depth(s, h, d[None])[0, 4::8, 4::8] for d in t]).cpu().numpy().astype(np.float32), scroll=a.scroll)
    print(f"LEAFDONE {len(I)} pages; ink {t1 - t0:.0f} s, pages {time.time() - t1:.0f} s, peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__": main()
