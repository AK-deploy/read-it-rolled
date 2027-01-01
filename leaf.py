"""leaf.py SCROLL Z Y X [--wide 1024] [--deep 192] [--out pages]: leaf through a rolled scroll without tracing it.

Takes a slab of CT around a voxel, WIDE x WIDE along the sheets and DEEP through them, bent the way the papyrus bends. Flattens every
sheet in it at once, reads the ink on every depth, and saves each depth as a flat page with the line it follows through the roll."""
import argparse, contextlib, subprocess
from iron import *
from concurrent.futures import ThreadPoolExecutor
SCROLLS = {k: v["volume"].split("/volumes/")[1][:-2] for k, v in json.load(open(ROOT + "/scrolls.json")).items()}


class Press(Iron):
    share = .5      # half the CT, half the m7 mark: the one setting that did best over flat and crushed scrolls (lab/settings.py)

    def voxels(self, g, p, ok):
        """ink on the surfaces back to the voxels of the cube, and the weight of every voxel (the lift's own last step)"""
        T, S, H = self.tile, len(g["H"]), g["H"]; lo, hi = math.floor(float(H.min())) - 1, math.ceil(float(H.max())) + 2; wi = torch.arange(lo, hi, device=self.dev).float(); Hc = H.permute(1, 2, 0).reshape(-1, S).contiguous(); W = wi[None].expand(T * T, -1).contiguous(); j = torch.searchsorted(Hc, W).clamp(1, S - 1)
        h0, h1 = Hc.gather(1, j - 1), Hc.gather(1, j); t = ((W - h0) / (h1 - h0).clamp_min(1e-3)).clamp(0, 1); ins = ((W >= Hc[:, :1]) & (W <= Hc[:, -1:])).float(); R = []
        for m in (p, ok): m = m.permute(1, 2, 0).reshape(-1, S); R.append((m.gather(1, j - 1) * (1 - t) + m.gather(1, j) * t) * ins)
        R = torch.stack(R).reshape(2, T * T, len(wi)).transpose(1, 2).reshape(1, 2, len(wi), T, T); a = torch.arange(P, device=self.dev) - (P / 2 - .5); Q = torch.stack(torch.meshgrid(a, a, a, indexing="ij"), -1)
        co = torch.stack([Q @ g["u"] / (T / 2), Q @ g["v"] / (T / 2), 2 * (Q @ g["w"] - wi[0] + .5) / len(wi) - 1], -1)[None]; o = F.grid_sample(R, co, mode="bilinear", padding_mode="zeros", align_corners=False)[0]; k = g["x"] > 0; return o[0] * k, o[1] * k


class Slab:
    """a box of the scan, bent the way the papyrus bends: w outwards through the sheets, v down the page, u along the line"""
    def __init__(self, scroll, at, wide, deep, R=None, B=None):
        cp = np.array(sorted((c["z"], c["y"], c["x"]) for c in json.load(open(f"{ROOT}/lift/umbilicus/umb_{scroll}.json"))["control_points"]), float); self.cp = cp; self.at = np.array(at, float); self.n = (deep, wide, wide); self.strip = None
        self.turn(np.array([0, *(self.at[1:] - self.centre(at[0]))])) if R is None else setattr(self, "R", np.array(R, float)); self.B = np.zeros((wide, wide)) if B is None else np.array(B, float)

    def centre(self, z): return np.stack([np.interp(z, self.cp[:, 0], self.cp[:, k]) for k in (1, 2)], -1)

    def turn(self, w): w = w / np.linalg.norm(w); z = np.array([1., 0, 0]); v = z - (z @ w) * w; v /= np.linalg.norm(v); self.R = np.stack([w, v, np.cross(w, v)])        # seen from inside the roll, down the page is up in z: this is how the hand-labelled lines of PHerc. 841 and 1447 read

    @torch.no_grad()
    def bend(self, vol1, dev="cuda", deep=640):
        """looks at the scan at half resolution, turns the box to face the papyrus at the point, and follows that one sheet across it"""
        def take(n):
            e = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * np.array(n) / 2 @ self.R + self.at / 2; lo, hi = np.floor(e.min(0)).astype(int) - 2, np.ceil(e.max(0)).astype(int) + 3; c = np.zeros(hi - lo, np.uint8); sl = [slice(max(l, 0), min(h, m)) for l, h, m in zip(lo, hi, vol1.shape)]; c[tuple(slice(q.start - l, q.stop - l) for q, l in zip(sl, lo))] = vol1[tuple(sl)]
            x = torch.tensor(c, device=dev).float()[None, None]; A = [torch.arange(k, device=dev) + .5 - k / 2 for k in n]; R = torch.tensor(self.R, device=dev).float(); o = []; S = torch.tensor(c.shape, device=dev)
            for w in A[0].split(32): W, V, U = torch.meshgrid(w, A[1], A[2], indexing="ij"); p = W[..., None] * R[0] + V[..., None] * R[1] + U[..., None] * R[2] + torch.tensor(self.at / 2 - lo, device=dev).float(); o.append(F.grid_sample(x, ((2 * p + 1) / S - 1).flip(-1)[None], mode="bilinear", align_corners=False)[0, 0])
            return torch.cat(o)
        for _ in range(2):
            n, conf = directions(take((128, 128, 128)), None); k = slice(8, 24); T = torch.einsum("azyx,bzyx,zyx->ab", *[n[:, k, k, k].double()] * 2, conf[k, k, k].double()).cpu().numpy(); m = np.linalg.eigh(T)[1][:, 2]; m = m if m[0] > 0 else -m; self.turn(m @ self.R)
        N = self.n[1] // 2; c = take((deep // 2, N, N)); s, h = solve(tilt(c, None, (4., 4., 4.), 4.), c.shape); k = int(s.abs().argmin()); B = F.interpolate(h[k][None, None] * 2, size=self.n[1:], mode="bicubic", align_corners=False)[0, 0]; self.B = B.double().cpu().numpy(); self.strip = c[:, N // 2].byte().cpu().numpy(); return self

    def points(self, lo, hi, dev="cuda"):
        """voxel positions (zyx) of the slab's samples lo:hi"""
        w, v, u = (torch.arange(l, h, device=dev) + .5 - n / 2 for l, h, n in zip(lo, hi, self.n)); W, V, U = torch.meshgrid(w, v, u, indexing="ij"); R = torch.tensor(self.R, device=dev).float(); W = W + torch.tensor(self.B[lo[1]:hi[1], lo[2]:hi[2]], device=dev).float(); return W[..., None] * R[0] + V[..., None] * R[1] + U[..., None] * R[2] + torch.tensor(self.at, device=dev).float()

    def place(self, p):
        """the other way: where the voxels p (N,3 zyx) lie in the slab, as (w, v, u) from its middle"""
        from scipy.ndimage import map_coordinates
        q = (p - self.at) @ self.R.T; q[:, 0] -= map_coordinates(self.B, [q[:, k] + self.n[k] / 2 - .5 for k in (1, 2)], order=1, mode="nearest"); return q

    def cubes(self, step=128):
        """corners of one layer of cubes along the slab's middle, `step` voxels apart"""
        D, H, W = self.n; f = lambda n: [int(round(v)) for v in np.linspace(P / 2 - 32, n - P / 2 + 32, max(round((n - P + 64) / step) + 1, 1))] if n > P else [n // 2]; return [tuple(int(round(v)) for v in self.points((D // 2, i, j), (D // 2 + 1, i + 1, j + 1), "cpu")[0, 0, 0].numpy() - P / 2) for i in f(H) for j in f(W)]


def read_slab(vol, slab, mark, press=None, net=None, passes=2, rot=True, log=print):
    """CT, sheet mark and validity in the slab's frame, cubes averaged with a Gaussian window. With a reader, also the ink, every cube read alone."""
    torch.cuda.empty_cache(); z = lambda: torch.zeros(slab.n, dtype=torch.float16, device="cuda"); ct, mk, mw = z(), z(), z(); ink, ws = (z(), z()) if net else (None, None); todo = slab.cubes(); t0 = time.time(); e8 = np.stack(np.meshgrid(*[np.linspace(0, P, 9)] * 3, indexing="ij"), -1).reshape(-1, 3)
    with ThreadPoolExecutor(8) as ex:
        for k, (st, crop) in enumerate(zip(todo, ex.map(lambda o: read_crop(vol, np.array(o)), todo))):
            if (crop > 0).mean() < .05: continue
            q = slab.place(e8 + np.array(st)) + np.array(slab.n) / 2; lo = np.maximum(np.floor(q.min(0)) - 6, 0).astype(int).tolist(); hi = np.minimum(np.ceil(q.max(0)) + 6, slab.n).astype(int).tolist()
            if any(b <= a for a, b in zip(lo, hi)): continue
            x = torch.as_tensor(crop, device="cuda").float(); m = F.interpolate(mark(crop)[None, None], scale_factor=2, mode="trilinear")[0, 0]; f = [x, m]
            if net: d = np.array([0, *(np.array(st[1:]) + P / 2 - slab.centre(st[0] + P / 2))]); g = press.sheets(crop, d / np.linalg.norm(d), mark=m, passes=passes); f += [*press.voxels(g, *read_sheets(press, g, net, rot))]
            e = slab.points(lo, hi) - torch.tensor(st, device="cuda").float() - (P / 2 - .5); win = torch.exp(-.5 * (e / 48) ** 2).prod(-1).clamp_min(1e-3) * (e.abs() < P / 2 - .5).all(-1); s = F.grid_sample(torch.stack(f)[None], (e / (P / 2)).flip(-1)[None], mode="bilinear", align_corners=False)[0]; a = tuple(slice(i, j) for i, j in zip(lo, hi)); ct[a] += s[0] * win; mk[a] += s[1] * win; mw[a] += win
            if net: ink[a] += s[2] * win; ws[a] += s[3] * win
            if k % 10 == 9: log(f"{k + 1} of {len(todo)} cubes, {time.time() - t0:.0f} s")
    ok = mw > 1e-3; mw.clamp_min_(1e-4); ct = ct.div_(mw); return ct, mk.div_(mw), ok & (ct > 0), ink.div_(ws.clamp_min_(1e-4)) if net else None


def solve(f, n, outer=10, cg=60, lam=.05, grid=8, step=4):
    """surfaces that follow the slopes f (3, d, h, w: slope along u, along v, confidence; the slopes already multiplied by it): heights (S, H/8, W/8)"""
    D, H, W = n; gh, gw = H // grid, W // grid; s = torch.arange(-D / 2 + 8, D / 2 - 7, step, device=f.device); h = s[:, None, None].expand(len(s), gh, gw).clone(); ys, xs = ((torch.arange(k, device=f.device) + .5) / k * 2 - 1 for k in (gh, gw)); Y, X = torch.meshgrid(ys, xs, indexing="ij"); mid = 1e-2 * torch.exp(-(X ** 2 + Y ** 2) / .02) + 1e-5
    for it in range(outer):
        q = torch.stack([X.expand_as(h), Y.expand_as(h), h / (D / 2)], -1)[None]; a = F.grid_sample(f[None], q, mode="bilinear", padding_mode="zeros", align_corners=False)[0]; c = a[2] + 1e-3; gu, gv = a[0] / a[2].clamp_min(1e-4), a[1] / a[2].clamp_min(1e-4); wu, wv = .5 * (c[:, :, 1:] + c[:, :, :-1]), .5 * (c[:, 1:] + c[:, :-1]); tu, tv = wu * .5 * (gu[:, :, 1:] + gu[:, :, :-1]) * grid, wv * .5 * (gv[:, 1:] + gv[:, :-1]) * grid

        def A(t):
            du, dv = wu * (t[:, :, 1:] - t[:, :, :-1]), wv * (t[:, 1:] - t[:, :-1]); o = mid * t - F.pad(du, (0, 1)) + F.pad(du, (1, 0)) - F.pad(dv, (0, 0, 0, 1)) + F.pad(dv, (0, 0, 1, 0))
            for d, m in ((1, gh), (2, gw)): k = lam * (t.narrow(d, 2, m - 2) - 2 * t.narrow(d, 1, m - 2) + t.narrow(d, 0, m - 2)); o.narrow(d, 0, m - 2).add_(k); o.narrow(d, 1, m - 2).sub_(k, alpha=2); o.narrow(d, 2, m - 2).add_(k)
            return o
        b = mid * s[:, None, None] - F.pad(tu, (0, 1)) + F.pad(tu, (1, 0)) - F.pad(tv, (0, 0, 0, 1)) + F.pad(tv, (0, 0, 1, 0)); x = h.clone(); r = b - A(x); p = r.clone(); rs = (r * r).sum((1, 2), keepdim=True)
        for _ in range(cg): Ap = A(p); al = rs / (p * Ap).sum((1, 2), keepdim=True).clamp_min(1e-12); x = x + al * p; r = r - al * Ap; rn = (r * r).sum((1, 2), keepdim=True); p = r + rn / rs.clamp_min(1e-12) * p; rs = rn
        h = .3 * h + .7 * x if it < outer - 1 else x
    return s, torch.cummax(h, 0)[0]


def tilt(ct, mark, sig, smooth):
    """slopes from the structure tensor"""
    n, conf = directions(ct.float(), None if mark is None else mark.float(), sig); n = n * torch.where(n[:1] < 0, -1., 1.); nw = n[0].clamp_min(.25); return L.blur(torch.stack([-n[2] / nw * conf, -n[1] / nw * conf, conf])[:, None], smooth / 4)[:, 0]


def slide(cols, cell, reach=8, win=14.):
    """slopes from sliding neighbouring columns against each other until their sheets line up, as in seismic maps. cols (C, D, h, w): mean CT and mark of every column"""
    def gb(x): k = L.gauss1d(win, x.device); r = len(k) // 2; a = x.movedim(0, -1); b = a.reshape(-1, 1, a.shape[-1]); return F.conv1d(F.pad(b, (r, r)), k.view(1, 1, -1)).view(a.shape).movedim(-1, 0)
    def pair(A, B):
        best = []
        for d in range(-reach, reach + 1):
            m = 0
            for a, b in zip(A, B): c = torch.roll(b, -d, 0); c[max(len(c) - d, 0) if d > 0 else 0: None if d > 0 else -d] = 0; m = m + gb(a * c) / (gb(a * a) * gb(c * c)).sqrt().clamp_min(1e-4)
            best.append(m / len(A))
        m = torch.stack(best); v, i = m.max(0); j = i.clamp(1, 2 * reach - 1); l, c, r = (m.gather(0, (j + e)[None])[0] for e in (-1, 0, 1)); d = j - reach + (.5 * (l - r) / (l - 2 * c + r).clamp_max(-1e-6)).clamp(-.5, .5); return d.float(), (v.clamp_min(0) ** 2) * ((i > 0) & (i < 2 * reach))
    cols = [x - gb(x) / gb(torch.ones_like(x)) for x in cols]; out = []
    for ax in (2, 1):
        n = cols[0].shape[ax]; d, c = pair([x.narrow(ax, 0, n - 1) for x in cols], [x.narrow(ax, 1, n - 1) for x in cols]); pad = (1, 0) if ax == 2 else (0, 0, 1, 0); pad2 = (0, 1) if ax == 2 else (0, 0, 0, 1); dc = d * c / cell; out.append((F.pad(dc, pad) + F.pad(dc, pad2), F.pad(c, pad) + F.pad(c, pad2)))
    c = .5 * (out[0][1] + out[1][1]); return torch.stack([out[0][0] / out[0][1].clamp_min(1e-4) * c, out[1][0] / out[1][1].clamp_min(1e-4) * c, c])


def sample(v, h, pool=1):
    """v (D,H,W) at the heights h (N, H/8, W/8), sheet by sheet; pool > 1 averages squares of the page"""
    D, H, W = v.shape; o = []
    for a in h.split(12):
        p = F.interpolate(a[None], size=(H, W), mode="bilinear", align_corners=False)[0] + D / 2 - .5; i = p.floor().long(); f = p - i; ok = (p >= 0) & (p <= D - 1); i = i.clamp(0, D - 2); r = (torch.gather(v, 0, i).float() * (1 - f) + torch.gather(v, 0, i + 1).float() * f) * ok; o.append(F.avg_pool2d(r[None], pool)[0] if pool > 1 else r.to(v.dtype) if len(h) > 12 else r)
    return torch.cat(o)


def flatten(ct, mark, slides=4, log=None):
    """heights (D, H/8, W/8) of the D flat depths of a slab: two rounds of local tilt, then rounds of sliding neighbouring columns"""
    n = ct.shape; D = n[0]; t = torch.arange(D, device=ct.device) + .5 - D / 2; full = lambda s, h: at_depth(s, h, t); h = full(*solve(tilt(ct, mark, (4., 4., 4.), 4.), n))
    def more(f): d = full(*solve(f, n)); p = (d + D / 2 - .5).clamp(0, D - 1.001); i = p.floor().long(); r = p - i; return torch.gather(h, 0, i) * (1 - r) + torch.gather(h, 0, i + 1) * r + (d + D / 2 - .5 - p)
    if log: log(0, h)
    h = more(tilt(sample(ct, h), sample(mark, h), (3., 12., 12.), 2.))
    if log: log(1, h)
    for k in range(slides):
        cell = 32 if k < slides // 2 else 16; cols = torch.stack([sample(ct, h, cell) / 40, sample(mark, h, cell) * 4]); h = more(slide(cols, cell))
        if log: log(k + 2, h)
    return h


def at_depth(s, h, t):
    f = (t - s[0]) / (s[1] - s[0]); j = f.floor().clamp(0, len(s) - 2).long(); r = (f - j).clamp(0, 1)[:, None, None]; return h[j] * (1 - r) + h[j + 1] * r + ((t - s[0]).clamp_max(0) + (t - s[-1]).clamp_min(0))[:, None, None]


def read_flat(press, net, ct, seen, h, rows, rot=True, step=128, half=8):
    """ink on the flat depths `rows`: the reader gets the layers around each page, in overlapping 256 x 256 tiles (M, H, W)"""
    T, (D, H, W) = press.tile, ct.shape; w1 = torch.exp(-.5 * ((torch.arange(T, device=ct.device) + .5 - T / 2) / (T / 5)) ** 2); win = w1[:, None] * w1; out = []; sg = -1 if press.flip_w else 1; corners = lambda n: sorted({*range(0, n - T + 1, step), n - T})
    for d in rows:
        hh = h[d]; gv, gu = torch.gradient(hh, spacing=8.); nl = torch.sqrt(1 + gu ** 2 + gv ** 2); stack = torch.stack([hh + sg * (k - half) * nl for k in range(2 * half + 1)]); lay = sample(ct, stack).float(); ok = (sample(seen, stack) > .5) & (lay > 0); a, b = torch.zeros(H, W, device=ct.device), torch.full((H, W), 1e-6, device=ct.device); at = [(i, j) for i in corners(H) for j in corners(W) if ok[:, i:i + T, j:j + T].float().mean() > .05]
        for q in range(0, len(at), 12):
            B = at[q:q + 12]; l, m = (torch.stack([v[:, i:i + T, j:j + T] for i, j in B]) for v in (lay, ok)); inp = L.fast_mad(l, m)[:, None]
            with torch.autocast("cuda", dtype=torch.float16):
                p = torch.sigmoid(logits(net, inp).float())
                if rot: p = .5 * (p + torch.flip(torch.sigmoid(logits(net, torch.flip(inp, (3, 4))).float()), (1, 2)))
            for (i, j), x in zip(B, p): a[i:i + T, j:j + T] += x * win; b[i:i + T, j:j + T] += win
        out.append((a / b * (ok.float().mean(0) > .5) * 255).byte().cpu().numpy())
    return np.stack(out)


def pages(out, scroll, slab, ct, mk, seen, ink=None, reader=None, every=3, slides=4, rot=True):
    with torch.no_grad():
        h = flatten(ct * seen, mk, slides); torch.cuda.empty_cache(); D, W = ct.shape[0], ct.shape[2]; t = torch.arange(6, D - 6, every); C, K, N, V = [], [], [], []; sn = seen.half()
        for d in t.tolist():
            hh = h[d:d + 1]; ok = sample(sn, hh)[0] > .5; C.append((sum(sample(ct, hh + e)[0] for e in (-1, 0, 1)) / 3 * ok).byte().cpu().numpy()); K.append(ok.cpu().numpy()); N.append(hh[0, h.shape[1] // 2].cpu().numpy())
            if ink is not None: V.append(((sum(sample(ink, hh + e)[0] for e in range(-2, 3)) / 5 * ok) * 255).byte().cpu().numpy())
        I = np.stack(V) if V else read_flat(*reader, ct, sn, h, t.tolist(), rot)
    c = ct.shape[1] // 2; np.savez_compressed(f"{out}/pages.npz", ink=I, ct=np.stack(C), ok=np.stack(K), lines=np.stack(N) + slab.B[c, 4::8], depth=(t + .5 - D / 2).numpy(), slice=slab.strip if slab.strip is not None else ct[:, c].byte().cpu().numpy(), at=slab.at.astype(int), R=slab.R, B=slab.B.astype(np.float32), heights=h[t].cpu().numpy(), scroll=scroll); return len(I)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("scroll", choices=sorted(SCROLLS)); [ap.add_argument(k, type=int) for k in "zyx"]; ap.add_argument("--wide", type=int, default=1024); ap.add_argument("--deep", type=int, default=192); ap.add_argument("--out", default="pages"); ap.add_argument("--quick", action="store_true", help="read the ink on the finished pages and not in single cubes: faster, and less exact"); ap.add_argument("--keep", action="store_true", help="also save the slab before flattening"); a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    VOL.update(SCROLLS); vol = volume(a.scroll); w = f"{LIFT}/weights/argus-v3.pth"
    if not os.path.exists(w): subprocess.run([sys.executable, f"{LIFT}/fetch_reader.py", w], check=True)
    with contextlib.redirect_stdout(io.StringIO()): net = load_reader(w)[0].eval()       # it prints its whole configuration
    press, mark = Press(), Mark(); slab = Slab(a.scroll, (a.z, a.y, a.x), a.wide, a.deep).bend(volume(a.scroll, 1)); ct, mk, seen, ink = read_slab(vol, slab, mark, press, None if a.quick else net, log=lambda m: print(m, flush=True)); t1 = time.time(); torch.cuda.empty_cache()
    if a.keep: np.savez(f"{a.out}/slab.npz", ct=ct.byte().cpu().numpy(), mark=(mk * 255).byte().cpu().numpy(), seen=seen.cpu().numpy(), R=slab.R, B=slab.B, strip=slab.strip, **({"ink": (ink * 255).byte().cpu().numpy()} if ink is not None else {}))
    n = pages(a.out, a.scroll, slab, ct, mk, seen, ink, (press, net))
    print(f"LEAFDONE {n} pages; scan {t1 - t0:.0f} s, flatten and read {time.time() - t1:.0f} s, peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__": main()
