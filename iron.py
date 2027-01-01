"""Iron twice: surfaces that stay on their sheet in crushed papyrus, from one cube of CT.

Pass 1 is the known way: a small round window gives every spot a direction, and a stack of surfaces is bent to follow it. In crushed
papyrus that window mixes neighbouring sheets, and the surfaces slip from one sheet to the next.
Pass 2 looks at the cube again after it was flattened with the surfaces of pass 1. Sheets now run almost level, so the window can be wide
along the sheet and thin across it. What tilt is left is measured there, and the surfaces are corrected by it. Nothing is trained."""
from geo import *


def tensor(x, ref, sig_grad=1.0, sig=(4.0, 4.0, 4.0)):
    """structure tensor on 4-voxel cells; sig: window in voxels along the three axes"""
    v = F.avg_pool3d(L.blur(x[None, None], sig_grad), 2); ins = -F.max_pool3d(-(F.avg_pool3d((ref[None, None] > 0).float(), 2) > .99).float(), 5, 1, 2); g = []
    
    def even(t, ax): pad = [0] * 6; pad[2 * (4 - ax)] = pad[2 * (4 - ax) + 1] = 1; p = F.pad(t, pad, mode="replicate"); n = t.shape[ax]; return (p.narrow(ax, 0, n) + 4 * t + p.narrow(ax, 2, n)) / 6        # a central difference alone makes close layers look steeper than they are; this smoothing across it cancels that
    for ax in (2, 3, 4): o = [a for a in (2, 3, 4) if a != ax]; pad = [0] * 6; pad[2 * (4 - ax)] = pad[2 * (4 - ax) + 1] = 1; p = F.pad(even(even(v, o[0]), o[1]), pad, mode="replicate"); n = p.shape[ax]; g.append((p.narrow(ax, 2, n - 2) - p.narrow(ax, 0, n - 2)) * ins)
    def bl(t):
        for ax, s in zip((2, 3, 4), sig): k = L.gauss1d(s / 4, t.device); r = len(k) // 2; sh = [1] * 5; sh[ax] = len(k); pad = [0] * 6; pad[2 * (4 - ax)] = pad[2 * (4 - ax) + 1] = r; t = F.conv3d(F.pad(t, pad, mode="replicate"), k.view(sh))
        return t[0, 0]
    J = [bl(F.avg_pool3d(g[a] * g[b], 2)) for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
    return torch.stack([torch.stack([J[0], J[3], J[4]], -1), torch.stack([J[3], J[1], J[5]], -1), torch.stack([J[4], J[5], J[2]], -1)], -2)


def directions(x, mark=None, sig=(4.0, 4.0, 4.0), share=1.):
    """normals and their confidence; mark: where the public surface network sees sheets (0 to 1), or None to use the CT itself; share: how much the mark counts beside the CT"""
    A = tensor(x, x, sig=sig); tr = A.diagonal(dim1=-2, dim2=-1).sum(-1); M = A if mark is None else tensor(mark * 255, x, sig=sig); t = M.diagonal(dim1=-2, dim2=-1).sum(-1)
    if mark is not None and share < 1: md = lambda v: v[v > 0].median().clamp_min(1e-6) if (v > 0).any() else torch.ones((), device=v.device); M = (1 - share) * A / md(tr) + share * M / md(t); t = M.diagonal(dim1=-2, dim2=-1).sum(-1)
    v, e1, e2 = top_eig(M / (t[..., None, None] + 1e-6)); return v.float().permute(3, 0, 1, 2), (e1 - e2).float() * (tr > .02 * tr[tr > 0].median() if (tr > 0).any() else tr > 0)


class Iron(Geo):
    share = 1.

    def flat(self, g, vol):
        """vol in the flattened frame (t, v, u), t counted in voxels from the middle"""
        T = self.tile; a = torch.arange(T, device=self.dev) + .5 - T / 2; V, U = torch.meshgrid(a, a, indexing="ij"); h = self.depth(g, a[:, None, None].expand(T, T, T)); q = U[None, ..., None] * g["u"] + V[None, ..., None] * g["v"] + h[..., None] * g["w"]
        return F.grid_sample(vol[None, None], (q / (P / 2)).flip(-1)[None], mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]

    def depth(self, g, t):
        """height (T,T) above the base plane of the point at flattened depth t (N,T,T): between the surfaces of the pass before, parallel to the last ones outside"""
        s, H = g["s"], g["H"]; S = len(s); f = ((t - s[0]) / (s[1] - s[0])); j = f.floor().clamp(0, S - 2).long(); r = (f - j).clamp(0, 1); h = torch.gather(H, 0, j) * (1 - r) + torch.gather(H, 0, j + 1) * r
        return h + (t - s[0]).clamp_max(0) + (t - s[-1]).clamp_min(0)

    @torch.no_grad()
    def sheets(self, crop, outward, mark=None, passes=1, sig2=(3.0, 10.0, 10.0), smooth2=2.0):
        x = torch.as_tensor(crop, device=self.dev).float(); mk = None if mark is None else torch.as_tensor(mark, device=self.dev).float(); n, c = directions(x, mk, share=self.share); u, v, w = self.frame(n, c, outward); up = lambda h: F.interpolate(h[:, None], size=(self.tile,) * 2, mode="bilinear", align_corners=False)[:, 0]
        s, h = self.heights(n, c, u, v, w, P); g = dict(x=x, u=u, v=v, w=w, s=s, H=up(h)); E = torch.eye(3, device=self.dev); keep = self.smooth
        for _ in range(passes - 1):
            fx = self.flat(g, x); n, c = directions(fx, None if mk is None else self.flat(g, mk), sig2, self.share); n = n * torch.where(n[:1] < 0, -1., 1.); self.smooth = smooth2
            s2, h2 = self.heights(n, c, E[2], E[1], E[0], P); self.smooth = keep; H = self.depth(g, up(h2)); g = dict(g, s=s2, H=torch.cummax(H, 0)[0] + 1e-3 * torch.arange(len(H), device=self.dev)[:, None, None])
        return g


class Mark:
    """scrollprize/surface_m7_nnunet on one cube, at half resolution (network code: xThreeh/crushed-ink, MIT)"""
    def __init__(self, folder=ROOT + "/crushed", whole=True):
        self.whole = whole      # the cube in one go; False: 8 overlapping windows of 192, slower and no better (lab/settings.py --ways)
        sys.path.insert(0, folder); from crushed_ink import load_surface, fetch; self.net = load_surface(fetch(f"{folder}/weights/m7.pth"))       # fetch checks the SHA-256
        self.net = self.net.cuda().eval(); g = torch.exp(-.5 * ((torch.arange(96).cuda() - 47.5) / 12) ** 2); self.g = (g[:, None, None] * g[:, None] * g).clamp_min(1e-4)

    @torch.no_grad()
    def __call__(self, crop):
        x = (torch.as_tensor(crop).cuda().float().clamp(0, 212) - 87.544) / 47.744; o = torch.zeros((128,) * 3).cuda(); t = torch.zeros_like(o)
        if self.whole:
            with torch.autocast("cuda", dtype=torch.float16): return self.net(x[None, None]).float().softmax(1)[0, 1]
        for c in np.ndindex(2, 2, 2):
            q = tuple(slice(i * 64, i * 64 + 192) for i in c); h = tuple(slice(i * 32, i * 32 + 96) for i in c)
            with torch.autocast("cuda", dtype=torch.float16): y = self.net(x[q][None, None]).float().softmax(1)[0, 1]
            o[h] += self.g * y; t[h] += self.g
        return o / t


def follow(g, pts):
    """how well the surfaces follow a traced sheet: depth of its points in the flattened frame, minus the middle value (0 everywhere would be perfect)"""
    T = g["H"].shape[-1]; q = torch.stack([pts @ g["u"], pts @ g["v"]], -1) / (T / 2); k = (q.abs() <= 1).all(-1) & (pts.abs() < P / 2 - 1).all(-1); q, cw = q[k], (pts @ g["w"])[k]
    h = F.grid_sample(g["H"][None], q[None, None], mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0]; S = len(h); j = torch.searchsorted(h.T.contiguous(), cw[:, None].contiguous()).clamp(1, S - 1)[:, 0]; r = torch.arange(len(cw), device=h.device)
    t = g["s"][j - 1] + (g["s"][1] - g["s"][0]) * ((cw - h[j - 1, r]) / (h[j, r] - h[j - 1, r]).clamp_min(1e-3)).clamp(0, 1); return t - t.median()
