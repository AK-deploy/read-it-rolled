"""Shared geometry: one CT crop -> curved sampling surfaces (yupengtang's lift, MIT) and the parts we add around it."""
import os, sys, io, json, time, math, urllib.request
os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")       # on a 16 GB card torch warns when a convolution falls back to a method that needs less memory; the result is the same
import numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.abspath(__file__)); LIFT = os.environ.get("LIFT_DIR", ROOT + "/lift"); CACHE = os.environ.get("CACHE_DIR", ROOT + "/cache"); sys.path[:0] = [LIFT, LIFT + "/benchmark"]
import ink3d_lift as L
OPTS = dict(flip_w=True, mirror=False, rot180=True, step=4, tile=256, anch=0.03, weigh=True, smax=96, cg=30, fmad=True)   # the released settings
HTTP = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"; S3 = "s3://vesuvius-challenge-open-data/"
VOL = {"PHerc0841": "20250821151531-9.366um-1.2m-113keV-masked.zarr", "PHerc1447": "20250521151220-8.640um-1.2m-116keV-masked.zarr",
       "PHerc0814": "20250804134230-9.362um-1.2m-113keV-masked.zarr", "PHerc0009B": "20250521125136-8.640um-1.2m-116keV-masked.zarr",
       "PHerc0343P": "20250521134555-8.640um-1.2m-116keV-masked.zarr", "PHerc0800": "20250521135224-8.640um-1.2m-116keV-masked.zarr"}
P = 256


def get(key, path, tries=6):
    if os.path.exists(path) and os.path.getsize(path): return path
    os.makedirs(os.path.dirname(path), exist_ok=True); u = key if key.startswith("http") else HTTP + urllib.request.quote(key)
    for t in range(tries):
        try: urllib.request.urlretrieve(u, path + ".part"); os.replace(path + ".part", path); return path
        except OSError:
            if t == tries - 1: raise
            time.sleep(2 ** t)


def volume(scroll, level=0):
    import zarr
    return zarr.open_array(f"{S3}{scroll}/volumes/{VOL[scroll]}/{level}", mode="r", storage_options={"anon": True})


def read_crop(vol, st, tries=6):
    sl = [slice(max(int(v), 0), min(int(v) + P, n)) for v, n in zip(st, vol.shape)]; c = np.zeros((P,) * 3, np.uint8)
    for t in range(tries):
        try: c[tuple(slice(s.start - int(v), s.stop - int(v)) for s, v in zip(sl, st))] = vol[tuple(sl)]; return c
        except Exception:
            if t == tries - 1: raise
            time.sleep(2 ** t)


def top_eig(M):
    """largest eigenvector of a field of symmetric 3x3 matrices and its two largest eigenvalues, in closed form (the batched GPU solver of recent
    torch versions asks for tens of GB here)"""
    M = M.double(); q = M.diagonal(dim1=-2, dim2=-1).mean(-1); E = torch.eye(3, device=M.device, dtype=M.dtype); B = M - q[..., None, None] * E
    p = ((B * B).sum((-1, -2)) / 6).clamp_min(1e-30).sqrt(); r = (torch.linalg.det(B / p[..., None, None]) / 2).clamp(-1, 1); f = torch.acos(r) / 3
    e1 = q + 2 * p * torch.cos(f); e3 = q + 2 * p * torch.cos(f + 2 * math.pi / 3); e2 = 3 * q - e1 - e3
    A = (M - e2[..., None, None] * E) @ (M - e3[..., None, None] * E); k = A.norm(dim=-2).argmax(-1); v = torch.gather(A, -1, k[..., None, None].expand(*A.shape[:-1], 1))[..., 0]
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30), e1, e2


def sheet_normals(x, sig_grad=1.0, sig_int=4.0, m7=None, mix=0.5):
    """as in the lift, for the setting without the m7 network"""
    M = L.tensor_field(x, sig_grad, sig_int); tr = M.diagonal(dim1=-2, dim2=-1).sum(-1); v, e1, e2 = top_eig(M / (tr[..., None, None] + 1e-6))
    return v.float().permute(3, 0, 1, 2), (e1 - e2).float() * (tr > 0.02 * tr[tr > 0].median() if (tr > 0).any() else tr > 0)


L.sheet_normals = sheet_normals


class Geo(L.Lift):
    """the lift without a reader: sheets of one crop, and the layers on any of its surfaces"""
    def __init__(self, device="cuda"):
        self.nets = []; self.net = None; self.dev = torch.device(device); self.surf = None; self.valid = None
        d = dict(layers=17, batch=12, smooth=4.0, iters=8, lam=0.05, amp=True, grid=8, snap=1.0, mix=0.5, sharp=0.0, sharp_win=8.0); d.update(OPTS); self.__dict__.update(d)

    @torch.no_grad()
    def sheets(self, crop, outward):
        x = torch.as_tensor(crop, device=self.dev).float(); n, conf = L.sheet_normals(x, mix=self.mix)
        u, v, w = self.frame(n, conf, outward); s, h = self.heights(n, conf, u, v, w, P); T = self.tile
        H = F.interpolate(h[:, None], size=(T, T), mode="bilinear", align_corners=False)[:, 0]
        return dict(x=x, u=u, v=v, w=w, s=s, H=H)

    @torch.no_grad()
    def layers_on(self, g, idx, extra=0):
        """(B,K,T,T) CT layers on the surfaces idx, and which samples lie inside the crop and the scroll"""
        T = self.tile; u, v, w = g["u"], g["v"], g["w"]; H = g["H"][idx]; half = P / 2 - 0.5; K = self.layers + 2 * extra
        a = torch.arange(T, device=self.dev) + 0.5 - T / 2; V, U = torch.meshgrid(a, a, indexing="ij"); base = U[..., None] * u + V[..., None] * v
        gu = torch.gradient(H, dim=2)[0]; gv = torch.gradient(H, dim=1)[0]; nl = torch.sqrt(1 + gu ** 2 + gv ** 2)
        N = (w[None, None, None] - gu[..., None] * u - gv[..., None] * v) / nl[..., None]
        ks = -(torch.arange(K, device=self.dev) - K // 2) if self.flip_w else torch.arange(K, device=self.dev) - K // 2
        q = (base[None] + H[..., None] * w)[:, None] + ks.view(1, -1, 1, 1, 1) * N[:, None]; B = len(H)
        lay = F.grid_sample(g["x"][None, None], (q / (P / 2)).flip(-1).view(1, B * K, T, T, 3), mode="bilinear", padding_mode="border", align_corners=False)[0, 0].view(B, K, T, T)
        return lay, (q.abs() <= half).all(-1) & (lay > 0)


def load_reader(path, dev="cuda"):
    from vesuvius.ink_detection.models.checkpoint import config_from_checkpoint, load_model_state, select_inference_weights
    from vesuvius.ink_detection.models.model import make_model
    ck = torch.load(path, map_location="cpu", weights_only=True); _, st = select_inference_weights(ck); cfg = ck.get("config")
    if isinstance(cfg, dict) and isinstance(cfg.get("loss"), dict) and "terms" in cfg["loss"]: cfg["loss"] = {"bce_label_smoothing": 0.5, "dice_label_smoothing": 0.0}
    net = make_model(config_from_checkpoint(ck)); load_model_state(net, st); return net.to(dev), ck


def logits(net, inp):
    o = net(inp); o = o["ink"] if isinstance(o, dict) else o; o = o[0] if isinstance(o, (list, tuple)) else o; return o.reshape(inp.shape[0], *inp.shape[-2:]) if o.shape[-2:] == inp.shape[-2:] else F.interpolate(o.float().reshape(inp.shape[0], 1, *o.shape[-2:]), size=inp.shape[-2:], mode="bilinear", align_corners=False)[:, 0]


@torch.no_grad()
def read_sheets(geo, g, net, rot=True):
    """ink on every surface of the crop (S,T,T) and where it is valid"""
    S = len(g["H"]); out = torch.zeros_like(g["H"]); ok_ = torch.zeros_like(out)
    for i in range(0, S, geo.batch):
        lay, ok = geo.layers_on(g, slice(i, i + geo.batch))
        if not (ok.float().mean((1, 2, 3)) > 0.02).any(): continue
        inp = L.fast_mad(lay, ok)[:, None]
        with torch.autocast("cuda", dtype=torch.float16):
            p = torch.sigmoid(logits(net, inp).float())
            if rot: p = 0.5 * (p + torch.flip(torch.sigmoid(logits(net, torch.flip(inp, (3, 4))).float()), (1, 2)))
        m = (ok.float().mean(1) > 0.5).float(); out[i:i + geo.batch] = p * m; ok_[i:i + geo.batch] = m
    return out, ok_


def at_points(g, maps, pts):
    """values of (C,S,T,T) surface stacks at crop points (N,3, zyx from the centre): linear between neighbouring surfaces"""
    T = g["H"].shape[-1]; cu, cv, cw = pts @ g["u"], pts @ g["v"], pts @ g["w"]; q = torch.stack([cu, cv], -1)[None, None] / (T / 2)
    samp = lambda m: F.grid_sample(m[None], q, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0]          # (S,N)
    h = samp(g["H"]); S = len(h); j = torch.searchsorted(h.T.contiguous(), cw[:, None].contiguous()).clamp(1, S - 1)[:, 0]; r = torch.arange(len(pts), device=h.device)
    h0, h1 = h[j - 1, r], h[j, r]; t = ((cw - h0) / (h1 - h0).clamp_min(1e-3)).clamp(0, 1); ins = (cw >= h[0]) & (cw <= h[-1]) & (q[0, 0].abs() <= 1).all(-1)
    return torch.stack([samp(m)[j - 1, r] * (1 - t) + samp(m)[j, r] * t for m in maps]), ins


def narrow(g, pts):
    """keep only the surfaces that at_points needs for these points; the values it returns do not change"""
    T = g["H"].shape[-1]; q = torch.stack([pts @ g["u"], pts @ g["v"]], -1) / (T / 2); k = (q.abs() <= 1).all(-1); q, cw = q[k], (pts @ g["w"])[k]
    if not len(q): return dict(g, H=g["H"][:2])
    h = F.grid_sample(g["H"][None], q[None, None], mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0]; S = len(h)
    j = torch.searchsorted(h.T.contiguous(), cw[:, None].contiguous()).clamp(1, S - 1); return dict(g, H=g["H"][int(j.min()) - 1:int(j.max()) + 1])


def auc(p, n):
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([p, n]).astype(np.float64)); return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))
