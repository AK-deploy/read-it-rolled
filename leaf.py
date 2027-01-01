"""leaf.py SCROLL Z Y X [--size 512] [--out pages]: leaf through a rolled scroll without tracing it.

Takes the block of CT around a voxel, reads the ink in it cube by cube (every cube on its own), then flattens the block and saves
every depth as a flat page, with the line it follows through the rolled slice. Open OUT/index.html and move the slider."""
import argparse, contextlib, subprocess
from iron import *
from concurrent.futures import ThreadPoolExecutor
SCROLLS = {k: v["volume"].split("/volumes/")[1][:-2] for k, v in json.load(open(ROOT + "/scrolls.json")).items()}


class Press(Iron):
    def voxels(self, g, p, ok):
        """ink on the surfaces back to the voxels of the cube, and the weight of every voxel (the lift's own last step)"""
        T, S, s, H = self.tile, len(g["H"]), g["s"], g["H"]; lo, hi = math.floor(float(H.min())) - 1, math.ceil(float(H.max())) + 2; wi = torch.arange(lo, hi, device=self.dev).float(); Hc = H.permute(1, 2, 0).reshape(-1, S).contiguous(); W = wi[None].expand(T * T, -1).contiguous(); j = torch.searchsorted(Hc, W).clamp(1, S - 1)
        h0, h1 = Hc.gather(1, j - 1), Hc.gather(1, j); t = ((W - h0) / (h1 - h0).clamp_min(1e-3)).clamp(0, 1); ins = ((W >= Hc[:, :1]) & (W <= Hc[:, -1:])).float(); R = []
        for m in (p, ok): m = m.permute(1, 2, 0).reshape(-1, S); R.append((m.gather(1, j - 1) * (1 - t) + m.gather(1, j) * t) * ins)
        R = torch.stack(R).reshape(2, T * T, len(wi)).transpose(1, 2).reshape(1, 2, len(wi), T, T); a = torch.arange(P, device=self.dev) - (P / 2 - .5); Q = torch.stack(torch.meshgrid(a, a, a, indexing="ij"), -1)
        co = torch.stack([Q @ g["u"] / (T / 2), Q @ g["v"] / (T / 2), 2 * (Q @ g["w"] - wi[0] + .5) / len(wi) - 1], -1)[None]; o = F.grid_sample(R, co, mode="bilinear", padding_mode="zeros", align_corners=False)[0]; k = g["x"] > 0; return o[0] * k, o[1] * k


def read_block(vol, st, size, centre, press, net, mark, passes, rot, log=print):
    """(ink, sheet mark) of the block, from cubes every 128 voxels that are read alone and averaged with a Gaussian window"""
    acc, ws, mk, mw = (torch.zeros((size,) * 3, device="cuda", dtype=torch.float32) for _ in range(4)); g1 = torch.exp(-.5 * ((torch.arange(P, device="cuda") - (P / 2 - .5)) / 48) ** 2); win = (g1[:, None, None] * g1[None, :, None] * g1[None, None]).clamp_min(1e-3); ct = np.zeros((size,) * 3, np.uint8)
    todo = [o for o in np.ndindex(*[(size - P) // 128 + 1] * 3)]; t0 = time.time()
    with ThreadPoolExecutor(6) as ex:
        for k, (o, crop) in enumerate(zip(todo, ex.map(lambda o: read_crop(vol, np.array(st) + np.array(o) * 128), todo))):
            a = tuple(slice(i * 128, i * 128 + P) for i in o); ct[a] = crop
            if (crop > 0).mean() < .05: continue
            z = st[0] + o[0] * 128 + P / 2; d = np.array([0, *(np.array(st[1:]) + np.array(o[1:]) * 128 + P / 2 - centre(z))]); m = F.interpolate(mark(crop)[None, None], scale_factor=2, mode="trilinear")[0, 0]; g = press.sheets(crop, d / np.linalg.norm(d), mark=m, passes=passes); p, ok = read_sheets(press, g, net, rot); v, w = press.voxels(g, p, ok)
            acc[a] += v * win; ws[a] += w * win; mk[a] += m * win; mw[a] += win
            if k % 9 == 8: log(f"{k + 1} of {len(todo)} cubes, {time.time() - t0:.0f} s")
    return ct, acc / ws.clamp_min(1e-4), mk / mw.clamp_min(1e-4), ws > 1e-3


def leaves(ct, ink, mark, seen, outward, press, step=3):
    """flat pages of a block: ink, CT, which pixels exist, and the page's line through the middle slice"""
    size = len(ct); k = size // P; sm = lambda a: F.avg_pool3d(torch.as_tensor(a).cuda().float()[None, None], k)[0, 0]; x = sm(ct); x = torch.where(sm((torch.as_tensor(ct) > 0).float()) > .9, x.clamp_min(1), 0.); g = press.sheets(x.cpu().numpy(), outward, mark=sm(mark), passes=2); H = F.interpolate(g["H"][None], scale_factor=k, mode="bilinear", align_corners=False)[0]; T = size
    a = (torch.arange(T).cuda() + .5 - T / 2) / k; V, U = torch.meshgrid(a, a, indexing="ij"); I, C, K, lines = [], [], [], []; vi, vc, vs = ink[None, None], torch.as_tensor(ct).cuda().float()[None, None], seen.float()[None, None]; s = g["s"]; ts = torch.arange(float(s[0]), float(s[-1]), step / k).cuda()
    for t in ts:
        f = float((t - s[0]) / (s[1] - s[0])); j = min(int(f), len(s) - 2); r = f - j; h = H[j] * (1 - r) + H[j + 1] * r; q = U[..., None] * g["u"] + V[..., None] * g["v"]; sam = lambda v, e: F.grid_sample(v, ((q + (h + e / k)[..., None] * g["w"]) / (P / 2)).flip(-1)[None, None], mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0, 0]
        ok = sam(vs, 0) > .5; i = sum(sam(vi, e) for e in (-2, -1, 0, 1, 2)) / 5; I.append((i * ok * 255).byte().cpu().numpy()); C.append((sum(sam(vc, e) for e in (-1, 0, 1)) / 3 * ok).byte().cpu().numpy()); K.append(ok.cpu().numpy())
        mid = ((q + h[..., None] * g["w"])[..., 0]).abs().argmin(0); xy = (q + h[..., None] * g["w"])[mid, torch.arange(T).cuda()][:, 1:] * k + size / 2; lines.append(torch.where((xy - size / 2).abs().amax(1, keepdim=True) < size / 2, xy, torch.nan)[::8].cpu().numpy())
    return np.stack(I), np.stack(C), np.stack(K), np.stack(lines), ts.cpu().numpy() * k


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("scroll"); [ap.add_argument(k, type=int) for k in "zyx"]; ap.add_argument("--size", type=int, default=512); ap.add_argument("--out", default="pages"); ap.add_argument("--passes", type=int, default=2); ap.add_argument("--fast", action="store_true"); a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    VOL.update(SCROLLS); vol = volume(a.scroll); u = f"{ROOT}/lift/umbilicus/umb_{a.scroll}.json"; cp = np.array(sorted((c["z"], c["y"], c["x"]) for c in json.load(open(u))["control_points"]), float); centre = lambda z: np.array([np.interp(z, cp[:, 0], cp[:, 1]), np.interp(z, cp[:, 0], cp[:, 2])])
    st = [int(v) - a.size // 2 for v in (a.z, a.y, a.x)]; press, mark = Press(), Mark()
    w = f"{LIFT}/weights/argus-v3.pth"
    if not os.path.exists(w): subprocess.run([sys.executable, f"{LIFT}/fetch_reader.py", w], check=True)
    with contextlib.redirect_stdout(io.StringIO()): net = load_reader(w)[0].eval()       # it prints its whole configuration
    ct, ink, mk, seen = read_block(vol, st, a.size, centre, press, net, mark, a.passes, not a.fast, lambda m: print(m, flush=True)); t1 = time.time()
    d = np.array([0, *(np.array([a.y, a.x]) - centre(a.z))]); I, C, K, lines, ts = leaves(ct, ink, mk, seen, d / np.linalg.norm(d), press); np.savez_compressed(f"{a.out}/pages.npz", ink=I, ct=C, ok=K, lines=lines, depth=ts, slice=ct[a.size // 2], slice_ink=(ink[a.size // 2] * 255).byte().cpu().numpy(), start=st, scroll=a.scroll)
    print(f"LEAFDONE {len(I)} pages; ink {t1 - t0:.0f} s, pages {time.time() - t1:.0f} s, peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__": main()
