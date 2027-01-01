"""tune.py PAIRS_DIR START.pth OUT.pth STEPS: teach a public reader to read the surfaces the program guesses."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geo import *
import glob, copy


FLOOR, TOP = (42, 64, 68), (240, 205, 200)          # blank papyrus and clear ink in the three teachers' maps (they never answer 0 or 255)


def batch(D, i, rng):
    x, d, y = (torch.tensor(D[k][i]).cuda(non_blocking=True) for k in ("x", "d", "y")); lo, hi = (torch.tensor(a).cuda().view(1, 3, 1, 1).float() for a in (FLOOR, TOP)); x, d, y = x.float(), d.float(), ((y.float() - lo) / (hi - lo)).clamp(0, 1); ok = x > 0
    if rng.random() < .5: x, ok, d, y = (torch.flip(a, (-2, -1)) for a in (x, ok, d, y))                                      # upside down: a sheet may face either way up
    s = int(rng.integers(-2, 3)); B, K = x.shape[:2]                                                                          # slide the stack: +s layers
    if s: x = torch.roll(x, s, 1); ok = torch.roll(ok, s, 1); e = slice(0, s) if s > 0 else slice(K + s, K); ok[:, e] = False; x[:, e] = 0; d = d + s
    z = L.fast_mad(x, ok); z = z * torch.empty(B, 1, 1, 1).uniform_(.85, 1.15).cuda() + torch.randn_like(z) * float(rng.uniform(0, .15)) * ok
    if rng.random() < .3: z = F.avg_pool2d(z, 3, 1, 1) * .5 + z * .5
    fade = ((8 - d.abs()) / 4).clamp(0, 1); t = y.mean(1) * fade; spread = y.max(1)[0] - y.min(1)[0]; w = (d.abs() <= 9).float() * (1 - .6 * spread) * (ok.float().mean(1) > .5); return z[:, None], t, w


def main():
    src, start, out, steps = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); bs = int(os.environ.get("BS", 6)); lr = float(os.environ.get("LR", 3e-5)); rng = np.random.default_rng(1); torch.manual_seed(1)
    Z = [np.load(f) for f in sorted(glob.glob(src + "/part*.npz"))]; D = {k: np.concatenate([z[k] for z in Z]) for k in "xdyk"}; n = len(D["x"]); print(n, "surfaces", np.bincount(D["k"]), flush=True)
    net, ck = load_reader(start); base = [p.detach().clone() for p in net.parameters()]; ema = copy.deepcopy(net).eval(); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0, betas=(.9, .99)); sc = torch.amp.GradScaler("cuda"); net.train(); torch.backends.cudnn.benchmark = True
    for m in net.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm): m.eval()
    w_ = 1 / np.bincount(D["k"])[D["k"]]; w_ /= w_.sum(); t0 = time.time(); run = []
    for it in range(steps):
        for q in opt.param_groups: q["lr"] = lr * min(1, (it + 1) / 100) * (.05 + .95 * .5 * (1 + math.cos(math.pi * it / steps)))
        x, t, w = batch(D, rng.choice(n, bs, p=w_), rng)
        with torch.autocast("cuda", dtype=torch.float16): o = logits(net, x)
        o = o.float(); bce = (F.binary_cross_entropy_with_logits(o, t, reduction="none") * w).sum() / w.sum().clamp_min(1); p = torch.sigmoid(o) * w; tt = t * w; dice = 1 - (2 * (p * tt).sum() + 1) / ((p * p).sum() + (tt * tt).sum() + 1); loss = bce + .5 * dice
        opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); sc.step(opt); sc.update()
        with torch.no_grad():
            if it % 10 == 0: [p.lerp_(b, 1e-4 * 10) for p, b in zip(net.parameters(), base)]
            e = min(.995, (it + 1) / (it + 10)); [a.lerp_(b, 1 - e) for a, b in zip(ema.parameters(), net.parameters())]
        run.append((float(bce.detach()), float(dice.detach())))
        if it % 50 == 49: print(it + 1, "bce %.4f dice %.4f" % tuple(np.mean(run[-50:], 0)), round(time.time() - t0), "s", flush=True)
        if it % 500 == 499 or it == steps - 1: torch.save({"config": ck.get("config"), "model": {k: v.cpu() for k, v in ema.state_dict().items()}, "step": it + 1}, out)
    print("TUNEDONE", flush=True)


if __name__ == "__main__": main()
