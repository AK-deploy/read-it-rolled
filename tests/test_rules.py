"""The contest rules that can be checked by a machine. Run: python -m pytest -q tests"""
import json, math, os, sys
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT + "/lift")
RESERVED = json.load(open(ROOT + "/reserved.json")); CROP = 256


def test_no_training_crop_touches_a_reserved_third():
    rows = json.load(open(ROOT + "/lab/training_regions.json")); assert rows
    for r in rows:
        if r["scroll"] in RESERVED: assert r["z"] + CROP <= RESERVED[r["scroll"]], r


def test_test_scrolls_are_not_trained_on():
    assert not {"PHerc0841", "PHerc1447"} & {r["scroll"] for r in json.load(open(ROOT + "/lab/training_regions.json"))}


def test_a_crop_is_within_the_size_limit():
    assert CROP * 9.366 <= 2500


def test_closed_form_directions_match_the_solver():
    import ink3d_lift as L
    torch.manual_seed(0); x = torch.randn(4000, 3, 3); m = x @ x.transpose(1, 2); m = m / m.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None]
    v, a, b = L.top_eig(m); ev, vec = torch.linalg.eigh(m.double())
    assert (a - ev[:, 2]).abs().max() < 1e-9 and (b - ev[:, 1]).abs().max() < 1e-9 and (v * vec[..., 2]).sum(-1).abs().min() > 1 - 1e-6


def test_ink_lands_on_the_sheet_it_was_read_from():
    """a synthetic stack of tilted sheets, and a stand-in reader that answers 1 wherever the middle layer is bright"""
    import ink3d_lift as L
    class Net(torch.nn.Module):
        def forward(self, x): return (x[:, 0, 7:10].mean(1, keepdim=True) * 8 - 4)
    lift = L.Lift.__new__(L.Lift); lift.nets = [Net()]; lift.net = lift.nets[0]; lift.dev = torch.device("cpu"); lift.surf = None; lift.valid = None
    lift.__dict__.update(dict(layers=17, batch=12, smooth=4.0, iters=8, lam=0.05, amp=False, grid=8, snap=1.0, mix=0.5, sharp=0.0, sharp_win=8.0, flip_w=True, mirror=False, rot180=True, step=4, tile=128, anch=0.03, weigh=True, smax=96, cg=30, fmad=True))
    n = torch.tensor([0.2, 0.3, 0.933]); n = n / n.norm(); g = torch.arange(128).float() - 63.5; Z, Y, X = torch.meshgrid(g, g, g, indexing="ij"); h = Z * n[0] + Y * n[1] + X * n[2]
    x = (110 + 70 * torch.cos(2 * math.pi * h / 24)).clamp(1, 255).byte().numpy(); p = lift.one(x, n.numpy()); core = slice(32, 96); q, c = p[core, core, core], torch.cos(2 * math.pi * h / 24)[core, core, core]
    assert q[c > .8].mean() > q[c < -.8].mean() + 0.3


def test_a_wavy_stack_comes_out_flat():
    sys.path.insert(0, ROOT); import leaf
    D, H, W = 96, 256, 256; z, y, x = torch.meshgrid(*[torch.arange(n).float() + .5 - n / 2 for n in (D, H, W)], indexing="ij"); wave = 10 * torch.sin(x / 60) + .08 * y + 6 * torch.cos(y / 50); ph = 2 * math.pi * (z - wave) / 16
    h = leaf.flatten((110 + 70 * torch.cos(ph)).clamp(1, 255), (torch.cos(ph) > .5).float()); m = slice(3, -3); w = wave[0][4::8, 4::8]
    assert w[m, m].std() > 8 and (h[D // 2] - w)[m, m].std() < .5


def test_slopes_are_measured_right_when_layers_are_close():
    sys.path.insert(0, ROOT); import iron
    z, y, x = torch.meshgrid(*[torch.arange(96).float()] * 3, indexing="ij")
    for period in (12, 16, 24): v = (120 + 80 * torch.cos(2 * math.pi * (z - .2 * x) / math.hypot(1, .2) / period)).clamp(1, 255); n = iron.directions(v)[0][:, 8:16, 8:16, 8:16]; assert abs(float((-n[2] / n[0]).mean()) - .2) < .004


def test_slab_places_points_where_it_took_them():
    import leaf
    y, x = np.mgrid[:512, :512] / 80; s = leaf.Slab("PHerc1447", (13560, 2616, 2928), 512, 96, B=30 * np.sin(x) + 20 * np.cos(y)); p = s.points((0, 0, 0), s.n, "cpu")[::19, ::37, ::41]; q = s.place(p.reshape(-1, 3).numpy().astype(float)); w = np.stack(np.meshgrid(*[np.arange(n)[::k] + .5 - n / 2 for n, k in zip(s.n, (19, 37, 41))], indexing="ij"), -1).reshape(-1, 3)
    assert np.abs(q - w).max() < .01


def test_letters_are_not_mirrored():
    """On the hand-labelled sheets of PHerc. 841 (w00: N, MO, PE, EP) and 1447 (w058, w060) the text is upright and reads left to right when the
    page runs down with z and right x down points outwards, in x, y, z. A slab's page must lie like that, and the frame the reader sees may be
    turned by 180 degrees but not flipped."""
    from leaf import Slab, Press
    xyz = lambda a: np.asarray(a)[::-1]; s = Slab.__new__(Slab); rng = np.random.default_rng(0); press = Press("cpu")
    for _ in range(20):
        w = np.array([.2, 1, 1]) * rng.normal(size=3); s.turn(w); out, down, right = s.R; assert down[0] > 0 and np.cross(xyz(right), xyz(down)) @ xyz(out) > .99
        n = torch.tensor(w / np.linalg.norm(w)).float()[:, None, None, None].expand(3, 4, 4, 4); u, v, o = (q.numpy() for q in press.frame(n, torch.ones(4, 4, 4), w)); assert np.cross(xyz(u), xyz(v)) @ xyz(o) > .99


def test_slab_bends_with_a_squashed_roll():
    import leaf
    class Roll:                                                            # a made-up scan at half resolution: squashed rings, 12 voxels apart, around the real centre line
        shape = (12148, 6000, 6000)
        def __getitem__(self, k): z, y, x = (np.arange(s.start, s.stop) for s in k); r = np.hypot((y[:, None] - c[0]) * 1.5, x[None] - c[1]); return np.broadcast_to((120 + 80 * np.cos(2 * np.pi * r / 12)).astype(np.uint8), (len(z), len(y), len(x)))
    at = (13560, 2616, 2928); s = leaf.Slab("PHerc1447", at, 512, 96); c = s.centre(at[0]) / 2; s.bend(Roll(), "cpu", 160); p = s.points((48, 0, 0), (49, 512, 512), "cpu")[0].numpy() / 2; r = np.hypot((p[..., 1] - c[0]) * 1.5, p[..., 2] - c[1]); flat = s.at / 2 + (np.mgrid[:512, :512][1].reshape(-1, 1) - 256) / 2 * s.R[2]; r0 = np.hypot((flat[:, 1] - c[0]) * 1.5, flat[:, 2] - c[1])
    assert 2 * np.abs(r - r[256, 256]).max() < 24 and r0.std() > 3 * r.std(), (r.std(), r0.std())          # the sheet stays well inside the slab
