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


def test_slab_places_points_where_it_took_them():
    import leaf
    s = leaf.Slab("PHerc1447", (13560, 2616, 2928), 512, 96); p = s.points((0, 0, 0), s.n, "cpu")[::19, ::37, ::41]; q = s.place(p.reshape(-1, 3).numpy().astype(float)); w = np.stack(np.meshgrid(*[np.arange(n)[::k] + .5 - n / 2 for n, k in zip(s.n, (19, 37, 41))], indexing="ij"), -1).reshape(-1, 3)
    assert np.abs(q - w).max() < .01 and s.turn in (1, -1)


def test_page_is_not_mirrored():
    """seen from the axis, along the line must be w x up, as in the lift this reader was made with"""
    import leaf
    s = leaf.Slab("PHerc1447", (13560, 2616, 2928), 512, 96); c = s.points((48, 255, 255), (50, 258, 258), "cpu").numpy(); w, v, u = c[1, 0, 0] - c[0, 0, 0], c[0, 1, 0] - c[0, 0, 0], c[0, 0, 1] - c[0, 0, 0]
    assert np.dot(u, -np.cross(w, -v)) > .9 and v[0] < -.9
