"""volume.py SCROLL OUT.zarr [--z a:b] [--y a:b] [--x a:b] [--shard i/n]: 3D ink for a whole scroll, or for a part of it.

Every answer comes from one 256^3 cube of CT (2.40 mm at 9.362 um, 2.21 mm at 8.64 um) and the direction from the scroll's centre line
to that cube. No mesh, no trace, nothing else crosses a cube. Overlapping cubes are averaged with a Gaussian window. Weights and
settings are the same for every scroll. OUT.zarr/0 is uint8, 255 x ink probability, on the voxel grid of the public scan.

The sweep, blending, restarts and shards are yupengtang's (lift/ink3d_volume.py, MIT). What happens inside a cube is ours."""
import argparse, contextlib, hashlib, io, subprocess, sys
import leaf
from leaf import *
from ink3d_volume import open_volume, parse_range, run


class Cube:
    """ink in one cube: find its surfaces twice, read each one, put the answers back on the voxels"""
    def __init__(self, net, mark=None, passes=2, share=.5): self.net, self.mark, self.passes, self.press, self.valid = net, mark, passes, Press(), None; self.press.mirror, self.press.share = True, share

    @torch.no_grad()
    def one(self, crop, outward):
        m = None if self.mark is None else F.interpolate(self.mark(crop)[None, None], scale_factor=2, mode="trilinear")[0, 0]
        g = self.press.sheets(crop, outward, mark=m, passes=self.passes); ink, self.valid = self.press.voxels(g, *read_sheets(self.press, g, self.net)); return ink


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("scroll", choices=sorted(SCROLLS)); ap.add_argument("out")
    for k in "zyx": ap.add_argument(f"--{k}", default="", help=f"{k} range a:b in voxels (default: all)")
    ap.add_argument("--shard", default="0/1", help="this process does part i (from 0) of n"); ap.add_argument("--column", type=int, default=6, help="column edge in chunks of 128; smaller needs less GPU memory")
    ap.add_argument("--surfaces", choices=("both", "m7", "ct"), default="both", help="what shows where the sheets run: the CT, the m7 network, or both"); ap.add_argument("--passes", type=int, default=2); a = ap.parse_args()
    s = json.load(open(ROOT + "/scrolls.json"))[a.scroll]; w = f"{LIFT}/weights/argus-v3.pth"; assert P * s["um"] <= 2500, "a cube may be 2.5 mm at most"
    if not os.path.exists(w): subprocess.run([sys.executable, f"{LIFT}/fetch_reader.py", w], check=True)
    with contextlib.redirect_stdout(io.StringIO()): net = leaf.load_reader(w)[0].eval()
    vol = open_volume(s["volume"]); roi = [parse_range(r, n) for r, n in zip((a.z, a.y, a.x), vol.shape)]; umb = json.load(open(f"{ROOT}/lift/umbilicus/umb_{a.scroll}.json"))
    run(vol, umb, a.out, Cube(net, None if a.surfaces == "ct" else leaf.Mark(), a.passes, .5 if a.surfaces == "both" else 1.), roi, tuple(int(v) for v in a.shard.split("/")), a.column, meta=dict(volume=s["volume"], voxel_um=s["um"], surfaces=a.surfaces, passes=a.passes, reader_sha256=hashlib.sha256(open(w, "rb").read()).hexdigest()))


if __name__ == "__main__": main()
