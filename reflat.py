"""reflat.py OUT_DIR SCROLL Z Y X [SLIDES]: flattens a slab saved with `leaf.py --keep` again, without reading the scan again."""
import sys
from leaf import *


def main():
    out, scroll = sys.argv[1:3]; at = tuple(int(v) for v in sys.argv[3:6]); d = np.load(out + "/slab.npz"); g = lambda k: torch.tensor(d[k]).cuda(); ct = g("ct").half(); seen = d["seen"]; seen = np.unpackbits(seen)[:ct.numel()].reshape(ct.shape) if seen.dtype == np.uint8 and seen.ndim == 1 else seen
    cp = np.array(sorted((c["z"], c["y"], c["x"]) for c in json.load(open(f"{ROOT}/lift/umbilicus/umb_{scroll}.json"))["control_points"]), float); c = np.array([np.interp(at[0], cp[:, 0], cp[:, k]) for k in (1, 2)]); slab = Slab(at, np.array(at[1:]) - c, ct.shape[1], ct.shape[0]); t = time.time()
    with contextlib.redirect_stdout(io.StringIO()): net = load_reader(f"{LIFT}/weights/argus-v3.pth")[0].eval()
    n = pages(out, scroll, slab, ct, g("ink").half() / 255, g("mark").half() / 255, torch.tensor(seen).cuda() > 0, slides=int(sys.argv[6]) if len(sys.argv) > 6 else 4, reader=(Press(), net)); print(f"REFLAT {n} pages, {time.time() - t:.0f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__": main()
