"""reflat.py OUT_DIR SCROLL Z Y X [SLIDES]: flattens and reads a slab saved with `leaf.py --keep` again, without the scan."""
import sys
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from leaf import *


def main():
    out, scroll = sys.argv[1:3]; d = np.load(out + "/slab.npz"); g = lambda k: torch.tensor(d[k]).cuda().half(); slab = Slab(scroll, tuple(int(v) for v in sys.argv[3:6]), d["ct"].shape[1], d["ct"].shape[0], d["R"], d["B"]); slab.strip = d["strip"]; t = time.time()
    with contextlib.redirect_stdout(io.StringIO()): net = load_reader(f"{LIFT}/weights/argus-v3.pth")[0].eval()
    n = pages(out, scroll, slab, g("ct"), g("mark") / 255, torch.tensor(d["seen"]).cuda() > 0, (Press(), net), g("ink") / 255 if "ink" in d else None, slides=int(sys.argv[6]) if len(sys.argv) > 6 else 4); print(f"REFLAT {n} pages, {time.time() - t:.0f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__": main()
