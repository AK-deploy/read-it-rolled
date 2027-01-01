"""reflat.py OUT_DIR SCROLL Z Y X [SLIDES]: flattens and reads a slab saved with `leaf.py --keep` again, without the scan. With SLIDES, into OUT_DIR_slidesN."""
import sys
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from leaf import *


def main():
    src, scroll = sys.argv[1:3]; out = src + (f"_slides{sys.argv[6]}" if len(sys.argv) > 6 else ""); os.makedirs(out, exist_ok=True); d = np.load(src + "/slab.npz"); g = lambda k: torch.tensor(d[k]).cuda().half(); slab = Slab(scroll, tuple(int(v) for v in sys.argv[3:6]), d["ct"].shape[1], d["ct"].shape[0], d["R"], d["B"]); slab.strip = d["strip"]; t = time.time()
    n = pages(out, scroll, slab, g("ct"), g("mark") / 255, torch.tensor(d["seen"]).cuda() > 0, g("ink") / 255, slides=int(sys.argv[6]) if len(sys.argv) > 6 else 4); print(f"REFLAT {n} pages, {time.time() - t:.0f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__": main()
