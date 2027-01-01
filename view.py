"""view.py OUT_DIR [TITLE]: turns the pages leaf.py saved into one file, OUT_DIR/index.html, that opens without a server."""
import sys, io, os, json, base64, numpy as np
from PIL import Image
PAPER, DARK, GONE = np.array([236, 226, 204.]), np.array([24, 18, 15.]), (20, 19, 18)


def jpg(a, q=80): b = io.BytesIO(); Image.fromarray(a).save(b, "JPEG", quality=q); return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def stretch(a, lo, hi): return np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)


def score(ink, ok):
    """how much of a page stands out as ink: share of its pixels far above the slab's own blank papyrus"""
    v = ink[ok][::7]; b, s = np.median(v), np.percentile(v, 99.5); return np.array([float(((i > (b + s) / 2) & o).sum() / max(o.sum(), 1)) if o.mean() > .3 else 0. for i, o in zip(ink, ok)])


def paint(ink, ct, ok, r):
    """a page as it would look: dark ink on papyrus, with the fibres of the CT showing through"""
    k, c = stretch(ink, *r[:2])[..., None], stretch(ct, *r[2:])[..., None]; im = (PAPER * (1 - k) + DARK * k) * (.82 + .18 * c); im[~ok] = GONE; return im.astype(np.uint8)


def ranges(I, C, K): v, c = I[K][::11], C[K][::11]; return (*np.percentile(v, (40, 99.7)), *np.percentile(c, (1, 99.5)))


def main():
    out = sys.argv[1]; d = np.load(out + "/pages.npz"); I, C, K = d["ink"], d["ct"], d["ok"]; keep = np.flatnonzero(K.mean((1, 2)) > .3); I, C, K, N = I[keep], C[keep], K[keep], d["lines"][keep]; r = ranges(I, C, K); S = score(I, K); px = int(sys.argv[3]) if len(sys.argv) > 3 else 768
    pages = [jpg(np.asarray(Image.fromarray(paint(i, c, k, r)).resize((px, px), Image.LANCZOS))) for i, c, k in zip(I, C, K)]; sl = d["slice"]; n = str(d["scroll"])[5:].lstrip("0")
    data = dict(pages=pages, slice=jpg((stretch(sl, *np.percentile(sl[sl > 0], (1, 99.7))) * 255).astype(np.uint8), 88), deep=sl.shape[0], wide=sl.shape[1], lines=[[round(float(v), 1) for v in l] for l in N], score=S.round(4).tolist(), start=int(S.argmax()), name=sys.argv[2] if len(sys.argv) > 2 else "PHerc. " + n)
    h = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "view.html")).read().replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))); open(out + "/index.html", "w").write(h); print(len(pages), "pages,", len(h) // 1000, "KB, most ink on page", data["start"] + 1)


if __name__ == "__main__": main()
