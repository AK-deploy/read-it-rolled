"""view.py OUT_DIR [OTHER=LINK ...]: turns the pages leaf.py saved into one file, OUT_DIR/index.html, that opens without a server."""
import sys, io, os, json, base64, numpy as np
from PIL import Image, ImageFilter
PAPER, DARK, GONE = np.array([236, 226, 204.]), np.array([24, 18, 15.]), (20, 19, 18)


def jpg(a, q=80): b = io.BytesIO(); Image.fromarray(a).save(b, "JPEG", quality=q); return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def stretch(a, lo, hi): return np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)


def score(ink, ok):
    """how much of a page stands out as ink: share of its pixels far above the slab's own blank papyrus"""
    v = ink[ok][::7]; b, s = np.median(v), np.percentile(v, 99.5); return np.array([float(((i > (b + s) / 2) & o).sum() / max(o.sum(), 1)) if o.mean() > .3 else 0. for i, o in zip(ink, ok)])


def paint(ink, ct, ok, r):
    """a page as it would look: dark ink on papyrus, with the fibres of the CT showing through"""
    ink = np.asarray(Image.fromarray(ink).filter(ImageFilter.GaussianBlur(3)))      # 3 voxels, only for the eye: hides the 4-voxel steps between surfaces
    k, c = stretch(ink, *r[:2])[..., None], stretch(ct, *r[2:])[..., None]; im = (PAPER * (1 - k) + DARK * k) * (.82 + .18 * c); im[~ok] = GONE; return im.astype(np.uint8)


def ranges(I, C, K): v, c = I[K][::11], C[K][::11]; return (*np.percentile(v, (40, 99.7)), *np.percentile(c, (1, 99.5)))


def roll(d, px=1024):
    """the edge-on picture of the roll, cut to the part the pages pass through, and the line of every page in its pixels"""
    sl, N = d["slice"], d["lines"]; W = d["ink"].shape[2]; k = sl.shape[1] / W; r = min(int(np.ceil((np.abs(N).max() + 12) * k)), sl.shape[0] // 2); m = sl.shape[0] // 2; sl = sl[m - r:m + r]; im = Image.fromarray((stretch(sl, *np.percentile(sl[sl > 0], (1, 99.7))) * 255).astype(np.uint8)).resize((px, round(px * sl.shape[0] / sl.shape[1])), Image.LANCZOS); q = px / W; return im, (np.arange(N.shape[1]) * 8 + 4) * q, N * q + im.height / 2


def main():
    out = sys.argv[1]; d = np.load(out + "/pages.npz"); I, C, K = d["ink"], d["ct"], d["ok"]; keep = np.flatnonzero(K.mean((1, 2)) > .3); I, C, K = I[keep], C[keep], K[keep]; r = ranges(I, C, K); S = score(I, K); px = 768; im, xs, ys = roll(d); ys = ys[keep]
    pages = [jpg(np.asarray(Image.fromarray(paint(i, c, k, r)).resize((px, px), Image.LANCZOS))) for i, c, k in zip(I, C, K)]
    data = dict(pages=pages, slice=jpg(np.asarray(im), 88), deep=im.height, wide=im.width, x=[round(float(x), 1) for x in xs], lines=[[round(float(v), 1) for v in l] for l in ys], score=S.round(4).tolist(), start=int(S.argmax()), name="PHerc. " + str(d["scroll"])[5:].lstrip("0"), links=[a.split("=", 1) for a in sys.argv[2:]])
    h = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "view.html")).read().replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))); open(out + "/index.html", "w").write(h); print(len(pages), "pages,", len(h) // 1000, "KB, most ink on page", data["start"] + 1)


if __name__ == "__main__": main()
