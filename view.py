"""view.py OUT_DIR [LABEL]: turns the pages leaf.py saved into one file, OUT_DIR/index.html, that opens without a server."""
import sys, io, json, base64, numpy as np
from PIL import Image


def jpg(a, q=82): b = io.BytesIO(); Image.fromarray(a).save(b, "JPEG", quality=q); return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def stretch(a, lo, hi): return (np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)


def score(ink, ok):
    """how much of a page stands out as ink: share of its pixels far above the block's own blank papyrus"""
    v = ink[ok]; b = np.median(v); s = np.percentile(v, 99.5); return [float(((i > (b + s) / 2) & o).sum() / max(o.sum(), 1)) if o.mean() > .25 else 0. for i, o in zip(ink, ok)]


def main():
    out = sys.argv[1]; d = np.load(out + "/pages.npz"); I, C, K, Ln = d["ink"], d["ct"], d["ok"], d["lines"]; keep = [i for i in range(len(I)) if K[i].mean() > .25]; I, C, K, Ln, D = (a[keep] for a in (I, C, K, Ln, d["depth"])); v = I[K]; lo, hi = np.percentile(v, (30, 99.7)); cv = C[K]; clo, chi = np.percentile(cv, (1, 99.5)); S = score(I, K)
    pages = []
    for i in range(len(I)):
        k = stretch(I[i], lo, hi) / 255.; c = stretch(C[i], clo, chi) / 255.; paper = np.array([233, 223, 201.]); dark = np.array([26, 20, 17.]); im = (paper * (1 - k[..., None]) + dark * k[..., None]) * (.86 + .14 * c[..., None]); im[~K[i]] = (18, 17, 16); pages.append(jpg(im.astype(np.uint8)))
    sl = stretch(d["slice"], *np.percentile(d["slice"][d["slice"] > 0], (1, 99.7))); L = [[[round(float(x), 1), round(float(y), 1)] if np.isfinite(x) and np.isfinite(y) else None for y, x in l] for l in Ln]; st = d["start"]; data = dict(pages=pages, slice=jpg(sl, 88), lines=L, score=[round(s, 4) for s in S], size=int(sl.shape[0]), start=int(np.argmax(S)), name=sys.argv[2] if len(sys.argv) > 2 else str(d["scroll"]).replace("PHerc", "PHerc. ").replace(". 0", ". "), at=[int(x) + sl.shape[0] // 2 for x in st])
    html = open(__file__.replace("view.py", "view.html")).read().replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))); open(out + "/index.html", "w").write(html); print(len(pages), "pages", len(html) // 1000, "KB; most ink on page", data["start"] + 1)


if __name__ == "__main__": main()
