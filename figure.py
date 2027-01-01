"""figure.py SHOW.npz OUT.png "title" key=caption ...: the picture in the README, from the arrays show.py saved"""
import sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
INK, PAPER, GREY = (24, 22, 20), (246, 243, 236), (128, 120, 108)


def font(n, bold=False):
    for f, i in (("/System/Library/Fonts/Avenir Next.ttc", 0 if bold else 5), ("DejaVuSans.ttf", 0)):
        try: return ImageFont.truetype(f, n, index=i)
        except OSError: pass
    return ImageFont.load_default(n)


def panel(d, key):
    """readers: one stretch for every reader, 2nd to 98th percentile of its own map, dark ink on light paper; the mask only limits the label"""
    a = d[key].astype(np.float32)
    if key == "CT": lo, hi = np.percentile(a[a > 0], (2, 98)); g = np.clip((a - lo) / (hi - lo), 0, 1); return Image.fromarray((g * 255).astype(np.uint8)).convert("RGB")
    if key == "label": g = (a > 127).astype(np.float32); off = d["mask"] == 0
    else: lo, hi = np.percentile(a[a > 0], (2, 98)); g = np.clip((a - lo) / (hi - lo), 0, 1); off = a == 0
    c = np.array(PAPER) * (1 - g[..., None]) + np.array(INK) * g[..., None]; c[off] = (222, 217, 206); return Image.fromarray(c.astype(np.uint8))


def main():
    d = np.load(sys.argv[1]); caps = [a.split("=", 1) for a in sys.argv[4:]]; S, M, G = 560, 44, 22; W = 2 * M + len(caps) * S + (len(caps) - 1) * G; im = Image.new("RGB", (W, S + 150 + M), "white"); t = ImageDraw.Draw(im); t.text((M, 28), sys.argv[3], font=font(34, True), fill=INK)
    for i, (k, c) in enumerate(caps): x = M + i * (S + G); p = panel(d, k); im.paste(p.resize((S, round(S * p.height / p.width)), Image.LANCZOS), (x, 92)); t.text((x, 92 + S + 14), c, font=font(24), fill=GREY)
    im.save(sys.argv[2], optimize=True)


if __name__ == "__main__": main()
