"""figure.py OUT_DIR SHEET PICTURE.png: the roll, the page that leaf.py found in it, and the same sheet labelled by hand."""
import sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
from view import paint, ranges, stretch, PAPER, DARK
BG, TEXT, LINE = (20, 19, 18), (236, 226, 204), (255, 90, 54)


def font(n):
    for f in ("/System/Library/Fonts/Supplemental/Iowan Old Style.ttc", "/System/Library/Fonts/Palatino.ttc", "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", "DejaVuSerif.ttf"):
        try: return ImageFont.truetype(f, n)
        except OSError: pass
    return ImageFont.load_default(n)


def main():
    out, w, pic = sys.argv[1:4]; d, c = np.load(out + "/pages.npz"), np.load(f"{out}/check_{w}.npz"); I, C, K, sl = d["ink"], d["ct"], d["ok"], d["slice"]; b = int(c["page"]); P = 760; G = 28; W = 2 * P + 3 * G; sh = round((W - 2 * G) * sl.shape[0] / sl.shape[1]); im = Image.new("RGB", (W, sh + P + 3 * G + 2 * 44), BG); dr = ImageDraw.Draw(im); f = font(26)
    roll = Image.fromarray((stretch(sl, *np.percentile(sl[sl > 0], (1, 99.7))) * 255).astype(np.uint8)).convert("RGB").resize((W - 2 * G, sh), Image.LANCZOS); k = (W - 2 * G) / sl.shape[1]; L = [((j * 8 + 4) * k, (h + sl.shape[0] / 2) * k) for j, h in enumerate(d["lines"][b])]; ImageDraw.Draw(roll).line(L, fill=LINE, width=4, joint="curve")
    dr.text((G, 12), f"Inside the roll, {str(d['scroll'])[:5]}. {str(d['scroll'])[5:].lstrip('0')}", font=f, fill=TEXT); im.paste(roll, (G, 44 + G // 2)); y = 44 + G // 2 + sh + 10
    lab = np.where(c["have"][..., None], np.where(c["label"][..., None] > 127, DARK, PAPER), (60, 58, 55)).astype(np.uint8)
    for n, (t, a) in enumerate((("The orange sheet, flat, never traced", paint(I[b], C[b], K[b], ranges(I, C, K))), ("The same sheet, traced and labelled by hand", lab))): x = G + n * (P + G); dr.text((x, y), t, font=f, fill=TEXT); im.paste(Image.fromarray(a).resize((P, P), Image.LANCZOS), (x, y + 40))
    im.crop((0, 0, W, y + 40 + P + G)).save(pic, optimize=True)


if __name__ == "__main__": main()
