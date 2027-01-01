"""figure.py OUT_DIR SHEET PICTURE.png: the roll, the page that leaf.py found in it, and the same sheet labelled by hand.
figure.py OUT_DIR PAGE,PAGE PICTURE.png: the roll and two of its pages."""
import sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
from view import paint, ranges, roll, PAPER, DARK
BG, TEXT, LINE, LINE2 = (20, 19, 18), (236, 226, 204), (255, 90, 54), (96, 178, 255)


def font(n):
    for f in ("/System/Library/Fonts/Supplemental/Iowan Old Style.ttc", "/System/Library/Fonts/Palatino.ttc", "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", "DejaVuSerif.ttf"):
        try: return ImageFont.truetype(f, n)
        except OSError: pass
    return ImageFont.load_default(n)


def main():
    out, w, pic = sys.argv[1:4]; d = np.load(out + "/pages.npz"); I, C, K = d["ink"], d["ct"], d["ok"]; two = [int(v) - 1 for v in w.split(",")] if "," in w else None; c = None if two else np.load(f"{out}/check_{w}.npz"); b = two[0] if two else int(c["page"]); P = 760; G = 28; W = 2 * P + 3 * G; strip, xs, ys = roll(d, W - 2 * G); sh = strip.height; im = Image.new("RGB", (W, sh + P + 3 * G + 2 * 44), BG); dr = ImageDraw.Draw(im); f = font(26)
    strip = strip.convert("RGB")
    for q, k in zip(two or [b], (LINE, LINE2)): ImageDraw.Draw(strip).line(list(zip(xs.tolist(), ys[q].tolist())), fill=k, width=4, joint="curve")
    dr.text((G, 12), f"Inside the roll, {str(d['scroll'])[:5]}. {str(d['scroll'])[5:].lstrip('0')}", font=f, fill=TEXT); im.paste(strip, (G, 44 + G // 2)); y = 44 + G // 2 + sh + 10
    page = lambda q: paint(I[q], C[q], K[q], ranges(I, C, K))
    if two: show = (("The orange sheet, flat, never traced", page(two[0])), ("The blue sheet, flat, never traced", page(two[1])))
    else: show = (("The orange sheet, flat, never traced", page(b)), ("The same sheet, traced and labelled by hand", np.where(c["have"][..., None], np.where(c["label"][..., None] > 127, DARK, PAPER), (60, 58, 55)).astype(np.uint8)))
    for n, (t, a) in enumerate(show): x = G + n * (P + G); dr.text((x, y), t, font=f, fill=TEXT); im.paste(Image.fromarray(a).resize((P, P), Image.LANCZOS), (x, y + 40))
    im.crop((0, 0, W, y + 40 + P + G)).save(pic, optimize=True)


if __name__ == "__main__": main()
