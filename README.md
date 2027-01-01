# Read It Rolled: leaf through a closed Herculaneum scroll

Pick a point inside a rolled scroll. Get the sheets around it as flat pages, with their ink. Nobody has to trace a sheet first.

![The roll edge-on, one sheet flattened by the program, and the same sheet labelled by hand](docs/PHerc0841-896.png)

## Try it

- **[Leaf through two closed scrolls](https://read-it-rolled.pages.dev)**, 180 pages, with a wipe to the hand label on four of them
- **[Two sheets from the part the 3D ink prize judges](https://read-it-rolled.pages.dev/1447-top/)**, PHerc. 1447, pages 34 and 44
- **[Open your own point on a free GPU](https://colab.research.google.com/github/AK-deploy/read-it-rolled/blob/main/Read_It_Rolled.ipynb)** (Colab, T4)

```bash
pip install -r requirements.txt
python leaf.py PHerc1447 13560 2616 2928 --out pages     # scroll, then z y x in voxels of its public scan
python view.py pages                                     # writes pages/index.html, a page-turner for all 60 pages
```

For ink on the scan's own voxels, over a whole scroll or a part of it, without pages: `python volume.py PHerc1447 ink.zarr --z 13440:13696`. That is our entry for the 3D Ink Detection Prize: [INK3D.md](INK3D.md).

Needs an NVIDIA GPU with 16 GB. The scan, the networks (1.1 GB) and the centre line are fetched as needed. 14 scrolls are listed in [scrolls.json](scrolls.json).

## What was measured

Two slabs of 1024 × 1024 × 192 voxels (about 9 × 9 × 1.7 mm), held against four sheets that people had traced and labelled by hand. The program never loads those sheets; they only pick which of its 60 pages to compare.

| Scroll | Traced sheet | Share of our page it crosses | Median distance | Within 4 voxels | Ink against the label (AUC) |
|---|---|---|---|---|---|
| PHerc. 1447 | w058 | 88% | 1.2 voxels | 93% | 0.88 |
| PHerc. 1447 | w060 | 59% | 1.3 voxels | 87% | 0.92 |
| PHerc. 841 | …896 | 32% | 2.0 voxels | 73% | 0.81 |
| PHerc. 841 | …405 | 27% | 2.3 voxels | 76% | 0.93 |

One voxel is 8.64 µm in PHerc. 1447 and 9.37 µm in PHerc. 841. One slab took under 4 minutes on a free Colab T4, scan download included. To repeat a row: `python check_page.py pages w058`. More pictures: [w058](docs/PHerc1447-w058.png), […405](docs/PHerc0841-405.png).

[METHOD.md](METHOD.md) has the steps, what each part was worth, what is borrowed and from whom, and the ideas that failed.

## What it cannot do

- It gives letter shapes, not a text. Nobody who reads Greek papyri has looked at these pages.
- On the weakest sheet, …896, 27% of the area compared lies more than 4 voxels off, and there the page may show ink from a neighbouring sheet. Small changes to the code moved sheet …405 between 57% and 79%.
- On crushed papyrus it can fail. At one point of PHerc. 358 (10511 3283 2427), on a sheet where [the Greek Library Team](https://github.com/l-pommeret/PHerc0358-first-letters) found letters, our pages show blots.
- Only two scrolls were measured with pages, at one point each, chosen because traced sheets exist there. We also adjusted the method while checking it on these four sheets, so a new place may do worse.
- The notebook's commands were run on a fresh Colab T4. The notebook itself has not been clicked through.

**Correction, 1 January 2027.** Our December entry said that the public scans are left-handed and that the lift we started from shows its reader mirrored letters. That was wrong. It turns them by 180 degrees, which its reader allows for. [METHOD.md](METHOD.md) has the check.

Made by Asish Kumar and Akash Kumar with an AI assistant (Claude) writing code and text. Code: [MIT](LICENSE); `lift/` and `crushed/` carry their own licences.
