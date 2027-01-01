# Read It Rolled: leaf through a closed Herculaneum scroll

Pick a point inside a rolled scroll. Get the sheets around it as flat pages, with their ink. Nobody has to trace a sheet first.

![The roll edge-on, one sheet flattened by the program, and the same sheet labelled by hand](docs/PHerc0841-896.png)

## Try it

- **[Leaf through two closed scrolls](https://read-it-rolled.pages.dev)**, 60 pages each, with a wipe to the hand label on four of them
- **[Open your own point on a free GPU](https://colab.research.google.com/github/AK-deploy/read-it-rolled/blob/main/Read_It_Rolled.ipynb)** (Colab, T4)

```bash
pip install -r requirements.txt
python leaf.py PHerc1447 13560 2616 2928 --out pages     # scroll, then z y x in voxels of its public scan
python view.py pages                                     # writes pages/index.html, a page-turner for all 60 pages
```

For ink on the scan's own voxels, over a whole scroll or a part of it, without pages: `python volume.py PHerc1447 ink.zarr --z 13440:13696`.

Needs an NVIDIA GPU with 16 GB. The scan, the networks (1.1 GB) and the centre line are fetched as needed. 14 scrolls are listed in [scrolls.json](scrolls.json).

## What was measured

Two slabs of 1024 × 1024 × 192 voxels (about 9 × 9 × 1.7 mm), held against four sheets that people had traced and labelled by hand. The program never loads those sheets; they only pick which of its 60 pages to compare.

| Scroll | Traced sheet | Share of our page it crosses | Median distance | Within 4 voxels | Ink against the label (AUC) |
|---|---|---|---|---|---|
| PHerc. 1447 | w058 | 88% | 1.3 voxels | 93% | 0.88 |
| PHerc. 1447 | w060 | 59% | 1.2 voxels | 87% | 0.91 |
| PHerc. 841 | …896 | 32% | 2.0 voxels | 71% | 0.81 |
| PHerc. 841 | …405 | 27% | 2.9 voxels | 57% | 0.93 |

One voxel is 8.64 µm in PHerc. 1447 and 9.37 µm in PHerc. 841. One slab took 5 to 6 minutes on a free Colab T4, after the downloads. To repeat a row: `python check_page.py pages w058`. More pictures: [w058](docs/PHerc1447-w058.png), [the weakest sheet, …405](docs/PHerc0841-405.png).

[METHOD.md](METHOD.md) has the steps, what each part was worth, what is borrowed and from whom, and an idea that failed.

## What it cannot do

- It gives letter shapes, not a text. Nobody who reads Greek papyri has looked at these pages.
- On the weakest sheet, 43% of the area compared lies more than 4 voxels off, and there the page may show ink from a neighbouring sheet. An earlier run that differed only in reading mirrored letters had 21% there, so a small change can move a page.
- Only two scrolls were checked, at one point each, chosen because traced sheets exist there. We also adjusted the method while checking it on these four sheets, so a new place may do worse. The other 12 scrolls are untested.
- The notebook's commands were run on a fresh Colab T4. The notebook itself has not been clicked through.

Made by Asish Kumar and Akash Kumar with an AI assistant (Claude) writing code and text. Code: [MIT](LICENSE); `lift/` and `crushed/` carry their own licences.
