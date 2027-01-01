# Read It Rolled: leaf through a closed Herculaneum scroll

Pick a point inside a rolled scroll. Get the sheets around it as flat pages, with their ink. Nobody has to trace a sheet first.

![The roll edge-on, one sheet flattened by the program, and the same sheet labelled by hand](docs/PHerc1447.png)

## Try it

- **[Turn the pages in your browser](https://read-it-rolled.pages.dev)**
- **[Open your own point on a free GPU](https://colab.research.google.com/github/AK-deploy/read-it-rolled/blob/main/Read_It_Rolled.ipynb)** (Colab, T4)

```bash
pip install -r requirements.txt
python leaf.py PHerc1447 13560 2616 2928 --out pages     # scroll, then z y x in voxels of its public scan
python view.py pages                                     # writes pages/index.html
```

Needs a 16 GB NVIDIA GPU. The scan, the networks and the centre line are fetched as needed.

## What was measured

TABLE

[METHOD.md](METHOD.md) explains the steps, what is borrowed and from whom, and one idea that failed.

## What it cannot do

LIMITS
