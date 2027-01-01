# Ink in 3D, one cube at a time

Entry for the Vesuvius Challenge 3D Ink Detection Prize. Input: a scroll's public CT volume and its centre line. Output: a zarr of ink probability on the same voxel grid.

```bash
pip install -r requirements.txt
python volume.py PHerc1447 ink.zarr --z 16198:          # the judged third; any range a:b works, and --y, --x
python volume.py PHerc1447 ink.zarr --z 16198: --shard 0/4     # one of four processes; all write into the same output
```

`ink.zarr/0` is uint8, 255 × probability, 0 where the scan is empty or outside the range asked for. Start the same command again to continue a stopped run. 14 scrolls are listed in [scrolls.json](scrolls.json), the 13 judged ones among them. Preferred rendering: the mean of the five voxels from −2 to +2 around the recto.

## What happens in a cube

1. **Mark the papyrus.** The m7 network of ScrollPrize/villa marks papyrus surfaces in the cube, at half resolution.
2. **Find directions.** The gradients of that mark say which way the sheets run at every spot.
3. **Bend surfaces.** A stack of surfaces, 4 voxels apart, is bent to follow the directions. The cube is then pressed flat along them, the directions are measured again with a window that is wide along the sheets and thin across them, and the surfaces are corrected.
4. **Read.** Around each surface 17 CT layers go to the ink reader argus-v3, once upright and once turned by 180 degrees. The two answers are averaged.
5. **Put it back.** The answers return to the cube's own voxels.

Steps 3 to 5 in their first form, the sweep over the scroll and the centre lines are [yupengtang's](https://github.com/yupengtang/vesuvius-3d-ink). Taking the directions from m7 comes from [xThreeh](https://github.com/xThreeh/crushed-ink). Looking a second time at the pressed cube was published first by [ameyatanikella](https://github.com/ameyatanikella/vesuvius-3d-ink) and [phantom755](https://github.com/phantom755/papyrus-ink-3d). Ours is the correction for thin layers in step 2, and putting these together. [METHOD.md](METHOD.md) has the full list of what is borrowed.

## The rules, and where they are met

| Rule | Here |
|---|---|
| One crop of at most 2.5 mm a side | 256³ voxels, 2.40 mm at 9.362 µm and 2.21 mm at 8.64 µm. `volume.py` stops if a cube would be larger |
| Nothing from outside the crop | Surfaces, normalisation and ink are computed from the cube alone (`Cube.one` in `volume.py`) |
| Exception 1, the centre line | It gives one direction a cube: which side of the sheets faces outwards. Files in `lift/umbilicus/` |
| Exception 2, blending | Gaussian average of overlapping cubes (`run` in `lift/ink3d_volume.py`) |
| The same for every scroll | Weights, cube size, overlap and windows are fixed in the code, and the output's metadata stores them. `--surfaces` and `--passes` exist for comparisons; the entry is the default |
| No training on the judged thirds | We trained nothing. See below |

## Training data

Both networks are public checkpoints, used as released. The program checks their SHA-256 when it downloads them.

| Weight | Does | Trained by its author on | SHA-256 |
|---|---|---|---|
| [argus-v3](https://huggingface.co/ruiconte/argus-v3), MIT | reads ink | the regions listed below; an average of four fine-tunes of reader-v3, which the rules allow by name | `2d887d2b…089bbe3` |
| [surface_m7_nnunet](https://huggingface.co/scrollprize/surface_m7_nnunet), Apache-2.0 | marks papyrus | the organisers' surface data; the rules allow it by name | `17465b77…5da7d7e` |

[training_regions.csv](training_regions.csv) lists the 99 regions behind the ink readers with their volume and their extent in z, y and x. yupengtang compiled it from the authors' model cards and configurations. They come from PHerc0009B, 0139, 0172, 0343P, 0500P2, 0814, 1667 and Paris 4. None of these is a judged scroll.

Training code and labels, as their authors published them:

- argus-v3: [ruiconte/ink-swarm](https://github.com/ruiconte/ink-swarm)
- reader-v3, which it starts from: [code](https://github.com/DomRusso2/reader-v3), with `ink-detection/` of [ScrollPrize/villa](https://github.com/ScrollPrize/villa)
- labels: [reader-v2-labels](https://huggingface.co/datasets/domenicor046/reader-v2-labels), [ink9um-dense-labels](https://huggingface.co/domenicor046/ink9um-dense-labels), [ink_9um](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um)

## What was measured

**One cube at a time.** Ink at points of 12 sheets that people traced and labelled, each point read from a single cube, without blending. The traced sheets are used for scoring only. AUC, mean over the sheets of a scroll:

| Setting | PHerc. 841 | PHerc. 846A, crushed | PHerc. 1447 | Mean |
|---|---|---|---|---|
| **This entry** | 0.887 | 0.721 | 0.790 | **0.800** |
| m7 in 8 overlapping windows, as in crushed-ink | 0.888 | 0.706 | 0.792 | 0.795 |
| Directions from the CT, without m7 | 0.871 | 0.640 | 0.783 | 0.765 |

72 cubes, 473,801 points for the first two rows and 473,728 for the third. The first two differ by 0.004 with a 95% range of −0.006 to +0.015, so the whole-cube pass is there for speed: m7 takes 0.9 s instead of 3. m7 against the CT alone is a real gain, 0.030 with a range of 0.017 to 0.051.

**How settings were chosen.** On one set of 72 cubes (seed 11), then checked on 72 fresh ones (seed 12, the table above). Two ideas that looked good on the first set were dropped after the second:

| Idea | First set | Fresh set |
|---|---|---|
| Directions from CT and m7 together | +0.011, with the letters still mirrored by mistake | −0.004 (−0.016 to +0.010) |
| Reading mirrored letters as well, for twice the reading time | +0.003 | +0.006 (−0.0001 to +0.010) |

Repeat it with `python lab/settings.py OUT.npz 6 12 --few` and `--ways`. The labels are public: YoussefMoNader's for PHerc. 1447, the Vesuvius Challenge open data for PHerc. 841, and jeff-j-chen's [HercUeNet](https://github.com/jeff-j-chen/HercUeNet) for PHerc. 846A. The last ones first need `bench/clean/build_846a.py` from [ToukoUrsin/ink3d](https://github.com/ToukoUrsin/ink3d), written into `cache/846a`.

**Blended and seen as pages.** `leaf.py` reads each cube the same way and averages overlapping cubes with a Gaussian window too. It lays its cubes along the sheets, then flattens the result into pages:

| Scroll | Traced sheet | Share of our page it crosses | Median distance | Within 4 voxels | AUC |
|---|---|---|---|---|---|
| PHerc. 1447 | w058 | 88% | 1.2 voxels | 93% | 0.88 |
| PHerc. 1447 | w060 | 59% | 1.3 voxels | 87% | 0.92 |
| PHerc. 841 | …896 | 32% | 2.0 voxels | 73% | 0.81 |
| PHerc. 841 | …405 | 27% | 2.3 voxels | 76% | 0.93 |

**Inside a judged third.** PHerc. 1447 around z, y, x = 17800, 4380, 2590. Two neighbouring sheets carry different strokes: a T with a foot and a second upright on one, a slanted stroke that meets a round one on the other.

![Two sheets of PHerc. 1447 in the judged third, with their place in the roll](docs/PHerc1447-top.png)

We looked here because [ameyatanikella](https://github.com/ameyatanikella/vesuvius-3d-ink/blob/main/docs/VALIDATION.md#letters-in-a-reserved-region) reported these letters first, with another detector that uses reader-v3 and reader-v4. Ours shows the same strokes on the same two sheets, the same way round. Our reader was itself tuned from reader-v3, so this is agreement, not proof. To leaf through the 60 pages: [read-it-rolled.pages.dev/1447-top](https://read-it-rolled.pages.dev/1447-top/).

## What it cannot do

- No line of ten letters has been read in a judged third, by us or by anyone we know of.
- It is slow: 3.4 seconds a cube on a free Colab T4, measured on 48 cubes of PHerc. 1447. At that speed a judged third takes 29 hours (PHerc. 826, 30,304 cubes) to 104 hours (PHerc. 800, 109,516 cubes), and all 13 take about 715. `--shard` splits the work over several GPUs. We have run it on small blocks only, never on a whole third.
- PHerc. 841, 846A and 1447 are the only scrolls with hand labels here, and every setting was chosen on them. For the other 12 judged scrolls we found no public hand labels to measure on.
- Where sheets touch, a surface can slip to its neighbour, and ink then lands on the wrong sheet. On sheet …896 of PHerc. 841, 27% of the area compared is more than 4 voxels off.
- Crushed papyrus is hard. At one point in the judged third of PHerc. 358 (10511 3283 2427), on a sheet where [the Greek Library Team](https://github.com/l-pommeret/PHerc0358-first-letters) found letters, our pages show blots.
