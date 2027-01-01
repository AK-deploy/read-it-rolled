# How it works

## From a closed roll to pages

Input: a scroll's public CT volume, its public centre line, and one point inside it.

1. **Bend a slab to the papyrus.** At half resolution the program turns a box to face the sheets at the chosen point and follows one sheet across it. The box takes that shape: 1024 × 1024 voxels along the sheets and 192 through them, about 9 × 9 × 1.7 mm. 49 overlapping cubes of 256³ cover it.
2. **Find the layers.** In every cube, the m7 network of ScrollPrize/villa marks papyrus surfaces. Gradients of the CT and of that mark give each spot a direction.
3. **Read the ink in each cube.** Surfaces are bent to follow those directions, and around each one 17 CT layers go to the ink reader argus-v3. The answers go back to the cube's voxels. No cube sees another one.
4. **Flatten the whole slab at once.** One least-squares problem finds the height of every depth, and depths may not cross. It is solved for the local directions, then again on the flattened slab with a wider, flatter window. Then the slab is cut into columns, and every column slides against its neighbours until their layers line up, four rounds. Maps of rock layers are flattened the same way.
5. **Turn the pages.** Every third depth becomes a flat picture of ink and papyrus.

## What each part was worth

- **Bending the slab.** A straight slab held 66% of the page on winding w058 of PHerc. 1447, and a slab bent around the scroll's centre line held 32%, because that roll is squashed. The slab that follows the papyrus holds 88%.
- **Slopes of thin layers.** A plain central difference makes close layers look steeper than they are: on made-up layers 12 voxels apart, a slope of 0.20 was measured as 0.238. Smoothing across the gradient direction (1/6, 4/6, 1/6) gives 0.201. The lift we started from has the same bias, 0.238 in the same test.
- **Sliding columns.** Little. Without it, the share of the page within 4 voxels of the traced sheet changed from 93, 87, 73 and 79% to 91, 85, 76 and 77%. Both sets come from earlier runs that read mirrored letters.
- **Letters the right way round.** The public scans are left-handed (x right, y down, z up), so the lift we started from shows its reader mirrored letters, and our first pages were mirrored too. Unmirrored, argus-v3 goes from a mean AUC of 0.826 to 0.834 on 70 cubes of PHerc. 841 and 1447, and is better on each of the 5 sheets tested. The 95% range of the change, −0.003 to +0.018, still includes zero. The reader argus-v3-rot moves the same way, 0.824 to 0.832. On the four checked pages the ink AUC went from 0.883, 0.917, 0.797 and 0.924 to 0.883, 0.908, 0.807 and 0.930. Nothing else in the code changed between those runs, yet sheet …405 went from 79% within 4 voxels to 57%. We do not know why.

## What is borrowed

| Part | From |
|---|---|
| Reading ink on guessed surfaces inside one cube (step 3) | [yupengtang/vesuvius-3d-ink](https://github.com/yupengtang/vesuvius-3d-ink), MIT |
| m7 surface directions for crushed papyrus | [xThreeh/crushed-ink](https://github.com/xThreeh/crushed-ink), MIT; the m7 network is from [ScrollPrize/villa](https://github.com/ScrollPrize/villa) |
| Pressing a cube and measuring its directions a second time | [ameyatanikella/vesuvius-3d-ink](https://github.com/ameyatanikella/vesuvius-3d-ink) and [phantom755/papyrus-ink-3d](https://github.com/phantom755/papyrus-ink-3d) did it first |
| The ink reader | [argus-v3](https://huggingface.co/ruiconte/argus-v3) by ruiconte, MIT, built on reader-v3 by Domenico Russo |
| Centre lines | `lift/umbilicus/`, CC BY-NC 4.0, as shipped by yupengtang |
| Labels used to check | YoussefMoNader (PHerc. 1447) and the Vesuvius Challenge open data (PHerc. 841) |

Ours: the slab that follows the papyrus, flattening all its sheets together, the slope correction, the way round of the letters, and the page viewer.

## The check

`check_page.py` loads a sheet that people traced and labelled by hand, after the pages are finished. It finds the page that lies closest to that sheet, measures the distance between the two, and scores the page's ink against the label. The traced sheet chooses which page to score and nothing else.

## A try that failed

We also taught the reader on the crooked surfaces that step 3 guesses (`lab/pairs.py`, `lab/tune.py`; 683 cubes of four other scrolls, listed in `lab/training_regions.json`). On 50 test cubes of PHerc. 841 and 1447 it read worse than argus-v3: mean AUC 0.827 against 0.845, 95% range of the change −0.035 to −0.003. It is not used.

Reading the ink on the finished flat page (`--quick`) saves time but was less exact. At one spot of PHerc. 1447, in two differently shaped slabs, its AUC was 0.843 against 0.884, and 0.706 against 0.783.
