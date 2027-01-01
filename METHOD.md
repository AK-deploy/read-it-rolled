# How it works

## From a closed roll to pages

Input: a scroll's public CT volume, its public centre line, and one point inside it.

1. **Take a slab.** 1024 × 1024 voxels along the sheets and 192 through them (about 9 × 9 × 1.7 mm), bent around the scroll's centre line, so that a round roll already starts nearly flat. 49 overlapping cubes of 256³ cover it.
2. **Find the layers.** In every cube, the m7 network of ScrollPrize/villa marks papyrus surfaces. Gradients of the CT and of that mark give each spot a direction.
3. **Read the ink in each cube.** Surfaces are bent to follow those directions, and around each one 17 CT layers go to the ink reader argus-v3. The answers go back to the cube's voxels. No cube sees another one.
4. **Flatten the whole slab at once.** Three steps, each starting from the last one's result:
   - follow the local directions;
   - press the slab, measure the directions again, this time over a wide flat window, and correct;
   - cut the pressed slab into columns (32, then 16 voxels wide), slide every column up and down against its neighbours until their layers line up, and correct. Four rounds.

   Each step is one least-squares problem for the height of every depth, and depths are kept from crossing.
5. **Turn the pages.** Every third depth becomes a flat picture of ink and papyrus.

The last part of step 4 is what makes wide pages work. Local directions alone drift: a small error in tilt adds up over a thousand voxels until the page slides onto the next sheet. Matching columns measures the shift itself, so the error does not add up in the same way. Seismic maps of rock layers are flattened with the same idea.

## What is borrowed

| Part | From |
|---|---|
| Reading ink on guessed surfaces inside one cube (step 3) | [yupengtang/vesuvius-3d-ink](https://github.com/yupengtang/vesuvius-3d-ink), MIT |
| m7 surface directions for crushed papyrus | [xThreeh/crushed-ink](https://github.com/xThreeh/crushed-ink), MIT; the m7 network is from [ScrollPrize/villa](https://github.com/ScrollPrize/villa) |
| Pressing a cube and measuring its directions a second time | [ameyatanikella/vesuvius-3d-ink](https://github.com/ameyatanikella/vesuvius-3d-ink) and phantom755/papyrus-ink-3d did it first |
| The ink reader | [argus-v3](https://huggingface.co/ruiconte/argus-v3) by ruiconte, MIT, built on reader-v3 by Domenico Russo |
| Centre lines | `lift/umbilicus/`, CC BY-NC 4.0, as shipped by yupengtang |
| Labels used to check | YoussefMoNader (PHerc. 1447) and the Vesuvius Challenge open data (PHerc. 841) |

New here: the bent slab, flattening a whole slab of sheets together, sliding columns, and the page viewer.

## The check

`check_page.py` loads a sheet that people traced and labelled by hand, after the pages are finished. It finds the page that lies closest to that sheet, measures the distance between the two, and scores the page's ink against the label. The traced sheet chooses which page to score and nothing else.

## A try that failed

We also taught the reader on the crooked surfaces that step 3 guesses (`lab/pairs.py`, `lab/tune.py`; 683 cubes of four other scrolls, listed in `lab/training_regions.json`). On 50 test cubes of PHerc. 841 and 1447 it read worse than argus-v3: mean AUC 0.827 against 0.845, 95% range of the change −0.035 to −0.003. It is not used.
