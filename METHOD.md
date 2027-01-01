# How it works

## Reading one cube

Input: one 256³ cube of CT (2.2 to 2.4 mm a side) and the direction from the scroll's centre line to the cube. Nothing else.

1. The layers of papyrus give every spot a local direction (structure tensor).
2. Up to 49 curved surfaces, 4 voxels apart, are bent to follow those directions. None of them was traced by anybody.
3. Around each surface, 17 CT layers go to a 2D ink reader, once upright and once turned by 180°.
4. The answers are written back to the voxels between the surfaces.
5. Overlapping cubes are averaged with a Gaussian window.

Steps 1 to 5 are [yupengtang/vesuvius-3d-ink](https://github.com/yupengtang/vesuvius-3d-ink). What is new here is the reader in step 3.

## Teaching the reader

Public readers learned from sheets that were traced with care. Here they are handed a surface that a program guessed: tilted, a few voxels off, sometimes sliding onto the next sheet. So we teach the reader on exactly those surfaces.

- **Question.** The 17 layers on a surface that step 2 guessed inside a random cube.
- **Answer.** What three public readers (argus-v3, reader-v3, reader-v4) say on average about the same spot on the traced sheet. Their maps are in the open data. Each map is stretched first so that its blank papyrus is 0 and its clear ink is 1. Where the three disagree, the spot counts less.
- **Depth.** The answer fades from full at 4 voxels off the traced sheet to zero at 8, so that ink belongs to one sheet.
- **Which side.** Each traced sheet can face either way. The program reads it both ways with argus-v3, keeps the side that matches the published map, and drops the segment when the match is weak.
- **Start.** argus-v3. A light pull keeps the weights near it.

`pairs.py` makes the questions and answers, `tune.py` teaches, `quick.py` tests, `show.py` draws.

No letter, label or transcription made by hand was used for teaching. The three teachers did learn from hand labels; their cards list them.
