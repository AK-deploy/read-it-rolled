This folder is a copy of parts of [yupengtang/vesuvius-3d-ink](https://github.com/yupengtang/vesuvius-3d-ink) at `ed4f05e`, MIT (`LICENSE`).

Changed in `ink3d_lift.py` only:

- the main direction of the sheets is computed in closed form instead of by `torch.linalg.eigh`, which asked for 66 GB on a T4 with torch 2.14;
- half precision falls back to float16 on GPUs without bfloat16.
