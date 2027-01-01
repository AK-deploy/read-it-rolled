"""export.py TUNED.pth OUT.pth: half-precision copy of the reader for release, and its SHA-256"""
import sys, hashlib, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=True); ck["model"] = {k: v.half() if v.is_floating_point() else v for k, v in ck["model"].items()}; torch.save(ck, sys.argv[2])
b = open(sys.argv[2], "rb").read(); print(len(b), hashlib.sha256(b).hexdigest())
