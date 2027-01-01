"""read_scroll.py SCROLL OUT.zarr [--z a:b] [--y a:b] [--x a:b] [--shard i/n]: 3D ink of a rolled scroll, one crop at a time.

SCROLL is a name in scrolls.json; for another scan use lift/ink3d_volume.py directly. Without --z the last third of the scroll is read,
which is the part the 3D ink prize is judged on. OUT.zarr has the size of the scan and holds round(255 * ink). Start the same command
again to go on after a stop. Every setting is fixed and the same for all scrolls."""
import argparse, hashlib, json, os, subprocess, sys, urllib.request
ROOT = os.path.dirname(os.path.abspath(__file__)); W = f"{ROOT}/weights/read-it-rolled.pth"


def weights():
    info = json.load(open(f"{ROOT}/weights.json"))
    if not os.path.exists(W): os.makedirs(f"{ROOT}/weights", exist_ok=True); print("downloading the reader"); urllib.request.urlretrieve(info["url"], W + ".part"); os.replace(W + ".part", W)
    if hashlib.sha256(open(W, "rb").read()).hexdigest() != info["sha256"]: sys.exit(f"{W} is not the released file; delete it and try again")
    return W


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("scroll"); ap.add_argument("out")
    for k in "zyx": ap.add_argument("--" + k, default="")
    ap.add_argument("--shard", default="0/1"); a = ap.parse_args(); S = json.load(open(f"{ROOT}/scrolls.json"))
    if a.scroll not in S: sys.exit("known scrolls: " + " ".join(S))
    s = S[a.scroll]; z = a.z or (f"{s['reserved_from']}:" if s["reserved_from"] else "")
    sys.exit(subprocess.call([sys.executable, f"{ROOT}/lift/ink3d_volume.py", s["volume"], f"{ROOT}/lift/umbilicus/umb_{a.scroll}.json", a.out, "--reader", weights(), "--um", str(s["um"]), "--z", z, "--y", a.y, "--x", a.x, "--shard", a.shard]))
