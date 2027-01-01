"""timing.py: where the seconds of one cube of volume.py go"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import contextlib, io, time
import leaf, volume as V
from leaf import *
with contextlib.redirect_stdout(io.StringIO()): net = leaf.load_reader(f"{LIFT}/weights/argus-v3.pth")[0].eval()
C = V.Cube(net, leaf.Mark()); vol = leaf.volume("PHerc1447"); cr = leaf.read_crop(vol, np.array([13432, 2488, 2800])); d = np.array([0., .7, .7]); T = {}; torch.cuda.reset_peak_memory_stats()
def t(n, f):
    torch.cuda.synchronize(); a = time.time(); r = f(); torch.cuda.synchronize(); T.setdefault(n, []).append(time.time() - a); return r
for _ in range(4):
    m = t('m7', lambda: F.interpolate(C.mark(cr)[None, None], scale_factor=2, mode="trilinear")[0, 0])
    g1 = t('sheets, 1 pass', lambda: C.press.sheets(cr, d, mark=m, passes=1)); g = t('sheets, 2 passes', lambda: C.press.sheets(cr, d, mark=m, passes=2))
    p = t('read', lambda: read_sheets(C.press, g, net)); t('back', lambda: C.press.voxels(g, *p))
print({k: round(float(np.mean(v[1:])), 2) for k, v in T.items()}, len(g['H']), 'surfaces, peak memory', round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), 'GB')
