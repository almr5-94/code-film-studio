"""Look for things that appear, vanish or snap from one frame to the next.

    .venv/bin/python -m film.pops out/the_pearl/frames

Each change between two frames is compared, patch by patch, with the changes just before and after it.  A steady
camera move changes the picture at a steady rate; an object that pops into view does not, and it stands out.
"""
import glob
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter


def scores(stack):
    """stack: frames x height x width, 0..255.  One number per frame: how far the change into that frame stands out."""
    a = uniform_filter(np.asarray(stack, np.float32), (0, 9, 9)); step = np.abs(np.diff(a, axis=0))[:, ::4, ::4]
    around = np.maximum(np.roll(step, 1, 0), np.roll(step, -1, 0)); around[0] = step[1]; around[-1] = step[-2]
    extra = np.clip(step - 1.5 * around - 3, 0, None).reshape(len(step), -1)
    s = np.r_[0, extra.mean(1)]; n = len(s); busy = [max(np.median(s[max(0, i - 6):i] if i else s[1:2]), np.median(s[i + 1:i + 7] if i < n - 1 else s[-2:-1])) for i in range(n)]
    return s - 2 * np.array(busy)      # a shot that is busy throughout is not a pop


def scan(folder, limit=.5):
    files = sorted(glob.glob(folder.rstrip("/") + "/f_*.png")); small = lambda f: np.asarray(Image.open(f).convert("L").resize((480, 270), Image.BOX))
    with ThreadPoolExecutor(8) as p: im = list(p.map(small, files))
    s = scores(im); return [(files[i], float(s[i])) for i in np.argsort(-s) if s[i] > limit]


if __name__ == "__main__":
    found = scan(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else .5)
    for f, s in sorted(found): print(f"{f}  {s:.2f}")
    print(f"{len(found)} frame(s) to look at")
