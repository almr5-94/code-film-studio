"""Many moments on one page: the quickest way to judge a film before paying for it."""
import os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw
from film.core import ROOT


def sheet(scene, times, path, size=(640, 360), spp=24, across=4, workers=2, again=True, quick=True):
    """render each moment small, a few at a time, and lay them out in order with their seconds"""
    d = os.path.splitext(path)[0] + "-parts"; os.makedirs(d, exist_ok=True); cmd = [sys.executable, "-u", "-m", "film.render", "still"]; tail = ["--scene", scene, "--size", f"{size[0]}x{size[1]}", "--spp", str(spp), "--blur", "2", "--out", d] + (["--quick"] if quick else [])
    parts = [p for p in (times[k::workers] for k in range(workers)) if len(p)]; jobs = [subprocess.Popen(cmd + [f"{t:g}" for t in p] + tail, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for p in parts]; logs = [j.communicate()[0] for j in jobs]
    if any(j.returncode for j in jobs): sys.exit(next(l for j, l in zip(jobs, logs) if j.returncode)[-1800:])
    w, h = size; rows = -(-len(times) // across); page = Image.new("RGB", (across * w, rows * h)); q = ImageDraw.Draw(page)
    for i, t in enumerate(times): x, y = i % across * w, i // across * h; page.paste(Image.open(f"{d}/still_{t:05.2f}.jpg"), (x, y)); q.text((x + 10, y + 8), f"{t:g} s", fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    page.save(path, quality=90); return path


def from_frames(folder, path, n=40, across=8, w=320):
    """the same page, taken from finished frames"""
    import glob
    f = [x for x in sorted(glob.glob(folder.rstrip("/") + "/f_*.png")) if int(x[-9:-4]) >= 1000]; f = [f[i] for i in np.linspace(0, len(f) - 1, min(n, len(f))).astype(int)]; h = w * 9 // 16; page = Image.new("RGB", (across * w, -(-len(f) // across) * h))
    for i, x in enumerate(f): page.paste(Image.open(x).convert("RGB").resize((w, h)), (i % across * w, i // across * h))
    page.save(path, quality=90); return path
