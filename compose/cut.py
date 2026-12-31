"""Shared by both edits: fetch a finished film frame (with the ending melting into the opening) and feed ffmpeg."""
import os, subprocess
import numpy as np
from PIL import Image
from film.core import ROOT
from audio.synth import loudness
LOUD = -14.0      # what social platforms expect

DISSOLVE = 14
def load(folder, i): return np.asarray(Image.open(f"{folder}/f_{i + 1000:05d}.png").convert("RGB"))
def frame(folder, i, total):
    a = load(folder, i); k = i - (total - DISSOLVE)
    if k < 0: return a
    w = (k + 1) / (DISSOLVE + 1); w = w * w * (3 - 2 * w); return (a * (1 - w) + load(folder, i - total).astype(np.float32) * w + .5).astype(np.uint8)
def encoder(path, w, h, fps, sound, crf=17):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-i", sound, "-af", f"volume={LOUD - loudness(sound):.2f}dB,alimiter=limit=0.84:level=false", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", path], stdin=subprocess.PIPE)


def wide(mod, folder, path, sound, step=1):
    n = int(round(mod.LENGTH * mod.FPS)); h, w = load(folder, 0).shape[:2]; e = encoder(path, w, h, mod.FPS / step, sound)
    for i in range(0, n, step): e.stdin.write(frame(folder, i, n).tobytes())
    e.stdin.close(); assert e.wait() == 0
