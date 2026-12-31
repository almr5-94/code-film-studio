"""Command line: stills for checking, frame ranges for the film.
  python -m film.render still 12.5 30 --size 960x540 --spp 64
  python -m film.render film --from 0 --to 47.5 --out out/frames"""
import argparse, importlib, os, sys, time
import numpy as np
from PIL import Image
from film.core import Renderer, HOME
from film.post import finish


def main():
    a = argparse.ArgumentParser(); a.add_argument("what", choices=["still", "film"]); a.add_argument("times", nargs="*", type=float); a.add_argument("--scene", required=True); a.add_argument("--size", default="1920x1080"); a.add_argument("--spp", type=int, default=128); a.add_argument("--blur", type=int, default=8)
    a.add_argument("--from", dest="a", type=float, default=0); a.add_argument("--to", dest="b", type=float, default=None); a.add_argument("--step", type=int, default=1); a.add_argument("--out", default="out/frames"); a.add_argument("--quick", action="store_true"); a.add_argument("--part", type=int, default=0); a.add_argument("--parts", type=int, default=1); a.add_argument("--again", action="store_true"); o = a.parse_args()
    w, h = map(int, o.size.split("x")); mod = importlib.import_module(f"films.{o.scene}.film"); r = Renderer(w, h); t0 = time.time(); f = mod.Film(r, o.quick); print(f"scene ready in {time.time() - t0:.1f}s", flush=True); out = o.out if o.out.startswith("/") else f"{HOME}/{o.out}"; os.makedirs(out, exist_ok=True)
    def one(t, path):
        s = time.time(); p, info = f.shot(t, o.spp, o.blur); Image.fromarray(finish(p, info["exposure"], bloom=.07, seed=int(t * 1000))).save(path + ".part", "PNG", compress_level=2) if path.endswith("png") else Image.fromarray(finish(p, info["exposure"], bloom=.07, seed=int(t * 1000))).save(path + ".part", "JPEG", quality=92); os.replace(path + ".part", path); return time.time() - s
    if o.what == "still":
        for t in o.times: print(f"{t:.2f}s took {one(t, f'{out}/still_{t:05.2f}.jpg'):.1f}s", flush=True)
        return
    end = mod.LENGTH if o.b is None else o.b; todo = [i for i in range(int(round(o.a * mod.FPS)), int(round(end * mod.FPS)), o.step)][o.part::o.parts]
    for n, i in enumerate(todo):
        p = f"{out}/f_{i + 1000:05d}.png"      # numbering starts at 1000 so the lead-in before 0 s sorts first
        if os.path.exists(p) and not o.again: continue
        d = one(i / mod.FPS, p)
        if n % 20 == 0: print(f"frame {i} ({i / mod.FPS:.1f}s) {d:.1f}s", flush=True)


if __name__ == "__main__": main()
