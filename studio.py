#!/usr/bin/env python3
"""The studio's one command.  A film is a folder in films/; everything it makes lands in out/<film>/.
Set CODE_FILM_HOME to keep both somewhere else.

  .venv/bin/python studio.py films                       what is here
  .venv/bin/python studio.py crafts [word]               every simulation, model, surface and light the studio has
  .venv/bin/python studio.py new my_film --world land    start a film (worlds: land, sea, micro, table)
  .venv/bin/python studio.py stills my_film 3 7.5        single moments, small
  .venv/bin/python studio.py sheet my_film               the whole film on one page
  .venv/bin/python studio.py draft my_film               a small fast version, with sound
  .venv/bin/python studio.py check my_film               everything that can be checked by machine
  .venv/bin/python studio.py make my_film                the finished film, wide and vertical
Finished frames are kept, so a stopped run carries on; changing a film's code starts it again. Pass --fresh after changing a shared craft.
"""
import argparse, contextlib, fcntl, glob, hashlib, importlib, os, subprocess, sys, time
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT); sys.path.insert(0, ROOT)
from film.core import HOME


def films(): return sorted({os.path.basename(os.path.dirname(p)) for d in (ROOT, HOME) for p in glob.glob(f"{d}/films/*/film.py")})
def load(name):
    if name not in films(): sys.exit(f"no film called {name}. Here: {', '.join(films())}")
    return importlib.import_module(f"films.{name}.film")
def built():
    if not (os.path.exists("build/libcodefilm.so") and os.path.exists("build/device.optixir")): subprocess.run(["make", "-C", "engine"], check=True)
def room():
    """the graphics card is shared with other programs: say so plainly instead of failing halfway"""
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split(); free = int(q[0]) if q else 0
    if free < 3500: sys.exit(f"Only {free} MB of graphics memory is free and a film needs about 3500 for each worker. Another program is using the card (see nvidia-smi); wait for it, or ask its owner.")
    return max(1, free // 3500)


@contextlib.contextmanager
def card():
    """films take the graphics card in turn"""
    os.makedirs(f"{HOME}/out", exist_ok=True)
    with open(f"{HOME}/out/.card", "w") as f:
        try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: print("waiting for another film to finish with the graphics card", flush=True); fcntl.flock(f, fcntl.LOCK_EX); print("the graphics card is free", flush=True)
        yield


def mark(name):
    """changes when the pictures would change: every file of the film but its sound"""
    h = hashlib.sha1(); d = os.path.dirname(importlib.import_module(f"films.{name}.film").__file__)
    for p in sorted(glob.glob(f"{d}/*.py")):
        if os.path.basename(p) not in ("sound.py", "__init__.py"): h.update(os.path.basename(p).encode() + open(p, "rb").read())
    return h.hexdigest()


def put_aside(name):
    """old frames are kept, never deleted"""
    f = f"{HOME}/out/{name}/frames"
    if os.path.isdir(f) and os.listdir(f): d = f"{HOME}/components/{name}/frames-{time.strftime('%Y%m%d-%H%M%S')}"; os.makedirs(os.path.dirname(d), exist_ok=True); os.rename(f, d); print(f"earlier frames kept in {d}")


def make(name, draft=False, workers=2, spp=None, only=None, fresh=False, reel=True):
    built(); mod = load(name); tag = name + ("-draft" if draft else ""); out = f"{HOME}/out/{tag}"; frames = f"{out}/frames"; made = f"{out}/made-from"; now = mark(name); fresh = fresh or only in (None, "frames") and os.path.exists(made) and open(made).read().strip() != now; put_aside(tag) if fresh else None; os.makedirs(frames, exist_ok=True); open(made, "w").write(now) if only in (None, "frames") else None; t0 = time.time(); want = lambda k: only in (None, k); q = ["--size", "640x360", "--spp", str(spp or 24), "--blur", "4", "--quick"] if draft else ["--size", "1920x1080", "--spp", str(spp or 48), "--blur", "8"]; cmd = [sys.executable, "-u", "-m", "film.render"]
    if want("frames"):
      with card():
        workers = min(workers, room()); subprocess.run(cmd + ["still", "0", "--scene", name, "--out", f"{out}/stills", *q], check=True)      # runs the simulations once before the workers share them
        jobs = [subprocess.Popen(cmd + ["film", "--from", "-0.6", "--scene", name, "--part", str(k), "--parts", str(workers), "--out", frames, *q], stdout=open(f"{out}/worker{k}.log", "w"), stderr=subprocess.STDOUT) for k in range(workers)]; bad = [k for k, j in enumerate(jobs) if j.wait()]
        if bad: sys.exit(f"worker {bad} stopped; see {out}/worker{bad[0]}.log")
        print(f"frames done in {(time.time() - t0) / 60:.1f} min", flush=True)
    if want("sound"): importlib.import_module(f"films.{name}.sound").build(f"{out}/sound.wav"); print("sound done", flush=True)
    if want("wide"): from compose.cut import wide; wide(mod, frames, f"{out}/{tag}-wide.mp4", f"{out}/sound.wav"); print(f"{out}/{tag}-wide.mp4", flush=True)
    if want("reel") and (reel or only): from compose.reel import render; render(mod, frames, f"{out}/{tag}-vertical.mp4", f"{out}/sound.wav"); print(f"{out}/{tag}-vertical.mp4", flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = a.add_subparsers(dest="do", required=True); P = lambda n: s.add_parser(n); P("films"); p = P("crafts"); p.add_argument("word", nargs="?", default="")
    p = P("new"); p.add_argument("name"); p.add_argument("--world", choices=["land", "sea", "micro", "table"], default="land"); p.add_argument("--title"); p.add_argument("--seconds", type=float, default=20.0)
    p = P("stills"); p.add_argument("name"); p.add_argument("times", nargs="+", type=float); p.add_argument("--full", action="store_true")
    p = P("sheet"); p.add_argument("name"); p.add_argument("times", nargs="*", type=float); p.add_argument("--count", type=int, default=16); p.add_argument("--workers", type=int, default=2)
    for n in ("draft", "make"): p = P(n); p.add_argument("name"); p.add_argument("--workers", type=int, default=2); p.add_argument("--spp", type=int); p.add_argument("--only", choices=["frames", "sound", "wide", "reel"]); p.add_argument("--fresh", action="store_true")
    p = P("check"); p.add_argument("name"); o = a.parse_args()
    if o.do == "films":
        for n in films(): m = load(n); print(f"{n:16} {m.TITLE}, {m.LENGTH:g} s, {len(m.CHAPTERS)} parts")
    elif o.do == "crafts": from film.crafts import show; show(o.word)
    elif o.do == "new": from film.start import start; start(o.name, o.world, o.title, o.seconds)
    elif o.do == "stills":
        with card(): built(); room(); load(o.name); subprocess.run([sys.executable, "-u", "-m", "film.render", "still", *map(str, o.times), "--scene", o.name, "--out", f"{HOME}/out/{o.name}/stills", *(["--size", "1920x1080", "--spp", "64", "--blur", "4"] if o.full else ["--size", "960x540", "--spp", "32", "--blur", "2", "--quick"])], check=True)
    elif o.do == "sheet":
        import numpy as np
        from film.sheet import sheet
        built(); m = load(o.name); os.makedirs(f"{HOME}/out/{o.name}", exist_ok=True)
        with card(): print(sheet(o.name, o.times or [round(float(x), 2) for x in np.linspace(0, m.LENGTH - .05, o.count)], f"{HOME}/out/{o.name}/sheet.jpg", workers=min(o.workers, room())))
    elif o.do == "check": from film.check import check; sys.exit(check(o.name))
    else: make(o.name, o.do == "draft", o.workers, o.spp, o.only, o.fresh)


if __name__ == "__main__": main()
