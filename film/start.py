"""Begin a film: a folder that already renders, sounds and loops, ready to be replaced piece by piece."""
import os, re, sys
from film.core import HOME

WORLDS = dict(
 land=dict(look="GOLDEN", cls="", imports="from sims.dunes import Desert\nLAND = Desert(rounds=200)", prepare='r.material("ground", "dune", base=(.62, .435, .255), base2=(.52, .345, .19), rough=.92, u=(.003, 10.5)); r.mesh("ground", LAND.mesh(near=.01, n=500 if self.quick else 1100), fast=False)', compose='self.put("ground", "ground")', z="float(LAND.height(0, 0)) + .5", shot="sims/dunes.py\", \"blow", craft="Dune building", note="Sand is lifted, dropped in shelter, and slides when too steep."),
 sea=dict(look="REEF", cls="    SEA = dict(wind=4.0)\n", imports="from models import reef as RF", prepare='r.material("ground", "sand", base=(.56, .49, .37), base2=(.40, .35, .26), rough=.95); r.mesh("ground", RF.floor(38., 500 if self.quick else 1200), fast=False)', compose='self.put("ground", "ground", xform(t=(0, 0, -7.0)))', z="-5.6", shot="sims/ocean.py\", \"_land", craft="Caustics & god rays", note="Sunlight is traced through the moving surface and lands on the sand."),
 micro=dict(look="dict(BURIED, zenith=(.004, .008, .02), horizon=(.005, .010, .022), ground=(.003, .006, .014), haze=0.)", cls="", imports="from sims.flow import Drift", prepare='self.water = Drift(260, np.array([14., 12, 9]), 6., 1.0, .6, seed=2); self.water.bake(LENGTH + 1, FPS); r.material("mote", "plankton", base=(1., .52, .10), base2=(1., .47, .07), rough=.28, u=(1.2, 5, .62, 1.1)); r.mesh("mote", PK.blob((0, 0, 0), (1, .6, .6), 2, .2), fast=False)', compose='X, Q = self.water.at(max(t, 0)); X = X[np.linalg.norm(X, axis=1) > 1.6]; self.crowd("mote", "mote", many(X, None, .09))', z="0.", shot="sims/flow.py\", \"drift", craft="Flow field simulation", note="The water carries every drifting thing."),
 table=dict(look="TABLE", cls="    MODES = dict(bg_mode=2, bg0=(.42, .44, .47), bg1=(.62, .64, .67))\n", imports="", prepare='r.material("ground", "plain", base=(.46, .46, .47), rough=.6); r.mesh("ground", block((0, 0, -.5), (60, 60, .5)), fast=False)', compose='self.put("ground", "ground")', z=".5", shot="sims/swim.py\", \"spine", craft="Replace me", note="Name the craft that makes this picture."))

FILM = '''"""{title_up} - one unbroken camera move.

Say here, in three sentences, what the film shows. World: metres.
"""
import numpy as np
from film.stage import *
from film.looks import *
from sims.ik import rot
from models import plankton as PK
from models.sdf import *
{imports}
FPS, LENGTH = 24, {seconds:g}
TITLE, TAGLINE = "{title}", "One unbroken shot, computed from nothing but code"
CHAPTERS = [  # start, craft, file, function shown under the picture
{chapters}]
NOTES = [{notes}]
LABELS = [(1.0, 4.0, "First subject", "its proper name")]
HERO = np.array([0, 0, {z}])


class Film(Stage):
    ORIGIN = HERO
{cls}    LIGHT = staticmethod(light((0, {look}), (LENGTH, {look})))

    def camera(self):       # time, target, compass angle, height angle, distance, lens
        hero = lambda t: HERO
        return Camera((-.8, hero, -72, 12, 3.1, 40), (0, hero, -70, 12, 3.0, 40), ({mid:g}, hero, 60, 18, 5.0, 46), ({late:g}, hero, 200, 8, 2.6, 40), (LENGTH, hero, 290, 12, 3.0, 40))

    def prepare(self):
        r = self.r; r.material("hero", "nacre", base=(.93, .89, .85), rough=.12, spec=2.2, u=(0, 2.4, .6, .25, .30)); r.mesh("hero", PK.blob((0, 0, 0), (.5, .5, .5), 1, .12, 60), fast=False)
        {prepare}

    def lights(self, t, eye, target, dist, view): return lamps(view, target, dist, {lamp})

    def compose(self, t):
        {compose}
        self.put("hero", "hero", xform(rot([0, 0, 1], 2 * np.pi * t / LENGTH), HERO))
'''
SOUND = '''"""The soundtrack of {title_up}. Take every cue from the film, so moving a shot moves its sound."""
import sys, wave
import numpy as np
from audio.synth import *
from films.{name}.film import LENGTH, CHAPTERS
D = 73.42; N = lambda s: D * 2 ** (s / 12)


def build(path):
    k = Desk(LENGTH); t = tt(LENGTH); k.add(np.stack([band(noise(LENGTH, s), 90, 700) for s in (1, 2)]) * .5, 0, .25, send=.2); k.add(pad([N(c) for c in (0, 7, 12, 19)], LENGTH + 3, 5) * env(LENGTH + 3, 1.5, 1.5), -1.5, .12, send=.5)
    for i, c in enumerate(CHAPTERS): k.add(thump(100, 34, 1.2), c[0], .5, 0, .3); [k.add(bell(N(24 + s), 3.0, i), c[0] + j * .16, .05, .3 * (-1) ** j, .8) for j, s in enumerate((0, 7, 12))]
    x = k.master(); n = int(.05 * SR); x[:, :n] *= np.linspace(0, 1, n); x[:, -n:] *= np.linspace(1, 0, n)
    with wave.open(path, "wb") as f: f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes((x.T * 32767).astype("<i2").tobytes())
    return x


if __name__ == "__main__": build(sys.argv[1]); print("sound written")
'''
STORY = '''# {title}

**In one sentence:**

**What hands the camera on:** each subject leads to the next because

| Seconds | What is seen | Real size | Craft | What moves |
|---|---|---|---|---|
| 0 to | | | | |

**How the last picture becomes the first:**

**Light, from start to end:**

**Sound: the five moments that must land:**
'''


def start(name, world="land", title=None, seconds=20.0):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name): sys.exit("a film's name is small letters, digits and _")
    d = f"{HOME}/films/{name}"
    if os.path.exists(f"{d}/film.py"): sys.exit(f"films/{name} is already there")
    title = title or name.replace("_", " ").title(); w = WORLDS[world]; n = max(3, round(seconds / 4)); starts = [round(seconds * i / n, 1) for i in range(n)]; k = dict(name=name, title=title, title_up=title.upper(), seconds=seconds, mid=round(seconds * .4, 2), late=round(seconds * .75, 2), lamp=dict(micro=".5", table=".05").get(world, "0") , chapters=",\n".join(f'    ({s:g}, "{w["craft"]}", "{w["shot"]}")' for s in starts), notes=", ".join(f'"{w["note"]}"' for _ in starts), **{a: w[a] for a in ("look", "cls", "imports", "prepare", "compose", "z")})
    os.makedirs(d, exist_ok=True); open(f"{d}/__init__.py", "w").close()
    for f, s in (("film.py", FILM), ("sound.py", SOUND), ("STORY.md", STORY)): open(f"{d}/{f}", "w").write(s.format(**k))
    print(f"films/{name}/ is ready and already plays. Fill in STORY.md first, then film.py.\n  .venv/bin/python studio.py sheet {name}")
