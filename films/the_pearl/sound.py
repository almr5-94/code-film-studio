"""The soundtrack of THE PEARL. Every cue takes its time from the film itself, so moving a shot moves its sound."""
import sys, wave
import numpy as np
from audio.synth import *
from films.the_pearl.film import JUMPS, EATEN, SPL0, LENGTH, hunter, hips_z
D = 73.42; N = lambda s: D * 2 ** (s / 12)                      # everything is tuned to D; s counts semitones
HIT, BREACH = 15.05, SPL0 + .50


def build(path):
    k = Desk(LENGTH); t = tt(LENGTH); g = np.random.default_rng(8)
    # the sea seen from below, then from above
    under = np.stack([sweep(noise(LENGTH, s), curve(t, (0, 170), (9, 260), (15, 420), (24, 520), (33, 520), (35.3, 1500), (35.6, 240), (47.5, 150)), .7)[0] for s in (1, 2)]); k.add(under * curve(t, (0, .20), (5, .28), (11, .42), (22, .42), (34.5, .55), (35.45, .62), (35.7, .10), (44, .04), (47.5, .20)) * (1 + .25 * np.sin(2 * np.pi * .13 * t)), 0, .75, send=.1)
    air = np.stack([band(noise(LENGTH, s), 350, 6500) for s in (3, 4)]); lap = .55 + .45 * np.sin(2 * np.pi * .23 * t + np.array([[0.], [1.1]])) * np.sin(2 * np.pi * .11 * t); k.add(air * lap ** 2 * curve(t, (0, 0), (BREACH - .02, 0), (BREACH + .15, .10), (37, .07), (41, .06), (43.5, .035), (46.2, .012), (47.5, 0)), 0, .7, send=.15)
    # harmony: four long chords, each opening a little wider than the last
    for at, d, ch, a in ((-1.5, 13, (0, 7, 12, 19), .11), (9.5, 9.5, (-4, 3, 8, 15), .13), (16.5, 9.5, (-2, 5, 10, 17), .12), (24, 12, (0, 7, 15, 19), .13), (35.2, 7.5, (5, 12, 17, 21), .10), (41.2, 7.5, (0, 7, 12, 16, 19), .12)): k.add(pad([N(c) for c in ch], d, int(at * 7) + 50) * env(d, 2.4, 3.0), at, a, send=.5)
    # glass-like notes for the glass-shelled plankton, and again for the pearl
    for i in range(34): at = 11.2 * (i / 34) ** 1.05 + g.uniform(0, .2); k.add(bell(N(36 + [0, 3, 7, 10, 12, 15, 19][g.integers(7)] + 12 * g.integers(0, 2)), g.uniform(1.2, 2.6), i), at, g.uniform(.010, .030), g.uniform(-.9, .9), .8)
    for j in JUMPS: d = .5; x = tt(d); k.add(sweep(noise(d, int(j * 10)), 500 + 3800 * np.exp(-x / .07), 2.2)[1] * np.exp(-x / .10) * np.clip(x / .004, 0, 1), j - .02, .42, .2, .5); k.add(thump(210, 70, .3), j, .22, 0, .3)
    # the sardine's gulp
    k.add(thump(120, 42, .8), EATEN - .02, .55, 0, .3); d = .7; x = tt(d); k.add(sweep(noise(d, 5), 180 + 900 * np.exp(-((x - .22) / .09) ** 2), 1.6)[1] * env(d, .25, .3), EATEN - .28, .50, -.2, .4)
    for i in range(7): k.add(bubble(g.uniform(500, 1300), g.uniform(.03, .06), .8), EATEN + .06 + i * .045, .09, g.uniform(-.5, .5), .4)
    # a thousand flicking tails: many tiny brushes of noise, thickest while the shoal closes round
    dens = lambda a: float(np.interp(a, [10.8, 12, 14.6, 15.05, 15.7, 17.2], [0, .6, .8, 1., .7, 0]))
    for i in range(1500):
        a = g.uniform(10.8, 17.2)
        if g.uniform() < dens(a): d = g.uniform(.015, .05); f = g.uniform(900, 4200); m = int(d * SR); x = np.arange(m) / m; k.add(g.normal(size=m) * np.sin(np.pi * x) ** 2 * np.sin(2 * np.pi * f * x * d), a, g.uniform(.012, .05) * (1.8 if abs(a - HIT - .2) < .4 else 1), g.uniform(-1, 1), .35)
    # the strike
    d = 1.7; x = tt(d); f = 160 + 1900 * np.exp(-((x - .95) / .20) ** 2); w = noise(d, 6); k.add(np.stack([sweep(w, f, 1.3)[1] * curve(x, (0, 0), (.9, 1), (1.1, .25), (1.7, 0)), sweep(noise(d, 7), f * 1.1, 1.3)[1] * curve(x, (0, 0), (.95, .8), (1.15, .5), (1.7, 0))]), HIT - .95, .95, send=.35); k.add(thump(110, 30, 1.3), HIT, 1.0, 0, .25)
    for a, v in ((HIT + .14, .30), (17.88, .34), (19.78, .20)): k.add(band(noise(.05, int(a * 9)), 700, 3000) * env(.05, .001, .045), a, v, 0, .5); k.add(thump(160, 60, .3), a, v, 0, .3)
    # the kingfish's tail: slow heavy beats that follow its swimming speed
    a = 12.8
    while a < 26:
        sp = float(np.linalg.norm(hunter(a) - hunter(a - .05)) / .05); v = float(np.interp(a, [12.8, 14.6, 16, 21, 26], [.02, .16, .20, .13, .0])); d = .42; x = tt(d); k.add(sweep(noise(d, int(a * 100)), 90 + 130 * np.sin(np.pi * x / d), 1.4)[0] * np.sin(np.pi * x / d) ** 2, a, v * 2.4, .35 * (-1) ** int(a * 3), .3); a += 1 / (1.1 + .30 * sp)
    # the diver: breath let out in strings of bubbles, a slow heart, the shell coming loose, the haul up
    for s in range(9):
        b = 23.4 + s * 1.28
        for i in range(int(g.integers(9, 17))): k.add(bubble(np.exp(g.uniform(np.log(260), np.log(1500))), g.uniform(.03, .09), g.uniform(.2, 1.2)), b + i * g.uniform(.03, .055), g.uniform(.04, .13), g.uniform(-.7, .7), .35)
    b = 26.6
    while b < 35.2: q = float(np.interp(b, [26, 32, 35.2], [.26, .42, .75])); k.add(thump(70, 40, .32), b, q, 0, .1); k.add(thump(62, 36, .30), b + .21, q * .65, 0, .1); b += float(np.interp(b, [26, 32, 35.2], [1.15, 1.0, .68]))
    k.add(band(noise(.9, 21), 60, 420) * env(.9, .01, .85), 26.75, .5, 0, .4); k.add(thump(80, 34, .8), 26.75, .55, 0, .3)          # the stone lands
    for i, a in enumerate((31.30, 31.38, 31.50)): k.add(band(noise(.06, 30 + i), 900, 5200) * env(.06, .001, .055), a, .20 + .08 * i, .2, .5)
    d = 2.9; x = tt(d); k.add(np.stack([sweep(noise(d, 40 + c), 200 * np.exp(x / d * 2.6), 1.0)[1] for c in (0, 1)]) * (x / d) ** 2.2, BREACH - d, .55, send=.3)
    # breaking the surface
    d = 2.6; x = tt(d); k.add(np.stack([band(noise(d, 50 + c), 180, 9500) for c in (0, 1)]) * (np.exp(-x / .16) + .30 * np.exp(-x / .75)) * np.clip(x / .006, 0, 1), BREACH, .62, send=.3); k.add(thump(130, 40, .7), BREACH, .8, 0, .2)
    for i in range(420): a = BREACH + .10 + g.exponential(.62); k.add(bubble(np.exp(g.uniform(np.log(900), np.log(5200))), g.uniform(.006, .022), g.uniform(.0, .5)), a, g.uniform(.015, .075) * np.exp(-(a - BREACH) / 1.5), g.uniform(-.9, .9), .3)
    d = .55; x = tt(d); k.add(sweep(noise(d, 60), 900 + 1500 * np.sin(np.pi * x / d), 2.0)[1] * np.sin(np.pi * x / d) ** 1.5, 36.15, .20, 0, .15)      # the first breath
    # on deck: hauling, creaking, small water against the hull
    for i in range(7):
        a = 36.7 + i * .952; d = .62; x = tt(d); saw = (np.cumsum(38 + 26 * np.sin(np.pi * x / d) + g.normal(size=len(x)) * 60) / SR) % 1; k.add(sweep(np.diff(saw, prepend=0) * -1, 520 + 260 * np.sin(np.pi * x / d + i), 7.)[1] * np.sin(np.pi * x / d) ** 2, a, .42, .5 * np.sin(i * 2), .3); k.add(band(noise(.4, 70 + i), 500, 2600) * env(.4, .12, .25), a + .05, .06, -.3, .2)
    # an oud line and a frame drum, the pace of men hauling together
    beat = .476; tune = [(0, 12), (1, 13), (2, 16), (3, 13), (3.5, 12), (4, 10), (5, 12), (6, 7), (8, 12), (9, 16), (10, 17), (11, 19), (11.5, 17), (12, 16), (13, 13), (14, 12)]
    for i, (b, s) in enumerate(tune): k.add(pluck(N(s + 12), 2.4, .58, .9962, i), 36.62 + b * beat, .44, -.25, .35); k.add(pluck(N(s), 1.8, .5, .995, i + 40), 36.62 + b * beat + .012, .20, -.25, .3)
    for i in range(12): k.add(thump(150 if i % 4 == 0 else 200, 68, .35), 36.62 + i * beat + (0 if i % 2 == 0 else .03), .30 if i % 4 == 0 else .15, .2, .25); k.add(band(noise(.05, 90 + i), 1500, 6000) * env(.05, .001, .045), 36.62 + (i + .5) * beat, .035, .4, .3)
    # the oyster opens and the pearl appears
    for i in range(6): k.add(band(noise(.03, 110 + i), 1200, 6500) * env(.03, .001, .027), 43.22 + i * .11 + g.uniform(0, .04), .12, .1, .4)
    for i, s in enumerate((24, 28, 31, 36, 40, 43, 48)): k.add(bell(N(s), 4.2, i), 44.35 + i * .17, .060 - .004 * i, -.6 + .2 * i, .8)
    for i, s in enumerate((36, 43, 48, 55)): k.add(bell(N(s), 2.4, i), 46.3 + i * .16, .026, .5 - .3 * i, .9)
    for i, s in enumerate((0, 12, 19)): k.add(pluck(N(s + 12), 3.4, .5, .9972, 140 + i), 44.3 + i * .05, .20, -.2, .5)
    x = k.master(); n = int(.5 * SR); x[:, :int(.05 * SR)] *= np.linspace(0, 1, int(.05 * SR)); x[:, -n:] *= np.linspace(1, .25, n)
    with wave.open(path, "wb") as f: f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes((x.T * 32767).astype("<i2").tobytes())
    return x


if __name__ == "__main__": build(sys.argv[1] if len(sys.argv) > 1 else "out/the_pearl.wav"); print("sound written")
