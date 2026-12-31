"""The soundtrack of THE DATE. Every cue takes its time from the film itself, so moving a shot moves its sound."""
import sys, wave
import numpy as np
from audio.synth import *
from films.the_date.film import Film, LENGTH, LET_GO, PALM, HEAD, leaves, fall
from sims.wind import gust
D = 65.41; N = lambda s: D * 2 ** (s / 12)                       # tuned to C; s counts semitones, in the hijaz mode
MODE = [0, 1, 4, 5, 7, 8, 10]; note = lambda i: 12 * (i // 7) + MODE[i % 7]


def build(path):
    k = Desk(LENGTH); t = tt(LENGTH); g = np.random.default_rng(4); T = np.linspace(LET_GO, 26, 3000); land = float(T[np.argmax(fall(T) >= Film.touch())])
    # wind: over open sand, shut out while the camera is buried, wide and high above the grove
    w = np.interp(t, np.arange(0, LENGTH, .02), gust(3, 1.0)(np.arange(0, LENGTH, .02))); wide = np.stack([sweep(noise(LENGTH, s), curve(t, (0, 520), (3.2, 420), (3.7, 120), (7.4, 120), (7.9, 420), (12, 700), (17, 950), (20, 600), (27, 520)) * (.7 + .5 * w), 1.1)[1] for s in (1, 2)]); k.add(wide * curve(t, (0, .34), (3.2, .36), (3.7, .05), (7.4, .05), (7.9, .16), (10, .22), (17, .46), (20, .24), (22, .22), (24, .26), (27, .34)) * (.55 + .6 * w), 0, .8, send=.2)
    # sand hissing along the ground, close to the ear
    for a, b, v in ((0, 3.5, .15), (24.2, 27, .15)): d = b - a; x = tt(d); k.add(np.stack([band(noise(d, int(a) + s), 3800, 12500) for s in (3, 4)]) * (.35 + .65 * np.clip(np.sin(2 * np.pi * .9 * x + np.array([[0.], [.7]])) * np.sin(2 * np.pi * .37 * x + 1), 0, 1)) * (env(d, .02, .5) if a == 0 else env(d, 1.2, .02)), a, v, send=.15)
    # low ground: the drone under everything, darker below the sand
    for at, d, ch, a in ((-1.5, 7, (0, 7, 12), .12), (3.4, 5.6, (0, 1, 7, 13), .15), (7.6, 5, (0, 7, 12, 19), .11), (11.2, 6.2, (5, 12, 17, 20), .13), (15.6, 5.4, (0, 7, 16, 19, 24), .15), (19.8, 4.4, (-2, 5, 12, 16), .10), (23.6, 5.5, (0, 7, 12, 16), .12)): k.add(pad([N(c) for c in ch], d, int(at * 7) + 50) * env(d, 1.3, 1.9), at, a, send=.5)
    # going under, and coming out into the night
    d = 1.5; x = tt(d); k.add(np.stack([sweep(noise(d, 20 + s), 2600 * np.exp(-x / .42) + 90, 1.2)[0] for s in (0, 1)]) * env(d, .5, .7), 2.95, .75, send=.3); k.add(thump(78, 30, 1.4), 3.62, .8, 0, .3); d = 1.0; x = tt(d); k.add(np.stack([sweep(noise(d, 24 + s), 130 * np.exp(x / d * 2.6), 1.1)[1] for s in (0, 1)]) * (x / d) ** 1.6 * env(d, .1, .12), 6.95, .55, send=.3)
    # roots: small dry creaks, thicker as more tips are at work, and a drop for each drink
    for i in range(210):
        a = 3.8 + 3.3 * g.uniform() ** .75; d = g.uniform(.02, .07); m = int(d * SR); x = np.arange(m) / m; k.add(np.sign(np.sin(2 * np.pi * np.cumsum(g.uniform(40, 130) * (1 + .4 * x)) / SR)) * g.normal(size=m) * np.sin(np.pi * x) ** 2, a, g.uniform(.015, .06), g.uniform(-.9, .9), .35)
    for i in range(26): a = 4.3 + 2.9 * (i / 26) ** .8; k.add(bubble(N(note(int(g.integers(14, 27)))), g.uniform(.035, .07), .25), a, g.uniform(.05, .11), g.uniform(-.8, .8), .7)
    # night: one cricket-like shimmer and a few stars
    d = 2.4; x = tt(d); k.add(np.sin(2 * np.pi * 4300 * x) * np.clip(np.sin(2 * np.pi * 31 * x), 0, 1) * np.clip(np.sin(2 * np.pi * 1.55 * x), 0, 1) ** .5 * env(d, .4, .9), 7.75, .012, .6, .4)
    for i, s in enumerate((28, 31, 35, 33, 38)): k.add(bell(N(note(s - 7)), 2.8, i), 7.75 + i * .31, .030, -.7 + .33 * i, .85)
    # each new leaf is a plucked string; they come faster as the palm climbs
    n = np.arange(1, int(HEAD)); grid = np.linspace(7.4, 17, 4000); at = np.interp(n, [float(leaves(a)) for a in grid], grid); last = 0; line = [7, 9, 11, 10, 9, 8, 7, 8, 9, 11, 12, 14, 13, 12, 11, 12, 14, 15, 16, 18, 16, 15, 14, 15, 16, 18, 19, 21, 19, 18, 16, 14]; c = 0
    for a in at:
        if a - last < .235: continue
        last = a; s = note(line[c % len(line)]); v = .26 + .10 * (c % 4 == 0); k.add(pluck(N(s + 12), 1.9, .60, .9958, c), a, v, -.25 + .1 * np.sin(c), .35); k.add(pluck(N(s), 1.6, .5, .995, c + 90), a + .010, v * .45, -.2, .3); c += 1
        if a > 9.8 and c % 2: k.add(thump(165 if c % 4 == 1 else 215, 66, .36), a, .34 if c % 4 == 1 else .17, .15, .25)
    # leaves in the wind: thousands of dry blades brushing
    dens = lambda a: float(np.interp(a, [10.4, 12, 15, 17.5, 19.5, 22, 23.2], [0, .55, .9, .5, 1., .8, 0]))
    for i in range(1700):
        a = g.uniform(10.4, 23.2)
        if g.uniform() < dens(a) * min(1.3, .35 + .5 * float(gust(3, 1.0)(a))): d = g.uniform(.012, .055); m = int(d * SR); x = np.arange(m) / m; k.add(g.normal(size=m) * np.sin(np.pi * x) ** 2 * np.sin(2 * np.pi * g.uniform(1800, 6200) * x * d), a, g.uniform(.012, .055), g.uniform(-1, 1), .3)
    # the desert opens
    d = 2.6; x = tt(d); k.add(np.stack([sweep(noise(d, 60 + s), 240 * np.exp(x / d * 1.9), .9)[1] for s in (0, 1)]) * (x / d) ** 2 * env(d, .1, .25), 13.4, .42, send=.4); k.add(thump(92, 28, 1.7), 15.85, .75, 0, .35)
    for i, s in enumerate((14, 18, 21, 25)): k.add(bell(N(note(s)), 3.6, i + 7), 15.85 + i * .12, .050, -.5 + .33 * i, .85)
    # ripening: four soft notes close by
    for i, (a, s) in enumerate(((19.0, 21), (19.7, 19), (20.4, 18), (21.1, 16), (21.6, 15))): k.add(pluck(N(note(s)), 2.4, .52, .9966, 300 + i), a, .26, -.1, .45)
    # it lets go: a snap, a held breath, the drop, the landing
    k.add(band(noise(.03, 77), 1500, 7000) * env(.03, .0008, .027), LET_GO, .55, 0, .5); k.add(pluck(N(28), 1.2, .8, .99, 401), LET_GO, .16, 0, .6); d = land - LET_GO; x = tt(d); k.add(np.stack([sweep(noise(d, 80 + s), 260 + 1700 * (x / d) ** 2, 2.0)[1] for s in (0, 1)]) * (x / d) ** 2.4 * env(d, .05, .02), LET_GO, .55, send=.25); f = 900 * np.exp(-x / d * 1.6); k.add(np.sin(2 * np.pi * np.cumsum(f) / SR) * (x / d) ** 1.5 * env(d, .2, .05), LET_GO, .05, 0, .5)
    k.add(thump(118, 34, 1.1), land, 1.0, 0, .25); d = .55; x = tt(d); k.add(np.stack([band(noise(d, 90 + s), 500, 8500) for s in (0, 1)]) * np.exp(-x / .07) * np.clip(x / .002, 0, 1), land, .55, send=.25)
    for i in range(260): a = land + .05 + g.exponential(.26); d = g.uniform(.003, .010); k.add(band(noise(d + .01, 200 + i), 2500, 11000) * env(d + .01, .0006, d), a, g.uniform(.02, .10) * np.exp(-(a - land) / .8), g.uniform(-.9, .9), .2)
    # what is left: the opening notes again, slower
    for i, (a, s) in enumerate(((24.55, 14), (25.15, 11), (25.75, 9), (26.35, 7))): k.add(pluck(N(note(s) + 12), 2.8, .5, .9972, 500 + i), a, .24, -.2 + .1 * i, .5)
    x = k.master(); n = int(.5 * SR); x[:, :int(.05 * SR)] *= np.linspace(0, 1, int(.05 * SR)); x[:, -n:] *= np.linspace(1, .3, n)
    with wave.open(path, "wb") as f: f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes((x.T * 32767).astype("<i2").tobytes())
    return x


if __name__ == "__main__": build(sys.argv[1] if len(sys.argv) > 1 else "out/the_date.wav"); print("sound written")
