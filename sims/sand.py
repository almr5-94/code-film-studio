"""Blown sand: grains that hop.

Wind is still at the ground and quick just above it.  A grain thrown up into the fast air is carried
off, falls, and knocks other grains loose where it lands.  That one hop is how deserts move.
"""
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def hop(P, V, live, gust, along, lo, hi, dt, up, seed):
    """One step for every grain: gravity, drag towards the wind at its height, and the bounce. Leaving the box brings it in at the windward side."""
    G = 9.81; n = len(P)
    for i in prange(n):
        z = max(P[i, 2], 2e-4); w = gust * min(np.log(1 + z / .0011) * .24, 1.25); k = 5.5
        ax, ay = k * (w * along[0] - V[i, 0]), k * (w * along[1] - V[i, 1])
        V[i, 0] += ax * dt; V[i, 1] += ay * dt; V[i, 2] += (-G - 1.4 * V[i, 2]) * dt
        for c in range(3): P[i, c] += V[i, c] * dt
        r = np.sin((i * 12.9898 + seed * 78.233)) * 43758.5453; r -= np.floor(r); q = np.sin((i * 39.425 + seed * 11.135)) * 24634.633; q -= np.floor(q)
        if P[i, 2] <= 0 and V[i, 2] < 0:
            P[i, 2] = 1e-5; s = np.hypot(V[i, 0], V[i, 1])
            if r < .62 and s > .15: V[i, 2] = up * (.25 + .95 * q) * min(s, 1.6); V[i, 0] *= .55; V[i, 1] = V[i, 1] * .4 + (q - .5) * .25 * s
            elif r > .95:      # knocked loose: it leaves low and forward, never straight up
                go = gust * (.35 + .55 * q); V[i, 0] = go * along[0]; V[i, 1] = go * along[1] + (q - .5) * .12; V[i, 2] = up * (.12 + .5 * q * q) * gust
            else: V[i, 0] *= .1; V[i, 1] *= .1; V[i, 2] = 0.0
        for c in range(2):
            if P[i, c] > hi[c]: P[i, c] -= hi[c] - lo[c]
            elif P[i, c] < lo[c]: P[i, c] += hi[c] - lo[c]


def blown(n, box, T, fps, wind=lambda t: 1.0, along=(1.0, 0.0), up=.75, sub=8, seed=1, warm=1.0):
    """Bake n grains over a rectangle ((x0, y0), (x1, y1)); z is height above the ground. Returns P and V, frame by frame."""
    g = np.random.default_rng(seed); lo, hi = np.array(box[0], float), np.array(box[1], float); P = np.c_[g.uniform(lo[0], hi[0], n), g.uniform(lo[1], hi[1], n), g.exponential(.008, n)]; V = np.c_[g.uniform(0, .6, n), g.normal(size=n) * .05, g.uniform(-.2, .4, n)]; a = np.array(along, float); a /= np.linalg.norm(a); dt = 1 / fps / sub; o, q = [], []; c = 0
    for f in range(-int(warm * fps), int(T * fps) + 2):
        if f >= 0: o.append(P.astype(np.float32)); q.append(V.astype(np.float32))
        for s in range(sub): c += 1; hop(P, V, np.ones(n), float(wind(max(f / fps, 0))), a, lo, hi, dt, up, c % 9973)
    return np.stack(o), np.stack(q)


@njit(cache=True)
def _crater(P, V, still, dt, floor_k):
    for i in range(len(P)):
        if still[i]: continue
        V[i, 2] -= 9.81 * dt
        for c in range(3): V[i, c] *= 1 - 1.1 * dt; P[i, c] += V[i, c] * dt
        if P[i, 2] < 0 and V[i, 2] < 0: P[i, 2] = 0; V[i, 0] *= floor_k; V[i, 1] *= floor_k; V[i, 2] = 0; still[i] = abs(V[i, 0]) + abs(V[i, 1]) < .02


def burst(n, speed, T, fps, lean=(0, 0), seed=2, sub=6):
    """Sand thrown out of the ground by something landing: a low crown that leans the way it was hit. Starts at the origin."""
    g = np.random.default_rng(seed); a = g.uniform(0, 2 * np.pi, n); e = np.radians(np.clip(g.normal(46, 13, n), 8, 85)); s = speed * g.power(1.7, n) ** 2 * .9 + .03; V = np.c_[np.cos(a) * np.cos(e) * s, np.sin(a) * np.cos(e) * s, np.sin(e) * s]; V[:, :2] += np.asarray(lean, float) * speed * .25; P = np.c_[np.cos(a), np.sin(a), 0 * a] * (g.uniform(.2, 1, n) * .011)[:, None]; st = np.zeros(n, bool); o, q = [], []
    for f in range(int(T * fps) + 2):
        o.append(P.astype(np.float32)); q.append((V * ~st[:, None]).astype(np.float32))
        for _ in range(sub): _crater(P, V, st, 1 / fps / sub, .55)
    return np.stack(o), np.stack(q)
