"""Growth that looks for something: roots after water, branches after light.

Scatter the thing it wants as points.  Every tip leans towards the points nearest to it and takes one
short step; a point that has been reached is used up.  Forks happen where two needs pull apart.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _reach(P, m, W, alive, see, use, pull, hits):
    """each living point tugs on its nearest node; returns how far the nearest node was from every point"""
    near = np.full(len(W), 1e9)
    for j in range(len(W)):
        if not alive[j]: continue
        b = -1; bd = see * see
        for i in range(m):
            d = (W[j, 0] - P[i, 0]) ** 2 + (W[j, 1] - P[i, 1]) ** 2 + (W[j, 2] - P[i, 2]) ** 2
            if d < bd: bd = d; b = i
        if b < 0: continue
        near[j] = np.sqrt(bd); q = max(near[j], 1e-9)
        for c in range(3): pull[b, c] += (W[j, c] - P[b, c]) / q
        hits[b] += 1
    return near


class Growth:
    """P nodes, up parent of each node, born step it appeared, thick final radius, used step at which each wanted point was reached"""
    def __init__(self, start, wanted, step, see, use, lean=(0, 0, 0), trunk=(), rounds=400, tip=.0004, power=2.4, seed=0):
        W = np.asarray(wanted, float); g = np.random.default_rng(seed); P = np.zeros((len(W) * 12 + 400, 3)); up = np.full(len(P), -1); born = np.zeros(len(P)); P[0] = start; m = 1
        for q in trunk: P[m] = q; up[m] = m - 1; born[m] = m; m += 1
        s0 = m; alive = np.ones(len(W), bool); used = np.full(len(W), np.inf); kids = np.zeros(len(P), int)
        for s in range(rounds):
            pull, hits = np.zeros((m, 3)), np.zeros(m, np.int64); near = _reach(P, m, W, alive, see, use, pull, hits); hit = alive & (near < use); used[hit] = s0 + s; alive[hit] = False; k = np.flatnonzero((hits > 0) & (kids[:m] < 3))
            if not len(k): break
            d = pull[k] / np.linalg.norm(pull[k], axis=1, keepdims=True).clip(1e-9) + np.asarray(lean, float) + g.normal(size=(len(k), 3)) * .16; new = P[k] + d / np.linalg.norm(d, axis=1, keepdims=True) * step; e = min(len(k), len(P) - m)
            if e < 1: break
            P[m:m + e] = new[:e]; up[m:m + e] = k[:e]; born[m:m + e] = s0 + s; np.add.at(kids, k[:e], 1); m += e
        self.P, self.up, self.born, self.used, self.wanted = P[:m], up[:m], born[:m], used, W; load = np.zeros(m); leaf = np.bincount(up[1:m], minlength=m) == 0; load[leaf] = tip ** power
        for i in range(m - 1, 0, -1): load[up[i]] += load[i]          # a limb is as thick as everything it feeds
        self.thick = load ** (1 / power); self.last = born[:m].max()
    def chains(self):
        """runs of nodes from each fork to a tip, thickest child first, so every run is one smooth tube"""
        m = len(self.P); child = [[] for _ in range(m)]
        for i in range(1, m): child[self.up[i]].append(i)
        out, todo = [], [(None, 0)]
        while todo:
            a, i = todo.pop(); c = [i] if a is None else [a, i]
            while child[i]: k = sorted(child[i], key=lambda q: -self.thick[q]); todo += [(i, q) for q in k[1:]]; i = k[0]; c.append(i)
            if len(c) > 1: out.append(np.array(c))
        return out
    def mesh(self, s, soft=9.0, sides=7, taper=6.0):
        """the plant at step s: tubes thin out to nothing where it has not grown yet; the triangle list never changes"""
        from models.sdf import tube
        from film.core import Mesh
        if not hasattr(self, "_c"):
            self._c = self.chains(); k = np.array([.25, .5, .25]); Q = self.P.copy()
            for _ in range(3):
                for c in self._c: q = Q[c]; q[1:-1] = .25 * q[:-2] + .5 * q[1:-1] + .25 * q[2:]; Q[c[1:]] = q[1:]
            self._q = Q
        a = np.clip((s - self.born) / soft, 0, 1); r = self.thick * a * (.45 + .55 * np.clip((s - self.born) / (soft * taper), 0, 1)); return Mesh.join([tube(self._q[c], np.maximum(r[c], 1e-7), sides, cap=False) for c in self._c])


def cone(n, tip, depth, wide, seed=0, shape=.8):
    """points spread through a widening space below a tip"""
    g = np.random.default_rng(seed); u = g.uniform(0, 1, n) ** .62; a = g.uniform(0, 2 * np.pi, n); r = wide * u ** shape * np.sqrt(g.uniform(0, 1, n)); return np.c_[r * np.cos(a), r * np.sin(a), -depth * u] + np.asarray(tip, float)
