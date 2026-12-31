"""Position-based dynamics: ropes and nets.

A rope is a row of points that must stay a fixed distance apart.  Each small step lets every point fly
freely, then walks the row and pulls neighbours back to the right distance.  Weight, tension, slack and
sway all come out of that one correction.
"""
import math
import numpy as np
from numba import njit


@njit(fastmath=True, cache=True)
def solve(X, V, W, pairs, L, comp, dt, g, drag, wind, pin, pinpos, it):
    n = len(X); O = X.copy()
    for i in range(n):
        if W[i] == 0: continue
        k = math.exp(-drag[i] * dt)
        for c in range(3):
            V[i, c] = wind[c] + (V[i, c] - wind[c]) * k + dt * g[i] * (c == 2)
            X[i, c] += dt * V[i, c]
    for a in range(len(pin)):
        for c in range(3): X[pin[a], c] = pinpos[a, c]
    lam = np.zeros(len(pairs))
    for _ in range(it):
        for m in range(len(pairs)):
            i, j = pairs[m]; w = W[i] + W[j]
            if w == 0: continue
            dx, dy, dz = X[i, 0]-X[j, 0], X[i, 1]-X[j, 1], X[i, 2]-X[j, 2]; d = math.sqrt(dx*dx + dy*dy + dz*dz) + 1e-12
            al = comp[m] / (dt*dt); C = d - L[m]
            if comp[m] < 0 and C < 0: continue            # slack threads only pull, never push
            al = abs(al); dl = (-C - al*lam[m]) / (w + al); lam[m] += dl; s = dl / d
            X[i, 0] += W[i]*s*dx; X[i, 1] += W[i]*s*dy; X[i, 2] += W[i]*s*dz; X[j, 0] -= W[j]*s*dx; X[j, 1] -= W[j]*s*dy; X[j, 2] -= W[j]*s*dz
    for i in range(n):
        for c in range(3): V[i, c] = (X[i, c] - O[i, c]) / dt


class Rope:
    def __init__(self, start, end, n=60, slack=1.0, end_mass=0.0, sea=None, seed=0):
        a, b = np.asarray(start, float), np.asarray(end, float); u = np.linspace(0, 1, n)[:, None]
        self.X = a + (b - a) * u; self.X[:, 0] += .02 * np.sin(u[:, 0] * 9 + seed); self.V = np.zeros((n, 3)); self.W = np.ones(n); self.n = n
        if end_mass: self.W[-1] = 1 / end_mass
        self.pairs = np.r_[np.c_[np.arange(n-1), np.arange(1, n)], np.c_[np.arange(n-2), np.arange(2, n)]]; l = np.linalg.norm(b - a) * slack / (n - 1)
        self.L = np.r_[np.full(n-1, l), np.full(n-2, 2*l*.985)]; self.comp = np.r_[np.full(n-1, 1e-8), np.full(n-2, 3e-3)]; self.sea = sea

    def bake(self, T, fps, pins, sub=10, it=24, wind=lambda t: (0, 0, 0), warm=1.0, stretch=None):
        """pins: {node: function of time -> position}; stretch(t) pays rope out or hauls it in"""
        idx = np.array(list(pins), int) % self.n; fs = list(pins.values()); out = []; dt = 1 / fps / sub
        def go(t):
            z = self.X[:, 2]; wet = z < (self.sea if self.sea is not None else -1e9); g = np.where(wet, -2.2, -9.81); dr = np.where(wet, 3.2, .35)
            solve(self.X, self.V, self.W, self.pairs, self.L * (1.0 if stretch is None else stretch(t)), self.comp, dt, g, dr, np.asarray(wind(t), float), idx, np.array([f(t) for f in fs], float), it)
        for _ in range(int(warm / dt)): go(0.0)
        for k in range(int(T * fps) + 2):
            out.append(self.X.copy())
            for s in range(sub): go((k + (s + 1) / sub) / fps)
        self.fps, self.P = fps, np.stack(out)

    def at(self, t):
        f = min(max(t * self.fps, 0), len(self.P) - 1.001); i = int(f); return self.P[i] * (1 - f + i) + self.P[i + 1] * (f - i)
