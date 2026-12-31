"""Dune building: wind lifts parcels of sand, carries them, and drops them where it is weak.

Two rules make a desert.  Sand in the shelter of a slope stays put, and a slope steeper than sand can
hold slides until it can.  Nothing else is told to the computer; the crests appear by themselves.
"""
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter


@njit(cache=True)
def _slide(H, x, y, n, rest):
    """let sand run downhill from (x, y) until no neighbour is more than `rest` lower"""
    for _ in range(64):
        best = 0.0; bx = by = 0
        for ax, ay in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            d = H[x, y] - H[(x + ax) % n, (y + ay) % n]
            if d > best: best = d; bx, by = (x + ax) % n, (y + ay) % n
        if best <= rest: return
        H[x, y] -= 1; H[bx, by] += 1; x, y = bx, by


@njit(cache=True)
def _climb(H, x, y, n, rest):
    """the hole left by a lifted parcel is filled from above"""
    for _ in range(64):
        best = 0.0; bx = by = 0
        for ax, ay in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            d = H[(x + ax) % n, (y + ay) % n] - H[x, y]
            if d > best: best = d; bx, by = (x + ax) % n, (y + ay) % n
        if best <= rest: return
        H[x, y] += 1; H[bx, by] -= 1; x, y = bx, by


@njit(cache=True)
def blow(H, moves, hop, rest, shade, on_sand, on_rock, seed):
    n = H.shape[0]; np.random.seed(seed)
    for _ in range(moves):
        x, y = np.random.randint(n), np.random.randint(n)
        if H[x, y] < 1: continue
        shelter = False
        for k in range(1, 24):
            if H[(x - k) % n, y] - H[x, y] > shade * k: shelter = True; break
        if shelter: continue
        H[x, y] -= 1; _climb(H, x, y, n, rest); px = x
        while True:
            px = (px + hop) % n; hidden = False
            for k in range(1, 24):
                if H[(px - k) % n, y] - H[px, y] > shade * k: hidden = True; break
            if hidden or np.random.random() < (on_sand if H[px, y] >= 1 else on_rock): H[px, y] += 1; _slide(H, px, y, n, rest); break


def dunes(n=384, depth=6, rounds=420, seed=4, rest=2.0, shade=.8):
    """Relief on a repeating square: cells along the wind (x) by cells across it; heights in slabs. rest is the steepest step that holds."""
    g = np.random.default_rng(seed); H = np.floor(depth + g.uniform(-1.5, 1.5, (n, n)) + gaussian_filter(g.normal(size=(n, n)), 9, mode="wrap") * 22).clip(0); blow(H, n * n * rounds, 5, rest, shade, .6, .4, seed); return H


class Desert:
    """A smooth, endless surface read from the dune relief: height(x, y) in metres. calm=(x, y, radius) is kept level for the subject."""
    def __init__(self, cell=1.1, slab=.36, calm=(0, 0, 9.), seed=4, n=384, rounds=420, turn=0.0):
        from film.timeline import bake
        H = bake("dunes", _dunes, n, seed, rounds)["H"]; self.H = gaussian_filter(H, 1.6, mode="wrap") * slab; self.cell, self.calm, self.n, self.turn = cell, calm, n, turn; self.base = 0.0; self.base = self.height(np.array([calm[0]]), np.array([calm[1]]), raw=True)[0]
    def height(self, x, y, raw=False):
        from scipy.ndimage import map_coordinates
        x, y = np.asarray(x, float), np.asarray(y, float); c, s = np.cos(self.turn), np.sin(self.turn); u, v = (c * x + s * y) / self.cell, (c * y - s * x) / self.cell; h = map_coordinates(self.H, [u.ravel() % self.n, v.ravel() % self.n], order=3, mode="grid-wrap").reshape(u.shape)
        if raw: return h
        d = np.hypot(x - self.calm[0], y - self.calm[1]) / self.calm[2]; w = np.clip((d - 1) / 3.2, 0, 1); w = w * w * (3 - 2 * w); return (h - self.base) * w + .045 * np.sin(x * .55 + .4) * np.cos(y * .43 + 1) + .012 * np.sin(x * 1.7 + y * .9)
    def mesh(self, centre=(0, 0), near=.02, reach=900., n=900):
        """a sheet that is fine at the centre and coarse at the horizon"""
        from models.sdf import sheet
        b = np.arcsinh(reach / near / n * 2) if reach / near / n > 1 else 1.0
        for _ in range(30): b = np.arcsinh(reach * b * 2 / (n * near))
        q = np.sinh(np.linspace(-1, 1, n) * b) / np.sinh(b) * reach; x, y = np.meshgrid(q + centre[0], q + centre[1]); z = self.height(x, y); return sheet(np.stack([x, y, z], -1))


def _dunes(n, seed, rounds): return dict(H=dunes(n, seed=seed, rounds=rounds).astype(np.float32))
