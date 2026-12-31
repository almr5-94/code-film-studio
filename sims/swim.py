"""Rigging & skinning, and procedural animation, for anything with a backbone.

The rig is one flexible spine.  Every skin point remembers how far along the spine it sits and its
offset from it; when the spine bends, the skin follows smoothly.  The swimming itself is a wave that
travels from head to tail and grows as it goes, laid on top of the path the fish is following, so a
fish that turns bends its whole body around the turn.
"""
import math
import numpy as np
from numba import njit, prange
from film.core import unit

GAITS = {  # amplitude at nose, middle and tail (body lengths), waves along the body, stiffness of the front
    "kingfish": dict(amp=(.010, .004, .088), waves=.95, power=2.3),
    "sardine": dict(amp=(.014, .006, .085), waves=1.05, power=2.0),
}


def spine(path, t, length, phase, gait, effort=1.0, n=48, bank=.55, back=None):
    """Frames along the backbone, nose first.  path(t) gives the nose position at time t."""
    s = np.linspace(0, 1, n)
    # walk back along the path until one body length has been covered
    T = t - np.arange(170) / 60.0; P = np.asarray(path(T)) if back is None else back      # path takes an array of times
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    C = np.stack([np.interp(s * length, d, P[:, j]) for j in range(3)], -1)
    far = s * length > d[-1]
    if far.any():
        dirn = unit(P[-1] - P[-2] + 1e-9); C[far] = P[-1] + dirn * (s[far] * length - d[-1])[:, None]
    # smooth the bend: a backbone is stiffer than a line drawn in water
    for _ in range(10): C[1:-1] = .25 * C[:-2] + .5 * C[1:-1] + .25 * C[2:]
    X = unit(-np.gradient(C, axis=0)); up = np.array([0, 0, 1.0])
    L = unit(np.cross(up, X)); U = np.cross(X, L)
    # lean into turns
    turn = np.einsum("ij,ij->i", np.gradient(X, axis=0) * n, L).mean()
    a = np.clip(turn * bank, -.9, .9); L, U = L * math.cos(a) - U * math.sin(a), U * math.cos(a) + L * math.sin(a)
    g = GAITS[gait]; a0, a1, a2 = g["amp"]
    amp = np.interp(s, [0, .3, 1], [a0, a1, a1]) + (a2 - a1) * s ** g["power"]
    w = effort * amp * np.sin(2 * np.pi * (g["waves"] * s) - phase)
    C = C + L * (w * length)[:, None]
    X = unit(-np.gradient(C, axis=0)); L = unit(L - X * np.einsum("ij,ij->i", L, X)[:, None]); U = np.cross(X, L)
    return C, X, L, U


@njit(parallel=True, fastmath=True, cache=True)
def bend(V, N, low, hinge, C, X, L, U, size, jaw, flare):
    """Skin the fish: V, N are the rest shape (unit length), the frames come from spine()."""
    n = len(V); m = len(C); Q = np.empty((n, 3), np.float32); M = np.empty((n, 3), np.float32)
    cj, sj = math.cos(jaw), math.sin(jaw); cu, su = math.cos(-jaw * .28), math.sin(-jaw * .28)
    for i in prange(n):
        x, y, z = V[i, 0], V[i, 1], V[i, 2]; a, b, c = N[i, 0], N[i, 1], N[i, 2]
        # jaw: points under the lip line turn down around the hinge, the snout lifts a little
        w = min(max((x - hinge[0] + .022) / .040, 0.), 1.); w = w*w*(3 - 2*w)
        if low[i] > 0:
            co, si = 1 + (cj - 1)*w, sj*w
        else:
            co, si = 1 + (cu - 1)*w, su*w
        dx, dz = x - hinge[0], z - hinge[1]
        x, z = hinge[0] + dx*co + dz*si, hinge[1] - dx*si + dz*co
        a, c = a*co + c*si, -a*si + c*co
        if .25 < x < .40: y *= 1 + flare * (1 - abs(x - .325) / .075)
        s = min(max((.5 - x), -.02), 1.03) * (m - 1); k = min(max(int(s), 0), m - 2); u = s - k
        for j in range(3):
            cx = C[k, j]*(1-u) + C[k+1, j]*u; lx = L[k, j]*(1-u) + L[k+1, j]*u; ux = U[k, j]*(1-u) + U[k+1, j]*u; xx = X[k, j]*(1-u) + X[k+1, j]*u
            Q[i, j] = cx + (y*lx + z*ux) * size; M[i, j] = a*xx + b*lx + c*ux
        l = 1 / math.sqrt(M[i, 0]**2 + M[i, 1]**2 + M[i, 2]**2 + 1e-12)
        for j in range(3): M[i, j] *= l
    return Q, M


class Fish:
    """A rigged fish: give it a path and a time, get back moving skin."""
    def __init__(self, kind, size, step=.0028):
        from models.fish import fish
        self.kind, self.size = kind, size
        d = fish(kind, step); self.d = d
        self.v, self.n = d["v"].astype(np.float32), d["n"].astype(np.float32); self.low, self.hinge = d["low"].astype(np.float32), d["hinge"].astype(float)

    def mesh(self):
        from film.core import Mesh
        return Mesh(self.d["v"], self.d["f"], self.d["rest"], n=self.d["n"])

    def pose(self, path, t, phase, effort=1.0, jaw=0.0, flare=0.0, bank=.55):
        fr = spine(path, t, self.size, phase, self.kind, effort, bank=bank)
        return bend(self.v, self.n, self.low, self.hinge, *fr, self.size, jaw, flare)

    def still(self, phase, effort=1.0, turn=0.0):
        """A pose centred on the origin, for crowds that share a few shapes."""
        path = lambda a: np.array([a, .5 * turn * a * a, 0.0])
        s = np.linspace(0, 1, 32); C = np.stack([.5 - s, .5 * turn * (.5 - s) ** 2, 0 * s], -1)
        X = unit(-np.gradient(C, axis=0)); L = np.cross([0, 0, 1.0], X); U = np.cross(X, L); g = GAITS[self.kind]
        a0, a1, a2 = g["amp"]; amp = np.interp(s, [0, .3, 1], [a0, a1, a1]) + (a2 - a1) * s ** g["power"]
        C = C + L * (effort * amp * np.sin(2 * np.pi * g["waves"] * s - phase))[:, None]; X = unit(-np.gradient(C, axis=0)); L = unit(np.cross([0, 0, 1.0], X)); U = np.cross(X, L)
        return bend(self.v, self.n, self.low, self.hinge, C, X, L, U, 1.0, 0.0, 0.0)
