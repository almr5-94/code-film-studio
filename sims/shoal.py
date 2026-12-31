"""Flocking simulation: hundreds of sardines that only know their neighbours.

Each fish keeps its distance, matches its neighbours' heading, stays with the group and avoids what it
fears.  Fear is catching: a fish that sees the hunter bolts, and its neighbours bolt because it did, so a
wave of flight crosses the shoal faster than the hunter swims.
"""
import math
import numpy as np
from numba import njit, prange


@njit(parallel=True, fastmath=True, cache=True)
def step(P, V, Fr, pred, pvel, centre, swirl, dt, body, cruise, burst, floor, roof):
    n = len(P); A = np.zeros((n, 3)); G = np.zeros(n)
    for i in prange(n):
        x, y, z = P[i, 0], P[i, 1], P[i, 2]; sp = math.sqrt(V[i, 0]**2 + V[i, 1]**2 + V[i, 2]**2) + 1e-9
        hx, hy, hz = V[i, 0]/sp, V[i, 1]/sp, V[i, 2]/sp
        s0 = s1 = s2 = a0 = a1 = a2 = c0 = c1 = c2 = 0.; w = 0.; caught = 0.
        for j in range(n):
            if j == i: continue
            dx, dy, dz = P[j, 0]-x, P[j, 1]-y, P[j, 2]-z
            r2 = dx*dx + dy*dy + dz*dz
            if r2 > 25*body*body: continue
            r = math.sqrt(r2) + 1e-9; ahead = (dx*hx + dy*hy + dz*hz) / r
            if ahead < -.75 and r > 1.2*body: continue      # nobody sees straight behind
            near = max(0., 1 - r / (1.15*body)); s0 -= dx/r*near; s1 -= dy/r*near; s2 -= dz/r*near * 1.3
            k = math.exp(-r / (1.6*body)); a0 += V[j, 0]*k; a1 += V[j, 1]*k; a2 += V[j, 2]*k; c0 += dx*k; c1 += dy*k; c2 += dz*k; w += k
            caught = max(caught, Fr[j] * (1 - r/(5*body)))
        f0 = f1 = f2 = 0.
        if w > 0:
            f0 += 3.0*(a0/w - V[i, 0]) + 1.6*c0/w/body*cruise; f1 += 3.0*(a1/w - V[i, 1]) + 1.6*c1/w/body*cruise; f2 += 3.0*(a2/w - V[i, 2]) + 1.0*c2/w/body*cruise
        f0 += 9*s0*cruise; f1 += 9*s1*cruise; f2 += 9*s2*cruise
        # mill around a common centre
        ox, oy, oz = x-centre[0], y-centre[1], z-centre[2]; o = math.sqrt(ox*ox + oy*oy) + 1e-9
        f0 += swirl[0]*(-oy/o)*cruise - swirl[1]*ox/swirl[2]*cruise; f1 += swirl[0]*(ox/o)*cruise - swirl[1]*oy/swirl[2]*cruise; f2 -= 1.4*swirl[1]*oz/swirl[2]*cruise
        # the hunter
        px, py, pz = x-pred[0], y-pred[1], z-pred[2]; pr = math.sqrt(px*px + py*py + pz*pz) + 1e-9; see = max(0., 1 - pr/(9*body))
        G[i] = max(Fr[i]*math.exp(-dt/.55), min(1., see*2.2), .93*caught if caught > .25 else 0.)
        if see > 0:
            pv = math.sqrt(pvel[0]**2 + pvel[1]**2 + pvel[2]**2) + 1e-9; al = (px*pvel[0] + py*pvel[1] + pz*pvel[2]) / pv
            qx, qy, qz = px - al*pvel[0]/pv, py - al*pvel[1]/pv, pz - al*pvel[2]/pv; q = math.sqrt(qx*qx + qy*qy + qz*qz) + .3*body
            b = 42*see*burst; f0 += b*(.75*qx/q + .35*px/pr); f1 += b*(.75*qy/q + .35*py/pr); f2 += b*.7*(.75*qz/q + .35*pz/pr)
        if z < floor: f2 += 30*(floor - z)
        if z > roof: f2 -= 30*(z - roof)
        want = cruise + (burst - cruise)*G[i]; f0 += 2.5*(want/sp - 1)*V[i, 0]; f1 += 2.5*(want/sp - 1)*V[i, 1]; f2 += 2.5*(want/sp - 1)*V[i, 2] - 1.2*V[i, 2]
        m = math.sqrt(f0*f0 + f1*f1 + f2*f2) + 1e-9; cap = (14 + 70*G[i])*cruise
        if m > cap: f0 *= cap/m; f1 *= cap/m; f2 *= cap/m
        A[i, 0], A[i, 1], A[i, 2] = f0, f1, f2
    for i in prange(n):
        Fr[i] = G[i]
        for c in range(3): V[i, c] += dt*A[i, c]
        s = math.sqrt(V[i, 0]**2 + V[i, 1]**2 + V[i, 2]**2) + 1e-9; hi = burst*1.25
        if s > hi:
            for c in range(3): V[i, c] *= hi/s
        for c in range(3): P[i, c] += dt*V[i, c]


class Shoal:
    def __init__(self, n, centre, radius, body=.15, cruise=.42, burst=2.4, seed=4):
        g = np.random.default_rng(seed); d = g.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
        self.P = np.asarray(centre) + d * (g.uniform(.12, 1, n) ** (1 / 3))[:, None] * np.asarray(radius)
        o = self.P - centre; self.V = np.stack([-o[:, 1], o[:, 0], 0 * o[:, 0]], -1); self.V *= cruise / np.maximum(np.linalg.norm(self.V, axis=1, keepdims=True), 1e-6); self.V += g.normal(size=(n, 3)) * .03
        self.F = np.zeros(n); self.body, self.cruise, self.burst = body, cruise, burst; self.c = np.asarray(centre, float); self.r = float(np.max(radius)); self.ph = g.uniform(0, 6.283, n); self.n = n

    def bake(self, T, fps, hunter, sub=4, floor=-3.6, roof=3.6, warm=3.0):
        out = []; dt = 1 / fps / sub; far = np.array([99., 99, 99]); w = np.array([1.5, .9, self.r])
        for _ in range(int(warm / dt)): step(self.P, self.V, self.F, far, far * 0, self.c, w, dt, self.body, self.cruise, self.burst, floor, roof)
        ph = self.ph.copy()
        for k in range(int(T * fps) + 2):
            out.append((self.P.copy(), self.V.copy(), ph.copy(), self.F.copy()))
            for s in range(sub):
                t = k / fps + s * dt; h = np.asarray(hunter(t), float); hv = (np.asarray(hunter(t + .01), float) - h) / .01
                step(self.P, self.V, self.F, h, hv, self.c, w, dt, self.body, self.cruise, self.burst, floor, roof)
                sp = np.linalg.norm(self.V, axis=1); ph += dt * 2 * np.pi * (1.5 + sp / self.body * .75)
        self.fps = fps; self.o = [np.stack([a[i] for a in out]) for i in range(4)]

    def at(self, t):
        f = min(max(t * self.fps, 0), len(self.o[0]) - 1.001); i = int(f); w = f - i
        return [a[i] * (1 - w) + a[i + 1] * w for a in self.o]


def frames(P, V, size):
    """One transform per fish: nose along the velocity, back up."""
    X = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9); L = np.cross([0, 0, 1.0], X); L /= np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-9); U = np.cross(X, L)
    M = np.zeros((len(P), 3, 4), np.float32); s = np.broadcast_to(np.asarray(size, float), (len(P),))[:, None]
    M[:, :, 0], M[:, :, 1], M[:, :, 2], M[:, :, 3] = X * s, L * s, U * s, P
    return M
