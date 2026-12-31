"""Fluid simulation: the splash when something bursts through the surface.

FLIP: a million-odd water particles carry the motion, a grid makes sure water is never squeezed.  Every
step the particles hand their speed to the grid, the grid solves for the pressure that keeps the water
incompressible around the moving body, and hands the change back.
"""
import math, time
import numpy as np
from numba import njit, prange


@njit(fastmath=True, cache=True)
def _p2g(X, V, dx, U, W, off):
    nx, ny, nz = U.shape
    for i in range(len(X)):
        a, b, c = X[i, 0]/dx - off[0], X[i, 1]/dx - off[1], X[i, 2]/dx - off[2]; x, y, z = int(a), int(b), int(c)
        if a < 0 or b < 0 or c < 0 or x >= nx-1 or y >= ny-1 or z >= nz-1: continue
        a -= x; b -= y; c -= z
        for p in range(2):
            for q in range(2):
                for r in range(2):
                    w = (a if p else 1-a)*(b if q else 1-b)*(c if r else 1-c); U[x+p, y+q, z+r] += w*V[i]; W[x+p, y+q, z+r] += w


@njit(parallel=True, fastmath=True, cache=True)
def _g2p(X, V, dx, U, D, off, flip):
    nx, ny, nz = U.shape
    for i in prange(len(X)):
        a = min(max(X[i, 0]/dx - off[0], 0.), nx-1.001); b = min(max(X[i, 1]/dx - off[1], 0.), ny-1.001); c = min(max(X[i, 2]/dx - off[2], 0.), nz-1.001); x, y, z = int(a), int(b), int(c); a -= x; b -= y; c -= z; s = d = 0.
        for p in range(2):
            for q in range(2):
                for r in range(2): w = (a if p else 1-a)*(b if q else 1-b)*(c if r else 1-c); s += w*U[x+p, y+q, z+r]; d += w*D[x+p, y+q, z+r]
        V[i] = flip*(V[i] + d) + (1-flip)*s


@njit(parallel=True, fastmath=True, cache=True)
def _press(P, B, F, S, it, om):
    nx, ny, nz = P.shape
    for k in range(it):
        for col in range(2):
            for i in prange(1, nx-1):
                for j in range(1, ny-1):
                    for l in range(1 + (i + j + col + 1) % 2, nz-1, 2):
                        if F[i, j, l] != 1: continue
                        n = S[i+1, j, l] + S[i-1, j, l] + S[i, j+1, l] + S[i, j-1, l] + S[i, j, l+1] + S[i, j, l-1]
                        if n == 0: continue
                        s = P[i+1, j, l]*S[i+1, j, l] + P[i-1, j, l]*S[i-1, j, l] + P[i, j+1, l]*S[i, j+1, l] + P[i, j-1, l]*S[i, j-1, l] + P[i, j, l+1]*S[i, j, l+1] + P[i, j, l-1]*S[i, j, l-1]
                        P[i, j, l] += om*((s - B[i, j, l])/n - P[i, j, l])


@njit(parallel=True, fastmath=True, cache=True)
def _nearest(p, C, d, u):
    for i in prange(len(p)):
        for c in C:
            ex, ey, ez = c[3]-c[0], c[4]-c[1], c[5]-c[2]; x, y, z = p[i, 0]-c[0], p[i, 1]-c[1], p[i, 2]-c[2]
            h = min(max((x*ex + y*ey + z*ez)/max(ex*ex + ey*ey + ez*ez, 1e-12), 0.), 1.); k = math.sqrt((x-h*ex)**2 + (y-h*ey)**2 + (z-h*ez)**2) - c[6]
            if k < d[i]: d[i] = k; u[i, 0] = c[7]; u[i, 1] = c[8]; u[i, 2] = c[9]


def _capsules(p, C):
    """distance to the body and the speed of its surface; C rows: a(3) b(3) radius velocity(3)"""
    q = np.ascontiguousarray(p.reshape(-1, 3), float); d = np.full(len(q), 9.0); u = np.zeros((len(q), 3)); _nearest(q, np.ascontiguousarray(C, float), d, u); return d.reshape(p.shape[:-1]), u.reshape(p.shape)


class Splash:
    """A tank with its rest surface at z = depth, open at the top. body(t) returns capsules in tank coordinates."""
    def __init__(self, size=(2.6, 2.6, 2.4), depth=1.0, dx=.034, ppc=8, seed=0):
        self.dx, self.depth = dx, depth; self.n = tuple(int(round(s/dx)) for s in size); g = np.random.default_rng(seed); h = dx/2; ax = [np.arange(h*.5 + dx, s - dx, h) for s in (self.n[0]*dx, self.n[1]*dx)] + [np.arange(h*.5 + dx, depth, h)]
        X = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3); self.X = X + g.uniform(-.25, .25, X.shape)*h; self.V = np.zeros_like(self.X)

    def run(self, T, fps, body, sub=4, flip=.97, keep_above=-.10, log=False):
        nx, ny, nz = self.n; dx = self.dx; off = [np.array(o) for o in ((0, .5, .5), (.5, 0, .5), (.5, .5, 0))]; sh = [(nx+1, ny, nz), (nx, ny+1, nz), (nx, ny, nz+1)]; X, V = self.X, self.V; cen = np.stack(np.meshgrid(*[(np.arange(k) + .5)*dx for k in self.n], indexing="ij"), -1); P = np.zeros(self.n); self.frames = []; t0 = time.time()
        X = X[_capsules(X, body(0.0))[0] > 0]; V = np.zeros_like(X)
        faces = [np.stack(np.meshgrid(*[(np.arange(s) + o)*dx for s, o in zip(sh[a], off[a])], indexing="ij"), -1) for a in range(3)]
        for k in range(int(T*fps) + 2):
            top = X[:, 2] > self.depth + keep_above; self.frames.append((X[top].astype(np.float32), V[top].astype(np.float32), self._heights(X)))
            for s in range(sub):
                t = (k + s/sub)/fps; dt = 1/fps/sub; C = body(t); V[:, 2] -= 9.81*dt; X = X + V*dt
                for a in range(3): lo, hi = dx*1.01, self.n[a]*dx - dx*1.01; m = X[:, a] < lo; X[m, a] = lo; V[m, a] = 0; m = X[:, a] > hi; X[m, a] = hi; V[m, a] = 0
                d, u = _capsules(X, C); m = d < 0
                if m.any():
                    e = 1e-3; q = X[m]; g = np.stack([_capsules(q + np.eye(3)[a]*e, C)[0] - _capsules(q - np.eye(3)[a]*e, C)[0] for a in range(3)], -1); g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9); X[m] = q - g*(d[m] - .002)[:, None]; vn = ((V[m] - u[m])*g).sum(1); V[m] -= g*np.minimum(vn, 0)[:, None]
                G, O = [], []
                for a in range(3): U = np.zeros(sh[a]); W = np.zeros(sh[a]); _p2g(X, V[:, a].copy(), dx, U, W, off[a]); U = np.where(W > 1e-9, U/np.maximum(W, 1e-9), 0); G.append(U); O.append(U.copy())
                F = np.zeros(self.n, np.int8); i = np.clip((X/dx).astype(int), 0, np.array(self.n) - 1); F[i[:, 0], i[:, 1], i[:, 2]] = 1; sd, su = _capsules(cen, C); S = np.ones(self.n); S[sd < 0] = 0; S[[0, -1]] = 0; S[:, [0, -1]] = 0; S[:, :, 0] = 0; F[S == 0] = 2
                for a in range(3):
                    sv = np.zeros(self.n); sv[sd < 0] = su[sd < 0][:, a]; sl = [slice(None)]*3; lo, hi = list(sl), list(sl); lo[a], hi[a] = slice(0, -1), slice(1, None); solid = np.zeros(sh[a], bool); val = np.zeros(sh[a]); m = [slice(None)]*3; m[a] = slice(1, -1); A, B = S[tuple(lo)] == 0, S[tuple(hi)] == 0; solid[tuple(m)] = A | B; val[tuple(m)] = np.where(A, sv[tuple(lo)], np.where(B, sv[tuple(hi)], 0)); e0, e1 = list(sl), list(sl); e0[a], e1[a] = 0, -1; solid[tuple(e0)] = solid[tuple(e1)] = True; G[a] = np.where(solid, val, G[a])
                cnt = np.bincount(np.ravel_multi_index(i.T, self.n), minlength=int(np.prod(self.n))).reshape(self.n); div = (np.diff(G[0], axis=0) + np.diff(G[1], axis=1) + np.diff(G[2], axis=2)) - .9*np.clip(cnt - 8.0, 0, 8)*dx/dt*.02; P *= .9; P[F != 1] = 0; _press(P, div, F, S, 45, 1.75)
                for a in range(3): sl = [slice(None)]*3; lo, hi, m = list(sl), list(sl), list(sl); lo[a], hi[a], m[a] = slice(0, -1), slice(1, None), slice(1, -1); ok = (S[tuple(lo)] > 0) & (S[tuple(hi)] > 0) & ((F[tuple(lo)] == 1) | (F[tuple(hi)] == 1)); G[a][tuple(m)] -= np.where(ok, P[tuple(hi)] - P[tuple(lo)], 0)
                for a in range(3): v = V[:, a].copy(); _g2p(X, v, dx, G[a], G[a] - O[a], off[a], flip); V[:, a] = v
            if log and k % 8 == 0: print(f"  splash frame {k}, {len(X)} particles, {time.time() - t0:.1f}s", flush=True)
        self.fps = fps; return self

    def _heights(self, X):
        """height of the continuous surface in every column (spray does not count)"""
        nx, ny, nz = self.n; i = np.clip((X/self.dx).astype(int), 0, np.array(self.n) - 1); c = np.bincount(np.ravel_multi_index(i.T, self.n), minlength=nx*ny*nz).reshape(self.n); full = np.cumprod(c[:, :, 1:] >= 3, axis=2).sum(2) + 1; return (full*self.dx).astype(np.float32)
