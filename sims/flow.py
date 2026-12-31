"""Flow field simulation: small things carried, and slowly turned, by moving water.

The water is a stack of random swirls built so that it never piles up or thins out (a divergence-free
field).  Each drifting body follows the current and spins at half the local vorticity; long, thin
bodies also swing to line up with the stretch, the way real diatom chains tumble.
"""
import math
import numpy as np
from numba import njit, prange


def swirls(n=28, size=1.0, speed=1.0, seed=1):
    """n wave trains; the push direction is always square to the wave direction"""
    g = np.random.default_rng(seed)
    k = g.normal(size=(n, 3)); k /= np.linalg.norm(k, axis=1, keepdims=True)
    mag = 2 * np.pi / size * g.uniform(.35, 1.8, n)
    a = np.cross(k, g.normal(size=(n, 3))); a /= np.linalg.norm(a, axis=1, keepdims=True)
    a *= (speed * (mag * size / 6.3) ** -.8 / math.sqrt(n / 2))[:, None]
    return k * mag[:, None], a, g.uniform(0, 6.283, n), g.uniform(-.6, .6, n) * speed / size * 3


@njit(fastmath=True, cache=True)
def field(x, t, K, A, ph, om, body, push, rad, u, J):
    """velocity u and its gradient J at x; a moving body (e.g. a swimming copepod) shoves water aside"""
    for i in range(3):
        u[i] = 0.
        for j in range(3): J[i, j] = 0.
    for m in range(len(K)):
        a = K[m, 0]*x[0] + K[m, 1]*x[1] + K[m, 2]*x[2] + ph[m] + om[m]*t
        c, s = math.cos(a), math.sin(a)
        for i in range(3):
            u[i] += A[m, i]*c
            for j in range(3): J[i, j] -= A[m, i]*K[m, j]*s
    d0, d1, d2 = x[0]-body[0], x[1]-body[1], x[2]-body[2]
    r2 = d0*d0 + d1*d1 + d2*d2 + rad*rad*.3; r = math.sqrt(r2); q = rad**3 / (2*r2*r)
    dp = (d0*push[0] + d1*push[1] + d2*push[2]) / r2
    u[0] += q*(3*dp*d0 - push[0]); u[1] += q*(3*dp*d1 - push[1]); u[2] += q*(3*dp*d2 - push[2])


@njit(parallel=True, fastmath=True, cache=True)
def drift(X, D, U, lam, t, dt, K, A, ph, om, body, push, rad):
    """Advance positions X and the two body axes D (long axis) and U (side axis)."""
    for i in prange(len(X)):
        u = np.empty(3); J = np.empty((3, 3)); y = np.empty(3)
        field(X[i], t, K, A, ph, om, body, push, rad, u, J)
        for c in range(3): y[c] = X[i, c] + .5*dt*u[c]
        field(y, t + .5*dt, K, A, ph, om, body, push, rad, u, J)
        for c in range(3): X[i, c] += dt*u[c]
        for V, l in ((D, lam[i]), (U, 0.0)):
            v = V[i]; du = np.zeros(3); s = 0.
            for a in range(3):
                for b in range(3):
                    W, E = .5*(J[a, b] - J[b, a]), .5*(J[a, b] + J[b, a])
                    du[a] += (W + l*E)*v[b]
            s = du[0]*v[0] + du[1]*v[1] + du[2]*v[2]
            for a in range(3): V[i, a] = v[a] + dt*(du[a] - s*v[a])
        n = math.sqrt(D[i, 0]**2 + D[i, 1]**2 + D[i, 2]**2)
        for a in range(3): D[i, a] /= n
        s = U[i, 0]*D[i, 0] + U[i, 1]*D[i, 1] + U[i, 2]*D[i, 2]
        for a in range(3): U[i, a] -= s*D[i, a]
        n = math.sqrt(U[i, 0]**2 + U[i, 1]**2 + U[i, 2]**2)
        for a in range(3): U[i, a] /= n


class Drift:
    def __init__(self, n, box, size, speed, stretch, seed=2):
        g = np.random.default_rng(seed)
        self.X = g.uniform(-1, 1, (n, 3)) * box; self.D = g.normal(size=(n, 3)); self.D /= np.linalg.norm(self.D, axis=1, keepdims=True)
        self.U = np.cross(self.D, g.normal(size=(n, 3))); self.U /= np.linalg.norm(self.U, axis=1, keepdims=True)
        self.lam = np.broadcast_to(np.asarray(stretch, float), (n,)).copy(); self.f = swirls(size=size, speed=speed, seed=seed)

    def bake(self, T, fps, body=None, rad=1e-9, sub=3):
        out = []; dt = 1 / fps / sub
        for k in range(int(T * fps) + 2):
            out.append((self.X.copy(), self.D.copy(), self.U.copy()))
            for s in range(sub):
                t = k / fps + s * dt; b = np.zeros(3) if body is None else np.asarray(body(t), float); v = np.zeros(3) if body is None else (np.asarray(body(t + 1e-3)) - b) / 1e-3
                drift(self.X, self.D, self.U, self.lam, t, dt, *self.f, b, v, rad)
        self.fps = fps; self.P, self.Q, self.R = (np.stack([o[i] for o in out]) for i in range(3))

    def at(self, t):
        f = min(max(t * self.fps, 0), len(self.P) - 1.001); i = int(f); w = f - i
        l = lambda a: a[i] * (1 - w) + a[i + 1] * w
        X, D, U = l(self.P), l(self.Q), l(self.R); D = D / np.linalg.norm(D, axis=1, keepdims=True)
        U = U - D * (U * D).sum(1, keepdims=True); U /= np.linalg.norm(U, axis=1, keepdims=True)
        return X, np.stack([D, U, np.cross(D, U)], -1)
