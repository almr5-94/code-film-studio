"""Rigid bodies: hard things that fall, knock, spin and roll.

Each body is a few balls fixed together.  When a ball touches the ground or another body, a push is
worked out that stops the two from sinking into each other, and the part of it off-centre makes them spin.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _turn(q, w, dt):
    x, y, z, s = q; a, b, c = w[0] * dt * .5, w[1] * dt * .5, w[2] * dt * .5; q[0] = x + a * s + b * z - c * y; q[1] = y - a * z + b * s + c * x; q[2] = z + a * y - b * x + c * s; q[3] = s - a * x - b * y - c * z; q /= np.sqrt((q ** 2).sum())
@njit(cache=True)
def _rot(q):
    x, y, z, w = q; return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


@njit(cache=True)
def _ground(H, x0, y0, cell, x, y):
    n, m = H.shape; u = min(max((x - x0) / cell, 0), n - 1.001); v = min(max((y - y0) / cell, 0), m - 1.001); i, j = int(u), int(v); a, b = u - i, v - j; h = (H[i, j] * (1 - a) + H[i + 1, j] * a) * (1 - b) + (H[i, j + 1] * (1 - a) + H[i + 1, j + 1] * a) * b; dx = ((H[i + 1, j] - H[i, j]) * (1 - b) + (H[i + 1, j + 1] - H[i, j + 1]) * b) / cell; dy = ((H[i, j + 1] - H[i, j]) * (1 - a) + (H[i + 1, j + 1] - H[i + 1, j]) * a) / cell; k = 1 / np.sqrt(1 + dx * dx + dy * dy); return h, np.array([-dx * k, -dy * k, k])


@njit(cache=True)
def _push(i, j, r, rj, n, deep, V, W, Q, inv, spin, bounce, grip, dt, soft):
    """impulse between body i and body j (-1: the ground) at arms r, rj along n"""
    R = _rot(Q[i]); Ii = R @ np.diag(1 / spin[i]) @ R.T; vi = V[i] + np.cross(W[i], r); vj = np.zeros(3)
    if j >= 0: Rj = _rot(Q[j]); Ij = Rj @ np.diag(1 / spin[j]) @ Rj.T; vj = V[j] + np.cross(W[j], rj)
    rel = vi - vj; vn = rel @ n; k = inv[i] + n @ np.cross(Ii @ np.cross(r, n), r)
    if j >= 0: k += inv[j] + n @ np.cross(Ij @ np.cross(rj, n), rj)
    want = max(-bounce * vn if vn < -.25 else 0.0, 0) + soft * max(deep - 2e-4, 0) / dt; jn = max((want - vn) / k, 0.0)
    if jn <= 0: return
    tv = rel - vn * n; tl = np.sqrt(tv @ tv); p = jn * n
    if tl > 1e-7:
        t = tv / tl; kt = inv[i] + t @ np.cross(Ii @ np.cross(r, t), r)
        if j >= 0: kt += inv[j] + t @ np.cross(Ij @ np.cross(rj, t), rj)
        p = p - t * min(tl / kt, grip * jn)
    V[i] += p * inv[i]; W[i] += Ii @ np.cross(r, p)
    if j >= 0: V[j] -= p * inv[j]; W[j] -= Ij @ np.cross(rj, p)


@njit(cache=True)
def advance(X, Q, V, W, free, balls, rad, inv, spin, H, x0, y0, cell, dt, steps, bounce, grip, roll):
    n, m = balls.shape[:2]
    for _ in range(steps):
        for i in range(n):
            if free[i]: V[i, 2] -= 9.81 * dt
        C = np.empty((n, m, 3))
        for i in range(n):
            R = _rot(Q[i])
            for a in range(m): C[i, a] = R @ balls[i, a]
        for it in range(3):
            for i in range(n):
                if not free[i]: continue
                for a in range(m):
                    p = X[i] + C[i, a]; h, nn = _ground(H, x0, y0, cell, p[0], p[1]); d = rad[i, a] - (p[2] - h) * nn[2]
                    if d > 0:
                        _push(i, -1, C[i, a] - nn * rad[i, a], np.zeros(3), nn, d, V, W, Q, inv, spin, bounce, grip, dt, .08)
                        if it == 0: V[i] *= 1 - roll * .35 * dt; W[i] *= 1 - roll * dt
                for j in range(i + 1, n):
                    if not free[j] or ((X[i] - X[j]) ** 2).sum() > (3 * (rad[i, 0] + rad[j, 0]) + 2 * np.abs(balls[i]).max()) ** 2: continue
                    for a in range(m):
                        for b in range(m):
                            e = X[i] + C[i, a] - X[j] - C[j, b]; l = np.sqrt(e @ e); d = rad[i, a] + rad[j, b] - l
                            if d > 0 and l > 1e-9: q = e / l; _push(i, j, C[i, a] - q * rad[i, a], C[j, b] + q * rad[j, b], q, d, V, W, Q, inv, spin, bounce, grip, dt, .08)
        for i in range(n):
            if free[i]: X[i] += V[i] * dt; _turn(Q[i], W[i], dt)


class Bodies:
    """balls: (m, 3) centres inside one body, rad: (m,) their sizes; start: positions, turn: quaternions (x, y, z, w). ground(x, y) -> height."""
    def __init__(self, balls, rad, start, turn=None, mass=.01, ground=None, area=((-3, -3), (3, 3)), cell=.02):
        n = len(start); B = np.asarray(balls, float); r = np.asarray(rad, float); self.balls, self.rad = np.repeat(B[None], n, 0), np.repeat(r[None], n, 0); self.X = np.array(start, float); self.Q = np.tile([0., 0, 0, 1], (n, 1)) if turn is None else np.array(turn, float); self.V, self.W = np.zeros((n, 3)), np.zeros((n, 3)); self.free = np.zeros(n, bool); self.inv = np.full(n, 1 / mass)
        w = r ** 3 / (r ** 3).sum(); I = np.array([sum(w[k] * (.4 * r[k] ** 2 + B[k, (c + 1) % 3] ** 2 + B[k, (c + 2) % 3] ** 2) for k in range(len(r))) for c in range(3)]) * mass; self.spin = np.tile(I, (n, 1)); (x0, y0), (x1, y1) = area; self.g = (float(x0), float(y0), float(cell)); gx, gy = np.meshgrid(np.arange(x0, x1, cell), np.arange(y0, y1, cell), indexing="ij"); self.H = np.zeros(gx.shape) if ground is None else np.asarray(ground(gx, gy), float)
    def bake(self, T, fps, release, sub=60, bounce=.28, grip=.7, roll=9.0):
        """release: second at which each body lets go. Returns positions and quaternions per frame."""
        P, R = [], []
        for f in range(int(T * fps) + 2):
            P.append(self.X.copy()); R.append(self.Q.copy()); self.free |= np.asarray(release) <= f / fps; advance(self.X, self.Q, self.V, self.W, self.free, self.balls, self.rad, self.inv, self.spin, self.H, *self.g, 1 / fps / sub, sub, bounce, grip, roll)
        return np.stack(P), np.stack(R)
