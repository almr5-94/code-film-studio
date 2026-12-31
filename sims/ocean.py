"""Caustics & god rays, and the sea itself.

The sea is a sum of thousands of real wave trains (a Fourier sea).  Sunlight is bent through that
surface and landed at four depths: where rays bunch up you get the bright net on the sand, and the
same light net, seen through the water in between, becomes the god rays.
"""
import math
import numpy as np
from numba import njit, prange
G = 9.81


class Sea:
    def __init__(self, n=512, tile=40.0, wind=5.0, direction=0.5, amp=1.0, seed=3, chop=1.1, short=0.12):
        self.n, self.tile, self.chop = n, tile, chop
        k = np.fft.fftfreq(n, tile / n) * 2 * np.pi
        self.kx, self.ky = np.meshgrid(k, k)
        K = np.hypot(self.kx, self.ky); K[0, 0] = 1
        L = wind ** 2 / G
        c = (self.kx * math.cos(direction) + self.ky * math.sin(direction)) / K
        P = np.exp(-1 / (K * L) ** 2) / K ** 4 * (.25 + .75 * c ** 2) * np.where(c < 0, .35, 1.) * np.exp(-(K * short) ** 2)
        P[0, 0] = 0
        g = np.random.default_rng(seed)
        self.h0 = (g.normal(size=(n, n)) + 1j * g.normal(size=(n, n))) * np.sqrt(P)
        h = np.fft.ifft2(self.h0).real
        self.h0 *= amp * .045 * wind ** 1.35 / 5 ** 1.35 / h.std()
        self.w = np.sqrt(G * K); self.K = K
        self.hm = np.conj(np.roll(self.h0[::-1, ::-1], 1, (0, 1)))

    def at(self, t):
        """height, slopes, sideways push, foam on the tile at time t"""
        e = np.exp(1j * self.w * t)
        H = .5 * (self.h0 * e + self.hm * np.conj(e))
        f = lambda a: np.fft.ifft2(a).real
        h, sx, sy = f(H), f(1j * self.kx * H), f(1j * self.ky * H)
        dx, dy = -f(1j * self.kx / self.K * H) * self.chop, -f(1j * self.ky / self.K * H) * self.chop
        j = (1 + np.gradient(dx, self.tile / self.n, axis=1)) * (1 + np.gradient(dy, self.tile / self.n, axis=0))
        foam = np.clip((.72 - j) * 2.2, 0, 1)
        return h, sx, sy, dx, dy, foam

    def texture(self, t):
        h, sx, sy, dx, dy, foam = self.at(t)
        self.last = (h, dx, dy)
        return np.stack([h, sx, sy, foam], -1).astype(np.float32)

    def sample(self, x, y, a=None):
        a = self.last[0] if a is None else a
        return _bilinear(a, np.asarray(x, float).ravel() / self.tile * self.n - .5, np.asarray(y, float).ravel() / self.tile * self.n - .5).reshape(np.shape(x))


@njit(parallel=True, fastmath=True, cache=True)
def _bilinear(a, u, v):
    n = a.shape[0]; o = np.empty(len(u))
    for i in prange(len(u)):
        x0, y0 = math.floor(u[i]), math.floor(v[i]); fx, fy = u[i] - x0, v[i] - y0
        x0 %= n; y0 %= n; x1, y1 = (x0 + 1) % n, (y0 + 1) % n
        o[i] = (a[y0, x0]*(1-fx) + a[y0, x1]*fx)*(1-fy) + (a[y1, x0]*(1-fx) + a[y1, x1]*fx)*fy
    return o


def sea_mesh(sea, cx, cy, near=.03, reach=1500.0, n=700, hole=None):
    """A grid that is fine at the camera and coarse at the horizon, pushed into waves."""
    from film.core import Mesh
    s = np.linspace(-1, 1, n); b = np.arcsinh(reach / (near * n / 2)) if near > 0 else 1
    g = np.sinh(s * b) / np.sinh(b) * reach
    x, y = np.meshgrid(g + cx, g + cy)
    h, dx, dy = sea.last
    X = x + 0; Y = y + 0
    z = sea.sample(X, Y, h)
    fade = np.exp(-(np.hypot(x - cx, y - cy) / 260.0) ** 2)
    v = np.stack([x, y, z * fade], -1).reshape(-1, 3)
    i = np.arange(n * n).reshape(n, n)
    a, b_, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    f = np.r_[np.c_[a, b_, c], np.c_[a, c, d]]
    return Mesh(v, f)


@njit(parallel=True, fastmath=True, cache=True)
def _land(h, sx, sy, sd, tile, depth, m):
    """Send one ray through every cell of the surface, bend it by Snell's law, and count where it lands."""
    n = h.shape[0]; T = 32
    acc = np.zeros((T, m, m), np.float32)
    up = 3
    for th in prange(T):
        for y in range(th, n * up, T):
            for x in range(n * up):
                u, v = x / up, y / up; x0, y0 = int(u), int(v); fx, fy = u - x0, v - y0; x1, y1 = (x0 + 1) % n, (y0 + 1) % n
                a, b, c, d = (1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy
                gx = sx[y0, x0]*a + sx[y0, x1]*b + sx[y1, x0]*c + sx[y1, x1]*d
                gy = sy[y0, x0]*a + sy[y0, x1]*b + sy[y1, x0]*c + sy[y1, x1]*d
                hh = h[y0, x0]*a + h[y0, x1]*b + h[y1, x0]*c + h[y1, x1]*d
                l = 1 / math.sqrt(1 + gx*gx + gy*gy); nx, ny, nz = -gx*l, -gy*l, l
                ci = nx*sd[0] + ny*sd[1] + nz*sd[2]
                if ci <= 0: continue
                e = 1 / 1.333; k = 1 - e*e*(1 - ci*ci); q = e*ci - math.sqrt(k)
                rx, ry, rz = -sd[0]*e + nx*q, -sd[1]*e + ny*q, -sd[2]*e + nz*q
                s = (depth + hh) / -rz
                # measured from where the undisturbed ray lands, so the renderer can look it up by surface point
                px = (u / n * tile + rx * s) / tile * m; py = (v / n * tile + ry * s) / tile * m
                ix, iy = math.floor(px), math.floor(py); gx_, gy_ = px - ix, py - iy
                w = ci
                acc[th, iy % m, ix % m] += w*(1-gx_)*(1-gy_); acc[th, iy % m, (ix+1) % m] += w*gx_*(1-gy_)
                acc[th, (iy+1) % m, ix % m] += w*(1-gx_)*gy_; acc[th, (iy+1) % m, (ix+1) % m] += w*gx_*gy_
    o = np.zeros((m, m), np.float32)
    for y in prange(m):
        for t in range(T):
            for x in range(m): o[y, x] += acc[t, y, x]
    return o


class Caustics:
    """Four light nets, landed 2, 4, 8 and 16 metres down, on a tile that repeats."""
    DEPTHS = (2.0, 4.0, 8.0, 16.0)

    def __init__(self, tile=8.0, m=512, amp=.55, seed=5):
        self.tile, self.m = tile, m
        self.sea = Sea(256, tile, wind=2.6, amp=amp, seed=seed, short=.055)

    def texture(self, t, sun):
        from scipy.ndimage import gaussian_filter
        s = np.asarray(sun, float) / np.linalg.norm(sun)
        h, sx, sy, *_ = self.sea.at(t)
        out = []
        hd = np.hypot(s[0], s[1]) / 1.333; tn = hd / math.sqrt(1 - hd * hd); a = math.atan2(s[1], s[0])
        for i, d in enumerate(self.DEPTHS):
            c = _land(h, sx, sy, s, self.tile, d, self.m); c /= c.mean()
            c = gaussian_filter(c, .7 + .55 * i, mode="wrap")
            # shift back along the sun so that entry (x, y) is the point where the ray crossed the surface
            sh = (math.sin(a) * tn * d / self.tile * self.m, math.cos(a) * tn * d / self.tile * self.m)
            f = np.fft.fft2(c); ky, kx = np.meshgrid(np.fft.fftfreq(self.m), np.fft.fftfreq(self.m), indexing="ij")
            out.append(np.maximum(np.fft.ifft2(f * np.exp(2j * np.pi * -(ky * sh[0] + kx * sh[1]) * -1 * -1)).real, 0))
        return np.stack(out, -1).astype(np.float32)
