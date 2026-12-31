"""Lens and grading: bloom, exposure, filmic curve, vignette, grain."""
import numpy as np
from numba import njit, prange


@njit(parallel=True, fastmath=True, cache=True)
def _half(a):
    h, w = a.shape[0] // 2, a.shape[1] // 2
    o = np.empty((h, w, 3), np.float32)
    for y in prange(h):
        for x in range(w):
            for c in range(3):
                o[y, x, c] = .25 * (a[2*y, 2*x, c] + a[2*y+1, 2*x, c] + a[2*y, 2*x+1, c] + a[2*y+1, 2*x+1, c])
    return o


@njit(parallel=True, fastmath=True, cache=True)
def _blur(a):
    h, w, _ = a.shape
    k = np.array([.0625, .25, .375, .25, .0625], np.float32)
    t, o = np.empty_like(a), np.empty_like(a)
    for y in prange(h):
        for x in range(w):
            for c in range(3):
                s = 0.
                for i in range(-2, 3): s += k[i+2] * a[y, min(max(x+i, 0), w-1), c]
                t[y, x, c] = s
    for y in prange(h):
        for x in range(w):
            for c in range(3):
                s = 0.
                for i in range(-2, 3): s += k[i+2] * t[min(max(y+i, 0), h-1), x, c]
                o[y, x, c] = s
    return o


@njit(parallel=True, fastmath=True, cache=True)
def _add_up(big, small, g):
    h, w, _ = big.shape; sh, sw, _ = small.shape
    o = np.empty_like(big)
    for y in prange(h):
        fy = min(max((y + .5) * sh / h - .5, 0), sh - 1.001); y0 = int(fy); v = fy - y0; y1 = min(y0+1, sh-1)
        for x in range(w):
            fx = min(max((x + .5) * sw / w - .5, 0), sw - 1.001); x0 = int(fx); u = fx - x0; x1 = min(x0+1, sw-1)
            for c in range(3):
                s = (small[y0, x0, c]*(1-u) + small[y0, x1, c]*u)*(1-v) + (small[y1, x0, c]*(1-u) + small[y1, x1, c]*u)*v
                o[y, x, c] = big[y, x, c] + g * s
    return o


@njit(parallel=True, fastmath=True, cache=True)
def _grade(a, exposure, sat, contrast, tint, vig, grain, fade, seed):
    h, w, _ = a.shape
    o = np.empty((h, w, 3), np.uint8)
    for y in prange(h):
        s = np.uint32(seed * 7919 + y * 104729 + 1)
        for x in range(w):
            dx, dy = (x / w - .5) * 2, (y / h - .5) * 2
            v = exposure * (1 - vig * (dx*dx*.6 + dy*dy*.5)**1.2)
            r, g, b = a[y, x, 0]*v*tint[0], a[y, x, 1]*v*tint[1], a[y, x, 2]*v*tint[2]
            # filmic curve in a slightly mixed space, so bright colours roll to white instead of clipping
            r, g, b = .8424*r + .0784*g + .0792*b, .0423*r + .8786*g + .0791*b, .0424*r + .0784*g + .8792*b
            q = (r, g, b); e = [0., 0., 0.]
            for c in range(3):
                l = (np.log2(max(q[c], 1e-10)) + 12.47393) / 16.5; l = min(max(l, 0.), 1.)
                l2 = l*l; l4 = l2*l2
                e[c] = 15.5*l4*l2 - 40.14*l4*l + 31.96*l4 - 6.868*l2*l + .4298*l2 + .1191*l - .00232
            r, g, b = 1.19688*e[0] - .0980*e[1] - .0990*e[2], -.0529*e[0] + 1.1519*e[1] - .0989*e[2], -.0530*e[0] - .0980*e[1] + 1.1511*e[2]
            m = .2126*r + .7152*g + .0722*b
            for c, z in ((0, r), (1, g), (2, b)):
                z = m + (z - m) * sat
                z = min(max(z, 0.), 1.); z = z + contrast * (z*z*(3-2*z) - z)
                s ^= np.uint32(s << 13); s ^= np.uint32(s >> 17); s ^= np.uint32(s << 5)
                n = (s & 0xffff) / 65535. - .5
                o[y, x, c] = np.uint8(min(max(z * fade * 255 + n * grain * (6 - 4*z) + .5 , 0), 255))
    return o


def finish(a, exposure=1.0, sat=1.12, contrast=.35, tint=(1, 1, 1), bloom=.05, vig=.18, grain=.8, fade=1.0, seed=0):
    a = np.ascontiguousarray(np.minimum(np.nan_to_num(a), 60.), np.float32)
    if bloom > 0:
        pyr = [a]
        for _ in range(6): pyr.append(_blur(_half(pyr[-1])))
        acc = pyr[-1]
        for p in pyr[-2:0:-1]: acc = _add_up(p, acc, 1.0)
        a = _add_up(a * (1 - bloom), acc, bloom / 6)
    return _grade(a, exposure, sat, contrast, np.asarray(tint, float), vig, grain, fade, seed)
