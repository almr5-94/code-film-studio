"""Procedural modeling: shapes are written as distance fields, melted together, then turned into skin.

A distance field answers one question for any point in space: how far is the surface?  Bones, bellies
and lips are simple fields; `melt` joins them the way clay joins, and `skin` walks the result and
returns triangles.
"""
import hashlib, os
import numpy as np
from skimage.measure import marching_cubes
from film.core import Mesh, HOME, normals, once


def ball(p, c, r): return np.linalg.norm(p - np.asarray(c), axis=-1) - r


def egg(p, c, r, R=None):
    q = p - np.asarray(c, float)
    if R is not None: q = q @ np.asarray(R)
    r = np.asarray(r, float)
    k0 = np.linalg.norm(q / r, axis=-1); k1 = np.linalg.norm(q / (r * r), axis=-1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def bone(p, a, b, ra, rb=None):
    """a rounded limb from a to b whose thickness changes from ra to rb"""
    rb = ra if rb is None else rb
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a
    h = np.clip(((p - a) @ d) / (d @ d), 0, 1)
    return np.linalg.norm(p - a - h[..., None] * d, axis=-1) - (ra + (rb - ra) * h)


def box(p, c, b, r=0.0, R=None):
    q = p - np.asarray(c, float)
    if R is not None: q = q @ np.asarray(R)
    q = np.abs(q) - (np.asarray(b, float) - r)
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - r


def melt(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def carve(a, b, k):   # remove b from a, leaving a soft edge
    return -melt(-a, b, k)


def skin(field, lo, hi, step, level=0.0):
    """Evaluate the field on a grid (coarse first, fine only near the surface) and extract triangles."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    B = 8
    n = np.ceil((hi - lo) / step / B).astype(int) * B
    ax = [lo[i] + step * np.arange(n[i] + 1) for i in range(3)]
    G = np.full([m + 1 for m in n], 1e3, np.float32)
    mid = np.stack(np.meshgrid(*[lo[i] + step * (np.arange(n[i] // B) * B + B / 2) for i in range(3)], indexing="ij"), -1)
    d = field(mid)
    need = np.argwhere(np.abs(d) < step * B * 1.75)
    G[:] = np.repeat(np.repeat(np.repeat(np.pad(d, ((0, 1),) * 3, mode="edge"), B, 0), B, 1), B, 2)[:n[0] + 1, :n[1] + 1, :n[2] + 1]
    o = np.arange(B + 1); O = np.stack(np.meshgrid(o, o, o, indexing="ij"), -1)
    for s in range(0, len(need), 512):
        blk = need[s:s + 512] * B
        idx = blk[:, None, None, None, :] + O
        val = field(lo + idx * step)
        G[idx[..., 0], idx[..., 1], idx[..., 2]] = val
    v, f, _, _ = marching_cubes(G, level)
    v = v * step + lo
    return v, f[:, ::-1]


def cached(name, build, *key):
    """Models are built once and kept in cache/ until their source file changes."""
    import inspect
    src = open(inspect.getsourcefile(build)).read() + open(__file__).read()
    h = hashlib.sha1((src + repr(key)).encode()).hexdigest()[:12]
    return once(f"{HOME}/cache/{name}-{h}.npz", lambda: build(*key))


def tube(path, radius, sides=10, part=0.0, cap=True, tex=1.0):
    """A pipe along a path; rest = (distance along, angle around, 0) for rope and wood shading."""
    P = np.asarray(path, float); n = len(P)
    r = np.broadcast_to(np.asarray(radius, float), (n,))
    T = np.gradient(P, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    a = np.array([0, 0, 1.0]) if abs(T[0, 2]) < .9 else np.array([1.0, 0, 0])
    U = np.zeros_like(P); u = a - T[0] * (a @ T[0]); u /= np.linalg.norm(u)
    for i in range(n):
        u = u - T[i] * (u @ T[i]); u /= max(np.linalg.norm(u), 1e-12); U[i] = u
    W = np.cross(T, U)
    th = np.linspace(0, 2 * np.pi, sides + 1)
    c, s = np.cos(th)[None, :, None], np.sin(th)[None, :, None]
    N = U[:, None] * c + W[:, None] * s
    V = P[:, None] + N * r[:, None, None]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    R = np.stack([np.broadcast_to(L[:, None] * tex, V.shape[:2]), np.broadcast_to(th[None], V.shape[:2]), np.zeros(V.shape[:2]), np.full(V.shape[:2], part)], -1)
    i = np.arange(n * (sides + 1)).reshape(n, sides + 1)
    a_, b_, c_, d_ = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    f = np.r_[np.c_[a_, b_, c_], np.c_[a_, c_, d_]]
    v, nn, rr = V.reshape(-1, 3), N.reshape(-1, 3), R.reshape(-1, 4)
    if cap:
        for e, sg in ((0, -1), (n - 1, 1)):
            k = len(v); v = np.r_[v, P[e:e + 1], V[e]]; nn = np.r_[nn, np.repeat(T[e:e + 1] * sg, sides + 2, 0)]; rr = np.r_[rr, R[e, :1], R[e]]
            q = np.arange(sides); f = np.r_[f, np.c_[np.full(sides, k), k + 1 + q, k + 2 + q]]
    return Mesh(v, f, rr, n=nn)


def sheet(grid, part=0.0, rest=None):
    """A surface from an (n, m, 3) grid of points."""
    g = np.asarray(grid, float); n, m, _ = g.shape
    i = np.arange(n * m).reshape(n, m)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    return Mesh(g.reshape(-1, 3), np.r_[np.c_[a, b, c], np.c_[a, c, d]], None if rest is None else np.asarray(rest).reshape(n * m, -1), part)


def block(c, b, R=None, bevel=.01, rest_scale=1.0):
    """A plank or beam with softened edges."""
    b = np.asarray(b, float); V, Fc = [], []
    s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    # three slabs give flat faces with bevels between them
    k = 0; pts = []
    for ax in range(3):
        e = b - bevel; e[ax] = b[ax]; pts.append(s * e)
    v = np.concatenate(pts)
    from scipy.spatial import ConvexHull
    h = ConvexHull(v); f = h.simplices.copy()
    ctr = v[f].mean(1); nn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); fl = (nn * ctr).sum(1) < 0; f[fl] = f[fl][:, ::-1]
    vv = v[f].reshape(-1, 3); ff = np.arange(len(vv)).reshape(-1, 3)
    long = np.argmax(b); rest = np.roll(vv, -long, 1) * rest_scale + np.asarray(c) * .37
    w = vv if R is None else vv @ np.asarray(R).T
    return Mesh(w + np.asarray(c, float), ff, rest)
