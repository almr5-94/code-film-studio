"""Plankton under the microscope: glass boxes, needles, vases, lattices, and the copepod that eats them.
All bodies are about one unit across; part 0 is clear wall, part 1 is living filling."""
import numpy as np
from film.core import Mesh, normals
from models.sdf import *


def struts(A, B, r, sides=5, part=0.0):
    """Many thin rods at once, as one mesh."""
    A, B = np.asarray(A, float), np.asarray(B, float); n = len(A); d = B - A; L = np.linalg.norm(d, axis=1, keepdims=True); d = d / np.maximum(L, 1e-9)
    a = np.where(np.abs(d[:, 2:3]) < .9, [[0, 0, 1.0]], [[1.0, 0, 0]]); u = np.cross(a, d); u /= np.linalg.norm(u, axis=1, keepdims=True); w = np.cross(d, u)
    th = np.arange(sides) / sides * 2 * np.pi; N = u[:, None] * np.cos(th)[None, :, None] + w[:, None] * np.sin(th)[None, :, None]
    r = np.broadcast_to(np.asarray(r, float), (n,))[:, None, None]
    v = np.stack([A[:, None] + N * r, B[:, None] + N * r], 1).reshape(-1, 3); nn = np.stack([N, N], 1).reshape(-1, 3)
    q = np.arange(sides); q1 = (q + 1) % sides; f0 = np.r_[np.c_[q, q1, sides + q1], np.c_[q, sides + q1, sides + q]]
    f = (f0[None] + (np.arange(n) * 2 * sides)[:, None, None]).reshape(-1, 3)
    return Mesh(v, f, v, part, nn)


def blob(c, r, seed=0, lump=.25, res=14):
    g = np.random.default_rng(seed); th, ph = np.meshgrid(np.linspace(0, np.pi, res), np.linspace(0, 2 * np.pi, res * 2 - 1), indexing="ij")
    d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1); k = g.normal(size=(5, 3)) * 2.2; o = g.uniform(0, 6, 5)
    s = 1 + lump * sum(np.sin(d @ k[i] + o[i]) for i in range(5)) / 2.5
    v = (d * s[..., None] * np.asarray(r, float) + np.asarray(c, float)); return sheet(v, 1.0)


def _pack(wall, fill): 
    o = {}
    for k, m in (("w", wall), ("f", fill)): o.update({k + "v": m.v, k + "t": m.f, k + "r": m.rest, k + "n": m.n})
    return o
def _unpack(d): return tuple(Mesh(d[k + "v"], d[k + "t"], d[k + "r"], n=d[k + "n"]) for k in "wf")


def _disc():
    n, rings = 84, 17; R = np.r_[.20, .20 + .775 * np.linspace(0, 1, rings) ** .82][1:]; dome = lambda r: .11 + .050 * (1 - r ** 2.4)
    A, B, W = [], [], []
    for sg in (1, -1):
        for j in range(rings - 1):
            m = n if R[j] > .42 else n // 2; off = (j % 2) * .5
            a0 = (np.arange(m) + off) / m * 2 * np.pi; pts = lambda r, a: np.stack([r * np.cos(a), r * np.sin(a), np.full_like(a, sg * dome(r))], -1)
            A.append(pts(R[j], a0)); B.append(pts(R[j + 1] - .008, a0)); W.append(np.full(m, .0052))                 # cell walls
            h = np.pi / m; A.append(pts(R[j + 1] - .008, a0)); B.append(pts(R[j + 1], a0 + h)); W.append(np.full(m, .0052)); A.append(pts(R[j + 1] - .008, a0)); B.append(pts(R[j + 1], a0 - h)); W.append(np.full(m, .0052))
        for r, w in ((.20, .012), (.985, .017)):
            a = np.linspace(0, 2 * np.pi, 145); p = np.stack([r * np.cos(a), r * np.sin(a), np.full_like(a, sg * dome(r))], -1); A.append(p[:-1]); B.append(p[1:]); W.append(np.full(144, w))
        for k in range(5):                                                                                           # the rosette in the middle
            m = 5 + 6 * k; a = (np.arange(m) + .5 * (k % 2)) / m * 2 * np.pi; r = .034 + .036 * k; q = np.linspace(0, 2 * np.pi, 9); 
            for t in a:
                c = np.array([r * np.cos(t), r * np.sin(t), sg * dome(r)]); p = c + np.stack([np.cos(q), np.sin(q), 0 * q], -1) * .0125; A.append(p[:-1]); B.append(p[1:]); W.append(np.full(8, .0026))
    a = np.linspace(0, 2 * np.pi, 169)[:-1]; e = np.stack([.988 * np.cos(a), .988 * np.sin(a), 0 * a], -1); A.append(e + [0, 0, .11]); B.append(e - [0, 0, .11]); W.append(np.full(168, .0042))   # girdle
    wall = struts(np.concatenate(A), np.concatenate(B), np.concatenate(W))
    g = np.random.default_rng(8); fill = []; pts = []
    while len(pts) < 190:
        r = np.sqrt(g.uniform(.05, .90)); t = g.uniform(0, 6.283); q = np.array([r * np.cos(t), r * np.sin(t), g.uniform(-.07, .07)])
        if all(np.linalg.norm(q - p) > .074 for p in pts): pts.append(q)
    for i, q in enumerate(pts): fill.append(blob(q, np.array([.042, .042, .030]) * g.uniform(.75, 1.25), i, .4, 9))
    fill.append(blob((0.02, .03, 0), (.10, .08, .06), 77, .35))
    return _pack(wall, Mesh.join(fill))


def _needle():
    u = np.linspace(-1, 1, 90)[:, None]; a = np.linspace(0, 2 * np.pi, 33)[None]; w = (1 - np.abs(u) ** 2.3) ** .75 * .15 + .001
    rib = 1 + .035 * np.cos(u * 150) * (np.abs(np.sin(a)) > .25); g = np.stack([np.broadcast_to(u, (90, 33)), w * np.cos(a) * rib, w * .62 * np.sin(a) * rib], -1)
    f = Mesh.join([blob((-.36, 0, 0), (.30, .085, .05), 1, .25, 16), blob((.36, 0, 0), (.30, .085, .05), 2, .25, 16), blob((0, 0, 0), (.055, .06, .045), 3)])
    seam = struts([[-.9, 0, .1]], [[.9, 0, .1]], .006); return _pack(Mesh.join([sheet(g), seam]), f)


def _chain():
    n = 8; walls, fill, A, B = [], [], [], []; g = np.random.default_rng(3)
    for i in range(n):
        x = (i - (n - 1) / 2) * .25; bend = .10 * ((i - 3.5) / 3.5) ** 2; c = np.array([x, bend, 0])
        u = np.linspace(-1, 1, 14)[:, None]; a = np.linspace(0, 2 * np.pi, 25)[None]; r = .13 * (1 - .22 * np.abs(u) ** 5); k = np.stack([c[0] + u * .10 + 0 * a, c[1] + r * np.cos(a), c[2] + r * .8 * np.sin(a)], -1); walls.append(sheet(k))
        for s in (-1, 1): e = k[0 if s < 0 else -1]; walls.append(sheet(np.stack([np.broadcast_to(e.mean(0), e.shape), e]), 0.0))
        fill += [blob(c + g.normal(size=3) * .025, (.055, .06, .05), i, .4, 10)]
        for s in (-1, 1):
            for e in (-1, 1):
                t = np.linspace(0, 1, 16)[:, None]; p = c + [e * .1, s * .10, 0] + t * [e * .10, s * 1.15, .1 * e] + t ** 2 * [e * .42 + .15 * (i - 3.5) / 3.5, 0, .25 * np.sin(i * 1.7)]; A.append(p[:-1]); B.append(p[1:])
    return _pack(Mesh.join(walls + [struts(np.concatenate(A), np.concatenate(B), .0062)]), Mesh.join(fill))


def _lattice():
    p = (1 + 5 ** .5) / 2; V = np.array([[-1, p, 0], [1, p, 0], [-1, -p, 0], [1, -p, 0], [0, -1, p], [0, 1, p], [0, -1, -p], [0, 1, -p], [p, 0, -1], [p, 0, 1], [-p, 0, -1], [-p, 0, 1]], float); V /= np.linalg.norm(V[0])
    Fc = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    k = 4; pts = []; fs = []
    for f in Fc:
        a, b, c = V[f]; idx = {}
        for i in range(k + 1):
            for j in range(k + 1 - i): q = a + (b - a) * i / k + (c - a) * j / k; idx[i, j] = len(pts); pts.append(q / np.linalg.norm(q))
        for i in range(k):
            for j in range(k - i): fs.append((idx[i, j], idx[i + 1, j], idx[i, j + 1])); 
            for j in range(k - i - 1): fs.append((idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]))
    pts = np.array(pts); fs = np.array(fs); uq, inv = np.unique(np.round(pts, 5), axis=0, return_inverse=True); fs = inv.reshape(-1)[fs]; cen = uq[fs].mean(1); cen /= np.linalg.norm(cen, axis=1, keepdims=True)
    ed = {}
    for i, f in enumerate(fs):
        for a, b in ((0, 1), (1, 2), (2, 0)): ed.setdefault(tuple(sorted((f[a], f[b]))), []).append(i)
    e = np.array([x for x in ed.values() if len(x) == 2]); A, B = cen[e[:, 0]] * .52, cen[e[:, 1]] * .52; s = V * .52
    w = [struts(A, B, .013), struts(A * .5, B * .5, .008), struts(s * .45, V * 1.0, .013)]
    return _pack(Mesh.join(w), Mesh.join([blob((0, 0, 0), .17, 5, .3, 18)] + [blob(cen[i] * .36, .045, i, .3, 8) for i in range(0, len(cen), 13)]))


def _vase():
    u = np.linspace(0, 1, 60)[:, None]; a = np.linspace(0, 2 * np.pi, 41)[None]; r = np.interp(u, [0, .12, .5, .86, 1], [.012, .10, .25, .27, .35]); g = np.stack([(u - .5) * 1.5 + 0 * a, r * np.cos(a), r * np.sin(a)], -1)
    th = np.arange(26) / 26 * 2 * np.pi; t = np.linspace(0, 1, 9)[:, None, None]; e = np.stack([0 * th, np.cos(th), np.sin(th)], -1); p = np.array([.70, 0, 0]) + e * .20 + t * (np.array([.42, 0, 0]) + e * .30) + t ** 2 * (np.array([-.22, 0, 0]) + e * .10 + np.cross(e, [1, 0, 0]) * .22)
    return _pack(Mesh.join([sheet(g), struts(p[:-1].reshape(-1, 3), p[1:].reshape(-1, 3), .008)]), Mesh.join([blob((.22, 0, 0), (.42, .16, .16), 6, .25, 18), blob((-.25, 0, 0), (.2, .07, .07), 7, .3)]))


def _anchor():
    f = lambda p: melt(melt(melt(egg(p, (0, 0, 0), (.24, .27, .16)), bone(p, (0, .15, 0), (.05, 1.0, .05), .085, .018), .10), bone(p, (.12, -.12, 0), (.42, -.42, 0), .07, .035), .08), melt(bone(p, (.42, -.42, 0), (.62, .30, .04), .035, .014), melt(bone(p, (-.12, -.12, 0), (-.36, -.48, 0), .07, .035), bone(p, (-.36, -.48, 0), (-.60, .12, .04), .035, .014), .03), .03), .05)
    v, t = skin(f, (-.75, -.7, -.3), (.75, 1.1, .3), .016); return _pack(Mesh(v, t), Mesh.join([blob((0, 0, 0), (.15, .17, .09), 9, .35, 14), blob((.05, .2, 0), (.05, .09, .04), 10)]))


BUILD = dict(disc=_disc, needle=_needle, chain=_chain, lattice=_lattice, vase=_vase, anchor=_anchor)
def plankton(kind): return _unpack(cached(f"plankton-{kind}", BUILD[kind]))


# ---- the copepod: 1 unit from brow to the root of the tail; x forward, z up ----
def _copepod():
    def f(p):
        d = egg(p, (.0, 0, 0), (.52, .165, .185)); d = melt(d, egg(p, (.34, 0, -.005), (.20, .14, .150)), .06)
        for x in (.12, -.06, -.20, -.32): d = d + .010 * np.exp(-((p[..., 0] - x) / .010) ** 2)
        for i in range(4): d = np.minimum(d, egg(p, (-.53 - .085 * i, 0, .004 * i), (.056, .048 - .006 * i, .046 - .006 * i)))
        for s in (1, -1): d = np.minimum(d, egg(p, (-.86, .022 * s, .012), (.055, .015, .012)))
        return d
    v, t = skin(f, (-.95, -.2, -.23), (.62, .2, .23), .0075); wall = Mesh(v, t)
    fill = [blob((-.02, 0, -.01), (.40, .060, .062), 3, .28, 26), blob((.10, 0, .055), (.27, .050, .040), 4, .35, 20), blob((-.44, 0, 0), (.14, .024, .022), 5, .2, 12), blob((.30, 0, -.04), (.11, .075, .055), 6, .4, 16)]
    g = np.random.default_rng(1); A, B = [], []
    for s in (1, -1):                               # tail feathers
        for k in range(6):
            a = np.array([-.905, .022 * s, .012]); d = np.array([-.30, s * (.02 + .034 * k), .02 * (k - 2.5)]); A.append(a); B.append(a + d)
    return _pack(Mesh.join([wall, struts(A, B, .0032)]), Mesh.join(fill))


class Copepod:
    LEGS = [(.22, .30), (.12, .34), (.02, .36), (-.08, .34), (-.18, .30)]
    def __init__(self): self.wall, self.fill = _unpack(cached("copepod", _copepod))

    @staticmethod
    def antenna(side, n=22):
        """resting shape of a first feeler: out to the side, then sweeping back"""
        u = np.linspace(0, 1, n); return np.stack([.44 + .10 * np.sin(u * 2.6) - .46 * u ** 2.2, side * (.05 + .98 * u - .12 * u ** 3), .03 + .10 * np.sin(u * 2.2)], -1)

    def limbs(self, beat, tuck=0.0):
        """swimming legs, mouth brushes and short second feelers, in body coordinates; beat is the stroke phase"""
        A, B, R = [], [], []; TA, TB = [], []
        def leg(root, L, ang, side, hairs, r=.013, splay=.35):
            p = np.asarray(root, float); d = np.array([np.sin(ang), side * splay, -np.cos(ang)]); d /= np.linalg.norm(d)
            for k in range(3):
                l = L * (.46, .32, .22)[k]; q = p + d * l; A.append(p); B.append(q); R.append(r * (1 - .25 * k))
                for h in range(hairs):
                    a = p + d * l * (h + .5) / hairs
                    for sg in (1, -1):
                        o = np.cross(d, [0, side, 0]) * sg * .10 + d * .085 + np.array([0, side * .02 * sg, 0]); TA.append(a); TB.append(a + o)
                p = q; e = d + np.array([np.sin(ang * .5) * .25, 0, -.12]); d = e / np.linalg.norm(e)
        for i, (x, L) in enumerate(self.LEGS):
            a = -.25 + (.75 * np.sin(beat - .55 * i)) * (1 - tuck) - 1.05 * tuck
            for s in (1, -1): leg((x, s * .05, -.135 - .02 * (1 - abs(x) * 2)), L * .82, a, s, 4, .011)
        for s in (1, -1):
            for j, (x, L, sp) in enumerate(((.36, .24, .9), (.31, .26, .7), (.27, .30, .45))): leg((x, s * .06, -.11), L * .85, .55 + .30 * np.sin(beat * 1.7 + j * 1.1 + s * .2), s, 5, .008, sp)
        return Mesh.join([struts(A, B, R, 7), struts(TA, TB, .0017, 4)])

    def feelers(self, P):
        """tubes with bristles around two baked chains; P is (2, n, 3) in units of body length"""
        o = []
        for s, p in zip((1, -1), P):
            n = len(p); o.append(tube(p, np.linspace(.0165, .005, n) * (1 + .16 * (np.arange(n) % 2)), 8))
            d = np.gradient(p, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); k = np.arange(1, n); a = p[k]; w = np.cross(d[k], [0, 0, 1.0]) * s
            ln = np.where(k % 6 == 0, .15, .06)[:, None]; o.append(struts(np.r_[a, a], np.r_[a + (w * .8 + d[k] * .6) * ln, a + (np.array([0, 0, -.7]) + d[k] * .5) * ln], .0026, 4))
        return Mesh.join(o)
