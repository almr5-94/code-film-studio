"""A pearling dhow, drawn the way a shipwright would: keel, sheer line, sections, then planks, beams,
mast and rig.  x forward, z up, water at z = 0."""
import numpy as np
from film.core import Mesh, normals, unit
from models.sdf import *
from sims.ik import rot, aim
L, BEAM, DECK = 13.0, 4.1, .42


def sheer(u): return .98 + 1.25 * np.clip((u - .55) / .45, 0, 1) ** 2.1 + .85 * np.clip((.42 - u) / .42, 0, 1) ** 2.0
def half(u): return BEAM / 2 * np.clip(np.sin(np.clip(u * .93 + .10, 0, 1) * np.pi) ** .62, 0, 1) * np.clip((1.0 - u) / .22, 0, 1) ** .62 * (1 - .10 * np.clip((.2 - u) / .2, 0, 1))
def keel(u): return -.95 + .50 * np.clip((u - .80) / .2, 0, 1) ** 2


def hull_point(u, v, inset=0.0):
    """u: stern 0 to bow 1.  v: keel 0 to rail 1."""
    zk, zs = keel(u), sheer(u); z = zk + (zs - zk) * v
    sec = np.clip(v, 0, 1); full = sec ** (.42 + .55 * np.clip((u - .6) / .4, 0, 1) + .30 * np.clip((.25 - u) / .25, 0, 1)); y = np.maximum(half(u) * full * (1 + .035 * sec) - inset, .02 if not inset else 0.0)
    x = -L / 2 + L * (.05 + .83 * u) + .13 * L * np.clip((u - .55) / .45, 0, 1) ** 1.5 * (sec ** .85) - .035 * L * np.clip((.3 - u) / .3, 0, 1) * sec
    return np.stack([x, y, z + inset * .0], -1)


def _planking(inset, v0=0.0):
    u, v = np.meshgrid(np.linspace(0, 1, 160), v0 + (1 - v0) * np.linspace(0, 1, 70) ** 1.1, indexing="ij"); out = []
    for s in (1, -1):
        p = hull_point(u, v, inset); arc = np.cumsum(np.r_["1", np.zeros((160, 1)), np.linalg.norm(np.diff(p, axis=1), axis=-1)], axis=1); r = np.stack([p[..., 0], 0 * u, p[..., 2]], -1); g = p * [1, s, 1]
        if (s < 0) == (inset == 0): g, r = g[:, ::-1], r[:, ::-1]
        out.append(sheet(g, 0, r))
    if inset == 0:
        vv = np.linspace(0, 1, 50); e = hull_point(np.zeros(50), vv); w = np.linspace(-1, 1, 24)[:, None, None]; g = np.stack([np.broadcast_to(e[:, 0], (24, 50)), e[:, 1] * w[..., 0], np.broadcast_to(e[:, 2], (24, 50))], -1); out.append(sheet(g, 0, np.stack([g[..., 1], 0 * g[..., 0], g[..., 2]], -1)))
    return Mesh.join(out)


def _rail(v, off, r, n=120):
    u = np.linspace(0, 1, n); o = []
    for s in (1, -1): p = hull_point(u, np.full(n, v)); p[:, 1] = (p[:, 1] + off); p[:, 1] *= s; o.append(tube(p, r, 8, tex=.5))
    return Mesh.join(o)


def dhow():
    """named parts, each with its own surface"""
    W, T, R, C, I = [], [], [], [], []       # wood, painted trim, rope, cloth, iron
    # deck planks, running fore and aft
    for y in np.arange(-2.0, 2.01, .19):
        us = np.linspace(.03, .93, 60); ok = np.array([hull_point(np.array(u), np.array((DECK - keel(u)) / (sheer(u) - keel(u))), .09)[1] for u in us]) > abs(y) + .05; x = np.array([hull_point(np.array(u), np.array(.6))[0] for u in us])[ok]
        if len(x) > 4: W.append(block(((x[0] + x[-1]) / 2, y, DECK - .02), ((x[-1] - x[0]) / 2, .090, .022), bevel=.004))
    for u in np.linspace(.06, .92, 27):       # ribs
        for s in (1, -1): vv = np.linspace((DECK - keel(u)) / (sheer(u) - keel(u)) - .03, .985, 8); p = hull_point(np.full(8, u), vv, .10); p[:, 1] *= s; W.append(tube(p, .036, 6))
    for u, w in ((.14, .30), (.30, .15), (.62, .15), (.80, .30)):  # thwarts across the hull
        p = hull_point(np.array(u), np.array(.86), .08); W.append(block((p[0], 0, p[2]), (.02 + w / 2, p[1], .030), bevel=.008))
    T += [_rail(1.0, .0, .062), _rail(.93, .02, .030), _rail(.80, .035, .034)]
    # stem post, stern post, rudder
    v = np.linspace(0, 1.16, 24); p = hull_point(np.ones(24), v); p[:, 1] = 0; p[:, 2] = keel(1.) + (sheer(1.) - keel(1.)) * v; W.append(tube(p, np.linspace(.11, .085, 24), 8)); top = p[-1]
    W.append(block((-L/2 + .28, 0, .55), (.045, .055, 1.55), rot([0, 1, 0], -.10), .012)); W.append(block((-L/2 - .02, 0, -.10), (.26, .032, .92), rot([0, 1, 0], -.10), .012)); W.append(tube([(-L/2 + .05, 0, 2.02), (-L/2 + 1.4, .02, 1.92)], .034, 8))
    # mast leans forward, long yard carries the furled sail
    foot, head = np.array([.55, 0, DECK]), np.array([1.65, 0, 8.2]); W.append(tube(np.linspace(foot, head, 14), np.linspace(.135, .075, 14), 14)); a, b = np.array([4.9, .22, 3.9]), np.array([-3.8, .26, 10.4]); s = np.linspace(0, 1, 40)[:, None]; yard = a + (b - a) * s + np.array([0, 0, -.5]) * (4 * s * (1 - s)) * .6; W.append(tube(yard, .045 + .035 * np.sin(np.pi * s[:, 0]), 10))
    q = np.linspace(.05, .95, 260); y = a + (b - a) * q[:, None] + np.array([0, 0, -.5]) * (4 * q * (1 - q))[:, None] * .6 - [0, 0, .15]; rr = (.105 + .055 * np.sin(np.pi * q)) * (1 + .10 * np.sin(q * 170) + .10 * np.abs(np.sin(q * np.pi * 15))) ; t = tube(y, rr, 26); th = t.rest[:, 1]; t.v += t.n * (.016 * np.sin(th * 5 + t.rest[:, 0] * 3) + .010 * np.sin(th * 9 - t.rest[:, 0] * 7))[:, None]; C.append(Mesh(t.v, t.f, t.v))
    for k in np.linspace(.07, .93, 16): c = a + (b - a) * k + np.array([0, 0, -.5]) * (4 * k * (1 - k)) * .6 - [0, 0, .08]; h = np.linspace(0, 2 * np.pi, 22); d = unit(b - a); e = np.array([0, 1.0, 0]); f = np.cross(d, e); R.append(tube(c + (np.cos(h)[:, None] * e * .15 + np.sin(h)[:, None] * f * .20), .011, 6))
    def line(p, q, sag=.0, r=.013): u = np.linspace(0, 1, 26)[:, None]; R.append(tube(np.asarray(p) + (np.asarray(q) - p) * u - np.array([0, 0, sag]) * 4 * u * (1 - u), r, 6))
    for x, sd in ((-1.6, 1), (-1.6, -1), (-.4, 1), (-.4, -1), (2.9, 1), (2.9, -1)): uu = (x + L/2 - .05 * L) / (.83 * L); pr = hull_point(np.array(uu), np.array(1.0)); line(head - [0, 0, .15], (x, sd * pr[1], pr[2]), .10)
    line(head, top, .16); line(b, (-L/2 + .9, .5, 1.75), .30); line(a, (5.6, .3, 1.9), .05); line(head - [.05, 0, .1], a + (b - a) * .42, .0, .018)
    # deck gear: baskets, coils, water jars, chest
    g = np.random.default_rng(2)
    for x, y in ((-1.7, -.9), (-2.1, -.45), (3.1, .55), (2.65, .75), (-3.3, .7)):
        for k in range(8): h = np.linspace(0, 2 * np.pi, 30); rr = .20 + .012 * k + .05 * np.sin(k * .4); R.append(tube(np.stack([x + rr * np.cos(h), y + rr * np.sin(h), np.full(30, DECK + .02 + .034 * k)], -1), .019, 6))
    for x, y in ((2.1, -.75), (-4.0, -.6)):
        h = np.linspace(0, 9 * 2 * np.pi, 240); rr = .14 + .20 * (h / h[-1]); R.append(tube(np.stack([x + rr * np.cos(h), y + rr * np.sin(h), DECK + .02 + .012 * np.sin(h * .7) + .03 * (1 - h / h[-1])], -1), .016, 6))
    jar = lambda x, y, s: sheet(np.stack([x + s * np.outer(np.array([.0, .15, .21, .20, .11, .085, .11]), np.cos(np.linspace(0, 6.2832, 25))), y + s * np.outer(np.array([.0, .15, .21, .20, .11, .085, .11]), np.sin(np.linspace(0, 6.2832, 25))), DECK + s * np.outer(np.array([0, 0, .16, .32, .44, .50, .54]), np.ones(25))], -1)[:, ::-1])
    I += [jar(-3.9, .55, 1.0), jar(-4.35, .25, .85)]; W.append(block((-4.7, -.55, DECK + .22), (.42, .26, .22), bevel=.015)); W += [block((0, s * 1.3, 1.22), (.09, .07, .03), bevel=.01) for s in (1, -1)]
    # oars lashed out over the rail: the divers' ropes hang from these
    for x in (-2.2, -.7, .9, 2.3): W.append(tube([(x, -.6, 1.10), (x + .05, -2.3, 1.22), (x + .1, -4.2, 1.18)], [.034, .032, .026], 8)); W.append(block((x + .12, -4.55, 1.17), (.085, .42, .012), bevel=.004))
    return dict(hull=_planking(0.0), inner=_planking(.075, .35), wood=Mesh.join(W), trim=Mesh.join(T), rope=Mesh.join(R), sail=Mesh.join(C), jar=Mesh.join(I))
