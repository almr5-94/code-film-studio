"""The pearl bank: rippled sand, broken rock, branching coral, sea grass and scattered oysters."""
import numpy as np
from film.core import Mesh, normals, unit
from models.sdf import *


def ground(x, y):
    """height of the sea floor, usable for placing feet, corals and stones"""
    return .22*np.sin(x*.31 + .4)*np.cos(y*.27) + .10*np.sin(x*.83 + y*.5 + 1) + .05*np.sin(x*1.9 - y*1.3) + .018*np.sin((x*5.2 + y*1.3 + .5*np.sin(x*1.1 + y*.7))*1.6)


def floor(size=34.0, n=1100, centre=(0, 0)):
    b = 3.0; s = np.sinh(np.linspace(-1, 1, n)*b)/np.sinh(b)*size; x, y = np.meshgrid(s + centre[0], s + centre[1]); return sheet(np.stack([x, y, ground(x, y)], -1))


def _rock(seed):
    g = np.random.default_rng(seed); c = g.normal(size=(7, 3))*[.34, .34, .16]; r = g.uniform(.20, .42, 7); k = g.normal(size=(9, 3))*g.uniform(3, 13, (9, 1)); o = g.uniform(0, 6, 9)
    def f(p):
        d = ball(p, c[0], r[0])
        for i in range(1, 7): d = melt(d, egg(p, c[i], (r[i], r[i]*.85, r[i]*.66)), .10)
        return (d + sum(np.sin(p @ k[i] + o[i])*.10/np.linalg.norm(k[i])**.75*1.4 for i in range(9)))*.75
    v, t = skin(f, (-1.5, -1.5, -.9), (1.5, 1.5, .95), .021); return dict(v=v, f=t, n=normals(v, t))


def rock(seed): d = cached(f"rock{seed}", _rock, seed); return Mesh(d["v"], d["f"], d["v"] + seed*3.0, n=d["n"])


def staghorn(seed, depth=6, spread=.62):
    """each branch splits, thins, and turns back up towards the light"""
    g = np.random.default_rng(seed); out = []
    def grow(p, d, l, r, k):
        n = 7; P = [p]; q = d
        for i in range(n): q = unit(q + g.normal(size=3)*.11 + np.array([0, 0, .085])); P.append(P[-1] + q*l/n)
        rr = np.linspace(r, r*.76, n + 1)*(1 + .10*g.normal(size=n + 1)); out.append(tube(np.array(P), rr, 9))
        if k == 0: out.append(blob_tip(P[-1], rr[-1])); return
        for _ in range(2 + (g.random() < .45)): a = unit(q + g.normal(size=3)*spread); a[2] = abs(a[2])*.7 + .15; grow(P[-1] - q*r*.4, unit(a), l*g.uniform(.72, .95), r*.77, k - 1)
    for _ in range(4): grow(np.array([0, 0, -.05]), unit(g.normal(size=3)*[1, 1, .3] + [0, 0, .8]), .13, .024, depth - 2)
    return Mesh.join(out)


def blob_tip(c, r): th, ph = np.meshgrid(np.linspace(0, np.pi, 7), np.linspace(0, 2*np.pi, 11), indexing="ij"); return sheet(np.stack([np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph), np.cos(th)], -1)*r + c)


def table_coral(seed):
    g = np.random.default_rng(seed); u, a = np.meshgrid(np.linspace(0, 1, 60), np.linspace(0, 2*np.pi, 160), indexing="ij"); r = u*.42*(1 + .10*np.sin(a*3 + g.uniform(0, 6)) + .05*np.sin(a*11)); z = .24 + .09*u**2 + .012*np.sin(a*26 + u*30)*u + .010*np.sin(r*150); top = sheet(np.stack([r*np.cos(a), r*np.sin(a), z], -1)); bot = sheet(np.stack([r*np.cos(a), r*np.sin(a), z - .035*(1 - u*.8)], -1)[:, ::-1]); return Mesh.join([top, bot, tube([(0, 0, -.1), (.02, 0, .1), (0, 0, .25)], [.10, .06, .12], 14)])


def grass(seed, n=34, h=.42):
    g = np.random.default_rng(seed); o = []; t = np.linspace(0, 1, 9)
    for _ in range(n):
        p = g.normal(size=2)*.10; a = g.uniform(0, 6.283); l = h*g.uniform(.5, 1.1); b = g.uniform(.1, .4); d = np.array([np.cos(a), np.sin(a), 0]); s = np.array([-d[1], d[0], 0])*.006
        c = np.array([p[0], p[1], 0]) + np.outer(t**2*b*l, d) + np.outer(t*l, [0, 0, 1]); w = (1 - t**4)[:, None]; o.append(sheet(np.stack([c - s*w, c + s*w], 1), 0, np.stack([np.c_[0*t - .006, t*l, 0*t + p[0]], np.c_[0*t + .006, t*l, 0*t + p[0]]], 1)))
    return Mesh.join(o)
