"""The date palm (Phoenix dactylifera) at any age, with its fruit and the stone inside it.

A palm makes one leaf after another, each turned 137.5 degrees from the last.  A leaf rises as a closed
spear, opens, leans out, dries and is lost, and its base stays behind as one step of the trunk.
"""
import numpy as np
from film.core import Mesh, normals, unit
from models.sdf import *
from sims.ik import rot
TURN = np.radians(137.508)


def _smooth(a, b, x): x = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)


def fronds(base, side, lift, droop, length, opened, dry, bend=None, pairs=62, n=22, seed=0):
    """Many leaves at once.  Per leaf: base point, compass angle, angle above the horizon at the base, how far it arches,
    length, how open its blades are (0 to 1), how dry, and the wind's bend (along, across). Returns blades and stems."""
    K = len(length); g = np.random.default_rng(seed); s = np.linspace(0, 1, n); bend = np.zeros((K, 2)) if bend is None else bend; b2 = s ** 1.4
    a = np.asarray(side)[:, None] + bend[:, 1:2] * b2; e = np.asarray(lift)[:, None] - np.asarray(droop)[:, None] * s ** 1.25 - bend[:, :1] * b2; T = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)
    P = np.concatenate([np.zeros((K, 1, 3)), np.cumsum((T[:, 1:] + T[:, :-1]) * .5, 1)], 1) * (np.asarray(length)[:, None, None] / (n - 1)) + np.asarray(base)[:, None]; S = np.stack([-np.sin(a), np.cos(a), 0 * a], -1); U = np.cross(S, T); U *= np.sign(U[..., 2:3] + 1e-9) * 0 + 1
    # stems
    th = np.linspace(0, 2 * np.pi, 7); r = (np.asarray(length)[:, None] ** .8) * (.0125 * (1 - s) ** 1.1 + .0022) * (1 + 1.6 * np.exp(-s / .035)); ring = S[:, :, None] * (np.cos(th) * 1.25)[None, None, :, None] + U[:, :, None] * (np.sin(th) * .75)[None, None, :, None]; Vs = (P[:, :, None] + ring * r[:, :, None, None]).reshape(-1, 3); Ns = unit(ring).reshape(-1, 3); i = np.arange(n * 7).reshape(n, 7); q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[:-1, :-1], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 3); Fs = (q[None] + (np.arange(K) * n * 7)[:, None, None]).reshape(-1, 3)
    rs = np.stack([np.repeat(s[None], K, 0)[:, :, None] * 3 + 0 * th, 0 * r[:, :, None] + .5 + 0 * th, np.arange(K)[:, None, None] + 0 * r[:, :, None] + 0 * th, np.asarray(dry)[:, None, None] * .9 + 0 * r[:, :, None] + 0 * th], -1).reshape(-1, 4)
    # blades: two rows, folded along the middle, each hanging a little under its own weight
    m = pairs * 2; u = .10 + .90 * (np.arange(m) + .5) / m; sg = np.where(np.arange(m) % 2, 1., -1.); j = u * (n - 1); k = np.minimum(j.astype(int), n - 2); w = (j - k)[None, :, None]; at = lambda A: A[:, k] * (1 - w) + A[:, k + 1] * w; p, t, sd, up = at(P), unit(at(T)), unit(at(S)), unit(at(U)); j1, j2, j3 = g.normal(size=(3, 1, m)); op = np.asarray(opened)[:, None]
    th_ = op * np.radians(66 - 40 * u ** 2 + 5 * j1) + .015; vee = np.radians(np.where(np.arange(m) // 2 % 3 == 0, 34, np.where(np.arange(m) // 2 % 3 == 1, 8, -14)) + 7 * j2) * op; d = t * np.cos(th_)[..., None] + (sd * sg[None, :, None] * np.cos(vee)[..., None] + up * np.sin(vee)[..., None]) * np.sin(th_)[..., None]
    L = np.asarray(length)[:, None] * .150 * (.42 + .58 * _smooth(.08, .34, u)) * (1 - .50 * _smooth(.62, 1.0, u)) * (1 + .07 * j3) * (.55 + .45 * op); wd = .0078 * np.asarray(length)[:, None] ** .75 * (.3 + .7 * op) * np.ones_like(L); q = np.array([0, .30, .66, 1.0]); wq = np.array([.55, 1, .80, .04]); c = np.cross(d, up); c = unit(c + 1e-9); nn = np.cross(c, d)
    row = p[:, :, None] + d[:, :, None] * (L[..., None] * q)[..., None]; row[..., 2] -= (L[..., None] * q ** 2) * (.10 + .22 * np.asarray(dry)[:, None, None]) * op[..., None]; hw = (wd[..., None] * wq)[..., None]; V = np.stack([row - c[:, :, None] * hw + nn[:, :, None] * hw * .38, row, row + c[:, :, None] * hw + nn[:, :, None] * hw * .38], 3); shape = V.shape[:4]; V = V.reshape(-1, 3)
    i = np.arange(12).reshape(4, 3); f = np.concatenate([np.stack([i[:-1, x], i[:-1, x + 1], i[1:, x + 1], i[:-1, x], i[1:, x + 1], i[1:, x]], -1).reshape(-1, 3) for x in (0, 1)]); Fb = (f[None] + (np.arange(K * m) * 12)[:, None, None]).reshape(-1, 3); R = np.empty(shape + (4,)); R[..., 0] = q[None, None, :, None]; R[..., 1] = np.array([-1., 0, 1]); R[..., 2] = (np.arange(K)[:, None] * 3.1 + np.arange(m) * .37)[:, :, None, None]; R[..., 3] = (np.asarray(dry)[:, None] * (.7 + .3 * np.abs(j3)) + .10 * _smooth(1.1, 2.2, np.abs(j1)))[:, :, None, None]
    return Mesh(V, Fb, R.reshape(-1, 4)), Mesh(Vs, Fs, rs, n=Ns)


class Palm:
    """A palm described by how many leaves it has made so far. at(count, bend) gives everything standing at that age."""
    LIVE = 38; trim = (0., 1., 0.)          # leaves cut away before harvest: compass angle, half width, how far along the cutting is
    def __init__(self, height=5.6, leaves=132, reach=3.7, seed=1): g = np.random.default_rng(seed); self.h, self.N, self.reach = height, leaves, reach; self.j = g.normal(size=(leaves + 60, 5)); self.a0 = g.uniform(0, 6.28); self.lean = g.normal(size=2) * .035
    def level(self, i): u = np.clip((np.asarray(i, float) - 14) / (self.N - 14), 0, None); return -.02 + self.h * u ** 1.12                    # height of the foot of leaf i
    def size(self, i): return .16 + (self.reach - .16) * _smooth(-3, 40, i) ** 1.15
    def girth(self, i): return .012 + .150 * _smooth(0, 34, i)
    def axis(self, z): z = np.asarray(z, float); return np.stack([self.lean[0] * z * (z / self.h), self.lean[1] * z * (z / self.h), z], -1)
    def top(self, count): return self.axis(self.level(count) + .10 * _smooth(0, 30, count))
    def at(self, count, bend=None):
        """every leaf standing when the palm has made `count` of them"""
        i = np.arange(max(0, int(count) - self.LIVE - 4), int(count) + 1)
        age = count - i                              # in leaves made since
        life = age / self.LIVE                       # 0 new, 1 dead
        j = self.j[i]                                # no two leaves alike
        side = self.a0 + i * TURN + .10 * j[:, 1]    # each turned 137.5 degrees
        length = self.size(i) * _smooth(0, 7, age) * (1 + .06 * j[:, 0])
        length = length * (1 - _smooth(1.0, 1.09, life)) * self.pruned(side, life)
        on = length > .004
        i, age, life, j, side, length = (q[on] for q in (i, age, life, j, side, length))
        lift = np.radians(87 - 118 * np.clip(life, 0, 1.1) ** 1.12 + 4 * j[:, 2])
        arch = np.radians(10 + 66 * _smooth(.04, .7, life) + 7 * j[:, 3])
        opened = _smooth(3.0, 9.5, age) * (.10 + .90 * _smooth(3, 16, i))
        dry = _smooth(.84, 1.0, life + .02 * j[:, 4])
        out = np.stack([np.cos(side), np.sin(side), 0 * side], -1)
        foot = self.axis(self.level(i) + .10 * _smooth(0, 30, i))
        foot = foot + out * (self.girth(i) * _smooth(0, 12, age))[:, None] * .8
        if bend is not None:                         # the wind, less for short leaves
            bend = bend[i % len(bend)] * np.minimum(length / self.reach, 1)[:, None]
        return fronds(foot, side, lift, arch, length, opened, dry, bend)
    def pruned(self, side, life):
        """old leaves on one side are cut before harvest"""
        a, half, done = self.trim; off = np.abs(np.angle(np.exp(1j * (side - a)))); return 1 - done * _smooth(half, half * .75, off) * _smooth(.36, .50, life)
    def steps(self, count):
        """the leaf bases left on the trunk: one transform each (use with the `boot` mesh)"""
        i = np.arange(0, int(np.floor(count)) + 1); s = _smooth(1, 15, count - i) * self.girth(i) / .162 * (1 + .08 * self.j[i, 0]); ok = s > .02; i, s = i[ok], s[ok]; a = self.a0 + i * TURN + .10 * self.j[i, 1]; M = np.zeros((len(i), 3, 4)); c, q = np.cos(a), np.sin(a); M[:, 0, 0], M[:, 1, 0], M[:, 0, 1], M[:, 1, 1], M[:, 2, 2] = c, q, -q, c, 1; M[:, :, :3] *= s[:, None, None]; M[:, :, 3] = self.axis(self.level(i)); return M
    def core(self, count): z = np.linspace(-.25, self.level(count) + .16 * _smooth(4, 30, count), 60); k = np.interp(z, self.level(np.arange(self.N + 40)), np.arange(self.N + 40)); r = self.girth(k) * (.96 - .3 * _smooth(-.35, 0, z - z[-1])) * (1 + .5 * np.exp(-np.maximum(z, 0) / .25) * _smooth(40, 100, count)); return tube(self.axis(z), np.maximum(r * _smooth(2, 26, count - 0 * z), .001), 26)


def _boot():
    def f(p):
        q = p @ rot([0, 1, 0], np.radians(-34)); x, y, z = q[..., 0], q[..., 1], q[..., 2]; w = .115 - .28 * np.clip(z, 0, .3) ; d = np.maximum(np.abs(y) - np.maximum(w, .035), np.abs(x - .15 - .55 * y * y / .1 * .1) - (.034 - .05 * np.clip(z, 0, .3)) * (1 - (y / .13) ** 2 * .6)); d = np.maximum(d, np.maximum(-z - .10, z - .215 - .03 * np.sin(y * 60))); return d * .8 - .006 + .002 * np.sin(z * 90) * np.sin(y * 170)
    v, t = skin(f, (-.12, -.17, -.16), (.42, .17, .34), .0055); return dict(v=v, f=t, n=normals(v, t))
def boot(): d = cached("palm-boot", _boot); return Mesh(d["v"], d["f"], d["v"], n=d["n"])


def bunch(seed=0, strands=30, each=13, long=.52):
    """A hanging cluster: +x is away from the trunk. Returns stalk mesh, and the place, turn and size of every date. The date's stem end is at -x of its own frame."""
    g = np.random.default_rng(seed); s = np.linspace(0, 1, 16); stalk = np.c_[.10 + .60 * s ** .8, .03 * np.sin(s * 3) * g.normal(), .30 * np.sin(s * 2.2) - .42 * s ** 2.4]; o = [tube(stalk, .017 - .006 * s, 8)]; P, R, S = [], [], []; tip = stalk[-1]
    for k in range(strands):
        a = k * TURN + g.normal() * .2; e = np.sqrt((k + .5) / strands); d = unit(np.array([np.cos(a) * e * .85 + .30, np.sin(a) * e * .85, -.55])); p = stalk[-1 - k % 5].copy(); path = [p]; L = long * g.uniform(.75, 1.1)
        for q in range(14): d = unit(d + [0, 0, -.13]); p = p + d * L / 14; path.append(p)
        path = np.array(path); o.append(tube(path, np.linspace(.0034, .0016, 15), 5))
        for q in range(each): u = .24 + .76 * (q + g.uniform(.1, .9)) / each; j = u * 14; i = min(int(j), 13); c = path[i] + (path[i + 1] - path[i]) * (j - i); t = unit(path[i + 1] - path[i]); b = q * 2.4 + k; x = unit(np.cross(t, [.3, .9, .2])); y = np.cross(t, x); out = unit(x * np.cos(b) + y * np.sin(b)); ax = unit(out * .80 + t * .75); z = unit(np.cross(ax, [.2, .1, 1.])); P.append(c + ax * .0195); R.append(np.stack([ax, np.cross(z, ax), z], -1)); S.append(g.uniform(.90, 1.08))
    return Mesh.join(o), np.array(P), np.array(R), np.array(S)


def _lathe(r, n=120, m=96, x=(-.5, .5)):
    u = (1 - np.cos(np.linspace(0, np.pi, n))) / 2; a = np.linspace(0, 2 * np.pi, m); U, A = np.meshgrid(u, a, indexing="ij"); X = x[0] + (x[1] - x[0]) * U; Rr = r(U, A); return np.stack([X, Rr * np.cos(A), Rr * np.sin(A)], -1)
def _date(U, A): q = 2 * U - 1; return .265 * np.clip(1 - np.abs(q - .06 * (1 - q * q)) ** 2.7, 0, 1) ** .5 * (1 + .025 * np.sin(A * 2 + 1) + .02 * np.sin(A * 3 + U * 5))
def _pip(U, A): r = .118 * np.clip(1 - np.abs(2 * U - 1) ** 2.3, 0, 1) ** .56; d = np.angle(np.exp(1j * (A - np.pi / 2))); return r * (1 - .42 * np.exp(-(d / .30) ** 2) * _smooth(0, .12, U) * _smooth(1, .88, U) + .035 * np.sin(U * 40 + 3 * np.sin(A * 2)) * .4)
def date(n=120, m=96): return sheet(_lathe(_date, n, m)[:, ::-1])
def pip(n=140, m=120): return sheet(_lathe(_pip, n, m, (-.32, .32))[:, ::-1])
def cap(): a = np.linspace(0, 2 * np.pi, 40); u = np.linspace(0, 1, 8); U, A = np.meshgrid(u, a, indexing="ij"); r = U * .125 * (1 + .16 * np.cos(3 * A)); return Mesh.join([sheet(np.stack([-.515 + .075 * U ** 2.2, r * np.cos(A), r * np.sin(A)], -1)), tube([(-.60, .01, .0), (-.55, 0, 0), (-.50, 0, 0)], [.030, .024, .04], 10)])
def wither(k, n=120, m=96, seed=3):
    """a date at k: 0 fresh, 1 shrunk on to its stone; the triangle list never changes"""
    fresh = _lathe(_date, n, m)
    stone = _lathe(_pip, n, m, (-.32, .32)) * .985
    along, a = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 2 * np.pi, m), indexing="ij")
    g = np.random.default_rng(seed)
    folds = 0
    for waves, twist in zip((3, 5, 7, 11, 16), (3, 5, 8, 11, 13)):
        lean = 2.0 * np.sin(along * twist + g.uniform(0, 6))
        folds = folds + np.sin(a * waves + g.uniform(0, 6) + lean) / waves ** .55
    deep = np.sin(np.pi * min(k * 1.15, 1)) ** .8        # folds come, then go
    now = fresh * (1 - k) + stone * k
    now[..., 1:] *= (1 - .20 * deep * np.clip(folds * .5 + .35, 0, 1))[..., None]
    paint = np.c_[fresh[:, ::-1].reshape(-1, 3), 0 * a.reshape(-1)]
    return sheet(now[:, ::-1], rest=paint)
