"""THE DATE - one unbroken camera move around the life of a palm.

A date stone lies in blown sand. The camera follows its root down to water and its shoot up through the night;
the palm climbs in a single day, the desert opens behind it, the fruit ripens, one date lets go, and what the
wind leaves of it is a stone in the sand.

World: metres, desert floor near z = 0, the stone at the origin.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp
from film.stage import *
from film.looks import *
from sims.dunes import Desert
from sims.sand import blown, burst
from sims.grow import Growth, cone
from sims.wind import gust, sway
from sims.bodies import Bodies
from sims.ik import rot
from models import palm as PM
from models.plankton import blob
FPS, LENGTH = 24, 27.0
TITLE, TAGLINE = "The Date", "One unbroken shot, computed from nothing but code"
CHAPTERS = [  # start, technique, file, function shown in the vertical cut
    (0.0, "Wind-blown sand", "sims/sand.py", "hop"), (3.7, "Space colonisation", "sims/grow.py", "_reach"), (7.7, "Procedural growth", "models/palm.py", "at"), (11.2, "Secondary motion", "sims/wind.py", "ride"),
    (15.4, "Dune building", "sims/dunes.py", "blow"), (18.9, "Procedural modeling", "models/palm.py", "bunch"), (22.0, "Rigid body dynamics", "sims/bodies.py", "_push"), (24.4, "Shape blending", "models/palm.py", "wither")]
NOTES = ["Every grain hops, is caught by the wind, and knocks others loose.", "Each root tip leans towards the water nearest to it.", "Leaf after leaf, each turned 137.5 degrees from the last.", "Every leaf is a weight on a spring, and gusts arrive in turn.",
    "Sand is lifted, dropped in shelter, and slides when too steep.", "Stalk, strands and fruit are placed by a few short rules.", "A push at each touch stops the fall and sets the spin.", "The fruit shrinks on to the stone it was grown around."]
LABELS = [(.9, 3.2, "Date stone", "Phoenix dactylifera"), (5.0, 7.0, "First roots", "seeking water"), (8.4, 10.6, "First leaves", "one night"), (15.9, 18.2, "The grove", "wind from the west"), (20.0, 21.9, "Ripe dates", "tamr")]

DS = .036; HEAD = 134.0; BUNCH = np.radians(30.0); LET_GO = 22.15        # length of a date; leaves on the grown palm; where the hero bunch hangs
PALM = PM.Palm(seed=1)
leaves = keys((7.6, 0), (8.35, 3.6), (9.1, 8), (10.0, 15), (11.6, 40), (13.6, 88), (15.4, 122), (17.0, HEAD), (30, HEAD))
fall = keys((LET_GO, 0), (23.75, 1.12), (24.3, 1.55), (25.2, 2.9), (30, 2.95))                 # film time to falling time: the drop is slowed a little


def ripple(x, y): w = x * .96 + y * .28 + .013 * np.sin(y * 23 + 1) + .008 * np.sin(x * 9 - y * 31); return .0030 * (np.sin(w * 2 * np.pi / .095) + .28 * np.sin(w * 4 * np.pi / .095 + 1.1))
def bake_drop(way):
    """a few dates let go of the bunch, the first of them the one we follow"""
    P, R, S = way; P, R = np.array(P), np.array(R); b = Bodies([(-.0088, 0, 0), (.0005, 0, 0), (.0096, 0, 0)], [.0078, .0094, .0076], P, Rotation.from_matrix(R).as_quat(), ground=lambda x, y: LAND.height(x, y), area=((-1.5, -1.5), (2.5, 2.5)))
    X, Q = b.bake(3.0, 120, [0, .24, .41, .70], sub=16, roll=70., bounce=.16); return dict(X=X, Q=Q)
def bake_sand(): P, V = blown(3200, ((-.42, -.42), (.42, .42)), 7.4, FPS * 2, wind=lambda t: .85 + .45 * np.sin(t * 1.9) * np.sin(t * .7 + 1), along=(.96, .28), up=1.15); return dict(P=P, V=V)
def bake_burst(): P, V = burst(5200, 1.5, 1.2, 120, lean=(.4, .1)); return dict(P=P, V=V)
def bake_roots():
    g = Growth((.009, 0, -.004), cone(760, (.009, 0, -.02), .36, .17, 1), .0045, .07, .008, lean=(0, 0, -.22), trunk=[(.009 + .002 * np.sin(k * .8), 0, -.004 - .004 * k) for k in range(1, 7)], tip=.00042); return dict(P=g.P, up=g.up, born=g.born, thick=g.thick, used=np.minimum(g.used, 1e6), wanted=g.wanted)
LAND = Desert(calm=(0, 0, 11.), seed=4, rounds=200, turn=.9)


class Film(Stage):
    FAST = ((22.2, 24.3),)
    LIGHT = staticmethod(light((-1, dict(GOLDEN, side=60., exposure=.80)), (2.7, dict(GOLDEN, side=60., exposure=.80)), (3.62, dict(BURIED, side=66.)), (7.3, dict(BURIED, side=96.)), (7.62, dict(NIGHT, side=100., exposure=.07)), (7.84, dict(NIGHT, side=100., exposure=.07)), (8.45, dict(NIGHT, side=101., height=37.)), (8.75, dict(NIGHT, side=102., height=36., sun_c=(.40, .55, .92))), (9.08, dict(NIGHT, side=103., height=35., sun_c=(.01, .012, .02), zenith=(.014, .025, .075), horizon=(.10, .08, .10), stars=.9)), (9.2, dict(NIGHT, side=128., height=5., sun_c=(.01, .012, .02), zenith=(.02, .035, .10), horizon=(.17, .12, .13), stars=.7)), (9.45, dict(DAWN, side=128., height=5., sun_c=(.5, .3, .22), zenith=(.03, .05, .13), horizon=(.26, .17, .17), exposure=1.6, stars=.5)),
        (10.0, dict(DAWN, side=130., height=6.)), (11.4, dict(GOLDEN, side=122., height=20., sun_c=(15., 11., 7.4), exposure=.62)), (13.2, dict(DAY, side=104., height=48., exposure=.50)), (15.4, dict(DAY, side=86., height=36., exposure=.54)), (17.6, dict(GOLDEN, side=70., height=19., sun_c=(15., 10., 5.8), exposure=.72)), (20.0, dict(GOLDEN, side=62., height=15., sun_c=(15., 9.2, 4.8), blur=.004)), (21.6, dict(GOLDEN, side=60., blur=.012)), (24, dict(GOLDEN, side=60., exposure=.80, blur=.010)), (27.5, dict(GOLDEN, side=60., exposure=.80))))
    APERTURE = staticmethod(keys((0, .022), (3.4, .018), (4.4, .010), (7.3, .008), (7.8, .0016), (9.4, .0016), (11, .003), (15, .0008), (19, .001), (20.4, .008), (21.6, .013), (23.6, .010), (24.6, .020), (27, .022)))

    # ---- where things are
    @staticmethod
    def hang(): z = PALM.level(HEAD - 26); out = np.array([np.cos(BUNCH), np.sin(BUNCH), 0]); return xform(rot([0, 0, 1], BUNCH), PALM.axis(z) + out * .10)
    @classmethod
    def drop(cls):
        if "_drop" not in cls.__dict__:
            _, P, R, S = PM.bunch(0); M = cls.hang(); W = P @ M[:, :3].T + M[:, 3]; low = np.argsort(W[:, 2] - .35 * (W[:, :2] @ [np.cos(np.radians(-62)), np.sin(np.radians(-62))]))[:60]; pick = [int(low[0])]
            for i in low[1:]:
                if len(pick) < 4 and min(np.linalg.norm(W[i] - W[j]) for j in pick) > .10: pick.append(int(i))
            cls._pick = pick; d = bake("date-drop", bake_drop, [W[pick].tolist(), (M[:, :3] @ R[pick]).tolist(), 1.0]); cls._drop = d
        return cls._drop
    @classmethod
    def rest(cls):
        """where the date ends up, and how it lies"""
        d = cls.drop(); p = d["X"][-1, 0].copy(); return np.array([p[0], p[1], 0.]), Rotation.from_quat(d["Q"][-1, 0]).as_matrix()
    @classmethod
    def fallen(cls, t, i=0):
        d = cls.drop(); f = float(fall(t)) * 120 if t > LET_GO else 0.0; f = min(f, len(d["X"]) - 1.001); k = int(f); q = Slerp([0, 1], Rotation.from_quat(d["Q"][k:k + 2, i])); return d["X"][k, i] * (1 - f + k) + d["X"][k + 1, i] * (f - k), q(f - k).as_matrix()
    def ground(self, x, y):
        q = self.rest()[0]; r0, r1 = np.hypot(x, y), np.hypot(x - q[0], y - q[1]); a, b = np.exp(-(r0 / .55) ** 4), np.exp(-(r1 / .55) ** 4); return LAND.height(x, y) + ripple(x, y) * a + ripple(x - q[0], y - q[1]) * b * (1 - a)

    def camera(self):
        at = lambda *p: (lambda t: np.array(p, float)); L, _ = self.rest(); L = L + [0, 0, float(LAND.height(L[0], L[1])) + .006]; g0 = float(LAND.height(0, 0)); crown = lambda t: PALM.top(leaves(t)) + [0, 0, .12 + .25 * PALM.size(leaves(t))]; hero = lambda t: self.fallen(t)[0]; first = self.fallen(0)[0]; tree = lambda t: PALM.top(leaves(t)) * [1, 1, .62] + [0, 0, .2]
        return Camera((-.8, at(0, 0, g0 + .006), -70, 15.5, .134, 36), (0.0, at(0, 0, g0 + .006), -66, 15, .125, 36), (2.7, at(.004, 0, g0 + .004), -50, 9, .098, 36), (3.6, at(.008, 0, -.002), -44, 3, .140, 38), (3.95, at(.008, 0, -.035), -42, 0, .17, 39), (4.6, at(.009, 0, -.085), -36, -5, .30, 42), (6.2, at(.009, 0, -.175), -8, -7, .52, 44), (7.2, at(.009, 0, -.06), 4, -5, .40, 42), (7.6, at(.006, 0, .0), 2, 0, .40, 42), (8.1, at(0, 0, .05), -2, 4, .44, 42), (9.0, crown, -14, 3, .72, 42), (10.2, crown, -32, -2, 1.9, 44),
            (11.6, crown, -52, -5, 4.2, 48), (13.4, crown, -76, -7, 7.0, 52), (15.2, tree, -88, 2, 11.5, 52), (17.2, at(1.0, 2.5, 3.6), -72, 13, 27.0, 50), (18.4, at(.6, 1.0, 4.4), -62, 11, 19.0, 46), (20.0, at(*(first + [-.05, .05, .22])), -58, 1, 2.3, 40), (21.3, at(*(first + [.0, 0, .02])), -64, -7, .42, 36), (22.1, at(*first), -66, -4, .30, 38), (22.7, hero, -70, 2, .42, 42), (23.75, hero, -66, 10, .40, 42), (24.5, lambda t: L, -58, 17, .30, 38), (26.0, lambda t: L, -62, 16, .165, 36), (27.0, lambda t: L, -66, 15, .125, 36))

    def prepare(self):
        r, m = self.r, self.r.material; q = self.quick; L, _ = self.rest(); self.L = L; g = np.random.default_rng(5)
        sand = dict(base=(.62, .435, .255), base2=(.52, .345, .19), rough=.92, u=(.0030, 10.5))
        m("sand", "dune", **sand); m("g0", "plain", base=(.60, .40, .22), rough=.45); m("g1", "plain", base=(.78, .66, .48), rough=.35); m("g2", "plain", base=(.30, .19, .12), rough=.5); m("g3", "glass", base=(.98, .90, .78), trans=1, ior=1.5)
        m("stone", "fruit", base=(.40, .235, .125), base2=(.27, .145, .075), rough=.55, u=(.00030, 13, .1, .16)); m("root", "skin", base=(.93, .84, .66), base2=(.86, .72, .50), rough=.42); m("drop", "glass", base=(.98, .99, 1.), trans=1, ior=1.333)
        m("blade", "leaf", base=(.105, .185, .070), base2=(.19, .255, .115), rough=.56, spec=.45, transl=.42, u=(1., 26.)); m("stem", "leaf", base=(.26, .30, .11), base2=(.34, .33, .13), rough=.45, u=(.3, 9.)); m("boot", "bark", base=(.36, .25, .155), base2=(.20, .135, .085), rough=.9, u=(1.,)); m("core", "bark", base=(.20, .135, .085), base2=(.10, .065, .04), rough=.95, u=(1.4,)); m("stalk", "plain", base=(.62, .36, .08), rough=.5); m("ripe", "fruit", base=(.30, .105, .030), base2=(.155, .045, .016), rough=.27, u=(.00060, 8.5, .30, .38)); m("cap", "plain", base=(.52, .36, .16), rough=.7)
        n = 900 if q else 1500; r.mesh("land0", Mesh.join([self.land((0, 0), n)]), fast=False); r.mesh("land1", self.land(L[:2], n), fast=False)
        for i in range(5): r.mesh(f"grain{i}", blob((0, 0, 0), g.uniform(.72, 1.15, 3), i, .30, 9), fast=False)
        r.mesh("bead", PM.sheet(PM._lathe(lambda U, A: np.sqrt(np.clip(U * (1 - U), 0, 1)), 9, 10)[:, ::-1] * 2), fast=False); r.mesh("drop", PM.sheet(PM._lathe(lambda U, A: np.sqrt(np.clip(U * (1 - U), 0, 1)), 24, 28)[:, ::-1] * 2), fast=False)
        # grains one can count, in two like patches: where the stone lies and where the date will
        k = 26000 if q else 70000; rad = .30 * g.uniform(0, 1, k) ** .85; a = g.uniform(0, 6.283, k); self.gp = np.c_[rad * np.cos(a), rad * np.sin(a)]; self.gs = np.exp(g.normal(size=k) * .38) * .00026; self.gR = Rotation.random(k, random_state=3).as_matrix(); self.gk = g.integers(0, 5, k); self.gm = g.choice(4, k, p=[.60, .20, .10, .10]); self.patch = [self.grains((0, 0)), self.grains(L[:2])]
        # what the roots grow through
        d = bake("date-roots", bake_roots); self.roots = Growth.__new__(Growth); [setattr(self.roots, a, d[a]) for a in ("P", "up", "born", "thick", "used", "wanted")]; self.roots.last = d["born"].max(); k = 16000 if q else 60000; P = np.c_[g.uniform(-.75, .75, (k, 2)), -.012 - .85 * g.uniform(0, 1, k) ** 1.1]; s = np.minimum(np.exp(g.normal(size=k) * .62) * .0017, .0042); near = cKDTree(d["P"]).query(P)[0]; ok = near > s + .0022; self.earth = P[ok], s[ok], Rotation.random(int(ok.sum()), random_state=5).as_matrix(), g.integers(0, 5, int(ok.sum())), g.choice(3, int(ok.sum()), p=[.55, .22, .23])
        s = bake("date-sand", bake_sand); self.air = s["P"], s["V"]; self.airs = np.exp(g.normal(size=s["P"].shape[1]) * .35) * .00021; s = bake("date-burst", bake_burst); self.puff = s["P"], s["V"]; self.puffs = np.exp(g.normal(size=s["P"].shape[1]) * .4) * .00030
        # palms
        r.mesh("boot", PM.boot(), fast=False); r.mesh("date", PM.date(), fast=False); r.mesh("cap", PM.cap(), fast=False); r.mesh("pip", PM.pip(), fast=False); w = gust(3, 1.0); self.bend = sway(np.linspace(0, .6, 43), np.random.default_rng(1).uniform(.55, .85, 43), LENGTH + 2, FPS, w)
        self.bunches = []
        for i in range(6): o, P, R, S = PM.bunch(i); r.mesh(f"stalk{i}", o, fast=False); self.bunches.append((P, R, S))
        few = PM.date(9, 8); P, R, S = self.bunches[0]; r.mesh("bunch-far", Mesh.join([few.moved(R[i], DS * S[i], P[i]) for i in range(0, len(P), 2)]), fast=False)
        self.kinds = [PM.Palm(height=h, seed=s, reach=c) for h, s, c in ((5.0, 11, 3.6), (6.6, 12, 3.9), (3.6, 13, 3.4))]; self.grove = []; spots = [(-7, 19), (6.5, 24), (-15, 28), (16, 21), (1.5, 34), (-24, 22), (27, 31), (-9, 43), (12, 46), (-31, 40), (21, 55), (-2, 58), (36, 48), (-20, 60), (8, 70), (-40, 62), (30, 74), (-12, 80), (44, 70), (-19, 14), (22, 11), (33, 17), (-34, 12), (-46, 34)]
        for i, (x, y) in enumerate(spots): x, y = x + g.normal() * 1.2, y + g.normal() * 1.2; self.grove.append((i % 3, xform(rot([0, 0, 1], g.uniform(0, 6.28)), (x, y, float(LAND.height(x, y)) - .05), g.uniform(.85, 1.12))))
        self.gboots = [k.steps(HEAD) for k in self.kinds]
        for i, k in enumerate(self.kinds): r.mesh(f"core{i}", k.core(HEAD), fast=False)
        self.grow = keys((15.6, 0), (18.6, 1), (30, 1)); self.tint = keys((16, ((.16, .26, .06), (.12, .20, .05))), (18.2, ((.52, .40, .06), (.44, .30, .05))), (19.6, ((.55, .24, .04), (.34, .13, .03))), (21.0, ((.30, .105, .030), (.155, .045, .016)))) if False else keys((16, (.16, .26, .06, .12, .20, .05)), (18.2, (.52, .40, .06, .44, .30, .05)), (19.6, (.50, .22, .04, .32, .12, .03)), (21.0, (.30, .105, .030, .155, .045, .016)))

    def land(self, c, n): m = LAND.mesh(c, near=.0011, reach=900., n=n); m.v[:, 2] = self.ground(m.v[:, 0].astype(float), m.v[:, 1].astype(float)); return Mesh(m.v, m.f, np.c_[m.v[:, :2] - np.asarray(c), 0 * m.v[:, 2]])
    def grains(self, c): P = self.gp + np.asarray(c); return many(np.c_[P, self.ground(P[:, 0], P[:, 1]) + self.gs * .25], self.gR, self.gs)

    def lights(self, t, eye, target, dist, view):
        e = float(pulse(3.3, 3.9, 7.1, 7.6, t)); return lamps(view, target, dist, .17 * e, key=(1., .86, .66), fill=(.72, .80, 1.), back=False) if e > .001 else []

    # ---- one instant
    def compose(self, t):
        L, RL = self.rest(); end = t > 18.0; self.put("land1" if end else "land0", "sand")
        for i in range(5):      # the patch of grains one can count
            if t < 5 or t > 21: M = self.patch[int(end)]; [self.crowd(f"grain{i}", f"g{j}", M[(self.gk == i) & (self.gm == j)]) for j in range(4)]
        z0 = float(self.ground(np.array([0.]), np.array([0.]))[0]); lie = xform(RL, (0, 0, z0 + .0022), DS)
        if t < 9.5: self.put("pip", "stone", lie)
        if t < 4.4 or t > 24.3:      # grains on the wind; the last seconds blow exactly as the first ones do
            s = (t if t < 5 else t - LENGTH) + 2.8; c = np.zeros(2) if t < 5 else L[:2]; P, V = (lerp_frames(a, s, FPS * 2).astype(float) for a in self.air); far = (np.abs(np.diff(np.stack([self.air[0][int(s * FPS * 2)][:, 0], self.air[0][int(s * FPS * 2) + 1][:, 0]]), axis=0))[0] < .2); P[:, :2] += c; P[:, 2] += self.ground(P[:, 0], P[:, 1]); ok = far & (np.linalg.norm(P - self.eye, axis=1) > .035); a = 1.0 if t < 5 else float(ease(24.3, 25.6, t))
            for j, w in enumerate(("g0", "g1")): k = ok & (np.arange(len(P)) % 2 == j); self.specks(P[k], V[k], self.airs[k] * a, w)
        if 3.0 < t < 9.2:
            s = float(keys((3.3, 0), (4.4, 10), (7.1, self.roots.last), (10, self.roots.last))(t)); self.moved("roots", "root", self.roots.mesh(s)); P, sz, R, k, c = self.earth; ok = np.linalg.norm(P - self.eye, axis=1) > .74 * self.dist
            for i in range(5): [self.crowd(f"grain{i}", f"g{j}", many(P[w], R[w], sz[w])) for j in range(3) for w in [ok & (k == i) & (c == j)] if w.any()]
            W = self.roots.wanted; d = np.clip((self.roots.used + 5 - s) / 5, 0, 1); w = d > 0; self.crowd("drop", "drop", many(W[w], None, .0030 * d[w] * (.7 + .5 * np.sin(np.arange(len(W))[w] * 7.7) ** 2)))
        n = float(leaves(t)); wind = lerp_frames(self.bend, max(t, 0), FPS) * [.085, .055]
        if n > .01: self.tree(t, n, wind)
        for i, (k, M) in enumerate(self.grove): self.put(f"crown{k}", "blade", M) if self.far(t, k, wind) else None; self.put(f"stems{k}", "stem", M); self.put(f"core{k}", "core", M); B = self.gboots[k]; Q = np.empty_like(B); Q[:, :, :3] = np.einsum("ij,njk->nik", M[:, :3], B[:, :, :3]); Q[:, :, 3] = B[:, :, 3] @ M[:, :3].T + M[:, 3]; self.crowd("boot", "boot", Q); [self.put("bunch-far", "ripe", self.on(M, self.arm(self.kinds[k], a))) for a in (.4, 2.0, 3.5, 5.2)]; [self.put("stalk0", "stalk", self.on(M, self.arm(self.kinds[k], a))) for a in (.4, 2.0, 3.5, 5.2)]
        if t > LET_GO: self.falling(t, L, RL)

    @staticmethod
    def on(A, B): M = np.empty((3, 4)); M[:, :3] = A[:, :3] @ B[:, :3]; M[:, 3] = A[:, :3] @ B[:, 3] + A[:, 3]; return M
    @staticmethod
    def arm(p, a): return xform(rot([0, 0, 1], a), p.axis(p.level(HEAD - 26)) + np.array([np.cos(a), np.sin(a), 0]) * .10)
    def far(self, t, k, wind):
        """the grove moves too, once per picture"""
        if getattr(self, f"_far{k}", None) != int(t * FPS + .5):
            setattr(self, f"_far{k}", int(t * FPS + .5)); a, b = self.kinds[k].at(HEAD, np.roll(wind, 7 * k + 3, 0))
            for n, m in ((f"crown{k}", a), (f"stems{k}", b)): self.r.mesh(n, m) if n not in self.known else self.r.mesh(n, v=m.v, n=m.n); self.known.add(n)
        return True
    def tree(self, t, n, wind):
        PALM.trim = (BUNCH - .85, 1.05, float(ease(15.8, 18.2, t))); a, b = PALM.at(n, wind); self.r.mesh("crown", a); self.r.mesh("stems", b); self.put("crown", "blade"); self.put("stems", "stem"); self.r.mesh("core", PALM.core(n)); self.put("core", "core") if n > 3 else None; S = PALM.steps(n); self.crowd("boot", "boot", S)
        g = float(self.grow(t))
        if g < .01: return
        c = self.tint(t); self.r.material("ripe-now", "fruit", base=c[:3], base2=c[3:], rough=.27, u=(.00008 + .00052 * float(ease(19, 21, t)), 8.5, .30, .38 * float(ease(18.5, 21, t)))); gone = self._pick if t > LET_GO else []
        for i, (P, R, Z) in enumerate(self.bunches):
            M = self.hang() if i == 0 else self.arm(PALM, BUNCH + i * 1.047 + .12 * np.sin(i * 5)); M = np.array(M, float); M[:, :3] *= ease(0, 1, min(g * 1.25, 1)); s = .010 * np.sin(t * 1.6 + i) * float(1 - ease(20.6, 21.6, t)); M[:, :3] = rot([0, 0, 1], s) @ M[:, :3]; self.put(f"stalk{i}", "stalk", M); W = P @ M[:, :3].T + M[:, 3]; T = many(W, np.einsum("ij,njk->nik", M[:, :3] / max(np.linalg.norm(M[:, 0]), 1e-6), R), DS * Z * float(ease(.25, 1, g))); us = np.zeros((len(W), 4)); us[:, 0] = np.arange(len(W)) * .137 + i; us[:, 1] = .35 * np.sin(np.arange(len(W)) * 2.3); keep = np.ones(len(W), bool)
            if i == 0: keep[gone] = False
            self.crowd("cap", "cap", T); self.crowd("date", "ripe-now", T[keep], us[keep])
    def falling(self, t, L, RL):
        lift = float(self.ground(L[:1], L[1:2])[0] - LAND.height(L[0], L[1])); k = float(ease(24.5, 26.3, t)); size = DS * self.bunches[0][2][self._pick]
        for i in range(4):
            p, R = self.fallen(t, i); near = np.exp(-np.hypot(*(p[:2] - L[:2])) * 8); p = p + [0, 0, lift * near - .004 * float(ease(24.3, 25.4, t))]
            if i: self.put("date", "ripe", xform(R, p, size[i] * float(1 - ease(25.0, 26.2, t)) + 1e-6), user=(i * .3, .1, 0, 0)); continue
            z1 = float(self.ground(L[:1], L[1:2])[0]) + .0022; w = float(ease(25.0, 26.6, t)); p = p * (1 - w) + np.array([L[0], L[1], z1]) * w; s = size[0] * (1 - k) + DS * k; self.put("pip", "stone", xform(R, p, s * .98)); u = float(self._us0)
            if k < 1: self.r.material("flesh", "fruit", base=np.array((.30, .105, .030)) * (1 - .55 * k), base2=np.array((.155, .045, .016)) * (1 - .5 * k), rough=.27 + .45 * k, u=(.00060 + .0006 * k * (1 - k), 8.5, .30 * (1 - k), .38)); self.moved("flesh", "flesh", PM.wither(k), M=xform(R, p, s), user=(0 * .137, u, 0, 0))
        hit = self.touch(); a = float(fall(t)) - hit
        if 0 < a < 1.15 and t < 25.2:
            P, V = (lerp_frames(q, a, 120).astype(float) for q in self.puff); c = self.fallen_at(hit); P = P + [c[0], c[1], 0]; P[:, 2] += self.ground(P[:, 0], P[:, 1]); ok = np.linalg.norm(P - self.eye, axis=1) > .05; z = self.puffs * float(1 - ease(24.4, 25.2, t))
            for j, w in enumerate(("g0", "g1", "g2")): m = ok & (np.arange(len(P)) % 3 == j); self.specks(P[m], V[m] * (fall(t + .01) - fall(t - .01)) / .02, z[m], w)
    @property
    def _us0(self): return .35 * np.sin(self._pick[0] * 2.3)
    @classmethod
    def touch(cls): X = cls.drop()["X"][:, 0]; v = np.diff(X[:, 2]) * 120; return (int(np.argmax(np.diff(v) > .8)) + 1) / 120        # the instant the fall stops
    @classmethod
    def fallen_at(cls, s): return cls.drop()["X"][int(round(s * 120)), 0]
