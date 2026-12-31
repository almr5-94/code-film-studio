"""THE PEARL - one unbroken camera move through a Gulf pearl dive.

A glass-shelled alga is taken by a copepod, the copepod by a sardine, the shoal is struck by a kingfish; the
kingfish cruises over a pearl bank where a diver drops on his stone, picks one oyster and is hauled up beside
the dhow; on deck the shell is opened, and the camera falls into the pearl, which becomes the alga again.

World: metres, sea surface at z = 0, sea floor near z = -9.  Everything is drawn relative to DEEP so that
things a hundredth of a millimetre wide keep full precision.
"""
import inspect
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.measure import marching_cubes
from film.core import *
from film.timeline import *
from sims.ocean import Sea, Caustics, sea_mesh
from sims.flow import Drift
from sims.spring import trail
from sims.shoal import Shoal, frames
from sims.swim import Fish
from sims.rope import Rope, solve
from sims.fluid import Splash
from sims.ik import rot, aim
from models import plankton as PK, dhow as DH, oyster as OY, reef as RF
from models.human import Person, Hand, J
FPS, LENGTH = 24, 47.5
TITLE, TAGLINE = "The Pearl", "One unbroken shot, computed from nothing but code"
CHAPTERS = [  # start, technique, file, function shown in the vertical cut
    (0.0, "Flow field simulation", "sims/flow.py", "drift"), (5.4, "Secondary motion", "sims/spring.py", "chain_step"), (10.9, "Flocking simulation", "sims/shoal.py", "step"),
    (16.2, "Rigging & skinning", "sims/swim.py", "bend"), (20.6, "Procedural animation", "sims/swim.py", "spine"), (24.6, "Caustics & god rays", "sims/ocean.py", "_land"),
    (27.6, "Position-based dynamics", "sims/rope.py", "solve"), (30.0, "Inverse kinematics", "sims/ik.py", "two_bone"), (34.6, "Fluid simulation", "sims/fluid.py", "_press"),
    (38.2, "Character animation", "models/human.py", "skin_move"), (42.2, "Procedural modeling", "models/oyster.py", "valve")]
NOTES = ["A swirling current that never squeezes the water carries every drifting shell.", "Feelers are chains of springs. The body darts and they trail behind it.", "Each sardine watches only its neighbours. Fear passes from fish to fish.",
    "One spine drives the whole skin, down to the hinge of the jaw.", "No key poses. A wave runs down the body and its pace follows the speed.", "Sunlight is traced through the moving surface and lands on the sand.",
    "Rope and net are points that must keep their distance from each other.", "The hand is given a target. Shoulder and elbow work out the rest.", "Particles carry the water, a grid stops it from being squeezed.",
    "Hauling hand over hand, solved from the grip and the feet.", "Growth rings, frilled edge and pearl come from a few curves."]
LABELS = [(1.4, 4.6, "Diatom", "Arachnoidiscus"), (6.4, 9.8, "Copepod", "Calanus"), (12.6, 15.0, "Sardine", "Sardinella"), (18.0, 21.5, "Kingfish", "Scomberomorus commerson"), (25.6, 28.2, "Pearl diver", "ghawwas"), (39.4, 41.8, "Pearling dhow", "Kuwait"), (44.6, 46.6, "Pearl oyster", "Pinctada radiata")]

DEEP = np.array([0, 0, -4.5]); U = 1e-4; COPE = 1.3e-3                     # one microscopic unit; copepod length
SPOT = np.array([20.0, -.5]); BOAT = np.array([SPOT[0] - 1.02, SPOT[1] + 4.2, 0.0]); OAR = np.array([SPOT[0], SPOT[1], 1.16])
floor_z = lambda x, y: -9.0 + RF.ground(x, y)
FZ = float(floor_z(*SPOT)); SHELL = np.array([SPOT[0] + .98, SPOT[1] - .62, 0.0]); SHELL[2] = floor_z(SHELL[0], SHELL[1]) + .025; REST = rot([0, 0, 1], .5) @ rot([1, 0, 0], .15)

# ---- paths -------------------------------------------------------------------------------------------------
JUMPS = (7.25, 8.75)
def cope_pos(t):   # in units of U, relative to DEEP; darts forward at each jump
    x = -4.6 + 5.0 * (t - 5.7) + sum(17.0 * (1 - np.exp(-max(t - j, 0) / .085)) for j in JUMPS); return np.array([x, 1.2 * np.sin(t * .9) - .8, 2.3 + 1.6 * np.sin(t * .7 - 3.6) + sum(3.0 * (1 - np.exp(-max(t - j, 0) / .1)) for j in JUMPS)])
def cope_frame(t):
    a = -.10 + .10 * np.sin(t * 1.1) - sum(.42 * pulse(j - .06, j + .03, j + .10, j + .9, t) for j in JUMPS); return rot([0, 0, 1], .12 * np.sin(t * .8)) @ rot([0, 1, 0], a) @ rot([1, 0, 0], .18 * np.sin(t * .6 + 1))
cope_world = lambda t: DEEP + cope_pos(t) * U
EATEN = 11.2
_e = cope_world(EATEN)
sardine_hero = route((9.6, _e + [-.62, -.05, -.05]), (10.6, _e + [-.215, -.012, -.012]), (EATEN, _e + [.010, .0, .0]), (11.8, _e + [.19, .05, .015]), (12.6, _e + [.50, .32, .05]), (13.6, _e + [.95, 1.1, .1]), (14.8, _e + [1.2, 2.1, .1]))
SH_C = np.array([.4, 1.75, -4.45])
hunter = route((10.0, (-20, 6.5, -6.4)), (12.6, (-10, 4.6, -5.6)), (14.1, (-4.6, 3.0, -4.95)), (15.05, (.0, 1.75, -4.45)), (15.75, (3.0, 1.0, -4.15)), (16.8, (5.6, 1.35, -4.05)), (18.4, (8.0, 3.0, -4.35)), (20.0, (10.3, 4.4, -5.0)), (22.0, (13.4, 4.3, -6.0)), (24.0, (16.6, 3.2, -6.7)), (26.0, (20.2, 2.4, -7.0)), (28.0, (24.6, 3.0, -6.7)), (31.0, (32., 6., -6.0)))
PACK = [((-1.5, 1.2, .35), .4), ((-2.4, -.9, -.45), 1.3), ((-3.4, .8, -.1), 2.1), ((-3.9, 2.4, .7), .9), ((-5.2, -.2, .5), 1.7)]
jaw = keys((14.5, .06), (14.85, .75), (15.2, .10), (15.6, .06), (17.0, .05), (17.45, .62), (17.9, .08), (19.0, .05), (19.35, .24), (19.8, .04), (30, .04))

# ---- the diver ---------------------------------------------------------------------------------------------
YAW = -.62
hips_z = keys((21.0, -1.2), (26.6, FZ + 1.00), (27.3, FZ + .98), (28.6, FZ + .50), (30.0, FZ + .43), (32.2, FZ + .42), (33.0, FZ + 1.05), (33.6, -7.1), (35.35, -1.45), (35.75, -.36), (36.05, -.28), (36.6, -.50), (37.3, -.40), (38.2, -.47), (39.2, -.41), (48, -.43))
lean = keys((26.9, .04), (28.6, 1.22), (32.2, 1.26), (33.1, .10), (48, .06)); reach = lambda t: float(ease(28.5, 30.3, t) * (1 - ease(32.0, 32.7, t))); go = lambda t: float(ease(27.0, 28.8, t) * (1 - ease(32.1, 33.2, t)))
def diver_pose(P, t):
    g = go(t); away = np.array([np.cos(YAW), np.sin(YAW), 0]); hips = np.array([SPOT[0], SPOT[1], hips_z(t)]) - away * .29 + away * (.75 * g); hips += [.02 * np.sin(t * 1.3), .02 * np.sin(t * 1.7), .015 * np.sin(t * 2.1) * g]
    R = rot([0, 0, 1], YAW) @ rot([0, 1, 0], float(lean(t))) @ rot([1, 0, 0], .05 * np.sin(t * 1.1)); ride = 1 - ease(26.6, 27.6, t); up = ease(32.4, 33.2, t); rope = np.array([SPOT[0], SPOT[1], 0])
    kick = np.sin(t * 5.2) * (.16 * g + .13 * up * (1 - ease(35.4, 36.2, t)) + .10 * ease(36.0, 37.0, t)); on = lambda dz: np.array([rope[0], rope[1], hips[2] + dz]); off = lambda *o: hips + R @ np.array(o)
    feet = []
    for sg in (1, -1): feet.append(ride * np.array([rope[0], rope[1], hips[2] - .80]) + ride * (R @ np.array([-.02, .075 * sg, 0])) + (1 - ride) * off(-.10 - .10 * g + kick * sg, .11 * sg, -.76 + .10 * g))
    calm = np.array([.02 * np.sin(t * 2.3), .02 * np.sin(t * 1.9), 0]); right_free = off(.40, -.24, .10) + calm; r = reach(t); rt = right_free * (1 - r) + (SHELL + [-.105, .085, .105]) * r; grab = ease(31.55, 32.4, t); rt = rt * (1 - grab) + off(.30, .06, .30) * grab
    right = (on(.53) - away * .045) * ride + (1 - ride) * ((1 - up) * rt + up * on(.86 + .08 * np.sin(t * 2.2) - .42 * ease(35.9, 36.7, t))); left_net = off(.30 - .24 * g, .20 + .16 * g, .14 - .02 * g) + calm; left = left_net * (1 - up) + up * off(.16, .34, -.04)
    fR = [None, None] if g > .02 or up > .02 else [rot([0, 0, 1], YAW) @ rot([0, 1, 0], .25)] * 2; look_at = hips + away * 3 + [0, 0, -.6 - 1.2 * ride]; look_at = look_at * (1 - g) + (SHELL + [0, 0, .02]) * g; look_at = look_at * (1 - up) + (hips + away * 2.2 + [0, 0, 3.2 - 2.9 * ease(35.6, 36.6, t)]) * up
    P.solve(hips, R, bend=(.10 + .28 * g, 0, -.25 * r), look=look_at, hands=(left, right), feet=feet, elbow=((-.6, .8, -.7), (-.4, -1.0, -.5)), foot_R=fR); return P
stone_z = lambda t: max(float(hips_z(t)) - .93, FZ + .10) if t < 27.0 else FZ + .10
def net_top(P): T, F_ = P.wrists["L"]; return T + F_ @ np.array([0, .10, 0])

# ---- baked simulations -------------------------------------------------------------------------------------
def bake_drift():
    d = Drift(620, np.array([44., 34, 20]), 13., 1.5, .8, seed=5); d.X += [26, 0, 0]; d.bake(12, FPS, lambda t: cope_pos(t), rad=4.0); return dict(P=d.P, Q=d.Q, R=d.R)
def bake_feelers(n):
    k = COPE / U; o = [trail(lambda t: cope_pos(t) / k, cope_frame, PK.Copepod.antenna(s, n), 12, FPS * 2, stiff=520., drag=17., sub=20) for s in (1, -1)]; return dict(P=np.stack(o, 1))
def bake_shoal(n, c, way):
    s = Shoal(n, c, (1.75, 1.75, 1.15), seed=4); s.bake(9.5, FPS * 2, lambda t: hunter(t + 9.5), floor=-8.0, roof=-.7); return dict(P=s.o[0], V=s.o[1], ph=s.o[2])
def bake_ropes(way):
    T0 = 21.0; top = OAR; a = Rope(top, (SPOT[0], SPOT[1], stone_z(T0)), 90, 1.0, 40.0, sea=0.0); d0 = np.linalg.norm(a.X[0] - a.X[-1]); len_ = lambda t: (top[2] - stone_z(t)) * (.996 + .040 * ease(26.6, 27.6, t)) / d0 - .62 * ease(32.2, 34.5, t) * 0
    cur = lambda t: (.10 * np.sin(t * .7), .06 * np.sin(t * .9 + 1), 0); sway = lambda t: np.array([SPOT[0] + .16 * ease(26.7, 27.8, t), SPOT[1] - .05 * ease(26.7, 27.8, t), stone_z(t + T0) if t < 40 else 0]); a.bake(27, FPS * 2, {0: lambda t: top, -1: lambda t: np.array([SPOT[0], SPOT[1], stone_z(t + T0)])}, stretch=lambda t: len_(t + T0), wind=lambda t: cur(t + T0)); return dict(A=a.P)
def bake_net(way):
    P = Person(("shorts",)); m, k = 18, 9; ring = lambda t: (lambda c: np.stack([c + [.150 * np.cos(q), .150 * np.sin(q), -.02] for q in np.linspace(0, 2 * np.pi, m, endpoint=False)]))(net_top(diver_pose(P, t))); T0 = 21.0; R0 = ring(T0); c = R0.mean(0); X = np.concatenate([(R0 - c) * (np.cos(np.pi / 2 * (i / (k - 1)) ** 1.6) * .98 + .02) + c - [0, 0, .40 * i / (k - 1)] for i in range(k)]); pr = []
    for i in range(k):
        for j in range(m):
            if i < k - 1: pr += [(i*m + j, (i+1)*m + j), (i*m + j, (i+1)*m + (j+1) % m)]
            if i: pr.append((i*m + j, i*m + (j+1) % m))
    pr = np.array(pr); L = np.linalg.norm(X[pr[:, 0]] - X[pr[:, 1]], axis=1) * 1.06 + 1e-4; V = np.zeros_like(X); W = np.ones(len(X)); W[-m*2:] = .25; g = np.full(len(X), -2.4); dr = np.full(len(X), 4.5); comp = np.full(len(pr), -1e-7); comp[:] = 1e-6; pin = np.arange(m); out = []; sub = 8; f = FPS * 2
    for fr in range(int(27 * f) + 2):
        out.append(X.copy()); a, b = ring(T0 + fr / f), ring(T0 + (fr + 1) / f); wet = X[:, 2] < 0; g = np.where(wet, -2.4, -9.8); dr = np.where(wet, 4.5, .8)
        for s in range(sub): solve(X, V, W, pr, L, comp, 1 / f / sub, g, dr, np.zeros(3), pin, a + (b - a) * (s + 1) / sub, 14)
    return dict(P=np.stack(out).astype(np.float32), pairs=pr)
SPL0, SPLT = 35.0, 4.2; TANK = np.array([2.6, 2.6, 2.4]); TD = 1.0
def bake_splash(way, dx):
    P = Person(("shorts",)); org = np.array([SPOT[0] - 1.35, SPOT[1] - 1.2, -TD]); rad = dict(pelvis=.13, spine=.13, chest=.15, neck=.07, head=.10)
    from models.human import BONES
    def caps(t):
        o = []
        for q in (t, t + .004): diver_pose(P, q + SPL0); o.append(np.concatenate([np.r_[P.P[n], P.P[n] + P.X[n] @ (J[b] - J[a])][None] for n, a, b in BONES]))
        return np.c_[o[0] - np.r_[org, org], [rad.get(n[0], .055) for n in BONES], ((o[1] - o[0]).reshape(-1, 2, 3).mean(1)) / .004 * 1.35]
    s = Splash(TANK, TD, dx, seed=1).run(SPLT, FPS, caps, log=True); n = [len(f[0]) for f in s.frames]; return dict(X=np.concatenate([f[0] for f in s.frames]), V=np.concatenate([f[1] for f in s.frames]), n=np.array(n), H=np.stack([f[2] for f in s.frames]), org=org)


class Film:
    def __init__(self, r, quick=False):
        self.r = r; self.quick = quick; way = [hips_z(np.arange(21, 48, .25)).tolist(), lean(np.arange(21, 48, .25)).tolist(), YAW, SPOT.tolist(), inspect.getsource(diver_pose) + inspect.getsource(net_top), SHELL.tolist()]
        self.sea = Sea(512, 40., wind=4.0, seed=3); self.caus = Caustics(tile=8.0, amp=.34); self.materials()
        # microscopic world
        for k in PK.BUILD: w, f = PK.plankton(k); r.mesh(f"pk-{k}-w", w, fast=False); r.mesh(f"pk-{k}-f", f, fast=False)
        self.drift = Drift.__new__(Drift); B = self.bakes(way, quick); d = B["drift"]; self.drift.fps = FPS; self.drift.P, self.drift.Q, self.drift.R = d["P"], d["Q"], d["R"]
        self.cope = PK.Copepod(); r.mesh("cope-w", self.cope.wall, fast=False); r.mesh("cope-f", self.cope.fill, fast=False); r.mesh("cope-e", PK.blob((.445, 0, .055), (.020, .026, .018), 1, .1)); self.feel = B["feelers"]["P"]
        rest = np.stack([PK.Copepod.antenna(s) for s in (1, -1)]); r.mesh("bg-ant", self.cope.feelers(rest), fast=False); r.mesh("bg-limb", self.cope.limbs(1.2), fast=False); g = np.random.default_rng(12); self.bgc = [(np.array([g.uniform(-20, 110), s * g.uniform(38, 150), g.uniform(-60, 60)]), rot(g.normal(size=3), g.uniform(-.9, .9)) @ rot([0, 0, 1], g.uniform(0, 6.28)), g.uniform(.6, 1.1)) for i in range(26) for s in [1 if i % 3 else -1]]
        # fish
        self.sard = Fish("sardine", 1.0, .0062); self.NP = 20
        for i in range(self.NP): v, n = self.sard.still(i / self.NP * 2 * np.pi, 1.1); m = self.sard.mesh(); r.mesh(f"sard{i}", Mesh(v, m.f, m.rest, n=n), fast=False)
        self.hero = Fish("sardine", .155, .0036); r.mesh("hero", self.hero.mesh()); s = B["shoal"]; self.shoal = s; g = np.random.default_rng(3); self.ssize = g.uniform(.125, .165, s["P"].shape[1])
        self.king = Fish("kingfish", 1.25, .0024); r.mesh("king", self.king.mesh()); self.kp = Fish("kingfish", 1.2, .0045)
        for i in range(len(PACK)): r.mesh(f"kp{i}", self.kp.mesh())
        # sea floor
        r.mesh("floor", RF.floor(38., 1500 if not quick else 700, SPOT), fast=False)
        for i in range(4): r.mesh(f"rock{i}", RF.rock(i), fast=False); r.mesh(f"stag{i}", RF.staghorn(i, 6), fast=False); r.mesh(f"grass{i}", RF.grass(i), fast=False)
        for i in range(2): r.mesh(f"table{i}", RF.table_coral(i), fast=False)
        lo, li = OY.valve(-1, 1); up, ui = OY.valve(1, 2)
        for n, m in dict(lo=lo, li=li, up=up, ui=ui, meat=OY.meat(), pearl=OY.pearl()).items(): r.mesh(f"oy-{n}", m, fast=False)
        self.plant(); ball = OY.pearl(1.0, 12); r.mesh("ball", ball, fast=False); r.mesh("bead", OY.pearl(1.0, 8), fast=False); r.mesh("stone", Mesh.join([PK.blob((0, 0, 0), (.115, .10, .13), 4, .12, 26)]), fast=False)
        # people and boat
        for k, m in DH.dhow().items(): r.mesh(f"dhow-{k}", m, fast=False)
        self.diver = Person(("shorts",)); self.crew = Person(("shirt", "wrap", "cloth")); self.hand = Hand(); self.known = set()
        self.rope = B["ropes"]["A"]; n = B["net"]; self.net, self.netp = n["P"], n["pairs"]; self.spl = B["splash"]; self.splo = np.r_[0, np.cumsum(self.spl["n"])]
        self.cam = self.camera(); g = np.random.default_rng(9); self.specks = g.uniform(0, 1, (2600, 3)); self.speck_s = g.uniform(.0004, .0014, 2600) * np.where(g.uniform(size=2600) < .04, 2.0, 1)

    @staticmethod
    def bakes(way, quick=False):
        j = dict(drift=(bake_drift,), feelers=(bake_feelers, 24), shoal=(bake_shoal, 1500, SH_C, hunter(np.arange(10, 20, .25))), ropes=(bake_ropes, way), net=(bake_net, way), splash=(bake_splash, way, .06 if quick else .036))
        missing = {k: v for k, v in j.items() if not baked(k, *v)}
        if missing: bake_all(missing)
        return {k: bake(k, *v) for k, v in j.items()}

    def materials(self):
        m = self.r.material
        m("wall", "plankton", base=(.50, .70, 1.), base2=(.9, .9, 1), rough=.10, spec=2, u=(1.9, 3, .07, 1.0)); m("net", "plankton", base=(.55, .72, 1.), base2=(.9, .9, 1), rough=.12, spec=2.5, u=(1.5, 3, .26, .62)); m("gold", "plankton", base=(1., .52, .10), base2=(1., .47, .07), rough=.28, u=(1.2, 5, .62, 1.1)); m("green", "plankton", base=(.35, .8, .18), base2=(.42, .74, .12), rough=.3, u=(1.2, 5, .6, 1.0))
        m("oil", "plankton", base=(1., .55, .12), base2=(1., .50, .08), rough=.2, u=(1.4, 7, .5, 1.1)); m("limb", "plankton", base=(1., .55, .42), base2=(1, .5, .3), rough=.2, u=(1.3, 4, .22, .7)); m("red", "plankton", base=(1, .06, .03), base2=(1, .06, .02), u=(1, 4, .85, 2.0))
        m("sard", "fish", base=(.80, .85, .88), base2=(.03, .095, .14), rough=.20, metal=.85, u=(1.0, 74, 19, 420, 0, 0, .0205)); m("king", "fish", base=(.76, .81, .84), base2=(.035, .08, .105), rough=.23, metal=.80, u=(.55, 190, 44, 700, .8, 150, .0125))
        m("sea", "sea"); m("sand", "sand", base=(.56, .49, .37), base2=(.40, .35, .26), rough=.95); m("rock", "rock", base=(.33, .28, .22), base2=(.15, .17, .12), rough=.9, u=(.45,)); m("coral", "plain", base=(.62, .36, .20), rough=.75); m("coral2", "plain", base=(.50, .24, .38), rough=.75); m("coral3", "plain", base=(.60, .52, .26), rough=.75); m("weed", "weed", base=(.12, .24, .06), base2=(.24, .30, .09), rough=.5)
        m("shell", "shell", base=(.30, .25, .17), base2=(.13, .12, .08), rough=.62, u=(1, 150)); m("nacre", "nacre", base=(.82, .79, .77), rough=.20, spec=1.8, u=(.00022, 120, .5, .5, .62)); m("pearl", "nacre", base=(.93, .89, .85), rough=.12, spec=2.2, u=(0, 2.4, .6, .25, .30)); m("meat", "skin", base=(.62, .50, .37), base2=(.36, .28, .20), rough=.17, spec=1.6)
        m("skin", "skin", base=(.40, .23, .14), base2=(.30, .16, .09), rough=.44); m("wetskin", "skin", base=(.36, .20, .12), base2=(.27, .14, .08), rough=.36, spec=1.0); m("shorts", "cloth", base=(.045, .05, .065), rough=.7, u=(0, 1, 1)); m("shirt", "cloth", base=(.74, .71, .64), rough=.95, u=(0, 1, 1)); m("wrap", "cloth", base=(.60, .56, .48), base2=(.32, .10, .08), rough=.95, u=(0, 1, 1, 13)); m("wrap2", "cloth", base=(.22, .28, .36), base2=(.55, .52, .46), rough=.95, u=(0, 1, 1, 11)); m("cloth", "cloth", base=(.78, .75, .70), base2=(.55, .12, .10), rough=.95, u=(0, 1, 1, 40)); m("cloth2", "cloth", base=(.70, .62, .46), rough=.95, u=(0, 1, 1))
        m("hull", "hull", base=(.34, .20, .105), base2=(.20, .11, .055), rough=.55, u=(.20, 3.4, .05)); m("inner", "hull", base=(.40, .25, .14), base2=(.26, .15, .08), rough=.7, u=(.20, 3.4, -9.)); m("wood", "wood", base=(.46, .31, .18), base2=(.28, .17, .09), rough=.6); m("trim", "wood", base=(.62, .55, .42), base2=(.44, .36, .25), rough=.5); m("rope", "rope", base=(.60, .50, .34), base2=(.30, .23, .14), rough=.9, u=(.0014, 170)); m("sail", "cloth", base=(.76, .70, .58), rough=.9, u=(0, 1, 1)); m("jar", "plain", base=(.50, .26, .15), rough=.7); m("stone", "rock", base=(.36, .33, .29), base2=(.22, .21, .18), rough=.85, u=(.04,))
        m("snow", "snow", base=(.80, .84, .82), rough=.9, u=(.55,)); m("bubble", "glass", base=(1, 1, 1), trans=1, ior=1.0); m("water", "glass", base=(.97, .99, 1), trans=1, ior=1.333); m("spray", "foam", base=(.90, .93, .94), rough=.35, spec=1.3); m("blade", "plain", base=(.55, .55, .56), metal=1, rough=.25)

    def plant(self):
        g = np.random.default_rng(21); I = []; heads = [(SPOT[0] + a, SPOT[1] + b, s) for a, b, s in ((2.6, 1.9, 1.5), (-2.4, 1.5, 1.4), (3.2, -1.9, 1.0), (-1.9, -2.3, .8), (.6, 3.6, 1.7), (-5.2, 3.2, 1.9), (5.8, 2.6, 1.9), (6.8, -2.9, 1.3), (-6.0, -1.6, 1.4), (1.9, 6.6, 2.1), (-3.0, 6.8, 1.9), (9.5, 5.5, 2.2), (-9.5, 5.0, 2.1), (-11, .4, 1.8))]
        put = lambda n, m, x, y, s, dz=0.0, tilt=.15: I.append((n, m, xform(rot([0, 0, 1], g.uniform(0, 6.28)) @ rot(g.normal(size=3), tilt * g.normal()), (x, y, floor_z(x, y) + dz), s)))
        for X, Y, s in heads:
            for i in range(5): put(f"rock{g.integers(4)}", "rock", X + g.normal() * s * .35, Y + g.normal() * s * .35, s * g.uniform(.35, .75), .10 * s)
            for i in range(9): put(f"stag{g.integers(4)}", ("coral", "coral2", "coral3")[g.integers(3)], X + g.normal() * s * .55, Y + g.normal() * s * .55, s * g.uniform(.55, 1.05), .22 * s * g.uniform(.2, 1))
            for i in range(2): put(f"table{g.integers(2)}", ("coral3", "coral2")[g.integers(2)], X + g.normal() * s * .6, Y + g.normal() * s * .6, s * g.uniform(.6, 1.0), .12 * s)
            for i in range(9): put(f"grass{g.integers(4)}", "weed", X + g.normal() * s, Y + g.normal() * s, g.uniform(.6, 1.2))
        far = lambda q, k: all(np.hypot(q[0] - c[0], q[1] - c[1]) > k for c in (SPOT, SHELL[:2]))
        for i in range(520):
            q = SPOT + g.normal(size=2) * [7.0, 6.0]
            if not far(q, .55): continue
            if i % 4 == 0: put(f"grass{g.integers(4)}", "weed", *q, g.uniform(.5, 1.1))
            elif i % 4 == 1: put(f"rock{g.integers(4)}", "rock", *q, g.uniform(.05, .22), .01)
            elif i % 11 == 2: put(f"stag{g.integers(4)}", ("coral", "coral3")[g.integers(2)], *q, g.uniform(.4, .8))
        self.oysters = []
        for i in range(120):
            q = SHELL[:2] + g.normal(size=2) * [1.7, 1.4]
            if i < 6: q = SHELL[:2] + np.array([np.cos(i * 1.05 + .4), np.sin(i * 1.05 + .4)]) * g.uniform(.12, .30)
            elif np.hypot(*(q - SHELL[:2])) < .12: continue
            self.oysters.append(xform(rot([0, 0, 1], g.uniform(0, 6.28)) @ rot(g.normal(size=3), .5 * g.normal()), (q[0], q[1], floor_z(*q) + .018), g.uniform(.8, 1.35)))
        self.static = I

    def camera(self):
        at = lambda *p: (lambda t: np.array(p, float)); disc = lambda t: DEEP + self.disc(t) * U; cw = lambda t: DEEP + np.mean([cope_pos(t + s) for s in np.linspace(-.24, .24, 13)], 0) * U; shoal = lambda t: SH_C + [0, -.15, 0]
        head = lambda t: hunter(t) + (hunter(t - .09) - hunter(t)) * 1.0; body = lambda t: hunter(t - .22); dv = lambda t: np.array([SPOT[0] + .05, SPOT[1], float(hips_z(t)) + .15]); boat = lambda t: BOAT + [.6, -1.6, 1.35]; pearl = lambda t: self.oyster_at() @ np.array([.010, .007, -.0085, 1.0])
        return Camera((-.8, disc, -83, 79, .50 * U, 45), (0.0, disc, -80, 74, .62 * U, 45), (1.6, disc, -74, 64, 1.55 * U, 45), (3.6, disc, -62, 26, 5.6 * U, 44), (5.6, cw, -66, 10, 20 * U, 42), (7.2, cw, -84, 6, 21 * U, 42), (8.7, cw, -112, 16, 25 * U, 42), (10.1, cw, -96, 8, 36 * U, 42), (10.65, lambda t: cope_world(min(t, EATEN)), -90, 6, .034, 43), (EATEN, lambda t: cope_world(EATEN) + [-.030, 0, 0], -84, 4, .150, 44), (11.75, lambda t: sardine_hero(t - .06), -80, 2, .36, 46), (12.6, shoal, -72, -4, 2.35, 50), (13.9, shoal, -96, 2, 2.6, 52), (15.1, shoal, -78, -6, 2.9, 52), (16.1, head, -58, -5, 1.75, 48), (17.3, head, -28, 2, 1.02, 44), (18.8, head, -64, 7, .92, 42), (20.4, body, -100, 6, 1.9, 44),
            (22.4, body, -128, 14, 3.5, 48), (24.0, body, -106, 4, 4.1, 52), (25.8, dv, -90, -8, 3.6, 54), (26.9, dv, -76, -2, 2.9, 52), (28.4, at(SPOT[0] + .35, SPOT[1] - .1, FZ + .42), -86, 9, 2.25, 48), (30.2, at(SHELL[0] - .12, SHELL[1] + .10, SHELL[2] + .14), -122, 15, .95, 42), (31.7, at(SHELL[0] - .05, SHELL[1] + .04, SHELL[2] + .07), -116, 18, .66, 40), (33.0, dv, -100, 0, 2.3, 50), (34.6, dv, -92, -16, 2.7, 54), (35.5, at(SPOT[0], SPOT[1], -.05), -94, 1.0, 2.7, 52), (36.3, at(SPOT[0], SPOT[1], .30), -92, 7, 2.9, 50), (38.0, at(SPOT[0] - .1, SPOT[1] + .8, .75), -80, 10, 5.0, 46), (39.6, boat, -66, 9, 9.0, 46), (41.4, lambda t: BOAT + [-1.4, -.8, 1.25], -88, 16, 4.6, 44),
            (42.7, pearl, -104, 44, .46, 40), (44.3, pearl, -96, 42, .235, 36), (45.6, pearl, -92, 46, .085, 34), (46.7, pearl, -88, 56, .0215, 32), (47.5, pearl, -80, 74, .0068, 40))

    # ---- little helpers
    def disc(self, t): return np.array([.35 * np.sin(t * .5), .25 * np.sin(t * .4), .2 * np.sin(t * .6)]) + (cope_pos(t) - cope_pos(5.9)) * ease(5.5, 6.1, t)
    def put(self, n, m, M=None, **k): M = xform() if M is None else np.array(M, float); M[:, 3] -= DEEP; self.r.put(n, m, M, **k)
    def moved(self, name, mesh, v, n, mat):
        if name not in self.known: self.r.mesh(name, mesh()); self.known.add(name)
        self.r.mesh(name, v=v, n=n); self.put(name, mat)
    def person(self, P, tag, mats, curl=(.7, .7), skin_="skin", hands=True):
        P.meshes_ = getattr(P, "meshes_", None) or P.meshes()
        for k, (v, n) in P.pose().items():
            if k == "body" and "shirt" in mats:      # draw the body in a little wherever clothes cover it, so no knee or rib pokes through
                b = P.meshes_["body"].v; tuck = np.where((b[:, 2] < 1.0) & (b[:, 2] > .30), .034, 0) + np.where((b[:, 2] >= 1.0) & (b[:, 2] < 1.43) & (np.abs(b[:, 1]) < .36), .030, 0); v = v + n * tuck[:, None].astype(v.dtype)      # these normals point inward
            self.moved(f"{tag}-{k}", lambda k=k: P.meshes_[k], v, n, mats[k])
        for i, k in enumerate("LR"):
            if hands is not True and k not in hands: continue
            T, F_ = P.wrists[k]; sg = 1 if k == "L" else -1; H = F_ @ np.array([[0, 1, 0], [sg, 0, 0], [0, 0, 1.0]]).T; H = H if np.linalg.det(H) > 0 else H @ np.diag([1, -1, 1]); v, n = self.hand.pose(T, H, curl[i], side=-sg); self.moved(f"{tag}-hand{k}", lambda s=-sg: self.hand.mesh(s), v, n, skin_)
    def boat_m(self, t): return rot([1, 0, 0], .018 * np.sin(t * 1.1)) @ rot([0, 1, 0], .010 * np.sin(t * .8 + 1)), BOAT + [0, 0, .035 * np.sin(t * .9)]
    def oyster_at(self):
        s = self.seat(); f = np.array([np.cos(self.OYAW), np.sin(self.OYAW), 0]); y = f; x = np.cross(y, [0, 0, 1.0]); M = np.zeros((3, 4)); M[:, 0], M[:, 1], M[:, 2] = x, y, [0, 0, 1]; M[:, 3] = s + f * .37 + [0, 0, .36]; return M
    OYAW = -1.65
    def seat(self): return BOAT + np.array([-2.62, -.30, .86])

    # ---- one instant
    def compose(self, t):
        r = self.r; r.begin(); put = self.put
        if t < 11.6:
            tt = t; q = rot([0, 0, 1], .10 * tt) @ rot([1, 0, 0], .05 * np.sin(tt * .5)); M = xform(q, DEEP + self.disc(tt) * U, U * (1 - .98 * ease(5.85, 6.2, tt)))
            if t < 6.2: put("pk-disc-w", "net", M); put("pk-disc-f", "gold", M)
        if t < 11.3:
            X, Q = self.drift.at(max(t, 0)); kinds = ["needle", "chain", "lattice", "vase", "anchor", "disc", "needle"]; g = np.random.default_rng(0); S = g.uniform(.45, 1.25, len(X)); near = (np.linalg.norm(X - self.disc(t), axis=1) > 2.4) & (np.linalg.norm(X - (self.eye - DEEP) / U, axis=1) > .42 * self.gap / U)
            for j, k in enumerate(kinds):
                i = np.arange(len(X))[j::len(kinds)]; i = i[near[i]]; M = np.zeros((len(i), 3, 4)); M[:, :, :3] = Q[i] * (S[i] * U)[:, None, None]; M[:, :, 3] = X[i] * U; us = np.zeros((len(i), 4)); us[:, 0] = i * .137; sel = i % 3 == 0
                r.put_many(f"pk-{k}-w", "net" if k in ("lattice", "disc") else "wall", M, us)
                for w, mt in ((sel, "green"), (~sel, "gold")):
                    if w.any(): r.put_many(f"pk-{k}-f", mt, M[w], us[w])
        if t < EATEN + .01:
            beat = t * 21 ; tuck = sum(pulse(j - .02, j + .05, j + .16, j + .55, t) for j in JUMPS); r.mesh("cope-l", self.cope.limbs(beat, tuck)); M = xform(cope_frame(t), cope_world(t), COPE)
            for a, b in (("cope-w", "wall"), ("cope-f", "oil"), ("cope-l", "limb"), ("cope-e", "red")): put(a, b, M)
            r.mesh("cope-a", self.cope.feelers(lerp_frames(self.feel, t, FPS * 2))); put("cope-a", "limb", xform(t=DEEP, s=COPE))
            for i, (p, R, s) in enumerate(self.bgc):
                M = xform(R @ rot([0, 1, 0], .2 * np.sin(t * 2 + i)), DEEP + (p + R @ np.array([3.0 * t, 0, 0])) * U, COPE * s)
                for a, b in (("cope-w", "wall"), ("cope-f", "oil"), ("bg-limb", "limb"), ("bg-ant", "limb")): put(a, b, M)
        if 9.4 < t < 14.4:
            v, n = self.hero.pose(sardine_hero, t, t * 17, 1.1, jaw=.55 * pulse(10.75, 11.08, 11.17, 11.40, t), flare=.25 * pulse(11.0, 11.15, 11.25, 11.6, t)); r.mesh("hero", v=v, n=n); put("hero", "sard")
        if 9.5 < t < 19.0:
            s = self.shoal; P, V, ph = (lerp_frames(s[k], t - 9.5, FPS * 2) for k in ("P", "V", "ph")); P = P + np.array([0, 1, 0]) * 15 * (1 - ease(9.6, 11.9, t)); k = ((ph / (2 * np.pi)) % 1 * self.NP).astype(int) % self.NP; ok = np.linalg.norm(P - self.eye, axis=1) > .32; M = frames(P - DEEP, V, self.ssize); us = np.zeros((len(P), 4)); us[:, 0] = np.arange(len(P)) * .071
            for i in range(self.NP):
                w = ok & (k == i)
                if w.any(): r.put_many(f"sard{i}", "sard", M[w], us[w])
        if 11.5 < t < 31:
            sp = np.linalg.norm(hunter(t) - hunter(t - .05)) / .05; self.kph = getattr(self, "kph", None) or self._phase(); j = float(jaw(t)); v, n = self.king.pose(hunter, t, self.kph(t), .75 + .10 * min(sp, 5), jaw=j, flare=.25 * j); r.mesh("king", v=v, n=n); put("king", "king")
            for i, (o, d) in enumerate(PACK):
                o = np.array(o); f = lambda a, o=o, d=d: hunter(np.asarray(a) - .12 * d) + o + np.stack([0 * np.asarray(a), .25 * np.sin(np.asarray(a) * .5 + d * 3), .12 * np.sin(np.asarray(a) * .7 + d)], -1) - np.array([0, 0, 1]) * 0 + np.multiply.outer(1 - ease(15.5, 21, np.asarray(a)), np.array([-9., 3.0, -.8])); v, n = self.kp.pose(f, t, self.kph(t) * .97 + d * 2, .8); r.mesh(f"kp{i}", v=v, n=n); put(f"kp{i}", "king", user=(d, 0, 0, 0))
        if t < 43:
            put("floor", "sand", xform(t=(0, 0, -9.0)))
        if 17 < t < 43:
            for n, m, M in self.static: put(n, m, M)
            for M in self.oysters: put("oy-lo", "shell", M); put("oy-up", "shell", M)
            if t < 31.25: M = xform(REST, SHELL, 1.15); put("oy-lo", "shell", M); put("oy-up", "shell", M)
        if 21.0 < t:
            P = diver_pose(self.diver, t)
            if t < 41.5:
                grip = .72; rc = .45 - .30 * reach(t) + .42 * ease(31.05, 31.5, t); rc = grip if t < 26.9 or t > 33.0 else rc; self.person(P, "diver", dict(body="wetskin", shorts="shorts"), curl=(.74, rc), skin_="wetskin")
                if 31.25 <= t < 32.7:      # the shell tips up off the sand and into the fingers
                    T, F_ = P.wrists["R"]; k = float(ease(31.25, 31.85, t)); turn = Rotation.from_matrix(F_ @ REST.T).as_rotvec(); M = xform(Rotation.from_rotvec(turn * k).as_matrix() @ REST, SHELL * (1 - k) + (T + F_ @ np.array([.0, -.10, -.035])) * k, 1.15); put("oy-lo", "shell", M); put("oy-up", "shell", M)
                A = lerp_frames(self.rope, t - 21.0, FPS * 2).copy(); w = (np.exp(-((A[:, 2] - P.wrists["R"][0][2]) / .40) ** 2) * (1 - ease(26.4, 27.1, t) + ease(32.7, 33.3, t)))[:, None]; A[:, :2] += w * ((P.wrists["R"][0] + P.wrists["R"][1] @ np.array([0, -.060, -.02]))[:2] - A[:, :2]); r.mesh("rope", tubes([A], .0115)); put("rope", "rope"); put("stone", "stone", xform(t=(A[-1][0], A[-1][1], A[-1][2]))) if t < 40 else None
                N = lerp_frames(self.net, t - 21.0, FPS * 2); pr = self.netp; r.mesh("net", PK.struts(N[pr[:, 0]], N[pr[:, 1]], .0021, 4)); put("net", "rope"); r.mesh("ring", tubes([np.r_[N[:18], N[:2]]], .0062)); put("ring", "wood"); low = N[-54:].mean(0)
                for i in range(9): q = np.array([np.cos(i * 2.4) * .055, np.sin(i * 2.4) * .055, .02 + .018 * i]); M = xform(rot([1, .3 * i, .2], i * 1.3), low + q, 1.0); put("oy-lo", "shell", M); put("oy-up", "shell", M)
            if 24 < t < 37: self.bubbles(t, P)
        if t > 20.5: self.boat(t)
        if SPL0 - .2 < t < SPL0 + SPLT + .5: self.splash(t)
        if t < 35.8 and t > 9.0:
            box = 3.4; c = self.eye; self.specks_ = p = (self.specks * box + np.array([.03 * t, .02 * t, -.015 * t]) - c + box / 2) % box - box / 2 + c; k = (p[:, 2] < -.05) & (np.linalg.norm(p - c, axis=1) > .40); q = p[k]; e, R = self.ahead; M = streaks(q, (q - e) @ R + self.eye - q, self.speck_s[k] * min(1, max(0, (t - 9) / 2))); M[:, :, 3] -= DEEP; r.put_many("bead", "snow", M, mask=CLEAR)
        put("sea-now", "sea", mask=CLEAR)

    def _phase(self):
        T = np.arange(9, 32, .02); sp = np.linalg.norm(np.diff(hunter(T), axis=0), axis=1) / .02; ph = np.r_[0, np.cumsum((1.1 + sp * .62) * 2 * np.pi * .02)]; return lambda t: float(np.interp(t, T, ph))
    def bubbles(self, t, P):
        g = np.random.default_rng(6); M = []
        for i in range(150):
            b = 23.0 + i * .085 + (i % 7) * .012 + 1.2 * np.floor(i / 14) * .25; a = t - b
            if a < 0 or a > 9: continue
            if i % 14 == 0 or not hasattr(self, "_m"): self._m = {}
            src = np.array([SPOT[0], SPOT[1], float(hips_z(b)) + .62]) + [np.cos(YAW) * (.05 + .75 * go(b)), np.sin(YAW) * (.05 + .75 * go(b)), -.45 * go(b)]; s = g.uniform(.004, .017) ; z = src[2] + .42 * a + .02 * np.sin(a * 9 + i)
            if z > -.03: continue
            M.append(xform(np.diag([1, 1, .72]), np.array([src[0] + .05 * np.sin(a * 5 + i) + .10 * np.sin(i) * a * .25, src[1] + .05 * np.cos(a * 4 + i * 2) + .08 * np.cos(i * 3) * a * .25, z]) - DEEP, s * (1 + .06 * a)))
        if M: self.r.put_many("ball", "bubble", np.array(M), mask=CLEAR)

    def boat(self, t):
        R, T = self.boat_m(t); M = xform(R, T); w = lambda *p: R @ np.array(p, float) + T
        for k in ("hull", "inner", "wood", "trim", "rope", "sail", "jar"): self.put(f"dhow-{k}", k, M, mask=CLEAR if t < 35.4 else SOLID)      # no boat shadow on the reef
        if t < 34.5: return
        lines = []; deck = DH.DECK + .005
        for i, (x, oar, ph, mt) in enumerate(((1.02, 1.02, 0.0, ("wrap", "cloth")), (-.55, -.60, 1.9, ("wrap2", "cloth2")), (2.45, 2.42, 3.4, ("wrap2", "cloth")))):      # hauling hand over hand
            a = t * 3.3 + ph; sway = .5 + .5 * np.sin(a); Ry = rot([0, 0, 1], -np.pi / 2 + .12 * np.sin(ph)); hips = w(x, -.92 + .16 * sway, deck + .86 - .07 * sway); body = R @ Ry @ rot([0, 1, 0], .16 - .34 * sway); tip = w(oar + .06, -2.6, 1.27)
            feet = [w(x + .17, -1.10, deck + .085), w(x - .16, -.60, deck + .085)]; h = []
            for s in (0, 1): k = ((a / (2 * np.pi) + .5 * s) % 1.0); out = np.where(k < .5, k * 2, 2 - k * 2); lift = .16 * np.sin(np.pi * k * 2) * (k < .5); near, far_ = w(x, -1.02 + .10 * sway, deck + 1.02), w(x + (oar - x) * .4, -1.50, deck + 1.16); h.append(near + (far_ - near) * ease(0, 1, out) + [0, 0, lift])
            self.crew.solve(hips, body, bend=(.20 - .22 * sway, 0, .12 * np.sin(a)), look=w(oar, -4.2, .1), hands=(h[0] + R @ [.05, 0, 0], h[1] - R @ [.05, 0, 0]), feet=feet, elbow=((-.5, .9, -.5), (-.5, -.9, -.5)), knee=((1, .35, 0), (1, -.35, 0)), foot_R=[R @ Ry] * 2)
            self.person(self.crew, f"crew{i}", dict(body="skin", shirt="shirt", wrap=mt[0], cloth=mt[1]), curl=(.80, .80)); c = (h[0] + h[1]) / 2 - [0, 0, .015]; tail = w(x + .22, -.62, deck + .03); lines.append(np.array([tail + (c - tail) * u + [0, 0, -.16 * 4 * u * (1 - u)] for u in np.linspace(0, 1, 14)])); lines.append(np.array([c + (tip - c) * u for u in np.linspace(0, 1, 8)])); out = w(oar + .10, -4.2, 1.155); lines.append(np.array([tip, tip * .5 + out * .5 - [0, 0, .01], out]))
            if i: lines.append(np.array([out + (np.array([out[0] + .1, out[1] - .05, -2.5]) - out) * u for u in np.linspace(0, 1, 8)]))
        self.r.mesh("haul", tubes(lines, .0115)); self.put("haul", "rope")
        # the man who opens the oyster
        s = self.seat(); Ry = rot([0, 0, 1], self.OYAW); hips = s + [0, 0, .10]; f = Ry[:, 0]; l = Ry[:, 1]; O = self.oyster_at(); lh = O @ np.array([-.072, -.052, -.040, 1]); op = float(ease(43.2, 44.9, t)); gone = float(ease(44.7, 45.5, t)); ang = .02 + 1.80 * op
        hinge = lambda p: O[:, :3] @ (np.array([0, -.023, .0005]) + rot([1, 0, 0], ang) @ (np.asarray(p, float) + [0, .023, 0])) + O[:, 3]; rim = hinge((.018, .040, .004)); elb = s + f * .10 - l * .34 + [0, 0, .30]; rw = rim + unit(elb - rim) * (.155 + .20 * gone) + np.array([0, 0, .012 - .06 * gone])
        feet = [w(-2.62, -1.0, deck + .085) + l * .19, w(-2.62, -.98, deck + .085) - l * .19]; self.crew.solve(hips, Ry, bend=(.34, 0, .0), look=O[:, 3], hands=(lh, rw), feet=feet, elbow=((-.3, 1.0, -.6), (-.3, -1.0, -.6)), knee=((1, .35, .4), (1, -.35, .4)), foot_R=[Ry] * 2)
        self.person(self.crew, "opener", dict(body="skin", shirt="shirt", wrap="wrap", cloth="cloth2"), hands=()); HR = O[:, :3] @ rot([0, 0, 1], .55) @ rot([1, 0, 0], np.pi); v, n = self.hand.pose(lh, HR, (.42, .36, .30, .32, .42), side=-1, spread=.5); self.moved("op-L", lambda: self.hand.mesh(-1), v, n, "skin")
        d = unit(rim - rw); y = unit(np.cross([0, 0, 1.0], d)); Rr = np.stack([d, y, np.cross(d, y)], -1) @ rot([1, 0, 0], -.9); v, n = self.hand.pose(rw, Rr, (.55, .55, .62, .70, .80), side=1); self.moved("op-R", lambda: self.hand.mesh(1), v, n, "skin")
        if t > 40:
            for a, b in (("oy-lo", "shell"), ("oy-li", "nacre"), ("oy-meat", "meat")): self.put(a, b, O)
            M = np.zeros((3, 4)); M[:, :3] = O[:, :3] @ rot([1, 0, 0], ang); M[:, 3] = hinge((0, 0, 0)); self.put("oy-up", "shell", M); self.put("oy-ui", "nacre", M); M = O.copy(); M[:, 3] = O @ np.array([.010, .007, -.0085, 1.0]); self.put("oy-pearl", "pearl", M)

    def level(self, i):
        """the simulated surface at one frame: its resting level, read at the calm rim, and how far each column stands off it"""
        c = self.__dict__.setdefault("_level", {})
        if i not in c:
            a, b = self.splo[i], self.splo[i + 1]; X = self.spl["X"][a:b]; n = self.spl["H"].shape[1]; dx = TANK[0] / n; j = np.clip((X[:, :2] / dx).astype(int), 0, n - 1); k = j[:, 0] * n + j[:, 1]; o = np.lexsort((X[:, 2], k)); m = np.bincount(k, minlength=n * n); end = np.cumsum(m); top = np.full(n * n, TD - .10); f = m > 0; top[f] = X[o, 2][(end - m + (m * .90).astype(int))[f]]
            top = top.reshape(n, n); q = (np.arange(n) + .5) / n * 2 - 1; r = np.hypot(*np.meshgrid(q, q, indexing="ij")); base = float(np.median(top[(r > .70) & (r < .92)])); h = gaussian_filter(np.clip(top - base, -.25, .30), .10 / dx); c.clear() if len(c) > 6 else None; c[i] = base, np.clip(h, -.14, .16) * ease(0, .45, 1 - np.minimum(r, 1))
        return c[i]
    def swell(self, i): return self.level(i)[1] * (1 - ease(.85, 1.5, i / FPS))
    def ripples(self, xy, t):
        """rings that keep running outward after the splash, then the small ones of a man treading water"""
        d = np.hypot(xy[:, 0] - SPOT[0], xy[:, 1] - SPOT[1]); a = max(t - 35.55, 0); ring = .050 * ease(0, .3, a) * np.exp(-a / 1.6) * np.sin(7.5 * (d - 1.15 * a)) * np.exp(-((d - .95 * a) / (.35 + .30 * a)) ** 2); calm = .007 * ease(1.0, 2.5, a) * np.sin(15 * d - 7 * t) * np.exp(-d / .9) * np.clip(d / .25, 0, 1); return ring + calm
    def splash(self, t):
        r = self.r; f = np.clip((t - SPL0) * FPS, 0, len(self.spl["n"]) - 1.001); i = int(f); dt = (f - i) / FPS; a, b = self.splo[i], self.splo[i + 1]; X = self.spl["X"][a:b].astype(float) + self.spl["V"][a:b] * dt; V = self.spl["V"][a:b]; dx = TANK[0] / self.spl["H"].shape[1]; base, lift = self.level(i)
        over = X[:, 2] - base - np.maximum(map_coordinates(lift, (X[:, :2] / dx - .5).T, order=1, mode="nearest"), 0); mid = np.linalg.norm(X[:, :2] / TANK[:2] * 2 - 1, axis=1); k = (over > .060 + .10 * ease(.9, 1.5, t - SPL0) + 1.6 * ease(1.45, 1.95, t - SPL0) + .12 * ease(.35, .80, mid)) & (mid < .86); X = X[k]; V = V[k]; X[:, 2] -= base - TD
        if len(X) < 8 or t - SPL0 > 2.4 or t < 35.42: return
        h = dx * .62; lo = X.min(0) - 4 * h; n = np.ceil((X.max(0) - lo) / h).astype(int) + 5; j = ((X - lo) / h).astype(int); D = gaussian_filter(np.bincount(np.ravel_multi_index(j.T, n), minlength=int(np.prod(n))).reshape(n).astype(np.float32), .9); lv = .42; near = D[j[:, 0], j[:, 1], j[:, 2]]; k = near < lv * 1.3
        if D.max() > lv * 1.2: v, fc, _, _ = marching_cubes(D, lv); r.mesh("blob", Mesh(v * h + lo + h / 2 + self.spl["org"], fc[:, ::-1])); self.put("blob", "water", mask=CLEAR)
        if k.any():
            Q = X[k] + self.spl["org"]; g = np.random.default_rng(1); s = .0050 * np.exp(.5 * g.normal(size=len(Q))) * (dx / .036) ** .6; M = streaks(Q, V[k] * self.dt, s); M[:, :, 3] -= DEEP; w = np.arange(len(Q)) % 3 == 0; r.put_many("bead", "water", M[~w], mask=CLEAR) if (~w).any() else None; r.put_many("bead", "spray", M[w])

    # ---- one picture
    def shot(self, t, spp=96, blur=8, shutter=.5):
        blur *= 2 if any(a < t < b for a, b in ((7.15, 7.6), (8.65, 9.1), (10.0, 11.9), (14.8, 16.0), (24.2, 25.7), (32.6, 36.2), (40.0, 42.9))) else 1      # fast moments get twice the shutter steps
        r = self.r; self.eye, tgt, dist, fov = self.cam.at(t); L = self.lighting(t, dist); el = L.pop("el"); az = np.array([-.59, .807]); sun = np.r_[az * np.cos(np.radians(el)), np.sin(np.radians(el))]
        if getattr(self, "_ft", None) != t: self._ft = t; r.texture(1, self.sea.texture(t)); r.texture(0, self.caus.texture(t * .9, sun)) if t < 43 else None; self.make_sea(t)
        ex = L.pop("ex"); r.clear(); shutter = shutter * (1 - .0 * t)
        for k in range(blur):
            s = t + ((k + .5) / blur - .5) * shutter / FPS; self.dt = shutter / FPS / blur; e2, t2, _, _ = self.cam.at(s + self.dt); self.eye, tgt, dist, fov = self.cam.at(s); self.gap = dist; c = look(self.eye, tgt, fov=fov); axes = lambda q: np.stack([q["cam_x"], q["cam_y"], q["cam_z"]]) / np.linalg.norm(np.stack([q["cam_x"], q["cam_y"], q["cam_z"]]), axis=1, keepdims=True); self.ahead = e2, axes(look(e2, t2, fov=fov)).T @ axes(c); self.compose(s); fw, rt, up = c["cam_z"], c["cam_x"], c["cam_y"]; c["cam_o"] = self.eye - DEEP; li = []
            m = L["micro"]
            if m > .001: li = [(tgt - DEEP + dist * (fw * .9 + rt * a + up * b), .22 * dist, np.array(col) * (m * e * dist * dist)) for a, b, col, e in ((1.0, .7, (1., .93, .85), 26), (-1.1, .5, (.55, .75, 1.), 26), (.1, -1.0, (.6, .7, 1.), 12))]
            shell = float(ease(41.2, 42.6, s))
            if shell > 0: li = [(tgt - DEEP + dist_ * (-fw * .2 + rt * a + up * b), .30 * dist_, np.array(col) * e * dist_ ** 2 * shell) for dist_ in (.35,) for a, b, col, e in ((-1.5, 1.2, (1., .82, .62), 7.0), (1.6, .8, (.62, .78, 1.), 2.6))]
            ap = .016 * (1 - ease(10.0, 11.1, s)) + .010 * ease(41.8, 43, s) + .006 * pulse(16.5, 17.2, 19.4, 20.4, s) + .008 * pulse(29.4, 30.2, 31.9, 32.6, s); p = {k_: v for k_, v in L.items() if k_ != "micro"}
            r.scene(water=1, sea_z=-DEEP[2], sea_tile=40., sea_foam=.55, caustic_tile=8., sun_d=sun, time=s, lights=li, lens=ap * dist, focus=dist, max_bounce=4 if t < 35.3 else 6, clamp=10., glow=1, clouds=.8, vol_steps=4, **p, **c); r.shoot(max(1, spp // blur), int(t * FPS) * 64 + k)
        return r.picture(), dict(exposure=ex, dist=dist, fov=fov)

    def make_sea(self, t):
        c = self.eye if t < 33.5 else np.array([SPOT[0], SPOT[1] - .8 * 0, 0]) if t < 40 else BOAT; m = sea_mesh(self.sea, float(c[0]), float(c[1]), near=.022 if t > 33 else .08, n=700 if not self.quick else 420)
        if SPL0 < t < 42:
            f = (t - SPL0) * FPS; i = int(min(f, len(self.spl["H"]) - 2))
            H = self.swell(i) * (1 - f + i) + self.swell(i + 1) * (f - i); n = H.shape[0]; p = (m.v[:, :2] - self.spl["org"][:2]) / TANK[0] * n - .5; k = np.minimum(p, n - 1 - p).min(1) > 0; m.v[k, 2] += map_coordinates(H, p[k].T, order=3, mode="nearest"); m.v[:, 2] += self.ripples(m.v[:, :2], t); m.n = normals(m.v, m.f)
        self.r.mesh("sea-now", m)

    _look = staticmethod(keys(  # time, (micro light, exposure, sun height, sun rgb, zenith rgb, horizon rgb, absorption rgb, scatter rgb, fog, ray contrast, caustic)
        *[(t, np.concatenate([np.atleast_1d(x) for x in v])) for t, v in (
        (0.0, (1.0, 1.35, 52, (.10, .11, .12), (.004, .008, .02), (.005, .010, .022), (.17, .058, .036), (.018, .026, .034), 1.0, 1.7, 1.0)),
        (5.0, (1.0, 1.35, 52, (.25, .27, .3), (.008, .020, .05), (.010, .026, .056), (.17, .058, .036), (.018, .026, .034), 1.0, 1.7, 1.0)),
        (9.2, (.9, 1.45, 52, (2.6, 2.6, 2.5), (.04, .09, .20), (.08, .16, .28), (.17, .058, .036), (.018, .026, .034), 1.0, 1.7, 1.0)),
        (11.2, (.0, 1.55, 52, (11, 10, 8.6), (.13, .26, .55), (.5, .66, .8), (.135, .050, .036), (.018, .026, .034), 1.0, 1.8, 1.0)),
        (20.0, (.0, 1.55, 52, (11, 10, 8.6), (.13, .26, .55), (.5, .66, .8), (.135, .050, .036), (.018, .026, .034), 1.0, 1.9, 1.0)),
        (26.0, (.0, 1.42, 52, (11.5, 10.2, 8.6), (.13, .26, .52), (.5, .66, .8), (.080, .035, .032), (.015, .020, .024), 1.0, 1.9, 1.0)),
        (32.5, (.0, 1.42, 50, (11.5, 10.2, 8.6), (.13, .26, .52), (.5, .66, .8), (.080, .035, .032), (.015, .020, .024), 1.0, 1.9, 1.0)),
        (35.0, (.0, 1.20, 26, (14, 10., 6.4), (.15, .25, .45), (.80, .66, .56), (.13, .048, .036), (.017, .024, .030), 1.0, 1.8, 1.0)),
        (36.0, (.0, .84, 15.5, (15, 9.0, 4.6), (.16, .24, .42), (.95, .62, .42), (.27, .105, .046), (.016, .024, .036), 1.0, 1.7, .55)),
        (41.0, (.0, .80, 14.5, (15, 8.8, 4.4), (.16, .24, .42), (.95, .62, .42), (.27, .105, .046), (.016, .024, .036), 1.0, 1.7, .55)),
        (43.0, (.0, .72, 14.5, (13, 8.4, 4.8), (.16, .24, .42), (.95, .62, .42), (.27, .105, .046), (.016, .024, .036), 1.0, 1.7, .55)),
        (47.5, (.0, .72, 14.5, (13, 8.4, 4.8), (.16, .24, .42), (.95, .62, .42), (.27, .105, .046), (.016, .024, .036), 1.0, 1.7, .55)))]))
    def lighting(self, t, dist):
        v = Film._look(t); return dict(micro=v[0], ex=float(v[1]), el=float(v[2]), sun_c=v[3:6], zenith=v[6:9], horizon=v[9:12], ground=(.05, .07, .08), sig_a=v[12:15], sig_s=v[15:18], fog_gain=v[18], ray_gain=v[19], caustic=v[20], sun_size=.012, hg=.62)


def streaks(P, D, s):
    """small beads drawn out along the distance they travel while the shutter is open, so fast ones blur instead of strobing"""
    L = np.linalg.norm(D, axis=1, keepdims=True); x = np.where(L > 1e-9, D / np.maximum(L, 1e-9), [1., 0, 0]); y = np.cross(x, [.31, .17, .93]); y /= np.linalg.norm(y, axis=1, keepdims=True); z = np.cross(x, y); s = np.asarray(s)[:, None]; return np.stack([x * (s + L / 2), y * s, z * s, P], -1)


def tubes(paths, r):
    from models.sdf import tube
    return Mesh.join([tube(p, r, 8) for p in paths])
