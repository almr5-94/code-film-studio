"""The stage every film stands on.  A film says what its world is, where the camera goes and what is there at
second t; the stage does the rest: motion blur, focus, light that changes over time, precision for tiny things.

    class Film(Stage):
        ORIGIN = (0, 0, 0)              near the smallest subject, in metres
        FAST = ((3.0, 3.6),)            moments that need twice the motion blur
        LIGHT = light((0, GOLDEN), (9, NIGHT), ...)
        def camera(self): return Camera(...)
        def prepare(self): ...          build meshes and materials, bake simulations
        def compose(self, t): ...       self.put(...) everything that exists at second t
"""
import numpy as np
from film.core import *
from film.timeline import *
from film.looks import light, lamps
from sims.ocean import Sea, Caustics, sea_mesh


class Stage:
    FPS, ORIGIN, FAST, LIGHT, SEA, APERTURE = 24, (0, 0, 0), (), None, None, None
    MODES = {}                          # fixed renderer settings for this film, e.g. dict(bg_mode=2)

    def __init__(self, r, quick=False):
        self.r, self.quick, self.known = r, quick, set(); self.O = np.asarray(self.ORIGIN, float); self.eye = self.O; self.dt = 0.0
        if self.SEA: s = dict(wind=4.0, seed=3, amp=.34); s.update(self.SEA); self.sea = Sea(512, 40., wind=s["wind"], seed=s["seed"]); self.caus = Caustics(tile=8.0, amp=s["amp"]); r.material("sea", "sea")
        self.prepare(); self.cam = self.camera()

    # ---- to be written by each film
    def camera(self): raise NotImplementedError
    def prepare(self): pass
    def compose(self, t): pass
    def lights(self, t, eye, target, dist, view): return []        # up to eight lamps, see film/looks.py

    # ---- placing things (world metres)
    def put(self, mesh, mat, M=None, **k): M = xform() if M is None else np.array(M, float); M[:, 3] -= self.O; self.r.put(mesh, mat, M, **k)
    def crowd(self, mesh, mat, M, user=None, **k):
        """thousands of copies: M is (n, 3, 4)"""
        if len(M): M = np.array(M, float); M[:, :, 3] -= self.O; self.r.put_many(mesh, mat, M, user, **k)
    def moved(self, name, mat, mesh, v=None, n=None, **k):
        """a mesh whose points move: the whole mesh the first time (or a function returning it), then only points and normals"""
        if name not in self.known: m = mesh() if callable(mesh) else mesh; self.r.mesh(name, Mesh(m.v if v is None else v, m.f, m.rest, n=m.n if n is None else n)); self.known.add(name)
        else: self.r.mesh(name, v=mesh.v if v is None else v, n=mesh.n if n is None else n)
        self.put(name, mat, **k)
    def specks(self, P, V, size, mat, mesh="bead", **k):
        """small fast things, drawn out along their path while the shutter is open"""
        if len(P): self.crowd(mesh, mat, streaks(np.asarray(P, float), np.asarray(V, float) * self.dt, size), **k)

    # ---- one picture
    def shot(self, t, spp=96, blur=8, shutter=.5):
        r = self.r; blur *= 2 if any(a < t < b for a, b in self.FAST) else 1; self.dt = shutter / self.FPS / blur; r.clear(); L = self.LIGHT(t); ex = float(L.pop("exposure")); el, az = np.radians([float(L.pop("height")), float(L.pop("side"))])
        sun = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]); ap = float(L.pop("blur", 0)); ap = ap if self.APERTURE is None else float(self.APERTURE(t))
        if self.SEA:
            r.texture(1, self.sea.texture(t)); e = self.cam.at(t)[0]; r.texture(0, self.caus.texture(t * .9, sun)); r.mesh("sea-now", sea_mesh(self.sea, float(e[0]), float(e[1]), near=.05, n=420 if self.quick else 700))
        for k in range(blur):
            s = t + ((k + .5) / blur - .5) * shutter / self.FPS; self.eye, target, dist, fov = self.cam.at(s); c = look(self.eye, target, fov=fov); self.view, self.dist, self.target = c, dist, target; r.begin(); self.compose(s)
            if self.SEA: self.put("sea-now", "sea", mask=CLEAR)
            li = [(np.asarray(p, float) - self.O, rad, col) for p, rad, col in self.lights(s, self.eye, target, dist, c)]; c = dict(c, cam_o=self.eye - self.O)
            r.scene(water=1 if self.SEA else 0, sea_z=-self.O[2], sun_d=sun, time=s, lights=li, lens=ap * dist, focus=dist, **{"max_bounce": 5, "clamp": 10., "glow": 1, "sea_foam": .55, **self.MODES}, **L, **c); r.shoot(max(1, spp // blur), int(t * self.FPS + 4096) * 64 + k)
        return r.picture(), dict(exposure=ex, dist=dist, fov=fov)


def streaks(P, D, s):
    """beads stretched along the distance D they travel, so fast ones blur instead of strobing"""
    L = np.linalg.norm(D, axis=1, keepdims=True); x = np.where(L > 1e-9, D / np.maximum(L, 1e-9), [1., 0, 0]); y = np.cross(x, [.31, .17, .93]); y /= np.linalg.norm(y, axis=1, keepdims=True); z = np.cross(x, y); s = np.broadcast_to(np.asarray(s, float), len(P))[:, None]; return np.stack([x * (s + L / 2), y * s, z * s, P], -1)


def many(P, R, s):
    """transforms for a crowd: positions (n, 3), rotations (n, 3, 3) or None, sizes"""
    n = len(P); M = np.zeros((n, 3, 4)); M[:, :, :3] = (np.eye(3) if R is None else np.asarray(R)) * np.broadcast_to(np.asarray(s, float), n)[:, None, None]; M[:, :, 3] = P; return M


def turns(axis, angle):
    """many rotations at once: axis (n, 3) or (3,), angle (n,)"""
    from scipy.spatial.transform import Rotation
    a = np.asarray(angle, float); return Rotation.from_rotvec(unit(np.broadcast_to(np.asarray(axis, float), (len(a), 3))) * a[:, None]).as_matrix()
