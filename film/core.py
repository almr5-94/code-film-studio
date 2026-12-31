"""Python face of the renderer: meshes, materials, camera, sea and light go in; a picture comes out."""
import ctypes as C, fcntl, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME = os.path.abspath(os.environ.get("CODE_FILM_HOME") or ROOT)      # where people's own films, finished pictures and videos are kept


def place(path):
    """a file named in a film: its own folder first, then the studio"""
    p = f"{HOME}/{path}"; return p if os.path.exists(p) else f"{ROOT}/{path}"


def once(path, make):
    """arrays worked out one time and kept in a file; when several renders need them at once, one works and the rest wait"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        with open(path + ".lock", "w") as l:
            fcntl.flock(l, fcntl.LOCK_EX)
            if not os.path.exists(path): np.savez(path + ".tmp.npz", **make()); os.replace(path + ".tmp.npz", path)
    with np.load(path, allow_pickle=False) as z: return {k: z[k] for k in z.files}
F, I = np.float32, np.int32

MATERIAL = np.dtype([("kind", I), ("rough", F), ("metal", F), ("spec", F), ("base", F, 3), ("transl", F), ("base2", F, 3), ("trans", F), ("emit", F, 3), ("ior", F), ("u", F, 8)])
INSTANCE = np.dtype([("m", F, 12), ("mesh", I), ("mat", I), ("mask", I), ("pad", I), ("user", F, 4)])
LIGHT = np.dtype([("p", F, 3), ("r", F), ("c", F, 3), ("pad", F)])
SCENE = np.dtype([("cam_o", F, 3), ("cam_x", F, 3), ("cam_y", F, 3), ("cam_z", F, 3), ("tan_half", F), ("aspect", F), ("lens", F), ("focus", F),
    ("sun_d", F, 3), ("sun_c", F, 3), ("sun_size", F), ("zenith", F, 3), ("horizon", F, 3), ("ground", F, 3), ("glow", F), ("clouds", F), ("time", F),
    ("bg_mode", I), ("bg0", F, 3), ("bg1", F, 3), ("ring", F), ("water", I), ("sea_z", F), ("sea_tile", F), ("sea_amp", F), ("sea_foam", F),
    ("sig_a", F, 3), ("sig_s", F, 3), ("hg", F), ("caustic", F), ("ray_gain", F), ("fog_gain", F), ("caustic_tile", F),
    ("n_lights", I), ("max_bounce", I), ("clamp", F), ("vol_steps", I), ("haze", F), ("stars", F), ("lights", LIGHT, 8)])
KIND = dict(plain=0, fish=1, sand=2, wood=3, rope=4, cloth=5, skin=6, plankton=7, nacre=8, shell=9, rock=10, sea=11, eye=12, hull=13, foam=14, weed=15, glass=16, snow=17, bark=18, leaf=19, fruit=20, dune=21)
SOLID, CLEAR = 1, 2      # CLEAR things let sunlight through instead of casting a shadow


def unit(v, axis=-1):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-12)


class Mesh:
    """Triangles plus a rest position (x, y, z, part) that keeps procedural colour glued to moving skin."""
    def __init__(self, v, f, rest=None, part=0.0, n=None):
        self.v = np.asarray(v, F).reshape(-1, 3)
        self.f = np.asarray(f, np.uint32).reshape(-1, 3)
        r = self.v if rest is None else np.asarray(rest, F)
        if r.shape[1] == 3:
            r = np.c_[r, np.broadcast_to(np.asarray(part, F), (len(r),))]
        self.rest = r.astype(F)
        self.n = normals(self.v, self.f) if n is None else np.asarray(n, F)

    def moved(self, m=None, scale=1.0, t=(0, 0, 0)):
        m = np.eye(3) if m is None else np.asarray(m)
        return Mesh((self.v * scale) @ m.T + np.asarray(t), self.f, self.rest, n=self.n @ m.T)

    @staticmethod
    def join(parts):
        off, V, N, R, T = 0, [], [], [], []
        for p in parts:
            V.append(p.v); N.append(p.n); R.append(p.rest); T.append(p.f + off); off += len(p.v)
        return Mesh(np.concatenate(V), np.concatenate(T), np.concatenate(R), n=np.concatenate(N))


def normals(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(b - a, c - a)
    n = np.zeros((len(v), 3))
    for k in range(3):
        for j in range(3):
            n[:, j] += np.bincount(f[:, k], fn[:, j], len(v))
    return unit(n).astype(F)


def look(eye, at, up=(0, 0, 1), fov=40.0, roll=0.0):
    z = unit(np.asarray(at, float) - eye)
    x = unit(np.cross(z, up)); y = np.cross(x, z)
    c, s = np.cos(roll), np.sin(roll)
    return dict(cam_o=eye, cam_x=c * x + s * y, cam_y=c * y - s * x, cam_z=z, tan_half=np.tan(np.radians(fov) / 2))


def xform(R=None, t=(0, 0, 0), s=1.0):
    M = np.zeros((3, 4), F)
    M[:, :3] = (np.eye(3) if R is None else np.asarray(R)) * s
    M[:, 3] = t
    return M


class Renderer:
    def __init__(self, w=1920, h=1080):
        self.L = L = C.CDLL(f"{ROOT}/build/libcodefilm.so")
        L.cf_error.restype = C.c_char_p
        L.cf_render.argtypes = [C.c_int, C.c_uint64]
        L.cf_resolve.argtypes = [C.c_void_p, C.c_int, C.c_float]
        self._ok(L.cf_init(f"{ROOT}/build/device.optixir".encode()))
        self.ids, self.mats, self.matrows, self.inst, self.topo = {}, {}, [], [], {}
        self.size(w, h)
        flat = np.zeros((4, 4, 4), F); self.texture(1, flat); self.texture(0, flat + 1)

    def _ok(self, e):
        if e: raise RuntimeError(self.L.cf_error().decode())

    def size(self, w, h):
        self.w, self.h = w, h
        self._ok(self.L.cf_resize(w, h))

    def texture(self, slot, a):
        a = np.ascontiguousarray(a, F)
        self._ok(self.L.cf_texture(slot, a.shape[1], a.shape[0], a.ctypes.data_as(C.c_void_p)))

    def mesh(self, name, m=None, v=None, n=None, fast=True):
        """Send a mesh, or only new positions and normals (v, n) for one already sent."""
        new = name not in self.ids
        i = self.ids.setdefault(name, len(self.ids))
        p = lambda a, t: None if a is None else np.ascontiguousarray(a, t).ctypes.data_as(C.c_void_p)
        if m is not None:
            keep = [np.ascontiguousarray(x, t) for x, t in ((m.v, F), (m.n, F), (m.rest, F), (m.f, np.uint32))]
            self._ok(self.L.cf_mesh(i, len(m.v), p(keep[0], F), p(keep[1], F), p(keep[2], F), len(m.f), p(keep[3], np.uint32), int(fast)))
        elif not new:
            v, n = np.ascontiguousarray(v, F), np.ascontiguousarray(n, F)
            self._ok(self.L.cf_mesh(i, len(v), p(v, F), p(n, F), None, 0, None, int(fast)))
        else:
            raise KeyError(name)
        return i

    def drop(self, name):
        if name in self.ids: self.L.cf_mesh_free(self.ids.pop(name)); self.ids[f"_free{len(self.ids)}{name}"] = -1

    def material(self, name, kind="plain", base=(.8, .8, .8), rough=.5, metal=0., spec=1., base2=(.2, .2, .2), transl=0., trans=0., emit=(0, 0, 0), ior=1.5, u=()):
        r = np.zeros((), MATERIAL)
        r["kind"] = KIND[kind]; r["base"] = base; r["rough"] = rough; r["metal"] = metal; r["spec"] = spec; r["base2"] = base2
        r["transl"] = transl; r["trans"] = trans; r["emit"] = emit; r["ior"] = ior; r["u"][:len(u)] = u
        if name in self.mats: self.matrows[self.mats[name]] = r
        else: self.mats[name] = len(self.matrows); self.matrows.append(r)

    def begin(self): self.inst = []

    def put(self, mesh, mat, m=None, user=(0, 0, 0, 0), mask=SOLID):
        r = np.zeros((), INSTANCE)
        r["m"] = (xform() if m is None else np.asarray(m, F)).reshape(-1); r["mesh"] = self.ids[mesh]; r["mat"] = self.mats[mat]; r["mask"] = mask; r["user"] = user
        self.inst.append(r.reshape(1))

    def put_many(self, mesh, mat, M, user=None, mask=SOLID):
        r = np.zeros(len(M), INSTANCE)
        r["m"] = np.asarray(M, F).reshape(len(M), 12); r["mat"] = self.mats[mat]; r["mask"] = mask
        r["mesh"] = [self.ids[k] for k in mesh] if not isinstance(mesh, str) else self.ids[mesh]
        if user is not None: r["user"] = user
        self.inst.append(r)

    def scene(self, **k):
        s = np.zeros((), SCENE)
        d = dict(aspect=self.w / self.h, lens=0., focus=1., sun_d=(0, 0, 1), sun_size=.0047, zenith=(.1, .2, .4), horizon=(.5, .5, .5), max_bounce=5, clamp=12.,
                 vol_steps=4, hg=.6, caustic=1., ray_gain=1.6, fog_gain=1., caustic_tile=8., sea_tile=40., sig_a=(.3, .06, .035), sig_s=(.02, .025, .03))
        d.update(k); lights = d.pop("lights", [])
        d["sun_d"] = unit(d["sun_d"])
        for a, b in d.items(): s[a] = b
        s["n_lights"] = len(lights)
        for i, (p, r, c) in enumerate(lights): s["lights"][i]["p"], s["lights"][i]["r"], s["lights"][i]["c"] = p, r, c
        self._s = s
        self._ok(self.L.cf_scene(s.ctypes.data_as(C.c_void_p)))

    def shoot(self, spp, seed=0):
        """Add samples for the scene as it stands now (call once per motion-blur step)."""
        a = np.concatenate(self.inst); m = np.stack(self.matrows)
        self._ok(self.L.cf_materials(len(m), m.ctypes.data_as(C.c_void_p)))
        self._ok(self.L.cf_instances(len(a), a.ctypes.data_as(C.c_void_p)))
        self._ok(self.L.cf_render(spp, seed))

    def clear(self): self._ok(self.L.cf_clear())

    def picture(self, denoise=True, blend=0.0):
        out = np.empty((self.h, self.w, 4), F)
        self._ok(self.L.cf_resolve(out.ctypes.data_as(C.c_void_p), int(denoise), blend))
        return out[..., :3]
