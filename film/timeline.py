"""Time tools: easing, moving camera keys, and baking simulations once."""
import hashlib, inspect, os
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
from film.core import HOME, ROOT, look, once, unit


def ease(a, b, t):
    x = np.clip((np.asarray(t, float) - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def pulse(a, b, c, d, t): return ease(a, b, t) * (1 - ease(c, d, t))
def keys(*kv):
    """keys((t, value), ...) -> smooth function of time; values may be numbers or tuples"""
    T = [k[0] for k in kv]; V = np.array([k[1] for k in kv], float); f = PchipInterpolator(T, V, axis=0); return lambda t: f(np.clip(t, T[0], T[-1]))
def route(*kv):
    """a swimmable path through timed waypoints; accepts one time or many"""
    T = np.array([k[0] for k in kv], float); P = np.array([k[1] for k in kv], float); f = CubicSpline(T, P, axis=0, bc_type="natural"); v0, v1 = f(T[0], 1), f(T[-1], 1)
    def go(t):
        t = np.asarray(t, float); c = np.clip(t, T[0], T[-1]); return f(c) + (np.minimum(t - T[0], 0))[..., None] * v0 + (np.maximum(t - T[-1], 0))[..., None] * v1
    return go


class Camera:
    """Each key: (time, target(t), azimuth, elevation, distance, field of view). Distance moves on a log scale, so a
    shot can travel from a hundredth of a millimetre to a hundred metres without changing pace."""
    def __init__(self, *ks):
        self.k = ks; T = [k[0] for k in ks]; self.T = np.array(T); self.f = PchipInterpolator(T, np.array([[k[2], k[3], np.log(k[4]), k[5]] for k in ks], float), axis=0)
    def at(self, t):
        t = float(np.clip(t, self.T[0], self.T[-1])); i = int(np.clip(np.searchsorted(self.T, t, "right") - 1, 0, len(self.T) - 2)); w = float(ease(self.T[i], self.T[i + 1], t))
        a, b = self.k[i][1], self.k[i + 1][1]; tgt = np.asarray(a(t), float) * (1 - w) + np.asarray(b(t), float) * w; az, el, ld, fov = self.f(t); az, el = np.radians([az, el]); d = np.exp(ld)
        eye = tgt + d * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]); return eye, tgt, d, fov


def _where(name, fn, *args):
    src = inspect.getsource(fn) + "".join(inspect.getsource(inspect.getmodule(v)) for k, v in sorted(fn.__globals__.items()) if k in fn.__code__.co_names and inspect.getmodule(v) and (getattr(inspect.getmodule(v), "__file__", "") or "").startswith((ROOT + "/sims", HOME + "/films", ROOT + "/films")))
    h = hashlib.sha1((src + repr([a.tolist() if isinstance(a, np.ndarray) else a for a in args])).encode()).hexdigest()[:12]; return f"{HOME}/cache/bake-{name}-{h}.npz"
def baked(name, fn, *args): return os.path.exists(_where(name, fn, *args))
def bake(name, fn, *args):
    """Run fn(*args) -> dict of arrays once; reuse the result until its source or arguments change."""
    def work(): print(f"baking {name} ...", flush=True); d = fn(*args); print(f"  {name} done", flush=True); return d
    return once(_where(name, fn, *args), work)


def bake_all(jobs):
    """bake several independent simulations at once, each in its own process: {name: (function, args...)}"""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(min(len(jobs), 6), mp_context=mp.get_context("spawn")) as p: f = {k: p.submit(bake, k, *j) for k, j in jobs.items()}; return {k: v.result() for k, v in f.items()}


def lerp_frames(a, t, fps):
    f = min(max(t * fps, 0), len(a) - 1.001); i = int(f); return a[i] * (1 - f + i) + a[i + 1] * (f - i)
