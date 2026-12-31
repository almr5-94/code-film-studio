"""Fish, modelled from side, top and section profiles; jaws are cut so they can open.
Every fish is one unit long, nose at x = +0.5, tail fork near x = -0.5.  y is sideways, z is up."""
import numpy as np
from film.core import Mesh, normals
from models.sdf import *

def curve(xs, ys):
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(np.asarray(xs[::-1], float), np.asarray(ys[::-1], float), extrapolate=True)

SPECIES = {
    # x stations from nose to tail; top and bottom outline; half width
    "kingfish": dict(x=[.5, .485, .45, .40, .33, .22, .08, -.08, -.22, -.33, -.40, -.435],
        top=[.000, .012, .030, .045, .060, .074, .081, .076, .056, .030, .013, .011],
        bot=[-.006, -.018, -.034, -.049, -.064, -.077, -.082, -.074, -.052, -.026, -.012, -.011],
        wid=[.003, .010, .021, .031, .040, .048, .051, .046, .033, .018, .011, .009], eye=(.405, .012, .0125), hinge=(.372, -.016), mouth=.0045, gill=.292, p=2.25),
    "sardine": dict(x=[.5, .488, .455, .41, .34, .22, .08, -.08, -.22, -.33, -.39, -.42],
        top=[.002, .016, .034, .050, .066, .081, .086, .076, .056, .034, .024, .024],
        bot=[-.008, -.022, -.042, -.060, -.079, -.098, -.104, -.092, -.062, -.036, -.025, -.024],
        wid=[.004, .013, .024, .033, .040, .046, .046, .040, .028, .016, .010, .008], eye=(.425, .006, .0205), hinge=(.425, -.022), mouth=.005, gill=.33, p=2.1),
}


def _body(kind, step):
    S = SPECIES[kind]; top, bot, wid = (curve(S["x"], S[k]) for k in ("top", "bot", "wid"))
    ex, ez, er = S["eye"]; hx, hz = S["hinge"]; ey = None
    x0, x1 = S["x"][-1], S["x"][0]

    def field(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        c = np.clip(x, x0, x1); t, b, w = top(c), bot(c), np.maximum(wid(c), 1e-3)
        m, h = (t + b) / 2, np.maximum((t - b) / 2, 1e-3); q = S["p"]
        k = ((np.abs(y) / w) ** q + (np.abs(z - m) / h) ** q) ** (1 / q)
        d = (k - 1) * np.minimum(w, h) * .9
        d = np.maximum(d, np.maximum(x - x1, x0 - x) )
        # brow, cheek and the raised plate over the gills
        g = S["gill"] + .030 * (1 - ((z - m) / h) ** 2) * -1 + .012
        d = d - .0022 * np.exp(-((x - g - .016) / .013) ** 2) * (np.abs(z - m) < h * .86) + .0040 * np.exp(-((x - g) / .0030) ** 2) * (np.abs(z - m) < h * .82)
        d = carve(d, ball(np.stack([x, np.abs(y), z], -1), (ex, wid(ex) * 1.10, ez), er * .98), er * .25)
        # the mouth: a thin curved cut from the lip to the jaw hinge
        s = np.clip((x - hx) / (x1 - hx), 0, 1); lip = hz + (S["top"][0] + S["bot"][0]) / 2 * s + (0 - hz) * s ** 1.2 * .72
        cut = np.maximum(np.abs(z - lip) - S["mouth"] * (.45 + .3 * s), hx - x)
        d = carve(d, cut, .0025)
        nos = ball(np.stack([x, np.abs(y), z], -1), (ex + (x1 - ex) * .45, wid(ex + (x1 - ex) * .45) * .86, ez * .9 + .008), .0032)
        return carve(d, nos, .002)
    v, f = skin(field, (x0 - .01, -.075, -.125), (x1 + .01, .075, .105), step)
    n = normals(v, f)
    s = np.clip((v[:, 0] - hx) / (x1 - hx), 0, 1); lip = hz + (S["top"][0] + S["bot"][0]) / 2 * s + (0 - hz) * s ** 1.2 * .72
    t, b, w = top(np.clip(v[:, 0], x0, x1)), bot(np.clip(v[:, 0], x0, x1)), wid(np.clip(v[:, 0], x0, x1))
    k = (np.abs(v[:, 1]) / np.maximum(w, 1e-3)) ** 2 + (np.abs(v[:, 2] - (t + b) / 2) / np.maximum((t - b) / 2, 1e-3)) ** 2
    inside = (v[:, 0] > hx - .004) & (np.abs(v[:, 2] - lip) < S["mouth"] * 1.3) & (k < .74)
    return dict(v=v, f=f, n=n, part=np.where(inside, -1.0, 0.0), low=((v[:, 2] < lip) & (v[:, 0] > hx - .03)).astype(float))


def _fin(root, tip, nu=14, nv=8, bow=.0, y=0.0, notch=0.0, sickle=False):
    """A membrane between a root line on the body and a tip line; bow curls it sideways."""
    root, tip = np.asarray(root, float), np.asarray(tip, float)
    from scipy.interpolate import interp1d
    u = np.linspace(0, 1, nu); f = lambda P: interp1d(np.linspace(0, 1, len(P)), P, axis=0, kind="quadratic" if len(P) > 2 else "linear")(u)
    A, B = f(root), f(tip); w = np.linspace(0, 1, nv)[:, None, None]
    g = A * (1 - w) + B * w
    if sickle: k = 1 - .96 * w ** 1.7; g = g[:, :1] + (g - g[:, :1]) * k; g[..., 2] -= .012 * np.sin(w[..., 0] * np.pi * .5) ** 3      # narrows to a point and droops
    g[..., 1] += bow * np.sin(w[..., 0] * np.pi * .5) ** 2 + y
    return g


def _fins(kind, wid):
    out = []
    add = lambda g: out.append(sheet(g, 1.0))
    S = SPECIES[kind]; top, bot = curve(S["x"], S["top"]), curve(S["x"], S["bot"])
    T = lambda x, d=.004: (x, 0, float(top(x)) - d); B = lambda x, d=-.004: (x, 0, float(bot(x)) - d)
    if kind == "kingfish":
        add(_fin([T(.25), T(.14), T(.03), T(-.06)], [(.225, 0, .098), (.11, 0, .104), (.0, 0, .090), (-.075, 0, .072)], 26, 5))
        add(_fin([T(-.075), T(-.10), T(-.14)], [(-.135, 0, .136), (-.142, 0, .098), (-.165, 0, .070)], 12, 10))
        add(_fin([B(-.095), B(-.12), B(-.16)], [(-.155, 0, -.134), (-.16, 0, -.096), (-.182, 0, -.068)], 12, 10))
        for i in range(9):
            x = -.175 - i * .0255; s = 1 - i * .055
            add(_fin([T(x), T(x - .012)], [(x - .017 * s, 0, float(top(x)) + .017 * s), (x - .024 * s, 0, float(top(x)) + .006 * s)], 5, 4)); add(_fin([B(x - .01), B(x - .022)], [(x - .027 * s, 0, float(bot(x)) - .017 * s), (x - .034 * s, 0, float(bot(x)) - .006 * s)], 5, 4))
        for sg in (1, -1):
            add(_fin([(-.418, 0, .010 * sg), (-.428, 0, .004 * sg), (-.436, 0, 0)], [(-.520, 0, .128 * sg), (-.508, 0, .098 * sg), (-.462, 0, .012 * sg)], 16, 18))
            w = float(wid(.27)); add(_fin([(.272, w * .92 * sg, -.012), (.262, w * .95 * sg, -.024)], [(.165, (w + .040) * sg, -.030), (.175, (w + .030) * sg, -.052)], 8, 16, sickle=True))
            add(_fin([(.235, .010 * sg, float(bot(.235)) + .003), (.222, .010 * sg, float(bot(.222)) + .003)], [(.196, .022 * sg, float(bot(.2)) - .018), (.192, .020 * sg, float(bot(.2)) - .008)], 6, 7, sickle=True))
    else:
        add(_fin([T(.05), T(.01), T(-.05)], [(.005, 0, .150), (-.03, 0, .122), (-.068, 0, .094)], 9, 6)); add(_fin([B(-.20), B(-.26), B(-.33)], [(-.225, 0, -.088), (-.28, 0, -.068), (-.345, 0, -.052)], 9, 4))
        add(_fin([(-.02, 0, float(bot(-.02)) + .004), (-.05, 0, float(bot(-.05)) + .004)], [(-.055, 0, -.128), (-.072, 0, -.112)], 5, 4))
        for sg in (1, -1):
            add(_fin([(-.405, 0, .022 * sg), (-.415, 0, .010 * sg), (-.42, 0, 0)], [(-.530, 0, .108 * sg), (-.512, 0, .074 * sg), (-.452, 0, .012 * sg)], 10, 9)); w = float(wid(.30)); add(_fin([(.305, w * .7 * sg, -.050), (.295, w * .7 * sg, -.060)], [(.205, (w + .012) * sg, -.086), (.215, (w + .006) * sg, -.100)], 5, 9, sickle=True))
    return Mesh.join(out)


def _build(kind, step):
    b = _body(kind, step); S = SPECIES[kind]; wid = curve(S["x"], S["wid"]); fins = _fins(kind, wid)
    ex, ez, er = S["eye"]; th = np.linspace(0, np.pi, 17); ph = np.linspace(0, 2 * np.pi, 25); T, P = np.meshgrid(th, ph, indexing="ij")
    e = np.stack([np.sin(T) * np.cos(P), np.cos(T), np.sin(T) * np.sin(P)], -1); eyes = []
    for sg in (1, -1):
        g = e * np.array([1, sg * .62, 1]) * er * .93 + np.array([ex, sg * (float(wid(ex)) * .965 - er * .30), ez]); q = sheet(g if sg < 0 else g[:, ::-1], 2.0, np.concatenate([(e if sg < 0 else e[:, ::-1]) * er * .93, np.full(T.shape + (1,), 2.0)], -1)); eyes.append(q)
    m = Mesh.join([Mesh(b["v"], b["f"], b["v"], b["part"], b["n"]), fins] + eyes)
    low = np.zeros(len(m.v)); low[:len(b["low"])] = b["low"]
    return dict(v=m.v, f=m.f, rest=m.rest, n=m.n, low=low, hinge=np.array(S["hinge"]))


def fish(kind, step=.0028): return cached(f"fish-{kind}", _build, kind, step)
