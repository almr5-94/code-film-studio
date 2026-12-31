"""Character animation: a jointed person.  The body is melted together from muscles around a skeleton,
clothes are looser shells around the same bones, and hands have three joints in every finger.
Rest pose: arms straight out (y), palms down, facing +x, z up, about 1.72 m tall."""
import numpy as np
from numba import njit, prange
from film.core import Mesh, normals, unit
from models.sdf import *
from sims.ik import two_bone, aim, rot

J = dict(pelvis=(0, 0, .93), spine=(-.005, 0, 1.08), chest=(-.012, 0, 1.26), neck=(-.018, 0, 1.455), head=(.0, 0, 1.545), top=(.01, 0, 1.72))
for s, k in ((1, "L"), (-1, "R")):
    J.update({f"sh{k}": (-.012, s*.178, 1.405), f"el{k}": (-.012, s*.463, 1.405), f"wr{k}": (-.012, s*.718, 1.405), f"hd{k}": (-.012, s*.80, 1.405),
              f"hp{k}": (0, s*.092, .905), f"kn{k}": (.012, s*.098, .49), f"an{k}": (-.012, s*.102, .085), f"to{k}": (.135, s*.118, .025)})
J = {k: np.array(v, float) for k, v in J.items()}
BONES = [("pelvis", "pelvis", "spine"), ("spine", "spine", "chest"), ("chest", "chest", "neck"), ("neck", "neck", "head"), ("head", "head", "top")]
for k in "LR": BONES += [(f"ua{k}", f"sh{k}", f"el{k}"), (f"fa{k}", f"el{k}", f"wr{k}"), (f"th{k}", f"hp{k}", f"kn{k}"), (f"sn{k}", f"kn{k}", f"an{k}"), (f"ft{k}", f"an{k}", f"to{k}")]
BI = {b[0]: i for i, b in enumerate(BONES)}


def _mir(p): return np.stack([p[..., 0], np.abs(p[..., 1]), p[..., 2]], -1)


def _torso(q):
    d = egg(q, (-.005, 0, 1.28), (.112, .152, .205)); d = melt(d, egg(q, (.0, 0, 1.05), (.098, .132, .17)), .07); d = melt(d, egg(q, (-.005, .045, .925), (.112, .120, .115)), .07)
    d = melt(d, egg(q, (.066, .072, 1.325), (.050, .082, .062)), .035)                                   # chest
    d = melt(d, bone(q, (-.055, .06, 1.38), (-.03, .155, 1.425), .050, .046), .05); d = melt(d, bone(q, (-.05, .10, 1.10), (-.055, .13, 1.32), .045, .062), .05)
    d = melt(d, egg(q, (-.068, .070, .895), (.072, .078, .085)), .05)
    d = melt(d, bone(q, (-.02, 0, 1.42), (-.004, 0, 1.56), .056, .052), .035); d = melt(d, bone(q, (-.03, .02, 1.52), (-.03, .15, 1.43), .024, .030), .04)
    for z in (1.02, 1.085, 1.15): d = d + .0022 * np.exp(-((q[..., 2] - z) / .008) ** 2) * (q[..., 0] > .05) * (q[..., 1] < .07)
    return d + .0035 * np.exp(-(q[..., 1] / .009) ** 2) * (q[..., 2] > .98) * (q[..., 2] < 1.38)          # midline and spine


def _limbs(q):
    d = egg(q, (-.012, .188, 1.405), (.062, .068, .066)); d = melt(d, bone(q, (-.012, .19, 1.405), (-.012, .46, 1.405), .046, .036), .03); d = melt(d, egg(q, (.012, .315, 1.408), (.036, .085, .034)), .03); d = melt(d, egg(q, (-.038, .33, 1.402), (.034, .10, .036)), .03)
    d = melt(d, bone(q, (-.012, .46, 1.405), (-.012, .712, 1.405), .036, .0235), .02); d = melt(d, egg(q, (.004, .535, 1.408), (.034, .085, .036)), .03)
    l = bone(q, (0, .092, .885), (.012, .098, .50), .082, .050); l = melt(l, egg(q, (.028, .098, .70), (.055, .058, .17)), .04); l = melt(l, egg(q, (-.030, .092, .70), (.050, .052, .17)), .04); l = melt(l, egg(q, (.024, .098, .488), (.042, .044, .050)), .03)
    l = melt(l, bone(q, (.008, .098, .47), (-.012, .102, .09), .044, .029), .03); l = melt(l, egg(q, (-.030, .100, .355), (.043, .046, .11)), .03)
    f = melt(bone(q, (-.035, .100, .038), (.055, .112, .034), .033, .031), bone(q, (.05, .112, .030), (.125, .120, .020), .036, .021), .03); f = melt(f, bone(q, (-.012, .102, .09), (.03, .108, .055), .030, .030), .03)
    for i in range(5): f = melt(f, bone(q, (.115, .092 + .0165*i, .017), (.158 - .008*i - .02*(i == 0)*0, .092 + .0175*i, .013), .0125 - .0008*i, .0095), .006)
    f = np.maximum(f, -q[..., 2]); return d, melt(l, f, .025)


def _head(q):
    d = egg(q, (-.010, 0, 1.632), (.093, .073, .090)); d = melt(d, egg(q, (.035, 0, 1.585), (.054, .055, .072)), .035); d = melt(d, bone(q, (.062, 0, 1.533), (-.01, .048, 1.56), .017, .015), .03)
    d = melt(d, bone(q, (.080, 0, 1.658), (.060, .045, 1.655), .010, .010), .018)                                                    # brow
    d = carve(d, egg(q, (.094, .030, 1.6315), (.016, .0155, .0085)), .010); d = melt(d, bone(q, (.086, 0, 1.640), (.108, 0, 1.600), .0065, .0105), .012); d = melt(d, ball(q, (.094, .011, 1.597), .0085), .006)
    d = melt(d, egg(q, (.064, .038, 1.602), (.020, .022, .018)), .02); d = melt(d, bone(q, (.088, 0, 1.571), (.076, .020, 1.569), .0062, .004), .006); d = melt(d, bone(q, (.087, 0, 1.560), (.076, .017, 1.561), .0066, .004), .006); d = d + .0030 * np.exp(-((q[..., 2] - 1.5655) / .0022) ** 2) * (q[..., 0] > .068) * (q[..., 1] < .024)
    d = np.minimum(d, ball(q, (.0745, .030, 1.631), .0125)); e = egg(q, (-.008, .073, 1.612), (.019, .008, .032)); return melt(d, carve(e, egg(q, (-.004, .082, 1.614), (.011, .006, .021)), .004), .008)


def _seg(p, a, b):
    d = b - a; h = np.clip(((p - a) @ d) / (d @ d), 0, 1); return np.linalg.norm(p - a - h[:, None] * d, axis=1)


def _weights(v, scale=None, power=5.0):
    """How much each bone moves each skin point: nearest bones win, blended across the joints."""
    r = dict(pelvis=.10, spine=.10, chest=.13, neck=.05, head=.09); D = np.stack([_seg(v, J[a], J[b]) / r.get(n, .05 if n[:2] in ("ua", "fa", "sn", "ft") else .075) for n, a, b in BONES], 1)
    for i, (n, a, b) in enumerate(BONES):                                    # a bone never drags the other side
        if n[-1] in "LR" and n not in ("pelvis",): D[:, i] += np.where(v[:, 1] * (1 if n[-1] == "L" else -1) < -.004, 6.0, 0.0)
    w = 1 / np.maximum(D, .05) ** power; w[w < w.max(1, keepdims=True) * .02] = 0
    return w / w.sum(1, keepdims=True)


def _body(step):
    def f(p):
        q = _mir(p); a, l = _limbs(q); d = melt(_torso(q), a, .055); d = melt(d, l, .045); return melt(d, _head(q), .022)
    v, t = skin(f, (-.2, -.76, -.01), (.21, .76, 1.75), step); S = lambda x, k=.012: np.clip(.5 + x/k, 0, 1)
    x, y, z = v[:, 0], np.abs(v[:, 1]), v[:, 2]
    hair = np.maximum(S(z - 1.672 + .50*np.clip(x - .035, 0, 1)), S(-.030 - x)*S(z - 1.570)*S(.092 - y)); lips = np.sqrt((y/.026)**2 + ((z - 1.5655)/.0135)**2)
    beard = S(x - .010)*S(1.590 + .55*np.clip(.055 - x, 0, .1) - z)*S(z - 1.512)*np.clip((lips - .85)*3, 0, 1); mus = S(x - .070)*S(.0075 - np.abs(z - 1.5835 + y*.18), .008)*S(.032 - y)
    part = -np.maximum(np.maximum(hair, beard), mus)*(z > 1.49); n = normals(v, t); eyes = []
    for sg in (1, -1):
        th, ph = np.meshgrid(np.linspace(0, np.pi, 15), np.linspace(0, 2*np.pi, 25), indexing="ij"); e = np.stack([np.cos(th), np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph)], -1); eyes.append(sheet(e*.0131 + [.0752, .030*sg, 1.631], 4.0, np.concatenate([e, np.full(th.shape + (1,), 4.0)], -1)))
    m = Mesh.join([Mesh(v, t, v, part, n)] + eyes); v, t, n, part = m.v.astype(float), m.f, m.n, m.rest[:, 3]; rest = m.rest[:, :3]
    return dict(v=v, f=t, n=n, part=part, rest=rest, w=_weights(v))


def _shell(kind, step):
    """A garment is a loose solid around the body; the faces left where it is cut (hem, neck, cuffs) are thrown away."""
    def shorts(p):
        q = _mir(p); d = melt(egg(q, (-.004, .02, .93), (.140, .158, .125)), bone(q, (0, .094, .87), (.012, .112, .50), .112, .098), .06); band = np.hypot((np.hypot((p[..., 0] + .004)/.722, p[..., 1]) - .1545)*.86, np.maximum(np.abs(p[..., 2] - 1.000) - .013, 0)) - .0095; d = melt(d, band, .016)      # rolled waistband
        return d + .0045*np.sin(np.arctan2(p[..., 0], q[..., 1] - .09)*9 + q[..., 2]*22), np.maximum(q[..., 2] - 1.03, .555 + .010*np.sin(q[..., 0]*40) - q[..., 2])
    def shirt(p):
        q = _mir(p); d = melt(egg(q, (.0, .03, 1.26), (.166, .180, .29)), bone(q, (-.01, .0, 1.40), (-.012, .20, 1.395), .090, .090), .06); d = melt(d, egg(q, (0, 0, .98), (.165, .200, .22)), .08); d = melt(d, bone(q, (-.012, .19, 1.39), (-.012, .43, 1.370), .088, .098), .05)
        d = d + (.007*np.sin(q[..., 1]*38 + q[..., 2]*17 + 3*np.sin(q[..., 0]*18)) + .005*np.sin(q[..., 2]*41 - q[..., 0]*23))*np.clip((1.43 - q[..., 2])*4, 0, 1)
        return d, np.maximum(np.maximum(.86 - q[..., 2], q[..., 1] - .40), -bone(q, (-.02, 0, 1.43), (.0, 0, 1.60), .068))
    def wrap(p):
        z = p[..., 2]; r = .158 + (1.0 - z)*.10; k = np.sqrt((p[..., 0]/.90)**2 + (p[..., 1]/1.14)**2); a = np.arctan2(p[..., 1], p[..., 0]); return (k - r)*.85 + (.010*np.sin(a*7 + z*3) + .006*np.sin(a*13 - z*5))*np.clip((1.0 - z)*2.2, .15, 1), np.maximum(z - 1.03, .27 + .02*np.sin(a*3) - z)
    def cloth(p):   # head-cloth wound around the head, one tail down the neck
        q = p; d = egg(q, (-.014, 0, 1.660), (.112, .096, .088)); a = np.arctan2(q[..., 1], q[..., 0] + .014); z = q[..., 2]
        for i, (h, t) in enumerate(((1.672, .023), (1.694, .023), (1.656, .020))): zz = h + .020*np.cos(a + 2.2*i) - .008*(q[..., 0] > 0); k = np.hypot(np.hypot((q[..., 0] + .014)/1.13, q[..., 1]) - .092, z - zz) - t; d = melt(d, k, .010)
        d = d + .0022*np.sin(a*17 + z*160); tail = bone(q, (-.10, .05, 1.65), (-.115, .085, 1.43), .024, .030); return melt(d, tail + .003*np.sin(q[..., 1]*190), .02), np.where(q[..., 0] > -.075, 1.628 - z, -1.0)
    f, lo, hi = dict(shorts=(shorts, (-.2, -.28, .50), (.2, .28, 1.08)), shirt=(shirt, (-.22, -.48, .82), (.22, .48, 1.54)), wrap=(wrap, (-.30, -.36, .20), (.30, .36, 1.08)), cloth=(cloth, (-.18, -.17, 1.38), (.15, .17, 1.80)))[kind]
    v, t = skin(lambda p: np.maximum(*f(p)), lo, hi, step); d, c = f(v[t].mean(1).astype(float)); t = t[(d > c) | (d > -.35*step)]; used = np.unique(t); m = np.full(len(v), -1); m[used] = np.arange(len(used)); v, t = v[used], m[t]
    w = _weights(v, power=2.6 if kind == "wrap" else 4.0)
    if kind == "wrap":       # the skirt hangs between the legs, so both legs share it
        s = np.clip(.5 + v[:, 1]/.16, 0, 1); g = np.clip((1.0 - v[:, 2])/.32, 0, 1); w[:] = 0; k = np.clip((.60 - v[:, 2])/.25, 0, 1)*.55; w[:, BI["pelvis"]] = 1 - g; w[:, BI["thL"]] = g*s*(1 - k); w[:, BI["thR"]] = g*(1 - s)*(1 - k); w[:, BI["snL"]] = g*s*k; w[:, BI["snR"]] = g*(1 - s)*k
    if kind == "cloth": w[:] = 0; k = np.clip((1.56 - v[:, 2])/.1, 0, 1); w[:, BI["head"]] = 1 - k; w[:, BI["chest"]] = k
    return dict(v=v, f=t, n=normals(v, t), part=np.zeros(len(v)), w=w)


# ---- the hand: wrist at the origin, fingers along +x, palm facing -z, thumb on +y ----
FING = [((.030, .030, -.006), (.72, .66, -.20), (.040, .032, .026), (.0125, .0115, .0105, .0085)), ((.088, .026, .001), (1, .07, 0), (.040, .025, .021), (.0098, .0090, .0083, .0070)), ((.092, .006, .003), (1, .0, 0), (.044, .028, .022), (.0099, .0091, .0084, .0071)), ((.088, -.014, .001), (1, -.06, 0), (.040, .026, .021), (.0095, .0086, .0080, .0067)), ((.080, -.032, -.003), (1, -.14, 0), (.031, .020, .019), (.0083, .0076, .0070, .0060))]


def _hand(step):
    segs = []; 
    for r, d, L, R in FING:
        p = np.array(r, float); d = unit(np.array(d, float)); c = [p]
        for l in L: p = p + d*l; c.append(p)
        segs.append(c)
    def f(p):
        d = box(p, (.050, -.003, .0), (.044, .038, .0125), .012); d = melt(d, bone(p, (-.035, 0, 0), (.02, 0, 0), .0215, .0235), .025); d = melt(d, bone(p, (.012, .016, -.007), (.045, .040, -.010), .019, .015), .015); d = melt(d, bone(p, (.015, -.026, -.007), (.065, -.030, -.006), .016, .013), .015); d = melt(d, bone(p, (.088, .028, -.007), (.082, -.032, -.008), .010, .009), .012)
        d = carve(d, egg(p, (.052, .002, -.026), (.034, .022, .012)), .02)
        for (r, u, L, R), c in zip(FING, segs):
            g = 1e3
            for k in range(3): g = np.minimum(g, bone(p, c[k], c[k+1], R[k], R[k+1])) if k else bone(p, c[0], c[1], R[0], R[1])
            for k in (1, 2): x = np.linalg.norm(p - c[k], axis=-1); g = g - .0010*np.exp(-(x/.0085)**2)
            u = unit(np.array(u, float)); n = c[3] - u*.004 + np.array([0, 0, R[3]*.92]); g = melt(g, box(p, n, (.0062, .0052, .0008), .0007, _nail(u)), .0012); d = melt(d, g, .0085 if r[0] > .05 else .011)
        for i in range(1, 5): c = segs[i][0]; d = d - .0016*np.exp(-(np.linalg.norm(p - c - np.array([0, 0, .010]), axis=-1)/.008)**2); d = d - .0009*np.exp(-((p[..., 1] - (c[1]*np.clip((p[..., 0] + .02)/.11, .2, 1)))/.0028)**2)*(p[..., 2] > .006)*(p[..., 0] > .0)*(p[..., 0] < .085)
        return d
    v, t = skin(f, (-.06, -.075, -.045), (.225, .115, .045), step); part = np.zeros(len(v)); W = [np.linalg.norm(np.maximum(np.abs(v - [.03, 0, 0]) - [.058, .036, .006], 0), axis=1)/.012 + .25]
    for (r, u, L, R), c in zip(FING, segs):
        u = unit(np.array(u, float)); n = c[3] - u*.004 + np.array([0, 0, R[3]*.92]); q = (v - n) @ _nail(u); part[(np.abs(q[:, 0]) < .0064) & (np.abs(q[:, 1]) < .0054) & (np.abs(q[:, 2]) < .0022) & (q[:, 2] > -.0008)] = 1.0
        for k in range(3): W.append(_seg(v, c[k] + (u*.004 if k == 0 else 0), c[k+1])/R[k])
    D = np.stack(W, 1); w = 1/np.maximum(D, .08)**6; w[w < w.max(1, keepdims=True)*.02] = 0
    return dict(v=v, f=t, n=normals(v, t), part=part, w=w/w.sum(1, keepdims=True))


def _nail(u): z = np.array([0, 0, 1.0]); y = unit(np.cross(z, u)); return np.stack([u, y, np.cross(u, y)], -1)


@njit(parallel=True, fastmath=True, cache=True)
def skin_move(V, N, W, R, A, B):
    """linear blend skinning: rotate about each bone's rest pivot A, land on its posed pivot B"""
    n = len(V); Q = np.empty((n, 3), np.float32); M = np.empty((n, 3), np.float32)
    for i in prange(n):
        q0 = q1 = q2 = m0 = m1 = m2 = 0.
        for b in range(len(R)):
            w = W[i, b]
            if w == 0: continue
            x, y, z = V[i, 0]-A[b, 0], V[i, 1]-A[b, 1], V[i, 2]-A[b, 2]; r = R[b]; a, c, d = N[i, 0], N[i, 1], N[i, 2]
            q0 += w*(r[0, 0]*x + r[0, 1]*y + r[0, 2]*z + B[b, 0]); q1 += w*(r[1, 0]*x + r[1, 1]*y + r[1, 2]*z + B[b, 1]); q2 += w*(r[2, 0]*x + r[2, 1]*y + r[2, 2]*z + B[b, 2])
            m0 += w*(r[0, 0]*a + r[0, 1]*c + r[0, 2]*d); m1 += w*(r[1, 0]*a + r[1, 1]*c + r[1, 2]*d); m2 += w*(r[2, 0]*a + r[2, 1]*c + r[2, 2]*d)
        l = 1/np.sqrt(m0*m0 + m1*m1 + m2*m2 + 1e-12); Q[i, 0], Q[i, 1], Q[i, 2] = q0, q1, q2; M[i, 0], M[i, 1], M[i, 2] = m0*l, m1*l, m2*l
    return Q, M


class Hand:
    def __init__(self, step=.0019):
        d = cached("hand", _hand, step); self.d = d; self.v, self.n, self.w = d["v"].astype(np.float32), d["n"].astype(np.float32), d["w"].astype(np.float32)
    def mesh(self, side=1):
        d = self.d; v, n, f = d["v"].copy(), d["n"].copy(), d["f"]
        if side < 0: v[:, 1] *= -1; n[:, 1] *= -1; f = f[:, ::-1]
        return Mesh(v, f, d["v"]*4.0, d["part"], n)
    def pose(self, wrist, R, curl, spread=0.0, side=1, size=1.0):
        """curl: 5 numbers (thumb..little) or 5x3 joint angles; 0 is flat, 1 is a fist"""
        c = np.asarray(curl, float); c = np.broadcast_to(c, (5,)) if c.ndim < 2 else c; C = c if c.ndim == 2 else np.stack([c*1.35, c*1.7, c*1.05], 1)
        if c.ndim == 1: C[0] = [c[0]*.55, c[0]*.8, c[0]*.9]
        RR, A, B = [np.eye(3)], [np.zeros(3)], [np.zeros(3)]
        for i, (r, u, L, _) in enumerate(FING):
            u = unit(np.array(u, float)); p = np.array(r, float); q = p.copy()
            ax = unit(np.cross(u, [0, 0, -1.0])) if i else unit(np.cross(u, [.30, -.70, -.75]))      # fingers fold to the palm, the thumb folds across it
            X = rot([0, 0, 1], spread*((2 - i)*.10 if i else .35))
            for k in range(3): X = X @ rot(ax, C[i, k]); RR.append(X.copy()); A.append(p.copy()); B.append(q.copy()); p = p + u*L[k]; q = q + X @ (u*L[k])
        Q, M = skin_move(self.v, self.n, self.w, np.array(RR), np.array(A), np.array(B)); R = np.asarray(R, float)
        if side < 0: Q[:, 1] *= -1; M[:, 1] *= -1
        return ((Q*size) @ R.T + np.asarray(wrist)).astype(np.float32), (M @ R.T).astype(np.float32)


class Person:
    """Pose by intent: where the hips are, how the back bends, where hands and feet go."""
    def __init__(self, clothes=("shirt", "wrap", "cloth"), size=1.0):
        self.size = size; self.parts = {"body": cached("body", _body, .0062)}
        for c in clothes: self.parts[c] = cached(f"cloth-{c}", _shell, c, .0062)
        for d in self.parts.values(): d["v"], d["n"], d["w"] = (d[k].astype(np.float32) for k in ("v", "n", "w"))
    def meshes(self): return {k: Mesh(d["v"], d["f"], d.get("rest", d["v"]), d["part"], d["n"]) for k, d in self.parts.items()}
    def solve(self, hips, R, bend=(0, 0, 0), look=None, hands=None, feet=None, elbow=((-1, .3, -.6), (-1, -.3, -.6)), knee=((1, .15, 0), (1, -.15, 0)), foot_R=None, chest_twist=0.0):
        """bend = (forward, sideways, twist) of the back in radians; hands/feet = world positions for (left, right)"""
        s = self.size; R = np.asarray(R, float); X, P = {}, {}
        P["pelvis"] = np.asarray(hips, float); X["pelvis"] = R; b = lambda k: rot([0, 1, 0], bend[0]*k) @ rot([1, 0, 0], bend[1]*k) @ rot([0, 0, 1], bend[2]*k)
        off = lambda a, c, Rm: P[a] + Rm @ (J[c] - J[a])*s
        P["spine"] = off("pelvis", "spine", X["pelvis"]); X["spine"] = R @ b(.45); P["chest"] = off("spine", "chest", X["spine"]); X["chest"] = R @ b(1.0); P["neck"] = off("chest", "neck", X["chest"]); H = X["chest"] @ rot([0, 1, 0], -.35*bend[0])
        if look is not None:
            d = unit(np.asarray(look, float) - P["neck"]); u = X["chest"][:, 2]; y = unit(np.cross(u, d)); D = np.stack([d, y, np.cross(d, y)], -1); H = _limit(X["chest"], D, 1.15)
        X["neck"] = _half(X["chest"], H); P["head"] = off("neck", "head", X["neck"]); X["head"] = H; W = {}
        for i, k in enumerate("LR"):
            sg = 1 if k == "L" else -1; S = off("chest", f"sh{k}", X["chest"]); P[f"ua{k}"] = S; tgt = np.asarray(hands[i], float) if hands is not None and hands[i] is not None else S + X["chest"] @ np.array([.10, .10*sg, -.50])*s
            pol = X["chest"] @ np.asarray(elbow[i], float); E, T = two_bone(S, tgt, .285*s, .255*s, pol); d0 = np.array([0, sg, 0.0]); p0 = np.array([-1.0, 0, 0]); po = (E - S) - unit(T - S)*((E - S) @ unit(T - S)); po = po if np.linalg.norm(po) > 1e-4 else pol
            X[f"ua{k}"] = aim(d0, p0, E - S, po - unit(E - S)*(po @ unit(E - S))); X[f"fa{k}"] = aim(d0, p0, T - E, po - unit(T - E)*(po @ unit(T - E))); P[f"fa{k}"] = E; W[k] = (T, X[f"fa{k}"])
            Hh = off("pelvis", f"hp{k}", X["pelvis"]); P[f"th{k}"] = Hh; tgt = np.asarray(feet[i], float) if feet is not None and feet[i] is not None else Hh + R @ np.array([-.02, .02*sg, -.80])*s; a, c = np.linalg.norm(J["knL"] - J["hpL"])*s, np.linalg.norm(J["anL"] - J["knL"])*s
            pol = R @ np.asarray(knee[i], float); K, An = two_bone(Hh, tgt, a, c, pol); po = (K - Hh) - unit(An - Hh)*((K - Hh) @ unit(An - Hh)); po = po if np.linalg.norm(po) > 1e-4 else pol; x0 = np.array([1.0, 0, 0])
            X[f"th{k}"] = aim(J[f"kn{k}"] - J[f"hp{k}"], x0, K - Hh, po); X[f"sn{k}"] = aim(J[f"an{k}"] - J[f"kn{k}"], x0, An - K, po); P[f"sn{k}"] = K; P[f"ft{k}"] = An; X[f"ft{k}"] = np.asarray(foot_R[i], float) if foot_R is not None and foot_R[i] is not None else _half(X[f"sn{k}"], R)
        nm = [b[0] for b in BONES]; self.R = np.array([X[n]*s for n in nm]); self.B = np.array([P[n] for n in nm]); self.A = np.array([J[b[1]] for b in BONES]); self.P, self.X, self.wrists = P, X, W
        return self
    def pose(self): return {k: skin_move(d["v"], d["n"], d["w"], self.R, self.A, self.B) for k, d in self.parts.items()}


def _half(A, B):
    U, _, Vt = np.linalg.svd(A + B); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); return U @ D @ Vt
def _limit(A, B, mx):
    D = A.T @ B; a = np.arccos(np.clip((np.trace(D) - 1)/2, -1, 1))
    if a < 1e-4: return B
    ax = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]); return A @ rot(ax, min(a, mx))
