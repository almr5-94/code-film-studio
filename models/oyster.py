"""The pearl oyster (Pinctada radiata, the Gulf's own) and what is inside it.  Units: metres, about 8 cm across.
The hinge lies along x at y = 0; the shell opens towards +y; the lower valve bulges down."""
import numpy as np
from film.core import Mesh
from models.sdf import *


def _outline(a):   # radius from the middle of the shell; flat along the hinge
    r = .038 * (1 + .05 * np.sin(2 * a + .6) + .025 * np.sin(5 * a)); s = np.sin(a); return np.minimum(r, np.where(s < -.55, .0235 / np.maximum(-s, 1e-6), 9))


def valve(up=1, seed=0, frill=True):
    n, m = 90, 200; u = np.linspace(0, 1, n)[:, None]; a = np.linspace(0, 2 * np.pi, m)[None]; g = np.random.default_rng(seed); r = _outline(a) * u; x, y = r * np.cos(a), r * np.sin(a)
    deep = .0125 if up > 0 else .0165; z = deep * (1 - u ** 2.6) ** .9; k = np.random.default_rng(seed).uniform(0, 6, 8)
    ridge = .0011 * (np.mod(u * 9 + .25 * np.sin(a * 5 + k[0]) + .15 * np.sin(a * 11 + k[1]), 1.0)) * np.clip(u * 3, 0, 1) + .0006 * np.sin(a * 23 + k[2] + 6 * u) * u; rim = u ** 14
    rag = 1 + (.030 * np.sin(a * 11 + k[3] + 1.5 * np.sin(a * 4)) * np.sin(a * 5 + k[4]) + .014 * np.sin(a * 37 + k[5] + 2 * np.sin(a * 6 + k[6]))) * rim * (np.sin(a) > -.5)
    out = np.stack([x * rag, y * rag, up * (z + ridge * (1 if frill else 0)) + 0 * a], -1); inn = np.stack([x * .985, y * .985, up * (z - .0013 - .0008 * u) + .0002 * np.sin(a * 9 + u * 14)], -1)
    ro = np.concatenate([out * [1, 1, 0], np.zeros(out.shape[:2] + (1,))], -1); ri = np.concatenate([inn, np.zeros(inn.shape[:2] + (1,))], -1)
    lip = np.stack([out[-1], inn[-1]]); A, B = out if up < 0 else out[:, ::-1], inn[:, ::-1] if up < 0 else inn
    return sheet(A, 0, ro if up < 0 else ro[:, ::-1]), Mesh.join([sheet(B, 0, ri[:, ::-1] if up < 0 else ri), sheet(lip if up > 0 else lip[::-1], 0)])


def meat(seed=1):
    """the soft body lying in the lower valve: a frilled mantle around a smoother middle"""
    n, m = 60, 220; u = np.linspace(0, 1, n)[:, None]; a = np.linspace(0, 2 * np.pi, m)[None]; r = _outline(a) * .86 * u; x, y = r * np.cos(a), r * np.sin(a); base = -.0165 * (1 - (.86 * u) ** 2.6) ** .9 + .0016
    puff = .0078 * np.exp(-((x + .006) ** 2 + (y + .003) ** 2) / .00016) + .0035 * np.exp(-((u - .80) / .09) ** 2) * (1 + .16 * np.sin(a * 13 + np.sin(a * 5)) + .10 * np.sin(a * 29 + 2 * np.sin(a * 3))) + .00035 * np.sin(x * 260 + 2 * np.sin(y * 210)) * np.sin(y * 330 + 1); nest = -.0040 * np.exp(-((x - .010) ** 2 + (y - .007) ** 2) / .00003); g = np.stack([x, y, base + puff + nest], -1)
    return sheet(g, 0)


def pearl(r=.0052, n=64):
    th, ph = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n), indexing="ij"); d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1); return Mesh((d * r).reshape(-1, 3), sheet(d).f, d.reshape(-1, 3), n=d.reshape(-1, 3))
