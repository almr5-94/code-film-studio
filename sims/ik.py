"""Inverse kinematics: say where the hand should be, get the shoulder and elbow that put it there."""
import numpy as np
from film.core import unit


def two_bone(root, target, a, b, pole):
    """Middle joint of a two-bone limb (lengths a, b) that reaches from root to target, bending towards pole."""
    root, target = np.asarray(root, float), np.asarray(target, float)
    d = target - root; L = np.linalg.norm(d); far = (a + b) * .9985
    if L > far: d = d * (far / L); L = far
    L = max(L, abs(a - b) * 1.02 + 1e-6); x = d / max(np.linalg.norm(d), 1e-9)
    p = np.asarray(pole, float); p = p - x * (p @ x); p = p / max(np.linalg.norm(p), 1e-9)
    c = (a * a + L * L - b * b) / (2 * a * L); s = np.sqrt(max(0.0, 1 - c * c))      # law of cosines
    return root + x * (a * c) + p * (a * s), root + x * L


def aim(d0, p0, d1, p1):
    """Rotation that carries direction d0 onto d1 while keeping the side p0 turned towards p1."""
    def fr(d, p):
        x = unit(d); z = unit(np.cross(x, p)); return np.stack([x, np.cross(z, x), z], -1)
    return fr(d1, p1) @ fr(d0, p0).T


def rot(axis, a):
    x, y, z = unit(np.asarray(axis, float)); c, s = np.cos(a), np.sin(a); C = 1 - c
    return np.array([[c + x*x*C, x*y*C - z*s, x*z*C + y*s], [y*x*C + z*s, c + y*y*C, y*z*C - x*s], [z*x*C - y*s, z*y*C + x*s, c + z*z*C]])


def fabrik(P, target, L, it=12):
    """Reach with a chain of many joints (fingers, tentacles, necks)."""
    P = np.array(P, float); r = P[0].copy()
    for _ in range(it):
        P[-1] = target
        for i in range(len(P) - 2, -1, -1): P[i] = P[i+1] + unit(P[i] - P[i+1]) * L[i]
        P[0] = r
        for i in range(1, len(P)): P[i] = P[i-1] + unit(P[i] - P[i-1]) * L[i-1]
    return P
