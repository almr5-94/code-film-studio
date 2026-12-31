"""Secondary motion: soft parts that arrive late.

A feeler, a whisker or a loose cloth end is a chain of hinges.  Each hinge is pulled back to its resting
angle by a spring, slowed by the water, and dragged by whatever its parent just did.  Nothing here is
keyframed: when the body darts, the feelers fold back and spring open again by themselves.
"""
import math
import numpy as np
from numba import njit


@njit(fastmath=True, cache=True)
def chain_step(P, V, root, dirs, L, stiff, drag, wind, dt):
    """P, V: nodes (m, 3). dirs: resting direction of every link in world space. wind: water velocity."""
    m = len(P); O = P.copy()
    for c in range(3): P[0, c] = root[c]
    for i in range(1, m):
        k = stiff * (1 - .72 * i / m)
        for c in range(3):
            rest = P[i-1, c] + dirs[i-1, c] * L[i-1]
            V[i, c] += dt * (k * (rest - P[i, c]) - drag * (V[i, c] - wind[c]))
            P[i, c] += dt * V[i, c]
        d = math.sqrt((P[i, 0]-P[i-1, 0])**2 + (P[i, 1]-P[i-1, 1])**2 + (P[i, 2]-P[i-1, 2])**2) + 1e-12
        for c in range(3): P[i, c] = P[i-1, c] + (P[i, c] - P[i-1, c]) * L[i-1] / d
    for i in range(m):
        for c in range(3): V[i, c] = (P[i, c] - O[i, c]) / dt


def trail(root_at, frame_at, shape, T, fps, stiff=900., drag=14., sub=16, wind=(0, 0, 0)):
    """Bake a chain. shape: nodes in the body's own frame; root_at(t), frame_at(t) -> 3x3 with body axes as columns."""
    S = np.asarray(shape, float); D = np.diff(S, axis=0); L = np.linalg.norm(D, axis=1); D = D / L[:, None]
    P = S @ frame_at(0.).T + root_at(0.); V = np.zeros_like(P); out = []; w = np.asarray(wind, float)
    for k in range(int(T * fps) + 2):
        out.append(P.copy())
        for s in range(sub):
            t = (k + (s + 1) / sub) / fps; R = frame_at(t)
            chain_step(P, V, np.asarray(root_at(t) + R @ S[0], float), D @ R.T, L, stiff, drag, w, 1 / fps / sub)
    return np.stack(out)
