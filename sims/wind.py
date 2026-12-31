"""Wind through leaves: each one is a weight on a spring, and the gust reaches them one after another."""
import numpy as np
from numba import njit


def gust(seed=0, strength=1.0, calm=.35):
    """wind speed at time t: a steady part and gusts of several lengths that never quite repeat"""
    g = np.random.default_rng(seed); w = np.array([.11, .23, .41, .83, 1.7]) * 2 * np.pi * g.uniform(.85, 1.15, 5); a = np.array([.9, .8, .55, .3, .14]); p = g.uniform(0, 6.28, 5); return lambda t: strength * (calm + np.clip(np.tensordot(a, np.sin(np.multiply.outer(w, np.asarray(t, float)) + p.reshape((-1,) + (1,) * np.ndim(t))), 1) * .5 + .35, 0, None))


@njit(cache=True)
def ride(F, w, z, dt, sub):
    """Damped springs driven by F (frames, n, 2): stiffness from the natural pace w, drag from z."""
    T, n, k = F.shape; X = np.zeros((n, k)); V = np.zeros((n, k)); out = np.empty((T, n, k), np.float32); h = dt / sub
    for f in range(T):
        G = F[min(f + 1, T - 1)]
        for s in range(sub):
            u = s / sub
            for i in range(n):
                for c in range(k): a = w[i] * w[i] * ((F[f, i, c] * (1 - u) + G[i, c] * u) - X[i, c]) - 2 * z * w[i] * V[i, c]; V[i, c] += a * h; X[i, c] += V[i, c] * h
        out[f] = X
    return out


def sway(delay, pace, T, fps, wind, damp=.13, flutter=.35, seed=1, warm=3.0):
    """Bend of n leaves in every frame: [:, :, 0] with the wind, [:, :, 1] across it. delay: seconds until a gust reaches each leaf; pace: how many times a second it would swing on its own."""
    g = np.random.default_rng(seed); n = len(delay); t = np.arange(-int(warm * fps), int(T * fps) + 2) / fps; W = wind(t[:, None] - np.asarray(delay)[None]); ph = g.uniform(0, 6.28, (2, n)); side = W * flutter * np.sin(t[:, None] * np.asarray(pace) * 5.1 + ph[0]) * np.sin(t[:, None] * 1.3 + ph[1]); return ride(np.stack([W ** 1.5, side], -1), np.asarray(pace, float) * 2 * np.pi, damp, 1 / fps, 8)[int(warm * fps):]
