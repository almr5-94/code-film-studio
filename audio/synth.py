"""Sound made from arithmetic: a handful of small instruments and one mixing desk. No recordings are used."""
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve, sosfiltfilt
from numba import njit
SR = 48000


def tt(d): return np.arange(int(d * SR)) / SR
def noise(d, seed=0): return np.random.default_rng(seed).normal(size=int(d * SR))
def band(x, lo=None, hi=None, order=2):
    if lo and hi: s = butter(order, [lo, hi], "band", fs=SR, output="sos")
    elif lo: s = butter(order, lo, "high", fs=SR, output="sos")
    else: s = butter(order, hi, "low", fs=SR, output="sos")
    return sosfilt(s, x)
def env(d, a, r, hold=1.0, curve=2.0):
    t = tt(d); return np.clip(t / max(a, 1e-4), 0, 1) ** 1.5 * np.clip((d - t) / max(r, 1e-4), 0, 1) ** curve * hold
def curve(t, *kv): return np.interp(t, [k[0] for k in kv], [k[1] for k in kv])


@njit(cache=True)
def _sweep(x, f, q):
    """a resonant filter whose pitch can move on every sample; returns (low, band)"""
    lo = np.zeros(len(x)); bp = np.zeros(len(x)); a = b = 0.0
    for i in range(len(x)):
        g = np.tan(np.pi * min(f[i], 20000.) / 48000.); k = 1 / q; v = (x[i] - a - (g + k) * b) / (1 + g * (g + k)); y = b + g * v; b = y + g * v; z = a + g * y; a = z + g * y; lo[i] = z; bp[i] = y
    return lo, bp
def sweep(x, f, q=1.0): return _sweep(x, np.broadcast_to(np.asarray(f, float), x.shape).copy(), q)


@njit(cache=True)
def _pluck(n, p, bright, decay, seed_noise):
    m = int(p); fr = p - m; L = m + 2; buf = seed_noise[:L].copy(); out = np.zeros(n); i = 0; last = 0.0
    for k in range(n):
        a = buf[i]; b = buf[(i + 1) % L]; y = a + (b - a) * (1 - fr); last = decay * (bright * y + (1 - bright) * last); out[k] = y; buf[i] = last; i = (i + 1) % L
    return out
def pluck(freq, d=2.5, bright=.62, decay=.9965, seed=0):
    """a plucked gut string (Karplus-Strong), the body of an oud faked with two resonances"""
    g = np.random.default_rng(seed); e = g.uniform(-1, 1, 4096); e = band(e, hi=5200); x = _pluck(int(d * SR), SR / freq - .5, bright, decay, e); body = band(x, 90, 190) * .9 + band(x, 320, 620) * .5; return (x * .7 + body) * env(d, .001, .6)
def bell(freq, d=3.0, seed=0, soft=1.0):
    t = tt(d); r = [(1, 1, 1), (2.756, .45, .55), (5.404, .22, .33), (8.93, .10, .2)]; return sum(a * np.sin(2 * np.pi * freq * k * t + i) * np.exp(-t / (d * .3 * q)) for i, (k, a, q) in enumerate(r)) * np.clip(t / (.002 + .02 * soft), 0, 1)
def bubble(freq, d=.12, rise=.6, seed=0):
    """a bubble rings like a small bell whose pitch climbs as it leaves the water"""
    t = tt(d * 5); f = freq * (1 + rise * t / d); return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / d) * np.clip(t / .0015, 0, 1)
def thump(f0=95, f1=38, d=.7):
    t = tt(d); f = f1 + (f0 - f1) * np.exp(-t / .05); return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / (d * .28)) * np.clip(t / .002, 0, 1)
def pad(freqs, d, seed=0, rough=.0):
    t = tt(d); g = np.random.default_rng(seed); L = np.zeros(len(t)); R = np.zeros(len(t))
    for f in freqs:
        for k, a in ((1, 1.), (2, .34), (3, .16), (4, .07)):
            for ch in (L, R): ch += a / f ** .25 * np.sin(2 * np.pi * f * k * (1 + g.uniform(-.0022, .0022)) * t + g.uniform(0, 6.28)) * (1 + .25 * np.sin(2 * np.pi * g.uniform(.05, .22) * t + g.uniform(0, 6.28)))
    return np.stack([L, R])


class Desk:
    def __init__(self, length): self.n = int(length * SR); self.dry = np.zeros((2, self.n)); self.wet = np.zeros((2, self.n))
    def add(self, x, at, gain=1.0, pan=0.0, send=.25):
        x = np.asarray(x, float); x = np.stack([x * np.cos((pan + 1) * np.pi / 4), x * np.sin((pan + 1) * np.pi / 4)]) * 1.414 if x.ndim == 1 else x; i = int(at * SR); a, b = max(i, 0), min(i + x.shape[1], self.n)
        if b > a: s = x[:, a - i:b - i] * gain; self.dry[:, a:b] += s * (1 - send * .5); self.wet[:, a:b] += s * send
    def master(self, size=2.6, dark=3800, peak=.89):
        g = np.random.default_rng(1); t = tt(size); ir = np.stack([band(g.normal(size=len(t)), 120, dark) * np.exp(-t / (size * .24)) for _ in range(2)]); ir /= np.sqrt((ir ** 2).sum(1, keepdims=True)); w = np.stack([fftconvolve(self.wet[c], ir[c])[:self.n] for c in range(2)]); x = self.dry + w * .9; x = np.stack([band(c, 24) for c in x])
        lev = np.sqrt(np.maximum(sosfiltfilt(butter(1, 3, "low", fs=SR, output="sos"), (x ** 2).mean(0)), 1e-9)); x = x * (np.maximum(lev, .16) / .16) ** -.45; x = np.tanh(x * 1.5) / np.tanh(1.5); return x / np.abs(x).max() * peak


def loudness(path):
    """how loud a finished track is, in LUFS, the scale social platforms use"""
    import subprocess
    e = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-vn", "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr; return float(e.split("Summary:")[-1].split("I:")[1].split()[0])
