"""Light and air.  A look is a dictionary; `light` blends from one to the next as the film runs.

height, side   where the sun (or moon) stands, in degrees; side 0 is +x, 90 is +y
sun_c          its colour and strength         zenith, horizon, ground   colours of the sky and of light from below
exposure       brightness of the lens          haze      share of light lost per metre of dry air (0.001 = dusty)
stars          the night sky, 0 to 1           clouds    0 to 1
blur           lens opening: 0 everything sharp, 0.01 to 0.02 for close-ups
Under water add sig_a (colours the water swallows), sig_s (colours it scatters), ray_gain, caustic, fog_gain.
"""
import numpy as np
from film.timeline import keys

DAY = dict(exposure=.62, height=52., side=126., sun_c=(15., 13.6, 11.6), sun_size=.006, zenith=(.12, .25, .56), horizon=(.55, .68, .82), ground=(.22, .18, .13), haze=.0006, stars=0., clouds=.35, blur=0.)
GOLDEN = dict(DAY, exposure=.82, height=13., sun_c=(15., 8.6, 4.2), zenith=(.13, .20, .38), horizon=(.92, .60, .38), ground=(.20, .13, .08), haze=.0012, clouds=.5)
DAWN = dict(DAY, exposure=1.15, height=5., sun_c=(9., 4.6, 2.4), zenith=(.07, .11, .24), horizon=(.62, .38, .30), ground=(.10, .07, .05), haze=.0010, clouds=.4)
NIGHT = dict(DAY, exposure=1.7, height=38., sun_c=(.62, .86, 1.42), zenith=(.0045, .009, .030), horizon=(.016, .028, .066), ground=(.012, .014, .020), haze=.0004, stars=1.3, clouds=0.)
BURIED = dict(DAY, exposure=1.95, sun_c=(0., 0., 0.), zenith=(.034, .021, .012), horizon=(.034, .021, .012), ground=(.030, .018, .010), haze=.9, clouds=0.)
TABLE = dict(DAY, exposure=.9, height=40., sun_c=(5., 4.6, 4.2), zenith=(.35, .37, .40), horizon=(.55, .55, .55), ground=(.20, .19, .18), haze=0., clouds=0.)
REEF = dict(DAY, exposure=1.42, sun_c=(11.5, 10.2, 8.6), sun_size=.012, zenith=(.13, .26, .52), horizon=(.5, .66, .8), ground=(.05, .07, .08), haze=0., clouds=.8, sig_a=(.080, .035, .032), sig_s=(.015, .020, .024), hg=.62, fog_gain=1., ray_gain=1.9, caustic=1.)
OPEN_SEA = dict(REEF, exposure=1.55, sig_a=(.135, .050, .036), sig_s=(.018, .026, .034), ray_gain=1.8)


def light(*looks):
    """light((time, look), ...) -> function of time.  Every look must describe the same things."""
    names = sorted(set().union(*(l for _, l in looks))); short = [(t, [n for n in names if n not in l]) for t, l in looks]; bad = [s for s in short if s[1]]
    assert not bad, f"these looks leave something out: {bad}"
    size = {n: np.size(looks[0][1][n]) for n in names}; f = keys(*[(t, np.concatenate([np.atleast_1d(np.asarray(l[n], float)) for n in names])) for t, l in looks])
    def at(t):
        v = f(t); out, i = {}, 0
        for n in names: out[n] = v[i] if size[n] == 1 else v[i:i + size[n]]; i += size[n]
        return out
    return at


def lamps(view, target, dist, strength=1.0, key=(1., .90, .78), fill=(.55, .75, 1.), back=True):
    """three soft lamps that travel with the camera: for microscopic, buried and indoor worlds"""
    fw, rt, up = view["cam_z"], view["cam_x"], view["cam_y"]; q = 1 if back else -1; return [(target + dist * (fw * .9 * q + rt * a + up * b), .22 * dist, np.array(c) * strength * e * dist * dist) for a, b, c, e in ((1.0, .7, key, 26), (-1.1, .5, fill, 26), (.1, -1.0, fill, 12))]
