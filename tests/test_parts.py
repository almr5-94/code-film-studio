"""Each specialist part is held to the one promise the film depends on."""
import inspect, os
import numpy as np
import pytest
from sims import ik, flow, rope, spring, swim, fluid, shoal


def test_hand_reaches_its_target():
    g = np.random.default_rng(0)
    for _ in range(50):
        d = g.normal(size=3); d /= np.linalg.norm(d); goal = d * g.uniform(.15, .54); mid, end = ik.two_bone(np.zeros(3), goal, .30, .26, np.array([0, 1., .2]))[:2]
        assert np.linalg.norm(end - goal) < 1e-6 and abs(np.linalg.norm(mid) - .30) < 1e-6 and abs(np.linalg.norm(end - mid) - .26) < 1e-6


def test_current_never_squeezes_the_water():
    d = flow.Drift(8, np.array([10., 10, 10]), 5., 1.5, .8, seed=1); args = d.f; g = np.random.default_rng(2); far = np.array([99., 99, 99])
    for _ in range(20):
        u, J = np.zeros(3), np.zeros((3, 3)); flow.field(g.uniform(-4, 4, 3), .7, *args, far, np.zeros(3), 1.0, u, J); assert abs(np.trace(J)) < 1e-6 * max(np.abs(J).max(), 1)


def test_rope_keeps_its_length():
    r = rope.Rope((0, 0, 2.), (0, 0, -2.), 40, 1.0, 20.0, sea=0.0); r.bake(1.5, 24, {0: lambda t: np.array([.3 * np.sin(3 * t), 0, 2.])}); L = np.linalg.norm(np.diff(r.P[-1], axis=0), axis=1).sum(); assert abs(L - 4.0) < .08


def test_feeler_links_do_not_stretch():
    s = np.array([[0, 0, 0], [0, .1, 0], [0, .2, 0], [0, .3, 0.]]); P = spring.trail(lambda t: np.array([4 * t, 0, 0]), lambda t: np.eye(3), s, 1.0, 24); assert np.allclose(np.linalg.norm(np.diff(P[-1], axis=0), axis=1), .1, atol=1e-3)


def test_still_fish_is_the_modelled_fish():
    f = swim.Fish("sardine", 1.0, .012); v, _ = f.still(0.0, 0.0); assert np.abs(np.ptp(v, axis=0) - np.ptp(f.mesh().v, axis=0)).max() < .01


def test_shoal_flees_the_hunter():
    kw = dict(centre=(0, 0, 0), radius=(.8, .8, .5), seed=3); go = lambda h: (lambda s: (s.bake(1.0, 24, h), s.o[0][-1])[1])(shoal.Shoal(120, **kw)); calm, scared = go(lambda t: np.array([99., 0, 0])), go(lambda t: np.array([-2 + 2.5 * t, 0, 0])); assert np.linalg.norm(scared - [.5, 0, 0], axis=1).min() > np.linalg.norm(calm - [.5, 0, 0], axis=1).min() + .1


def test_calm_water_stays_calm():
    s = fluid.Splash((.8, .8, .8), .4, .05, seed=1).run(.5, 24, lambda t: np.array([[9., 9, 9, 9, 9, 9.1, .01, 0, 0, 0]])); assert abs(np.median(s.frames[-1][2]) - np.median(s.frames[0][2])) <= .051 and np.linalg.norm(s.V, axis=1).mean() < .35


def test_chapters_point_at_real_code():
    from compose.reel import source
    from films.the_pearl import film as M
    assert len(M.CHAPTERS) == len(M.NOTES) == 11
    for _, _, path, name in M.CHAPTERS: lines, _ = source(path, name); assert len(lines) > 5


def test_camera_never_jumps():
    from films.the_pearl import film as M
    c = M.Film.__new__(M.Film).camera(); T = np.arange(0, M.LENGTH, 1 / 96)
    q = [c.at(t) for t in T]; step = np.array([np.linalg.norm(b[0] - a[0]) / min(a[2], b[2]) for a, b in zip(q, q[1:])]); assert step.max() < .30, (T[step.argmax()], step.max())


@pytest.mark.skipif(not os.path.exists("build/libcodefilm.so"), reason="renderer not built")
def test_renderer_draws_a_lit_ball():
    from film.core import Renderer, look, xform
    from models.oyster import pearl
    r = Renderer(160, 90); r.mesh("b", pearl(1.0, 12)); r.material("m", "plain", base=(.8, .2, .2)); r.begin(); r.put("b", "m", xform()); r.scene(**look((0, -4, 1), (0, 0, 0), fov=40)); r.clear(); r.shoot(16, 1); p = r.picture()
    assert np.isfinite(p).all() and p[45, 80, 0] > p[45, 80, 2] * 1.5 and p[45, 80].max() > .02


def test_pops_finds_an_object_that_appears_from_nowhere():
    from film.pops import scores
    y, x = np.mgrid[:90, :160]; film = np.stack([128 + 60 * np.sin((x + 2 * i) / 9) * np.cos(y / 11) for i in range(30)])
    assert scores(film).max() < .5                          # a steady move is quiet
    film[17:, 50:80, 40:110] = 230
    s = scores(film); assert s.argmax() == 17 and s[17] > .5
