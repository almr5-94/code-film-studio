"""The dry-land crafts and the studio itself, each held to one promise."""
import os
import numpy as np
import pytest
from sims import bodies, dunes, grow, sand, wind


def test_no_slope_is_steeper_than_sand_can_hold():
    H = dunes.dunes(96, rounds=40, seed=2); step = max(np.abs(H - np.roll(H, 1, a)).max() for a in (0, 1)); assert step <= 3 and H.std() > 1          # and dunes have formed


def test_dune_building_neither_makes_nor_loses_sand():
    g = np.random.default_rng(1); H = np.floor(g.uniform(3, 7, (64, 64))); before = H.sum(); dunes.blow(H, 60000, 5, 2.0, .8, .6, .4, 1); assert H.sum() == before


def test_grains_travel_with_the_wind_and_never_sink():
    P, V = sand.blown(800, ((-.4, -.4), (.4, .4)), 1.0, 24, along=(1, 0)); assert P[..., 2].min() >= 0 and V[-1][:, 0].mean() > .05 and abs(V[-1][:, 1].mean()) < .05


def test_roots_reach_the_water_and_stay_in_one_piece():
    G = grow.Growth((0, 0, 0), grow.cone(200, (0, 0, -.02), .3, .12, 1), .006, .08, .010, lean=(0, 0, -.2)); link = np.linalg.norm(G.P[1:] - G.P[G.up[1:]], axis=1); assert np.isfinite(G.used).mean() > .9 and np.allclose(link, .006, atol=1e-9) and G.thick[0] == G.thick.max()


def test_a_gust_reaches_the_far_leaf_later():
    puff = lambda t: np.exp(-((np.asarray(t) - 1.0) / .12) ** 2); X = wind.sway(np.array([0., .5]), np.array([1.5, 1.5]), 3, 48, puff, flutter=0)[:, :, 0]; assert .4 < (X[:, 1].argmax() - X[:, 0].argmax()) / 48 < .6


def test_a_dropped_body_comes_to_rest_on_the_ground():
    b = bodies.Bodies([(-.01, 0, 0), (.01, 0, 0)], [.008, .008], [(0, 0, 1.)], [(0, .5, 0, .866)], ground=lambda x, y: .05 * x, area=((-1, -1), (1, 1))); X, Q = b.bake(2.5, 60, [0], sub=30, roll=60.); assert np.linalg.norm(X[-1] - X[-10]) < 2e-3 and .003 < X[-1, 0, 2] - .05 * X[-1, 0, 0] < .012


def test_palm_keeps_its_leaves_as_it_grows():
    from models.palm import Palm
    p = Palm(); a, b = (p.at(n)[0].v for n in (90.0, 90.02)); assert a.shape == b.shape and np.linalg.norm(a - b, axis=1).max() < .06


def test_looks_must_describe_the_same_things():
    from film.looks import light, GOLDEN, NIGHT
    f = light((0, GOLDEN), (2, NIGHT)); assert NIGHT["exposure"] > f(1.0)["exposure"] > GOLDEN["exposure"]
    with pytest.raises(AssertionError): light((0, GOLDEN), (1, dict(exposure=1.)))


def test_every_surface_is_in_the_catalogue(capsys):
    from film.crafts import show
    show("dune"); out = capsys.readouterr().out; assert "Desert(" in out and "not described yet" not in out


@pytest.mark.parametrize("world", ["land", "sea", "micro", "table"])
def test_a_new_film_starts_complete(world, tmp_path, monkeypatch):
    from film import start
    monkeypatch.setattr(start, "HOME", str(tmp_path)); start.start("fresh", world, None, 12); s = open(tmp_path / "films/fresh/film.py").read(); compile(s, "film.py", "exec"); compile(open(tmp_path / "films/fresh/sound.py").read(), "sound.py", "exec"); assert "{" not in s.split("class Film")[0] and os.path.exists(tmp_path / "films/fresh/STORY.md")
    with pytest.raises(SystemExit): start.start("fresh", world)


@pytest.mark.parametrize("name", ["the_pearl", "the_date"])
def test_finished_films_name_real_code(name):
    import importlib
    from compose.reel import source
    M = importlib.import_module(f"films.{name}.film"); assert len(M.CHAPTERS) == len(M.NOTES)
    for _, _, path, fn in M.CHAPTERS: assert len(source(path, fn)[0]) > 5


@pytest.mark.parametrize("size", [.8, .02])
def test_every_video_comes_out_at_the_platform_level(size, tmp_path):
    import wave
    from audio.synth import SR, loudness
    from compose.cut import encoder, LOUD
    p, v = str(tmp_path / "a.wav"), str(tmp_path / "a.mp4"); x = size * np.sin(2 * np.pi * 440 * np.arange(SR * 4) / SR)
    with wave.open(p, "wb") as f: f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes((np.stack([x, x], 1) * 32767).astype("<i2").tobytes())
    e = encoder(v, 64, 64, 24, p); [e.stdin.write(bytes(64 * 64 * 3)) for _ in range(96)]; e.stdin.close(); assert e.wait() == 0 and abs(loudness(v) - LOUD) < .6


def test_a_film_kept_elsewhere_brings_its_own_crafts(tmp_path):
    """People's films are kept outside the studio; their code must still run and be shown under the picture."""
    import subprocess, sys
    from film.core import ROOT
    env = {**os.environ, "CODE_FILM_HOME": str(tmp_path)}; run = lambda *a: subprocess.run([sys.executable, *a], cwd=ROOT, env=env, capture_output=True, text=True); assert run("studio.py", "new", "away", "--world", "table", "--seconds", "8").returncode == 0
    (tmp_path / "films/away/crafts.py").write_text("def turn(a):\n    \"\"\"spin\"\"\"\n    b = a + 1\n    c = b * 2\n    d = c - a\n    e = d ** 2\n    return e\n")
    r = run("-c", "import films.away.film as M, films.the_date.film as D, films.away.crafts as K; from compose.reel import source; print(M.TITLE, D.TITLE, K.turn(1), len(source('films/away/crafts.py', 'turn')[0]), len(source('sims/sand.py', 'hop')[0]) > 5)"); assert r.returncode == 0 and r.stdout.strip().splitlines()[-1] == "Away The Date 9 7 True", r.stderr
    assert "away" in run("studio.py", "films").stdout and run("studio.py", "new", "away").returncode != 0


def test_arabic_lines_use_an_arabic_letter_shape():
    from PIL import Image, ImageDraw
    from compose.reel import font, wide_of, write, W
    sea = "\u0627\u0644\u0628\u062d\u0631"; assert "Arabic" in font("bold", 56, sea).path and wide_of("bold", 56, sea) < 400
    im = Image.new("L", (W, 120)); write(ImageDraw.Draw(im), 56, 10, sea, "bold", 56, 255); x = np.nonzero(np.asarray(im).any(0))[0]; assert x.min() > W / 2 and x.max() <= W - 50


def test_two_renders_that_need_the_same_thing_do_not_trip_over_each_other(tmp_path):
    import subprocess, sys
    from film.core import ROOT
    code = "import sys, time, numpy as np; from film.core import once\ndef make(): open(sys.argv[2], 'a').write('x'); time.sleep(.5); return dict(a=np.arange(200000))\nassert once(sys.argv[1], make)['a'].sum() == 19999900000"
    runs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path / "c/thing.npz"), str(tmp_path / "made")], cwd=ROOT) for _ in range(5)]
    assert [r.wait() for r in runs] == [0] * 5 and (tmp_path / "made").read_text() == "x"
