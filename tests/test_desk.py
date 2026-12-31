"""The desk's jobs and routes, with a small stand-in for the film studio and for Claude."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from desk import films as desk  # noqa: E402
from desk.films import CodeFilmError, CodeFilms  # noqa: E402
from desk.server import create_app  # noqa: E402

FILM = 'TITLE, TAGLINE, FPS, LENGTH = "{title}", "A line", 24, 1.0\nCHAPTERS = [(0.0, "One", "films/x/crafts.py", "turn"), (0.5, "Two", "sims/sand.py", "hop")]\nNOTES = ["first", "second"]\n'

# what `studio.py make` does, without a graphics card
STUDIO = """
import os, sys, time
home, film = os.environ["CODE_FILM_HOME"], sys.argv[2]
out = f"{home}/out/{film}"; os.makedirs(f"{out}/frames", exist_ok=True)
if os.path.exists(f"{home}/fail"): print("the scene has no light"); sys.exit(1)
for i in range(38): open(f"{out}/frames/f_{i:05d}.png", "w").close()
while os.path.exists(f"{home}/hold"): time.sleep(.05)
print("frames done 1s", flush=True)
for v in ("wide", "vertical"): open(f"{out}/{film}-{v}.mp4", "w").write(v)
"""

CLAUDE = """#!{python}
import json, os, sys, time
home = os.environ["CODE_FILM_HOME"]; film = os.path.basename(os.getcwd())
json.dump(dict(args=sys.argv[1:], keys=[k for k in os.environ if k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")]), open(home + "/asked.json", "w"))
say = lambda **e: print(json.dumps(e), flush=True)
say(type="assistant", message=dict(content=[dict(type="text", text="Growing the tree")]))
while os.path.exists(home + "/hold"): time.sleep(.05)
if os.path.exists(home + "/limit"): say(type="result", is_error=True, result="You've hit your limit"); sys.exit(1)
open("film.py", "w").write({film!r}); open("STORY.md", "w").write("# Story")
out = home + "/out/" + film + "-draft"; os.makedirs(out, exist_ok=True)
if not os.path.exists(home + "/no-draft"):
    for v in ("wide", "vertical"): open(f"{{out}}/{{film}}-draft-{{v}}.mp4", "w").write(v)
say(type="result", is_error=False, result="The film shows a tree.")
"""


@pytest.fixture
def films(tmp_path, monkeypatch):
    studio = tmp_path / "studio"
    (studio / ".venv/bin").mkdir(parents=True)
    (studio / ".venv/bin/python").symlink_to(sys.executable)
    (studio / "studio.py").write_text(STUDIO)
    (studio / "films/sample").mkdir(parents=True)
    (studio / "films/sample/film.py").write_text(FILM.format(title="Sample"))
    tools = tmp_path / "tools"
    tools.mkdir()
    for name, body in (("claude", CLAUDE.format(python=sys.executable, film=FILM.format(title="شجرة"))), ("nvidia-smi", "#!/bin/sh\n")):
        (tools / name).write_text(body)
        (tools / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}:{os.environ['PATH']}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-paid-key")
    made = CodeFilms(tmp_path / "my_films", studio=studio)
    made.home.mkdir(parents=True)
    return made


def until(films, film, *states, seconds=15):
    end = time.time() + seconds
    while time.time() < end:
        info = films.info(film)
        if info["job"]["state"] in states:
            return info
        time.sleep(0.03)
    raise AssertionError(films.info(film)["job"])


def test_a_film_goes_from_words_to_finished_videos(films):
    first = films.start("Date Palm", "a stone becomes a tree", 20)
    assert first["id"] == "date_palm" and first["title"] == "Date Palm"
    draft = until(films, "date_palm", "done", "failed")
    assert draft["job"]["state"] == "done" and draft["job"]["said"] == "Growing the tree"
    assert draft["title"] == "شجرة" and [p["title"] for p in draft["parts"]] == ["One", "Two"] and draft["story"] == "# Story"
    assert draft["versions"].keys() == {"draft"} and draft["notes"][-1] == {**draft["notes"][-1], "who": "studio", "text": "The film shows a tree."}

    films.make("date_palm")
    done = until(films, "date_palm", "done", "failed")
    assert done["versions"].keys() == {"draft", "finished"} and films.file("date_palm", "finished-vertical").read_text() == "vertical"


def test_claude_works_on_the_subscription_inside_the_films_own_folder(films):
    films.start("Tree", "a tree; $(touch hacked) --help")
    until(films, "tree", "done")
    asked = json.loads((films.home / "asked.json").read_text())
    args = asked["args"]
    assert asked["keys"] == []
    may = args[args.index("--allowedTools") + 1 : args.index("--setting-sources")]
    assert [m for m in may if m.startswith(("Edit", "Write"))] == [f"Edit(/{films.home}/films/tree/**)", f"Write(/{films.home}/films/tree/**)"]
    assert all(m.startswith("Bash(film ") for m in may if m.startswith("Bash")) and "Bash(film make:*)" not in may
    assert args[-2] == "--" and "$(touch hacked)" in args[-1]


def test_one_job_at_a_time_then_a_change_is_remembered(films):
    (films.home / "hold").touch()
    films.start("Tree", "a tree")
    with pytest.raises(CodeFilmError) as busy:
        films.change("tree", "end at night")
    assert busy.value.status == 409 and films.info("tree")["notes"] == []
    with pytest.raises(CodeFilmError):
        films.carry_on("tree")
    (films.home / "hold").unlink()
    until(films, "tree", "done")
    films.change("tree", "end at night")
    assert [n["text"] for n in until(films, "tree", "done")["notes"]] == ["The film shows a tree.", "end at night", "The film shows a tree."]
    assert (films.home / "out/tree/writing.log").read_text().count("Growing the tree") == 2  # what Claude did is kept, to look into later
    assert "end at night" in json.loads((films.home / "asked.json").read_text())["args"][-1]


@pytest.mark.parametrize("kind", ["draft", "finished"])
def test_stop_ends_the_work_and_it_can_carry_on(films, kind):
    if kind == "finished":
        films.start("Tree", "a tree")
        until(films, "tree", "done")
    (films.home / "hold").touch()
    films.make("tree") if kind == "finished" else films.start("Tree", "a tree")
    job = films.home / "out/tree/job.json"
    for _ in range(300):
        pid = json.loads(job.read_text())["pid"]
        if pid != os.getpid() and (kind == "draft" or films.info("tree")["job"].get("drawn") == 38):
            break
        time.sleep(0.02)
    assert pid != os.getpid()
    if kind == "finished":
        assert films.info("tree")["job"]["need"] == 38
    assert films.stop("tree")["job"]["state"] == "stopped"
    for _ in range(200):
        if not desk._alive(pid):
            break
        time.sleep(0.02)
    assert not desk._alive(pid)
    (films.home / "hold").unlink()
    films.make("tree") if kind == "finished" else films.carry_on("tree")
    assert until(films, "tree", "done", "failed")["job"]["state"] == "done"


def test_work_lost_in_a_restart_is_shown_as_stopped(films):
    films.start("Tree", "a tree")
    until(films, "tree", "done")
    gone = subprocess.Popen(["true"])
    gone.wait()
    path = films.home / "out/tree/job.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "state": "working", "pid": gone.pid, "at": time.time() - 60}))
    assert films.info("tree")["job"]["state"] == "stopped"


@pytest.mark.parametrize("cause,words", [("limit", "hit your limit"), ("no-draft", "without a new draft")])
def test_a_draft_that_did_not_arrive_says_why(films, cause, words):
    (films.home / cause).touch()
    films.start("Tree", "a tree")
    job = until(films, "tree", "done", "failed")["job"]
    assert job["state"] == "failed" and words in job["error"]


def test_a_finished_film_that_failed_says_why(films):
    films.start("Tree", "a tree")
    until(films, "tree", "done")
    (films.home / "fail").touch()
    films.make("tree")
    assert until(films, "tree", "done", "failed")["job"]["error"] == "the scene has no light"


def test_a_finished_film_is_out_of_date_once_its_pictures_change(films):
    films.start("Tree", "a tree")
    until(films, "tree", "done")
    films.make("tree")
    until(films, "tree", "done")
    folder, note = films.home / "films/tree", films.home / "out/tree/made-from"
    note.write_text(desk.source_mark(folder))
    (folder / "sound.py").write_text("louder = 1")
    assert films.info("tree")["versions"]["finished"]["current"]
    (folder / "crafts.py").write_text("bend = 1")
    assert not films.info("tree")["versions"]["finished"]["current"]


def test_the_desk_and_the_studio_agree_on_when_a_film_has_changed(films):
    """The studio writes the mark, the desk compares it: both must work it out the same way."""
    text = (desk.STUDIO / "studio.py").read_text()
    there: dict = {}
    folder = desk.STUDIO / "films/the_date"
    module = type("M", (), {"__file__": str(folder / "film.py")})
    exec("import glob, hashlib, os\n" + re.search(r"def mark\(name\):.*?\n\n", text, re.S).group(0),  # noqa: S102 - our own source
         there := {"importlib": type("I", (), {"import_module": staticmethod(lambda _: module)})})
    assert there["mark"]("the_date") == desk.source_mark(folder)


def test_taking_a_film_off_the_desk_keeps_all_of_it(films):
    films.start("Tree", "a tree")
    until(films, "tree", "done")
    films.remove("tree")
    assert [f["id"] for f in films.list()] == ["sample"]
    kept = {str(p.relative_to(films.home / "removed")).split("/", 1)[1] for p in (films.home / "removed").rglob("*") if p.is_file()}
    assert {"films-tree/film.py", "out-tree-draft/tree-draft-wide.mp4"} <= kept


def test_names_in_arabic_and_names_used_before_get_their_own_folder(films):
    a = films.start("نخلة", "شجرة")["id"]
    until(films, a, "done")
    b = films.start("نخلة 2", "شجرة")["id"]
    until(films, b, "done")
    c = films.start("Sample", "a tree")["id"]
    until(films, c, "done")
    assert (a, b, c) == ("film", "film_2", "sample_2")


def test_routes_refuse_what_they_should(films):
    web = TestClient(create_app(films), base_url="http://127.0.0.1:8795")
    listed = web.get("/api/films").json()
    assert listed["problem"] is None and listed["films"][0]["example"]
    assert web.post("/api/films/sample/change", json={"wish": "night"}).status_code == 409
    assert web.delete("/api/films/sample").status_code == 409 and (films.studio / "films/sample/film.py").exists()
    assert web.post("/api/films", json={"title": " ", "wish": "x"}).status_code == 400
    assert web.post("/api/films", json={"title": "x", "wish": "x", "seconds": 600}).status_code == 422
    for bad in ("..%2F..", "Sample", "nothing", "_x"):
        assert web.get(f"/api/films/{bad}").status_code == 404
    assert web.get("/api/films/sample/files/..%2F..%2Fjob.json").status_code == 404
    assert web.get("/api/films/sample/files/draft-wide").status_code == 404


def test_a_computer_without_the_studio_says_what_to_do(films):
    (films.studio / ".venv/bin/python").unlink()
    with pytest.raises(CodeFilmError) as why:
        films.start("Tree", "a tree")
    assert why.value.status == 503 and "bin/setup" in str(why.value) and not (films.home / "films").exists()


def test_the_films_that_came_with_the_studio_can_be_made_here(films):
    assert films.info("sample")["versions"] == {}
    (films.studio / "docs/pictures").mkdir(parents=True)
    (films.studio / "docs/pictures/sample-1.jpg").write_text("picture")
    assert films.poster("sample").read_text() == "picture"  # the desk has something to show before the film is made
    films.make("sample")
    assert until(films, "sample", "done", "failed")["versions"].keys() == {"finished"}
    assert sorted(p.name for p in (films.studio / "films/sample").iterdir()) == ["film.py"]


def test_another_website_cannot_use_the_desk(films):
    app = create_app(films)
    here = TestClient(app, base_url="http://127.0.0.1:8795")
    assert here.get("/api/films", headers={"Origin": "http://127.0.0.1:8795"}).status_code == 200
    assert here.post("/api/films/sample/make", headers={"Origin": "https://elsewhere.example"}).status_code == 403
    assert here.post("/api/films/sample/make", headers={"Origin": "null"}).status_code == 403
    assert TestClient(app, base_url="http://elsewhere.example:8795").get("/api/films").status_code == 403
    assert films.info("sample")["job"] is None
    assert here.get("/").status_code == 200 and "Code Film Studio" in here.get("/").text
