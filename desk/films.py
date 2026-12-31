"""The desk's jobs: describe a film, watch it being written, then have it made.

The studio (renderer, simulations, models, sound, guides) is the folder above this one. People's films are
kept apart from it, in ``my_films/`` or wherever CODE_FILM_HOME says:

    films/<id>/   film.py, sound.py, STORY.md, crafts.py, and studio.json (what was asked, and when)
    out/<id>/     the finished pictures, sound and videos; job.json is the work under way
    components/   earlier pictures, never deleted
    removed/      films taken off the desk, kept whole
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

STUDIO = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("CODE_FILM_HOME") or STUDIO / "my_films").resolve()
LEAD = 14  # pictures before the first second, which the ending melts into
VIDEOS = {"wide": "{id}-wide.mp4", "vertical": "{id}-vertical.mp4"}
AGENT_SECONDS = 3 * 3600

BRIEF = """You make one short film, drawn entirely by code, for a person who described it in Code Film Studio. They may not know code, and they are watching a small line on their screen that shows the last sentence you wrote.

Begin by reading {studio}/CLAUDE.md, the guides in {studio}/docs, and {studio}/films/the_date, which is the example to learn the structure from. That manual is how the studio works. A few things are different here, because several people's films share one studio:

- Your film is the folder {film}. Write only there. The studio's own files are shared by every film, so read them and leave them alone. New simulations and models go in crafts.py in your film's folder; name them "films/{id}/crafts.py" in CHAPTERS and import them with "from films.{id}.crafts import ...".
- The command is `film`, from any folder: film new {id} --world land|sea|micro|table --title "..." --seconds N, film crafts [word], film stills {id} 3 7.5, film sheet {id}, film draft {id}, film check {id}. Run them one at a time and wait for each. A draft takes a few minutes, and longer when another film is using the graphics card.
- What they make is in {out}: sheet.jpg, stills/, and for the draft {out}-draft/. Look at the pictures with Read; they are the only way to know whether the film is good.
- Stop at the draft. The person watches it, asks for changes, and presses a button for the full-quality film.

You are finished when STORY.md is filled in, the draft is made from the final code, `film check {id}` ends with "0 to fix", and you have looked at the sheet and at every moment the check lists.

Titles, captions and notes in the film are in the language the person wrote in. Digits are always 0123456789.
Before each step write one short sentence saying what you are doing in the story's terms ("Growing the tree branch by branch"), in the person's language, with no file names or code words. At the end write two or three sentences: what the film shows, and anything you are not sure about, including that you cannot hear the sound."""


class CodeFilmError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def source_mark(folder: Path) -> str:
    """Changes when the pictures would change; the same rule as ``mark`` in the studio's own command."""
    h = hashlib.sha1()
    for p in sorted(folder.glob("*.py")):
        if p.name not in ("sound.py", "__init__.py"):
            h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()


def read_film(path: Path) -> dict[str, Any]:
    """Title, length and parts, read without running the film."""
    found: dict[str, Any] = {}
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return found
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        target = node.targets[0]
        names = target.elts if isinstance(target, ast.Tuple) else [target]
        values = node.value.elts if isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple) else [node.value]
        for name, value in zip(names, values):
            if isinstance(name, ast.Name) and name.id in ("TITLE", "TAGLINE", "FPS", "LENGTH", "CHAPTERS", "NOTES"):
                try:
                    found[name.id] = ast.literal_eval(value)
                except ValueError:
                    pass
    return found


def _alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # a finished child that nobody collected yet still answers to its number
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return True


def write_with_claude(films: "CodeFilms", film: str, ask: str) -> Iterator[subprocess.Popen]:
    """One film written by ``claude -p`` on the subscription login; never a paid key. Yields the process, then its words."""
    claude = shutil.which("claude")
    if not claude:
        raise CodeFilmError("Claude is not installed on this computer.", 503)
    folder = films.folder(film)
    env = {k: v for k, v in films.env().items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    env.update(PATH=f"{STUDIO / 'bin'}:{env.get('PATH', '')}", BASH_DEFAULT_TIMEOUT_MS="1800000", BASH_MAX_TIMEOUT_MS="3600000")
    may = [f"Read(/{STUDIO}/**)", f"Read(/{films.home}/**)", f"Edit(/{folder}/**)", f"Write(/{folder}/**)", "Glob", "Grep"]
    may += [f"Bash(film {what}:*)" for what in ("new", "films", "crafts", "stills", "sheet", "draft", "check")]
    yield subprocess.Popen(
        [claude, "-p", "--tools", "Read,Edit,Write,Glob,Grep,Bash", "--allowedTools", *may, "--setting-sources", "", "--strict-mcp-config",
         "--disable-slash-commands", "--no-session-persistence", "--add-dir", str(STUDIO), str(films.home / "out"),
         "--append-system-prompt", BRIEF.format(studio=STUDIO, film=folder, id=film, out=films.home / "out" / film),
         "--output-format", "stream-json", "--verbose", "--", ask],
        env=env, cwd=folder, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
    )


class CodeFilms:
    def __init__(self, home: Path = HOME, write: Callable[..., Any] = write_with_claude, studio: Path = STUDIO) -> None:
        self.home, self._write, self.studio = home, write, studio
        self._lock = threading.RLock()

    # ---- where things are
    def env(self) -> dict[str, str]:
        return {**os.environ, "CODE_FILM_HOME": str(self.home), "PYTHONUNBUFFERED": "1"}

    def folder(self, film: str) -> Path:
        if re.fullmatch(r"[a-z][a-z0-9_]{0,60}", film):
            for base in (self.home, self.studio):
                if (base / "films" / film).is_dir():
                    return base / "films" / film
        raise CodeFilmError("There is no such film.", 404)

    def _own(self, film: str) -> Path:
        folder = self.folder(film)
        if folder.is_relative_to(self.studio):
            raise CodeFilmError("This film came with the studio. Describe a new one to make your own.", 409)
        return folder

    def ready(self) -> Optional[str]:
        """Why films cannot be made on this computer, or nothing."""
        if not (self.studio / ".venv/bin/python").exists():
            return "The film studio is not set up on this computer yet. Run bin/setup once."
        if not shutil.which("nvidia-smi"):
            return "This computer has no NVIDIA graphics card, which the film studio draws with."
        return None

    # ---- reading
    def list(self) -> list[dict[str, Any]]:
        names = {p.name for base in (self.home, self.studio) for p in (base / "films").glob("*") if p.is_dir() and not p.name.startswith(("_", "."))}
        return sorted((self.info(n) for n in names), key=lambda f: (f["example"], -f["changed"]))

    def info(self, film: str) -> dict[str, Any]:
        folder = self.folder(film)
        made, asked = read_film(folder / "film.py"), self._asked(folder)
        out, need = self.home / "out", round(float(made.get("LENGTH", 0)) * float(made.get("FPS", 24))) + LEAD
        mark = source_mark(folder)
        story = folder / "STORY.md"
        versions = {}
        for kind, tag in (("finished", film), ("draft", f"{film}-draft")):
            files = {k: v.format(id=tag) for k, v in VIDEOS.items()}
            here = {k: int((out / tag / v).stat().st_mtime) for k, v in files.items() if (out / tag / v).is_file()}
            if len(here) == len(files):
                note = out / tag / "made-from"
                versions[kind] = {"at": max(here.values()), "current": not note.is_file() or note.read_text().strip() == mark}
        return {
            "id": film,
            "title": made.get("TITLE") or asked.get("title") or film,
            "tagline": made.get("TAGLINE", ""),
            "seconds": made.get("LENGTH") or asked.get("seconds"),
            "parts": [{"at": c[0], "title": c[1], "note": n} for c, n in zip(made.get("CHAPTERS") or [], made.get("NOTES") or [])],
            "example": folder.is_relative_to(self.studio),
            "wish": asked.get("wish", ""),
            "notes": asked.get("notes", []),
            "story": story.read_text(encoding="utf-8") if story.is_file() else "",
            "versions": versions,
            "sheet": int((out / film / "sheet.jpg").stat().st_mtime) if (out / film / "sheet.jpg").is_file() else None,
            "job": self._job(film, need),
            "changed": max([p.stat().st_mtime for p in folder.glob("*") if p.is_file()], default=0),
        }

    def file(self, film: str, which: str) -> Path:
        self.folder(film)
        kind, _, view = which.partition("-")
        tag = film if kind == "finished" else f"{film}-draft"
        if which == "sheet":
            path = self.home / "out" / film / "sheet.jpg"
        elif kind in ("finished", "draft") and view in VIDEOS:
            path = self.home / "out" / tag / VIDEOS[view].format(id=tag)
        else:
            raise CodeFilmError("There is no such file.", 404)
        if not path.is_file():
            raise CodeFilmError("This has not been made yet.", 404)
        return path

    def poster(self, film: str) -> Path:
        """One picture that stands for the film: from the video when there is one, else the page of moments."""
        for which in ("finished-wide", "draft-wide"):
            try:
                video = self.file(film, which)
            except CodeFilmError:
                continue
            picture = video.with_name("poster.jpg")
            if not picture.is_file() or picture.stat().st_mtime < video.stat().st_mtime:
                part = picture.with_name(f"poster-{secrets.token_hex(4)}.jpg")
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", "1", "-i", str(video), "-frames:v", "1", "-vf", "scale=960:-2", str(part)], check=True, timeout=60)
                part.replace(picture)
            return picture
        came_with = self.studio / "docs/pictures" / f"{film}-1.jpg"
        return came_with if came_with.is_file() else self.file(film, "sheet")

    # ---- what was asked
    @staticmethod
    def _asked(folder: Path) -> dict[str, Any]:
        try:
            return json.loads((folder / "studio.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _note(self, film: str, who: str, words: str) -> None:
        with self._lock:
            folder = self.folder(film)
            asked = self._asked(folder)
            asked.setdefault("notes", []).append({"who": who, "text": words, "at": int(time.time())})
            _save(folder / "studio.json", asked)

    # ---- work under way
    def _job_file(self, film: str) -> Path:
        return self.home / "out" / film / "job.json"

    def _job(self, film: str, need: int = 0) -> Optional[dict[str, Any]]:
        try:
            job = json.loads(self._job_file(film).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if job["state"] == "working" and not _alive(job.get("pid")) and time.time() - job["at"] > 20:
            job.update(state="stopped", error="")
        if job["state"] == "working" and need:
            job.update(self._pictures(film if job["kind"] == "finished" else f"{film}-draft", need, job["at"]))
        return {k: v for k, v in job.items() if k != "pid"}

    def _pictures(self, tag: str, need: int, since: float) -> dict[str, Any]:
        """How many pictures are drawn, and the seconds left at the pace of this run."""
        times = sorted(p.stat().st_mtime for p in (self.home / "out" / tag / "frames").glob("f_*.png"))
        new = [t for t in times if t >= since]
        if not new:
            return {}
        pace = (new[-1] - new[0]) / (len(new) - 1) if len(new) > 8 else None
        return {"drawn": len(times), "need": need, "left": round(pace * max(0, need - len(times))) if pace else None}

    def _working(self, film: str) -> bool:
        job = self._job(film)
        return bool(job and job["state"] == "working")

    def _begin(self, film: str, kind: str, run: Callable[[Callable[..., bool]], Optional[str]]) -> dict[str, Any]:
        if why := self.ready():
            raise CodeFilmError(why, 503)
        with self._lock:
            if self._working(film):
                raise CodeFilmError("This film is being worked on. Wait for it, or stop it first.", 409)
            path, run_id = self._job_file(film), secrets.token_hex(4)
            path.parent.mkdir(parents=True, exist_ok=True)
            job = {"run": run_id, "kind": kind, "state": "working", "at": time.time(), "said": "", "error": "", "pid": os.getpid()}
            _save(path, job)

        def tell(**new: Any) -> bool:
            with self._lock:
                try:
                    now = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    return False
                if now.get("run") != run_id or now["state"] != "working":
                    return False
                _save(path, {**now, **new})
                return True

        def work() -> None:
            try:
                error = run(tell)
                tell(state="failed" if error else "done", error=error or "")
            except Exception as exc:  # noqa: BLE001 - the person must see that it stopped
                tell(state="failed", error=str(exc) or "It stopped.")

        threading.Thread(target=work, daemon=True).start()
        return self.info(film)

    def start(self, title: str, wish: str, seconds: Optional[float] = None) -> dict[str, Any]:
        title, wish = title.strip(), wish.strip()
        if not title or not wish:
            raise CodeFilmError("Give the film a name and say what it is about.")
        if why := self.ready():
            raise CodeFilmError(why, 503)
        base = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:40]
        base = base if re.match(r"[a-z]", base) else f"film_{base}".strip("_")
        with self._lock:
            film, n = base, 1
            while any((b / "films" / film).exists() for b in (self.home, self.studio)):
                n += 1
                film = f"{base}_{n}"
            folder = self.home / "films" / film
            folder.mkdir(parents=True)
            _save(folder / "studio.json", {"title": title, "wish": wish, "seconds": seconds, "created": int(time.time()), "notes": []})
        length = f"about {seconds:g} seconds" if seconds else "the length that suits the story, between 20 and 50 seconds"
        return self._begin(film, "draft", lambda tell: self._have_written(
            film, f"Make this film. Its name is: {title}\nLength: {length}\nThe person says:\n{wish}", tell))

    def change(self, film: str, wish: str) -> dict[str, Any]:
        self._own(film)
        if not (wish := wish.strip()):
            raise CodeFilmError("Say what should change.")
        if self._working(film):
            raise CodeFilmError("This film is being worked on. Wait for it, or stop it first.", 409)
        first = self._asked(self.folder(film))
        self._note(film, "person", wish)
        return self._begin(film, "draft", lambda tell: self._have_written(
            film, f"This film exists. Read its STORY.md and its code, change what the person asks, keep the rest as it is, and make a new draft.\n"
            f"What the person first asked for:\n{first.get('title', '')}: {first.get('wish', '')}\nWhat they want now:\n{wish}", tell))

    def carry_on(self, film: str) -> dict[str, Any]:
        """Pick up a film whose writing was stopped or failed."""
        asked = self._asked(self._own(film))
        last = next((n["text"] for n in reversed(asked.get("notes", [])) if n["who"] == "person"), "")
        return self._begin(film, "draft", lambda tell: self._have_written(
            film, f"The work on this film was interrupted. See what is already in its folder and finish it.\nIts name is: {asked.get('title', '')}\n"
            f"The person says:\n{asked.get('wish', '')}" + (f"\nTheir latest request:\n{last}" if last else ""), tell))

    def _have_written(self, film: str, ask: str, tell: Callable[..., bool]) -> Optional[str]:
        started = time.time()
        for proc in self._write(self, film, ask):
            if not tell(pid=proc.pid):  # stopped before it began
                _end(proc.pid)
            clock = threading.Timer(AGENT_SECONDS, _end, [proc.pid])
            clock.start()
            result: dict[str, Any] = {}
            rest = ""
            try:
                for line in proc.stdout:
                    with (self._job_file(film).with_name("writing.log")).open("a", encoding="utf-8") as log:
                        log.write(line)
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        rest = line.strip() or rest
                        continue
                    if event.get("type") == "assistant" and not event.get("parent_tool_use_id"):
                        words = " ".join(b["text"].strip() for b in event["message"]["content"] if b.get("type") == "text").strip()
                        if words:
                            tell(said=words[:600])
                    elif event.get("type") == "result":
                        result = event
                proc.wait()
            finally:
                clock.cancel()
            if result.get("is_error") or not result.get("result"):
                return f"Claude stopped before the film was ready: {str(result.get('result') or result.get('subtype') or rest or 'no reply')[:300]}"
            self._note(film, "studio", str(result["result"])[:4000])
        draft = self.info(film)["versions"].get("draft")
        if not draft or draft["at"] < int(started):
            return "Claude finished without a new draft to watch. Press Carry on, or say what you want in other words."
        return None

    def make(self, film: str) -> dict[str, Any]:
        """The full-quality film, wide and vertical."""
        folder = self.folder(film)
        if not (folder / "film.py").is_file():
            raise CodeFilmError("This film has not been written yet.", 409)
        return self._begin(film, "finished", lambda tell: self._have_made(film, tell))

    def _have_made(self, film: str, tell: Callable[..., bool]) -> Optional[str]:
        proc = subprocess.Popen([str(self.studio / ".venv/bin/python"), str(self.studio / "studio.py"), "make", film], env=self.env(), cwd=self.studio,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        if not tell(pid=proc.pid):
            _end(proc.pid)
        last = ""
        for line in proc.stdout:
            if line.strip():
                last = line.strip()
                tell(step="waiting" if last.startswith("waiting for another film") else "sound" if last.startswith("frames done")
                     else "videos" if last.startswith("sound done") else "vertical" if last.endswith("-wide.mp4") else "drawing")
        return None if proc.wait() == 0 else last or "The film could not be made."

    def stop(self, film: str) -> dict[str, Any]:
        self.folder(film)
        with self._lock:
            path = self._job_file(film)
            if self._working(film):
                job = json.loads(path.read_text(encoding="utf-8"))
                _save(path, {**job, "state": "stopped", "error": ""})
                if job["pid"] != os.getpid():
                    _end(job["pid"])
        return self.info(film)

    def remove(self, film: str) -> None:
        """Takes a film off the desk; its code, pictures and videos are kept in ``removed/``."""
        self._own(film)
        self.stop(film)
        aside = self.home / "removed" / f"{film}-{time.strftime('%Y%m%d-%H%M%S')}"
        aside.mkdir(parents=True)
        for part in (f"films/{film}", f"out/{film}", f"out/{film}-draft"):
            if (self.home / part).exists():
                (self.home / part).rename(aside / part.replace("/", "-"))


def _save(path: Path, data: dict[str, Any]) -> None:
    part = path.with_name(f".{path.name}-{secrets.token_hex(4)}")
    part.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    part.replace(path)


def _end(pid: int) -> None:
    """Stops the work and everything it started."""
    try:
        os.killpg(pid, signal.SIGTERM)
    except OSError:
        pass
