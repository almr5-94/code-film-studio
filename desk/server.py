"""The desk on a page: describe a film, follow it, watch it and have it made. Start it with bin/desk."""

from __future__ import annotations

import argparse
import asyncio
import threading
import webbrowser
from pathlib import Path
from typing import Any, Callable, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from desk.films import CodeFilmError, CodeFilms

WEB = Path(__file__).resolve().parent / "web"
HERE = ("127.0.0.1", "localhost", "[::1]")


class NewFilm(BaseModel):
    title: str = Field(max_length=80)
    wish: str = Field(max_length=8000)
    seconds: Optional[float] = Field(default=None, ge=8, le=60)


class Change(BaseModel):
    wish: str = Field(max_length=8000)


def create_app(films: Optional[CodeFilms] = None, names: tuple[str, ...] = HERE) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    films = films or CodeFilms()

    @app.middleware("http")
    async def only_this_page(request: Request, go_on: Callable[..., Any]) -> Any:
        """The desk starts programs on this computer, so another website open in the same browser must not be able to use it."""
        host, origin = request.headers.get("host", ""), request.headers.get("origin")
        name = host if host.endswith("]") else host.rsplit(":", 1)[0]
        if name not in names or (origin and origin.split("://", 1)[-1] != host):
            return JSONResponse({"detail": "Open the desk at the address it was started on."}, status_code=403)
        return await go_on(request)

    async def call(fn: Callable[..., Any], *args: Any) -> Any:
        try:
            return await asyncio.to_thread(fn, *args)
        except CodeFilmError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc

    @app.get("/api/films")
    async def all_films() -> dict[str, Any]:
        return {"films": await call(films.list), "problem": await call(films.ready)}

    @app.post("/api/films", status_code=202)
    async def new_film(body: NewFilm) -> dict[str, Any]:
        return await call(films.start, body.title, body.wish, body.seconds)

    @app.get("/api/films/{film}")
    async def one_film(film: str) -> dict[str, Any]:
        return await call(films.info, film)

    @app.delete("/api/films/{film}")
    async def remove_film(film: str) -> dict[str, bool]:
        await call(films.remove, film)
        return {"ok": True}

    @app.post("/api/films/{film}/change", status_code=202)
    async def change_film(film: str, body: Change) -> dict[str, Any]:
        return await call(films.change, film, body.wish)

    @app.post("/api/films/{film}/carry-on", status_code=202)
    async def carry_on(film: str) -> dict[str, Any]:
        return await call(films.carry_on, film)

    @app.post("/api/films/{film}/make", status_code=202)
    async def make_film(film: str) -> dict[str, Any]:
        return await call(films.make, film)

    @app.post("/api/films/{film}/stop")
    async def stop_film(film: str) -> dict[str, Any]:
        return await call(films.stop, film)

    @app.get("/api/films/{film}/poster")
    async def poster(film: str) -> FileResponse:
        return FileResponse(await call(films.poster, film), headers={"Cache-Control": "no-cache"})

    @app.get("/api/films/{film}/files/{which}")
    async def film_file(film: str, which: str, download: bool = False) -> FileResponse:
        path = await call(films.file, film, which)
        return FileResponse(path, filename=path.name if download else None, headers={"Cache-Control": "no-cache"})

    @app.api_route("/api/{rest:path}", methods=["GET", "POST", "DELETE"])
    async def no_such_thing(rest: str) -> None:
        raise HTTPException(status_code=404, detail="There is no such thing here.")

    app.mount("/", StaticFiles(directory=WEB, html=True))
    return app


def main() -> None:
    ask = argparse.ArgumentParser(description="Opens the film desk in your browser.")
    ask.add_argument("--port", type=int, default=8795)
    ask.add_argument("--name", action="append", default=[], help="another name this computer is reached by, when you put the desk behind your own private address")
    ask.add_argument("--no-browser", action="store_true")
    a = ask.parse_args()
    address = f"http://127.0.0.1:{a.port}"
    print(f"The desk is at {address}   (Ctrl+C closes it)", flush=True)
    if not a.no_browser:
        threading.Timer(1.5, webbrowser.open, [address]).start()
    uvicorn.run(create_app(names=(*HERE, *a.name)), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
