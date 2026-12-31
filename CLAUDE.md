# Code Film Studio: how this studio works

This folder makes one kind of thing: short films drawn, animated, simulated and scored entirely by code. One unbroken camera move travels through subjects of very different sizes, every subject is moved by a real simulation, and the vertical version shows the working code under the picture.

When someone gives an idea ("make one about coffee", "a film for a clinic", "from a grain of salt to the sea"), the job is the finished film: story, code, sound, checks, both videos. Not a plan and not a template.

## Rules of the house

- **Only code.** No AI video, no AI pictures, no stock footage, no downloaded models, textures or recordings. If a shape, surface, movement or sound is missing, write it.
- **Original.** Never copy another film's story, code, title or logo.
- **One shot.** No cuts. The end melts into the beginning so it loops.
- **Every film stands alone.** Take crafts from `sims/` and `models/`; do not reuse another film's story, camera or colours.
- **Generated pictures are never deleted.** `--fresh` moves old frames to `components/`.
- **The graphics card is shared.** If the studio says it is busy, wait or ask. Never stop someone else's program.

## Two places

This folder is the studio, shared by every film. People's films are kept apart from it, in `my_films/` (or wherever `CODE_FILM_HOME` says; `bin/film` and the desk both use it). `bin/desk` opens a page that shows what is there: a film written here from the command line appears on it, and the other way round.

A film may only change its own folder. New simulations and models for one film go in that folder's `crafts.py`, named `films/<name>/crafts.py` in `CHAPTERS`. When one proves useful to other films, move it to `sims/` or `models/` as a change to the studio itself, with a test.

In the steps below `film` stands for `bin/film`.

## Making a film

1. **Find the story** ([docs/STORY.md](docs/STORY.md)). Read the idea, look up the real sizes and behaviour of the subjects, and settle the chain: what hands the camera from one subject to the next, and how the last picture becomes the first. Ask only what cannot be decided well alone, usually nothing. Write `films/<name>/STORY.md`.
2. **Start it.** `film new <name> --world land|sea|micro|table --title "..." --seconds 25`. It already renders, sounds and loops.
3. **See what exists.** `film crafts [word]` lists every simulation, model, surface and light with its settings.
4. **Block it.** Camera and rough shapes first. Judge with `film sheet <name>`, the whole film on one page.
5. **Write the missing crafts.** A film should bring at least two the studio did not have. They go in the film's own `crafts.py`, written so that any film could use them ([docs/CRAFTS.md](docs/CRAFTS.md)).
6. **Light it** ([docs/LIGHT.md](docs/LIGHT.md)), **score it** ([docs/SOUND.md](docs/SOUND.md)).
7. **Draft it.** `film draft <name>`, then `film check <name>`. Look at the page, look at every moment the check lists, fix, repeat ([docs/JUDGING.md](docs/JUDGING.md)).
8. **Finish it.** `film stills <name> ... --full` on the hardest moments, then `film make <name>` in the background: about 1 to 5 seconds a frame.
9. **Judge the finished film** the same way, then hand over `my_films/out/<name>/<name>-wide.mp4` and `<name>-vertical.mp4`.

A film is not done until `check` ends with `0 to fix` and every moment it lists has been looked at.

## Where things are

| Folder | Holds |
|---|---|
| `films/<name>/` | one film: `STORY.md`, `film.py` (what is there and where the camera is), `sound.py`, `crafts.py` (movements and things made for it) |
| `sims/` | movement: water, wind, sand, dunes, growth, shoals, ropes, limbs, falling bodies, swimming |
| `models/` | things: people, fish, palm, dhow, reef, oyster, plankton, and `sdf.py` for sculpting new ones |
| `film/` | the stage, the camera and time tools, light, the starter, the checks |
| `audio/synth.py` | the instruments and the mixing desk |
| `compose/` | the wide and vertical edits |
| `engine/` | the renderer (`make -C engine` after changing it) |
| `bin/` | `film`, the command; `desk`, the page in the browser; `setup`, which gets a computer ready |
| `desk/` | that page: `films.py` (the jobs), `server.py`, `ui/` (its source; `npm install && npm run build` there rebuilds `web/`) |
| `my_films/out/<name>/` | what a film produced |

Worked examples: `films/the_pearl` (sea, animals, people, boat; written before the stage existed, so it does by hand what `film/stage.py` now does) and `films/the_date` (land, growth, night and day; the one to copy the structure from).

After changing a shared part, run `.venv/bin/python -m pytest -q tests`.
