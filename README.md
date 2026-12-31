# Code Film Studio

A studio in a folder. It makes one kind of film: a single unbroken camera move, from the very small to the very large, in which everything on screen is modelled, moved, simulated, lit and scored by code. No camera, no 3D program, no stock footage, no recorded sound, no AI video.

| | | |
|---|---|---|
| ![The Pearl: under the microscope](docs/pictures/the_pearl-1.jpg) | ![The Pearl: the shoal](docs/pictures/the_pearl-2.jpg) | ![The Pearl: the boat](docs/pictures/the_pearl-3.jpg) |
| ![The Date: the stone in the sand](docs/pictures/the_date-1.jpg) | ![The Date: the palm](docs/pictures/the_date-2.jpg) | ![The Date: the fruit](docs/pictures/the_date-3.jpg) |

## Asking for a film

```bash
bin/desk
```

A page opens in your browser. Press **New film** and say what it is about. Claude writes the film, you watch a draft, ask for changes, then press one button for the finished film. The page is in English and Arabic, for day and night.

Or open this folder in [Claude Code](https://claude.com/claude-code) and say it there:

> Make a film that starts on a grain of salt and ends over the sea.

`CLAUDE.md` tells it how the studio works, from finding the story to handing over two finished videos: a wide one (1920 x 1080), and a vertical one (1080 x 1920) that shows the working code under the picture.

<img src="docs/pictures/the_date-vertical.jpg" alt="The vertical video, with the code that draws the moment under the picture" width="240">

## Setting up

You need Linux, an NVIDIA RTX card with a current driver, [CUDA 12](https://developer.nvidia.com/cuda-downloads) in `/usr/local/cuda` (or set `CUDA`), ffmpeg, git, [uv](https://docs.astral.sh/uv/), and the Lato, Ubuntu Sans Mono and Noto Sans Arabic fonts. To have films written for you, also install Claude Code and sign in to it.

```bash
git clone https://github.com/almr5-94/code-film-studio
cd code-film-studio
bin/setup
```

Then see it work, on a film that comes with the studio:

```bash
bin/film draft the_date
```

## Films that come with it

| Film | Seconds | Journey |
|---|---|---|
| The Pearl | 47.5 | A speck of life in the Gulf leads, mouth by mouth, to the hand that opens a pearl |
| The Date | 27 | A date stone in the sand becomes the palm that drops the next one |

## The commands

| To | Run |
|---|---|
| start a film on land, in the sea, under a microscope or on a table | `bin/film new my_film --world land` |
| see everything the studio can already do | `bin/film crafts` |
| see a whole film on one page | `bin/film sheet my_film` |
| make a small fast version with sound | `bin/film draft my_film` |
| check it | `bin/film check my_film` |
| make the finished film | `bin/film make my_film` |

A new film already plays: a simple subject in a finished world, with camera, light and sound, ready to be replaced piece by piece.

## What the studio can do

**Movement:** currents, trailing hair and feelers, gusts through leaves, shoals and flocks, swimming, ropes and nets, splashes, falling and rolling things, blown sand, growing roots and branches, dunes, working limbs.

**Things:** people with clothes and hands, fish, a date palm at any age with its fruit, a dhow, a reef, an oyster and its pearl, plankton, rock, coral, grass, and tools for sculpting anything else.

**Places:** open sea, reef, desert, night sky with stars, underground, the microscope, the table top.

**Sound:** wind, water, bubbles, bells, plucked strings, drums and drones, all timed from the film itself.

Each new film adds its own crafts to this list.

## The guides

- [Finding the story](docs/STORY.md)
- [Crafts: using them and adding new ones](docs/CRAFTS.md)
- [Light](docs/LIGHT.md)
- [Sound](docs/SOUND.md)
- [Judging a film](docs/JUDGING.md)

## Where your films are

In `my_films/`, apart from the studio, so an update never touches them. Set `CODE_FILM_HOME` to keep them somewhere else. Nothing is deleted: older pictures go to `my_films/components/`, and films you take off the page go to `my_films/removed/`.

## What Claude may do from the page

It reads the studio and your films, writes only inside the folder of the film it is making, and runs only the studio's own `film` commands and commands that read files. It uses your Claude Code sign-in. The page answers only to your own computer.

## Checking a change

```bash
.venv/bin/python -m pytest -q tests
```

## Licence

[GNU Affero General Public License v3](LICENSE). The page's look is adapted from [OpenMontage](https://github.com/OpenMontageInc/OpenMontage), under the same licence. Its fonts, Hanken Grotesk and IBM Plex Sans Arabic, are under the SIL Open Font License. `bin/setup` downloads NVIDIA's OptiX headers, which come under NVIDIA's own licence.
