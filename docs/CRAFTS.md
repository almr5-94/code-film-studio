# Crafts: using them and adding new ones

`film crafts` prints the live catalogue. This page is about choosing and building.

## Which craft for which movement

| It needs to | Reach for |
|---|---|
| drift in water or air | `sims/flow.py` |
| trail behind a body: hair, feelers, cloth ends | `sims/spring.py` |
| bend in gusts: leaves, reeds, flags on poles | `sims/wind.py` |
| move as a crowd: fish, birds, people from far away | `sims/shoal.py` |
| swim or slither | `sims/swim.py` |
| hang, haul, net, chain | `sims/rope.py` |
| splash or pour | `sims/fluid.py` |
| fall, knock, roll, pile up | `sims/bodies.py` |
| blow along the ground: sand, snow, dust | `sims/sand.py` |
| grow towards something: roots, branches, veins, lightning | `sims/grow.py` |
| become a landscape shaped by wind | `sims/dunes.py` |
| reach, grip, stand, work | `sims/ik.py` with `models/human.py` |
| turn from one shape into another | the same grid of points for both, blended: `wither` in `models/palm.py` |

## Adding a simulation

1. One function in the film's own `crafts.py` (or a file in `sims/`, when the studio itself is being extended). The top comment says in two or three plain sentences what makes the movement happen in nature.
2. The step that does the work is one short function, 10 to 40 lines, compiled with `@njit`. This is what the viewer reads under the picture, so name things so that it reads well.
3. It returns arrays by frame. The film passes it to `bake`, which runs it once and remembers it. Read between frames with `lerp_frames`.
4. It knows nothing about any film: sizes, times and forces come in as settings.
5. Add one test to `tests/` for the promise it makes ("nothing sinks into the ground", "a gust reaches the far leaf later"). Break the promise on purpose once and see the test fail.

## Adding a model

- Soft or grown shapes: write how far any point is from the surface with `ball`, `egg`, `bone`, `box`, `melt`, `carve`, then `skin` it. Wrap it in `cached`.
- Turned shapes, sheets, pipes: `sheet` over a grid, `tube` along a path.
- Many alike: model one, place thousands with `crowd`.
- Anything that changes shape while filmed must keep the same list of triangles; use `moved`.
- Colour is painted in the shape's own resting coordinates, so it stays put when the skin bends. A model one unit long needs patterns counted per unit, not per metre.

## Adding a surface

Add the name to `KIND` in `film/core.py`, to `enum Kind` and the two functions in `engine/src/surfaces.h` (`relief` for bumps in metres, `surface` for colour), and a line to `SURFACES` in `film/crafts.py`. Then `make -C engine`.
