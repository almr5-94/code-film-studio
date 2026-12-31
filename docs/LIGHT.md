# Light

`film/looks.py` holds ready looks: DAY, GOLDEN, DAWN, NIGHT, BURIED, TABLE, REEF, OPEN_SEA. `light((time, look), ...)` blends from one to the next. Change one thing with `dict(GOLDEN, height=8.)`.

- **Put the sun behind the subject, to one side.** Leaves, skin, water and dust glow when light comes through them. `side` is the sun's compass angle; the camera looks along its own angle plus 180.
- **Low sun for texture.** Sand, bark and skin need `height` under 20. High sun flattens them, so use it for one part at most.
- **Move the sun only when nobody can see it.** Turn it while the camera is underground, inside something, or in the dark.
- **Close things need a soft background.** `APERTURE` around .01 to .02 for a coin-sized subject, .001 for a landscape. Turn it down whenever stars should be sharp.
- **Distance needs air.** `haze` .0006 on a clear day, .0012 in the evening. Without it a desert looks like a table model.
- **Night is dark blue, not black.** The viewer still has to see the subject.
- **Worlds without sun** use `lamps(...)` from `lights()`. Lamps travel with the camera and grow with distance, so a cell and a room are lit alike.
- **Nothing may flash.** Give every change of light at least half a second.
