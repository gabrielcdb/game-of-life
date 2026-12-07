# Multi-Species Game of Life

[![CI](https://github.com/gabrielcdb/game-of-life/actions/workflows/ci.yml/badge.svg)](https://github.com/gabrielcdb/game-of-life/actions/workflows/ci.yml)

A take on Conway's Game of Life where several **species** (colours) compete for the same torus.
Newborn cells join the majority species around them, and an optional **eating** rule lets a
species convert enemy cells it surrounds. The engine is a fully vectorised NumPy implementation,
separate from the pygame viewer, and every run can be reproduced from its seed.

![Red vs. blue after 60 generations](docs/screenshot.png)

## Features

- Any number of species, each with its own colour, on a wrapping (toroidal) grid.
- Configurable life rules (`B3/S23` by default, so HighLife `B36/S23` and friends also work).
- **Eating rule**: births go to the majority species (ties broken at random), and a surviving
  cell with at least `eating_threshold` neighbours of one other species is converted to it.
- Stop conditions: step limit, extinction, a single surviving species, still lifes and
  period-2 oscillators.
- Zoom, pan, pause, reset and speed controls, plus an optional slow automatic zoom-out.
- NumPy engine with no per-cell Python loop: a 150 x 100 grid with 4 species takes a few
  milliseconds per generation, and rendering is a single scaled blit.
- Seeded randomness (`--seed` or `"seed"` in the config) for reproducible runs.
- A headless mode and a screenshot mode, so it runs in CI and in scripts.

## Installation

Requires Python 3.10 or newer.

```bash
git clone https://github.com/gabrielcdb/game-of-life.git
cd game-of-life
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e .
```

## Usage

```bash
game-of-life                       # open the window, reading ./config.json if present
game-of-life --config my.json      # use another configuration file
game-of-life --seed 42             # reproducible run
game-of-life --headless            # no window: run until a stop condition, print a summary
game-of-life --headless --steps 500
game-of-life --screenshot shot.png --steps 60 --seed 7   # render one frame to a PNG
game-of-life --write-default-config config.json          # write the default settings
```

`python -m game_of_life` works too.

### Controls

| Key              | Action                         |
|------------------|--------------------------------|
| `Space`          | Pause / resume                 |
| `R`              | New random population          |
| `Q` / `E`        | Zoom out / in                  |
| `Z` / `X`        | Halve / double the speed       |
| `WASD` / arrows  | Pan the view                   |
| `Esc`            | Quit                           |

When a stop condition is met the simulation pauses and the reason is shown in the corner;
press `Space` to keep going or `R` to start again.

## Configuration

Settings live in a JSON file (see [`config.json`](config.json)). Every key is optional; unknown
keys and invalid values are rejected with a clear message.

| Key                    | Default     | Meaning |
|------------------------|-------------|---------|
| `screen_width`, `screen_height` | 1200, 800 | Window size in pixels |
| `grid_width`, `grid_height`     | 150, 100  | Grid size in cells |
| `colors`               | 7 colours   | `[r, g, b]` list. Entry 0 is dead cells, entry *i* is species *i* |
| `num_species`          | 4           | Number of species (capped at `len(colors) - 1`) |
| `initial_density`      | 0.3         | Probability that a cell starts alive |
| `seed`                 | `null`      | Random seed. `null` means a new random run every time |
| `birth_neighbors`      | `[3]`       | Live-neighbour counts that bring a dead cell to life |
| `survive_neighbors`    | `[2, 3]`    | Live-neighbour counts that keep a cell alive |
| `eating_enabled`       | `true`      | Births take the majority species, and surrounded cells are converted |
| `eating_threshold`     | 5           | Neighbours of one other species needed to convert a surviving cell |
| `max_steps`            | 1000        | Stop after this many generations |
| `stop_on_single_color` | `true`      | Stop when one species (or none) is left |
| `stop_on_stable`       | `true`      | Stop on a still life or a period-2 oscillation |
| `auto_dezoom`          | `true`      | Zoom out a little every generation |
| `dezoom_rate`, `min_auto_zoom` | 0.005, 0.3 | Speed and limit of the automatic zoom-out |
| `base_fps`             | 10          | Generations per second at 1x speed |

> With the classic `survive_neighbors = [2, 3]`, a surviving cell has at most 3 neighbours, so an
> `eating_threshold` above 3 never converts a live cell. In that case eating only decides
> which species a newborn joins. Try `"eating_threshold": 2` for aggressive conquests.

## How it works

Each generation is computed for the whole grid at once:

1. One-hot encode the grid into a `(species, H, W)` stack and sum its 8 rolled copies
   (`np.roll` wraps at the edges), which gives the neighbour count per species for every cell.
2. The total gives the classic live-neighbour count. `np.isin` against the birth and survival
   lists gives the masks of cells that are born and cells that survive.
3. The majority species is an `argmax` over the species axis. A small random jitter breaks ties
   fairly without ever reordering different counts. With eating disabled, a newborn copies a
   random live neighbour instead (a weighted pick via `cumsum`).
4. Surviving cells whose majority neighbour species differs from theirs and reaches the threshold
   are converted.

All randomness goes through a single `numpy.random.Generator`, so the same seed always gives the
same run, with or without the window.

## Project structure

```
src/game_of_life/
  config.py     # Config dataclass: defaults, validation, JSON load/save
  engine.py     # pure NumPy engine: neighbour counts, step rule, Simulation, stop conditions
  camera.py     # zoom / pan / speed model (no pygame, unit-tested)
  app.py        # pygame window: input, rendering, main loop
  __main__.py   # command-line interface
tests/
  unit/         # engine rules and classic patterns, stop conditions, config, camera
  integration/  # headless app runs, keyboard events, screenshots, CLI
config.json     # example configuration (red vs. blue)
```

## Development

```bash
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest --cov=game_of_life
```

The tests run pygame with the `dummy` SDL video and audio drivers, so they need no display.
They cover the classic patterns (block, blinker, glider, wrap-around), the species and eating
rules, every stop condition, config validation and loading, and headless runs of the full app
and CLI.

## License

[MIT](LICENSE)
