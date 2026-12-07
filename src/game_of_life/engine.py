"""Pure, vectorised simulation engine (NumPy only, no pygame).

The grid is a 2-D integer array: ``0`` is a dead cell and ``1..n`` is the species of a live cell.
The world is a torus (edges wrap around).

Rules for one step, with ``live`` the number of live neighbours (any species):

* A dead cell with ``live`` in ``birth_neighbors`` is born. With the eating rule on it joins the
  majority species among its neighbours (ties broken at random); with it off it copies a random
  live neighbour (so the odds are proportional to each species' neighbour count).
* A live cell with ``live`` in ``survive_neighbors`` survives, otherwise it dies.
* Eating: a surviving cell surrounded by at least ``eating_threshold`` neighbours of one other
  species is converted to that species.

All randomness comes from a ``numpy.random.Generator`` so a run is reproducible from its seed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from .config import Config

Grid = NDArray[np.int32]

# The 8 Moore-neighbourhood offsets.
_OFFSETS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))


@dataclass(frozen=True)
class Rules:
    """The subset of :class:`Config` that drives cell updates."""

    birth_neighbors: tuple[int, ...] = (3,)
    survive_neighbors: tuple[int, ...] = (2, 3)
    eating_enabled: bool = True
    eating_threshold: int = 5

    @classmethod
    def from_config(cls, config: Config) -> Rules:
        return cls(
            birth_neighbors=tuple(config.birth_neighbors),
            survive_neighbors=tuple(config.survive_neighbors),
            eating_enabled=config.eating_enabled,
            eating_threshold=config.eating_threshold,
        )


class StopReason(Enum):
    """Why a simulation stopped."""

    MAX_STEPS = "maximum number of steps reached"
    EXTINCT = "all cells died"
    SINGLE_SPECIES = "only one species remains"
    STABLE = "stable state detected (still life or period-2 oscillation)"


def neighbor_counts(grid: Grid, num_species: int) -> NDArray[np.int32]:
    """Return an array of shape ``(num_species, H, W)``.

    ``counts[s - 1, y, x]`` is the number of neighbours of ``(y, x)`` that belong to species ``s``.
    """
    species_ids = np.arange(1, num_species + 1, dtype=grid.dtype)[:, None, None]
    one_hot = (grid[None, :, :] == species_ids).astype(np.int32)
    counts = np.zeros_like(one_hot)
    for dy, dx in _OFFSETS:
        counts += np.roll(one_hot, shift=(dy, dx), axis=(1, 2))
    return counts


def step_grid(grid: Grid, rules: Rules, num_species: int, rng: np.random.Generator) -> Grid:
    """Compute the next generation of ``grid`` (the input is not modified)."""
    counts = neighbor_counts(grid, num_species)
    live = counts.sum(axis=0)

    # Majority species among neighbours, ties broken at random: adding noise in [0, 0.5) never
    # reorders different integer counts, it only separates equal ones.
    noise = rng.random(counts.shape)
    dominant_idx = np.argmax(counts + 0.5 * noise * (counts > 0), axis=0)
    dominant = (dominant_idx + 1).astype(grid.dtype)
    dominant_count = np.take_along_axis(counts, dominant_idx[None], axis=0)[0]

    # Species copied from a random live neighbour (used when eating is disabled).
    pick = rng.random(grid.shape) * live
    random_neighbor = ((np.cumsum(counts, axis=0) <= pick[None]).sum(axis=0) + 1).astype(grid.dtype)

    alive = grid > 0
    born = ~alive & (live > 0) & np.isin(live, rules.birth_neighbors)
    survives = alive & np.isin(live, rules.survive_neighbors)

    new_grid = np.zeros_like(grid)
    new_grid[born] = (dominant if rules.eating_enabled else random_neighbor)[born]
    new_grid[survives] = grid[survives]
    if rules.eating_enabled:
        eaten = survives & (dominant_count >= rules.eating_threshold) & (dominant != grid)
        new_grid[eaten] = dominant[eaten]
    return new_grid


def random_grid(
    height: int, width: int, density: float, num_species: int, rng: np.random.Generator
) -> Grid:
    """A grid where each cell is alive with probability ``density``, with a uniform species."""
    alive = rng.random((height, width)) < density
    species = rng.integers(1, num_species + 1, size=(height, width), dtype=np.int32)
    return np.where(alive, species, 0).astype(np.int32)


class Simulation:
    """Owns the grid, the RNG and the stop-condition bookkeeping."""

    def __init__(self, config: Config, seed: int | None = None, grid: Grid | None = None) -> None:
        self.config = config
        self.rules = Rules.from_config(config)
        self.num_species = config.species_count
        self.seed = config.seed if seed is None else seed
        self.rng = np.random.default_rng(self.seed)
        self.grid: Grid
        self.step_count = 0
        self._history: deque[Grid] = deque(maxlen=2)
        if grid is None:
            self.reset()
        else:
            self.set_grid(grid)

    @property
    def height(self) -> int:
        return int(self.grid.shape[0])

    @property
    def width(self) -> int:
        return int(self.grid.shape[1])

    def reset(self) -> None:
        """Fill the grid with a new random population (the RNG keeps advancing)."""
        cfg = self.config
        self.set_grid(
            random_grid(
                cfg.grid_height, cfg.grid_width, cfg.initial_density, self.num_species, self.rng
            )
        )

    def set_grid(self, grid: Grid) -> None:
        grid = np.asarray(grid, dtype=np.int32)
        if grid.ndim != 2:
            raise ValueError("grid must be 2-D")
        if grid.min(initial=0) < 0 or grid.max(initial=0) > self.num_species:
            raise ValueError(f"grid values must be in 0..{self.num_species}")
        self.grid = grid.copy()
        self.step_count = 0
        self._history.clear()

    def step(self) -> Grid:
        """Advance one generation and return the new grid."""
        self._history.append(self.grid)
        self.grid = step_grid(self.grid, self.rules, self.num_species, self.rng)
        self.step_count += 1
        return self.grid

    def population(self) -> dict[int, int]:
        """Number of live cells per species (species with no cell are omitted)."""
        species, counts = np.unique(self.grid[self.grid > 0], return_counts=True)
        return {int(s): int(c) for s, c in zip(species, counts, strict=True)}

    def check_stop(self) -> StopReason | None:
        """Return why the simulation should stop, or ``None`` to keep going."""
        cfg = self.config
        if self.step_count >= cfg.max_steps:
            return StopReason.MAX_STEPS
        if cfg.stop_on_single_color:
            remaining = len(self.population())
            if remaining == 0:
                return StopReason.EXTINCT
            if remaining == 1:
                return StopReason.SINGLE_SPECIES
        if cfg.stop_on_stable and any(np.array_equal(self.grid, g) for g in self._history):
            return StopReason.STABLE
        return None

    def run(self, max_steps: int | None = None) -> StopReason | None:
        """Step until a stop condition is met or ``max_steps`` extra steps were done."""
        done = 0
        while max_steps is None or done < max_steps:
            self.step()
            done += 1
            reason = self.check_stop()
            if reason is not None:
                return reason
        return None
