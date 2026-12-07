"""Unit tests for the vectorised engine: classic patterns, species and eating rules."""

from __future__ import annotations

import numpy as np
import pytest

from game_of_life.config import Config
from game_of_life.engine import Rules, Simulation, neighbor_counts, random_grid, step_grid

CONWAY = Rules(eating_enabled=False)
EATING = Rules(eating_enabled=True, eating_threshold=2, survive_neighbors=(2, 3, 4, 5, 6, 7, 8))


def grid_with(cells: dict[tuple[int, int], int], shape: tuple[int, int] = (8, 8)) -> np.ndarray:
    """Build a grid of ``shape`` with the ``{(y, x): species}`` cells set."""
    grid = np.zeros(shape, dtype=np.int32)
    for (y, x), species in cells.items():
        grid[y, x] = species
    return grid


def run(grid: np.ndarray, steps: int, rules: Rules = CONWAY, species: int = 2) -> np.ndarray:
    rng = np.random.default_rng(0)
    for _ in range(steps):
        grid = step_grid(grid, rules, species, rng)
    return grid


# ---------------------------------------------------------------------- neighbour counting
def test_neighbor_counts_per_species():
    grid = grid_with({(1, 1): 1, (1, 2): 2, (2, 1): 2})
    counts = neighbor_counts(grid, 2)
    assert counts.shape == (2, 8, 8)
    assert counts[0, 2, 2] == 1  # one species-1 neighbour
    assert counts[1, 2, 2] == 2  # two species-2 neighbours
    assert counts[0, 1, 1] == 0  # a cell is not its own neighbour


def test_neighbor_counts_wrap_around_edges():
    grid = grid_with({(0, 0): 1})
    counts = neighbor_counts(grid, 1)[0]
    assert counts[7, 7] == 1
    assert counts[0, 7] == 1
    assert counts[7, 0] == 1
    assert counts.sum() == 8


# ---------------------------------------------------------------------- classic patterns
def test_block_is_stable():
    block = grid_with({(3, 3): 1, (3, 4): 1, (4, 3): 1, (4, 4): 1})
    np.testing.assert_array_equal(run(block, 5), block)


def test_blinker_oscillates_with_period_two():
    horizontal = grid_with({(4, 3): 1, (4, 4): 1, (4, 5): 1})
    vertical = grid_with({(3, 4): 1, (4, 4): 1, (5, 4): 1})
    np.testing.assert_array_equal(run(horizontal, 1), vertical)
    np.testing.assert_array_equal(run(horizontal, 2), horizontal)


def test_glider_translates_diagonally():
    glider = grid_with({(0, 1): 1, (1, 2): 1, (2, 0): 1, (2, 1): 1, (2, 2): 1}, shape=(10, 10))
    after = run(glider, 4)
    np.testing.assert_array_equal(after, np.roll(glider, shift=(1, 1), axis=(0, 1)))


def test_glider_wraps_around_the_torus():
    glider = grid_with({(0, 1): 1, (1, 2): 1, (2, 0): 1, (2, 1): 1, (2, 2): 1}, shape=(6, 6))
    np.testing.assert_array_equal(run(glider, 4 * 6), glider)


def test_lonely_cell_dies():
    assert run(grid_with({(4, 4): 1}), 1).sum() == 0


def test_birth_with_zero_neighbours_is_ignored():
    rules = Rules(birth_neighbors=(0, 3), eating_enabled=False)
    assert run(np.zeros((5, 5), dtype=np.int32), 1, rules).sum() == 0


def test_step_grid_does_not_modify_input():
    grid = grid_with({(4, 3): 1, (4, 4): 1, (4, 5): 1})
    before = grid.copy()
    run(grid, 1)
    np.testing.assert_array_equal(grid, before)


# ---------------------------------------------------------------------- species rules
def test_species_keep_their_identity():
    # Two blocks of different species far apart remain unchanged.
    grid = grid_with(
        {(1, 1): 1, (1, 2): 1, (2, 1): 1, (2, 2): 1, (5, 5): 2, (5, 6): 2, (6, 5): 2, (6, 6): 2},
        shape=(10, 10),
    )
    np.testing.assert_array_equal(run(grid, 3), grid)


def test_birth_takes_majority_species_when_eating_enabled():
    # (2, 2) is dead with three neighbours: two of species 2, one of species 1.
    grid = grid_with({(1, 1): 2, (1, 2): 2, (1, 3): 1})
    rules = Rules(eating_enabled=True)
    for seed in range(10):
        new = step_grid(grid, rules, 2, np.random.default_rng(seed))
        assert new[2, 2] == 2


def test_birth_without_eating_picks_a_neighbour_species():
    grid = grid_with({(1, 1): 2, (1, 2): 2, (1, 3): 1})
    seen = {int(step_grid(grid, CONWAY, 2, np.random.default_rng(s))[2, 2]) for s in range(50)}
    assert seen == {1, 2}


def test_birth_without_eating_is_weighted_by_neighbour_count():
    grid = grid_with({(1, 1): 2, (1, 2): 2, (1, 3): 1})
    rng = np.random.default_rng(42)
    picks = [int(step_grid(grid, CONWAY, 2, rng)[2, 2]) for _ in range(3000)]
    assert 0.6 < picks.count(2) / len(picks) < 0.73  # expected 2/3


def test_eating_converts_a_surrounded_cell():
    # Species-1 cell at (2, 2) with two species-2 neighbours; threshold is 2.
    grid = grid_with({(2, 2): 1, (1, 2): 2, (3, 2): 2})
    new = step_grid(grid, EATING, 2, np.random.default_rng(0))
    assert new[2, 2] == 2


def test_eating_below_threshold_does_nothing():
    rules = Rules(eating_enabled=True, eating_threshold=3, survive_neighbors=(2, 3))
    grid = grid_with({(2, 2): 1, (1, 2): 2, (3, 2): 2})
    new = step_grid(grid, rules, 2, np.random.default_rng(0))
    assert new[2, 2] == 1


def test_eating_disabled_never_converts():
    rules = Rules(eating_enabled=False, eating_threshold=2, survive_neighbors=(2, 3))
    grid = grid_with({(2, 2): 1, (1, 2): 2, (3, 2): 2})
    new = step_grid(grid, rules, 2, np.random.default_rng(0))
    assert new[2, 2] == 1


def test_eating_only_applies_to_surviving_cells():
    # Overcrowded cell (5 neighbours of species 2) dies under B3/S23 even with eating on.
    rules = Rules(eating_enabled=True, eating_threshold=5)
    cells = {(2, 2): 1, (1, 1): 2, (1, 2): 2, (1, 3): 2, (2, 1): 2, (2, 3): 2}
    new = step_grid(grid_with(cells), rules, 2, np.random.default_rng(0))
    assert new[2, 2] == 0


# ---------------------------------------------------------------------- randomness
def test_random_grid_density_and_species():
    grid = random_grid(200, 200, 0.3, 3, np.random.default_rng(1))
    assert grid.dtype == np.int32
    assert 0.27 < (grid > 0).mean() < 0.33
    assert set(np.unique(grid)) == {0, 1, 2, 3}


def test_same_seed_gives_same_run():
    cfg = Config(grid_width=40, grid_height=30, num_species=3, eating_enabled=False)
    a, b = Simulation(cfg, seed=5), Simulation(cfg, seed=5)
    for _ in range(20):
        a.step()
        b.step()
    np.testing.assert_array_equal(a.grid, b.grid)


def test_different_seeds_give_different_grids():
    cfg = Config(grid_width=40, grid_height=30)
    assert not np.array_equal(Simulation(cfg, seed=1).grid, Simulation(cfg, seed=2).grid)


def test_species_limited_by_available_colours():
    cfg = Config(colors=((0, 0, 0), (255, 0, 0), (0, 0, 255)), num_species=6)
    sim = Simulation(cfg, seed=0)
    assert sim.num_species == 2
    assert sim.grid.max() <= 2


def test_set_grid_rejects_unknown_species():
    sim = Simulation(Config(num_species=2, grid_width=5, grid_height=5), seed=0)
    with pytest.raises(ValueError):
        sim.set_grid(np.full((5, 5), 3))
