"""Unit tests for the stop conditions of :class:`Simulation`."""

from __future__ import annotations

import numpy as np

from game_of_life.config import Config
from game_of_life.engine import Simulation, StopReason

BLINKER = np.zeros((8, 8), dtype=np.int32)
BLINKER[4, 3:6] = 1


def make(grid: np.ndarray, **overrides) -> Simulation:
    cfg = Config(grid_width=grid.shape[1], grid_height=grid.shape[0], num_species=2, **overrides)
    return Simulation(cfg, seed=0, grid=grid)


def test_no_stop_before_first_step():
    sim = make(BLINKER, stop_on_single_color=False)
    assert sim.check_stop() is None


def test_max_steps():
    glider = np.zeros((12, 12), dtype=np.int32)
    for y, x in [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)]:
        glider[y, x] = 1
    sim = make(glider, max_steps=7, stop_on_single_color=False, stop_on_stable=False)
    assert sim.run() is StopReason.MAX_STEPS
    assert sim.step_count == 7


def test_extinction():
    grid = np.zeros((6, 6), dtype=np.int32)
    grid[2, 2] = 1
    sim = make(grid)
    assert sim.run() is StopReason.EXTINCT
    assert sim.step_count == 1


def test_single_species_remaining():
    grid = np.zeros((10, 10), dtype=np.int32)
    grid[1:3, 1:3] = 1  # stable block of species 1
    grid[7, 7] = 2  # lonely species-2 cell dies on the first step
    sim = make(grid)
    assert sim.run() is StopReason.SINGLE_SPECIES
    assert sim.population() == {1: 4}


def test_still_life_is_detected_as_stable():
    grid = np.zeros((10, 10), dtype=np.int32)
    grid[1:3, 1:3] = 1
    grid[6:8, 6:8] = 2
    sim = make(grid)
    assert sim.run() is StopReason.STABLE
    assert sim.step_count == 1


def test_period_two_oscillator_is_detected_as_stable():
    # The original code only compared with the previous grid, so blinkers ran forever.
    grid = BLINKER.copy()
    grid[0:2, 0:2] = 2  # second species so the single-species check does not fire
    sim = make(grid, max_steps=100)
    assert sim.run() is StopReason.STABLE
    assert sim.step_count == 2


def test_stable_check_can_be_disabled():
    grid = BLINKER.copy()
    grid[0:2, 0:2] = 2
    sim = make(grid, max_steps=10, stop_on_stable=False)
    assert sim.run() is StopReason.MAX_STEPS


def test_single_colour_check_can_be_disabled():
    sim = make(BLINKER, max_steps=10, stop_on_single_color=False)
    assert sim.run() is StopReason.STABLE


def test_run_with_step_limit_returns_none():
    sim = make(BLINKER, stop_on_single_color=False, stop_on_stable=False)
    assert sim.run(max_steps=3) is None
    assert sim.step_count == 3


def test_reset_clears_history_and_counter():
    sim = Simulation(Config(grid_width=20, grid_height=20), seed=3)
    sim.run(max_steps=5)
    sim.reset()
    assert sim.step_count == 0
    assert sim.check_stop() is None
