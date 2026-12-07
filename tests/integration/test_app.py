"""End-to-end tests: drive the pygame app headlessly (dummy SDL drivers, see conftest)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pygame
import pytest

from game_of_life.app import GameApp, grid_to_rgb, palette_lookup
from game_of_life.engine import Simulation, StopReason

pytestmark = pytest.mark.integration


@pytest.fixture
def app(config):
    game = GameApp(config)
    yield game
    game.close()


def press(key: int) -> None:
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))


def test_headless_run_for_n_frames(config):
    app = GameApp(config)
    reason = app.run(max_frames=30, realtime=False)
    # One step per frame unless a stop condition paused it earlier.
    assert app.sim.step_count == 30 or reason is not None
    assert app.sim.step_count > 0


def test_app_matches_pure_engine(config):
    """The GUI must not alter the simulation: same seed, same grid as the bare engine."""
    config = replace(config, stop_on_stable=False, stop_on_single_color=False)
    app = GameApp(config)
    app.run(max_frames=10, realtime=False)
    sim = Simulation(app.config)
    sim.run(max_steps=10)
    np.testing.assert_array_equal(app.sim.grid, sim.grid)


def test_stop_condition_pauses_the_app(config):
    app = GameApp(config)
    app.sim.set_grid(np.zeros((config.grid_height, config.grid_width), dtype=np.int32))
    reason = app.run(max_frames=5, realtime=False)
    assert reason is StopReason.EXTINCT
    assert app.paused
    assert app.sim.step_count == 1


def test_keyboard_controls(app):
    press(pygame.K_SPACE)
    press(pygame.K_e)
    press(pygame.K_x)
    app.run(max_frames=3, realtime=False)
    assert app.paused
    assert app.sim.step_count == 0
    assert app.camera.zoom > 1
    assert app.camera.speed == 2


def test_reset_key_restarts(config):
    app = GameApp(config)
    for _ in range(5):
        app.advance()
    press(pygame.K_r)
    app.run(max_frames=1, realtime=False)
    assert app.sim.step_count == 1  # reset to 0, then one frame advanced


def test_escape_quits(app):
    press(pygame.K_ESCAPE)
    app.run(max_frames=100, realtime=False)
    assert not app.running


def test_screenshot_shows_cells_in_species_colours(config, tmp_path):
    config = replace(config, screen_width=800, screen_height=640)
    app = GameApp(config)
    try:
        path = tmp_path / "shot.png"
        app.save_screenshot(path)
        image = pygame.image.load(str(path))
    finally:
        app.close()
    assert image.get_size() == (config.screen_width, config.screen_height)
    # Cell (row 15, col 0) is well away from the HUD panels.
    y, x = 15, 0
    cell = config.cell_size
    expected = config.colors[app.sim.grid[y, x]]
    assert tuple(image.get_at((x * cell + cell // 2, y * cell + cell // 2)))[:3] == expected


def test_render_while_zoomed_and_panned(app):
    app.camera.set_zoom(3.0)
    app.camera.pan(1, 1)
    app.draw()
    app.camera.set_zoom(0.2)
    app.draw()


def test_palette_lookup():
    palette = palette_lookup(((0, 0, 0), (255, 0, 0), (0, 0, 255)), 2)
    rgb = grid_to_rgb(np.array([[0, 1], [2, 0]]), palette)
    assert rgb.shape == (2, 2, 3)
    assert tuple(rgb[1, 0]) == (0, 0, 255)
