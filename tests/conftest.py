"""Shared fixtures. pygame runs with dummy drivers so tests need no display or sound card."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pytest

from game_of_life.config import Config


@pytest.fixture
def config() -> Config:
    """A small, fast configuration with two species."""
    return Config(
        screen_width=200,
        screen_height=160,
        grid_width=20,
        grid_height=16,
        colors=((0, 0, 0), (255, 0, 0), (0, 0, 255)),
        num_species=2,
        max_steps=50,
        initial_density=0.35,
        seed=123,
        auto_dezoom=False,
    )
