"""Multi-species Conway's Game of Life with an eating rule."""

from .config import Config, ConfigError, load_config
from .engine import Rules, Simulation, StopReason, neighbor_counts, step_grid

__all__ = [
    "Config",
    "ConfigError",
    "Rules",
    "Simulation",
    "StopReason",
    "load_config",
    "neighbor_counts",
    "step_grid",
]

__version__ = "1.0.0"
