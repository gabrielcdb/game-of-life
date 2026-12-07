"""Configuration model: a validated, immutable dataclass loaded from JSON."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

RGB = tuple[int, int, int]

DEFAULT_COLORS: tuple[RGB, ...] = (
    (0, 0, 0),  # dead cells
    (255, 0, 0),  # species 1 - red
    (0, 255, 0),  # species 2 - green
    (0, 0, 255),  # species 3 - blue
    (255, 255, 0),  # species 4 - yellow
    (255, 0, 255),  # species 5 - magenta
    (0, 255, 255),  # species 6 - cyan
)


class ConfigError(ValueError):
    """Raised when a configuration file or mapping is invalid."""


@dataclass(frozen=True)
class Config:
    """All tunable parameters of the simulation and of the viewer.

    ``colors[0]`` is the colour of dead cells; ``colors[i]`` is the colour of species ``i``.
    """

    # Window
    screen_width: int = 1200
    screen_height: int = 800
    # Grid
    grid_width: int = 150
    grid_height: int = 100
    colors: tuple[RGB, ...] = DEFAULT_COLORS
    # Life rules (B3/S23 by default)
    birth_neighbors: tuple[int, ...] = (3,)
    survive_neighbors: tuple[int, ...] = (2, 3)
    # Eating rule
    eating_enabled: bool = True
    eating_threshold: int = 5
    # Stop conditions
    max_steps: int = 1000
    stop_on_single_color: bool = True
    stop_on_stable: bool = True
    # Initial population
    initial_density: float = 0.3
    num_species: int = 4
    seed: int | None = None
    # Camera
    auto_dezoom: bool = True
    dezoom_rate: float = 0.005
    min_auto_zoom: float = 0.3
    # Speed (simulation steps per second at 1x)
    base_fps: float = 10.0

    def __post_init__(self) -> None:
        self._validate()

    # ------------------------------------------------------------------ validation
    def _validate(self) -> None:
        def require(condition: bool, message: str) -> None:
            if not condition:
                raise ConfigError(message)

        for name in ("screen_width", "screen_height", "grid_width", "grid_height"):
            value = getattr(self, name)
            require(
                _is_int(value) and value > 0, f"{name} must be a positive integer, got {value!r}"
            )

        require(len(self.colors) >= 2, "colors needs at least 2 entries (dead + one species)")
        for i, color in enumerate(self.colors):
            require(
                len(color) == 3 and all(_is_int(c) and 0 <= c <= 255 for c in color),
                f"colors[{i}] must be an [r, g, b] triple of integers in 0..255, got {color!r}",
            )

        for name in ("birth_neighbors", "survive_neighbors"):
            values = getattr(self, name)
            require(
                all(_is_int(n) and 0 <= n <= 8 for n in values),
                f"{name} must only contain integers in 0..8, got {list(values)!r}",
            )

        for name in ("eating_enabled", "stop_on_single_color", "stop_on_stable", "auto_dezoom"):
            require(isinstance(getattr(self, name), bool), f"{name} must be true or false")

        require(
            _is_int(self.eating_threshold) and 1 <= self.eating_threshold <= 8,
            f"eating_threshold must be an integer in 1..8, got {self.eating_threshold!r}",
        )
        require(
            _is_int(self.max_steps) and self.max_steps > 0,
            f"max_steps must be a positive integer, got {self.max_steps!r}",
        )
        require(
            _is_number(self.initial_density) and 0.0 <= self.initial_density <= 1.0,
            f"initial_density must be in [0, 1], got {self.initial_density!r}",
        )
        require(
            _is_int(self.num_species) and self.num_species >= 1,
            f"num_species must be a positive integer, got {self.num_species!r}",
        )
        require(self.seed is None or _is_int(self.seed), "seed must be an integer or null")
        require(
            _is_number(self.dezoom_rate) and self.dezoom_rate >= 0,
            f"dezoom_rate must be >= 0, got {self.dezoom_rate!r}",
        )
        require(
            _is_number(self.min_auto_zoom) and self.min_auto_zoom > 0,
            f"min_auto_zoom must be > 0, got {self.min_auto_zoom!r}",
        )
        require(
            _is_number(self.base_fps) and self.base_fps > 0,
            f"base_fps must be > 0, got {self.base_fps!r}",
        )

        if self.num_species > len(self.colors) - 1:
            logger.warning(
                "num_species=%d but only %d species colours are defined; using %d species.",
                self.num_species,
                len(self.colors) - 1,
                self.species_count,
            )
        if self.eating_enabled and self.eating_threshold > max(self.survive_neighbors, default=0):
            logger.info(
                "eating_threshold=%d is above every survive_neighbors value: live cells are "
                "never eaten, eating only decides which species a newborn cell joins.",
                self.eating_threshold,
            )

    # ------------------------------------------------------------------ derived values
    @property
    def species_count(self) -> int:
        """Number of species actually used (limited by the number of colours)."""
        return min(self.num_species, len(self.colors) - 1)

    @property
    def cell_size(self) -> int:
        """Size in pixels of one cell at zoom 1 (at least 1 pixel)."""
        return max(
            1, min(self.screen_width // self.grid_width, self.screen_height // self.grid_height)
        )

    # ------------------------------------------------------------------ (de)serialisation
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        """Build a config from a JSON-like mapping, rejecting unknown keys."""
        if not isinstance(data, dict):
            raise ConfigError("the configuration must be a JSON object")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ConfigError(f"unknown configuration key(s): {', '.join(unknown)}")

        kwargs: dict[str, Any] = dict(data)
        try:
            if "colors" in kwargs:
                kwargs["colors"] = tuple(tuple(c) for c in kwargs["colors"])
            for name in ("birth_neighbors", "survive_neighbors"):
                if name in kwargs:
                    kwargs[name] = tuple(kwargs[name])
        except TypeError as exc:
            raise ConfigError(f"invalid list value in configuration: {exc}") from exc
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable mapping (inverse of :meth:`from_dict`)."""
        data = asdict(self)
        data["colors"] = [list(c) for c in self.colors]
        data["birth_neighbors"] = list(self.birth_neighbors)
        data["survive_neighbors"] = list(self.survive_neighbors)
        return data


def load_config(path: str | Path | None) -> Config:
    """Load a JSON config file. A missing file falls back to the defaults."""
    if path is None:
        return Config()
    path = Path(path)
    if not path.is_file():
        logger.warning("Config file %s not found, using default settings.", path)
        return Config()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path}: invalid JSON ({exc})") from exc
    return Config.from_dict(data)


def save_config(config: Config, path: str | Path) -> None:
    """Write ``config`` as pretty-printed JSON."""
    Path(path).write_text(json.dumps(config.to_dict(), indent=4) + "\n", encoding="utf-8")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
