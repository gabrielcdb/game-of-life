"""Unit tests for configuration validation and JSON (de)serialisation."""

from __future__ import annotations

import json
import logging

import pytest

from game_of_life.config import Config, ConfigError, load_config, save_config


def test_defaults_are_valid():
    cfg = Config()
    assert cfg.birth_neighbors == (3,)
    assert cfg.survive_neighbors == (2, 3)
    assert cfg.species_count == 4
    assert cfg.cell_size == 8


def test_from_dict_converts_lists():
    cfg = Config.from_dict({"colors": [[0, 0, 0], [1, 2, 3]], "birth_neighbors": [3, 6]})
    assert cfg.colors == ((0, 0, 0), (1, 2, 3))
    assert cfg.birth_neighbors == (3, 6)
    assert cfg.species_count == 1


def test_round_trip(tmp_path):
    cfg = Config(grid_width=33, seed=9, birth_neighbors=(3, 6))
    path = tmp_path / "cfg.json"
    save_config(cfg, path)
    assert load_config(path) == cfg
    assert json.loads(path.read_text())["birth_neighbors"] == [3, 6]


def test_loads_shipped_example_config(request):
    cfg = load_config(request.config.rootpath / "config.json")
    assert cfg.species_count == 2
    assert cfg.max_steps == 2000


def test_missing_file_uses_defaults(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        cfg = load_config(tmp_path / "nope.json")
    assert cfg == Config()
    assert "not found" in caplog.text


def test_none_path_uses_defaults():
    assert load_config(None) == Config()


def test_invalid_json(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{ not json")
    with pytest.raises(ConfigError, match="invalid JSON"):
        load_config(path)


def test_unknown_key_rejected():
    with pytest.raises(ConfigError, match="unknown configuration key"):
        Config.from_dict({"grid_widht": 10})


def test_non_object_rejected():
    with pytest.raises(ConfigError):
        Config.from_dict([1, 2])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("grid_width", 0),
        ("grid_height", -3),
        ("screen_width", 10.5),
        ("colors", [[0, 0, 0]]),
        ("colors", [[0, 0, 0], [300, 0, 0]]),
        ("colors", [[0, 0, 0], [1, 2]]),
        ("birth_neighbors", [9]),
        ("survive_neighbors", [-1]),
        ("eating_threshold", 0),
        ("eating_enabled", "yes"),
        ("max_steps", 0),
        ("initial_density", 1.5),
        ("num_species", 0),
        ("seed", "abc"),
        ("dezoom_rate", -1),
        ("min_auto_zoom", 0),
        ("base_fps", 0),
        ("grid_width", True),
    ],
)
def test_invalid_values_rejected(key, value):
    with pytest.raises(ConfigError):
        Config.from_dict({key: value})


def test_warns_when_species_exceed_colours(caplog):
    with caplog.at_level(logging.WARNING):
        cfg = Config.from_dict({"colors": [[0, 0, 0], [255, 0, 0]], "num_species": 4})
    assert cfg.species_count == 1
    assert "num_species=4" in caplog.text


def test_cell_size_never_zero():
    assert Config(grid_width=5000, grid_height=5000).cell_size == 1
