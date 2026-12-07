"""CLI tests: the ``game-of-life`` entry point in its non-interactive modes."""

from __future__ import annotations

import json
import subprocess
import sys

import pygame
import pytest

from game_of_life.__main__ import main
from game_of_life.config import Config, load_config

pytestmark = pytest.mark.integration


@pytest.fixture
def config_file(tmp_path, config):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config.to_dict()))
    return path


def test_headless_run(config_file, capsys):
    assert main(["--config", str(config_file), "--headless", "--seed", "1"]) == 0
    assert "Stopped after" in capsys.readouterr().out


def test_headless_run_is_reproducible(config_file, capsys):
    main(["-c", str(config_file), "--headless", "--seed", "4", "--steps", "10"])
    first = capsys.readouterr().out
    main(["-c", str(config_file), "--headless", "--seed", "4", "--steps", "10"])
    assert capsys.readouterr().out == first


def test_screenshot(config_file, tmp_path):
    out = tmp_path / "img" / "shot.png"
    assert main(["-c", str(config_file), "--screenshot", str(out), "--steps", "3"]) == 0
    assert pygame.image.load(str(out)).get_size() == (200, 160)


def test_window_with_frame_limit(config_file):
    assert main(["-c", str(config_file), "--max-frames", "3"]) == 0


def test_write_default_config(tmp_path):
    path = tmp_path / "default.json"
    assert main(["--write-default-config", str(path)]) == 0
    assert load_config(path) == Config()


def test_invalid_config_returns_error(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"grid_width": -1}')
    assert main(["-c", str(path), "--headless"]) == 2


def test_python_dash_m(config_file):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "game_of_life",
            "-c",
            str(config_file),
            "--headless",
            "--steps",
            "5",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Stopped after" in result.stdout
