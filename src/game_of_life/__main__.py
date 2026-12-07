"""Command-line entry point: ``game-of-life`` or ``python -m game_of_life``."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from .config import Config, ConfigError, load_config, save_config

logger = logging.getLogger("game_of_life")

DEFAULT_CONFIG = Path("config.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="game-of-life",
        description="Multi-species Conway's Game of Life with an eating rule.",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="JSON configuration file (default: ./config.json, built-in defaults if missing)",
    )
    parser.add_argument("--seed", type=int, help="random seed (overrides the config file)")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="run the simulation without a window and print a summary",
    )
    parser.add_argument(
        "--steps",
        type=int,
        help="headless: maximum number of steps; screenshot: steps to run before capturing",
    )
    parser.add_argument(
        "--max-frames", type=int, help="close the window after this many frames (demo/smoke test)"
    )
    parser.add_argument(
        "--screenshot", type=Path, help="render one frame (after --steps steps) to a PNG and exit"
    )
    parser.add_argument(
        "--write-default-config",
        type=Path,
        metavar="PATH",
        help="write the default configuration to PATH and exit",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return parser


def run_headless(config: Config, seed: int | None, steps: int | None) -> int:
    from .engine import Simulation

    sim = Simulation(config, seed=seed)
    reason = sim.run(max_steps=steps)
    why = reason.value if reason else "step limit given by --steps reached"
    print(f"Stopped after {sim.step_count} steps: {why}")
    for species, count in sim.population().items():
        print(f"  species {species}: {count} cells")
    return 0


def take_screenshot(config: Config, seed: int | None, steps: int, path: Path) -> int:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    from .app import GameApp

    app = GameApp(config, seed=seed)
    try:
        for _ in range(steps):
            app.advance()
            if app.stop_reason is not None:
                break
        path.parent.mkdir(parents=True, exist_ok=True)
        app.save_screenshot(path)
    finally:
        app.close()
    print(f"Saved {path} (step {app.sim.step_count})")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    if args.write_default_config:
        save_config(Config(), args.write_default_config)
        print(f"Wrote {args.write_default_config}")
        return 0

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        logger.error("Invalid configuration: %s", exc)
        return 2

    if args.headless:
        return run_headless(config, args.seed, args.steps)
    if args.screenshot:
        return take_screenshot(config, args.seed, args.steps or 0, args.screenshot)

    from .app import GameApp

    GameApp(config, seed=args.seed).run(max_frames=args.max_frames)
    return 0


if __name__ == "__main__":
    sys.exit(main())
