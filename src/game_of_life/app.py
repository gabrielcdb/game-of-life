"""pygame front-end: window, keyboard controls and rendering of a :class:`Simulation`."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pygame

from .camera import Camera
from .config import Config
from .engine import Grid, Simulation, StopReason

logger = logging.getLogger(__name__)

BACKGROUND = (50, 50, 50)
TEXT_COLOR = (255, 255, 255)
HELP_COLOR = (200, 200, 200)
PANEL_COLOR = (0, 0, 0, 170)
PANEL_PADDING = 6
DISPLAY_FPS = 60
CONTROLS = (
    "Controls:",
    "SPACE - Pause/Resume",
    "R - Reset",
    "Q/E - Zoom out/in",
    "Z/X - Speed down/up",
    "WASD / arrows - Pan",
    "ESC - Quit",
)


def palette_lookup(colors: tuple[tuple[int, int, int], ...], num_species: int) -> np.ndarray:
    """A ``(num_species + 1, 3)`` uint8 table mapping a cell value to its RGB colour."""
    return np.array(colors[: num_species + 1], dtype=np.uint8)


def grid_to_rgb(grid: Grid, palette: np.ndarray) -> np.ndarray:
    """Convert a grid to an ``(H, W, 3)`` RGB image."""
    return palette[grid]


class GameApp:
    """Interactive viewer. Create it, then call :meth:`run`."""

    def __init__(self, config: Config, seed: int | None = None) -> None:
        self.config = config
        self.sim = Simulation(config, seed=seed)
        self.camera = Camera(
            grid_width=config.grid_width,
            grid_height=config.grid_height,
            screen_width=config.screen_width,
            screen_height=config.screen_height,
            cell_size=config.cell_size,
        )
        self.palette = palette_lookup(config.colors, self.sim.num_species)
        self.paused = False
        self.running = True
        self.stop_reason: StopReason | None = None
        self._last_update_ms = 0

        pygame.init()
        self.screen = pygame.display.set_mode((config.screen_width, config.screen_height))
        pygame.display.set_caption("Multi-Species Game of Life")
        self.font = pygame.font.Font(None, 24)
        self.clock = pygame.time.Clock()

    # ------------------------------------------------------------------ simulation control
    def reset(self) -> None:
        self.sim.reset()
        self.camera.reset()
        self.stop_reason = None
        self.paused = False

    def advance(self) -> None:
        """Run one simulation step, apply auto-dezoom and check stop conditions."""
        self.sim.step()
        if self.config.auto_dezoom:
            self.camera.auto_dezoom(self.config.dezoom_rate, self.config.min_auto_zoom)
        reason = self.sim.check_stop()
        if reason is not None:
            self.stop_reason = reason
            self.paused = True
            logger.info("Stopped at step %d: %s", self.sim.step_count, reason.value)

    @property
    def update_interval_ms(self) -> int:
        return int(1000 / (self.config.base_fps * self.camera.speed))

    # ------------------------------------------------------------------ input
    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN:
            key = event.key
            if key == pygame.K_ESCAPE:
                self.running = False
            elif key == pygame.K_SPACE:
                self.paused = not self.paused
            elif key == pygame.K_r:
                self.reset()
            elif key == pygame.K_q:
                self.camera.zoom_out()
            elif key == pygame.K_e:
                self.camera.zoom_in()
            elif key == pygame.K_z:
                self.camera.slower()
            elif key == pygame.K_x:
                self.camera.faster()

    def handle_held_keys(self) -> None:
        keys = pygame.key.get_pressed()
        dx = (keys[pygame.K_d] or keys[pygame.K_RIGHT]) - (keys[pygame.K_a] or keys[pygame.K_LEFT])
        dy = (keys[pygame.K_s] or keys[pygame.K_DOWN]) - (keys[pygame.K_w] or keys[pygame.K_UP])
        if dx or dy:
            self.camera.pan(dx, dy)

    # ------------------------------------------------------------------ rendering
    def draw(self) -> None:
        self.screen.fill(BACKGROUND)
        self._draw_cells()
        self._draw_ui()

    def _draw_cells(self) -> None:
        cam = self.camera
        visible_w, visible_h = cam.visible_cells
        x0, y0 = int(cam.x), int(cam.y)
        x1 = min(self.sim.width, x0 + int(visible_w) + 2)
        y1 = min(self.sim.height, y0 + int(visible_h) + 2)
        if x1 <= x0 or y1 <= y0:
            return
        rgb = grid_to_rgb(self.sim.grid[y0:y1, x0:x1], self.palette)
        # surfarray uses (x, y) indexing, NumPy grids use (row, column).
        surface = pygame.surfarray.make_surface(np.ascontiguousarray(rgb.transpose(1, 0, 2)))
        size = (
            max(1, round((x1 - x0) * cam.cell_pixels)),
            max(1, round((y1 - y0) * cam.cell_pixels)),
        )
        surface = pygame.transform.scale(surface, size)
        offset = (round((x0 - cam.x) * cam.cell_pixels), round((y0 - cam.y) * cam.cell_pixels))
        self.screen.blit(surface, offset)

    def _draw_ui(self) -> None:
        if self.stop_reason is not None:
            state = f"STOPPED: {self.stop_reason.value}"
        else:
            state = "PAUSED" if self.paused else "RUNNING"
        lines = [
            f"Step: {self.sim.step_count}",
            f"Zoom: {self.camera.zoom:.2f}x",
            f"Speed: {self.camera.speed:g}x",
            state,
        ]
        lines += [f"Species {s}: {n}" for s, n in self.sim.population().items()]
        self._draw_text_panel(lines, TEXT_COLOR, line_height=25, right_aligned=False)
        self._draw_text_panel(CONTROLS, HELP_COLOR, line_height=20, right_aligned=True)

    def _draw_text_panel(
        self,
        lines: Sequence[str],
        color: tuple[int, int, int],
        line_height: int,
        right_aligned: bool,
    ) -> None:
        """Draw lines of text on a translucent panel in a top corner of the screen."""
        texts = [self.font.render(line, True, color) for line in lines]
        width = max(t.get_width() for t in texts) + 2 * PANEL_PADDING
        height = line_height * len(texts) + 2 * PANEL_PADDING
        left = self.config.screen_width - width - 5 if right_aligned else 5
        panel = pygame.Surface((width, height), pygame.SRCALPHA)
        panel.fill(PANEL_COLOR)
        self.screen.blit(panel, (left, 5))
        for i, text in enumerate(texts):
            x = (
                left + width - PANEL_PADDING - text.get_width()
                if right_aligned
                else left + PANEL_PADDING
            )
            self.screen.blit(text, (x, 5 + PANEL_PADDING + i * line_height))

    def save_screenshot(self, path: str | Path) -> None:
        self.draw()
        pygame.image.save(self.screen, str(path))

    # ------------------------------------------------------------------ main loop
    def run(self, max_frames: int | None = None, realtime: bool = True) -> StopReason | None:
        """Main loop.

        ``max_frames`` ends the loop after that many frames (useful for demos and tests).
        With ``realtime=False`` the simulation advances once per frame and the frame rate is not
        capped, which makes headless runs fast and deterministic.
        """
        frames = 0
        try:
            while self.running and (max_frames is None or frames < max_frames):
                for event in pygame.event.get():
                    self.handle_event(event)
                self.handle_held_keys()

                if not self.paused:
                    now = pygame.time.get_ticks()
                    if not realtime or now - self._last_update_ms >= self.update_interval_ms:
                        self._last_update_ms = now
                        self.advance()

                self.draw()
                pygame.display.flip()
                if realtime:
                    self.clock.tick(DISPLAY_FPS)
                frames += 1
        finally:
            self.close()
        return self.stop_reason

    def close(self) -> None:
        pygame.quit()
