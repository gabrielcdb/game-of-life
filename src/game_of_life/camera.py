"""Zoom / pan / speed state of the viewer, kept free of pygame so it can be unit-tested."""

from __future__ import annotations

from dataclasses import dataclass

MIN_ZOOM = 0.1
MAX_ZOOM = 5.0
ZOOM_STEP = 1.25
MIN_SPEED = 0.125
MAX_SPEED = 16.0
PAN_CELLS = 5.0


@dataclass
class Camera:
    """What part of the grid is on screen, and how big it is.

    ``x`` and ``y`` are the grid coordinates of the top-left corner of the screen.
    """

    grid_width: int
    grid_height: int
    screen_width: int
    screen_height: int
    cell_size: int
    zoom: float = 1.0
    x: float = 0.0
    y: float = 0.0
    speed: float = 1.0

    @property
    def cell_pixels(self) -> float:
        """On-screen size of one cell, in pixels."""
        return self.cell_size * self.zoom

    @property
    def visible_cells(self) -> tuple[float, float]:
        """How many cells fit on screen horizontally and vertically."""
        return self.screen_width / self.cell_pixels, self.screen_height / self.cell_pixels

    def reset(self) -> None:
        self.zoom, self.x, self.y = 1.0, 0.0, 0.0

    def clamp(self) -> None:
        """Keep the view inside the grid (top-left aligned when the grid is smaller)."""
        visible_w, visible_h = self.visible_cells
        self.x = min(max(0.0, self.x), max(0.0, self.grid_width - visible_w))
        self.y = min(max(0.0, self.y), max(0.0, self.grid_height - visible_h))

    def set_zoom(self, zoom: float) -> None:
        """Change zoom while keeping the cell at the centre of the screen fixed."""
        visible_w, visible_h = self.visible_cells
        centre_x, centre_y = self.x + visible_w / 2, self.y + visible_h / 2
        self.zoom = min(MAX_ZOOM, max(MIN_ZOOM, zoom))
        visible_w, visible_h = self.visible_cells
        self.x, self.y = centre_x - visible_w / 2, centre_y - visible_h / 2
        self.clamp()

    def zoom_in(self) -> None:
        self.set_zoom(self.zoom * ZOOM_STEP)

    def zoom_out(self) -> None:
        self.set_zoom(self.zoom / ZOOM_STEP)

    def auto_dezoom(self, rate: float, minimum: float) -> None:
        """Slowly zoom out (called once per simulation step) until ``minimum`` is reached."""
        if self.zoom > minimum:
            self.set_zoom(max(minimum, self.zoom - rate))

    def pan(self, dx: int, dy: int) -> None:
        """Move in the direction ``(dx, dy)`` by ``PAN_CELLS`` cells (fewer when zoomed in)."""
        step = PAN_CELLS / self.zoom
        self.x += dx * step
        self.y += dy * step
        self.clamp()

    def faster(self) -> None:
        self.speed = min(MAX_SPEED, self.speed * 2)

    def slower(self) -> None:
        self.speed = max(MIN_SPEED, self.speed / 2)
