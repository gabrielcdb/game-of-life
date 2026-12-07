"""Unit tests for the pygame-free camera model."""

from __future__ import annotations

import pytest

from game_of_life.camera import MAX_SPEED, MAX_ZOOM, MIN_SPEED, MIN_ZOOM, Camera


@pytest.fixture
def cam() -> Camera:
    return Camera(
        grid_width=150, grid_height=100, screen_width=1200, screen_height=800, cell_size=8
    )


def test_whole_grid_visible_at_zoom_one(cam):
    assert cam.visible_cells == (150, 100)


def test_zoom_limits(cam):
    for _ in range(50):
        cam.zoom_in()
    assert cam.zoom == MAX_ZOOM
    for _ in range(50):
        cam.zoom_out()
    assert cam.zoom == MIN_ZOOM


def test_zoom_in_keeps_centre(cam):
    cam.zoom_in()
    visible_w, visible_h = cam.visible_cells
    assert cam.x + visible_w / 2 == pytest.approx(75)
    assert cam.y + visible_h / 2 == pytest.approx(50)


def test_pan_is_clamped_to_grid(cam):
    cam.set_zoom(2.0)
    for _ in range(100):
        cam.pan(1, 1)
    assert cam.x == pytest.approx(150 - 75)
    assert cam.y == pytest.approx(100 - 50)
    for _ in range(100):
        cam.pan(-1, -1)
    assert (cam.x, cam.y) == (0, 0)


def test_pan_never_negative_when_zoomed_out(cam):
    # The original clamp could push the camera to negative coordinates when zoomed out.
    cam.set_zoom(0.5)
    cam.pan(1, 1)
    assert (cam.x, cam.y) == (0, 0)


def test_auto_dezoom_stops_at_minimum(cam):
    for _ in range(1000):
        cam.auto_dezoom(rate=0.01, minimum=0.3)
    assert cam.zoom == pytest.approx(0.3)


def test_speed_limits(cam):
    for _ in range(20):
        cam.faster()
    assert cam.speed == MAX_SPEED
    for _ in range(20):
        cam.slower()
    assert cam.speed == MIN_SPEED


def test_reset(cam):
    cam.set_zoom(3)
    cam.pan(1, 1)
    cam.reset()
    assert (cam.zoom, cam.x, cam.y) == (1.0, 0.0, 0.0)
