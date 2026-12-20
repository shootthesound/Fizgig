"""SenseNova Turbo previews must use the Turbo arm's recipe."""
from types import SimpleNamespace

from fizgig.sensenova.driver import SenseNovaU16Driver


def _speed(steps=8, cfg=1.0):
    return SimpleNamespace(steps=steps, cfg=cfg)


def test_preview_recipe_locks_to_speed():
    drv = SenseNovaU16Driver()
    assert drv.preview_recipe(40, 4.0, _speed()) == (8, 1.0)


def test_speed_enabled_requires_positive_strength():
    drv = SenseNovaU16Driver()
    assert drv.speed_enabled(1.0) is True
    assert drv.speed_enabled(0.0) is False
