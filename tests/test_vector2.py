"""Tests unitaires pour Vector2."""

from __future__ import annotations

import math

import pytest

from backend.simulation.utils.vector2 import Vector2


def test_addition() -> None:
    assert Vector2(1, 2) + Vector2(3, 4) == Vector2(4, 6)


def test_subtraction() -> None:
    assert Vector2(5, 5) - Vector2(2, 1) == Vector2(3, 4)


def test_scalar_multiplication() -> None:
    assert Vector2(2, 3) * 2 == Vector2(4, 6)
    assert 2 * Vector2(2, 3) == Vector2(4, 6)


def test_division_by_zero_raises() -> None:
    with pytest.raises(ZeroDivisionError):
        Vector2(1, 1) / 0


def test_length() -> None:
    assert Vector2(3, 4).length() == pytest.approx(5.0)


def test_normalized_unit_length() -> None:
    v = Vector2(3, 4).normalized()
    assert v.length() == pytest.approx(1.0)


def test_normalized_zero_vector_stays_zero() -> None:
    assert Vector2.zero().normalized() == Vector2.zero()


def test_clamped_does_not_exceed_max() -> None:
    v = Vector2(10, 0).clamped(max_length=3)
    assert v.length() == pytest.approx(3.0)


def test_clamped_leaves_shorter_vector_untouched() -> None:
    v = Vector2(1, 0)
    assert v.clamped(max_length=5) == v


def test_distance_to() -> None:
    assert Vector2(0, 0).distance_to(Vector2(3, 4)) == pytest.approx(5.0)


def test_from_angle_zero_is_unit_x() -> None:
    v = Vector2.from_angle(0.0)
    assert v.x == pytest.approx(1.0)
    assert v.y == pytest.approx(0.0)


def test_from_angle_quarter_turn_is_unit_y() -> None:
    v = Vector2.from_angle(math.pi / 2)
    assert v.x == pytest.approx(0.0, abs=1e-9)
    assert v.y == pytest.approx(1.0)


def test_dot_product() -> None:
    assert Vector2(1, 0).dot(Vector2(0, 1)) == pytest.approx(0.0)
    assert Vector2(2, 3).dot(Vector2(4, 5)) == pytest.approx(23.0)


def test_immutability() -> None:
    """Vector2 doit être gelé : toute tentative de mutation doit échouer."""
    v = Vector2(1, 1)
    with pytest.raises(Exception):
        v.x = 5  # type: ignore[misc]
