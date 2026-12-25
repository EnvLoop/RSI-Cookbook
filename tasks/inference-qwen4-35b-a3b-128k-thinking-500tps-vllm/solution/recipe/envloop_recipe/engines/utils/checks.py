"""Scalar validators shared by every engine layer."""

from __future__ import annotations

import math


def positive_integer(name: str, value: object, *, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def finite_number(
    name: str, value: object, *, minimum: float = 0, strict: bool = False
) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or (value <= minimum if strict else value < minimum)
    ):
        raise ValueError(
            f"{name} must be a finite number {'>' if strict else '>='} {minimum}"
        )
