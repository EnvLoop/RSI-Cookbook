"""Supported host platform for the frozen native runtime."""

from __future__ import annotations


def validate_host(
    system: str, machine: str, version: tuple[int, int], implementation: str
) -> None:
    if ((system, machine, implementation) != ('linux', 'x86_64', 'cpython')
            or version[0] != 3 or version < (3, 12)):
        raise ValueError("Frozen native runtime requires Linux x86_64 CPython 3.12 or later")
