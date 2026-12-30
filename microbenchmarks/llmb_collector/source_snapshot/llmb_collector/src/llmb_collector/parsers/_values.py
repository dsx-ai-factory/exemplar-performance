# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared value conversions for parsers; anything unusable becomes ``None``."""

from __future__ import annotations

import math
from typing import Any


def to_text(value: Any) -> str | None:
    """Stripped text, or ``None`` for ``None`` and blank values."""
    if value is None:
        return None
    return str(value).strip() or None


def to_int(value: Any) -> int | None:
    """A non-negative integer from a decimal string, or ``None`` otherwise."""
    text = to_text(value)
    return int(text) if text is not None and text.isdecimal() else None


def to_float(value: Any) -> float | None:
    """A finite number from a decimal string such as ``"700.00"``, or ``None`` otherwise."""
    text = to_text(value)
    if text is None:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def strip_unit(value: Any, unit: str) -> str | None:
    """The value without a trailing ``unit`` such as ``MiB`` or ``W``, or ``None`` if it lacks one."""
    text = to_text(value)
    if text is None or not text.endswith(unit):
        return None
    return text.removesuffix(unit).strip() or None
