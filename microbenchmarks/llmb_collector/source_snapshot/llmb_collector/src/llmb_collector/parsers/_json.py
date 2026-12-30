# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helper for parsers of tools that print JSON."""

from __future__ import annotations

import json
from typing import Any


def load_json_object(stdout: str) -> dict[str, Any]:
    """Decode ``stdout`` as a JSON object, raising ``ValueError`` or ``TypeError`` otherwise."""
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as e:
        raise ValueError(f"stdout is not JSON ({e})") from None
    if not isinstance(data, dict):
        raise TypeError(f"expected a JSON object, got {type(data).__name__}")
    return data
