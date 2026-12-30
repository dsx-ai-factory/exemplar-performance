# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helper for parsers of tools that print ``Key: value`` lines."""

from __future__ import annotations


def read_key_values(stdout: str) -> dict[str, str]:
    """Map each ``Key: value`` line to its stripped value; the first occurrence wins.

    Indented lines continue the previous value and blank lines end the first
    record (as in ``dpkg -s`` output), so both are skipped.
    """
    fields: dict[str, str] = {}
    for line in stdout.splitlines():
        if not line.strip():
            if fields:
                break
            continue
        if line[0].isspace() or ":" not in line:
            continue
        key, _, value = line.partition(":")
        fields.setdefault(key.strip(), value.strip())
    return fields
