# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parser for ``free -h --si``."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from llmb_collector.models import VOLATILE, ParsedOutput
from llmb_collector.parsers._values import to_text

_COLUMNS = {
    "total": "total",
    "used": "used",
    "free": "free",
    "shared": "shared",
    "buffers": "buffers",
    "cache": "cache",
    "cached": "cache",
    "buff/cache": "buff_cache",
    "available": "available",
}


class MemoryUsage(BaseModel):
    """One ``free`` row; sizes stay as printed (``2.1T``, ``65G``, ``0B``)."""

    model_config = ConfigDict(extra="forbid")

    total: str | None = None
    used: str | None = Field(default=None, json_schema_extra=VOLATILE)
    free: str | None = Field(default=None, json_schema_extra=VOLATILE)
    shared: str | None = Field(default=None, json_schema_extra=VOLATILE)
    buffers: str | None = Field(default=None, json_schema_extra=VOLATILE)
    cache: str | None = Field(default=None, json_schema_extra=VOLATILE)
    buff_cache: str | None = Field(default=None, json_schema_extra=VOLATILE)
    available: str | None = Field(default=None, json_schema_extra=VOLATILE)


class FreeInfo(ParsedOutput):
    memory: MemoryUsage
    swap: MemoryUsage | None = None


def _row(name: str, header: list[str], values: list[str]) -> MemoryUsage:
    row = MemoryUsage(
        **{
            _COLUMNS[column]: to_text(value)
            for column, value in zip(header, values, strict=False)
            if column in _COLUMNS
        }
    )
    if row.total is None or row.used is None or row.free is None:
        raise ValueError(f"incomplete {name} row")
    return row


def parse_free(stdout: str) -> FreeInfo:
    """Parse the ``Mem:`` and ``Swap:`` rows against the header's column names."""
    lines = [line.split() for line in stdout.splitlines() if line.strip()]
    if not lines or lines[0][0].endswith(":"):
        raise ValueError("no free header line found")
    header, rows = lines[0], {line[0]: line[1:] for line in lines[1:]}
    if "Mem:" not in rows:
        raise ValueError("no Mem: row found")
    swap = rows.get("Swap:")
    return FreeInfo(
        memory=_row("Mem:", header, rows["Mem:"]),
        swap=_row("Swap:", header, swap) if swap is not None else None,
    )
