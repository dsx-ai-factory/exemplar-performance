# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parser for ``lsblk -O --json``."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from llmb_collector.models import UNORDERED, ParsedOutput
from llmb_collector.parsers._json import load_json_object
from llmb_collector.parsers._values import to_text


class BlockDevice(BaseModel):
    """One block device; serials, WWNs, UUIDs and labels are left out on purpose."""

    model_config = ConfigDict(extra="forbid")

    name: str
    type: str
    size: str | None = None
    model: str | None = None
    transport: str | None = None
    rotational: bool | None = None
    read_only: bool | None = None
    removable: bool | None = None
    fstype: str | None = None
    mountpoints: list[str] = Field(default_factory=list)
    children: list[BlockDevice] = Field(default_factory=list)


class LsblkInfo(ParsedOutput):
    devices: list[BlockDevice] = Field(json_schema_extra=UNORDERED)


def _flag(value: Any) -> bool | None:
    """Older lsblk prints flags as ``"0"``/``"1"`` strings instead of booleans."""
    if isinstance(value, bool) or value is None:
        return value
    return {"0": False, "1": True}.get(str(value))


def _device(data: Any) -> BlockDevice:
    if not isinstance(data, dict):
        raise TypeError(f"expected a block device object, got {type(data).__name__}")
    mountpoints = data.get("mountpoints") or [data.get("mountpoint")]
    return BlockDevice(
        name=data.get("name"),
        type=data.get("type"),
        size=to_text(data.get("size")),
        model=to_text(data.get("model")),
        transport=to_text(data.get("tran")),
        rotational=_flag(data.get("rota")),
        read_only=_flag(data.get("ro")),
        removable=_flag(data.get("rm")),
        fstype=to_text(data.get("fstype")),
        mountpoints=[m for m in mountpoints if m],
        children=[_device(child) for child in data.get("children") or []],
    )


def parse_lsblk(stdout: str) -> LsblkInfo:
    """Parse the block device tree, keeping partitions and other children nested."""
    devices = load_json_object(stdout).get("blockdevices")
    if devices is None:
        raise ValueError("no blockdevices list found")
    if not isinstance(devices, list):
        raise TypeError(f"expected a blockdevices list, got {type(devices).__name__}")
    return LsblkInfo(devices=[_device(device) for device in devices])
