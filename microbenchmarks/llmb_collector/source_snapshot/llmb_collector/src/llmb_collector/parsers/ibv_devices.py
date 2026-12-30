# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parser for ``ibv_devices``."""

from __future__ import annotations

import re

from llmb_collector.models import ParsedOutput

_GUID = re.compile(r"^[0-9a-fA-F]{16}$")


class IbvDevicesInfo(ParsedOutput):
    """Device names in listed order; node GUIDs are left out."""

    devices: list[str]


def parse_ibv_devices(stdout: str) -> IbvDevicesInfo:
    """Parse the ``device  node GUID`` table; a header with no rows means no devices."""
    lines = [line.split() for line in stdout.splitlines() if line.strip()]
    if not lines or lines[0][:1] != ["device"]:
        raise ValueError("no ibv_devices header found")
    rows = [row for row in lines[1:] if set(row[0]) != {"-"}]
    for row in rows:
        if len(row) != 2 or not _GUID.match(row[1]):
            raise ValueError(f"unexpected ibv_devices row {' '.join(row)!r}")
    return IbvDevicesInfo(devices=[row[0] for row in rows])
