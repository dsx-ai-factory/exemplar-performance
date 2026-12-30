# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parser for ``grep -s -H . /sys/class/dmi/id/<file> ...``."""

from __future__ import annotations

from llmb_collector.models import ParsedOutput
from llmb_collector.parsers._values import to_int, to_text

# Serials, UUIDs and asset tags are never listed in the command.
_FILES = {
    "sys_vendor": "sys_vendor",
    "product_name": "product_name",
    "product_family": "product_family",
    "product_version": "product_version",
    "bios_vendor": "bios_vendor",
    "bios_version": "bios_version",
    "bios_date": "bios_date",
    "chassis_type": "chassis_type",
    "board_vendor": "board_vendor",
    "board_name": "board_name",
}


class DmiInfo(ParsedOutput):
    """DMI strings as the firmware reports them; placeholders such as
    ``To Be Filled By O.E.M.`` are kept."""

    sys_vendor: str | None = None
    product_name: str | None = None
    product_family: str | None = None
    product_version: str | None = None
    bios_vendor: str | None = None
    bios_version: str | None = None
    bios_date: str | None = None
    chassis_type: int | None = None
    board_vendor: str | None = None
    board_name: str | None = None


def parse_dmi(stdout: str) -> DmiInfo:
    """Parse ``path:value`` lines; ``chassis_type`` is the SMBIOS code, such as 23 for rack mount."""
    values: dict[str, str] = {}
    for line in stdout.splitlines():
        path, sep, value = line.partition(":")
        field = _FILES.get(path.rsplit("/", 1)[-1]) if sep else None
        text = to_text(value) if field else None
        if field and text and field not in values:
            values[field] = text
    if not values:
        raise ValueError("no DMI fields found")
    chassis = values.pop("chassis_type", None)
    return DmiInfo(**values, chassis_type=to_int(chassis))
