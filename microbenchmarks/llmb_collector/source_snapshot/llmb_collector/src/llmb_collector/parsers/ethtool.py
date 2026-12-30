# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parser for ``ethtool <interface>``, run once per interface."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict

from llmb_collector.models import ParsedOutput
from llmb_collector.parsers._values import strip_unit, to_int, to_text

_SETTINGS = re.compile(r"^Settings for (\S+):$")
_YES_NO = {"yes": True, "no": False, "on": True, "off": False}


class EthtoolInterface(BaseModel):
    """One interface's link settings; ``None`` where ethtool reports ``Unknown!``."""

    model_config = ConfigDict(extra="forbid")

    name: str
    speed_mbps: int | None = None
    duplex: str | None = None
    port: str | None = None
    auto_negotiation: bool | None = None
    link_detected: bool | None = None


class EthtoolInfo(ParsedOutput):
    interfaces: list[EthtoolInterface]


def _known(value: str | None) -> str | None:
    text = to_text(value)
    return None if text is None or text.startswith("Unknown!") else text


def _interface(name: str, fields: dict[str, str]) -> EthtoolInterface:
    return EthtoolInterface(
        name=name,
        speed_mbps=to_int(strip_unit(fields.get("Speed"), "Mb/s")),
        duplex=_known(fields.get("Duplex")),
        port=_known(fields.get("Port")),
        auto_negotiation=_YES_NO.get(fields.get("Auto-negotiation", "")),
        link_detected=_YES_NO.get(fields.get("Link detected", "")),
    )


def parse_ethtool(stdout: str) -> EthtoolInfo:
    """Parse each ``Settings for <interface>:`` block; other lines are skipped.

    Interfaces that ethtool can't read print nothing to stdout, so they are absent.
    """
    blocks: list[tuple[str, dict[str, str]]] = []
    for line in stdout.splitlines():
        if match := _SETTINGS.match(line):
            blocks.append((match[1], {}))
            continue
        if not blocks or not line.startswith("\t") or ":" not in line:
            continue
        key, _, value = line.strip().partition(":")
        blocks[-1][1].setdefault(key.strip(), value.strip())
    if not blocks:
        raise ValueError("no ethtool settings found")
    return EthtoolInfo(interfaces=[_interface(name, fields) for name, fields in blocks])
