# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parsers for ``rdma link``, ``rdma dev`` and ``rdma statistic``."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from llmb_collector.models import VOLATILE, ParsedOutput
from llmb_collector.parsers._values import to_text

_LINK = re.compile(r"^(\S+)/(\d+)$")
_DEV_INDEX = re.compile(r"^(\d+):$")
_COUNTER = re.compile(r"^-?\d+$")


class RdmaLink(BaseModel):
    """One device port; the subnet prefix and LIDs are left out."""

    model_config = ConfigDict(extra="forbid")

    device: str
    port: int
    state: str | None = None
    physical_state: str | None = None
    netdev: str | None = None


class RdmaLinkInfo(ParsedOutput):
    links: list[RdmaLink]


class RdmaDev(BaseModel):
    """One RDMA device; its GUIDs are left out."""

    model_config = ConfigDict(extra="forbid")

    index: int
    name: str
    node_type: str | None = None
    fw: str | None = None


class RdmaDevInfo(ParsedOutput):
    devices: list[RdmaDev]


class RdmaLinkStatistics(BaseModel):
    """Counters of one device port, by the driver's names; ``-1`` means unsupported."""

    model_config = ConfigDict(extra="forbid")

    device: str
    port: int
    counters: dict[str, int] = Field(json_schema_extra=VOLATILE)


class RdmaStatisticInfo(ParsedOutput):
    links: list[RdmaLinkStatistics]


def _pairs(tokens: list[str]) -> dict[str, str]:
    """Map ``key value`` token pairs; the first occurrence of a key wins."""
    if len(tokens) % 2:
        raise ValueError(f"unpaired rdma attribute {tokens[-1]!r}")
    pairs: dict[str, str] = {}
    for key, value in zip(tokens[::2], tokens[1::2], strict=True):
        pairs.setdefault(key, value)
    return pairs


def _link_lines(stdout: str) -> list[tuple[str, int, dict[str, str]]]:
    """Split ``link <device>/<port> key value ...`` lines."""
    links = []
    for line in stdout.splitlines():
        tokens = line.split()
        if len(tokens) < 2 or tokens[0] != "link":
            continue
        match = _LINK.match(tokens[1])
        if not match:
            raise ValueError(f"unexpected rdma link name {tokens[1]!r}")
        links.append((match[1], int(match[2]), _pairs(tokens[2:])))
    if not links:
        raise ValueError("no rdma link lines found")
    return links


def parse_rdma_link(stdout: str) -> RdmaLinkInfo:
    """Parse the state, physical state and netdev of each link."""
    return RdmaLinkInfo(
        links=[
            RdmaLink(
                device=device,
                port=port,
                state=to_text(fields.get("state")),
                physical_state=to_text(fields.get("physical_state")),
                netdev=to_text(fields.get("netdev")),
            )
            for device, port, fields in _link_lines(stdout)
        ]
    )


def parse_rdma_statistic(stdout: str) -> RdmaStatisticInfo:
    """Parse every integer counter of each link."""
    return RdmaStatisticInfo(
        links=[
            RdmaLinkStatistics(
                device=device,
                port=port,
                counters={name: int(value) for name, value in fields.items() if _COUNTER.match(value)},
            )
            for device, port, fields in _link_lines(stdout)
        ]
    )


def parse_rdma_dev(stdout: str) -> RdmaDevInfo:
    """Parse ``<index>: <name>: key value ...`` lines."""
    devices = []
    for line in stdout.splitlines():
        tokens = line.split()
        if len(tokens) < 2 or not (match := _DEV_INDEX.match(tokens[0])):
            continue
        fields = _pairs(tokens[2:])
        devices.append(
            RdmaDev(
                index=int(match[1]),
                name=tokens[1].removesuffix(":"),
                node_type=to_text(fields.get("node_type")),
                fw=to_text(fields.get("fw")),
            )
        )
    if not devices:
        raise ValueError("no rdma dev lines found")
    return RdmaDevInfo(devices=devices)
