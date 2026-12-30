# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parsers for ``ibstat`` and ``ibstat -l``."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from llmb_collector.models import ParsedOutput
from llmb_collector.parsers._values import to_float, to_int, to_text

_CA_HEADER = re.compile(r"^CA '([^']+)'$")
_PORT_HEADER = re.compile(r"^Port (\d+):$")


class IbstatPort(BaseModel):
    """One CA port; GUIDs, LIDs and the capability mask are left out."""

    model_config = ConfigDict(extra="forbid")

    port: int
    state: str | None = None
    physical_state: str | None = None
    rate_gbps: float | None = None
    link_layer: str | None = None


class IbstatCa(BaseModel):
    """One channel adapter; its GUIDs are left out."""

    model_config = ConfigDict(extra="forbid")

    name: str
    ca_type: str | None = None
    num_ports: int | None = None
    firmware_version: str | None = None
    hardware_version: str | None = None
    ports: list[IbstatPort] = Field(default_factory=list)


class IbstatInfo(ParsedOutput):
    cas: list[IbstatCa]


class IbstatListInfo(ParsedOutput):
    cas: list[str]


def _first_number(value: str | None) -> float | None:
    """The leading number of a value such as ``"2.5"`` or ``"400"``."""
    text = to_text(value)
    return to_float(text.split()[0]) if text else None


def _port(number: int, fields: dict[str, str]) -> IbstatPort:
    return IbstatPort(
        port=number,
        state=to_text(fields.get("State")),
        physical_state=to_text(fields.get("Physical state")),
        rate_gbps=_first_number(fields.get("Rate")),
        link_layer=to_text(fields.get("Link layer")),
    )


def _ca(name: str, fields: dict[str, str], ports: list[tuple[int, dict[str, str]]]) -> IbstatCa:
    return IbstatCa(
        name=name,
        ca_type=to_text(fields.get("CA type")),
        num_ports=to_int(fields.get("Number of ports")),
        firmware_version=to_text(fields.get("Firmware version")),
        hardware_version=to_text(fields.get("Hardware version")),
        ports=[_port(number, port_fields) for number, port_fields in ports],
    )


def parse_ibstat(stdout: str) -> IbstatInfo:
    """Parse each ``CA '<name>'`` block and its ``Port <n>:`` sections."""
    cas: list[tuple[str, dict[str, str], list[tuple[int, dict[str, str]]]]] = []
    for line in stdout.splitlines():
        text = line.strip()
        if not text:
            continue
        if match := _CA_HEADER.match(text):
            cas.append((match[1], {}, []))
            continue
        if not cas:
            continue
        _, ca_fields, ports = cas[-1]
        if match := _PORT_HEADER.match(text):
            ports.append((int(match[1]), {}))
            continue
        key, sep, value = text.partition(":")
        if not sep:
            continue
        target = ports[-1][1] if ports and line.startswith("\t\t") else ca_fields
        target.setdefault(key.strip(), value.strip())
    if not cas:
        raise ValueError("no ibstat CA found")
    return IbstatInfo(cas=[_ca(name, fields, ports) for name, fields, ports in cas])


def parse_ibstat_list(stdout: str) -> IbstatListInfo:
    """Parse the one-CA-name-per-line output of ``ibstat -l``."""
    names = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not names:
        raise ValueError("no CA names found")
    for name in names:
        if len(name.split()) != 1:
            raise ValueError(f"unexpected ibstat -l line {name!r}")
    return IbstatListInfo(cas=names)
