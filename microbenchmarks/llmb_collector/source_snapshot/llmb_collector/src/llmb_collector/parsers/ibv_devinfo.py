# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parser for ``ibv_devinfo`` and ``ibv_devinfo -v``."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from llmb_collector.models import ParsedOutput
from llmb_collector.parsers._values import to_int, to_text

_LINE = re.compile(r"^(\t*)([^\t:][^:]*):\s*(.*)$")
_CODE_SUFFIX = re.compile(r"\s*\(\d+\)$")


class IbvPort(BaseModel):
    """One device port; the ``active_*`` and ``phys_state`` fields need ``-v``."""

    model_config = ConfigDict(extra="forbid")

    port: int
    state: str | None = None
    max_mtu: int | None = None
    active_mtu: int | None = None
    link_layer: str | None = None
    active_width: str | None = None
    active_speed: str | None = None
    phys_state: str | None = None


class IbvDevice(BaseModel):
    """One RDMA device; GUIDs are left out and the ``max_*`` limits need ``-v``."""

    model_config = ConfigDict(extra="forbid")

    hca_id: str
    transport: str | None = None
    fw_ver: str | None = None
    vendor_id: str | None = None
    vendor_part_id: int | None = None
    hw_ver: str | None = None
    board_id: str | None = None
    phys_port_cnt: int | None = None
    max_qp: int | None = None
    max_cq: int | None = None
    max_mr: int | None = None
    max_pd: int | None = None
    max_srq: int | None = None
    num_comp_vectors: int | None = None
    ports: list[IbvPort] = Field(default_factory=list)


class IbvDevinfoInfo(ParsedOutput):
    devices: list[IbvDevice]


def _name(value: str | None) -> str | None:
    """The value without its numeric code, as in ``PORT_ACTIVE (4)``."""
    text = to_text(value)
    return to_text(_CODE_SUFFIX.sub("", text)) if text else None


def _port(number: int, fields: dict[str, str]) -> IbvPort:
    return IbvPort(
        port=number,
        state=_name(fields.get("state")),
        max_mtu=to_int(_name(fields.get("max_mtu"))),
        active_mtu=to_int(_name(fields.get("active_mtu"))),
        link_layer=_name(fields.get("link_layer")),
        active_width=_name(fields.get("active_width")),
        active_speed=_name(fields.get("active_speed")),
        phys_state=_name(fields.get("phys_state")),
    )


def _device(hca_id: str, fields: dict[str, str], ports: list[tuple[int, dict[str, str]]]) -> IbvDevice:
    return IbvDevice(
        hca_id=hca_id,
        transport=_name(fields.get("transport")),
        fw_ver=to_text(fields.get("fw_ver")),
        vendor_id=to_text(fields.get("vendor_id")),
        vendor_part_id=to_int(fields.get("vendor_part_id")),
        hw_ver=to_text(fields.get("hw_ver")),
        board_id=to_text(fields.get("board_id")),
        phys_port_cnt=to_int(fields.get("phys_port_cnt")),
        max_qp=to_int(fields.get("max_qp")),
        max_cq=to_int(fields.get("max_cq")),
        max_mr=to_int(fields.get("max_mr")),
        max_pd=to_int(fields.get("max_pd")),
        max_srq=to_int(fields.get("max_srq")),
        num_comp_vectors=to_int(fields.get("num_comp_vectors")),
        ports=[_port(number, port_fields) for number, port_fields in ports],
    )


def parse_ibv_devinfo(stdout: str) -> IbvDevinfoInfo:
    """Parse each ``hca_id:`` block; device fields sit one tab deep, port fields three."""
    devices: list[tuple[str, dict[str, str], list[tuple[int, dict[str, str]]]]] = []
    for line in stdout.splitlines():
        match = _LINE.match(line)
        if not match:
            continue
        depth, key, value = len(match[1]), match[2].strip(), match[3].strip()
        if depth == 0 and key == "hca_id":
            if not value:
                raise ValueError("ibv_devinfo hca_id has no value")
            devices.append((value, {}, []))
            continue
        if not devices:
            continue
        _, fields, ports = devices[-1]
        if depth == 2 and key == "port":
            number = to_int(value)
            if number is not None:
                ports.append((number, {}))
        elif depth == 3 and ports:
            ports[-1][1].setdefault(key, value)
        elif depth == 1 and not ports:
            fields.setdefault(key, value)
    if not devices:
        raise ValueError("no ibv_devinfo device found")
    return IbvDevinfoInfo(devices=[_device(hca_id, fields, ports) for hca_id, fields, ports in devices])
