# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parser for ``lscpu --json``."""

from __future__ import annotations

import re
from typing import Any

from pydantic import Field

from llmb_collector.models import ParsedOutput
from llmb_collector.parsers._json import load_json_object
from llmb_collector.parsers._values import to_int

_NUMA_NODE_CPUS = re.compile(r"^NUMA node(\d+) CPU\(s\)$")
_KNOWN_FIELDS = frozenset(
    {
        "Architecture",
        "Vendor ID",
        "Model name",
        "CPU(s)",
        "Thread(s) per core",
        "Core(s) per socket",
        "Socket(s)",
        "NUMA node(s)",
        "Flags",
    }
)


class LscpuInfo(ParsedOutput):
    architecture: str | None = None
    vendor_id: str | None = None
    model_name: str | None = None
    cpus: int | None = None
    threads_per_core: int | None = None
    cores_per_socket: int | None = None
    sockets: int | None = None
    numa_nodes: int | None = None
    numa_node_cpus: dict[int, str] = Field(default_factory=dict)
    flags: list[str] = Field(default_factory=list)


def _flatten(entries: list[Any], out: dict[str, str]) -> dict[str, str]:
    """Collect ``field: data`` pairs, including nested ``children`` entries."""
    for entry in entries:
        if not isinstance(entry, dict):
            raise TypeError(f"expected an lscpu entry object, got {type(entry).__name__}")
        field = str(entry.get("field") or "").strip().rstrip(":")
        data = entry.get("data")
        if field and data is not None:
            out.setdefault(field, str(data).strip())
        _flatten(entry.get("children") or [], out)
    return out


def parse_lscpu(stdout: str) -> LscpuInfo:
    """Parse the ``lscpu`` field list, flat or nested under ``children``."""
    entries = load_json_object(stdout).get("lscpu")
    if entries is not None and not isinstance(entries, list):
        raise TypeError(f"expected an lscpu list, got {type(entries).__name__}")
    if not entries:
        raise ValueError("no lscpu fields found")
    fields = _flatten(entries, {})
    numa_node_cpus = {int(match[1]): cpus for name, cpus in fields.items() if (match := _NUMA_NODE_CPUS.match(name))}
    if not numa_node_cpus and _KNOWN_FIELDS.isdisjoint(fields):
        raise ValueError("no known lscpu fields found")
    return LscpuInfo(
        architecture=fields.get("Architecture"),
        vendor_id=fields.get("Vendor ID"),
        model_name=fields.get("Model name"),
        cpus=to_int(fields.get("CPU(s)")),
        threads_per_core=to_int(fields.get("Thread(s) per core")),
        cores_per_socket=to_int(fields.get("Core(s) per socket")),
        sockets=to_int(fields.get("Socket(s)")),
        numa_nodes=to_int(fields.get("NUMA node(s)")),
        numa_node_cpus=dict(sorted(numa_node_cpus.items())),
        flags=fields.get("Flags", "").split(),
    )
