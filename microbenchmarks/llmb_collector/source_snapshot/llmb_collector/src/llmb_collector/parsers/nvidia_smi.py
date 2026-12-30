# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parser for ``nvidia-smi -q``."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from llmb_collector.models import VOLATILE, ParsedOutput
from llmb_collector.parsers._values import strip_unit, to_float, to_int, to_text

_GPU_HEADER = re.compile(r"^GPU ([0-9A-Fa-f]+:[0-9A-Fa-f]+:[0-9A-Fa-f]+\.[0-9A-Fa-f]+)$")

Tree = dict[str, Any]


class NvidiaGpu(BaseModel):
    """One GPU's configuration and health; serials, UUIDs, fabric IDs and processes are left out."""

    model_config = ConfigDict(extra="forbid")

    bus_id: str
    product_name: str | None = None
    product_brand: str | None = None
    architecture: str | None = None
    vbios_version: str | None = None
    persistence_mode: str | None = None
    mig_mode: str | None = None
    ecc_mode: str | None = None
    compute_mode: str | None = None
    memory_total_mib: int | None = None
    pcie_generation_max: int | None = None
    pcie_generation_current: int | None = Field(default=None, json_schema_extra=VOLATILE)
    pcie_link_width_max: int | None = None
    pcie_link_width_current: int | None = Field(default=None, json_schema_extra=VOLATILE)
    power_limit_w: float | None = None
    max_graphics_clock_mhz: int | None = None
    max_sm_clock_mhz: int | None = None
    max_memory_clock_mhz: int | None = None
    remapped_rows_pending: bool | None = None


class NvidiaSmiInfo(ParsedOutput):
    driver_version: str | None = None
    cuda_version: str | None = None
    attached_gpus: int | None = None
    gpus: list[NvidiaGpu] = Field(default_factory=list)


def _read_tree(lines: list[str]) -> Tree:
    """Nest ``Key : value`` lines by indentation; a key with no value opens a section.

    The first occurrence of a key wins, so repeated per-process entries keep only the first.
    """
    root: Tree = {}
    stack: list[tuple[int, Tree]] = [(-1, root)]
    for line in lines:
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        while stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        key, sep, value = line.strip().partition(":")
        key = key.strip()
        if sep and value.strip():
            parent.setdefault(key, value.strip())
            continue
        section: Tree = {}
        if isinstance(parent.setdefault(key, section), dict):
            stack.append((indent, parent[key]))
    return root


def _get(tree: Tree, *path: str) -> Any:
    """The value at ``path``; nvidia-smi's ``N/A`` (unsupported or unknown) becomes ``None``."""
    node: Any = tree
    for key in path:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return None if node == "N/A" else node


def _measure_int(value: Any, unit: str) -> int | None:
    return to_int(strip_unit(value, unit))


def _power_limit(gpu: Tree) -> float | None:
    """Newer drivers report ``GPU Power Readings / Current Power Limit``, older ones ``Power Readings / Power Limit``."""
    for section, key in (
        ("GPU Power Readings", "Current Power Limit"),
        ("Power Readings", "Power Limit"),
    ):
        limit = to_float(strip_unit(_get(gpu, section, key), "W"))
        if limit is not None:
            return limit
    return None


def _gpu(bus_id: str, gpu: Tree) -> NvidiaGpu:
    link = ("PCI", "GPU Link Info")
    return NvidiaGpu(
        bus_id=bus_id,
        product_name=to_text(_get(gpu, "Product Name")),
        product_brand=to_text(_get(gpu, "Product Brand")),
        architecture=to_text(_get(gpu, "Product Architecture")),
        vbios_version=to_text(_get(gpu, "VBIOS Version")),
        persistence_mode=to_text(_get(gpu, "Persistence Mode")),
        mig_mode=to_text(_get(gpu, "MIG Mode", "Current")),
        ecc_mode=to_text(_get(gpu, "ECC Mode", "Current")),
        compute_mode=to_text(_get(gpu, "Compute Mode")),
        memory_total_mib=_measure_int(_get(gpu, "FB Memory Usage", "Total"), "MiB"),
        pcie_generation_max=to_int(_get(gpu, *link, "PCIe Generation", "Max")),
        pcie_generation_current=to_int(_get(gpu, *link, "PCIe Generation", "Current")),
        pcie_link_width_max=_measure_int(_get(gpu, *link, "Link Width", "Max"), "x"),
        pcie_link_width_current=_measure_int(_get(gpu, *link, "Link Width", "Current"), "x"),
        power_limit_w=_power_limit(gpu),
        max_graphics_clock_mhz=_measure_int(_get(gpu, "Max Clocks", "Graphics"), "MHz"),
        max_sm_clock_mhz=_measure_int(_get(gpu, "Max Clocks", "SM"), "MHz"),
        max_memory_clock_mhz=_measure_int(_get(gpu, "Max Clocks", "Memory"), "MHz"),
        remapped_rows_pending={"Yes": True, "No": False}.get(to_text(_get(gpu, "Remapped Rows", "Pending")) or ""),
    )


def parse_nvidia_smi(stdout: str) -> NvidiaSmiInfo:
    """Parse the driver and CUDA versions and each GPU block of the NVSMI log."""
    header: list[str] = []
    blocks: list[tuple[str, list[str]]] = []
    for line in stdout.splitlines():
        match = _GPU_HEADER.match(line.rstrip())
        if match:
            blocks.append((match[1], []))
        elif blocks:
            blocks[-1][1].append(line)
        else:
            header.append(line)
    top = _read_tree(header)
    if "Driver Version" not in top and not blocks:
        raise ValueError("no nvidia-smi driver version or GPU found")
    attached_gpus = to_int(_get(top, "Attached GPUs"))
    if attached_gpus is not None and attached_gpus != len(blocks):
        raise ValueError(f"nvidia-smi reports {attached_gpus} GPUs but has {len(blocks)} GPU section(s)")
    return NvidiaSmiInfo(
        driver_version=to_text(_get(top, "Driver Version")),
        cuda_version=to_text(_get(top, "CUDA Version")),
        attached_gpus=attached_gpus,
        gpus=[_gpu(bus_id, _read_tree(lines)) for bus_id, lines in blocks],
    )
