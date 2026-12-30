# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare results from different nodes and say why they differ."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Mapping
from typing import Any

from pydantic import BaseModel
from pydantic.fields import FieldInfo

from llmb_collector.models import CommandResultV2, ParsedOutput
from llmb_collector.parsers.lsblk import BlockDevice, LsblkInfo

MAX_VALUE_LENGTH = 80


def _marked(field: FieldInfo, mark: str) -> bool:
    extra = field.json_schema_extra
    return isinstance(extra, dict) and bool(extra.get(mark))


def _sort_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def stable(value: Any) -> Any:
    """A value for comparing nodes.

    Fields marked volatile are dropped at any depth, and lists marked unordered
    are sorted. Models keep their class name, so different types never match.
    """
    if isinstance(value, BaseModel):
        fields = {}
        for name, field in type(value).model_fields.items():
            if _marked(field, "volatile"):
                continue
            item = stable(getattr(value, name))
            if _marked(field, "unordered"):
                item = sorted(item, key=_sort_key)
            fields[name] = item
        return (type(value).__name__, fields)
    if isinstance(value, list | tuple):
        return [stable(item) for item in value]
    if isinstance(value, dict):
        return {key: stable(item) for key, item in value.items()}
    return value


def is_failed(result: CommandResultV2) -> bool:
    return result.exit_code != 0 or result.timed_out or result.exception is not None


def _group(values: Mapping[str, Any]) -> list[tuple[Any, list[str]]]:
    """Nodes grouped by equal value, largest group first."""
    groups: list[tuple[Any, list[str]]] = []
    for node in sorted(values):
        for value, nodes in groups:
            if value == values[node]:
                nodes.append(node)
                break
        else:
            groups.append((values[node], [node]))
    return sorted(groups, key=lambda group: (-len(group[1]), group[1][0]))


def _nodes(nodes: list[str]) -> str:
    return ", ".join(nodes)


def _variants(groups: list[tuple[Any, list[str]]]) -> str:
    return f"{len(groups)} variants: " + " | ".join(_nodes(n) for _, n in groups)


def _quoted(value: str) -> str:
    if len(value) > MAX_VALUE_LENGTH:
        value = value[: MAX_VALUE_LENGTH - 3] + "..."
    return json.dumps(value, ensure_ascii=False)


def _values(groups: list[tuple[Any, list[str]]], none: str) -> str:
    def shown(value: Any) -> str:
        if value is None:
            return none
        return _quoted(value) if isinstance(value, str) else str(value)

    return "; ".join(f"{shown(value)} on {_nodes(nodes)}" for value, nodes in groups)


def explain_env(values: Mapping[str, str | None]) -> list[str]:
    """Why an environment variable differs, given its value on each node."""
    return [_values(_group(values), "unset")]


def _outcome(result: CommandResultV2) -> str:
    if result.timed_out:
        return "timed out"
    if result.exception is not None:
        return f"failed to run ({result.exception})"
    return f"exit code {result.exit_code}"


def explain_command(results: Mapping[str, CommandResultV2 | None]) -> list[str]:
    """Why a command's results differ, given each node's result or ``None``."""
    present = {node: result for node, result in results.items() if result is not None}
    missing = sorted(node for node, result in results.items() if result is None)
    reasons = [f"not collected on {_nodes(missing)}"] if missing else []
    if len(present) < 2:
        return reasons
    for describe in (_outcome, lambda result: f"`{result.command}`"):
        groups = _group({node: describe(result) for node, result in present.items()})
        if len(groups) > 1:
            reasons.append("; ".join(f"{label} on {_nodes(nodes)}" for label, nodes in groups))
            return reasons
    groups = _group({node: result.exception for node, result in present.items()})
    if len(groups) > 1:
        reasons.append(f"exception: {_values(groups, 'none')}")
        return reasons
    if is_failed(next(iter(present.values()))):
        groups = _group({node: result.stderr for node, result in present.items()})
        if len(groups) > 1:
            reasons.append(f"stderr has {_variants(groups)}")
            return reasons
    reasons.extend(_explain_output(present))
    return reasons


def _explain_output(results: Mapping[str, CommandResultV2]) -> list[str]:
    parsed = {node: result.parsed for node, result in results.items()}
    if None in parsed.values():
        groups = _group({node: result.stdout for node, result in results.items()})
        return [f"stdout has {_variants(groups)}"] if len(groups) > 1 else []
    types = _group({node: type(value).__name__ for node, value in parsed.items()})
    if len(types) > 1:
        return ["parsed as " + "; ".join(f"{name} on {_nodes(nodes)}" for name, nodes in types)]
    explainer = _EXPLAINERS.get(type(next(iter(parsed.values()))))
    if explainer is not None:
        reasons = explainer(parsed)
        if reasons:
            return reasons
    return _explain_fields({node: stable(value) for node, value in parsed.items()})


def _explain_fields(values: Mapping[str, Any]) -> list[str]:
    """Name each top-level parsed field that differs.

    Simple values are shown per node; lists and nested objects get a count of
    variants.
    """
    fields = {node: value[1] for node, value in values.items()}
    reasons = []
    for name in next(iter(fields.values())):
        groups = _group({node: by_name[name] for node, by_name in fields.items()})
        if len(groups) < 2:
            continue
        if all(isinstance(value, str | int | float | bool | None) for value, _ in groups):
            reasons.append(f"{name}: {_values(groups, 'none')}")
        else:
            reasons.append(f"{name} has {_variants(groups)}")
    if reasons:
        return reasons
    groups = _group(values)
    return [f"parsed output has {_variants(groups)}"] if len(groups) > 1 else []


def _natural(name: str) -> list[Any]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def _anonymous(device: BlockDevice, parent: str = "") -> BlockDevice:
    """The device without its name, and partitions without their disk's name.

    The kernel puts a ``p`` between a disk name ending in a digit and the
    partition number, so ``nvme0n1p1`` and ``sda1`` both become ``1``.
    """
    if not parent:
        name = ""
    elif device.name.startswith(parent):
        name = device.name[len(parent) :]
        if parent[-1].isdigit() and name.startswith("p"):
            name = name[1:]
    else:
        name = device.name
    children = [_anonymous(child, device.name) for child in device.children]
    return device.model_copy(update={"name": name, "children": children})


def _identity(device: BlockDevice) -> str:
    return _sort_key(stable(_anonymous(device)))


def _describe(device: BlockDevice) -> str:
    details = [device.size] if device.size else []
    partitions = sum(child.type == "part" for child in device.children)
    if partitions:
        details.append(f"{partitions} partition{'' if partitions == 1 else 's'}")
    details.extend(f"in {child.type} {child.name}" for child in device.children if child.type != "part")
    label = device.model or device.type
    return f"{label} ({', '.join(details)})" if details else label


def _explain_lsblk(parsed: Mapping[str, LsblkInfo]) -> list[str]:
    """Tell renamed devices apart from different hardware."""
    devices = {node: {device.name: device for device in info.devices} for node, info in parsed.items()}
    descriptions = {_identity(device): _describe(device) for by_name in devices.values() for device in by_name.values()}
    counts = {node: Counter(_identity(device) for device in by_name.values()) for node, by_name in devices.items()}
    first = next(iter(counts.values()))
    if all(count == first for count in counts.values()):
        names = {name for by_name in devices.values() for name in by_name}
        reasons = []
        for name in sorted(names, key=_natural):
            groups = _group(
                {node: _identity(by_name[name]) if name in by_name else None for node, by_name in devices.items()}
            )
            if len(groups) > 1:
                reasons.append(
                    f"{name} is "
                    + "; ".join(
                        f"{'missing' if identity is None else descriptions[identity]}" f" on {_nodes(nodes)}"
                        for identity, nodes in groups
                    )
                )
        if not reasons:
            return []
        return ["same devices on every node, under different names", *reasons]
    changed = {}
    for identity in sorted(descriptions, key=descriptions.__getitem__):
        groups = _group({node: count[identity] for node, count in counts.items()})
        if len(groups) > 1:
            changed[identity] = groups
    labels = [descriptions[identity] for identity in changed]
    if len(set(labels)) < len(labels):
        return []
    return ["different devices on some nodes"] + [
        f"{descriptions[identity]}: " + "; ".join(f"{count} on {_nodes(nodes)}" for count, nodes in groups)
        for identity, groups in changed.items()
    ]


_EXPLAINERS: dict[type[ParsedOutput], Callable[[Mapping[str, Any]], list[str]]] = {
    LsblkInfo: _explain_lsblk,
}
