# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Client for the ``openshell`` CLI, usable outside the Harbor subprocess."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Mapping

OPENSHELL_BIN_ENV = "TASKTRACE_CAPTURE_OPENSHELL_BIN"
OPENSHELL_OWNER_LABEL = "tasktrace-capture-owner"
DOCS_URL = "https://docs.nvidia.com/openshell/latest/"
PLAIN_OUTPUT_ENV = {"NO_COLOR": "1", "OPENSHELL_COLOR": "never"}
_LIST_PAGE_SIZE = "1000"
_TAIL_CHARS = 2000


def openshell_binary() -> str | None:
    """The OpenShell CLI, or None; an explicit ``TASKTRACE_CAPTURE_OPENSHELL_BIN`` never falls back to PATH."""
    explicit = os.environ.get(OPENSHELL_BIN_ENV, "").strip()
    if explicit:
        return shutil.which(os.path.expanduser(explicit))
    return shutil.which("openshell")


def run(
    binary: str, *args: str, timeout: float, env: Mapping[str, str] | None = None
) -> subprocess.CompletedProcess[str] | None:
    """Run ``binary *args`` with captured, uncolored output; None if it cannot start or times out."""
    try:
        return subprocess.run(
            [binary, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            env={**(os.environ if env is None else env), **PLAIN_OUTPUT_ENV},
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def output_tail(output: str | bytes) -> str:
    """The end of a command's output, for an error message."""
    text = (output.decode(errors="replace") if isinstance(output, bytes) else output).strip()
    return text if len(text) <= _TAIL_CHARS else "..." + text[-_TAIL_CHARS:]


def parse_version(output: str) -> str | None:
    """The version in ``openshell --version`` output."""
    match = re.search(r"(?<![\w.])v?(\d+\.\d+(?:\.\d+)?(?:[-+][0-9A-Za-z.\-]+)?)", output)
    return match.group(1) if match else None


def parse_status(output: str) -> tuple[bool, str | None]:
    """``(connected, gateway_version)`` from ``openshell status`` output."""
    status = re.search(r"^\s*Status:\s*(.+?)\s*$", output, re.MULTILINE | re.IGNORECASE)
    connected = status is not None and status.group(1).lower().startswith("connected")
    version = re.search(r"^\s*Version:\s*(\S+)", output, re.MULTILINE | re.IGNORECASE)
    return connected, version.group(1) if version else None


def parse_compute_drivers(output: str) -> list[str] | None:
    """Compute driver names from ``openshell gateway info -o json``; None when it lists none."""
    try:
        info = json.loads(output)
    except ValueError:
        return None
    drivers = info.get("compute_drivers") if isinstance(info, dict) else None
    if not isinstance(drivers, list):
        return None
    names = [d["name"] for d in drivers if isinstance(d, dict) and isinstance(d.get("name"), str)]
    return names or None


def owner_sandboxes(owner: str, binary: str) -> list[dict] | None:
    """The sandboxes labelled with this invocation's owner id, or None when they cannot be listed."""
    if not owner:
        return None
    selector = f"{OPENSHELL_OWNER_LABEL}={owner}"
    result = run(
        binary, "sandbox", "list", "-o", "json", "--page-size", _LIST_PAGE_SIZE, "--selector", selector, timeout=10
    )
    if result is None or result.returncode != 0:
        return None
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None
    records = payload.get("sandboxes") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        return None
    return [
        record
        for record in records
        if isinstance(record, dict)
        and isinstance(record.get("name"), str)
        and record["name"]
        and isinstance(record.get("labels"), dict)
        and record["labels"].get(OPENSHELL_OWNER_LABEL) == owner
    ]


def delete_owner_sandboxes(owner: str) -> None:
    """Delete every sandbox labelled with this owner id; nothing when they cannot be listed."""
    binary = openshell_binary()
    if binary is None:
        return
    names = [record["name"] for record in owner_sandboxes(owner, binary) or []]
    if names:
        run(binary, "sandbox", "delete", *names, timeout=60 + 10 * len(names))


def count_ready_sandboxes(owner: str) -> int | None:
    """How many of this owner's sandboxes are in the ``Ready`` phase; None when unknown."""
    binary = openshell_binary()
    records = owner_sandboxes(owner, binary) if binary is not None else None
    if records is None:
        return None
    return sum(1 for record in records if record.get("phase") == "Ready")
