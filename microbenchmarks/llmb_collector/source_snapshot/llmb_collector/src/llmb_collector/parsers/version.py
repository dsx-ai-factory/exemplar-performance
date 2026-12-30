# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parser for one-line ``<tool> --version`` style output."""

from __future__ import annotations

import re

from llmb_collector.models import ParsedOutput

_VERSION_LINE = re.compile(r"^(?:(?P<name>[A-Za-z][\w-]*)\s+)?v?(?P<version>\d[\w.+-]*)$")


class VersionInfo(ParsedOutput):
    name: str | None = None
    version: str


def parse_version(stdout: str) -> VersionInfo:
    """Parse ``3.4.1``, ``slurm 23.02.5`` or ``Python 3.12.12``."""
    lines = stdout.strip().splitlines()
    first_line = lines[0].strip() if lines else ""
    match = _VERSION_LINE.match(first_line)
    if match is None:
        raise ValueError(f"no version string found in {first_line!r}")
    return VersionInfo(name=match["name"], version=match["version"])
