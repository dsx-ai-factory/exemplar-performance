# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parser for ``dpkg -s <package>``."""

from __future__ import annotations

from llmb_collector.models import ParsedOutput
from llmb_collector.parsers._text import read_key_values
from llmb_collector.parsers._values import to_int, to_text


class DpkgStatusInfo(ParsedOutput):
    """One package's status record; maintainer and dependency fields are left out."""

    package: str
    status: str | None = None
    version: str | None = None
    architecture: str | None = None
    source: str | None = None
    installed_size_kib: int | None = None


def parse_dpkg_status(stdout: str) -> DpkgStatusInfo:
    """Parse the first package record printed by ``dpkg -s``."""
    fields = read_key_values(stdout)
    package = to_text(fields.get("Package"))
    if package is None:
        raise ValueError("no Package field found")
    return DpkgStatusInfo(
        package=package,
        status=to_text(fields.get("Status")),
        version=to_text(fields.get("Version")),
        architecture=to_text(fields.get("Architecture")),
        source=to_text(fields.get("Source")),
        installed_size_kib=to_int(fields.get("Installed-Size")),
    )
