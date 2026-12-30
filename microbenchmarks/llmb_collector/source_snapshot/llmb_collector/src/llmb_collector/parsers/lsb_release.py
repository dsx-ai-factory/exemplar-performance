# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parser for ``lsb_release -a``."""

from __future__ import annotations

from llmb_collector.models import ParsedOutput
from llmb_collector.parsers._text import read_key_values
from llmb_collector.parsers._values import to_text

_FIELDS = {
    "Distributor ID": "distributor_id",
    "Description": "description",
    "Release": "release",
    "Codename": "codename",
}


class LsbReleaseInfo(ParsedOutput):
    distributor_id: str | None = None
    description: str | None = None
    release: str | None = None
    codename: str | None = None


def parse_lsb_release(stdout: str) -> LsbReleaseInfo:
    """Parse the distribution ID, description, release and codename."""
    fields = read_key_values(stdout)
    values = {field: to_text(fields.get(key)) for key, field in _FIELDS.items()}
    if not any(values.values()):
        raise ValueError("no lsb_release fields found")
    return LsbReleaseInfo(**values)
