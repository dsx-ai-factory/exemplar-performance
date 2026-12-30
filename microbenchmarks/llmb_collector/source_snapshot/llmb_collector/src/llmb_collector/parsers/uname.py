# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parser for ``uname -s -r -v -m``."""

from __future__ import annotations

from llmb_collector.models import ParsedOutput


class UnameInfo(ParsedOutput):
    kernel_name: str
    kernel_release: str
    kernel_version: str
    machine: str


def parse_uname(stdout: str) -> UnameInfo:
    """Parse one line of name, release, version and machine.

    The version contains spaces (``#43-Ubuntu SMP PREEMPT_DYNAMIC Fri Oct 23 ...``),
    so it is everything between the release and the last word.
    """
    lines = stdout.strip().splitlines()
    if len(lines) != 1:
        raise ValueError(f"expected one uname line, got {len(lines)}")
    words = lines[0].split()
    if len(words) < 4:
        raise ValueError("expected kernel name, release, version and machine")
    return UnameInfo(
        kernel_name=words[0],
        kernel_release=words[1],
        kernel_version=" ".join(words[2:-1]),
        machine=words[-1],
    )
