# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parser for ``ip link``."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from llmb_collector.models import ParsedOutput
from llmb_collector.parsers._values import to_int

_HEADER = re.compile(r"^(\d+): ([^:\s]+): <([^>]*)>(.*)$")


class IpLink(BaseModel):
    """One interface; link-layer addresses are left out."""

    model_config = ConfigDict(extra="forbid")

    index: int
    name: str
    flags: list[str] = Field(default_factory=list)
    mtu: int | None = None
    qdisc: str | None = None
    state: str | None = None
    master: str | None = None
    link_type: str | None = None
    altnames: list[str] = Field(default_factory=list)


class IpLinkInfo(ParsedOutput):
    links: list[IpLink]


def _attributes(tokens: list[str]) -> dict[str, str]:
    """Map ``key value`` pairs after the flags; the first occurrence of a key wins."""
    pairs: dict[str, str] = {}
    for key, value in zip(tokens[::2], tokens[1::2], strict=False):
        pairs.setdefault(key, value)
    return pairs


def parse_ip_link(stdout: str) -> IpLinkInfo:
    """Parse each ``<index>: <name>: <flags> ...`` line and its indented detail lines."""
    links: list[IpLink] = []
    for line in stdout.splitlines():
        if match := _HEADER.match(line):
            attributes = _attributes(match[4].split())
            links.append(
                IpLink(
                    index=int(match[1]),
                    name=match[2].partition("@")[0],
                    flags=[flag for flag in match[3].split(",") if flag],
                    mtu=to_int(attributes.get("mtu")),
                    qdisc=attributes.get("qdisc"),
                    state=attributes.get("state"),
                    master=attributes.get("master"),
                )
            )
            continue
        tokens = line.split()
        if not links or not line[:1].isspace() or not tokens:
            continue
        if tokens[0].startswith("link/") and links[-1].link_type is None:
            links[-1].link_type = tokens[0].removeprefix("link/")
        elif tokens[0] == "altname" and len(tokens) > 1:
            links[-1].altnames.append(tokens[1])
    if not links:
        raise ValueError("no ip link interfaces found")
    return IpLinkInfo(links=links)
