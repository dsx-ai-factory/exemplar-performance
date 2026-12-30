# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parser for ``/etc/os-release``, or ``/usr/lib/os-release`` when it is absent."""

from __future__ import annotations

from llmb_collector.models import ParsedOutput

# URLs, logos and vendor-specific keys are left out.
_FIELDS = {
    "ID": "id",
    "ID_LIKE": "id_like",
    "NAME": "name",
    "VERSION": "version",
    "VERSION_ID": "version_id",
    "VERSION_CODENAME": "version_codename",
    "PRETTY_NAME": "pretty_name",
}


class OsReleaseInfo(ParsedOutput):
    id: str | None = None
    id_like: list[str] | None = None
    name: str | None = None
    version: str | None = None
    version_id: str | None = None
    version_codename: str | None = None
    pretty_name: str | None = None


_DOUBLE_QUOTE_ESCAPES = frozenset('$`"\\')


def _unquote(value: str) -> str:
    """Undo os-release's shell-style quoting without evaluating anything.

    Single quotes are literal. Inside double quotes a backslash escapes only
    ``$``, a backtick, ``"`` and ``\\``; elsewhere it escapes any character.
    Malformed values, such as an unterminated quote, are kept as written.
    """
    out: list[str] = []
    quote: str | None = None
    i = 0
    while i < len(value):
        char = value[i]
        if quote == "'":
            if char == "'":
                quote = None
            else:
                out.append(char)
        elif char == "\\":
            if i + 1 == len(value):
                return value
            escaped = value[i + 1]
            if quote == '"' and escaped not in _DOUBLE_QUOTE_ESCAPES:
                out.append(char)
            out.append(escaped)
            i += 1
        elif char in "\"'" and quote is None:
            quote = char
        elif char == '"' and quote == '"':
            quote = None
        else:
            out.append(char)
        i += 1
    return value if quote else "".join(out)


def parse_os_release(stdout: str) -> OsReleaseInfo:
    """Parse ``KEY=value`` lines; later assignments win, as when the file is sourced."""
    values: dict[str, str] = {}
    for line in stdout.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, raw = line.partition("=")
        field = _FIELDS.get(key.strip())
        if field is None:
            continue
        value = _unquote(raw.strip())
        if value:
            values[field] = value
        else:
            values.pop(field, None)
    if not values:
        raise ValueError("no os-release fields found")
    id_like = values.pop("id_like", None)
    return OsReleaseInfo(**values, id_like=id_like.split() if id_like else None)
