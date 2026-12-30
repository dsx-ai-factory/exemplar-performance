# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The tool actions and LLM calls this package reads from a TaskTrace trajectory."""

from __future__ import annotations

import json
import pathlib

NOT_EXECUTED = "action was not executed"


def number(value):
    """A number from JSON, or None when the field is missing or not numeric."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def token_count(record, field):
    """A recorded token count: 0 when the field is missing or not numeric."""
    return int(number(record.get(field)) or 0)


def read_trajectory(path):
    """The trajectory's action and llm records; raises ValueError naming a malformed line."""
    actions, llm_calls = [], []
    text = pathlib.Path(path).read_bytes().decode("utf-8", errors="replace")
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"trajectory line {lineno} is not valid JSON: {exc.msg}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"trajectory line {lineno} is not a JSON object")
        if record.get("record_type") == "action":
            actions.append(record)
        elif record.get("record_type") == "llm":
            llm_calls.append(record)
    return actions, llm_calls


def calls_in_order(llm_calls):
    """The recorded calls in the order they were made."""
    return sorted(llm_calls, key=lambda c: (number(c.get("started_at_epoch")) or 0.0, c.get("llm_index") or 0))


def first_start(records):
    """The first recorded start time among `records`, or None when none recorded one."""
    for record in records:
        value = number(record.get("started_at_epoch"))
        if value is not None:
            return value
    return None


def write_json(path, data):
    """Write via a temp file and rename, so a reader never sees a half-written file."""
    path = pathlib.Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)
