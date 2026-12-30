# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest


@pytest.fixture
def trajectory(tmp_path):
    """Writes a trajectory with the fields tasktrace-aiperf reads and returns its path."""

    def write(calls, afters=(), action_starts=()):
        rows = []
        for i, (prompt, completion, *timing) in enumerate(calls):
            row = {"record_type": "llm", "llm_index": i, "prompt_tokens": prompt, "completion_tokens": completion}
            if timing:
                row["started_at_epoch"], row["wall_time_sec"] = timing
            rows.append(row)
        actions = [{"after_llm_index": after} for after in afters] + [{"started_at_epoch": s} for s in action_starts]
        rows += [{"record_type": "action", "action_index": j, **action} for j, action in enumerate(actions, 1)]
        path = tmp_path / "trajectory.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    return write
