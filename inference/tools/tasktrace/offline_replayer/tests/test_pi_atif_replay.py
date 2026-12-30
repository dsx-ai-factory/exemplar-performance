# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from offline_replayer.adapters.atif_replay import (
    AtifAction,
    _pi_edit,
    _pi_read,
    _pi_write,
    read_trajectory,
    replay_trajectory,
)
from offline_replayer.adapters.transcript_replay import ReplayError


def _result(call_id: str, content: object, is_error: object, timestamp: int) -> dict[str, object]:
    return {
        "source_call_id": call_id,
        "content": content,
        "extra": {"isError": is_error, "timestamp": timestamp},
    }


def _write_pi_trajectory(path: Path, steps: list[dict[str, object]]) -> Path:
    path.write_text(
        json.dumps(
            {
                "schema_version": "ATIF-v1.8",
                "session_id": "pi-session",
                "agent": {"name": "pi", "version": "0.84.2"},
                "steps": steps,
            }
        )
    )
    return path


def test_pi_replays_tools_and_binds_results_by_call_id(tmp_path: Path) -> None:
    trajectory = read_trajectory(
        _write_pi_trajectory(
            tmp_path / "trajectory.json",
            [
                {
                    "step_id": 1,
                    "timestamp": 1.0,
                    "tool_calls": [
                        {
                            "tool_call_id": "write",
                            "function_name": "write",
                            "arguments": {"path": "state.txt", "content": "alpha\r\nbeta\r\n"},
                        }
                    ],
                    "observation": {"results": [_result("write", "written", False, 1100)]},
                },
                {
                    "step_id": 2,
                    "timestamp": 2.0,
                    "tool_calls": [
                        {
                            "tool_call_id": "edit",
                            "function_name": "edit",
                            "arguments": {
                                "path": "state.txt",
                                "edits": [{"oldText": "alpha", "newText": "ALPHA"}],
                            },
                        }
                    ],
                    "observation": {"results": [_result("edit", "edited", False, 2100)]},
                },
                {
                    "step_id": 3,
                    "timestamp": 3.0,
                    "tool_calls": [
                        {
                            "tool_call_id": "read",
                            "function_name": "read",
                            "arguments": {"path": "state.txt", "limit": 1},
                        },
                        {
                            "tool_call_id": "bash",
                            "function_name": "bash",
                            "arguments": {"command": "exit 7", "timeout": 10},
                        },
                    ],
                    "observation": {
                        "results": [
                            _result("bash", "Command exited with code 7", True, 3200),
                            _result(
                                "read",
                                [{"type": "text", "text": "ALPHA"}],
                                False,
                                3100,
                            ),
                        ]
                    },
                },
                {
                    "step_id": 4,
                    "timestamp": 4.0,
                    "tool_calls": [
                        {
                            "tool_call_id": "rejected",
                            "function_name": "edit",
                            "arguments": {},
                        }
                    ],
                    "observation": {
                        "results": [
                            _result(
                                "rejected",
                                'Validation failed for tool "edit": edits is required',
                                True,
                                4100,
                            )
                        ]
                    },
                },
                {
                    "step_id": 5,
                    "timestamp": 5.0,
                    "tool_calls": [
                        {
                            "tool_call_id": "unfinished",
                            "function_name": "bash",
                            "arguments": {"command": "touch must-not-exist"},
                        }
                    ],
                    "observation": None,
                },
            ],
        )
    )
    assert [action.tool for action in trajectory.actions] == [
        "pi_write",
        "pi_edit",
        "pi_read",
        "exec_command",
        "pi_edit",
        "exec_command",
    ]

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    report = replay_trajectory(trajectory, cwd=workspace, pacing="unpaced")
    assert (workspace / "state.txt").read_bytes() == b"ALPHA\r\nbeta\r\n"
    assert not (workspace / "must-not-exist").exists()
    assert report["actions"][3]["returncode"] == 7
    assert report["actions"][4]["status"] == "skipped_not_executed"
    assert report["actions"][5]["status"] == "source_outcome_unavailable"
    assert report["summary"]["source_outcome_mismatch_count"] == 0


def test_pi_file_operations_preserve_counts_caps_and_atomicity(tmp_path: Path) -> None:
    def action(tool: str, arguments: dict[str, object]) -> AtifAction:
        return AtifAction(1, 1, 0.0, f"pi_{tool}", tool, "pi", arguments, None, "")

    write = _pi_write(
        action("write", {"path": "unicode.txt", "content": "a😀é"}),
        cwd=tmp_path,
        patch_roots=(),
    )
    assert write["bytes_written"] == 4

    (tmp_path / "long.txt").write_text("\n".join(["x"] * 2001))
    read = _pi_read(action("read", {"path": "long.txt"}), cwd=tmp_path, patch_roots=())
    assert read["lines_read"] == 2000

    (tmp_path / "state.txt").write_text("one\ntwo\n")
    edit = action(
        "edit",
        {
            "path": "state.txt",
            "edits": [
                {"oldText": "one", "newText": "ONE"},
                {"oldText": "missing", "newText": "value"},
            ],
        },
    )
    with pytest.raises(ReplayError, match="matched 0 times"):
        _pi_edit(edit, cwd=tmp_path, patch_roots=())
    assert (tmp_path / "state.txt").read_text() == "one\ntwo\n"

    # Pi 0.84.2 counts occurrences with JS split(), which is non-overlapping.
    (tmp_path / "state.txt").write_text("aaa")
    overlap = action(
        "edit",
        {"path": "state.txt", "edits": [{"oldText": "aa", "newText": "X"}]},
    )
    _pi_edit(overlap, cwd=tmp_path, patch_roots=())
    assert (tmp_path / "state.txt").read_text() == "Xa"


def test_pi_unavailable_actions_are_not_counted_after_timeout(tmp_path: Path) -> None:
    trajectory = read_trajectory(
        _write_pi_trajectory(
            tmp_path / "trajectory.json",
            [
                {
                    "step_id": 1,
                    "timestamp": 1.0,
                    "tool_calls": [
                        {
                            "tool_call_id": "timeout",
                            "function_name": "bash",
                            "arguments": {"command": "sleep 1", "timeout": 0.01},
                        }
                    ],
                    "observation": {
                        "results": [
                            _result(
                                "timeout",
                                "Command timed out after 10ms",
                                True,
                                1010,
                            )
                        ]
                    },
                },
                {
                    "step_id": 2,
                    "timestamp": 2.0,
                    "tool_calls": [
                        {
                            "tool_call_id": "unfinished",
                            "function_name": "bash",
                            "arguments": {"command": "touch must-not-exist"},
                        }
                    ],
                    "observation": None,
                },
            ],
        )
    )
    report = replay_trajectory(trajectory, cwd=tmp_path, pacing="unpaced")
    assert report["summary"]["actions_timed_out"] == 1
    assert report["summary"]["actions_skipped_after_timeout"] == 0
    assert not (tmp_path / "must-not-exist").exists()


def test_pi_rejects_paths_outside_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    action = AtifAction(
        1,
        1,
        0.0,
        "pi_write",
        "write",
        "pi",
        {"path": str(tmp_path / "outside.txt"), "content": "bad"},
        None,
        "",
    )
    with pytest.raises(ReplayError, match="leaves permitted replay patch roots"):
        _pi_write(action, cwd=workspace, patch_roots=())


def test_pi_requires_boolean_result_error_flag(tmp_path: Path) -> None:
    path = _write_pi_trajectory(
        tmp_path / "trajectory.json",
        [
            {
                "step_id": 1,
                "timestamp": 1.0,
                "tool_calls": [
                    {
                        "tool_call_id": "call",
                        "function_name": "bash",
                        "arguments": {"command": "true"},
                    }
                ],
                "observation": {"results": [_result("call", "", "false", 1100)]},
            }
        ],
    )
    with pytest.raises(ReplayError, match="no boolean extra.isError"):
        read_trajectory(path)


def test_pi_accepts_partial_steps_multimodal_results_and_rejected_timeout(tmp_path: Path) -> None:
    path = _write_pi_trajectory(
        tmp_path / "trajectory.json",
        [
            {
                "step_id": 1,
                "timestamp": 1.0,
                "tool_calls": [
                    {"tool_call_id": "done", "function_name": "bash", "arguments": {"command": "true"}},
                    {"tool_call_id": "missing", "function_name": "bash", "arguments": {"command": "false"}},
                ],
                "observation": {"results": [_result("done", "ok", False, 1100)]},
            },
            {
                "step_id": 2,
                "timestamp": 2.0,
                "tool_calls": [
                    {
                        "tool_call_id": "image",
                        "function_name": "read",
                        "arguments": {"path": "image.png"},
                    }
                ],
                "observation": {
                    "results": [
                        _result(
                            "image",
                            [{"type": "image", "mime_type": "image/png", "data": "AA=="}],
                            False,
                            2100,
                        )
                    ]
                },
            },
            {
                "step_id": 3,
                "timestamp": 3.0,
                "tool_calls": [
                    {
                        "tool_call_id": "rejected-timeout",
                        "function_name": "bash",
                        "arguments": {"command": "true", "timeout": 0},
                    }
                ],
                "observation": {
                    "results": [
                        _result(
                            "rejected-timeout",
                            'Validation failed for tool "bash": timeout must be positive',
                            True,
                            3100,
                        )
                    ]
                },
            },
        ],
    )
    trajectory = read_trajectory(path)
    assert trajectory.actions[0].parallel_group_id == trajectory.actions[1].parallel_group_id
    assert trajectory.actions[1].observation is None
    assert trajectory.actions[2].observation["content"][0]["type"] == "image"
    report = replay_trajectory(trajectory, cwd=tmp_path, pacing="unpaced")
    assert report["actions"][1]["status"] == "source_outcome_unavailable"
    assert report["actions"][3]["status"] == "skipped_not_executed"


def test_flattened_pi_action_with_no_result_is_reported_unavailable(tmp_path: Path) -> None:
    trajectory = read_trajectory(
        _write_pi_trajectory(
            tmp_path / "trajectory.json",
            [
                {
                    "step_id": 1,
                    "timestamp": 1.0,
                    "tool_calls": [
                        {
                            "tool_call_id": "unfinished",
                            "function_name": "bash",
                            "arguments": {"command": "touch must-not-exist"},
                        }
                    ],
                    "observation": None,
                }
            ],
        )
    )
    flattened = replace(trajectory, source_agent_original_format="codex")

    report = replay_trajectory(flattened, cwd=tmp_path, pacing="unpaced")

    assert report["actions"][0]["status"] == "source_outcome_unavailable"
    assert not (tmp_path / "must-not-exist").exists()
