# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

from offline_replayer.adapters.atif_replay import (
    read_trajectory,
    replay_trajectory,
    validate_supported_actions,
)

FIXTURE = (
    Path(__file__).with_name("fixtures")
    / "representative_atif"
    / "terminalbench-codex-exec__fixture"
    / "agent"
    / "trajectory.json"
)

PROMISE_ALL_FIXTURE = (
    Path(__file__).with_name("fixtures")
    / "representative_atif"
    / "terminalbench-codex-exec-promise-all__fixture"
    / "agent"
    / "trajectory.json"
)


def test_codex_exec_fixture_replays_nested_stateful_calls(tmp_path: Path) -> None:
    trajectory = read_trajectory(FIXTURE)

    report = replay_trajectory(
        trajectory,
        cwd=tmp_path,
        pacing="unpaced",
        timeout_sec=2,
    )

    assert [action.source_tool for action in trajectory.actions] == [
        "exec.exec_command",
        "exec.apply_patch",
        "exec.exec_command",
    ]
    assert [action.tool for action in trajectory.actions] == [
        "exec_command",
        "apply_patch",
        "exec_command",
    ]
    assert (tmp_path / "state.txt").read_text() == "ready\n"
    assert report["summary"]["actions_executed"] == 3
    assert report["summary"]["actions_failed"] == 0
    assert report["summary"]["source_outcome_comparison_unavailable_count"] == 3
    assert report["summary"]["source_outcome_comparison_unavailable_action_indexes"] == [
        1,
        2,
        3,
    ]
    assert all(
        action["code_mode"] is True
        and action["source_status"] == "unknown"
        and action["outcome_matches_source"] is None
        for action in report["actions"]
    )


def test_codex_exec_promise_all_fixture_sequentializes_safe_execs(
    tmp_path: Path,
) -> None:
    trajectory = read_trajectory(PROMISE_ALL_FIXTURE)

    assert [action.tool for action in trajectory.actions] == [
        "exec_command",
        "exec_command",
    ]
    assert [action.arguments["cmd"] for action in trajectory.actions] == [
        "printf left > left.txt",
        "printf right > right.txt",
    ]
    assert [action.parallel_group_id for action in trajectory.actions] == [
        "step-1-call-1:codex-exec-promise-all:promise_all:1",
        "step-1-call-1:codex-exec-promise-all:promise_all:1",
    ]
    assert all(action.observation is None for action in trajectory.actions)

    validate_supported_actions(trajectory)
    report = replay_trajectory(trajectory, cwd=tmp_path, pacing="unpaced", timeout_sec=2)

    assert [action["parallel_execution"] for action in report["actions"]] == [
        "sequentialized_for_per_command_cpu",
        "sequentialized_for_per_command_cpu",
    ]
    assert (tmp_path / "left.txt").read_text() == "left"
    assert (tmp_path / "right.txt").read_text() == "right"
    assert report["summary"]["actions_executed"] == 2
    assert report["summary"]["actions_failed"] == 0
    assert report["summary"]["source_outcome_mismatch_count"] == 0
    assert report["summary"]["source_outcome_comparison_unavailable_count"] == 2
