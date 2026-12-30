# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""`tasktrace-aiperf trace` (what AIPerf sends) and `tasktrace-aiperf report` (what it measured, per recorded call)."""

import json
import random

from tasktrace_aiperf import cli
from tasktrace_aiperf import trace as aiperf_trace

REPORT = "llm_replay_report.json"
TIMED_CALLS = [(3000, 40, 100.0, 2.0), (3200, 60, 110.0, 3.0), (0, 10, 120.0, 1.0)]


def test_synthetic_prompt_extends_the_previous_prompt():
    rng = random.Random(1)
    first = aiperf_trace.synthetic_prompt([], 5, rng)
    assert len(first) == 5
    second = aiperf_trace.synthetic_prompt(first, 8, rng)
    assert second[:5] == first and len(second) == 8
    shrunk = aiperf_trace.synthetic_prompt(second, 2, rng)
    assert shrunk == second[:2]


def _aiperf_trace(trace, out, capsys, *extra):
    assert cli.main(["trace", "--trace", str(trace), "--out-dir", str(out), "--model", "m", *extra]) == 0
    printed = dict(line.split("=", 1) for line in capsys.readouterr().out.split())
    rows = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
    warmup = [json.loads(line) for line in (out / "warmup.jsonl").read_text().splitlines()]
    return printed, rows, warmup, json.loads((out / "turns.json").read_text())


def test_aiperf_trace_keeps_the_recorded_agent_loop(trajectory, tmp_path, capsys):
    trace = trajectory([(100, 4), (200, 4)], afters=[None, 0, 1])
    printed, rows, warmup, plan = _aiperf_trace(trace, tmp_path / "aiperf", capsys, "--mode", "loop-order")
    assert printed == {"TURNS": "2", "WARMUP": "3"}
    payloads = [row["payload"] for row in rows]
    assert {row["session_id"] for row in rows} == {"replay"}
    assert [len(p["prompt"]) for p in payloads] == [100, 200] and [p["max_tokens"] for p in payloads] == [4, 4]
    assert payloads[1]["prompt"][:100] == payloads[0]["prompt"]
    assert all(p["ignore_eos"] and p["stream"] and p["stream_options"] == {"include_usage": True} for p in payloads)
    rng = random.Random(aiperf_trace.SEED)
    assert payloads[0]["prompt"] == aiperf_trace.synthetic_prompt([], 100, rng)
    assert [len(w["payload"]["prompt"]) for w in warmup] == list(aiperf_trace.WARMUP_PROMPT_TOKENS)
    assert len({w["session_id"] for w in warmup}) == 3
    assert warmup[0]["payload"]["prompt"][:50] != payloads[0]["prompt"][:50]
    assert plan["mode"] == "loop-order" and plan["pacing"] == "unpaced"
    assert plan["turns"] == {"0": {"llm_index": 0, "after_tool_index": 1}, "1": {"llm_index": 1, "after_tool_index": 2}}


def test_a_timed_turn_map_reports_no_left_out_call_done(trajectory, tmp_path, capsys):
    trace = trajectory([(0, 0), (100, 4), (0, 0), (300, 4)], afters=[None, 0, 1, 2, 3])
    _, _, _, plan = _aiperf_trace(trace, tmp_path / "unpaced", capsys)
    assert "done_before" not in plan and all("done_through" not in t for t in plan["turns"].values())


def test_aiperf_trace_times_a_recording_from_the_tool_side_start(trajectory, tmp_path, capsys):
    trace = trajectory(TIMED_CALLS, action_starts=[102.5])
    printed, rows, _, plan = _aiperf_trace(trace, tmp_path / "aiperf", capsys, "--mode", "recorded")
    assert printed["TURNS"] == "2"
    assert plan["mode"] == "recorded" and plan["pacing"] == "recorded"
    assert plan["start_delay_sec"] == -2.5
    assert plan["turns"] == {"0": {"llm_index": 0, "offset_sec": 0.0}, "1": {"llm_index": 1, "offset_sec": 10.0}}
    _, _, _, plan = _aiperf_trace(trace, tmp_path / "unpaced", capsys)
    assert plan["mode"] == "unpaced" and plan["start_delay_sec"] == 0.0


def test_aiperf_trace_refuses_a_mode_the_trajectory_cannot_replay(trajectory, tmp_path, capsys):
    base = ["trace", "--out-dir", str(tmp_path / "x"), "--model", "m", "--trace"]
    untimed = trajectory([(100, 4)], afters=[None])
    assert cli.main(base + [str(untimed), "--mode", "recorded"]) == 2
    assert "[tasktrace-aiperf trace] ERROR: the trajectory carries no recorded call times" in capsys.readouterr().err
    timed = trajectory([(300, 4, 100.0, 2.0)], action_starts=[99.0])
    assert cli.main(base + [str(timed), "--mode", "loop-order"]) == 2
    assert "has no after_llm_index" in capsys.readouterr().err


def _export_record(turn, start_ns, latency_ms, usage=None, error=None):
    record = {
        "metadata": {
            "conversation_id": "replay",
            "turn_index": turn,
            "request_start_ns": start_ns,
            "request_end_ns": start_ns + int(latency_ms * 1e6),
        },
        "metrics": {"request_latency": {"value": latency_ms, "unit": "ms"}, "time_to_first_token": {"value": 150.0}},
    }
    if usage:
        prompt, cached, completion = usage
        record["metrics"].update(
            usage_prompt_tokens={"value": prompt},
            usage_prompt_cache_read_tokens={"value": cached},
            usage_completion_tokens={"value": completion},
        )
    if error:
        record["error"] = error
    return record


def _gate_entry(turn, sent_sec, returned_sec, **waits):
    sent, returned = round(sent_sec * 1e9), round(returned_sec * 1e9)
    unix = 1_700_000_000 * 10**9
    return {
        "turn_index": turn,
        "sent_monotonic_ns": sent,
        "returned_monotonic_ns": returned,
        "sent_unix_ns": unix + sent,
        "returned_unix_ns": unix + returned,
        **waits,
    }


def test_aiperf_report_maps_the_export_back_to_the_recorded_calls(trajectory, tmp_path, capsys):
    trace = trajectory(TIMED_CALLS, action_starts=[102.5])
    out = tmp_path / "aiperf"
    _aiperf_trace(trace, out, capsys, "--mode", "recorded")
    export = tmp_path / "profile_export.jsonl"
    records = [
        _export_record(0, 5_000_000_000, 2000.0, usage=(3000, 0, 40)),
        _export_record(1, 9_000_000_000, 3000.0, usage=(3200, 3000, 59)),
    ]
    export.write_text("".join(json.dumps(r) + "\n" for r in records) + "not json\n")
    gate = tmp_path / "gate.log"
    entries = [_gate_entry(0, 50.0, 52.1, llm_index=0, schedule_lag_sec=0.02), _gate_entry(1, 54.0, 57.0, llm_index=1)]
    gate.write_text("".join(json.dumps(e) + "\n" for e in entries))
    report_path = tmp_path / REPORT
    argv = ["report", "--trace", str(trace), "--turns", str(out / "turns.json"), "--export", str(export)]
    assert cli.main(argv + ["--gate-log", str(gate), "--output", str(report_path)]) == 1
    report = json.loads(report_path.read_text())
    rows = report["calls"]
    assert [r["status"] for r in rows] == ["ok", "failed", "skipped"]
    assert rows[0]["wall_time_sec"] == 2.1 and rows[0]["aiperf_request_latency_sec"] == 2.0
    assert rows[0]["ttft_sec"] == 0.15 and rows[0]["schedule_lag_sec"] == 0.02
    assert (rows[0]["prompt_tokens"], rows[0]["cached_tokens"], rows[0]["completion_tokens"]) == (3000, 0, 40)
    assert rows[1]["error"] == "the server generated 59 of 60 completion tokens"
    assert rows[1]["offset_sec"] == 4.0 and rows[2]["reason"] == "no recorded token counts"
    summary = report["summary"]
    assert (summary["calls_replayed"], summary["calls_failed"], summary["calls_skipped"]) == (1, 1, 1)
    assert summary["llm_wait_replay_sec"] == 2.1 and summary["llm_wait_live_sec"] == 2.0
    assert summary["wall_time_sec"] == 7.0 and report["timeline_start_monotonic_sec"] == 50.0
    assert (report["started_at_utc"], report["finished_at_utc"]) == ("2023-11-14T22:14:10Z", "2023-11-14T22:14:17Z")
    assert report["load_generator"]["name"] == "aiperf" and report["mode"] == "recorded"
    assert "[tasktrace-aiperf report] 1/3 calls replayed, 1 failed" in capsys.readouterr().out


def test_aiperf_report_fails_calls_aiperf_did_not_complete(trajectory, tmp_path, capsys):
    trace = trajectory([(100, 4), (200, 4)], afters=[None, 0])
    out = tmp_path / "aiperf"
    _aiperf_trace(trace, out, capsys, "--mode", "loop-order")
    export = tmp_path / "profile_export.jsonl"
    error = {"code": 500, "type": "Internal Server Error", "message": "engine died"}
    export.write_text(json.dumps(_export_record(0, 1_000, 10.0, error=error)) + "\n")
    report_path = tmp_path / REPORT
    argv = ["report", "--trace", str(trace), "--turns", str(out / "turns.json"), "--output", str(report_path)]
    assert cli.main(argv + ["--export", str(export)]) == 1
    rows = json.loads(report_path.read_text())["calls"]
    assert rows[0]["error"] == "Internal Server Error: engine died"
    assert rows[1]["error"] == "not sent: AIPerf has no record of this call"
    assert cli.main(argv + ["--not-attempted", "the tool replay never started"]) == 1
    rows = json.loads(report_path.read_text())["calls"]
    assert {r["error"] for r in rows} == {"not attempted: the tool replay never started"}
    good = [_export_record(t, 1_000 + t, 10.0, usage=(100 * (t + 1), 0, 4)) for t in (0, 1)]
    export.write_text("".join(json.dumps(r) + "\n" for r in good))
    gate = tmp_path / "gate.log"
    gate.write_text(json.dumps(_gate_entry(0, 1.0, 1.5)) + "\n")
    assert cli.main(argv + ["--export", str(export), "--gate-log", str(gate)]) == 1
    rows = json.loads(report_path.read_text())["calls"]
    assert rows[1]["error"] == "the transport recorded no send and return times for this call"
    gate.write_text("".join(json.dumps(_gate_entry(t, 1.0 + t, 1.5 + t)) + "\n" for t in (0, 1)))
    assert cli.main(argv + ["--export", str(export), "--gate-log", str(gate)]) == 0
    summary = json.loads(report_path.read_text())["summary"]
    assert summary["calls_replayed"] == 2 and summary["llm_wait_live_sec"] is None
    assert cli.main(argv + ["--trace", str(tmp_path / "missing.jsonl")]) == 2
    assert capsys.readouterr().err.startswith("[tasktrace-aiperf report] ERROR: ")
