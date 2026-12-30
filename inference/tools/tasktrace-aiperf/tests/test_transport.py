# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The tasktrace-loop-order transport's waits, with AIPerf's HTTP transport replaced by a fake."""

import asyncio
import importlib
import json
import pathlib
import threading
import time
from types import SimpleNamespace

import pytest
import yaml
from tasktrace_aiperf import cli
from tasktrace_aiperf import transport as tt

PACKAGE = pathlib.Path(tt.__file__).parent


@pytest.fixture
def parent_send(monkeypatch):
    """Replaces AIPerf's HTTP transport: call it with the coroutine function its send_request becomes."""
    monkeypatch.setattr(tt.AioHttpTransport, "__init__", lambda self, *a, **k: None)
    return lambda fake_send: monkeypatch.setattr(tt.AioHttpTransport, "send_request", fake_send)


@pytest.fixture
def sent(parent_send):
    """The requests the parent transport was asked to send; `fail` makes it raise."""
    calls = {"turns": [], "fail": False}

    async def fake_send(self, request_info, payload, **kwargs):
        calls["turns"].append((request_info.turn_index, time.monotonic()))
        if calls["fail"]:
            raise ConnectionError("server gone")
        return {"turn": request_info.turn_index}

    parent_send(fake_send)
    return calls


@pytest.fixture
def sync(tmp_path, monkeypatch):
    """The loop-order hand-off directory both sides share."""
    path = tmp_path / "loop_order"
    path.mkdir()
    monkeypatch.setenv("TASKTRACE_LOOP_SYNC_DIR", str(path))
    return path


def make(tmp_path, monkeypatch, mode, turns, **plan):
    turn_map = tmp_path / "turns.json"
    turn_map.write_text(json.dumps({"mode": mode, "turns": turns, **plan}))
    monkeypatch.setenv("TASKTRACE_AIPERF_TURNS", str(turn_map))
    monkeypatch.setenv("TASKTRACE_AIPERF_GATE_LOG", str(tmp_path / "gate.log"))
    return tt.LoopOrderTransport()


def send(transport, turn_index):
    return asyncio.run(transport.send_request(SimpleNamespace(turn_index=turn_index), {}))


def gate_log(tmp_path):
    return [json.loads(line) for line in (tmp_path / "gate.log").read_text().splitlines()]


def test_loop_order_waits_for_the_tool_side_then_reports_the_call_done(tmp_path, monkeypatch, sent, sync):
    (sync / "tool_done").write_text("1\n")
    transport = make(
        tmp_path,
        monkeypatch,
        "loop-order",
        {"0": {"llm_index": 1, "after_tool_index": 1}, "1": {"llm_index": 2, "after_tool_index": 3}},
    )
    assert send(transport, 0) == {"turn": 0}
    assert (sync / "llm_done").read_text() == "1\n"
    started = time.monotonic()
    threading.Timer(0.2, lambda: (sync / "tool_done").write_text("3\n")).start()
    send(transport, 1)
    assert sent["turns"][1][1] - started >= 0.2
    assert (sync / "llm_done").read_text() == "2\n"
    log = gate_log(tmp_path)
    assert [entry["llm_index"] for entry in log] == [1, 2]
    assert log[0]["loop_wait_sec"] < 0.1 <= log[1]["loop_wait_sec"]


def test_loop_order_fails_a_call_whose_actions_never_ran(tmp_path, monkeypatch, sent, sync):
    (sync / "tool_done").write_text("3\n")
    (sync / "tool_end").write_bytes(b"")
    transport = make(tmp_path, monkeypatch, "loop-order", {"0": {"llm_index": 1, "after_tool_index": 9}})
    with pytest.raises(tt.ToolSideEndedError, match="ended after action 3, before action 9"):
        send(transport, 0)
    assert sent["turns"] == []
    assert (sync / "llm_done").read_text() == "1\n"
    transport = make(tmp_path, monkeypatch, "loop-order", {"0": {"llm_index": 2, "after_tool_index": 3}})
    send(transport, 0)
    assert sent["turns"][0][0] == 0
    (sync / "tool_end").unlink()
    (sync / "tool_done").unlink()
    transport = make(tmp_path, monkeypatch, "loop-order", {"0": {"llm_index": 1, "after_tool_index": 0}})
    send(transport, 0)
    assert len(sent["turns"]) == 2


def test_a_failed_call_still_releases_the_tool_side(tmp_path, monkeypatch, sent, sync):
    transport = make(tmp_path, monkeypatch, "loop-order", {"0": {"llm_index": 4, "after_tool_index": 0}})
    sent["fail"] = True
    with pytest.raises(ConnectionError):
        send(transport, 0)
    assert (sync / "llm_done").read_text() == "4\n"
    entry = gate_log(tmp_path)[0]
    assert entry["llm_index"] == 4 and entry["sent_monotonic_ns"] <= entry["returned_monotonic_ns"]


def test_the_first_request_marks_aiperf_up_and_each_sent_call_is_timed(tmp_path, monkeypatch, sent, sync):
    (sync / "tool_end").write_bytes(b"")
    turns = {"0": {"llm_index": 1, "after_tool_index": 1}, "1": {"llm_index": 2, "after_tool_index": 0}}
    transport = make(tmp_path, monkeypatch, "loop-order", turns)
    assert not (sync / "llm_ready").exists()
    with pytest.raises(tt.ToolSideEndedError):
        send(transport, 0)
    assert (sync / "llm_ready").exists()
    before = (time.monotonic_ns(), time.time_ns())
    send(transport, 1)
    unsent, timed = gate_log(tmp_path)
    assert "sent_monotonic_ns" not in unsent
    assert before[0] <= timed["sent_monotonic_ns"] <= timed["returned_monotonic_ns"] <= time.monotonic_ns()
    assert before[1] <= timed["sent_unix_ns"] <= timed["returned_unix_ns"] <= time.time_ns()


def test_a_timed_call_is_not_sent_when_the_tool_side_ended_before_it_started(tmp_path, monkeypatch, sent, sync):
    monkeypatch.setenv("TASKTRACE_ALIGN_FILE", str(tmp_path / "replay_started"))
    (sync / "tool_end").write_bytes(b"")
    transport = make(tmp_path, monkeypatch, "unpaced", {"0": {"llm_index": 1, "offset_sec": 0.0}})
    with pytest.raises(tt.ToolSideEndedError, match="ended before it started"):
        send(transport, 0)
    assert sent["turns"] == []


def _fake_tool_side(sync, afters, order, stop):
    """Each action once the call it followed is done (`llm_done` at least its index) or the LLM side ended."""
    for action, after in enumerate(afters, 1):
        while after is not None and not (sync / "llm_end").exists() and not stop.is_set():
            done = tt._read_int(sync / "llm_done")
            if done is not None and done >= after:
                break
            time.sleep(0.005)
        if stop.is_set():
            return
        order.append(f"a{action}")
        (sync / "tool_done").write_text(f"{action}\n")
    (sync / "tool_end").write_bytes(b"")


@pytest.mark.parametrize(
    "tokens, afters, expected",
    [
        ([100, 200], [None, 0, 1], ["a1", "L0", "a2", "L1", "a3"]),
        ([0, 100, 0, 300], [None, 0, 1, 2, 3], ["a1", "a2", "L1", "a3", "a4", "L3", "a5"]),
    ],
)
def test_both_sides_keep_the_recorded_agent_loop(
    trajectory, tmp_path, monkeypatch, parent_send, sync, tokens, afters, expected
):
    trace = trajectory([(n, 4) for n in tokens], afters=afters)
    out = tmp_path / "aiperf"
    argv = ["trace", "--trace", str(trace), "--out-dir", str(out), "--model", "m", "--mode", "loop-order"]
    assert cli.main(argv) == 0
    plan = json.loads((out / "turns.json").read_text())

    monkeypatch.setenv("TASKTRACE_AIPERF_TURNS", str(out / "turns.json"))
    monkeypatch.delenv("TASKTRACE_AIPERF_GATE_LOG", raising=False)
    order = []

    async def fake_send(self, request_info, payload, **kwargs):
        order.append(f"L{plan['turns'][str(request_info.turn_index)]['llm_index']}")

    parent_send(fake_send)
    transport = tt.LoopOrderTransport()

    async def llm_side():
        for turn in range(len(plan["turns"])):
            await transport.send_request(SimpleNamespace(turn_index=turn), {})

    stop = threading.Event()
    tool = threading.Thread(target=_fake_tool_side, args=(sync, afters, order, stop))
    tool.start()
    try:
        asyncio.run(asyncio.wait_for(llm_side(), timeout=10))
        tool.join(timeout=10)
        assert not tool.is_alive(), f"the tool side is still waiting for a call: {order}"
    except asyncio.TimeoutError:
        pytest.fail(f"the LLM side is still waiting for an action: {order}")
    finally:
        stop.set()
        tool.join()
    assert order == expected


def test_recorded_sends_each_turn_at_its_offset_after_the_tool_side_start(tmp_path, monkeypatch, sent):
    align = tmp_path / "replay_started"
    align.write_text(f"{time.time_ns()}\n")
    monkeypatch.setenv("TASKTRACE_ALIGN_FILE", str(align))
    transport = make(
        tmp_path, monkeypatch, "recorded", {"0": {"llm_index": 1, "offset_sec": 0.3}}, start_delay_sec=-0.1
    )
    started = time.monotonic()
    send(transport, 0)
    assert 0.15 <= sent["turns"][0][1] - started < 1.0
    assert gate_log(tmp_path)[0]["schedule_lag_sec"] < 0.1


def test_unpaced_waits_only_for_the_tool_side_start(tmp_path, monkeypatch, sent):
    align = tmp_path / "replay_started"
    align.write_text("")
    monkeypatch.setenv("TASKTRACE_ALIGN_FILE", str(align))
    transport = make(tmp_path, monkeypatch, "unpaced", {"0": {"llm_index": 1, "offset_sec": 500.0}})
    started = time.monotonic()
    threading.Timer(0.2, lambda: align.write_text(f"{time.time_ns()}\n")).start()
    send(transport, 0)
    assert 0.2 <= sent["turns"][0][1] - started < 1.0


def test_bad_configurations_are_refused(tmp_path, monkeypatch, sent):
    with pytest.raises(ValueError, match="not one of"):
        make(tmp_path, monkeypatch, "fixed", {})
    monkeypatch.delenv("TASKTRACE_LOOP_SYNC_DIR", raising=False)
    with pytest.raises(ValueError, match="TASKTRACE_LOOP_SYNC_DIR is not set"):
        make(tmp_path, monkeypatch, "loop-order", {})
    monkeypatch.setenv("TASKTRACE_ALIGN_FILE", str(tmp_path / "start"))
    transport = make(tmp_path, monkeypatch, "unpaced", {"0": {"llm_index": 1, "offset_sec": 0.0}})
    with pytest.raises(ValueError, match="turn 7 is not in the turn map"):
        send(transport, 7)


def test_the_manifest_names_this_transport(tmp_path):
    manifest = yaml.safe_load((PACKAGE / "plugins.yaml").read_text())
    module, _, name = manifest["transport"]["tasktrace-loop-order"]["class"].partition(":")
    assert getattr(importlib.import_module(module), name) is tt.LoopOrderTransport


def test_aiperf_still_picks_its_own_http_transport_by_default():
    from aiperf.workers.inference_client import detect_transport_from_url

    assert detect_transport_from_url("http://localhost:8000") == "http"
    assert detect_transport_from_url("https://example.com") == "http"
