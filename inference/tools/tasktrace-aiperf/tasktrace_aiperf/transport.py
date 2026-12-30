# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tasktrace-loop-order: AIPerf's HTTP transport, holding each request until its place in the recorded run."""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import time

from aiperf.transports.aiohttp_transport import AioHttpTransport

POLL_SEC = 0.01
MODES = ("loop-order", "recorded", "unpaced")


class ToolSideEndedError(RuntimeError):
    """The tool replay ended before the actions this call follows; the call is not sent."""


def _read_int(path: pathlib.Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


class LoopOrderTransport(AioHttpTransport):
    """AIPerf's HTTP transport, holding each request until its place in the recorded run (module docstring)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        plan = json.loads(pathlib.Path(os.environ["TASKTRACE_AIPERF_TURNS"]).read_text())
        self._mode = plan["mode"]
        if self._mode not in MODES:
            raise ValueError(f"turn map mode {self._mode!r} is not one of {', '.join(MODES)}")
        self._start_delay = float(plan.get("start_delay_sec") or 0.0)
        self._turns = plan["turns"]
        self._done_before = plan.get("done_before")
        self._sync = _path_from_env("TASKTRACE_LOOP_SYNC_DIR", required=self._mode == "loop-order")
        self._align = _path_from_env("TASKTRACE_ALIGN_FILE", required=self._mode != "loop-order")
        self._log = _path_from_env("TASKTRACE_AIPERF_GATE_LOG", required=False)
        self._ready = False

    async def send_request(self, request_info, payload, **kwargs):
        turn = self._turns.get(str(request_info.turn_index))
        if turn is None:
            raise ValueError(f"turn {request_info.turn_index} is not in the turn map")
        entry = {"turn_index": request_info.turn_index, "llm_index": turn["llm_index"]}
        self._mark_ready()
        if self._mode == "loop-order" and request_info.turn_index == 0 and self._done_before is not None:
            self._write_llm_done(int(self._done_before))
        sent = None
        try:
            if self._mode == "loop-order":
                entry["loop_wait_sec"] = await self._wait_for_tool_side(int(turn["after_tool_index"]))
            else:
                entry["schedule_lag_sec"] = await self._wait_for_schedule(turn)
            sent = (time.monotonic_ns(), time.time_ns())
            return await super().send_request(request_info, payload, **kwargs)
        finally:
            if sent is not None:
                entry.update(
                    sent_monotonic_ns=sent[0],
                    sent_unix_ns=sent[1],
                    returned_monotonic_ns=time.monotonic_ns(),
                    returned_unix_ns=time.time_ns(),
                )
            if self._mode == "loop-order":
                self._write_llm_done(int(turn.get("done_through", turn["llm_index"])))
            self._append_log(entry)

    def _mark_ready(self) -> None:
        """Writes `llm_ready` once AIPerf hands over its first request, so the tool side can start."""
        if self._ready or self._sync is None:
            return
        self._sync.mkdir(parents=True, exist_ok=True)
        (self._sync / "llm_ready").write_bytes(b"")
        self._ready = True

    async def _wait_for_tool_side(self, needed: int) -> float:
        """Waits until the tool side has run action `needed` and returns the seconds waited."""
        started = time.monotonic()
        while True:
            done = _read_int(self._sync / "tool_done")
            if (done is not None and done >= needed) or (done is None and needed <= 0):
                break
            if (self._sync / "tool_end").exists():
                raise ToolSideEndedError(f"the tool replay ended after action {done}, before action {needed}")
            await asyncio.sleep(POLL_SEC)
        return round(time.monotonic() - started, 3)

    async def _wait_for_schedule(self, turn: dict) -> float:
        """Until the turn is due after the tool side's start; returns how late it went out, in seconds."""
        while (started_ns := _read_int(self._align)) is None:
            if self._sync is not None and (self._sync / "tool_end").exists():
                raise ToolSideEndedError("the tool replay ended before it started")
            await asyncio.sleep(POLL_SEC)
        if self._mode == "unpaced":
            return 0.0
        due = started_ns / 1e9 + self._start_delay + float(turn["offset_sec"])
        wait = due - time.time()
        if wait > 0:
            await asyncio.sleep(wait)
        return round(max(0.0, time.time() - due), 3)

    def _write_llm_done(self, llm_index: int) -> None:
        partial = self._sync / f".llm_done.{os.getpid()}.partial"
        partial.write_text(f"{llm_index}\n")
        partial.replace(self._sync / "llm_done")

    def _append_log(self, entry: dict) -> None:
        if self._log is not None:
            with self._log.open("a") as log:
                log.write(json.dumps(entry) + "\n")


def _path_from_env(name: str, *, required: bool) -> pathlib.Path | None:
    value = os.environ.get(name)
    if not value:
        if required:
            raise ValueError(f"{name} is not set")
        return None
    return pathlib.Path(value)
