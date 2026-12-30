# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tasktrace-aiperf report: AIPerf's per-request export mapped back to the trajectory's recorded calls."""

from __future__ import annotations

import json
import pathlib
import time

from tasktrace_aiperf.trajectory import (
    calls_in_order,
    number,
    read_trajectory,
    token_count,
    write_json,
)


def _percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))]


def _fmt_sec(value):
    return f"{float(value):.1f}s" if isinstance(value, (int, float)) else "n/a"


def _fmt_ratio(value):
    return f"{value:.3f}" if isinstance(value, (int, float)) else "n/a"


def llm_replay_summary(rows, pacing, wall):
    ok = [r for r in rows if r["status"] == "ok"]
    failed = [r for r in rows if r["status"] == "failed"]
    untimed = any(r.get("source_wall_time_sec") is None for r in ok)
    live = None if untimed else sum(r["source_wall_time_sec"] for r in ok)
    replay = sum(r.get("wall_time_sec") or 0.0 for r in ok)
    generated = sum(r.get("completion_tokens") or 0 for r in ok)
    ttfts = [r["ttft_sec"] for r in ok if isinstance(r.get("ttft_sec"), (int, float))]
    lags = [r["schedule_lag_sec"] for r in rows if isinstance(r.get("schedule_lag_sec"), (int, float))]
    return {
        "calls_recorded": len(rows),
        "calls_replayed": len(ok),
        "calls_failed": len(failed),
        "calls_skipped": len(rows) - len(ok) - len(failed),
        "llm_wait_live_sec": round(live, 3) if live is not None else None,
        "llm_wait_replay_sec": round(replay, 3),
        "replay_to_live_llm_ratio": round(replay / live, 4) if live and ok else None,
        "prompt_tokens_recorded": sum(r.get("source_prompt_tokens") or 0 for r in ok),
        "prompt_tokens_replayed": sum(r.get("prompt_tokens") or 0 for r in ok),
        "cached_tokens_recorded": sum(r.get("source_cached_tokens") or 0 for r in ok),
        "cached_tokens_replayed": sum(r.get("cached_tokens") or 0 for r in ok),
        "completion_tokens_recorded": sum(r.get("source_completion_tokens") or 0 for r in ok),
        "completion_tokens_replayed": generated,
        "generation_tokens_per_sec": round(generated / replay, 2) if replay > 0 else None,
        "ttft_p50_sec": round(_percentile(ttfts, 0.5), 4) if ttfts else None,
        "ttft_max_sec": round(max(ttfts), 4) if ttfts else None,
        "schedule_lag_max_sec": round(max(lags), 3) if lags else None,
        "pacing": pacing,
        "wall_time_sec": round(wall, 3),
    }


def _call_row(call):
    """The recorded side of one LLM call's report row."""
    return {
        "llm_index": call.get("llm_index"),
        "source_prompt_tokens": token_count(call, "prompt_tokens") or None,
        "source_cached_tokens": token_count(call, "cached_prompt_tokens"),
        "source_completion_tokens": token_count(call, "completion_tokens") or None,
        "source_wall_time_sec": number(call.get("wall_time_sec")),
        "status": "skipped",
    }


def _jsonl(path):
    """The JSON objects in a JSONL file, skipping any other line; none when `path` is unset or not a file."""
    if not path or not pathlib.Path(path).is_file():
        return
    with open(path) as f:
        for line in f:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                yield record


def _aiperf_records(path):
    """AIPerf's per-request export (profile_export.jsonl) by turn index."""
    records = {}
    for record in _jsonl(path):
        meta = record.get("metadata")
        if isinstance(meta, dict) and isinstance(meta.get("turn_index"), int):
            records[meta["turn_index"]] = record
    return records


def _utc(unix_ns):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(unix_ns / 1e9)) if isinstance(unix_ns, int) else None


def _aiperf_error(error):
    if isinstance(error, dict):
        kind = error.get("type") or (f"HTTP {error['code']}" if error.get("code") else "error")
        return f"{kind}: {error.get('message') or ''}".strip()[:300]
    return str(error)[:300]


def cmd_report(args):
    """Writes llm_replay_report.json from AIPerf's export; exits 1 when any call failed."""
    _, llm_calls = read_trajectory(args.trace)
    plan = json.loads(pathlib.Path(args.turns).read_text())
    turn_of = {int(t["llm_index"]): int(i) for i, t in plan["turns"].items()}
    records = _aiperf_records(args.export)
    gate = {entry.get("turn_index"): entry for entry in _jsonl(args.gate_log)}
    rows, spans = [], []
    for call in calls_in_order(llm_calls):
        row = _call_row(call)
        turn = turn_of.get(int(call["llm_index"])) if call.get("llm_index") is not None else None
        if turn is None:
            row["reason"] = "no recorded token counts"
        elif args.not_attempted:
            row.update(status="failed", error=f"not attempted: {args.not_attempted}")
        elif turn not in records:
            row.update(status="failed", error="not sent: AIPerf has no record of this call")
        else:
            record = records[turn]
            metrics = record.get("metrics") or {}

            def value(name, metrics=metrics):
                metric = metrics.get(name)
                return metric.get("value") if isinstance(metric, dict) else metric

            timing = gate.get(turn) or {}
            for key in ("loop_wait_sec", "schedule_lag_sec"):
                if key in timing:
                    row[key] = timing[key]
            sent, returned = timing.get("sent_monotonic_ns"), timing.get("returned_monotonic_ns")
            stamped = isinstance(sent, int) and isinstance(returned, int)
            if stamped:
                spans.append((row, timing))
            latency, ttft = value("request_latency"), value("time_to_first_token")
            if record.get("error"):
                row.update(status="failed", error=_aiperf_error(record["error"]))
            elif not stamped:
                row.update(status="failed", error="the transport recorded no send and return times for this call")
            else:
                completion = value("usage_completion_tokens")
                row.update(
                    status="ok",
                    wall_time_sec=round((returned - sent) / 1e9, 4),
                    aiperf_request_latency_sec=round(latency / 1000, 4) if isinstance(latency, (int, float)) else None,
                    ttft_sec=round(ttft / 1000, 4) if isinstance(ttft, (int, float)) else None,
                    prompt_tokens=value("usage_prompt_tokens"),
                    completion_tokens=completion,
                    cached_tokens=value("usage_prompt_cache_read_tokens"),
                )
                if completion != row["source_completion_tokens"]:
                    row.update(
                        status="failed",
                        error=f"the server generated {completion} of {row['source_completion_tokens']} completion tokens",
                    )
        rows.append(row)
    origin = min((t["sent_monotonic_ns"] for _, t in spans), default=None)
    for row, t in spans:
        row["offset_sec"] = round((t["sent_monotonic_ns"] - origin) / 1e9, 3)
    wall = (max(t["returned_monotonic_ns"] for _, t in spans) - origin) / 1e9 if spans else 0.0
    sent_unix = [t["sent_unix_ns"] for _, t in spans if "sent_unix_ns" in t]
    returned_unix = [t["returned_unix_ns"] for _, t in spans if "returned_unix_ns" in t]
    summary = llm_replay_summary(rows, plan.get("pacing"), wall)
    report = {
        "schema_version": 1,
        "kind": "tasktrace-llm-replay",
        "trace": args.trace,
        "load_generator": {"name": "aiperf", "transport": "tasktrace-loop-order", "export": args.export or None},
        "model": plan.get("model"),
        "mode": plan.get("mode"),
        "pacing": plan.get("pacing"),
        "seed": plan.get("seed"),
        "timeline_start_monotonic_sec": round(origin / 1e9, 6) if origin is not None else None,
        "started_at_utc": _utc(min(sent_unix, default=None)),
        "finished_at_utc": _utc(max(returned_unix, default=None)),
        "summary": summary,
        "calls": rows,
    }
    pathlib.Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(
        f"[tasktrace-aiperf report] {summary['calls_replayed']}/{summary['calls_recorded']} calls replayed, "
        f"{summary['calls_failed']} failed; llm wait replay {_fmt_sec(summary['llm_wait_replay_sec'])} vs live "
        f"{_fmt_sec(summary['llm_wait_live_sec'])} (ratio {_fmt_ratio(summary['replay_to_live_llm_ratio'])}); "
        f"report: {args.output}",
        flush=True,
    )
    return 1 if summary["calls_failed"] else 0
