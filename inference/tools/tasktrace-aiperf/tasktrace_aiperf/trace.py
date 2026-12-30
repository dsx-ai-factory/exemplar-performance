# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tasktrace-aiperf trace: what AIPerf sends for a trajectory's LLM calls, and the transport's turn map."""

from __future__ import annotations

import json
import pathlib
import random

from tasktrace_aiperf.trajectory import (
    NOT_EXECUTED,
    calls_in_order,
    first_start,
    number,
    read_trajectory,
    token_count,
    write_json,
)

TOKEN_ID_LOW, TOKEN_ID_HIGH = 1000, 30000
SEED = 20260921
SESSION = "replay"

WARMUP_PROMPT_TOKENS = (2048, 8192, 32768)
WARMUP_COMPLETION_TOKENS = 16


def synthetic_prompt(previous, prompt_tokens, rng):
    """Token ids for one call: the previous call's prompt as the prefix, fresh ids for the rest."""
    reuse = max(0, min(len(previous), prompt_tokens))
    ids = list(previous[:reuse])
    ids.extend(rng.randrange(TOKEN_ID_LOW, TOKEN_ID_HIGH) for _ in range(prompt_tokens - reuse))
    return ids


def completion_payload(model, ids, max_tokens):
    """One streamed completion of exactly `max_tokens` tokens (ignore_eos), ending with the server's usage record."""
    return {
        "model": model,
        "prompt": ids,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def _write_jsonl(path, rows):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def cmd_trace(args):
    """Writes trace.jsonl, warmup.jsonl and turns.json for a trajectory's LLM calls; prints TURNS= and WARMUP=."""
    actions, llm_calls = read_trajectory(args.trace)
    calls = calls_in_order(llm_calls)
    mode = args.mode
    if mode == "loop-order":
        missing = [a.get("action_index") for a in actions if "after_llm_index" not in a]
        if missing:
            raise ValueError(
                f"trajectory action {missing[0]} has no after_llm_index; loop order needs a trajectory written with "
                "tasktrace-capture --trajectory-timings omit."
            )
    elif mode == "recorded" and any(number(c.get("started_at_epoch")) is None for c in calls):
        raise ValueError("the trajectory carries no recorded call times; replay it with --mode loop-order.")
    origin = first_start(calls)
    first_action = first_start([a for a in actions if a.get("exception_info") != NOT_EXECUTED])
    executed = [(a.get("after_llm_index"), int(a["action_index"])) for a in actions if "action_index" in a]
    rng = random.Random(args.seed)
    previous, rows, turns, done_before = [], [], {}, None
    for call in calls:
        prompt_tokens = token_count(call, "prompt_tokens")
        completion_tokens = token_count(call, "completion_tokens")
        if prompt_tokens <= 0 or completion_tokens <= 0 or call.get("llm_index") is None:
            if mode == "loop-order" and call.get("llm_index") is not None:
                skipped = int(call["llm_index"])
                if turns:
                    last = turns[str(len(rows) - 1)]
                    last["done_through"] = max(last.get("done_through", last["llm_index"]), skipped)
                else:
                    done_before = skipped if done_before is None else max(done_before, skipped)
            continue
        llm_index = int(call["llm_index"])
        ids = synthetic_prompt(previous, prompt_tokens, rng)
        previous = ids
        rows.append({"session_id": SESSION, "payload": completion_payload(args.model, ids, completion_tokens)})
        turn = {"llm_index": llm_index}
        if mode == "loop-order":
            turn["after_tool_index"] = max(
                (i for after, i in executed if after is None or after < llm_index), default=0
            )
        else:
            start = number(call.get("started_at_epoch"))
            turn["offset_sec"] = round(start - origin, 6) if start is not None and origin is not None else 0.0
        turns[str(len(rows) - 1)] = turn
    largest = max((token_count(c, "prompt_tokens") for c in calls), default=0)
    shapes = list(WARMUP_PROMPT_TOKENS) + ([largest] if largest > WARMUP_PROMPT_TOKENS[-1] else [])
    warm_rng = random.Random(args.seed + 1)
    warmup = [
        {
            "session_id": f"warmup-{n}",
            "payload": completion_payload(args.model, synthetic_prompt([], tokens, warm_rng), WARMUP_COMPLETION_TOKENS),
        }
        for n, tokens in enumerate(shapes)
    ]
    lead = (origin - first_action) if mode == "recorded" and origin is not None and first_action is not None else 0.0
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out / "trace.jsonl", rows)
    _write_jsonl(out / "warmup.jsonl", warmup)
    plan = {
        "schema_version": 1,
        "mode": mode,
        "pacing": "recorded" if mode == "recorded" else "unpaced",
        "seed": args.seed,
        "model": args.model,
        "trace": args.trace,
        "start_delay_sec": round(lead, 6),
        "turns": turns,
    }
    if done_before is not None:
        plan["done_before"] = done_before
    write_json(out / "turns.json", plan)
    print(f"TURNS={len(rows)}")
    print(f"WARMUP={len(warmup)}")
    return 0
