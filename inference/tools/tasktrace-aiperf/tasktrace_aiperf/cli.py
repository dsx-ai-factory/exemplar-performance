# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tasktrace-aiperf trace|report: what AIPerf sends for a trajectory's LLM calls, and what it measured."""

from __future__ import annotations

import argparse
import sys

from tasktrace_aiperf.report import cmd_report
from tasktrace_aiperf.trace import SEED, cmd_trace


def build_parser():
    parser = argparse.ArgumentParser(prog="tasktrace-aiperf", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("trace", help="what AIPerf sends for a trajectory's LLM side")
    s.add_argument("--trace", required=True)
    s.add_argument("--out-dir", required=True, help="where trace.jsonl, warmup.jsonl and turns.json go")
    s.add_argument("--model", required=True, help="the served model id")
    s.add_argument(
        "--mode",
        choices=("loop-order", "recorded", "unpaced"),
        default="unpaced",
        help="each call after the tool actions recorded before it (loop-order, a trajectory without timings), at its "
        "recorded offset from the tool side's start (recorded) or back to back (unpaced)",
    )
    s.add_argument("--seed", type=int, default=SEED, help="seed for the synthetic prompt tokens")
    s.set_defaults(fn=cmd_trace)
    s = sub.add_parser("report", help="llm_replay_report.json from AIPerf's per-request export")
    s.add_argument("--trace", required=True)
    s.add_argument("--turns", required=True, help="the turn map `trace` wrote")
    s.add_argument("--export", default="", help="AIPerf's profile_export.jsonl")
    s.add_argument("--gate-log", default="", help="the tasktrace-loop-order transport's per-turn waits")
    s.add_argument("--output", required=True, help="where to write the report (llm_replay_report.json)")
    s.add_argument("--not-attempted", default="", help="AIPerf did not run: fail every call with this reason")
    s.set_defaults(fn=cmd_report)
    return parser


def main(argv=None):
    """Runs the command; prints an input it cannot use and exits 2."""
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (OSError, ValueError) as exc:
        print(f"[tasktrace-aiperf {args.command}] ERROR: {exc}", file=sys.stderr)
        return 2
