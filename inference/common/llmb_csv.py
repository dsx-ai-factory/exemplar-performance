# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The columns of llmb_inference_export.csv, and the one builder, check and writer of its rows.

One file per run, and one row per execution: one concurrency of a sweep, or one replay. A row is CORE followed by its
scenario's EXTENSION, and a value the run did not record is blank. Each platform's export reads its own run records
and hands them to build_rows(); write() writes the rows only when every one passes validate_row().

Standard library only; runs on Python 3.9.
"""

import csv
import json
import math
import re
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCHEMA_VERSION = 4
FILENAME = "llmb_inference_export.csv"
PLATFORMS = ("kubernetes", "slurm")
# The cluster_details keys, the same on every platform. nodes is a Slurm hostlist such as node[0145-0147];
# os_image, kernel_version and node_memory_gib are the host's, never a container's.
CLUSTER_DETAILS = (
    "platform", "nodes", "gpu_product", "gpus_per_node", "gpu_memory_mib", "driver_version", "os_image",
    "kernel_version", "node_memory_gib", "cpu", "kernel", "provider", "region", "zone", "instance_type",
    "k8s_version", "slurm_account", "slurm_partition",
)  # fmt: skip
CLUSTER_CPU = ("model", "online_cpus", "threads_per_core", "governor", "max_mhz", "vulnerabilities")
CLUSTER_KERNEL = ("build", "cmdline", "clocksource", "seccomp", "thp")
# The mode column: an llm-serving row's is the first word of its workload, an agent row's is how it replayed.
SERVING_MODES = ("synthetic", "trace")
MODES = ("replay", "capture-replay", "live")
# The workload column: synthetic <isl>/<osl> fixed | uniform <ratio>-1.0 | normal <mean>+-<sd>/<mean>+-<sd>, or
# trace <dataset> <sha8>, then, in this order where they apply, raw (no chat template), no-thinking, and
# effort-<effort> (a reasoning effort other than the model's default); or task <task id> <sha8>.
WORKLOAD = re.compile(
    r"(synthetic [1-9]\d*/[1-9]\d* (fixed|uniform 0\.\d*[1-9]-1\.0|normal [1-9]\d*\+-\d+/[1-9]\d*\+-\d+)"
    r"|trace [!-~]+ [0-9a-f]{8})( raw)?( no-thinking)?( effort-[a-z0-9]+)?"
    r"|task [!-~]+ [0-9a-f]{8}"
)
# The launch time, in UTC.
TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
GIT_COMMIT = re.compile(r"[0-9a-f]{40}")
# <run>-<execution id>; see execution_ids().
RUN_ID = re.compile(r"(.+)-([1-9]\d*)")
# The parts of wall_seconds and gpu_hours: the job, and the row's own measurement.
SPANS = {"llm-serving": ("job", "concurrency"), "agent-tools": ("job", "replay"), "agent-full-stack": ("job", "replay")}

CORE = [
    "export_schema_version",
    # benchmark_id names the curve and is the same on every platform; recipe_hash moves with any recipe change.
    "benchmark_id",
    "recipe_hash",
    "scenario",
    "goal",
    "run_id",
    "timestamp",
    "data_provenance",
    "user",
    "git_commit",
    "cluster",
    "arch",
    "job_mode",
    "mode",
    "workload",
    "load_generator",
    # JSON {"job": seconds, <measurement>: seconds} (SPANS), to the millisecond. job is the span the row's GPUs were
    # held: from the server's start, model load included, to the end of the last measurement on it; on Slurm, the
    # row's job. The measurement is the row's own: one concurrency of a sweep, or the replay.
    "wall_seconds",
    # Requests in flight for llm-serving, tasks replayed at once for an agent row.
    "concurrency",
    "exemplar_metric",
    "exemplar_unit",
    "exemplar_value",
    # true, or false with its reasons joined by "; ".
    "benchmark_valid",
    "invalid_reason",
    # JSON objects, except load_gen_command: the load generator's command line, as text.
    "details",
    "cluster_details",
    "timing",
    "load_gen_command",
    "framework_versions",
    "metrics",
]
LLM_SERVING = [
    "gpu_name",
    "num_gpus",
    "num_nodes",
    "model",
    "model_size",
    "served_model_id",
    "model_repo",
    "model_revision",
    "server_image",
    "engine",
    "orchestrator",
    # agg or disagg-<P>p<D>d, counting workers; parallelism is JSON {role: its PARALLELISM settings}.
    "topology",
    "parallelism",
    "dtype",
    "kv_cache_dtype",
    "max_model_len",
    # JSON: num_gpus x each part of wall_seconds / 3600, to 4 decimals. Every row of a job repeats its job part, so
    # count a job's GPU-hours once per job.
    "gpu_hours",
    # As METRICS["llm-serving"] defines them.
    "ttft_p50_ms",
    "tpot_p50_ms",
    "tps_per_gpu",
    "tps_per_user",
    "error_rate_pct",
    "kv_cache_usage_perc",
    "server_command",
]
AGENT_TOOLS = [
    "trajectory_sha256",
    "pacing",
    "num_cpu_cores",  # per task; a row uses num_cpu_cores x concurrency
    "cpu_name",
    # JSON {tool: {count, sec, p50, max, and original_sec and ratio when recorded}} for each tool and for "total".
    "tool_seconds",
]
AGENT_FULL_STACK = LLM_SERVING + AGENT_TOOLS
EXTENSION = {"llm-serving": LLM_SERVING, "agent-tools": AGENT_TOOLS, "agent-full-stack": AGENT_FULL_STACK}

# The settings of each parallelism role: data_parallel_attention is true or false, the others positive integers.
PARALLELISM = (
    "num_workers",
    "gpus_per_worker",
    "tensor_model_parallel_size",
    "data_parallel_size",
    "expert_model_parallel_size",
    "pipeline_model_parallel_size",
    "data_parallel_attention",
)
PARALLELISM_ROLES = ({"agg"}, {"prefill", "decode"})

# exemplar_metric and exemplar_unit by (scenario, goal): the only pairs a row can have. An agent-full-stack replay is
# judged by its wall_seconds.replay.
EXEMPLAR = {
    ("llm-serving", "pareto"): ("pareto_geomean", "geomean(tps/gpu*tps/user)"),
    ("agent-tools", "replay-fidelity"): ("replay_tool_sec", "s"),
    ("agent-full-stack", "replay-fidelity"): ("replay_wall_sec", "s"),
}


def exemplar(scenario, goal):
    """(exemplar_metric, exemplar_unit) of a row; None when its scenario and goal are not a pair in EXEMPLAR."""
    return EXEMPLAR.get((scenario, goal)) if isinstance(scenario, str) and isinstance(goal, str) else None


def pareto_geomean(tps_per_gpu, tps_per_user):
    """sqrt(tps_per_gpu x tps_per_user) at one point, to 4 decimals; None unless both are finite and positive."""
    try:
        a, b = float(tps_per_gpu), float(tps_per_user)
    except (TypeError, ValueError):
        return None
    return round((a * b) ** 0.5, 4) if math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0 else None


# exemplar_value: each exemplar metric at one rung.
EXEMPLAR_VALUE = {
    "pareto_geomean": lambda rung: pareto_geomean(rung.get("tps_per_gpu"), rung.get("tps_per_user")),
    "replay_tool_sec": lambda rung: ((rung.get("metrics") or {}).get("tool_sec") or {}).get("replay"),
    "replay_wall_sec": lambda rung: _span_seconds(rung.get("concurrency_span"), "replay"),
}

# The metrics column: each scenario's metric names, the same on every platform. A metric is a number (None below) or
# an object of some of its keys. Every number is finite and non-negative; a count (a name ending in "count", and each
# action count but reproduced_pct) is an integer. A writer leaves out what its run did not measure.
# STATS are statistics over the row's requests, as resparse names them.
STATS = ("mean", "stddev", "min", "max", "p50", "p90", "p95", "p99")
# The recording's value, the replay's, and replay / recording.
TRIPLE = ("original", "replay", "ratio")
METRICS = {
    "llm-serving": {
        # ms from sending a request to the first chunk with generated text, reasoning included.
        "ttft_ms": STATS,
        # ms per output token after the first, per successful request with at least 2: (latency - TTFT) / (output
        # tokens - 1). aiperf's inter_token_latency, sa-bench's median_tpot_ms; never a gap between chunks.
        # tps_per_user is 1000 / tpot_p50_ms.
        "tpot_ms": STATS,
        # ms from sending a request to its last token.
        "request_latency_ms": STATS,
        # The server's usage.prompt_tokens and usage.completion_tokens, chat template and reasoning included.
        "input_tokens": STATS,
        # Of input_tokens, those the server read from its prefix cache.
        "cached_input_tokens": STATS,
        "output_tokens": STATS,
        # The measured requests, warm-up excluded. request_count = successful_request_count + error_count, and
        # error_rate_pct is 100 x error_count / request_count.
        "request_count": None,
        "successful_request_count": None,
        "error_count": None,
        # Per second of the load generator's benchmark duration (aiperf's benchmark_duration). tps_per_gpu is
        # output_tokens_per_s / the GPUs the serving workers use: workers x GPUs per worker, summed over the roles.
        "output_tokens_per_s": None,
        "total_tokens_per_s": None,
        "requests_per_s": None,
    },
    "agent-tools": {
        # Seconds, as TRIPLE: in tool actions, in network-dependent ones and in the rest, from the first action's start
        # to the last one's end, and of CPU time.
        "tool_sec": TRIPLE,
        "network_sec": TRIPLE,
        "nonnetwork_sec": TRIPLE,
        "wall_sec": TRIPLE,
        "cpu_sec": TRIPLE,
        # Seconds in model calls, as TRIPLE: the recording's, and the replay's own when it calls a model.
        "llm_wait_sec": TRIPLE,
        # Action counts. reproduced_pct is the percentage of executed actions whose outcome matched the recording's.
        "actions": (
            "recorded",
            "executed",
            "network",
            "nonnetwork",
            "outcome_mismatches",
            "ok",
            "failed",
            "timed_out",
            "skipped",
            "reproduced_pct",
        ),
        "network_share_of_original_tool_sec": None,
        # One executed action's seconds in the replay and in the recording, and their ratio. A recorded action
        # includes the agent harness's handling of it, so the ratios check fidelity, not speed.
        "action_sec": STATS,
        "original_action_sec": STATS,
        "action_ratio": STATS,
        # The replay's seconds outside its actions. between_actions is unpaced time only.
        "overhead_sec": ("create", "start_stop", "remove", "between_actions"),
        # Only where the runtime measures them and the profiler marks them valid.
        "cpu": ("user_sec", "system_sec", "avg_cores_used", "utilization_pct", "peak_cores"),
        "memory": ("peak_mib",),
    },
}
# An agent-full-stack replay runs the tools as agent-tools does and re-sends the recorded LLM calls to its server.
METRICS["agent-full-stack"] = dict(
    METRICS["agent-tools"],
    # Per completed LLM call, as llm-serving names them.
    ttft_ms=STATS,
    tpot_ms=STATS,
    request_latency_ms=STATS,
    input_tokens=STATS,
    cached_input_tokens=STATS,
    output_tokens=STATS,
    request_count=None,
    successful_request_count=None,
    error_count=None,
)
# Objects in the metrics column for what one source alone reports: a load generator's other statistics under its own
# name, the server's /metrics under server, and GPU telemetry under gpu.
METRIC_SCOPES = ("aiperf", "sa-bench", "server", "gpu")

# A row without these cannot be attributed to a curve, a run, a workload or the code that ran it.
_REQUIRED = ("benchmark_id", "run_id", "cluster", "workload", "git_commit", "load_generator")
# The reason a row is invalid when its scenario counts requests and its metrics record none, or none that succeeded.
NO_REQUESTS = "the measurement did not complete: no requests were measured"
# A request's stream stalls when a gap between chunks after its second is over STALL_SECONDS and over STALL_GAPS
# times its median gap: the server goes on counting output tokens while the stream delivers nothing. The gap to the
# second chunk includes a disaggregated server's KV-cache transfer, so it is left out. A row is invalid when at least
# STALL_SHARE of the requests streamed at its concurrency, warm-up included, stalled.
STALL_SECONDS = 30
STALL_GAPS = 20
STALL_SHARE = 0.005


def stream_reasons(chunk_gaps):
    """[the invalid reason] when enough requests stalled, else []. chunk_gaps holds one list per successful streamed
    request: the ms between its consecutive chunks."""
    stalls = []
    for gaps in chunk_gaps:
        later = [gap for gap in gaps[1:] if _is_number(gap)]
        if later and max(later) > max(STALL_SECONDS * 1000, STALL_GAPS * statistics.median(later)):
            stalls.append(max(later))
    if not stalls or len(stalls) < STALL_SHARE * len(chunk_gaps):
        return []
    return [
        "stream integrity: %d of %d requests stalled mid-stream (up to %d s without a chunk)"
        % (len(stalls), len(chunk_gaps), round(max(stalls) / 1000))
    ]


def aiperf_chunk_gaps(records):
    """stream_reasons()'s chunk_gaps from aiperf's profile_export.jsonl records: each successful one's
    inter_chunk_latency."""
    gaps = []
    for record in records:
        metrics = record.get("metrics")
        latency = metrics.get("inter_chunk_latency") if isinstance(metrics, dict) else None
        latency = latency.get("value") if isinstance(latency, dict) else None
        if not record.get("error") and isinstance(latency, list):
            gaps.append(latency)
    return gaps


def serving_mode(workload):
    """An llm-serving row's mode: its workload's first word when that is one of SERVING_MODES, else None."""
    word = str(workload or "").split(" ", 1)[0]
    return word if word in SERVING_MODES else None


def validate_row(row):
    """Problems with one row, as a writer holds it or as read back from the file. An empty list means valid."""
    scenario = row.get("scenario")
    if not isinstance(scenario, str) or scenario not in EXTENSION:
        return ["scenario %r is not one of %s" % (scenario, ", ".join(EXTENSION))]
    columns = CORE + EXTENSION[scenario]
    problems = ["%s is missing" % c for c in columns if c not in row]
    problems += ["%s is not in the %s columns" % (c, scenario) for c in row if c not in columns]
    if str(row.get("export_schema_version")) != str(SCHEMA_VERSION):
        problems.append("export_schema_version %r is not %d" % (row.get("export_schema_version"), SCHEMA_VERSION))
    problems += ["%s is blank" % c for c in _REQUIRED if row.get(c) in (None, "")]
    run_id = row.get("run_id")
    if run_id not in (None, "") and not RUN_ID.fullmatch(str(run_id)):
        problems.append("run_id %r is not <run>-<execution id>, the execution id a positive integer" % run_id)
    commit = row.get("git_commit")
    if commit not in (None, "") and not GIT_COMMIT.fullmatch(str(commit)):
        problems.append("git_commit %r is not a full 40-hex commit" % commit)
    problems += _validity_problems(row.get("benchmark_valid"), row.get("invalid_reason"))
    if str(row.get("benchmark_valid")) == "true" and _measured_no_requests(scenario, _load(row.get("metrics"))):
        problems.append("metrics record no measured requests, but benchmark_valid is true")
    problems += _time_problems(row, scenario)
    problems += _metrics_problems(row.get("metrics"), scenario)
    workload = row.get("workload")
    if workload not in (None, "") and not WORKLOAD.fullmatch(str(workload)):
        problems.append("workload %r is not a workload label" % workload)
    timestamp = row.get("timestamp")
    if timestamp not in (None, ""):
        try:
            valid = TIMESTAMP.fullmatch(str(timestamp)) and datetime.strptime(str(timestamp), "%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            valid = False
        if not valid:
            problems.append("timestamp %r is not a UTC time, YYYY-MM-DDTHH:MM:SSZ" % timestamp)
    if row.get("job_mode") != "inference":
        problems.append("job_mode %r is not inference" % row.get("job_mode"))
    concurrency = str(row.get("concurrency"))
    if not (concurrency.isdecimal() and int(concurrency) >= 1):
        problems.append("concurrency %r is not a positive integer" % row.get("concurrency"))
    if not exemplar(scenario, row.get("goal")):
        problems.append("goal %r is not one of %s's goals" % (row.get("goal"), scenario))
    elif (row.get("exemplar_metric"), row.get("exemplar_unit")) != exemplar(scenario, row.get("goal")):
        problems.append(
            "exemplar_metric %r and exemplar_unit %r are not %s for goal %s"
            % (row.get("exemplar_metric"), row.get("exemplar_unit"), exemplar(scenario, row.get("goal")), row["goal"])
        )
    for column in ("details", "timing", "framework_versions", "server_command", "tool_seconds"):
        if column in columns and row.get(column) not in (None, "") and not isinstance(_load(row.get(column)), dict):
            problems.append("%s %r is not a JSON object" % (column, row.get(column)))
    mode = row.get("mode") or ""
    modes = SERVING_MODES if scenario == "llm-serving" else MODES
    if mode not in modes:
        problems.append("mode %r is not one of %s" % (mode, ", ".join(modes)))
    elif scenario == "llm-serving" and mode != serving_mode(workload):
        problems.append("mode %r is not the first word of workload %r" % (mode, workload))
    parallelism = row.get("parallelism")
    if parallelism not in (None, "") and not _parallelism_ok(parallelism):
        problems.append(
            "parallelism %r is not agg, or prefill and decode, each with exactly %s"
            % (parallelism, ", ".join(PARALLELISM))
        )
    cluster = _load(row.get("cluster_details"))
    cluster = cluster if isinstance(cluster, dict) else {}
    if cluster.get("platform") not in PLATFORMS:
        problems.append(
            "cluster_details.platform %r is not one of %s" % (cluster.get("platform"), ", ".join(PLATFORMS))
        )
    for name, allowed in (("", CLUSTER_DETAILS), ("cpu", CLUSTER_CPU), ("kernel", CLUSTER_KERNEL)):
        part = cluster.get(name) if name else cluster
        unknown = sorted(set(part) - set(allowed)) if isinstance(part, dict) else []
        if unknown:
            where = "cluster_details" + ("." + name if name else "")
            problems.append("%s has keys outside %s: %s" % (where, ", ".join(allowed), ", ".join(unknown)))
    return problems


def _parallelism_ok(text):
    """Whether a parallelism column's JSON is PARALLELISM_ROLES, each with exactly the PARALLELISM settings."""
    roles = _load(text)
    if not isinstance(roles, dict) or set(roles) not in PARALLELISM_ROLES:
        return False
    for settings in roles.values():
        if not isinstance(settings, dict) or set(settings) != set(PARALLELISM):
            return False
        if not isinstance(settings["data_parallel_attention"], bool):
            return False
        if not all(type(settings[k]) is int and settings[k] > 0 for k in PARALLELISM if k != "data_parallel_attention"):
            return False
    return True


def _is_number(value):
    """Whether `value` is a finite, non-negative int or float (not a bool)."""
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _load(text):
    """A JSON column's value, from its text or as a writer holds it; None when blank, the text when not JSON."""
    if text in (None, ""):
        return None
    if not isinstance(text, str):
        return text
    try:
        return json.loads(text)
    except ValueError:
        return text


def _measured_no_requests(scenario, metrics):
    """True when `scenario` counts requests and `metrics` has no request_count above 0, or none that succeeded: a
    successful_request_count of 0, or an error_count equal to request_count."""
    if "request_count" not in METRICS.get(scenario, {}):
        return False
    metrics = metrics if isinstance(metrics, dict) else {}
    count = metrics.get("request_count")
    errors = metrics.get("error_count")
    return (
        not (type(count) is int and count > 0)
        or metrics.get("successful_request_count") == 0
        or (type(errors) is int and errors >= count)
    )


def _validity_problems(valid, reason):
    """Problems with benchmark_valid and invalid_reason."""
    valid = str(valid)
    if valid not in ("true", "false"):
        return ["benchmark_valid %r is not true or false" % valid]
    if (valid == "false") != (reason not in (None, "")):
        return ["invalid_reason %r does not go with benchmark_valid %s" % (reason or "", valid)]
    return []


def _time_problems(row, scenario):
    """Problems with wall_seconds and, where the scenario has it, num_gpus and gpu_hours: wall_seconds blank or the
    scenario's SPANS, the measurement no longer than the job, num_gpus blank or at least 1, and gpu_hours exactly
    num_gpus x wall_seconds / 3600."""
    spans = SPANS.get(scenario, ("job",))
    seconds = _load(row.get("wall_seconds"))
    if seconds is not None and not (
        isinstance(seconds, dict) and seconds and set(seconds) <= set(spans) and all(map(_is_number, seconds.values()))
    ):
        return ["wall_seconds %r is not {%s: seconds}" % (row.get("wall_seconds"), " | ".join(spans))]
    seconds = seconds or {}
    problems = []
    measured = spans[-1]
    if seconds.get(measured, 0) > seconds.get("job", math.inf):
        problems.append(
            "wall_seconds.%s %s is longer than wall_seconds.job %s" % (measured, seconds[measured], seconds["job"])
        )
    if "gpu_hours" in EXTENSION.get(scenario, ()):
        gpus = str(row.get("num_gpus"))
        gpus = int(gpus) if gpus.isdecimal() else None
        if row.get("num_gpus") not in (None, "") and not (gpus and gpus >= 1):
            problems.append("num_gpus %r is not a positive integer" % row.get("num_gpus"))
        expected = _gpu_hours(gpus, seconds)
        if _load(row.get("gpu_hours")) != expected:
            problems.append(
                "gpu_hours %r is not num_gpus x wall_seconds / 3600 (%s)" % (row.get("gpu_hours"), _json(expected))
            )
    return problems


def _metrics_problems(text, scenario):
    """Problems with the metrics column: blank, or an object of the scenario's METRICS and METRIC_SCOPES."""
    metrics = _load(text)
    if metrics is None:
        return []
    if not isinstance(metrics, dict):
        return ["metrics %r is not a JSON object" % (text,)]
    known = METRICS.get(scenario, {})
    problems = []
    for name, value in sorted(metrics.items()):
        if name in METRIC_SCOPES:
            if not isinstance(value, dict):
                problems.append("metrics.%s is not an object" % name)
            continue
        if name not in known:
            problems.append(
                "metrics.%s is not a %s metric (llmb_csv.METRICS) or scope (METRIC_SCOPES)" % (name, scenario)
            )
            continue
        keys = known[name]
        if keys is None:
            values = {"": value}
        else:
            values = value if isinstance(value, dict) and value else None
        if values is None or (keys is not None and not set(values) <= set(keys)):
            problems.append("metrics.%s %s is not an object of some of %s" % (name, json.dumps(value), ", ".join(keys)))
            continue
        for key, number in values.items():
            path = "metrics.%s%s" % (name, "." + key if key else "")
            count = path.endswith("count") or (name == "actions" and key != "reproduced_pct")
            if not _is_number(number) or (count and type(number) is not int):
                kind = "a non-negative integer" if count else "a non-negative number"
                problems.append("%s %s is not %s" % (path, json.dumps(number), kind))
    counts = [metrics.get(k) for k in ("request_count", "successful_request_count", "error_count")]
    if all(type(c) is int for c in counts) and counts[0] != counts[1] + counts[2]:
        problems.append("metrics.request_count %d is not successful_request_count + error_count" % counts[0])
    return problems


def _json(value):
    """A JSON column: `value` without its None values (_prune), compact, with sorted keys. None when nothing is left, so
    the column is blank."""
    value = _prune(value)
    return None if value is None else json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _prune(value):
    """`value` without its None values and without the objects that are or become empty; None when nothing is left."""
    if isinstance(value, dict):
        kept = {k: v for k, v in ((k, _prune(v)) for k, v in value.items()) if v is not None}
        return kept or None
    return value


# An ISO-8601 time with its zone, to any fraction of a second. Python 3.9's fromisoformat() takes neither Z nor
# nanoseconds.
_INSTANT = re.compile(r"(\d{4})-(\d\d)-(\d\d)[T ](\d\d):(\d\d):(\d\d)(?:\.(\d+))?(Z|[+-]\d\d:?\d\d)")


def _instant(value):
    """Unix seconds from an aware datetime, Unix seconds, or ISO-8601 text with its zone. Raises ValueError for
    anything else, a time without a zone included."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError("time %s has no zone" % value.isoformat())
        return value.timestamp()
    if _is_number(value):
        return float(value)
    match = _INSTANT.fullmatch(str(value).strip())
    if not match:
        raise ValueError("time %r is not ISO-8601 with a zone, an aware datetime or Unix seconds" % (value,))
    year, month, day, hour, minute, second, fraction, zone = match.groups()
    offset = timedelta(0)
    if zone != "Z":
        digits = zone[1:].replace(":", "")
        offset = timedelta(hours=int(digits[:2]), minutes=int(digits[2:])) * (-1 if zone[0] == "-" else 1)
    moment = datetime(*map(int, (year, month, day, hour, minute, second)), tzinfo=timezone(offset))
    return moment.timestamp() + float("0." + (fraction or "0"))


def _span_seconds(span, name):
    """The seconds of a (start, end) span, to the millisecond; None when the span or either end is unknown. Raises
    ValueError for a span that ends before it starts."""
    if span is None:
        return None
    start, end = span
    if start in (None, "") or end in (None, ""):
        return None
    seconds = _instant(end) - _instant(start)
    if seconds < 0:
        raise ValueError("the %s span %s ends before it starts" % (name, (start, end)))
    return round(seconds, 3)


def _gpu_hours(num_gpus, seconds):
    """{part: num_gpus x its seconds / 3600, to 4 decimals}; None unless num_gpus and some part are known."""
    if not num_gpus or not seconds:
        return None
    return {part: round(int(num_gpus) * value / 3600, 4) for part, value in seconds.items()}


def _reasons(*lists):
    """The invalid reasons of the lists, in order, stripped, without blanks or repeats. Raises ValueError for a list
    that is not a list of text."""
    out = []
    for reasons in lists:
        if reasons is None:
            continue
        if isinstance(reasons, str) or not all(isinstance(r, str) for r in reasons):
            raise ValueError("invalid_reasons %r is not a list of text" % (reasons,))
        for reason in reasons:
            if reason.strip() and reason.strip() not in out:
                out.append(reason.strip())
    return out


def execution_ids(rungs):
    """Each rung's execution id: its 1-based position among the run's rungs in order of the start of their
    concurrency_span. A rung whose start is unknown or unreadable follows the rung listed before it, and rungs that
    start together keep their listed order, so every export of a run gives an execution the same id."""
    keys, last = [], -math.inf
    for rung in rungs:
        span = rung.get("concurrency_span") or (None, None)
        try:
            last = last if span[0] in (None, "") else _instant(span[0])
        except ValueError:
            pass
        keys.append(last)
    order = sorted(range(len(keys)), key=lambda i: (keys[i], i))
    ids = [0] * len(keys)
    for position, i in enumerate(order, 1):
        ids[i] = position
    return ids


def build_rows(identity, setup, rungs, run):
    """One run's rows, one per rung in order of concurrency, each with every column of its scenario.

    identity, setup (None for agent-tools), each rung and run hold their columns under the columns' names, and:
      identity  workload_label, the workload column; gpu, gpu_name; trajectory, trajectory_sha256 (else a trajectory
                workload's sha256); and an agent row's mode. An llm-serving row's is serving_mode(workload_label).
      rung      concurrency_span, the (start, end) of its measurement; invalid_reasons, a list of text; and
                execution_id when a run's rows come from several calls, else the rungs are numbered by execution_ids().
      run       platform; run_id, the run's own; job_span, the (start, end) its GPUs were held; and invalid_reasons
                that apply to every row.

    A span's ends are aware datetimes, Unix seconds or ISO-8601 text with a zone, and None is unknown. A row is
    invalid for any reason given, or else for NO_REQUESTS when its scenario counts requests and it measured none, or
    none that succeeded. Objects become compact JSON without their None values, and None a blank. Raises ValueError
    for a goal without an exemplar(), an unreadable time, a span that ends before it starts, or invalid_reasons that
    are not a list of text.
    """
    goal = identity.get("goal")
    scenario = identity.get("scenario")
    if not isinstance(goal, str) or not exemplar(scenario, goal):
        raise ValueError("goal %r has no exemplar metric in llmb_csv.EXEMPLAR" % (goal,))
    metric, unit = exemplar(scenario, goal)
    workload = identity.get("workload")
    replayed = workload.get("sha256") if isinstance(workload, dict) and workload.get("type") == "trajectory" else None
    setup = setup or {}
    num_gpus = setup.get("num_gpus")
    job_seconds = _span_seconds(run.get("job_span"), "job")
    base = {
        "export_schema_version": SCHEMA_VERSION,
        "benchmark_id": identity.get("benchmark_id"),
        "recipe_hash": run.get("recipe_hash"),
        "scenario": scenario,
        "goal": goal,
        "timestamp": run.get("timestamp"),
        "data_provenance": run.get("data_provenance"),
        "user": run.get("user"),
        "git_commit": run.get("git_commit"),
        "cluster": run.get("cluster"),
        "arch": run.get("arch"),
        "job_mode": "inference",
        "mode": serving_mode(identity.get("workload_label")) if scenario == "llm-serving" else identity.get("mode"),
        "workload": identity.get("workload_label"),
        "load_generator": identity.get("load_generator"),
        "exemplar_metric": metric,
        "exemplar_unit": unit,
        "details": _json(run.get("details")),
        "cluster_details": _json(dict(run.get("cluster_details") or {}, platform=run.get("platform"))),
        "timing": _json(run.get("timing")),
        "framework_versions": _json(run.get("framework_versions")),
        "gpu_name": identity.get("gpu"),
        "num_gpus": num_gpus,
        "num_nodes": setup.get("num_nodes"),
        "model": identity.get("model"),
        "model_size": identity.get("model_size"),
        "served_model_id": setup.get("served_model_id"),
        "model_repo": setup.get("model_repo"),
        "model_revision": setup.get("model_revision"),
        "server_image": setup.get("server_image"),
        "engine": identity.get("engine"),
        "orchestrator": setup.get("orchestrator"),
        "topology": setup.get("topology"),
        "parallelism": _json(setup.get("parallelism")),
        "dtype": identity.get("dtype"),
        "kv_cache_dtype": identity.get("kv_cache_dtype"),
        "max_model_len": setup.get("max_model_len"),
        "server_command": _json(setup.get("server_command")),
        "trajectory_sha256": identity.get("trajectory") or replayed,
        "pacing": identity.get("pacing"),
        "num_cpu_cores": identity.get("num_cpu_cores"),
        "cpu_name": run.get("cpu_name"),
    }
    columns = CORE + EXTENSION.get(scenario, [])
    given = [rung.get("execution_id") for rung in rungs]
    ids = given if None not in given else execution_ids(rungs)
    measured = SPANS.get(scenario, SPANS["llm-serving"])[-1]
    rows = []
    for i, rung in sorted(enumerate(rungs), key=lambda pair: int(pair[1].get("concurrency") or 0)):
        seconds = _prune({"job": job_seconds, measured: _span_seconds(rung.get("concurrency_span"), measured)})
        reasons = _reasons(run.get("invalid_reasons"), rung.get("invalid_reasons"))
        if not reasons and _measured_no_requests(scenario, rung.get("metrics")):
            reasons = [NO_REQUESTS]
        row = dict(
            base,
            run_id="%s-%s" % (run["run_id"], ids[i]) if run.get("run_id") not in (None, "") else None,
            concurrency=rung.get("concurrency"),
            exemplar_value=EXEMPLAR_VALUE[metric](rung),
            benchmark_valid="false" if reasons else "true",
            invalid_reason="; ".join(reasons),
            wall_seconds=_json(seconds),
            gpu_hours=_json(_gpu_hours(num_gpus, seconds)),
            metrics=_json(rung.get("metrics")),
            load_gen_command=rung.get("load_gen_command"),
            ttft_p50_ms=rung.get("ttft_p50_ms"),
            tpot_p50_ms=rung.get("tpot_p50_ms"),
            tps_per_gpu=rung.get("tps_per_gpu"),
            tps_per_user=rung.get("tps_per_user"),
            error_rate_pct=rung.get("error_rate_pct"),
            kv_cache_usage_perc=rung.get("kv_cache_usage_perc"),
            tool_seconds=_json(rung.get("tool_seconds")),
        )
        rows.append({c: "" if row.get(c) is None else row[c] for c in columns})
    return rows


def write(path, rows):
    """Write one run's rows to the CSV at `path`, an object or list as its _json() text. Raises ValueError, and writes
    nothing, when there is no row, the rows are of several scenarios, a row fails validate_row(), or the rows are not
    one run's executions, each once."""
    if not rows:
        raise ValueError("no rows, nothing written")
    rows = [{k: _json(v) if isinstance(v, (dict, list)) else v for k, v in row.items()} for row in rows]
    scenarios = sorted({str(row.get("scenario")) for row in rows})
    if len(scenarios) > 1:
        raise ValueError("rows of several scenarios (%s), nothing written" % ", ".join(scenarios))
    problems = ["concurrency %s: %s" % (row.get("concurrency"), p) for row in rows for p in validate_row(row)]
    if problems:
        raise ValueError("rows fail llmb_csv.validate_row(), nothing written:\n  " + "\n  ".join(problems))
    run_ids = [str(row["run_id"]) for row in rows]
    if len({r.rpartition("-")[0] for r in run_ids}) > 1 or len(set(run_ids)) < len(run_ids):
        raise ValueError("run_id %s: not one run's executions, each once; nothing written" % ", ".join(run_ids))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CORE + EXTENSION[scenarios[0]], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
