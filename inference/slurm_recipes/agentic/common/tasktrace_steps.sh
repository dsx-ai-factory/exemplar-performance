#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# One TaskTrace step inside the task image, the same on Slurm and on Kubernetes:
#   tasktrace_steps.sh warmup    the server: once it lists the model, send untimed requests shaped like the
#                                trajectory's, so the replay does not pay for the server's first compiles, then
#                                record it (server.json)
#   tasktrace_steps.sh capture   the live agent run (tasktrace-capture --runtime current), its trajectory
#                                staged for the replay, then the hand-off (capture.env)
#   tasktrace_steps.sh replay    the tool side, in place in this container (tasktrace --runtime current),
#                                then summary.json
#   tasktrace_steps.sh llm       the recorded model calls against the server, sent by AIPerf through
#                                TaskTrace's tasktrace-loop-order transport, in step with the tool side
#
# Only where the launcher runs the steps differs (TT_LAYOUT):
#   pods     the Kubernetes cells: warmup, then capture, each in a fresh pod, then the replays, each pod running
#            llm in a second container beside it; they hand off the loop order through a memory-backed volume both
#            containers mount, the rest through files on the run's shared volume
#   inline   the capture and the replay are the only containers (srt-slurm's capture service and custom
#            benchmark): capture warms the server up first; replay warms it up when nothing was captured, and
#            runs llm next to the tool side
# Without a server (no TT_SERVER_URL) there is no warmup or llm step: the capture talks to TT_API_BASE.
#
# Nothing here talks to the launcher: settings arrive as TT_* variables, the tools as mounts, the server as a
# URL. The trajectory's trace.json and, when the launcher does not describe the server, the serving config it
# names (common/serving/<name>.env) supply the rest.
#   TT_MODE            tasktrace-replay | tasktrace-capture-replay
#   TT_SELECTOR        the trajectory: trace.json `selector` under $TT_HOME/trajectories
#   TT_LAYOUT          inline | pods (default inline)
#   TT_HOME            the tools: bin/[<arch>/]tasktrace, common/, trajectories/ (default /tasktrace)
#   TT_OUT             the run's outputs: capture/, server/, and the replay's (default /logs/tasktrace)
#   TT_INDEX           with several replays at once, this one's index: its outputs go under $TT_OUT/<index>
#   TT_REPLAYS         how many replay at once, each on its own CPUs (default 1)
#   TT_CPUS            CPUs the capture and each tool-side replay pin (default 4)
#   TT_CPUSET          those CPUs, named, for one replay (default: slice TT_INDEX of this container's CPUs)
#   TT_LOOP_DIR        a node-local or memory-backed directory for the loop-order hand-off between the tool
#                      side and the model calls (its loop_order/; default /dev/shm/tasktrace)
#   TT_PACING          unpaced | recorded (default unpaced); a trajectory without timings replays unpaced, in
#                      the recorded agent-loop order
#   TT_TIMEOUT_SEC     tool-side replay timeout, seconds (default: none)
#   TT_WORKDIR         the task's working directory (default /testbed)
#   TT_HIDE_PATHS      colon-separated directories the launcher mounts that the task image never had; the
#                      agent's and the replay's commands see them empty, as they see $LLMB_WORKLOAD (the venvs
#                      and uv's cache the Slurm recipes mount from there)
#   TT_IMAGE_REF       the task image, <repository>:<tag>@sha256:<digest>, and TT_IMAGE_DIGEST (default:
#                      trace.json's image)
#   TT_PYTHON          a Python >= 3.8 in the task image (default /usr/bin/python3)
#   TT_JOB_ID, TT_NODE, TT_GPU_TYPE, TT_CONTAINER_CPU   recorded with the capture and in cpu_regime.json
# With a server:
#   TT_SERVER_URL      the server, e.g. http://localhost:8000
#   TT_SERVED_MODEL    the model it serves (default: the serving config's)
#   TT_AIPERF_VENV     AIPerf's venv with tasktrace-aiperf (its command and the tasktrace-loop-order transport), at
#                      the path it was built at
#                      (default $LLMB_WORKLOAD/aiperf-venv)
#   TT_SERVER_RECORD   what the server's wrapper recorded (its cpuset, GPUs, node), when it did
#   TT_SERVER_CONFIG   with the other TT_SERVER_* fields of server.json, the server as the launcher
#                      describes it (default: the serving config)
#   TT_LLM_TIMEOUT     per-call timeout of the model calls, seconds (default 1800)
# The capture:
#   TT_CAPTURE_VENV    tasktrace-capture's venv, at the path it was built at (default $LLMB_WORKLOAD/venv)
#   TT_LIVE_MODEL      <provider>/<model id> (default with a server: openai/<served model>)
#   TT_API_BASE        without a server: the endpoint the agent talks to, and TT_API_KEY its key
#   TT_AGENT_TIMEOUT   seconds the live agent may run (default 2400)
#   TT_TRAJECTORY_TIMINGS     keep | omit: whether the trajectory records timings (default keep)
#   TT_SOURCE_IMAGE_BASHRC    1 | 0: commands get the image's .bashrc, as the trace records (default 1)
#   TT_SKIP_ENDPOINT_CHECK    1 skips the one-token request before the live run
#   TT_CAPTURE_ARGS    more tasktrace-capture arguments, split on whitespace, after these

set -eu -o pipefail

STEP="${1:?usage: tasktrace_steps.sh warmup|capture|replay|llm}"
die() {
    echo "[tasktrace] ERROR: $*" >&2
    exit 1
}
MODE="${TT_MODE:?TT_MODE not set (tasktrace-replay or tasktrace-capture-replay)}"
[[ $MODE == tasktrace-replay || $MODE == tasktrace-capture-replay ]] || die "unknown TT_MODE '$MODE'"
LAYOUT="${TT_LAYOUT:-inline}"
[[ $LAYOUT == inline || $LAYOUT == pods ]] || die "unknown TT_LAYOUT '$LAYOUT' (want inline or pods)"
SERVER_URL="${TT_SERVER_URL:-}"
SERVER_URL="${SERVER_URL%/}"
# Inline with a server, the capture and the replay send the model calls (warm-up, llm) from their own container.
LLM_INLINE=0
if [[ -n $SERVER_URL && $LAYOUT == inline ]]; then LLM_INLINE=1; fi
case "$STEP" in
    capture) [[ $MODE == tasktrace-capture-replay ]] || die "the capture step belongs to TT_MODE=tasktrace-capture-replay" ;;
    replay) ;;
    warmup | llm)
        [[ -n $SERVER_URL ]] || die "the $STEP step needs a server (TT_SERVER_URL)"
        [[ $LAYOUT == pods ]] || die "with TT_LAYOUT=inline, the capture and replay steps run $STEP themselves"
        ;;
    *) die "unknown step '$STEP' (want warmup, capture, replay or llm)" ;;
esac

TT_HOME="${TT_HOME:-/tasktrace}"
RUN_DIR="${TT_OUT:-/logs/tasktrace}"
CAPTURE_OUT="$RUN_DIR/capture"
SERVER_DIR="$RUN_DIR/server"
SERVER_INFO="$SERVER_DIR/server.json"
REPLAY_DIR="$RUN_DIR${TT_INDEX:+/$TT_INDEX}"
LLM_DIR="$REPLAY_DIR/llm"
LOOP_DIR="${TT_LOOP_DIR:-/dev/shm/tasktrace}/loop_order"
INDEX="${TT_INDEX:-0}"
REPLAYS="${TT_REPLAYS:-1}"
CPUS="${TT_CPUS:-4}"
PACING="${TT_PACING:-unpaced}"
WORKDIR="${TT_WORKDIR:-/testbed}"
AGENT_TIMEOUT="${TT_AGENT_TIMEOUT:-2400}"
LLM_TIMEOUT="${TT_LLM_TIMEOUT:-1800}"
for var in REPLAYS CPUS AGENT_TIMEOUT LLM_TIMEOUT; do
    case "${!var}" in *[!0-9]* | "" | 0) die "TT_$var must be a positive integer (got '${!var}')" ;; esac
done
case "$INDEX" in *[!0-9]* | "") die "TT_INDEX must be 0 or more (got '$INDEX')" ;; esac
[[ $PACING == recorded || $PACING == unpaced ]] || die "TT_PACING must be recorded or unpaced (got '$PACING')"
if [[ $MODE == tasktrace-capture-replay && ${TT_TRAJECTORY_TIMINGS:-keep} == omit && $PACING != unpaced ]]; then
    die "a trajectory captured without timings can only replay unpaced (TT_PACING '$PACING')"
fi
TIMEOUT_ARGS=()
[[ -n ${TT_TIMEOUT_SEC:-} ]] && TIMEOUT_ARGS=(--timeout-sec "$TT_TIMEOUT_SEC")
cd "$WORKDIR" || die "the task's working directory $WORKDIR is missing; is this the task image?"

# The launcher's own Python environment can reach the steps; keep it away from the tools.
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH UV_PROJECT_ENVIRONMENT

# --- tools, trajectory, server -------------------------------------------------------------------------------
INSTALL_HINT="re-run llmb-install (Slurm) or llmb-k8s install (Kubernetes) for this recipe"
PYTHON="${TT_PYTHON:-/usr/bin/python3}"
"$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' 2> /dev/null \
    || die "$PYTHON is not a working Python >= 3.8 in this image; set TT_PYTHON"
RECIPE_PY="$TT_HOME/common/tasktrace_recipe.py"
[[ -f $RECIPE_PY ]] || die "missing $RECIPE_PY; $INSTALL_HINT"
ARCH="$(uname -m)"
TASKTRACE_BIN="$TT_HOME/bin/$ARCH/tasktrace"
[[ -x $TASKTRACE_BIN ]] || TASKTRACE_BIN="$TT_HOME/bin/tasktrace"
[[ -x $TASKTRACE_BIN ]] || die "tasktrace binary missing under $TT_HOME/bin; $INSTALL_HINT"
TRACE_VARS="$("$PYTHON" "$RECIPE_PY" resolve-trace --root "$TT_HOME/trajectories" --selector "${TT_SELECTOR:?TT_SELECTOR not set}")" || exit 1
eval "$TRACE_VARS"
[[ -s $TRACE ]] || die "no trajectory for '$TRACE_ID' at $TRACE; $INSTALL_HINT"
[[ $ARCH == "$IMAGE_ARCH" ]] || die "the task image is $IMAGE_ARCH but this node is $ARCH"
# What the capture writes, where the replay finds it; its hand-off (capture.env) carries only how the capture went.
CAPTURE_DIR="$CAPTURE_OUT/tasktrace-capture"
SCRUB_REPORT="$CAPTURE_OUT/secret_scan.json"
STAGED_DIR="$CAPTURE_OUT/trajectories/$TRACE_MODEL/$TRACE_HARNESS/$TRACE_DATASET/$TRACE_ID"
PROVENANCE="$STAGED_DIR/provenance.json"
STAGED_TRACE="$STAGED_DIR/trajectory.jsonl"
# The task image: as the launcher names it, else as trace.json does (<repository>:sha256:<digest>).
if [[ -n ${TT_IMAGE_REF:-} ]]; then
    TASK_IMAGE_REF="$TT_IMAGE_REF"
    IMAGE_SHA256="${TT_IMAGE_DIGEST:-${TT_IMAGE_REF##*@}}"
    IMAGE_SHA256="${IMAGE_SHA256#sha256:}"
else
    [[ $IMAGE_REF == *:sha256:* ]] || die "trace.json image.reference '$IMAGE_REF' does not pin a digest (<repository>:sha256:<digest>)"
    IMAGE_SHA256="${IMAGE_REF##*:sha256:}"
    TASK_IMAGE_REF="${IMAGE_REF%%:sha256:*}:latest@sha256:$IMAGE_SHA256"
fi

MODEL="${TT_SERVED_MODEL:-}"
API_BASE="${TT_API_BASE:-}"
AIPERF=""
AIPERF_TOOL=""
if [[ -n $SERVER_URL ]]; then
    API_BASE="$SERVER_URL/v1"
    SERVING_FILE="$TT_HOME/common/serving/${SERVING_CONFIG:-$TRACE_MODEL}.env"
    if [[ -f $SERVING_FILE ]]; then
        # shellcheck source=serving/nemotron-3-ultra-nvfp4.env
        source "$SERVING_FILE"
        MODEL="${MODEL:-$SERVING_SERVED_MODEL_NAME}"
    fi
    [[ -n $MODEL ]] || die "no served model: set TT_SERVED_MODEL, or ship the serving config $SERVING_FILE"
    AIPERF_VENV="${TT_AIPERF_VENV:-${LLMB_WORKLOAD:+$LLMB_WORKLOAD/aiperf-venv}}"
    AIPERF="$AIPERF_VENV/bin/aiperf"
    AIPERF_TOOL="$AIPERF_VENV/bin/tasktrace-aiperf"
    # The steps that send model calls: warmup and llm, which inline the capture and the replay run themselves.
    if [[ $STEP == warmup || $STEP == llm || $LAYOUT == inline ]]; then
        [[ -n $AIPERF_VENV && -x $AIPERF && -x $AIPERF_TOOL ]] \
            || die "AIPerf or tasktrace-aiperf missing under '$AIPERF_VENV'; set TT_AIPERF_VENV, or $INSTALL_HINT"
    fi
fi

HIDE_ARGS=()
HIDE_JOINED=""
# Our own tools are not the task's either: a command like `find /` would walk the venvs and uv's cache, on the
# cluster's shared filesystem. The steps run them from outside the namespaces the hiding applies in.
IFS=: read -r -a HIDE_CANDIDATES <<< "${TT_HIDE_PATHS:-}${LLMB_WORKLOAD:+:$LLMB_WORKLOAD}"
for path in ${HIDE_CANDIDATES[@]+"${HIDE_CANDIDATES[@]}"}; do
    if [[ -n $path && -d $path ]]; then
        HIDE_ARGS+=(--hide-path "$path")
        HIDE_JOINED="${HIDE_JOINED:+$HIDE_JOINED:}$path"
    fi
done

# --- CPUs ----------------------------------------------------------------------------------------------------
# The capture and each tool-side replay pin TT_CPUS of the CPUs this container may use; with an inline model-call
# side, it takes the rest, which the server shares. What each step had is recorded (cpu_regime.json): cores of
# its own, or shared through a CPU quota.
AFFINITY="$(taskset -cp $$ 2> /dev/null | awk -F': ' '{print $2}' || true)"
TOOL_CPUSET=""
REST_CPUSET=""
if [[ $STEP == capture || $STEP == replay ]]; then
    PIN_VARS="$(echo "$AFFINITY" | "$PYTHON" "$RECIPE_PY" pin --cpus "$CPUS" --index "$INDEX" --replays "$REPLAYS" \
        ${TT_CPUSET:+--fixed "$TT_CPUSET"})" || exit 1
    eval "$PIN_VARS"
fi
LLM_CPUSET=""
if ((LLM_INLINE)); then
    LLM_CPUSET="$REST_CPUSET"
    [[ -n $LLM_CPUSET || -z $TOOL_CPUSET ]] || die "no CPUs left for the model calls after the $CPUS the tool side pins"
fi
TOOL_PIN=()
LLM_PIN=()
if command -v taskset > /dev/null 2>&1; then
    [[ -z $TOOL_CPUSET ]] || TOOL_PIN=(taskset -c "$TOOL_CPUSET")
    [[ -z $LLM_CPUSET ]] || LLM_PIN=(taskset -c "$LLM_CPUSET")
fi

write_regime() { # <dir> <pinned cpuset>
    mkdir -p "$1"
    "$PYTHON" "$RECIPE_PY" cpu-regime --out "$1/cpu_regime.json" --pinned "$2" --affinity "$AFFINITY" --cpus "$CPUS" \
        ${TT_CONTAINER_CPU:+--container-cpu "$TT_CONTAINER_CPU"}
}

TASKTRACE_VERSION_FILE="${TASKTRACE_BIN%/tasktrace}/tasktrace.version"
PLACE=""
[[ $STEP == capture || $STEP == warmup ]] || PLACE=", replay $INDEX of $REPLAYS"
echo "[tasktrace] $STEP ($MODE, $LAYOUT) on $(hostname), $ARCH$PLACE"
echo "[tasktrace] tasktrace: $TASKTRACE_BIN ($(tr '\n' ' ' 2> /dev/null < "$TASKTRACE_VERSION_FILE" || echo 'no version file'))"
echo "[tasktrace] selection: $TT_SELECTOR -> $TRACE_MODEL / $TRACE_HARNESS / $TRACE_DATASET / $TRACE_ID"
echo "[tasktrace] image: $TASK_IMAGE_REF"
if [[ -n $SERVER_URL ]]; then
    echo "[tasktrace] server: $SERVER_URL serving '$MODEL'; model calls on CPUs ${LLM_CPUSET:-any}"
fi
echo "[tasktrace] tool side: ${TOOL_CPUSET:-no} CPUs pinned ($CPUS asked), pacing $PACING"
echo "[tasktrace] hidden from the task's commands: ${HIDE_JOINED:-none}"
echo "[tasktrace] output: $RUN_DIR"

# --- the server ----------------------------------------------------------------------------------------------
# server.json, once per run: the server as the launcher describes it (TT_SERVER_*) or the serving config does,
# what it reports, and what its wrapper recorded.
record_server() {
    [[ -s $SERVER_INFO ]] && return 0
    local version port described=()
    version="$("$PYTHON" -c 'import json, sys, urllib.request
print(json.load(urllib.request.urlopen(sys.argv[1] + "/version", timeout=30)).get("version", ""))' "$SERVER_URL" 2> /dev/null || true)"
    port="${SERVER_URL##*:}"
    case "$port" in *[!0-9]* | "") port="" ;; esac
    if [[ -z ${TT_SERVER_CONFIG:-} ]]; then
        [[ -n ${SERVING_NAME:-} ]] || die "nothing describes the server: set TT_SERVER_CONFIG and the other TT_SERVER_* variables, or ship the serving config $SERVING_FILE"
        described=(
            TT_SERVER_CONFIG="$SERVING_NAME"
            TT_SERVER_ENGINE="$SERVING_ENGINE"
            TT_SERVER_IMAGE_REF="$SERVING_IMAGE_REF"
            TT_SERVER_MODEL_REPO="$SERVING_MODEL_REPO"
            TT_SERVER_MODEL_REVISION="${SERVING_MODEL_REVISION:-}"
            TT_SERVER_TP="$SERVING_TP"
            TT_SERVER_MAX_MODEL_LEN="$SERVING_MAX_MODEL_LEN"
            TT_SERVER_GPU_MEM_UTIL="$SERVING_GPU_MEM_UTIL"
            TT_SERVER_EXTRA_ARGS="$(printf '%s\n' "${SERVING_EXTRA_ARGS[@]}")"
            TT_SERVER_ENV="$(printf '%s\n' "${SERVING_ENV[@]}")"
        )
    fi
    mkdir -p "$SERVER_DIR"
    (
        if [[ -n ${TT_SERVER_RECORD:-} ]]; then
            if [[ -s $TT_SERVER_RECORD ]]; then
                set -a
                # shellcheck disable=SC1090
                source "$TT_SERVER_RECORD"
                set +a
            else
                echo "[tasktrace] no server record at '$TT_SERVER_RECORD'; server.json leaves the cpuset and GPUs out" >&2
            fi
        fi
        env ${described[@]+"${described[@]}"} \
            TT_SERVER_VERSION="$version" \
            TT_SERVER_SERVED_MODEL="$MODEL" \
            TT_SERVER_API_BASE="$API_BASE" \
            TT_SERVER_PORT="$port" \
            TT_SERVER_NODE="${TT_SERVER_NODE:-${TT_NODE:-}}" \
            "$PYTHON" "$RECIPE_PY" server-info --out "$SERVER_INFO"
    )
    echo "[tasktrace] server: vLLM ${version:-unknown}; record: $SERVER_INFO"
}

# aiperf_profile <trace> <requests> <artifact dir> [aiperf args...]: AIPerf sends the trace's pre-built requests
# (tasktrace-aiperf trace) one at a time, counting tokens from the server's usage.
aiperf_profile() {
    local input=$1 requests=$2 artifacts=$3
    shift 3
    ${LLM_PIN[@]+"${LLM_PIN[@]}"} "$AIPERF" profile \
        --url "$SERVER_URL" \
        --model "$MODEL" \
        --endpoint-type completions \
        --streaming \
        --input-file "$input" \
        --custom-dataset-type mooncake_trace \
        --concurrency 1 \
        --request-count "$requests" \
        --use-server-token-count \
        --tokenizer builtin \
        --request-timeout-seconds "$LLM_TIMEOUT" \
        --ui simple \
        --artifact-dir "$artifacts" \
        "$@"
}

# --- warmup --------------------------------------------------------------------------------------------------
# AIPerf first waits for the server to list the model: srt-slurm starts the capture without waiting for a direct
# vLLM server's health.
warm_server() {
    local dir="$SERVER_DIR/warmup" wait_sec=3600 plan
    write_regime "$SERVER_DIR" "$LLM_CPUSET"
    echo "[tasktrace] warming the server up once $API_BASE/models lists '$MODEL'"
    plan="$("$AIPERF_TOOL" trace --trace "$TRACE" --out-dir "$dir" --model "$MODEL")" \
        || die "cannot turn $TRACE into AIPerf requests"
    if ! aiperf_profile "$dir/warmup.jsonl" "$(sed -n 's/^WARMUP=//p' <<< "$plan")" "$dir/run" \
        --wait-for-model-mode models --wait-for-model-timeout "$wait_sec" --wait-for-model-interval 10 \
        > "$dir/aiperf.log" 2>&1; then
        grep -q 'Timed out after' "$dir/aiperf.log" \
            && die "the server did not list '$MODEL' within $wait_sec seconds ($API_BASE)"
        # The server is up: record it for the failure's summary.
        record_server
        die "the warm-up requests failed; see $dir/aiperf.log and the server's log"
    fi
    record_server
}

# --- capture: the live agent run, then the hand-off to the replay ---------------------------------------------
capture_step() {
    local venv="${TT_CAPTURE_VENV:-${LLMB_WORKLOAD:+$LLMB_WORKLOAD/venv}}"
    local capture_bin="$venv/bin/tasktrace-capture" live_model api_key secret endpoint_model
    local started_at finished_at trace="" capture_args=() extra_args=() stage_env=()
    CAPTURE_EXIT=""
    STAGE_EXIT=1
    mkdir -p "$STAGED_DIR"
    # Whatever happens from here, the replay learns what the capture yielded, and does not wait for it.
    trap write_handoff EXIT
    write_regime "$CAPTURE_OUT" "$TOOL_CPUSET"
    [[ -n $venv && -x $capture_bin ]] || die "tasktrace-capture missing at '$capture_bin'; set TT_CAPTURE_VENV, or $INSTALL_HINT"

    if [[ -n $SERVER_URL ]]; then
        [[ $LAYOUT == pods ]] || warm_server
        live_model="${TT_LIVE_MODEL:-openai/$MODEL}"
        # The server runs without --api-key; the OpenAI client still wants one, and there is no secret to scrub.
        api_key=tasktrace-local-server
        secret=""
        stage_env=(
            TT_API_KEY_VAR=""
            TT_LLM_MODE=live-server
            TT_SERVER_INFO="$SERVER_INFO"
            TT_SERVER_CONFIG="${TT_SERVER_CONFIG:-${SERVING_NAME:-${SERVING_CONFIG:-$MODEL}}}"
        )
    else
        live_model="${TT_LIVE_MODEL:?TT_LIVE_MODEL not set (<provider>/<model id>)}"
        api_key="${TT_API_KEY:-}"
        secret="$api_key"
        [[ -n $API_BASE ]] || die "TT_API_BASE not set: the endpoint the live agent talks to"
        [[ -n $api_key ]] || die "TT_API_KEY is empty (on Kubernetes: the Secret the profile's api_key_secret names has no api_key)"
        stage_env=(TT_API_KEY_VAR=TT_API_KEY)
    fi
    [[ $live_model == */* ]] || die "TT_LIVE_MODEL must be <provider>/<model id> (got '$live_model')"
    [[ $API_BASE == */v1 ]] || echo "[tasktrace] WARNING: the API base does not end in /v1 ('$API_BASE')" >&2
    endpoint_model="${live_model#*/}"
    if [[ ${TT_SKIP_ENDPOINT_CHECK:-0} != 1 ]]; then
        echo "[tasktrace] endpoint check: POST $API_BASE/chat/completions model=$endpoint_model (1 token)"
        TT_API_KEY="$api_key" "$PYTHON" "$RECIPE_PY" endpoint-check --base "$API_BASE" --model "$endpoint_model" \
            || die "the endpoint did not answer a chat completion; TT_SKIP_ENDPOINT_CHECK=1 skips this check"
    fi

    # tasktrace-capture runs inside the task container: no nested container, the image is named and checked.
    # Home, caches and the agent's installs stay in this container's filesystem; only outputs go to $RUN_DIR.
    export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PATH="$venv/bin:$PATH"
    export TASKTRACE_CAPTURE_CURRENT_IMAGE_REF="$TASK_IMAGE_REF"
    export TASKTRACE_CAPTURE_CURRENT_WORKDIR="$WORKDIR" TASKTRACE_CAPTURE_CURRENT_HIDE_PATHS="$HIDE_JOINED"
    # UV_EXCLUDE_NEWER: the agent's dependencies as published before 2026-10-12. litellm 1.106.0 (2026-10-18)
    # imports `mcp` without depending on it, and mini-swe-agent then fails on its first model call.
    capture_args=(
        --runtime current
        --task "$TRACE_DATASET/$TRACE_ID"
        --agent "$AGENT"
        --model "$live_model"
        --n-concurrent 1
        -k 1
        --agent-timeout "$AGENT_TIMEOUT"
        --instrument-shell-commands
        --instrument-shell-perfetto-depth 1
        --output-dir "$CAPTURE_DIR"
        --agent-env UV_EXCLUDE_NEWER=2026-10-12T00:00:00Z
    )
    if [[ -n $SERVER_URL ]]; then capture_args+=(--api-base "$API_BASE" --allow-private-api); fi
    # Non-interactive Bash gets the image's .bashrc (SWE-bench activates its conda env there), and the trace
    # records it so the replay sets the same BASH_ENV.
    if [[ ${TT_SOURCE_IMAGE_BASHRC:-1} == 1 ]]; then capture_args+=(--source-image-bashrc); fi
    if [[ ${TT_TRAJECTORY_TIMINGS:-keep} == omit ]]; then capture_args+=(--trajectory-timings omit); fi
    if [[ -n ${TT_CAPTURE_ARGS:-} ]]; then
        read -r -a extra_args <<< "$TT_CAPTURE_ARGS"
        capture_args+=(${extra_args[@]+"${extra_args[@]}"})
    fi
    echo "[tasktrace] capture: ${TOOL_PIN[*]-} tasktrace-capture ${capture_args[*]} --agent-env OPENAI_API_BASE=$API_BASE --agent-env OPENAI_BASE_URL=$API_BASE --agent-env OPENAI_API_KEY"
    started_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    cd "$CAPTURE_OUT"
    set +e
    # A bare --agent-env NAME passes NAME from the environment, so the key is on no command line.
    OPENAI_API_KEY="$api_key" ${TOOL_PIN[@]+"${TOOL_PIN[@]}"} "$capture_bin" "${capture_args[@]}" \
        --agent-env "OPENAI_API_BASE=$API_BASE" \
        --agent-env "OPENAI_BASE_URL=$API_BASE" \
        --agent-env OPENAI_API_KEY
    CAPTURE_EXIT=$?
    set -e
    finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    cd "$WORKDIR"
    echo "[tasktrace] tasktrace-capture exit status: $CAPTURE_EXIT"

    if [[ -d $CAPTURE_DIR/runs ]]; then
        trace=$(find "$CAPTURE_DIR/runs" -type f -path '*/agent/tasktrace_capture_replay_trajectory.jsonl' -printf '%T@ %p\n' 2> /dev/null \
            | sort -n | tail -n 1 | cut -d' ' -f2-)
    fi
    [[ -n $trace ]] || echo "[tasktrace] ERROR: the capture produced no finalized trajectory under $CAPTURE_DIR/runs" >&2
    set +e
    env ${stage_env[@]+"${stage_env[@]}"} \
        TT_SELECTOR="$TT_SELECTOR" \
        TT_RUNTIME=current \
        TT_TRACE_MODEL="$TRACE_MODEL" \
        TT_TRACE_HARNESS="$TRACE_HARNESS" \
        TT_TRACE_DATASET="$TRACE_DATASET" \
        TT_TRACE_ID="$TRACE_ID" \
        TT_AGENT="$AGENT" \
        TT_LIVE_MODEL="$live_model" \
        TT_LIVE_MODEL_DEFAULT="${LIVE_MODEL_DEFAULT:-}" \
        TT_ENDPOINT_MODEL_ID="$endpoint_model" \
        TT_API_BASE="$API_BASE" \
        TT_AGENT_TIMEOUT="$AGENT_TIMEOUT" \
        TT_CAPTURE_EXIT="$CAPTURE_EXIT" \
        TT_CAPTURE_STARTED_AT="$started_at" \
        TT_CAPTURE_FINISHED_AT="$finished_at" \
        TT_CAPTURE_ARGS="${capture_args[*]}" \
        TT_CAPTURE_DIR="$CAPTURE_DIR" \
        TT_IMAGE_REF="${TT_IMAGE_REF:-$IMAGE_REF}" \
        TT_IMAGE_PATH="" \
        TT_IMAGE_SHA256="$IMAGE_SHA256" \
        TT_IMAGE_IDENTITY=oci-digest \
        TT_IMAGE_ARCH="$IMAGE_ARCH" \
        TT_VENV_VERSION_FILE="$venv.version" \
        TT_TASKTRACE_VERSION_FILE="$TASKTRACE_VERSION_FILE" \
        TT_NODE="${TT_NODE:-$(hostname)}" \
        TT_JOB_ID="${TT_JOB_ID:-${SLURM_JOB_ID:-}}" \
        TT_GPU_TYPE="${TT_GPU_TYPE:-${GPU_TYPE:-}}" \
        TT_CPUSET="$TOOL_CPUSET" \
        TT_CPUS="$CPUS" \
        "$PYTHON" "$RECIPE_PY" stage \
        --trace "$trace" \
        --staged-dir "$STAGED_DIR" \
        --provenance "$PROVENANCE"
    STAGE_EXIT=$?
    TT_SECRET="$secret" "$PYTHON" "$RECIPE_PY" secret-scan --root "$CAPTURE_OUT" --report "$SCRUB_REPORT"
    set -e
    # Inline, the hand-off carries a failed capture to the replay: srt-slurm would end the job on a failed service.
    [[ $LAYOUT == inline || $STAGE_EXIT -eq 0 ]]
}

# capture.env: how the capture went, for the replay, and the marker srt-slurm waits for (whole once it exists).
write_handoff() {
    printf 'CAPTURE_EXIT=%q\nSTAGE_EXIT=%q\n' "${CAPTURE_EXIT:-}" "$STAGE_EXIT" > "$CAPTURE_OUT/capture.env.tmp"
    mv -f "$CAPTURE_OUT/capture.env.tmp" "$CAPTURE_OUT/capture.env"
    echo "[tasktrace] capture hand-off: $CAPTURE_OUT/capture.env (stage exit $STAGE_EXIT)"
}

# --- the trajectory a replay or the model calls follow --------------------------------------------------------
# The shipped one, or the one the capture staged, when its hand-off says it did. One without recorded timings has no
# schedule to pace by: both sides follow the recorded agent loop's order instead.
load_trajectory() {
    STAGE_EXIT=0
    if [[ $MODE == tasktrace-capture-replay ]]; then
        [[ -s $CAPTURE_OUT/capture.env ]] || die "no $CAPTURE_OUT/capture.env; see the capture step's log"
        # shellcheck disable=SC1091
        source "$CAPTURE_OUT/capture.env"
        TRACE="$STAGED_TRACE"
        [[ $STAGE_EXIT -eq 0 ]] || return 0
        eval "$("$PYTHON" "$RECIPE_PY" trace-timed --trace "$TRACE")"
    fi
    [[ $TRACE_TIMED == 1 || $PACING == unpaced ]] \
        || die "$TRACE carries no recorded timings, so it can only replay unpaced (TT_PACING '$PACING')"
}

# --- replay: the tool side in place in this container, then the summary ---------------------------------------
replay_step() {
    local profile_dir="$REPLAY_DIR/profile" summary="$REPLAY_DIR/summary.json" status waited llm_pid=""
    local replay_exit="" llm_exit="" loop_args=() llm_args=() summarize=()
    # However this step ends, the model calls waiting on the tool side stop waiting.
    trap mark_tool_exit EXIT
    write_regime "$REPLAY_DIR" "$TOOL_CPUSET"
    load_trajectory
    # The capture warmed the server up before the live run; a replay on its own does it here.
    if ((LLM_INLINE)) && [[ $MODE == tasktrace-replay ]]; then warm_server; fi
    if [[ -n $SERVER_URL && $TRACE_TIMED == 0 ]]; then loop_args=(--loop-order --loop-sync-dir "$LOOP_DIR"); fi

    if [[ $STAGE_EXIT -eq 0 ]]; then
        mkdir -p "$profile_dir"
        # Inline, the node-local hand-off directory may still hold an earlier run's files. A pod's is new, and the
        # model-call container beside this one may already have marked its side ended there.
        if [[ $LAYOUT == inline ]]; then rm -rf -- "$LOOP_DIR"; fi
        if ((LLM_INLINE)); then
            llm_step &
            llm_pid=$!
        fi
        if [[ -n $SERVER_URL ]]; then wait_for_llm_ready "$llm_pid"; fi
        echo "[tasktrace] replay: $TRACE ($(sha256sum "$TRACE" | cut -c1-16)), pacing $PACING${loop_args[*]+, in the recorded loop order}"
        echo "[tasktrace] tool side: ${TOOL_PIN[*]-} tasktrace profile trace --runtime current --pacing $PACING ${loop_args[*]-}"
        # The model calls are timed from here when the trajectory has timings: tasktrace in current mode writes
        # its own start only when it finishes.
        if [[ -n $SERVER_URL ]]; then date +%s%N > "$REPLAY_DIR/replay_started"; fi
        set +e
        ${TOOL_PIN[@]+"${TOOL_PIN[@]}"} "$TASKTRACE_BIN" profile trace "$TRACE" \
            --runtime current \
            --current-container-exclusive \
            --workdir "$WORKDIR" \
            --allocated-cpus "$CPUS" \
            --pacing "$PACING" \
            ${loop_args[@]+"${loop_args[@]}"} \
            --strace-mode none \
            ${HIDE_ARGS[@]+"${HIDE_ARGS[@]}"} \
            ${TIMEOUT_ARGS[@]+"${TIMEOUT_ARGS[@]}"} \
            --output-dir "$profile_dir"
        replay_exit=$?
        set -e
        echo "[tasktrace] tasktrace exit status: $replay_exit"
        # tasktrace marks its side ended on a normal or an error exit; a killed one cannot, so mark it here. And
        # tell the model-call side the tool side is over, whether or not it got as far as starting its loop.
        if [[ ${#loop_args[@]} -gt 0 && -d $LOOP_DIR ]]; then : > "$LOOP_DIR/tool_end"; fi
        echo "$replay_exit" > "$REPLAY_DIR/tool.exit"
    else
        echo "[tasktrace] skipping the replay: the capture did not yield a replayable trajectory" >&2
    fi

    if [[ -n $SERVER_URL ]]; then
        if [[ -n $replay_exit ]]; then
            echo "[tasktrace] waiting for the model calls to finish ($LLM_DIR/llm.exit)"
            waited=0
            until [[ -s $LLM_DIR/llm.exit ]]; do
                if [[ -n $llm_pid ]] && ! kill -0 "$llm_pid" 2> /dev/null; then break; fi
                ((waited < LLM_TIMEOUT)) || break
                sleep 2
                waited=$((waited + 2))
            done
            llm_exit="$(cat "$LLM_DIR/llm.exit" 2> /dev/null || true)"
            echo "[tasktrace] model-call side exit status: ${llm_exit:-none}"
        fi
        if [[ -n $llm_pid ]]; then
            if kill -0 "$llm_pid" 2> /dev/null; then kill "$llm_pid" 2> /dev/null || true; fi
            wait "$llm_pid" 2> /dev/null || true
        fi
        llm_args=(
            --workload "${MODE//-/_}_gpu"
            --llm-report "$LLM_DIR/llm_replay_report.json"
            --llm-exit "$llm_exit"
            --server-info "$SERVER_INFO"
        )
    fi

    if [[ $MODE == tasktrace-capture-replay ]]; then
        summarize=(
            summarize-capture
            --provenance "$PROVENANCE"
            --profile-dir "$profile_dir"
            --scrub-report "$SCRUB_REPORT"
            --stage-exit "$STAGE_EXIT"
            --capture-dir "$CAPTURE_DIR"
            --replay-image-sha256 "$IMAGE_SHA256"
        )
    else
        summarize=(summarize-replay --out-dir "$profile_dir" --trace-id "$TRACE_ID")
    fi
    set +e
    "$PYTHON" "$RECIPE_PY" "${summarize[@]}" \
        --summary "$summary" \
        --pacing "$PACING" \
        --cpus "$CPUS" \
        --cpuset "$TOOL_CPUSET" \
        --replay-exit "$replay_exit" \
        ${llm_args[@]+"${llm_args[@]}"}
    status=$?
    set -e
    echo "[tasktrace] summary: $summary"
    # Inline, the job's log is where the outcome is read; Kubernetes prints it when it fetches the results.
    if [[ $LAYOUT == inline ]]; then "$PYTHON" "$RECIPE_PY" verdict --no-color "$REPLAY_DIR" || true; fi
    exit "$status"
}

# The tool side starts once AIPerf is up, which the model-call side marks with llm_ready as AIPerf hands it the
# first request, so AIPerf's start-up stays out of the replay's time; or once that side ended without getting there.
wait_for_llm_ready() { # [the inline llm step's pid]
    local started=$SECONDS
    echo "[tasktrace] waiting for AIPerf to come up ($LOOP_DIR/llm_ready)"
    until [[ -e $LOOP_DIR/llm_ready ]]; do
        if [[ -e $LOOP_DIR/llm_end || -s $LLM_DIR/llm.exit ]] || { [[ -n ${1:-} ]] && ! kill -0 "$1" 2> /dev/null; }; then
            echo "[tasktrace] the model-call side ended before AIPerf came up; replaying the tool side anyway" >&2
            return 0
        fi
        if ((SECONDS - started >= LLM_TIMEOUT)); then
            echo "[tasktrace] AIPerf did not come up within $LLM_TIMEOUT seconds; replaying the tool side anyway" >&2
            return 0
        fi
        sleep 0.2
    done
    echo "[tasktrace] AIPerf up after $((SECONDS - started))s"
}

# --- llm: the recorded model calls against the server, in step with the tool side ----------------------------
mark_tool_exit() {
    local status=$?
    [[ -s $REPLAY_DIR/tool.exit ]] || echo "$status" > "$REPLAY_DIR/tool.exit"
    if [[ -n $SERVER_URL ]] && mkdir -p "$LOOP_DIR" 2> /dev/null; then : > "$LOOP_DIR/tool_end"; fi
}

mark_llm_exit() {
    local status=$?
    [[ -s $LLM_DIR/llm.exit ]] || echo "$status" > "$LLM_DIR/llm.exit"
    if mkdir -p "$LOOP_DIR" 2> /dev/null; then : > "$LOOP_DIR/llm_end"; fi
}

llm_step() {
    local align_file="$REPLAY_DIR/replay_started" mode="$PACING" plan not_attempted="" aiperf_exit="" llm_exit
    # However this step ends, the replay waiting for its llm.exit learns it did, and the tool side stops waiting
    # for model calls.
    trap mark_llm_exit EXIT
    write_regime "$LLM_DIR" "$LLM_CPUSET"
    # Inline, this runs beside the replay step, which has loaded the trajectory.
    [[ $LAYOUT == inline ]] || load_trajectory
    if [[ $STAGE_EXIT -ne 0 ]]; then
        echo "[tasktrace] skipping the model calls: the capture did not yield a replayable trajectory" >&2
        exit 0
    fi
    if [[ $TRACE_TIMED == 0 ]]; then
        mode=loop-order
        echo "[tasktrace] model calls in the recorded loop order, handing off through $LOOP_DIR"
    else
        echo "[tasktrace] model calls timed from the tool replay's start ($align_file), pacing $PACING"
    fi
    plan="$("$AIPERF_TOOL" trace --trace "$TRACE" --out-dir "$LLM_DIR" --model "$MODEL" --mode "$mode")" \
        || die "cannot turn $TRACE into AIPerf requests"
    # AIPerf starts now; the tool side waits for it (llm_ready), and its transport for the tool side.
    mkdir -p "$LOOP_DIR"
    if [[ -e $REPLAY_DIR/tool.exit ]]; then not_attempted="the tool replay ended before it started"; fi
    echo "[tasktrace] model calls: AIPerf through tasktrace-loop-order, $API_BASE model $MODEL, log $LLM_DIR/aiperf.log"
    set +e
    if [[ -z $not_attempted ]]; then
        TASKTRACE_AIPERF_TURNS="$LLM_DIR/turns.json" TASKTRACE_LOOP_SYNC_DIR="$LOOP_DIR" TASKTRACE_ALIGN_FILE="$align_file" \
            TASKTRACE_AIPERF_GATE_LOG="$LLM_DIR/gate.log" \
            aiperf_profile "$LLM_DIR/trace.jsonl" "$(sed -n 's/^TURNS=//p' <<< "$plan")" "$LLM_DIR/run" \
            --transport tasktrace-loop-order > "$LLM_DIR/aiperf.log" 2>&1
        aiperf_exit=$?
        # whatever ended the model calls, the tool side must not wait for them any longer
        if [[ -d $LOOP_DIR ]]; then : > "$LOOP_DIR/llm_end"; fi
    fi
    "$AIPERF_TOOL" report --trace "$TRACE" --turns "$LLM_DIR/turns.json" \
        --export "$LLM_DIR/run/profile_export.jsonl" --gate-log "$LLM_DIR/gate.log" \
        --output "$LLM_DIR/llm_replay_report.json" \
        ${not_attempted:+--not-attempted "$not_attempted"} | sed 's/^/[tasktrace] /'
    llm_exit=${PIPESTATUS[0]}
    # every call accounted for, but AIPerf itself failed (its log says why): the model calls did not complete
    if [[ $llm_exit == 0 && -n $aiperf_exit && $aiperf_exit != 0 ]]; then llm_exit=$aiperf_exit; fi
    set -e
    echo "$llm_exit" > "$LLM_DIR/llm.exit.tmp"
    mv -f "$LLM_DIR/llm.exit.tmp" "$LLM_DIR/llm.exit"
    echo "[tasktrace] AIPerf exit status: ${aiperf_exit:-not run}; model-call side: $llm_exit"
    exit "$llm_exit"
}

case "$STEP" in
    warmup) warm_server ;;
    capture) capture_step ;;
    replay) replay_step ;;
    llm) llm_step ;;
esac
