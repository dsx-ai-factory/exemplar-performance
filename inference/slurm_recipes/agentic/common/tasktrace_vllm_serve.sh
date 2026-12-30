#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# `vllm` for the gpu recipes' server (srt-slurm: engine.vllm_serve_binary), run in the serving container
# with vllm's own arguments. It keeps the server off the CPUs the replay pins: the replay takes the first
# TT_CPUS (default 4) of the CPUs this step may use, the server every other one (at least 8).
#
# When TT_SERVER_RECORD names a file, it also writes there what only the serving container sees (the
# server's cpuset, its GPUs, the node) as shell assignments; common/tasktrace_steps.sh puts them in
# server.json.

set -eu -o pipefail

COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPUS="${TT_CPUS:-4}"
ALLOWED="$(taskset -cp $$ | awk -F': ' '{print $2}')"
# TOOL_CPUSET, the replay's, and REST_CPUSET, the server's
PIN_VARS="$(echo "$ALLOWED" | python3 "$COMMON_DIR/tasktrace_recipe.py" pin --cpus "$CPUS")"
eval "$PIN_VARS"
SERVER_CPUSET="$REST_CPUSET"
IFS=, read -r -a SERVER_CPUS <<< "$SERVER_CPUSET"
if ((${#SERVER_CPUS[@]} < 8)); then
    echo "[launch] ERROR: allocation exposes $((CPUS + ${#SERVER_CPUS[@]})) CPUs; after the $CPUS pinned for the replay, ${#SERVER_CPUS[@]} are left for the server, need at least 8. Lower TT_CPUS." >&2
    exit 1
fi
echo "[tasktrace] vLLM server cpuset: $SERVER_CPUSET (this step may use $ALLOWED; the replay pins the first $CPUS)" >&2

if [[ -n ${TT_SERVER_RECORD:-} ]]; then
    mapfile -t GPUS < <(nvidia-smi --query-gpu=name --format=csv,noheader 2> /dev/null | sed 's/^ *//; s/ *$//')
    mkdir -p "$(dirname "$TT_SERVER_RECORD")"
    {
        printf 'TT_SERVER_CPUSET=%q\n' "$SERVER_CPUSET"
        printf 'TT_SERVER_GPU_COUNT=%q\n' "${#GPUS[@]}"
        printf 'TT_SERVER_GPU_NAME=%q\n' "${GPUS[0]:-}"
        printf 'TT_SERVER_NODE=%q\n' "$(hostname)"
        printf 'TT_SERVER_STARTED_AT=%q\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    } > "$TT_SERVER_RECORD.tmp"
    mv -f "$TT_SERVER_RECORD.tmp" "$TT_SERVER_RECORD"
fi

exec taskset -c "$SERVER_CPUSET" vllm "$@"
