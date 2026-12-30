#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

required=(SRT_FRONTEND_HOST SRT_FRONTEND_PORT SERVED_MODEL_NAME TOKENIZER CONC DURATION
    AGENTX_DATASET AGENTX_DATASET_REVISION AGENTX_RANDOM_SEED AGENTX_WARMUP_REQUESTS_PER_LANE
    AIPERF_MAX_CONTEXT_LENGTH AIPERF_FAILED_REQUEST_THRESHOLD AGENTIC_WARMUP_GRACE_PERIOD
    HF_HOME RESULT_DIR)
for name in "${required[@]}"; do
    if [[ -z ${!name:-} ]]; then
        printf 'Missing AgentX setting %s\n' "$name" >&2
        exit 1
    fi
done
if [[ ! -d $TOKENIZER || ! -r "$HF_HOME/prepared-revision" ]] \
    || [[ $(< "$HF_HOME/prepared-revision") != "$AGENTX_DATASET_REVISION" ]]; then
    printf 'The tokenizer or pinned trace cache is missing. Rerun LLMB workload setup.\n' >&2
    exit 1
fi

uv=/llmb-workload/srt-slurm/bin/uv
if [[ ! -x $uv ]]; then
    printf 'Missing executable %s. Check the workload installation and mount.\n' "$uv" >&2
    exit 1
fi
runtime=$(mktemp -d "${TMPDIR:-/tmp}/llmb-agentx.XXXXXXXX")
trap 'rm -rf "$runtime"' EXIT
export UV_CACHE_DIR="$runtime/cache" UV_PYTHON_INSTALL_DIR="$runtime/python" UV_NO_CONFIG=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_DATASETS_CACHE="$HF_HOME/datasets/$AGENTX_DATASET_REVISION"
export PYTHONNOUSERSITE=1
unset PYTHONPATH VIRTUAL_ENV CONDA_PREFIX
"$uv" venv --python 3.11 "$runtime/venv"
"$uv" pip install --python "$runtime/venv/bin/python" 'agentx-harness==1.0.14' 'datasets==5.1.0'

artifact_dir="$RESULT_DIR/conc_$CONC"
mkdir -p "$artifact_dir"
command=(
    "$runtime/venv/bin/agentx" profile
    --url "http://$SRT_FRONTEND_HOST:$SRT_FRONTEND_PORT"
    --endpoint /v1/chat/completions
    --model "$SERVED_MODEL_NAME" --tokenizer "$TOKENIZER" --tokenizer-trust-remote-code
    --concurrency "$CONC" --benchmark-duration "$DURATION"
    --random-seed "$AGENTX_RANDOM_SEED" --warmup-requests-per-lane "$AGENTX_WARMUP_REQUESTS_PER_LANE"
    --failed-request-threshold "$AIPERF_FAILED_REQUEST_THRESHOLD"
    --warmup-grace-period "$AGENTIC_WARMUP_GRACE_PERIOD"
    --max-context-length "$AIPERF_MAX_CONTEXT_LENGTH"
    --public-dataset "$AGENTX_DATASET" --output-artifact-dir "$artifact_dir/aiperf_artifacts"
)
printf '%q ' "${command[@]}" > "$artifact_dir/benchmark_command.txt"
printf '\n' >> "$artifact_dir/benchmark_command.txt"
"${command[@]}" 2>&1 | tee "$artifact_dir/benchmark.log"

"$runtime/venv/bin/python" - "$artifact_dir/aiperf_artifacts/profile_export_aiperf.json" \
    "$AIPERF_FAILED_REQUEST_THRESHOLD" << 'PY'
import json
import sys
from pathlib import Path

profile = json.loads(Path(sys.argv[1]).read_text())
metadata = profile.get("metadata")
if not isinstance(metadata, dict) or metadata.get("submission_valid") is not True:
    raise SystemExit("AgentX validation failed: submission is not valid")
requests = profile["request_count"]["avg"]
error_percent = profile.get("request_error_rate", {"avg": 0.0})["avg"]
if requests <= 0 or not 0 <= error_percent <= 100 * float(sys.argv[2]):
    raise SystemExit(f"AgentX validation failed: {requests:g} requests, {error_percent:g}% errors")
print(f"AgentX: {requests:g} successful requests, {error_percent:g}% errors")
PY
