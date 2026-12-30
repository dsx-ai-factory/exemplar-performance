#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -eo pipefail
recipe_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
required=(MODEL TOKENIZER CONC DURATION AGENTX_RANDOM_SEED AGENTX_WARMUP_REQUESTS_PER_LANE
    AGENTX_DATASET AGENTX_ARTIFACT_DIR HF_HOME HF_HUB_CACHE HF_DATASETS_CACHE
    SRT_FRONTEND_HOST SRT_FRONTEND_PORT AIPERF_USE_DYNAMO_CONV_AWARE_ROUTING
    AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID)
for name in "${required[@]}"; do
    if [[ -z ${!name} ]]; then
        printf 'ERROR: required input is missing: %s\n' "$name" >&2
        exit 1
    fi
done
for name in CONC DURATION SRT_FRONTEND_PORT; do
    if [[ ! ${!name} =~ ^[1-9][0-9]*$ ]]; then
        printf 'ERROR: %s must be a positive integer\n' "$name" >&2
        exit 1
    fi
done
[[ -d $TOKENIZER && -f "$HF_HOME/prepared.json" ]] || {
    echo 'ERROR: installed tokenizer or prepared dataset is missing; reinstall the workload' >&2
    exit 1
}
uv="$(dirname "$HF_HOME")/srt-slurm/bin/uv"
[[ -x $uv ]] || {
    echo 'ERROR: compute-architecture uv is missing; rerun setup.sh' >&2
    exit 1
}
runtime=$(mktemp -d "${TMPDIR:-/tmp}/llmb-agentx.XXXXXXXX")
trap 'rm -rf -- "$runtime" || true' EXIT
export UV_CACHE_DIR="$runtime/cache" UV_PYTHON_INSTALL_DIR="$runtime/python" UV_NO_CONFIG=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH VIRTUAL_ENV CONDA_PREFIX
"$uv" venv --python 3.11 "$runtime/venv"
"$uv" pip install --python "$runtime/venv/bin/python" 'agentx-harness==1.0.14' 'datasets==5.1.0'

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$runtime/venv/bin/python" - "$recipe_root/metadata.yaml" << 'PY'
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import yaml
from datasets import load_dataset

metadata = yaml.safe_load(Path(sys.argv[1]).read_text())
dataset = next(repo for repo in metadata["downloads"]["huggingface"]["repos"] if repo["repo_type"] == "dataset")
prepared = json.loads((Path(os.environ["HF_HOME"]) / "prepared.json").read_text())
if (
    prepared["repo_id"] != dataset["repo_id"]
    or prepared["revision"] != dataset["revision"]
    or prepared["datasets_version"] != version("datasets")
    or prepared["rows"] <= 0
):
    raise SystemExit("Incompatible dataset cache; reinstall the workload")
if len(load_dataset(dataset["repo_id"], split="train", streaming=False)) != prepared["rows"]:
    raise SystemExit("Incomplete dataset cache; reinstall the workload")
PY

mkdir -p "$AGENTX_ARTIFACT_DIR"
"$runtime/venv/bin/agentx" profile \
    --url "http://$SRT_FRONTEND_HOST:$SRT_FRONTEND_PORT" \
    --endpoint /v1/chat/completions \
    --model "$MODEL" --tokenizer "$TOKENIZER" --tokenizer-trust-remote-code \
    --concurrency "$CONC" --benchmark-duration "$DURATION" \
    --random-seed "$AGENTX_RANDOM_SEED" \
    --warmup-requests-per-lane "$AGENTX_WARMUP_REQUESTS_PER_LANE" \
    --public-dataset "$AGENTX_DATASET" \
    --output-artifact-dir "$AGENTX_ARTIFACT_DIR/aiperf_artifacts" \
    2>&1 | tee "$AGENTX_ARTIFACT_DIR/aiperf.log"

"$runtime/venv/bin/python" - "$AGENTX_ARTIFACT_DIR/aiperf_artifacts" << 'PY'
import json
import sys
from pathlib import Path

artifact_dir = Path(sys.argv[1])
summary_path = artifact_dir / "profile_export_aiperf.json"
csv_path = artifact_dir / "profile_export_aiperf.csv"
try:
    if not csv_path.is_file():
        raise ValueError(f"Missing AIPerf export: {csv_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError("expected a JSON object")
    metadata = summary.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("submission_valid") is not True:
        raise ValueError("AIPerf submission is not valid")
    counts = []
    for metric in ("request_count", "error_request_count"):
        stats = summary.get(metric, {})
        value = stats.get("avg", 0) if isinstance(stats, dict) else None
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if type(value) is not int or value < 0:
            raise ValueError(f"{metric}.avg must be a non-negative integer")
        counts.append(value)
    successful, failed = counts
    total = successful + failed
    if total == 0:
        raise ValueError("No completed requests")
    if 100 * failed >= 3 * total:
        raise ValueError(f"{failed} of {total} requests failed (at or above 3%)")
except (OSError, ValueError) as exc:
    raise SystemExit(f"ERROR: Invalid AIPerf results: {exc}")
print(f"{failed} of {total} requests failed")
print("SUCCESS")
PY
