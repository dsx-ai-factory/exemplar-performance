#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Download packed SCROLLS GovReport from the public Hugging Face snapshot
# regisss/scrolls_gov_report_preprocessed_mlperf_2 and convert it to
# train.npy / validation.npy for MLPERF_DATA=gov_report runs.
#
# Default output: $LLMB_WORKLOAD/datasets/gov_report

set -eu -o pipefail

export WORKLOAD_TYPE=finetune
export MODEL_NAME=llama2
export FW_VERSION=26.10.01

SKIP_DATASET_DOWNLOAD=${SKIP_DATASET_DOWNLOAD:-false}
if [[ $SKIP_DATASET_DOWNLOAD == true ]]; then
    echo "Skipping GovReport dataset download"
    exit 0
fi

: "${LLMB_INSTALL:?Required variable LLMB_INSTALL}"
export LLMB_WORKLOAD=${LLMB_WORKLOAD:-$LLMB_INSTALL/workloads/finetune_llama2_mlperf}
export OPENBLAS_NUM_THREADS=1

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GOV_REPORT_DIR=${GOV_REPORT_DIR:-$LLMB_WORKLOAD/datasets/gov_report}
DOWNLOAD_PY=${DOWNLOAD_PY:-$SCRIPT_DIR/download_gov_report.py}
export IMAGE="${IMAGE:-${LLMB_INSTALL}/images/nvidia+nemo+$FW_VERSION.sqsh}"
export HF_HOME=${HF_HOME:-$LLMB_INSTALL/.cache/huggingface}
TIME_LIMIT=${TIME_LIMIT:-"00:15:00"}

if [[ ! -f $DOWNLOAD_PY ]]; then
    echo "ERROR: GovReport helper not found at $DOWNLOAD_PY." >&2
    exit 1
fi

if [[ -f $GOV_REPORT_DIR/train.npy && -f $GOV_REPORT_DIR/validation.npy && ${FORCE_DATASET_DOWNLOAD:-false} != true ]]; then
    echo "GovReport packed files already exist in $GOV_REPORT_DIR"
    exit 0
fi

mkdir -p "$GOV_REPORT_DIR" "$HF_HOME"

DOWNLOAD_ARGS=(--data_dir "$GOV_REPORT_DIR")
if [[ ${FORCE_DATASET_DOWNLOAD:-false} == true ]]; then
    DOWNLOAD_ARGS+=(--force)
fi

if command -v srun > /dev/null 2>&1; then
    srun \
        --time="$TIME_LIMIT" \
        --container-image="$IMAGE" \
        --container-mounts="$LLMB_WORKLOAD:$LLMB_WORKLOAD,$HF_HOME:$HF_HOME,$SCRIPT_DIR:$SCRIPT_DIR,$GOV_REPORT_DIR:$GOV_REPORT_DIR" \
        --container-writable \
        --no-container-mount-home \
        python3 "$DOWNLOAD_PY" "${DOWNLOAD_ARGS[@]}"
else
    python3 "$DOWNLOAD_PY" "${DOWNLOAD_ARGS[@]}"
fi

if [[ ! -f $GOV_REPORT_DIR/train.npy || ! -f $GOV_REPORT_DIR/validation.npy ]]; then
    echo "ERROR: expected packed files at $GOV_REPORT_DIR/train.npy and validation.npy" >&2
    exit 1
fi

echo "GovReport dataset is ready at $GOV_REPORT_DIR"
