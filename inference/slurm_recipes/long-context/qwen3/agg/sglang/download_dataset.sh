#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Setup task 5/5 (job_type:local).
#
# llmb-install downloads the agentic_coding dataset at the revision
# metadata.yaml pins into $LLMB_WORKLOAD/dataset. This unpacks its zip into
#   $LLMB_WORKLOAD/dataset/agentic_coding
# which config_template.yaml mounts to /dataset inside the sglang container at
# run time (AIPerf reads it via --input-file /dataset).
#
# job_type:local — no SLURM resources needed; this is just an unzip on the
# login node.

set -eu -o pipefail

export LLMB_WORKLOAD=${LLMB_WORKLOAD:?LLMB_WORKLOAD not set (framework should provide).}

# First copy other required files to the workload dir
cp -f config_template.yaml report.sh extract_metrics.sh $LLMB_WORKLOAD/.

DATASET_ROOT="$LLMB_WORKLOAD/dataset"
DATASET_DIR="$DATASET_ROOT/agentic_coding"

# The repo ships a zip; unpack it into $DATASET_ROOT, producing agentic_coding/.
ZIP="$DATASET_ROOT/agentic_coding.zip"
command -v unzip > /dev/null 2>&1 || {
    echo "[download_dataset] ERROR: 'unzip' not found on PATH; cannot unpack $ZIP." >&2
    exit 1
}
echo "[download_dataset] unzip $ZIP"
# Unpacked afresh, so the folder holds only the pinned zip's files.
rm -rf "$DATASET_DIR"
unzip -o -q "$ZIP" -d "$DATASET_ROOT"

if ! [[ -d $DATASET_DIR ]] || [[ -z "$(ls -A "$DATASET_DIR" 2> /dev/null)" ]]; then
    echo "[download_dataset] ERROR: expected dataset at $DATASET_DIR after unzip, but it is missing or empty." >&2
    echo "[download_dataset]        Inspect $ZIP." >&2
    exit 1
fi

echo "[download_dataset] done. dataset ready at $DATASET_DIR"
