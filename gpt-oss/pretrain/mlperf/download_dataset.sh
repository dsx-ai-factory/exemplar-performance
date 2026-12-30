#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Download the MLPerf llama-3.1-8b preprocessed C4 mmap files and tokenizer
# (same sources as optimized gpt_oss_20b / llama31_8b) and arrange them for
# MLPERF_DATA=c4 runs.
#
# Default output: $LLMB_INSTALL/datasets/c4
# Shared by the GPT-OSS 20B and Llama 3.1 8B MLPerf recipes.

set -eu -o pipefail

SKIP_DATASET_DOWNLOAD=${SKIP_DATASET_DOWNLOAD:-false}
if [[ $SKIP_DATASET_DOWNLOAD == true ]]; then
    echo "Skipping C4 dataset download"
    exit 0
fi

: "${LLMB_INSTALL:?Required variable LLMB_INSTALL}"

C4_ROOT=${C4_ROOT:-$LLMB_INSTALL/datasets/c4}
C4_ROOT=${C4_ROOT%/}
STAGING=${C4_STAGING_DIR:-$C4_ROOT.staging}
R2_DOWNLOADER_URL=${R2_DOWNLOADER_URL:-https://raw.githubusercontent.com/mlcommons/r2-downloader/refs/heads/main/mlc-r2-downloader.sh}
C4_DATASET_URI=${C4_DATASET_URI:-https://training.mlcommons-storage.org/metadata/llama-3-1-8b-preprocessed-c4-dataset.uri}
C4_TOKENIZER_URI=${C4_TOKENIZER_URI:-https://training.mlcommons-storage.org/metadata/llama-3-1-8b-tokenizer.uri}
C4_DOWNLOAD_JOBS=${C4_DOWNLOAD_JOBS:-4}

# C4_ROOT and STAGING are both deleted/replaced below, so they must be distinct
# and neither may contain the other. The default sibling "$C4_ROOT.staging" is
# valid. Resolve paths (without requiring them to exist) before comparing.
if ! command -v realpath > /dev/null 2>&1; then
    echo "ERROR: 'realpath' is required to validate C4 paths." >&2
    exit 1
fi
c4_root_resolved=$(realpath -m -- "$C4_ROOT")
staging_resolved=$(realpath -m -- "$STAGING")
if [[ $c4_root_resolved == "$staging_resolved" ||
    $staging_resolved == "$c4_root_resolved"/* ||
    $c4_root_resolved == "$staging_resolved"/* ]]; then
    echo "ERROR: C4_ROOT ($c4_root_resolved) and C4_STAGING_DIR ($staging_resolved) must be" >&2
    echo "different directories and must not be nested inside each other." >&2
    exit 1
fi

c4_is_ready() {
    local root=$1
    [[ -f $root/c4-train.en_6_text_document.bin &&
        -f $root/c4-train.en_6_text_document.idx &&
        -f $root/c4-validation-91205-samples.en_text_document.bin &&
        -f $root/c4-validation-91205-samples.en_text_document.idx &&
        -d $root/tokenizer &&
        (-f $root/tokenizer/tokenizer.json || -f $root/tokenizer/tokenizer_config.json) ]]
}

if c4_is_ready "$C4_ROOT" && [[ ${FORCE_DATASET_DOWNLOAD:-false} != true ]]; then
    echo "C4 mmap files already exist in $C4_ROOT"
    exit 0
fi

if [[ -e $C4_ROOT ]] && ! c4_is_ready "$C4_ROOT" && [[ ${FORCE_DATASET_DOWNLOAD:-false} != true ]]; then
    echo "Incomplete C4 directory at $C4_ROOT." >&2
    echo "Re-run with FORCE_DATASET_DOWNLOAD=true, or set C4_ROOT to another path." >&2
    exit 1
fi

if [[ -z ${SLURM_JOB_ID:-} ]]; then
    ACCOUNT="${SLURM_ACCOUNT:-${SBATCH_ACCOUNT:-}}"
    PARTITION="${SLURM_PARTITION:-${SBATCH_PARTITION:-}}"
    LOG_DIR=$(dirname "$C4_ROOT")
    mkdir -p "$LOG_DIR"
    SBATCH_ARGS=(--time="${TIME_LIMIT:-04:00:00}" --parsable --export=ALL
        --output="$LOG_DIR/c4-download-%j.out")
    if [[ -n $PARTITION ]]; then
        SBATCH_ARGS+=(--partition="$PARTITION")
    fi
    if [[ -n $ACCOUNT ]]; then
        SBATCH_ARGS+=(--account="$ACCOUNT")
    fi
    job_id=$(sbatch "${SBATCH_ARGS[@]}" "$(cd "$(dirname "$0")" && pwd)/$(basename "$0")")
    echo "Submitted C4 dataset download as Slurm job $job_id"
    echo "Log: $LOG_DIR/c4-download-${job_id}.out"
    exit 0
fi

for cmd in curl wget mktemp md5sum flock; do
    if ! command -v "$cmd" > /dev/null 2>&1; then
        echo "ERROR: '$cmd' is required to download C4." >&2
        exit 1
    fi
done

# GPT-OSS and Llama 3.1 8B recipes both submit this script and default to
# the same staging/output paths, so concurrent jobs would delete each other's files.
# The lock is released automatically when this job exits.
LOCK_FILE="$(dirname "$C4_ROOT")/.$(basename "$C4_ROOT").download.lock"
mkdir -p "$(dirname "$C4_ROOT")"
exec 9> "$LOCK_FILE"
if ! flock -n 9; then
    echo "Another C4 download is in progress for $C4_ROOT; waiting for it to finish..."
    flock 9
fi

# The previous dataset is kept at "$C4_ROOT.previous" while it is being replaced.
# If an earlier job was interrupted between moving it aside and publishing the
# new dataset, restore it before doing anything else.
C4_BACKUP="$C4_ROOT.previous"
if [[ ! -e $C4_ROOT && -e $C4_BACKUP ]]; then
    echo "Restoring previous C4 dataset from interrupted replacement: $C4_BACKUP"
    mv "$C4_BACKUP" "$C4_ROOT"
fi

if c4_is_ready "$C4_ROOT" && [[ ${FORCE_DATASET_DOWNLOAD:-false} != true ]]; then
    echo "C4 mmap files already exist in $C4_ROOT (downloaded by another job)"
    exit 0
fi

# Only the scratch staging directory is cleared here; the existing C4_ROOT is
# left untouched until the replacement is fully downloaded and validated.
if [[ ${FORCE_DATASET_DOWNLOAD:-false} == true ]]; then
    rm -rf "$STAGING"
fi

mkdir -p "$STAGING"
DOWNLOADER=$STAGING/mlc-r2-downloader.sh
echo "Fetching MLCommons r2-downloader..."
curl -fsSL "$R2_DOWNLOADER_URL" -o "$DOWNLOADER"

echo "Downloading llama-3.1-8b preprocessed C4 to $STAGING (this needs ~100GB)..."
bash "$DOWNLOADER" -d "$STAGING/llama3_1_8b_preprocessed_c4_dataset" -j "$C4_DOWNLOAD_JOBS" "$C4_DATASET_URI"
echo "Downloading llama-3.1-8b tokenizer..."
bash "$DOWNLOADER" -d "$STAGING/llama3_1_8b_tokenizer" -j "$C4_DOWNLOAD_JOBS" "$C4_TOKENIZER_URI"

# Match optimized gpt_oss_20b / llama31_8b data_scripts/cleanup.sh: drop extra
# tokenizer weights and rename into the /preproc_data (DATADIR/8b) layout.
pushd "$STAGING/llama3_1_8b_tokenizer" > /dev/null
rm -f config.json generation_config.json llama-3-1-8b-tokenizer.md5 model*.safetensors*
rm -rf original
popd > /dev/null

# Assemble and validate the replacement entirely inside STAGING. On failure the
# staging directory is kept and the existing C4_ROOT is not modified.
STAGED_DATASET="$STAGING/llama3_1_8b_preprocessed_c4_dataset"
rm -rf "$STAGED_DATASET/tokenizer"
mv "$STAGING/llama3_1_8b_tokenizer" "$STAGED_DATASET/tokenizer"
if ! c4_is_ready "$STAGED_DATASET"; then
    echo "ERROR: downloaded C4 data in $STAGED_DATASET is incomplete; existing $C4_ROOT left unchanged." >&2
    exit 1
fi

# Publish: move the old dataset aside, move the new one into place, and only then
# delete the old one. If publishing fails, restore the old dataset.
mkdir -p "$(dirname "$C4_ROOT")"
if [[ -e $C4_ROOT ]]; then
    rm -rf "$C4_BACKUP"
    mv "$C4_ROOT" "$C4_BACKUP"
fi
if ! mv "$STAGED_DATASET" "$C4_ROOT"; then
    echo "ERROR: failed to publish C4 dataset to $C4_ROOT; restoring previous dataset." >&2
    rm -rf "$C4_ROOT"
    if [[ -e $C4_BACKUP ]]; then
        mv "$C4_BACKUP" "$C4_ROOT"
    fi
    exit 1
fi
rm -rf "$C4_BACKUP" "$STAGING"

if ! c4_is_ready "$C4_ROOT"; then
    echo "ERROR: expected C4 mmap files and tokenizer under $C4_ROOT" >&2
    exit 1
fi

echo "C4 dataset is ready at $C4_ROOT"
echo "Submit with MLPERF_DATA=c4 (C4_ROOT defaults to $LLMB_INSTALL/datasets/c4)."
