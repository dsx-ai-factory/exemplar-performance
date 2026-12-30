#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

#SBATCH --job-name="llmb_collector:microbenchmark"
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:15:00

if ((BASH_VERSINFO[0] < 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] < 2))); then
    printf 'Requires Bash 4.2 or greater (running: %s).\n' "${BASH_VERSION:-not Bash}" >&2
    exit 1
fi

set -euo pipefail

export WORKLOAD_TYPE=microbenchmark
export WORKLOAD=llmb_collector

# Kubernetes (nvcre): on the launch host, submit this script and the collector source snapshot
# as a one-node WorkloadRun. Inside that pod (LLMB_NVCRE_POD=1) the snapshot is unpacked into a
# pod-local LLMB_REPO and uvx is installed with pip; the rest of the script runs unchanged.
# The metadata lists no image (Slurm runs on the host), so the pod uses LLMB_COLLECTOR_IMAGE, which
# only needs python3 and pip.
CLUSTER_TYPE=${CLUSTER_TYPE:-slurm}
if [[ $CLUSTER_TYPE == "kubernetes" && -z ${LLMB_NVCRE_POD:-} ]]; then
    LLMB_REPO=${LLMB_REPO:?LLMB_REPO is set by llmb-run}
    exec python3 "$LLMB_REPO/microbenchmarks/common/nvcre_submit.py" exec \
        --name-prefix llmb-collector --image "${LLMB_COLLECTOR_IMAGE:-nvcr.io/nvidia/nemo:26.08.01}" \
        --gpus-per-node "${GPUS_PER_NODE:?}" --script "${BASH_SOURCE[0]}" \
        --config-tar "source_snapshot=$LLMB_REPO/microbenchmarks/llmb_collector/source_snapshot"
fi
if [[ -n ${LLMB_NVCRE_POD:-} ]]; then
    export LLMB_INSTALL=/tmp/llmb
    export LLMB_REPO=/tmp/llmb/llmb_repo
    mkdir -p "$LLMB_REPO/microbenchmarks/llmb_collector"
    base64 -d /config/source_snapshot | tar xz -C "$LLMB_REPO/microbenchmarks/llmb_collector"
    python3 -m pip install --quiet uv
    LLMB_BIN=$(dirname "$(command -v uvx)")
    export LLMB_BIN
fi

export LLMB_INSTALL=${LLMB_INSTALL:?Please set LLMB_INSTALL to the LLMB installation directory}
export LLMB_REPO=${LLMB_REPO:-$LLMB_INSTALL/llmb_repo}
export LLMB_EXPERIMENT_DIR=${LLMB_EXPERIMENT_DIR:?LLMB_EXPERIMENT_DIR must be set by llmb-run}

# llmb-install stages uv/uvx for both the login-node and selected compute-node
# architectures. Resolve it here, after Slurm has placed us on the compute node.
ARCH=$(uname -m)
LLMB_BIN=${LLMB_BIN:-$LLMB_INSTALL/bin/$ARCH}
UVX=$LLMB_BIN/uvx

if [[ ! -x $UVX ]]; then
    echo "llmb-collector: uvx is missing for compute-node architecture '$ARCH': $UVX" >&2
    echo "Re-run llmb-install with the correct compute-node architecture." >&2
    exit 1
fi

# uvx stores its ephemeral environment and downloaded packages in UV_CACHE_DIR; keep it out of $HOME.
export UV_CACHE_DIR=${UV_CACHE_DIR:-$LLMB_INSTALL/.cache/uv}
mkdir -p "$UV_CACHE_DIR" "$LLMB_EXPERIMENT_DIR"

SNAPSHOT_ROOT=$LLMB_REPO/microbenchmarks/llmb_collector/source_snapshot
COLLECTOR_SOURCE=$SNAPSHOT_ROOT/llmb_collector
CAPABILITIES_SOURCE=$SNAPSHOT_ROOT/llmb_capabilities
for source_dir in "$COLLECTOR_SOURCE" "$CAPABILITIES_SOURCE"; do
    if [[ ! -f $source_dir/pyproject.toml ]]; then
        echo "llmb-collector: source snapshot is missing: $source_dir" >&2
        exit 1
    fi
done

OUTPUT=$LLMB_EXPERIMENT_DIR/llmb-collector.json

echo "Running llmb-collector source snapshot on $(hostname) ($ARCH)"
echo "Collector source: $COLLECTOR_SOURCE"
echo "Capabilities source: $CAPABILITIES_SOURCE"
echo "uv cache: $UV_CACHE_DIR"

"$UVX" --from "$COLLECTOR_SOURCE" --with "$CAPABILITIES_SOURCE" llmb-collector collect \
    --host \
    --network \
    --env \
    --no-compact \
    --output "$OUTPUT"

echo "llmb-collector report: $OUTPUT"
# The pod's filesystem is discarded after the run; llmb-run keeps the pod log.
if [[ -n ${LLMB_NVCRE_POD:-} ]]; then
    cat "$OUTPUT"
fi
