#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -eu -o pipefail

if ((BASH_VERSINFO[0] < 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] < 2))); then
    printf 'Requires Bash 4.2 or greater (running: %s).\n' "${BASH_VERSION:-not Bash}" >&2
    exit 1
fi

# LLMB_INSTALL, LLMB_WORKLOAD and GPU_TYPE are set by the llmb-install script.
LLMB_INSTALL=${LLMB_INSTALL:?Please set LLMB_INSTALL to the path of the installation directory for all workloads}
LAUNCH_SCRIPT="$LLMB_INSTALL/llmb_repo/microbenchmarks/nccl/launch.sh"

# Kubernetes part of launch.sh, placed after the #SBATCH directives of the generated Slurm script.
k8s_branch() {
    if [[ $LLMB_NCCL_NETWORK == spx ]]; then
        cat << 'EOF'
if [[ ${CLUSTER_TYPE:-slurm} == kubernetes ]]; then
    echo "The Spectrum-X NCCL profile requires Slurm." >&2
    exit 1
fi
EOF
        return
    fi
    cat << 'EOF'
# Kubernetes (nvcre): llmb-run runs launch.sh on the launch host with CLUSTER_TYPE=kubernetes. Each
# submission runs one test from config/testset.toml (NCCL_TEST) as one WorkloadRun: the nvcre MPI
# framework runs a single binary per job, and starting a second MPI program inside the same mpirun
# job fails during MPI_Init (UCX UD endpoint timeout). The NCCL settings of the GPU type's
# config/systems.toml entry apply as on Slurm; the MPI transport is set per platform by nvcre.
if [[ ${CLUSTER_TYPE:-slurm} == "kubernetes" ]]; then
    LLMB_REPO=${LLMB_REPO:?LLMB_REPO is set by llmb-run}
    JOB_TOTAL_GPUS=${JOB_TOTAL_GPUS:?JOB_TOTAL_GPUS is set by llmb-run}
    GPUS_PER_NODE=${GPUS_PER_NODE:?GPUS_PER_NODE is set by llmb-run}
    GPU_TYPE=${GPU_TYPE:?GPU_TYPE is set by llmb-run}
    IMAGE=${RUN_CONF_IMAGE:?RUN_CONF_IMAGE is set by llmb-run}
    TESTSET=${NCCL_TESTSET:-$LLMB_REPO/microbenchmarks/nccl/config/testset.toml}
    SYSTEMS=${NCCL_SYSTEMS:-$LLMB_REPO/microbenchmarks/nccl/config/systems.toml}

    if [[ -z ${NCCL_TEST:-} ]]; then
        echo "Set NCCL_TEST to one test from $TESTSET, e.g. llmb-run submit ... -e NCCL_TEST=all_reduce_legacy." >&2
        echo "Tests: $(grep -E '^name = ' "$TESTSET" | sed -E 's/name = "(.*)"/\1/' | paste -sd' ' -)" >&2
        exit 1
    fi

    if ((JOB_TOTAL_GPUS % GPUS_PER_NODE != 0)); then
        echo "NCCL on Kubernetes needs whole nodes: $JOB_TOTAL_GPUS GPUs is not a multiple of $GPUS_PER_NODE." >&2
        exit 1
    fi

    exec python3 "$LLMB_REPO/microbenchmarks/common/nvcre_submit.py" nccl \
        --image "$IMAGE" \
        --testset "$TESTSET" \
        --test "$NCCL_TEST" \
        --systems "$SYSTEMS" \
        --system "$GPU_TYPE" \
        --num-nodes $((JOB_TOTAL_GPUS / GPUS_PER_NODE)) \
        --gpus-per-node "$GPUS_PER_NODE"
fi
EOF
}

LLMB_NCCL_NETWORK=${LLMB_NCCL_NETWORK:-ib}
case "$LLMB_NCCL_NETWORK" in
    ib)
        SYSTEMS_TOML=config/systems.toml
        TESTSET_TOML=config/testset.toml
        ;;
    spx)
        SYSTEMS_TOML=config/systems-spx.toml
        TESTSET_TOML=config/testset-spx.toml
        ;;
    *)
        echo "Unsupported LLMB_NCCL_NETWORK: $LLMB_NCCL_NETWORK (expected ib or spx)" >&2
        exit 1
        ;;
esac

if [[ $LLMB_NCCL_NETWORK == spx ]] && { [[ ${CLUSTER_TYPE:-} == kubernetes ]] || ! command -v sbatch &> /dev/null; }; then
    echo "The Spectrum-X NCCL profile requires Slurm." >&2
    exit 1
fi

if ! command -v sbatch &> /dev/null; then
    echo "sbatch not found: writing a Kubernetes-only launch.sh."
    {
        echo '#!/bin/bash'
        echo
        k8s_branch
        echo
        echo 'echo "launch.sh was generated without sbatch; rerun setup_nccl_launcher.sh on a Slurm cluster." >&2'
        echo 'exit 1'
    } > "$LAUNCH_SCRIPT"
    chmod +x "$LAUNCH_SCRIPT"
    exit 0
fi

export WORKLOAD_TYPE=microbenchmark
export MODEL_NAME=nccl
export FW_VERSION=26.10.01

LLMB_WORKLOAD=${LLMB_WORKLOAD:?Please set LLMB_WORKLOAD to the path of the workload directory}
GPU_TYPE=${GPU_TYPE:?GPU_TYPE is a required variable.}
GPU_TYPE=${GPU_TYPE,,}

# Default FW_VERSION from metadata container tag unless explicitly overridden.
FW_VERSION=${FW_VERSION:-}
METADATA_FILE="$LLMB_INSTALL/llmb_repo/microbenchmarks/nccl/metadata.yaml"
if [ -z "$FW_VERSION" ] && [ -f "$METADATA_FILE" ]; then
    FW_VERSION=$(grep -Eo "nvcr\\.io[#/][^/[:space:]]+/nemo:[^'\"[:space:]]+" "$METADATA_FILE" | head -n1 | sed -E 's#.*:##' || true)
fi
if [ -z "$FW_VERSION" ]; then
    echo "Unable to determine FW_VERSION for NCCL launch generation. Set FW_VERSION or update $METADATA_FILE." >&2
    exit 1
fi
export FW_VERSION

# Repo downloaded by installer.
export NVCOMM_DIR=$LLMB_WORKLOAD/Nvidia-Comms-Perf-Suite

cp -r config "$NVCOMM_DIR/"
# Populate the user TOML template with the resolved framework image version.
sed -i -e "s|__FW_VERSION__|$FW_VERSION|g" "$NVCOMM_DIR/config/nemofw.user.toml"

pushd "$NVCOMM_DIR"

# Require uv in PATH (do not perform unpinned runtime installs here)
if ! command -v uv &> /dev/null; then
    echo "uv not found in PATH. Run install.sh first before setup_nccl_launcher.sh." >&2
    exit 1
fi

uv build
uv pip install dist/nvcomms_perf*.whl

nvcomms-perf generate-job-script --run-type=container --system $GPU_TYPE \
    --systems-toml "$SYSTEMS_TOML" \
    --user-toml config/nemofw.user.toml \
    --testset-toml "$TESTSET_TOML" > "$LAUNCH_SCRIPT.slurm"

if [[ $LLMB_NCCL_NETWORK == spx ]]; then
    python3 - "$LAUNCH_SCRIPT.slurm" << 'LLMB_SPX_PATCH'
import sys
from pathlib import Path

launcher = Path(sys.argv[1])
source = launcher.read_text()
marker = "function validate_running_environment() {\n"
validation = 'bash -c "validate_running_environment &&'
if source.count(marker) != 1 or source.count(validation) != 1:
    raise ValueError("Cannot locate the pinned generator runtime validator.")
hook = r'''    if [[ ${SYS_INFO_NETWORK:-} == Spectrum-X ]]; then
        if ! command -v python3 > /dev/null; then
            echo "SPX dependency check: python3 is required in the benchmark container." >&2
            return 1
        fi
        python3 - "${NCCL_NET_PLUGIN:-spcx}" << 'LLMB_SPX_DEPENDENCIES' || return 1
import ctypes
import glob
import os
import socket
import sys

errors = []
name = sys.argv[1]
libraries = [name]
if "/" not in name and ".so" not in name:
    libraries.append(f"libnccl-net-{name}.so")
for library in libraries:
    try:
        plugin = ctypes.CDLL(library, mode=os.RTLD_NOW | os.RTLD_LOCAL)
        break
    except OSError as error:
        detail = str(error)
else:
    errors.append(f"Cannot load SPX NET plugin {name}: {detail}")

for device in glob.glob("/dev/infiniband/uverbs*"):
    try:
        descriptor = os.open(device, os.O_RDWR)
    except OSError:
        continue
    os.close(descriptor)
    break
else:
    errors.append("No accessible RDMA userspace device; check container device exposure and permissions.")

if errors:
    for error in errors:
        print(f"SPX dependency check [{socket.gethostname()}]: {error}", file=sys.stderr)
    sys.exit(1)
LLMB_SPX_DEPENDENCIES
    fi
'''
source = source.replace(marker, marker + hook, 1)
plugin = 'env NCCL_NET_PLUGIN="${NCCL_NET_PLUGIN:-spcx}" '
launcher.write_text(source.replace(validation, plugin + validation, 1))
LLMB_SPX_PATCH
fi

# shellcheck disable=SC2016
sed -i -e 's|NVCOMMS_PERF_TOOLS_WORKSPACE:-.|NVCOMMS_PERF_TOOLS_WORKSPACE:-$LLMB_EXPERIMENT_DIR|g' "$LAUNCH_SCRIPT.slurm"

# sbatch reads #SBATCH directives only up to the first command, so the Kubernetes branch goes after them.
header_lines=$(awk '!/^(#!|#SBATCH|[[:space:]]*$)/ { print NR - 1; exit }' "$LAUNCH_SCRIPT.slurm")
{
    head -n "$header_lines" "$LAUNCH_SCRIPT.slurm"
    k8s_branch
    echo
    tail -n +"$((header_lines + 1))" "$LAUNCH_SCRIPT.slurm"
} > "$LAUNCH_SCRIPT"
chmod +x "$LAUNCH_SCRIPT"
rm "$LAUNCH_SCRIPT.slurm"

popd
