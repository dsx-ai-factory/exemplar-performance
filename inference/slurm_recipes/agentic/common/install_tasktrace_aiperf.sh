#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Install AIPerf with TaskTrace's tasktrace-loop-order transport (inference/tools/tasktrace-aiperf) into a
# Python virtual environment under $LLMB_WORKLOAD/aiperf-venv/, built on a node with the compute nodes' CPU
# architecture. The gpu recipes' client runs AIPerf from it, inside the task container, to send the replay's
# LLM calls; the recipes mount the venv and its uv-managed CPython (under $LLMB_WORKLOAD/uv) at the paths they
# were built at.
#
# Listed as a setup task by the gpu recipes (`cmd: '../../common/install_tasktrace_aiperf.sh'`, job_type: srun,
# requires_gpus: false). Built from the in-tree source and its uv.lock, which pins AIPerf; nothing is cloned.
# As install_tasktrace_capture.sh, by the same tt_install_venv: built right here when this node has the compute
# nodes' CPU architecture ($LLMB_NODE_ARCHITECTURE), otherwise on a compute node via srun, and cached by (source
# id, architecture, requested Python, uv version), so re-running llmb-install is a no-op unless one of those
# changed.
#
# Framework contract (llmb-install, job_type: srun, requires_gpus: false):
#   $LLMB_WORKLOAD           workload install dir
#   $LLMB_NODE_ARCHITECTURE  compute nodes' CPU architecture from the cluster config
#   $SLURM_ACCOUNT           account for the fallback build allocation
#   $SLURM_PARTITION         CPU partition for the fallback build allocation
#
# Egress needed on the first install, from whichever node builds: astral.sh and releases.astral.sh (uv
# installer), github.com (uv-managed CPython), pypi.org.
#
# Overrides:
#   TASKTRACE_AIPERF_SOURCE_DIR   in-tree source directory (contains pyproject.toml)
#   TASKTRACE_AIPERF_PYTHON       CPython version for the venv (default 3.12)
#   TASKTRACE_CAPTURE_BUILD       as for install_tasktrace_capture.sh: auto | local | srun (default auto)
#   TASKTRACE_CAPTURE_UV_VERSION  as for install_tasktrace_capture.sh: the one uv both venvs share under
#                                 $LLMB_WORKLOAD/uv (default 0.9.28)

set -eu -o pipefail

export TT_TAG="[install_tasktrace_aiperf]" # consumed by the sourced library
# shellcheck source=tasktrace_install_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/tasktrace_install_lib.sh"
tt_require_bash
export LLMB_WORKLOAD=${LLMB_WORKLOAD:?LLMB_WORKLOAD not set (framework should provide).}
tt_locate_repo # COMMON_DIR, REPO_ROOT (setup tasks run inline, so BASH_SOURCE is this file)
tt_install_venv aiperf "${TASKTRACE_AIPERF_SOURCE_DIR:-$REPO_ROOT/inference/tools/tasktrace-aiperf}" \
    "${TASKTRACE_AIPERF_PYTHON:-3.12}"
