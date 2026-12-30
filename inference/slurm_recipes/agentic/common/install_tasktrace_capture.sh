#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Install `tasktrace-capture` (riptide) into a Python virtual environment under
# $LLMB_WORKLOAD/venv/, built on a node with the compute nodes' CPU architecture.
#
# Shared by the agentic recipes that run a live agent capture: each recipe's
# metadata.yaml lists this script as a setup task
# (`cmd: '../../common/install_tasktrace_capture.sh'`, job_type: srun,
# requires_gpus: false). llmb-install runs setup tasks with the recipe directory
# as the working directory and a per-workload $LLMB_WORKLOAD.
#
# Source of truth is the repository checkout: the capture tool lives in this
# tree at inference/tools/tasktrace-capture (the vendored riptide, override
# TASKTRACE_CAPTURE_SOURCE_DIR) and is installed from there. Nothing is cloned.
#
# Where it builds: tasktrace-capture runs on the compute node's host (not
# inside a container) with a uv-managed CPython and native wheels, so the venv
# must be created on the compute nodes' CPU architecture. When the node running
# llmb-install has that architecture ($LLMB_NODE_ARCHITECTURE), the venv is
# built right here with no allocation. Otherwise the same build script runs on
# a compute node via srun. The result is cached by (source hash, architecture,
# requested Python, uv version) so re-running llmb-install is a no-op unless
# one of those changed.
#
# Framework contract (llmb-install, job_type: srun, requires_gpus: false):
#   $LLMB_WORKLOAD           workload install dir
#   $LLMB_NODE_ARCHITECTURE  compute nodes' CPU architecture from the cluster config
#   $SLURM_ACCOUNT           account for the fallback build allocation
#   $SLURM_PARTITION         CPU partition for the fallback build allocation
#
# Egress needed on the first install, from whichever node builds: astral.sh
# and releases.astral.sh (uv installer; the first redirects to the second),
# github.com (uv-managed CPython, Harbor git dependency), pypi.org.
#
# Overrides:
#   TASKTRACE_CAPTURE_SOURCE_DIR  in-tree source directory (contains pyproject.toml)
#   TASKTRACE_CAPTURE_BUILD       auto | local | srun (default auto: local when
#                                 this node's CPU architecture matches $LLMB_NODE_ARCHITECTURE)
#   TASKTRACE_CAPTURE_PYTHON      CPython version for the venv (default 3.12)
#   TASKTRACE_CAPTURE_UV_VERSION  uv release to bootstrap under $LLMB_WORKLOAD/uv
#                                 (default 0.9.28)
# The build itself is tasktrace_install_lib.sh's tt_install_venv, shared with install_tasktrace_aiperf.sh, which
# honours TASKTRACE_CAPTURE_BUILD and TASKTRACE_CAPTURE_UV_VERSION too.

set -eu -o pipefail

export TT_TAG="[install_tasktrace_capture]" # consumed by the sourced library
# shellcheck source=tasktrace_install_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/tasktrace_install_lib.sh"
tt_require_bash
export LLMB_WORKLOAD=${LLMB_WORKLOAD:?LLMB_WORKLOAD not set (framework should provide).}
tt_locate_repo # COMMON_DIR, REPO_ROOT (setup tasks run inline, so BASH_SOURCE is this file)
tt_install_venv capture "${TASKTRACE_CAPTURE_SOURCE_DIR:-$REPO_ROOT/inference/tools/tasktrace-capture}" \
    "${TASKTRACE_CAPTURE_PYTHON:-3.12}"
