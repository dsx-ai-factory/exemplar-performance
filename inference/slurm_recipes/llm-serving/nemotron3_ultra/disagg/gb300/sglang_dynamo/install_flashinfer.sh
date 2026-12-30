#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The configs' setup_script: srt-slurm runs it in every container of the job before the server starts. It replaces the
# image's FlashInfer 0.6.14, whose FP4 MoE GEMM can hang a prefill worker, with 0.6.15, which fixes it:
# https://github.com/flashinfer-ai/flashinfer/issues/3971
# setup_srtslurm.sh stages the wheels under /configs at install time.

set -eu -o pipefail

# The Dynamo frontend doesn't load FlashInfer; the configs set this in its environment.
[[ ${LLMB_SKIP_FLASHINFER:-} == 1 ]] && exit 0

PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install --no-deps --no-cache-dir --no-index --find-links /configs/llmb-nemotron3-ultra-flashinfer --require-hashes --progress-bar off -r /dev/stdin << 'EOF'
flashinfer-python==0.6.15 --hash=sha256:da6c339e14db4831ade0d593324f02907d44bd4b86b640faad4727d9e089477b
flashinfer-cubin==0.6.15 --hash=sha256:3870958b02a1752b44121d6842c531e1be2a29202f623a5fd5f08efe3eb70186
flashinfer-jit-cache==0.6.15+cu130 --hash=sha256:39e4f52378a34107ee277907bdec8bf8528c13a84143de8469d6da42ad937db3
EOF
