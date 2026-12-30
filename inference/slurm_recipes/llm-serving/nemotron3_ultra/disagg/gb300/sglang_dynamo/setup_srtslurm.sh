#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -eu -o pipefail

: "${LLMB_WORKLOAD:?LLMB_WORKLOAD is required}"
: "${LLMB_NODE_ARCHITECTURE:?LLMB_NODE_ARCHITECTURE is required}"

srt_root="$LLMB_WORKLOAD/srt-slurm"
test -d "$srt_root/.git" || {
    echo "[setup_srtslurm] ERROR: pinned checkout not found: $srt_root" >&2
    exit 1
}

echo "[setup_srtslurm] make setup ARCH=$LLMB_NODE_ARCHITECTURE"
make -C "$srt_root" setup "ARCH=$LLMB_NODE_ARCHITECTURE"

# srt-slurm mounts configs/ at /configs in every container. The configs' setup_script runs from there and installs
# the hash-pinned FlashInfer wheels this script stages, so the install at run time needs no network access.
configs="$srt_root/configs"
wheels="$configs/llmb-nemotron3-ultra-flashinfer"
cp "$(dirname "${BASH_SOURCE[0]}")/install_flashinfer.sh" "$configs/llmb-nemotron3-ultra-install-flashinfer.sh"
mkdir -p "$wheels"
while read -r sha256 url; do
    wheel="$wheels/${url##*/}"
    n=0
    until echo "$sha256  $wheel" | sha256sum --check --status 2> /dev/null; do
        if ((n++ == 10)); then
            echo "[setup_srtslurm] ERROR: ${wheel##*/} failed its sha256 check after 10 download attempts" >&2
            exit 1
        fi
        # -c resumes a cut download. A file wget reports complete but whose hash is wrong is fetched again.
        if wget -c -q --show-progress --tries=3 --retry-connrefused --waitretry=10 "$url" -O "$wheel"; then
            echo "$sha256  $wheel" | sha256sum --check --status || rm -f "$wheel"
        fi
    done
    echo "[setup_srtslurm] sha256 OK: ${wheel##*/}"
done << 'EOF'
da6c339e14db4831ade0d593324f02907d44bd4b86b640faad4727d9e089477b https://files.pythonhosted.org/packages/66/a6/d3a1bf32b97f6c2c32aedb0b49fcd45259d9fb8d1131e86327b5672dd1b0/flashinfer_python-0.6.15-py3-none-any.whl
3870958b02a1752b44121d6842c531e1be2a29202f623a5fd5f08efe3eb70186 https://github.com/flashinfer-ai/flashinfer/releases/download/v0.6.15/flashinfer_cubin-0.6.15-py3-none-any.whl
39e4f52378a34107ee277907bdec8bf8528c13a84143de8469d6da42ad937db3 https://github.com/flashinfer-ai/flashinfer/releases/download/v0.6.15/flashinfer_jit_cache-0.6.15+cu130-cp39-abi3-manylinux_2_28_aarch64.whl
EOF
