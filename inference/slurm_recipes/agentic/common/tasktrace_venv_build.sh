#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# tasktrace_venv_build.sh capture|aiperf: build a TaskTrace venv from its source and uv.lock, then check it:
# tasktrace-capture's (capture), or AIPerf, pinned by inference/tools/tasktrace-aiperf's uv.lock, with that
# package's tasktrace-aiperf command and tasktrace-loop-order transport (aiperf). Run by tt_install_venv
# (tasktrace_install_lib.sh) either directly on the install host or on a compute node via srun, and by
# stage-tasktrace.sh's in-cluster build Jobs; inputs arrive as TT_* environment variables (source dir, venv and
# uv dirs, versions, expected architecture, and TT_LIB, the shared helper library).

set -eu -o pipefail
PACKAGE="${1:-}"
export TT_TAG="[$PACKAGE-venv-build]" # consumed by the sourced library
# shellcheck source=tasktrace_install_lib.sh
source "$TT_LIB"
[[ $PACKAGE == capture || $PACKAGE == aiperf ]] || tt_die "usage: tasktrace_venv_build.sh capture|aiperf"
arch=$(uname -m)
[[ $arch == "$TT_EXPECT_ARCH" ]] || tt_die "building on $arch but the venv must match $TT_EXPECT_ARCH."
echo "$TT_TAG node: $(hostname)  arch: $arch  python: $TT_PYTHON_VERSION"
tt_prepare_uv
export UV_PROJECT_ENVIRONMENT="$TT_VENV_DIR"
rm -rf "$TT_VENV_DIR"
cd "$TT_SRC_DIR"
uv python install "$TT_PYTHON_VERSION"
# --no-editable: the package itself goes into the venv, not a pointer back to this source tree, so the venv
# also works where only it is mounted (inside a task container).
uv sync --frozen --no-dev --no-editable --python "$TT_PYTHON_VERSION"
python="$TT_VENV_DIR/bin/python"
version_of() { "$python" -c 'import importlib.metadata as m, sys; print(m.version(sys.argv[1]))' "$1"; }
if [[ $PACKAGE == capture ]]; then
    "$TT_VENV_DIR/bin/tasktrace-capture" --help > /dev/null
    (cd / && "$python" -c 'import sys, tasktrace_capture; sys.exit(not tasktrace_capture.__file__.startswith(sys.prefix))') \
        || tt_die "tasktrace_capture imports from outside the venv"
    [[ -x $TT_VENV_DIR/bin/harbor ]] || tt_die "harbor CLI missing from the venv"
    keys=(layout=non-editable "harbor=$(version_of harbor)")
else
    "$TT_VENV_DIR/bin/aiperf" --version > /dev/null
    "$TT_VENV_DIR/bin/tasktrace-aiperf" --help > /dev/null
    (cd / && "$python" -c '
import sys
from importlib.metadata import entry_points
import tasktrace_aiperf
if not tasktrace_aiperf.__file__.startswith(sys.prefix):
    sys.exit("tasktrace_aiperf imports from outside the venv")
if not any(e.name == "tasktrace" for e in entry_points(group="aiperf.plugins")):
    sys.exit("AIPerf does not see the tasktrace plugins")
') || tt_die "the tasktrace-loop-order transport is not installed for AIPerf"
    keys=("aiperf=$(version_of aiperf)")
fi
python_version=$("$python" -c 'import platform; print(platform.python_version())')
printf '%s\n' "source=$TT_SOURCE_ID" "commit=$TT_SOURCE_COMMIT" "arch=$arch" "python_requested=$TT_PYTHON_VERSION" \
    "python=$python_version" "uv=$TT_UV_VERSION" "${keys[@]}" "built_on=$(hostname)" \
    "built_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$TT_VENV_DIR.version"
echo "$TT_TAG installed $TT_VENV_DIR (${keys[*]}, python $python_version)"
