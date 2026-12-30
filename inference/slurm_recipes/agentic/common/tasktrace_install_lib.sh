#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Helpers shared by the agentic install scripts (source this file; it defines
# functions only). TT_TAG prefixes messages, e.g. "[install_tasktrace_replay]".
# bash-regression:skip-guard -- sourced library; sourcing scripts own the guard.

TT_TAG="${TT_TAG:-[tasktrace-install]}"

tt_die() {
    echo "$TT_TAG ERROR: $*" >&2
    exit 1
}

tt_require_bash() {
    if ((BASH_VERSINFO[0] < 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] < 2))); then
        printf 'Requires Bash 4.2 or greater (running: %s).\n' "${BASH_VERSION:-not Bash}" >&2
        exit 1
    fi
}

# Sets COMMON_DIR (this directory) and REPO_ROOT (four levels up: the scripts
# live at inference/slurm_recipes/agentic/common/).
tt_locate_repo() {
    COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    # shellcheck disable=SC2034 # set for the sourcing script
    REPO_ROOT="$(cd "$COMMON_DIR/../../../.." && pwd)"
}

# tt_source_id <dir> <build-subdir-to-skip>: "tree:<sha>" of the tracked files
# plus local modifications when <dir> is inside a git checkout, else
# "dir:<sha>" of the files themselves (an llmb_repo copy has no .git), leaving
# out Python's bytecode caches, which running the code can write there.
tt_source_id() {
    local dir=$1 skip=$2
    if git -C "$dir" rev-parse --is-inside-work-tree > /dev/null 2>&1; then
        echo "tree:$( (git -C "$dir" ls-files -s . && git -C "$dir" diff HEAD -- .) | sha256sum | awk '{print $1}')"
    else
        echo "dir:$(find "$dir" -type f -not -path "*/$skip/*" -not -path "*/__pycache__/*" -print0 | sort -z \
            | xargs -0 sha256sum | sha256sum | awk '{print $1}')"
    fi
}

tt_source_commit() {
    git -C "$1" rev-parse HEAD 2> /dev/null || echo unknown
}

# tt_version_matches <version-file> key=value...: true when every pair is recorded.
tt_version_matches() {
    local file=$1 pair
    [[ -f $file ]] || return 1
    shift
    for pair in "$@"; do
        grep -qx "$pair" "$file" || return 1
    done
}

# tt_venv_current <version-file> <capture|aiperf> <source id> <arch> <CPython version> <uv version>: true when the
# venv the version file describes was built from these, as tasktrace_venv_build.sh records them. Shared by
# tt_install_venv and stage-tasktrace.sh, so a changed Python or uv rebuilds the venv on Slurm and on Kubernetes
# alike. layout=non-editable: capture venvs built before the package was installed into them (they pointed back to
# the source tree) are rebuilt once.
tt_venv_current() {
    local file=$1 package=$2 keys=()
    if [[ $package == capture ]]; then keys=(layout=non-editable); fi
    tt_version_matches "$file" "source=$3" "arch=$4" "python_requested=$5" "uv=$6" ${keys[@]+"${keys[@]}"}
}

# tt_fetch_script <url> <dest> <label>: download an installer and refuse
# anything that is not a shell script (a redirect page, an error body).
tt_fetch_script() {
    local url=$1 dest=$2 label=$3
    # -L: some hosts (astral.sh) answer with a 301, and -f does not treat 3xx
    # as failure; without -L the redirect page is saved and 'sh' fails on it.
    curl -LsSf "$url" -o "$dest"
    head -c 2 "$dest" | grep -q '#!' || {
        echo "$TT_TAG $label installer download is not a shell script:" >&2
        head -c 300 "$dest" >&2
        echo >&2
        exit 1
    }
}

# tt_run_installer <label> <log> <script> [args...]: run it quietly, show the
# log only on failure.
tt_run_installer() {
    local label=$1 log=$2 script=$3
    shift 3
    sh "$script" "$@" > "$log" 2>&1 || {
        echo "$TT_TAG $label installer failed; log follows ($log):" >&2
        cat "$log" >&2
        exit 1
    }
}

# tt_prepare_uv: put a private uv (TT_UV_VERSION, under TT_UV_DIR) first on PATH, with its cache and
# managed CPython under TT_UV_DIR too: independent of whatever the login or compute node has on PATH,
# and pinned for reproducibility.
tt_prepare_uv() {
    export UV_INSTALL_DIR="$TT_UV_DIR/bin" UV_NO_MODIFY_PATH=1
    export UV_CACHE_DIR="$TT_UV_DIR/cache" UV_PYTHON_INSTALL_DIR="$TT_UV_DIR/python"
    export UV_LINK_MODE=copy
    # Managed CPython only. llmb-install (>= 1.14) already exports UV_MANAGED_PYTHON=1
    # to setup tasks, and uv rejects combining that with UV_PYTHON_PREFERENCE, so
    # only set it when nothing has chosen a preference yet (e.g. a manual run).
    if [[ -z ${UV_MANAGED_PYTHON:-} && -z ${UV_NO_MANAGED_PYTHON:-} && -z ${UV_PYTHON_PREFERENCE:-} ]]; then
        export UV_MANAGED_PYTHON=1
    fi
    if [[ ! -x $TT_UV_DIR/bin/uv ]] || ! "$TT_UV_DIR/bin/uv" --version | grep -q " $TT_UV_VERSION\$"; then
        echo "$TT_TAG installing uv $TT_UV_VERSION under $TT_UV_DIR"
        mkdir -p "$TT_UV_DIR"
        tt_fetch_script "https://astral.sh/uv/$TT_UV_VERSION/install.sh" "$TT_UV_DIR/uv-install.sh" uv
        tt_run_installer uv "$TT_UV_DIR/uv-install.log" "$TT_UV_DIR/uv-install.sh"
    fi
    export PATH="$TT_UV_DIR/bin:$PATH"
}

# tt_install_venv <capture|aiperf> <source dir> <CPython version>: install_tasktrace_capture.sh's and
# install_tasktrace_aiperf.sh's venv under $LLMB_WORKLOAD (venv/, aiperf-venv/), built from the in-tree source and
# its uv.lock by tasktrace_venv_build.sh: right here when this node has the compute nodes' CPU architecture
# ($LLMB_NODE_ARCHITECTURE), otherwise on a compute node via srun. Cached by (source id, architecture, requested
# Python, uv version), so re-running llmb-install is a no-op unless one of those changed. Where to build
# (TASKTRACE_CAPTURE_BUILD) and the uv release (TASKTRACE_CAPTURE_UV_VERSION) are shared: both venvs use the one
# uv under $LLMB_WORKLOAD/uv. Call it after tt_locate_repo.
tt_install_venv() {
    local package=$1 src_dir=$2 python_version=$3
    local build="${TASKTRACE_CAPTURE_BUILD:-auto}" uv_version="${TASKTRACE_CAPTURE_UV_VERSION:-0.9.28}"
    local venv_dir exe host_arch node_arch="${LLMB_NODE_ARCHITECTURE:-}" where expect_arch source_id
    case "$package" in
        capture) venv_dir="$LLMB_WORKLOAD/venv" exe=tasktrace-capture ;;
        aiperf) venv_dir="$LLMB_WORKLOAD/aiperf-venv" exe=aiperf ;;
        *) tt_die "unknown venv '$package' (want capture or aiperf)." ;;
    esac
    mkdir -p "$LLMB_WORKLOAD"

    host_arch="$(uname -m)"
    case "$build" in
        local | srun) where=$build ;;
        auto)
            if [[ -z $node_arch ]]; then
                where=srun
                echo "$TT_TAG LLMB_NODE_ARCHITECTURE is not set; building on a compute node to be safe."
            elif [[ $host_arch == "$node_arch" ]]; then
                where=local
            else
                where=srun
            fi
            ;;
        *) tt_die "TASKTRACE_CAPTURE_BUILD must be auto, local or srun (got '$build')." ;;
    esac
    expect_arch="${node_arch:-$host_arch}"

    [[ -f $src_dir/pyproject.toml && -f $src_dir/uv.lock ]] \
        || tt_die "no tasktrace-$package source with a uv.lock at $src_dir (expected inference/tools/tasktrace-$package; set TASKTRACE_${package^^}_SOURCE_DIR to override)."
    source_id="$(tt_source_id "$src_dir" .venv)"
    echo "$TT_TAG installing from in-tree source $src_dir (source id $source_id)"
    if [[ -x $venv_dir/bin/$exe ]] \
        && tt_venv_current "$venv_dir.version" "$package" "$source_id" "$expect_arch" "$python_version" "$uv_version"; then
        echo "$TT_TAG up to date: $(tr '\n' ' ' < "$venv_dir.version")"
        return 0
    fi

    export TT_VENV_DIR="$venv_dir" TT_UV_DIR="$LLMB_WORKLOAD/uv" TT_SRC_DIR="$src_dir" TT_SOURCE_ID="$source_id" \
        TT_SOURCE_COMMIT="$(tt_source_commit "$src_dir")" TT_PYTHON_VERSION="$python_version" \
        TT_UV_VERSION="$uv_version" TT_EXPECT_ARCH="$expect_arch" TT_LIB="$COMMON_DIR/tasktrace_install_lib.sh"
    if [[ $where == local ]]; then
        echo "$TT_TAG building here on $(hostname) ($host_arch matches the compute nodes)"
        bash "$COMMON_DIR/tasktrace_venv_build.sh" "$package"
    else
        : "${SLURM_ACCOUNT:?SLURM_ACCOUNT not set; needed to build on a compute node.}"
        : "${SLURM_PARTITION:?SLURM_PARTITION not set; needed to build on a compute node.}"
        echo "$TT_TAG building on a compute node ($SLURM_ACCOUNT, $SLURM_PARTITION): this node is $host_arch, the compute nodes are $expect_arch"
        # Intentionally NOT passing --gpus/--gpus-per-node (same as the serving recipes' srun installs): on clusters
        # without GRES configured that flag fails with "Invalid generic resource (gres) specification". The install
        # tasks are requires_gpus: false, so llmb-install injects the CPU partition here and, only if the cluster
        # config declares one for it, that partition's GRES via SLURM_GPUS_PER_NODE; srun honours the variable. The
        # build only needs a node with the compute nodes' CPU architecture. srun exports the environment, including
        # the TT_* inputs, by default.
        srun --account="$SLURM_ACCOUNT" --partition="$SLURM_PARTITION" \
            --time=00:30:00 --nodes=1 --ntasks=1 --cpus-per-task=8 \
            bash "$COMMON_DIR/tasktrace_venv_build.sh" "$package"
    fi
    echo "$TT_TAG done: $venv_dir ($(tr '\n' ' ' < "$venv_dir.version"))"
}
