#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

srt_root="${LLMB_WORKLOAD:?LLMB_WORKLOAD is required}/srt-slurm"
rm -f -- "$LLMB_WORKLOAD/hf-cache/prepared-revision"
node_arch="${LLMB_NODE_ARCHITECTURE:?LLMB_NODE_ARCHITECTURE is required}"
recipe_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 - "$recipe_root/metadata.yaml" "$srt_root" << 'PY'
import subprocess
import sys
from pathlib import Path

import yaml

metadata = yaml.safe_load(Path(sys.argv[1]).read_text())
srt_root = Path(sys.argv[2])
expected = metadata["repositories"]["srt_slurm"]["commit"]
actual = subprocess.check_output(
    ["git", "-C", str(srt_root), "rev-parse", "HEAD"], text=True
).strip()
if actual != expected:
    raise SystemExit("SRT-Slurm checkout differs from metadata. Reinstall the workload.")

# Seed topology defaults before make setup. LLMB supplies the site account,
# partition, GPU count and artifact aliases when it launches the job.
try:
    with (srt_root / "srtslurm.yaml").open("x") as config:
        yaml.safe_dump({"use_segment_sbatch_directive": True}, config)
except FileExistsError:
    pass
PY

make -C "$srt_root" setup "ARCH=$node_arch"

export HF_HOME="$LLMB_WORKLOAD/hf-cache"
export HF_HUB_CACHE="$HF_HOME/hub"
dataset_revision=$(
    python3 - "$recipe_root/metadata.yaml" << 'PY'
import sys
import yaml

with open(sys.argv[1]) as f:
    metadata = yaml.safe_load(f)
print(next(repo["revision"] for repo in metadata["downloads"]["huggingface"]["repos"] if repo["repo_type"] == "dataset"))
PY
)
export HF_DATASETS_CACHE="$HF_HOME/datasets/$dataset_revision"
export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0
python3 - "$recipe_root/metadata.yaml" "$LLMB_WORKLOAD" << 'PY'
import os
import subprocess
import sys
from pathlib import Path

import yaml
from datasets import load_dataset

metadata = yaml.safe_load(Path(sys.argv[1]).read_text())
workload = Path(sys.argv[2]).resolve()
dataset = next(
    repo for repo in metadata["downloads"]["huggingface"]["repos"]
    if repo["repo_type"] == "dataset"
)
target = workload / dataset["name"]
if not target.is_dir() or not any(target.iterdir()):
    raise SystemExit(f"Missing LLMB-installed dataset: {target}")
repo_id, revision = dataset["repo_id"], dataset["revision"]
hub = Path(os.environ["HF_HUB_CACHE"]) / ("datasets--" + repo_id.replace("/", "--"))
snapshot = hub / "snapshots" / revision
snapshot.parent.mkdir(parents=True, exist_ok=True)
if snapshot.is_symlink() or snapshot.exists():
    if snapshot.resolve() != target.resolve():
        raise SystemExit(f"Conflicting dataset snapshot: {snapshot}")
else:
    snapshot.symlink_to(os.path.relpath(target, snapshot.parent), target_is_directory=True)
(hub / "refs").mkdir(exist_ok=True)
(hub / "refs" / "main").write_text(revision + "\n")

# The AgentX loader resolves the repository's default ref. Confirm that it
# can read the installed revision by that name with network access disabled.
if len(load_dataset(repo_id, revision=revision, split="train", streaming=False)) != 393:
    raise SystemExit("The pinned AgentX dataset must contain 393 traces")
verify = "import sys; from datasets import load_dataset; assert len(load_dataset(sys.argv[1], split='train', streaming=False)) == 393"
subprocess.run(
    [sys.executable, "-c", verify, repo_id],
    env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"},
    check=True,
)
(Path(os.environ["HF_HOME"]) / "prepared-revision").write_text(revision + "\n")
print(f"Prepared 393 AgentX traces at revision {revision}")
PY
