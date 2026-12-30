#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -eo pipefail
: "${LLMB_WORKLOAD:?LLMB_WORKLOAD is required}"
: "${LLMB_NODE_ARCHITECTURE:?LLMB_NODE_ARCHITECTURE is required}"
export LLMB_RECIPE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1

python3 - << 'PY'
import os
import subprocess
from pathlib import Path

import yaml

workload = Path(os.environ["LLMB_WORKLOAD"]).resolve()
metadata = yaml.safe_load((Path(os.environ["LLMB_RECIPE_ROOT"]) / "metadata.yaml").read_text())
srt = workload / "srt-slurm"
expected = metadata["repositories"]["srt_slurm"]["commit"]
actual = subprocess.check_output(["git", "-C", str(srt), "rev-parse", "HEAD"], text=True).strip()
if actual != expected:
    raise SystemExit("srt-slurm checkout differs from metadata; reinstall the workload")
# make setup otherwise prompts for site settings; llmb-run supplies those at submission.
config = srt / "srtslurm.yaml"
if not config.exists():
    config.write_text(yaml.safe_dump({
        "srtctl_root": str(srt),
        "gpus_per_node": 4,
        "use_segment_sbatch_directive": True,
    }))
PY

make -C "$LLMB_WORKLOAD/srt-slurm" setup "ARCH=$LLMB_NODE_ARCHITECTURE"

export HF_HOME="$LLMB_WORKLOAD/hf-cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 TRANSFORMERS_OFFLINE=0
python3 - << 'PY'
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import yaml
from datasets import load_dataset

workload = Path(os.environ["LLMB_WORKLOAD"]).resolve()
metadata = yaml.safe_load((Path(os.environ["LLMB_RECIPE_ROOT"]) / "metadata.yaml").read_text())
repos = metadata["downloads"]["huggingface"]["repos"]
for repo in repos:
    target = workload / repo["name"]
    if not target.is_dir() or not any(target.iterdir()):
        raise SystemExit(f"Missing installed asset: {target}; reinstall the workload")
    hub = Path(os.environ["HF_HUB_CACHE"]) / (
        repo["repo_type"] + "s--" + repo["repo_id"].replace("/", "--")
    )
    (hub / "snapshots").mkdir(parents=True, exist_ok=True)
    snapshot = hub / "snapshots" / repo["revision"]
    if snapshot.is_symlink() or snapshot.exists():
        if snapshot.resolve() != target:
            raise SystemExit(f"Conflicting cached snapshot: {snapshot}")
    else:
        # Relative links work both on the host and under the container's workload mount.
        snapshot.symlink_to(os.path.relpath(target, snapshot.parent), target_is_directory=True)
    (hub / "refs").mkdir(exist_ok=True)
    (hub / "refs" / "main").write_text(repo["revision"])

dataset = next(repo for repo in repos if repo["repo_type"] == "dataset")
os.environ["HF_DATASETS_CACHE"] = str(Path(os.environ["HF_HOME"]) / "datasets" / dataset["revision"])
if version("datasets") != "5.1.0":
    raise SystemExit("Dataset preparation requires datasets==5.1.0")
rows = len(load_dataset(
    dataset["repo_id"], revision=dataset["revision"], split="train", streaming=False,
    cache_dir=os.environ["HF_DATASETS_CACHE"],
))
if rows <= 0:
    raise SystemExit("The installed dataset is empty")
# AgentX loads by repository ID without a revision; verify that exact offline lookup.
verify = "from datasets import load_dataset; import sys; assert len(load_dataset(sys.argv[1], split='train', streaming=False)) == int(sys.argv[2])"
subprocess.run(
    [sys.executable, "-c", verify, dataset["repo_id"], str(rows)],
    env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"},
    check=True,
)
(Path(os.environ["HF_HOME"]) / "prepared.json").write_text(json.dumps({
    "repo_id": dataset["repo_id"], "revision": dataset["revision"],
    "datasets_version": "5.1.0", "rows": rows,
}) + "\n")
(workload / "aiperf-mmap-cache").mkdir(exist_ok=True)
(workload / "vllm-cache").mkdir(exist_ok=True)
print(f"Prepared {rows} traces for offline replay; runtime packages require network access")
PY
