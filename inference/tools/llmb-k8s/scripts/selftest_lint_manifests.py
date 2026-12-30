#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa

"""Offline checks that lint_manifests requires an image on every container and init container."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

try:
    import yaml
except ImportError:
    sys.exit("requires: pip install pyyaml")

SCRIPTS = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lm = _load("lint_manifests")

fails: list = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if not cond and detail else ""))
    if not cond:
        fails.append(name)


def flags_missing_image(root: Path, pod: dict) -> bool:
    manifest = root / "m.yaml"
    job = {"apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": "j"}, "spec": {"template": {"spec": pod}}}
    manifest.write_text(yaml.safe_dump(job))
    problems, _ = lm.lint_file(manifest, root)
    return any("no image" in p for p in problems)


MAIN = {"name": "main", "image": "nginx"}

print("lint_manifests: container image is required")
with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    check(
        "image present: accepted",
        not flags_missing_image(root, {"containers": [MAIN], "initContainers": [{"name": "init", "image": "nginx"}]}),
    )
    check(
        "command but no image: rejected",
        flags_missing_image(root, {"containers": [{"name": "c", "command": ["/bin/sh"]}]}),
    )
    check(
        "init container without an image: rejected",
        flags_missing_image(root, {"containers": [MAIN], "initContainers": [{"name": "init", "command": ["/bin/sh"]}]}),
    )

if fails:
    print(f"\n{len(fails)} FAILED: {fails}")
    sys.exit(1)
print("\nall lint-manifests selftests passed")
