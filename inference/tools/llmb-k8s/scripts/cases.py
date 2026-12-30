# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where the Kubernetes cases live: inference/kubernetes/<scenario folder>/.../<case>/recipe.yaml.

Every tool lists cases through case_dirs(). Case paths are shown and stored from the repository root
(repo_path()). Commands are run from the toolkit folder, so a case path typed there is relative to it
(from_toolkit()).
"""

from __future__ import annotations

import os
from pathlib import Path

TOOLKIT = Path(__file__).resolve().parent.parent
REPO = TOOLKIT.parents[2]
CASES = REPO / "inference" / "kubernetes"


def case_dirs(root=CASES) -> list:
    """Every case folder (one holding a recipe.yaml) under `root`, sorted."""
    return sorted({p.parent for p in Path(root).glob("**/recipe.yaml")})


def cases_root(toolkit) -> Path:
    """CASES in the checkout that the toolkit folder `toolkit` belongs to."""
    return Path(toolkit).resolve().parents[2] / CASES.relative_to(REPO)


def repo_path(path) -> str:
    """`path` from the repository root. A path outside the repository, such as a scratch copy of a case,
    stays absolute."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def from_toolkit(path) -> str:
    """`path` as typed in a command run from the toolkit folder: ../../kubernetes/<scenario folder>/.../<case>."""
    return os.path.relpath(Path(path).resolve(), TOOLKIT)
