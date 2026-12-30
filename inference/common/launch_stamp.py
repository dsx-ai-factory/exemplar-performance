#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record what a Slurm inference launch ran, as llmb_launch.json in its experiment folder.

    launch_stamp.py EXPERIMENT_DIR --recipe RECIPE_DIR

The file holds:

    git_commit       HEAD of the LLMB checkout this file is in. llmb-install's copy in $LLMB_INSTALL/llmb_repo has
                     no .git: there it is the commit the copy was made from, as its .llmb_source.json records it
    git_dirty        whether a tracked file in that checkout differs from HEAD
    recipe           RECIPE_DIR, relative to the checkout
    recipe_digest    sha256 of the recipe folder's files (see recipe_digest())
    launched_at_utc  when the stamp was written, e.g. 2026-10-05T21:04:11Z

A value that cannot be read is null, with a warning on stderr. The exit status is 0 when the file is written
and 1 when it is not.

Standard library only; runs on Python 3.8.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

STAMP = "llmb_launch.json"
SOURCE_RECORD = ".llmb_source.json"
REPO = Path(__file__).resolve().parents[2]


def _warn(message):
    print(f"[launch] WARNING: {STAMP}: {message}", file=sys.stderr)


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _git(repo, *args):
    # GIT_OPTIONAL_LOCKS=0 keeps `git status` from rewriting the index of a checkout other jobs may share.
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    result = subprocess.run(["git"] + list(args), cwd=str(repo), env=env, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"git {args[0]}: {result.stderr.strip()}")
    return result.stdout


def git_state(repo):
    """(git_commit, git_dirty) of the checkout `repo`, read as llmb-install's describe_checkout() reads them. In
    llmb-install's copy, which has no .git, they come from the SOURCE_RECORD describe_checkout() wrote there."""
    if (repo / ".git").exists():
        commit = _git(repo, "rev-parse", "--verify", "HEAD").strip()
        status = _read("git_dirty", _git, repo, "status", "--porcelain", "--untracked-files=no")
        return commit, None if status is None else bool(status.strip())
    record = json.loads((repo / SOURCE_RECORD).read_text())
    if record.get("git_commit") is None:
        raise RuntimeError(f"{SOURCE_RECORD} records no commit: {record.get('git_error')}")
    return record["git_commit"], record.get("git_dirty")


def recipe_path(repo, folder):
    return folder.relative_to(repo).as_posix()


def recipe_digest(repo, folder):
    """sha256 of compact, key-sorted JSON mapping each file of `folder` (its path from `folder`) to the sha256 of its
    bytes, or to null for a tracked file missing from disk.

    In a git checkout the files are the folder's tracked files. In llmb-install's copy, which has no .git, they are
    all the folder's files but Python bytecode, so a clean checkout and its copy give the same digest.
    """
    if (repo / ".git").exists():
        paths = [repo / n for n in _git(repo, "ls-files", "-z", "--", recipe_path(repo, folder)).split("\0") if n]
    else:
        paths = [p for p in folder.rglob("*") if p.is_file() and p.suffix != ".pyc"]
    if not paths:
        raise RuntimeError(f"no files in {folder}")
    files = {p.relative_to(folder).as_posix(): _sha256(p.read_bytes()) if p.is_file() else None for p in paths}
    return _sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _read(field, fn, *args):
    try:
        return fn(*args)
    except Exception as exc:
        _warn(f"{field} unknown: {exc}")
        return None


def build(recipe_dir, repo=REPO, now=None):
    """The record for a launch of the recipe at `recipe_dir` from the LLMB checkout at `repo`."""
    repo, folder = Path(repo).resolve(), Path(recipe_dir).resolve()
    commit, dirty = _read("git_commit", git_state, repo) or (None, None)
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "recipe": _read("recipe", recipe_path, repo, folder),
        "recipe_digest": _read("recipe_digest", recipe_digest, repo, folder),
        "launched_at_utc": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment_dir", help="the run's experiment folder ($LLMB_EXPERIMENT_DIR)")
    parser.add_argument("--recipe", required=True, help="the recipe folder")
    args = parser.parse_args(argv)
    record = build(args.recipe)
    out = Path(args.experiment_dir) / STAMP
    try:
        out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    except OSError as exc:
        _warn(f"not written: {exc}")
        return 1
    print(f"[launch] {out}: {json.dumps(record, sort_keys=True)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
