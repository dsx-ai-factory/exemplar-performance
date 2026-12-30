#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Move per-user state left in the toolkit's previous folder, inference/k8s_recipes/. `llmb-k8s` runs this
before every command; once the old folder is gone it does nothing.

Cluster profiles (cluster-profiles/*.env, *.values.yaml), install state (cluster-profiles/.state/) and
results/ move into inference/tools/llmb-k8s/. The raw tier of each run under the old case folders
(recipes/llm-perf/, recipes/agentic/) moves into the same case under inference/kubernetes/.

Each move is a rename to a path checked not to exist, so nothing is overwritten; a file with the same content
in both places loses its old copy. A file that differs between the two places stays where it is, the one in the
new place is used, and both are named on every command until one is removed. A detached parallel_repro sweep
keeps writing under the folder it started in, so the move waits for it. Case paths and absolute paths into the
old folder stored in submit and sweep records, launch receipts and install stamps are rewritten; that step is
idempotent and runs while the old folder exists, so an interrupted move finishes on the next command.

    python3 scripts/migrate.py
"""

from __future__ import annotations

import filecmp
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases  # noqa: E402

OLD = Path("inference") / "k8s_recipes"
NEW = Path("inference") / "tools" / "llmb-k8s"
# Old case folders and where those cases live now.
OLD_CASES = {
    Path("recipes") / "llm-perf": Path("inference") / "kubernetes" / "llm-serving",
    Path("recipes") / "agentic": Path("inference") / "kubernetes" / "agent-tools",
}
# parallel_repro.sh plan.json states in which the orchestrator is still writing.
SWEEP_WRITING = ("spawning", "cloning", "firing")


def pending_moves(repo: Path) -> tuple[list, list]:
    """(moves, conflicts) that carry the old folder's per-user state to its new place. A directory the new
    place lacks moves whole; one present in both places is merged entry by entry, and a file present in both
    places with different content is a conflict; with the same content it moves (the old copy goes)."""
    old, new = repo / OLD, repo / NEW
    moves, conflicts = [], []

    def merge(src: Path, dst: Path) -> None:
        if not os.path.lexists(dst):
            moves.append((src, dst))
        elif src.is_dir() and dst.is_dir() and not src.is_symlink() and not dst.is_symlink():
            for child in sorted(src.iterdir()):
                merge(child, dst / child.name)
        elif _same(src, dst):
            moves.append((src, dst))
        else:
            conflicts.append((src, dst))

    profiles = old / "cluster-profiles"
    if profiles.is_dir():
        for f in sorted(profiles.iterdir()):
            if f.is_file() and f.name.endswith((".env", ".values.yaml")):
                merge(f, new / "cluster-profiles" / f.name)
        if (profiles / ".state").is_dir():
            merge(profiles / ".state", new / "cluster-profiles" / ".state")
    if (old / "results").is_dir():
        merge(old / "results", new / "results")
    for src, dst in OLD_CASES.items():
        for raw in sorted((old / src).glob("**/runs/*/raw")):
            if raw.is_dir() and not raw.is_symlink():
                merge(raw, repo / dst / raw.relative_to(old / src))
    return moves, conflicts


def writing_sweeps(repo: Path) -> list:
    """[(sweep_id, pid)] for detached parallel_repro orchestrators still writing under the old folder."""
    out = []
    for plan in sorted((repo / OLD / "results" / ".sweeps").glob("*/plan.json")):
        try:
            d = json.loads(plan.read_text())
        except (OSError, ValueError):
            continue
        pid = d.get("orchestrator_pid")
        if d.get("state") in SWEEP_WRITING and isinstance(pid, int) and _is_parallel_repro(pid):
            out.append((plan.parent.name, pid))
    return out


def _is_parallel_repro(pid: int) -> bool:
    try:
        ps = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return ps.returncode == 0 and "parallel_repro" in ps.stdout


def _moved_path(value: str, repo: Path) -> str:
    """`value` pointed at its new place when it is an absolute path into repo's old folder, else as is. The
    prefix before the old folder is compared resolved, so a symlinked checkout path still matches."""
    marker = "/" + OLD.as_posix()
    i = value.find(marker)
    rest = value[i + len(marker) :] if i > 0 else ""
    if i <= 0 or not os.path.isabs(value) or (rest and not rest.startswith("/")):
        return value
    if Path(value[:i]).resolve() != repo.resolve():
        return value
    for src, dst in OLD_CASES.items():
        head = "/" + src.as_posix()
        if rest == head or rest.startswith(head + "/"):
            return value[:i] + "/" + dst.as_posix() + rest[len(head) :]
    return value[:i] + "/" + NEW.as_posix() + rest


def _moved_case(value: str, start: Path) -> str:
    """A case path as typed in the old folder (`recipes/llm-perf/...`) rewritten relative to `start`, a folder
    given from the repository root; anything else as is."""
    v = value[2:] if value.startswith("./") else value
    for src, dst in OLD_CASES.items():
        if v.startswith(src.as_posix() + "/"):
            return os.path.relpath(dst / v[len(src.as_posix()) + 1 :], start)
    return value


def rewrite_stored_paths(repo: Path) -> list:
    """Point the paths stored in submit and sweep records (a run's or leg's cell, scratch_cell,
    orchestrator_log), launch receipts and install stamps at their new place. Submit and sweep records hold a
    case path as typed from the toolkit folder; receipts and install stamps hold it from the repository root.
    Returns the files changed."""

    def fix(v, start):
        if isinstance(v, str):
            return _moved_case(_moved_path(v, repo), start)
        if isinstance(v, list):
            return [fix(x, start) for x in v]
        if isinstance(v, dict):
            return {k: fix(x, start) for k, x in v.items()}
        return v

    results = repo / NEW / "results"
    records = [*results.glob(".submits/*.json"), *results.glob(".sweeps/*.json"), *results.glob(".sweeps/*/plan.json")]
    changed = []
    for files, start in ((records, NEW), (results.glob("*/launch_attestation.json"), Path("."))):
        for f in sorted(files):
            try:
                d = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            fixed = fix(d, start)
            if fixed != d:
                _write(f, json.dumps(fixed, indent=2) + "\n")
                changed.append(f)
    for f in sorted((repo / NEW / "cluster-profiles" / ".state").glob("*.install.jsonl")):
        lines = f.read_text().splitlines(keepends=True)
        out = []
        for line in lines:
            try:
                rec = json.loads(line)
            except ValueError:
                out.append(line)
                continue
            fixed = fix(rec, Path("."))
            out.append(line if fixed == rec else json.dumps(fixed, separators=(",", ":")) + "\n")
        if out != lines:
            _write(f, "".join(out))
            changed.append(f)
    return changed


def _write(f: Path, text: str) -> None:
    """Replace f in one step, so an interrupted rewrite leaves the old record, never a truncated one."""
    tmp = f.with_name(f".{f.name}.tmp")
    tmp.write_text(text)
    os.replace(tmp, f)


def _same(src: Path, dst: Path) -> bool:
    return src.is_file() and dst.is_file() and filecmp.cmp(src, dst, shallow=False)


def _move(src: Path, dst: Path) -> None:
    """Rename src to dst, which must not exist. A file whose content is already at dst loses its old copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if _same(src, dst):
        os.unlink(src)
    elif os.path.lexists(dst):
        raise FileExistsError(f"{dst} exists")
    else:
        os.rename(src, dst)


def _prune(repo: Path) -> None:
    """Remove the directories the move emptied. A directory that still holds anything stays."""
    old = repo / OLD
    for top in (old / "results", old / "cluster-profiles", *(old / src for src in OLD_CASES)):
        for d, _dirs, _files in os.walk(top, topdown=False):
            try:
                os.rmdir(d)
            except OSError:
                continue
    for d in (old / "recipes", old):
        try:
            d.rmdir()
        except OSError:
            continue


def leftovers(repo: Path) -> list:
    """[(entry, file count)] for what remains in the old folder."""
    old = repo / OLD
    if not old.is_dir():
        return []
    out = []
    for e in sorted(old.iterdir()):
        if e.is_dir() and not e.is_symlink():
            out.append((e.name + "/", sum(len(files) for _d, _s, files in os.walk(e))))
        else:
            out.append((e.name, 1))
    return out


def move_state(repo: Path = cases.REPO, out=sys.stderr, poll: float = 10.0) -> None:
    """Move per-user state out of the old folder and rewrite the stored paths. A file in both places stays where
    it is and is reported; a file with the same content in both places loses its old copy."""
    old = repo / OLD
    if not old.is_dir():
        return
    moves, conflicts = pending_moves(repo)
    sweeps = writing_sweeps(repo) if moves else []
    if sweeps:
        names = ", ".join(f"{s} (pid {p})" for s, p in sweeps)
        print(
            f"llmb-k8s: waiting for detached sweep {names} to finish before moving state out of {old}/ "
            "(it writes there). Ctrl-C stops waiting; the move then runs on the next command.",
            file=out,
        )
        while writing_sweeps(repo):
            time.sleep(poll)
        moves, conflicts = pending_moves(repo)
    moved = []
    for src, dst in moves:
        try:
            _move(src, dst)
            moved.append((src, dst))
        except OSError as e:
            if not os.path.lexists(src) and os.path.lexists(dst):
                continue  # another llmb-k8s command moved it
            print(f"llmb-k8s: could not move {src} to {dst}: {e}", file=out)
    rewritten = rewrite_stored_paths(repo)
    _prune(repo)

    if moved:
        names = [str(src.relative_to(old)) + ("/" if dst.is_dir() else "") for src, dst in moved]
        print(f"llmb-k8s: moved per-user state out of {old}/: {', '.join(names[:8])}", file=out)
        if len(names) > 8:
            print(f"  and {len(names) - 8} more", file=out)
    if rewritten:
        print(f"llmb-k8s: rewrote the stored paths in {len(rewritten)} records", file=out)
    if conflicts:
        print(
            f"llmb-k8s: these differ between {old}/ and their new place; the new one is used. Keep one of each:",
            file=out,
        )
        for src, dst in conflicts:
            print(f"  {src}\n  {dst}", file=out)
    left = leftovers(repo)
    if moved and left:
        print(f"  Still in {old}/ (not moved; check it before deleting the folder):", file=out)
        for entry, n in left:
            print(f"    {entry}  ({n} file{'s' if n != 1 else ''})", file=out)


def startup(out=sys.stderr) -> int:
    """Move state. Non-zero means the command must not run."""
    try:
        move_state(out=out)
    except KeyboardInterrupt:
        print("\nllmb-k8s: stopped; the state move finishes on the next command.", file=out)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(startup())
