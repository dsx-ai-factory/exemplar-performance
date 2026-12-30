#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa

"""selftest_state_move.py — offline checks for moving per-user state out of inference/k8s_recipes/.

On a copy of an old-layout checkout: the first run moves profiles, install state, results and each run's raw
tier and rewrites the stored paths; a second run changes nothing, and finishes a rewrite an interrupted run
left undone; a file that differs in both places stays and is named while the rest moves; a detached sweep still
writing is waited for; what stays behind is reported. The dispatcher runs the move before a verb, so
`llmb-k8s` finds a moved profile without `init`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import migrate  # noqa: E402

fails: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if not cond and detail else ""))
    if not cond:
        fails.append(name)


PROFILE = 'NAMESPACE="ns"\nGPU_PRODUCT="NVIDIA-B200"\nIMAGE_PULL_SECRET="pull"\nMODEL_CACHE_PVC="cache"\n'


def old_layout(repo: Path) -> Path:
    """Per-user state as the toolkit's previous folder holds it, plus files that are not per-user state."""
    old = repo / "inference" / "k8s_recipes"
    files = {
        "cluster-profiles/qa.env": PROFILE,
        "cluster-profiles/qa.values.yaml": "cluster: {}\n",
        "cluster-profiles/_template.env.example": "# tracked\n",
        "cluster-profiles/.state/qa.install.jsonl": '{"cell":"recipes/llm-perf/x","preflight":"pass"}\n{"cell":"other"}\n',
        "cluster-profiles/.state/qa.readiness.json": '{"ok": true}\n',
        "results/r-fetched/metrics_summary.csv": "a,b\n",
        "results/r-fetched/launch_attestation.json": json.dumps({"cell": "recipes/llm-perf/x", "recipe_hash": "h"}),
        "results/.submits/r-fetched.json": json.dumps({"run_id": "r-fetched", "cell": "recipes/llm-perf/x"}),
        "results/.submits/rleg1.json": json.dumps({"run_id": "rleg1", "cell": f"{old}/results/.sweeps/rc1/legs/rleg1"}),
        "results/.sweeps/rc1.json": json.dumps(
            {"legs": [{"run_id": "rleg1", "scratch_cell": f"{old}/results/.sweeps/rc1/legs/rleg1"}]}
        ),
        "results/.sweeps/rc1/plan.json": json.dumps(
            {"state": "fired", "orchestrator_pid": 1, "orchestrator_log": f"{old}/results/.sweeps/rc1/orchestrator.log"}
        ),
        "results/.sweeps/rc1/legs/rleg1/recipe.yaml": "envelope: {}\n",
        "results/.submits/r-case.json": json.dumps({"run_id": "r-case", "cell": f"{old}/recipes/agentic/t/c"}),
        "recipes/llm-perf/x/runs/1/raw/a.json": "{}\n",
        "recipes/llm-perf/x/runs/1/raw/b.json": "{}\n",
        "serving/vllm-aggregated/manifests/.rendered/a.yaml": "kind: Pod\n",
    }
    for rel, text in files.items():
        (old / rel).parent.mkdir(parents=True, exist_ok=True)
        (old / rel).write_text(text)
    new = repo / "inference" / "tools" / "llmb-k8s"
    (new / "cluster-profiles").mkdir(parents=True)
    (new / "cluster-profiles" / "_template.env.example").write_text("# tracked\n")
    (repo / "inference" / "kubernetes" / "llm-serving" / "x").mkdir(parents=True)
    (repo / "inference" / "kubernetes" / "llm-serving" / "x" / "recipe.yaml").write_text("envelope: {}\n")
    return old


def tree(root: Path) -> dict:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def move(repo: Path, **kw):
    out = tempfile.TemporaryFile("w+")
    migrate.move_state(repo, out=out, **kw)
    out.seek(0)
    return out.read()


print("selftest_state_move")
print("\n-- 1. the first run moves the state, a second run changes nothing --")
with tempfile.TemporaryDirectory() as td:
    repo = Path(td).resolve() / "repo"
    old = old_layout(repo)
    new = repo / "inference" / "tools" / "llmb-k8s"
    out = move(repo)
    check("the move reports what it moved", "moved per-user state" in out, out)
    check(
        "profiles, install state and results are in the toolkit's folder",
        all(
            (new / rel).is_file()
            for rel in (
                "cluster-profiles/qa.env",
                "cluster-profiles/qa.values.yaml",
                "cluster-profiles/.state/qa.install.jsonl",
                "results/r-fetched/metrics_summary.csv",
                "results/.submits/r-fetched.json",
                "results/.sweeps/rc1/legs/rleg1/recipe.yaml",
            )
        ),
        str(sorted(tree(new))),
    )
    _raw = repo / "inference/kubernetes/llm-serving/x/runs/1/raw"
    check(
        "a run's raw tier moves into the same case under inference/kubernetes/",
        sorted(p.name for p in _raw.iterdir()) == ["a.json", "b.json"] and not (old / "recipes").exists(),
        str(sorted(tree(repo / "inference/kubernetes"))),
    )
    check(
        "the tracked *.example template is not moved",
        (old / "cluster-profiles" / "_template.env.example").is_file(),
    )
    _rec = json.loads((new / "results/.sweeps/rc1.json").read_text())
    _plan = json.loads((new / "results/.sweeps/rc1/plan.json").read_text())
    _leg = json.loads((new / "results/.submits/rleg1.json").read_text())
    check(
        "stored absolute paths now point at the toolkit's folder: scratch_cell, orchestrator_log, a leg's cell",
        _rec["legs"][0]["scratch_cell"] == f"{new}/results/.sweeps/rc1/legs/rleg1"
        and _plan["orchestrator_log"] == f"{new}/results/.sweeps/rc1/orchestrator.log"
        and _leg["cell"] == f"{new}/results/.sweeps/rc1/legs/rleg1"
        and Path(_leg["cell"], "recipe.yaml").is_file(),
        f"{_rec} {_plan} {_leg}",
    )
    _case = json.loads((new / "results/.submits/r-case.json").read_text())["cell"]
    check(
        "a stored absolute path into an old case folder points at the case under inference/kubernetes/",
        _case == f"{repo}/inference/kubernetes/agent-tools/t/c",
        _case,
    )
    _typed = json.loads((new / "results/.submits/r-fetched.json").read_text())["cell"]
    check(
        "a case path typed in the old folder is the same case typed from the toolkit folder",
        _typed == "../../kubernetes/llm-serving/x" and (new / _typed / "recipe.yaml").is_file(),
        _typed,
    )
    _receipt = json.loads((new / "results/r-fetched/launch_attestation.json").read_text())
    check(
        "a launch receipt keys the case from the repository root",
        _receipt == {"cell": "inference/kubernetes/llm-serving/x", "recipe_hash": "h"},
        str(_receipt),
    )
    _stamps = (new / "cluster-profiles/.state/qa.install.jsonl").read_text()
    check(
        "an install stamp keys the case from the repository root, and other lines stay as written",
        _stamps == '{"cell":"inference/kubernetes/llm-serving/x","preflight":"pass"}\n{"cell":"other"}\n',
        _stamps,
    )
    check(
        "what stays behind is reported, with file counts",
        "serving/  (1 file)" in out and "cluster-profiles/  (1 file)" in out and "    recipes/" not in out,
        out,
    )
    check("the emptied folders are removed", not (old / "results").exists())
    before = (tree(old), tree(new))
    out2 = move(repo)
    check(
        "a second run moves nothing, prints nothing and changes nothing",
        out2 == "" and (tree(old), tree(new)) == before,
        out2,
    )
    # a move interrupted before the paths were rewritten: the next command still rewrites them
    (new / "results/.submits/r-fetched.json").write_text(
        json.dumps({"run_id": "r-fetched", "cell": "recipes/llm-perf/x"})
    )
    move(repo)
    check(
        "stored paths left unrewritten by an interrupted move are rewritten on the next command",
        json.loads((new / "results/.submits/r-fetched.json").read_text())["cell"] == "../../kubernetes/llm-serving/x",
    )

print("\n-- 2. a file that differs in both places stays, and the rest moves --")
with tempfile.TemporaryDirectory() as td:
    repo = Path(td).resolve() / "repo"
    old = old_layout(repo)
    new = repo / "inference" / "tools" / "llmb-k8s"
    (new / "cluster-profiles" / "qa.env").write_text('NAMESPACE="other"\n')
    (new / "cluster-profiles" / "qa.values.yaml").write_text("cluster: {}\n")
    out = move(repo)
    check(
        "both files are named",
        str(old / "cluster-profiles" / "qa.env") in out and str(new / "cluster-profiles" / "qa.env") in out,
        out,
    )
    check(
        "...both stay as they were",
        (old / "cluster-profiles" / "qa.env").read_text() == PROFILE
        and (new / "cluster-profiles" / "qa.env").read_text() == 'NAMESPACE="other"\n',
    )
    check(
        "...a file with the same content in both places is not a conflict; its old copy goes, the new one stays",
        str(old / "cluster-profiles" / "qa.values.yaml") not in out.split("these differ")[-1]
        and not (old / "cluster-profiles" / "qa.values.yaml").exists()
        and (new / "cluster-profiles" / "qa.values.yaml").read_text() == "cluster: {}\n",
        out,
    )
    check("...and the rest moved", (new / "results/r-fetched/metrics_summary.csv").is_file(), str(sorted(tree(new))))
    check("...and the next command names the conflict again", str(old / "cluster-profiles" / "qa.env") in move(repo))
    src, dst = Path(td) / "a.env", Path(td) / "b.env"
    src.write_text("old\n")
    dst.write_text("new\n")
    try:
        migrate._move(src, dst)
        refused = False
    except FileExistsError:
        refused = True
    check(
        "a file that appears at the new path after the check is not overwritten",
        refused and src.read_text() == "old\n" and dst.read_text() == "new\n",
    )

print("\n-- 3. a detached sweep still writing under the old folder is waited for --")
with tempfile.TemporaryDirectory() as td:
    repo = Path(td).resolve() / "repo"
    old = old_layout(repo)
    new = repo / "inference" / "tools" / "llmb-k8s"
    sweep = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", "parallel_repro.sh"])
    try:
        (old / "results/.sweeps/rc1/plan.json").write_text(
            json.dumps({"state": "firing", "orchestrator_pid": sweep.pid})
        )
        check(
            "the writing sweep is detected",
            migrate.writing_sweeps(repo) == [("rc1", sweep.pid)],
            str(migrate.writing_sweeps(repo)),
        )
        result: dict = {}
        mover = threading.Thread(target=lambda: result.update(out=move(repo, poll=0.2)))
        mover.start()
        time.sleep(1.5)
        check("...the move waits while it runs", mover.is_alive() and (old / "cluster-profiles" / "qa.env").exists())
    finally:
        sweep.kill()
        sweep.wait()
    mover.join(timeout=20)
    check(
        "...and finishes once it has stopped",
        not mover.is_alive() and (new / "cluster-profiles" / "qa.env").exists(),
        str(result),
    )
    check("...saying why it waited", "waiting for detached sweep rc1" in result.get("out", ""), result.get("out", ""))
    (old / "results/.sweeps/rc2").mkdir(parents=True)
    (old / "results/.sweeps/rc2/plan.json").write_text(json.dumps({"state": "firing", "orchestrator_pid": os.getpid()}))
    check("a live process that is not parallel_repro is not a sweep", migrate.writing_sweeps(repo) == [])

print("\n-- 4. a symlinked checkout path still matches the stored paths --")
with tempfile.TemporaryDirectory() as td:
    real = Path(td).resolve() / "repo"
    link = Path(td).resolve() / "link"
    old_layout(real)
    link.symlink_to(real)
    rec = real / "inference/k8s_recipes/results/.submits/rleg1.json"
    rec.write_text(
        json.dumps({"run_id": "rleg1", "cell": f"{link}/inference/k8s_recipes/results/.sweeps/rc1/legs/rleg1"})
    )
    out = move(real)
    moved = json.loads((real / "inference/tools/llmb-k8s/results/.submits/rleg1.json").read_text())["cell"]
    check(
        "a path recorded through the symlink is rewritten, keeping its prefix",
        moved == f"{link}/inference/tools/llmb-k8s/results/.sweeps/rc1/legs/rleg1",
        moved,
    )

print("\n-- 5. llmb-k8s moves the state before the verb, and finds the profile without init --")
with tempfile.TemporaryDirectory() as td:
    td = Path(td).resolve()
    repo = td / "repo"
    old = old_layout(repo)
    tk = repo / "inference" / "tools" / "llmb-k8s"
    shutil.copytree(SCRIPTS, tk / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    env = {**os.environ, "KUBECONFIG": str(td / "none")}
    cmd = [sys.executable, str(tk / "scripts" / "llmb-k8s"), "profile", "validate", "--cluster", "qa", "--fast"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    check(
        "the first command moves the state, then validates the moved profile",
        "moved per-user state" in r.stderr and "required vars present" in r.stdout and "no profile" not in r.stdout,
        f"rc={r.returncode} out={r.stdout[-300:]} err={r.stderr[-500:]}",
    )
    check(
        "the profile is moved unchanged",
        (tk / "cluster-profiles" / "qa.env").read_text() == PROFILE
        and not (old / "cluster-profiles" / "qa.env").exists(),
    )
    r2 = subprocess.run(cmd, capture_output=True, text=True, env=env)
    check(
        "the next command moves nothing",
        "moved per-user state" not in r2.stderr and "required vars present" in r2.stdout,
        r2.stderr[-300:],
    )
    (old / "cluster-profiles").mkdir(parents=True, exist_ok=True)
    (old / "cluster-profiles" / "qa.env").write_text(PROFILE + 'NAMESPACE="other"\n')
    r3 = subprocess.run(cmd, capture_output=True, text=True, env=env)
    check(
        "a different profile re-created in the old folder is named, and the command runs on the moved one",
        r3.returncode == 0
        and str(old / "cluster-profiles" / "qa.env") in r3.stderr
        and "required vars present" in r3.stdout,
        f"rc={r3.returncode} err={r3.stderr[-300:]}",
    )

print(f"\n{'OK' if not fails else 'FAILED: ' + ', '.join(fails)}")
raise SystemExit(1 if fails else 0)
