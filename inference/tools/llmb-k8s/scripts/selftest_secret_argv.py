#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa

"""selftest_secret_argv.py — secret values never reach a command line.

  1. install creates its Secrets through a kubectl that records every argv and stdin: no secret value, plain or
     base64, is in any argv, and each value arrives on stdin.
  2. No source, template or doc passes a secret value to kubectl as a command-line argument.

No cluster: kubectl is a recording shim on PATH.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import re
import secrets
import sys
import tempfile
import unittest.mock as mock
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = next(p for p in ROOT.parents if (p / "inference").is_dir())  # the checkout
sys.path.insert(0, str(ROOT / "scripts"))

import install  # noqa: E402

fails: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not ok else ""))
    if not ok:
        fails.append(name)


SHIM = """#!/usr/bin/env python3
import json, sys
args = sys.argv[1:]
data = sys.stdin.read() if args[-2:] == ["-f", "-"] else ""
with open({log!r}, "a") as f:
    f.write(json.dumps({{"argv": args, "stdin": data}}) + "\\n")
if "get" in args:
    sys.stderr.write("Error from server (NotFound)\\n")
    sys.exit(1)
"""


def forms(value: str) -> set[str]:
    """The spellings of a value a Secret manifest may carry."""
    b64 = base64.b64encode
    return {value, b64(value.encode()).decode(), b64(f"$oauthtoken:{value}".encode()).decode()}


def decoded(stdin: str) -> list[str]:
    """Every data value of the Secret on stdin, decoded, with a dockerconfigjson's password pulled out."""
    out = []
    for raw in json.loads(stdin)["data"].values():
        text = base64.b64decode(raw).decode()
        try:
            out += [a["password"] for a in json.loads(text)["auths"].values()]
        except (ValueError, KeyError, TypeError):
            out.append(text)
    return out


print("\n-- 1. install creates Secrets with values on stdin only --")
with tempfile.TemporaryDirectory() as td:
    bindir, log = Path(td) / "bin", Path(td) / "kubectl.log"
    bindir.mkdir()
    (bindir / "kubectl").write_text(SHIM.format(log=str(log)))
    (bindir / "kubectl").chmod(0o755)
    hf, ngc, prompt = (f"selftest-{n}-{secrets.token_hex(8)}" for n in ("hf", "ngc", "prompt"))
    missing = {"hf-token": Path(td) / "absent", "ngc-key": Path(td) / "absent"}
    env = {"PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}", "HF_TOKEN": hf, "NGC_API_KEY": ngc}
    with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()):
        krun = install.make_krun("selftest-ctx")
        res = install.ensure_prerequisites(
            {"NAMESPACE": "bench", "HF_SECRET": "hf", "IMAGE_PULL_SECRET": "ngc"},
            {},
            "c",
            krun=krun,
            interactive=False,
            cred_files=missing,
        )
        with mock.patch("getpass.getpass", return_value=prompt):
            install.create_secret_interactive("bench", "hf2", "hf-token", "HF token", krun=krun)
    calls = [json.loads(ln) for ln in log.read_text().splitlines()]
    creates = [c for c in calls if c["argv"][-3:] == ["create", "-f", "-"]]
    check(
        "ensure_prerequisites creates the namespace and both Secrets",
        [r[0] for r in res] == ["created", "created", "created"] and len(creates) == 3,
        str([r[0] for r in res]),
    )
    leaked = sorted({v for c in calls for a in c["argv"] for s in (hf, ngc, prompt) for v in forms(s) if v in a})
    check("no secret value, plain or base64, in any kubectl argv", not leaked, f"{len(leaked)} leaked")
    on_stdin = [v for c in creates for v in decoded(c["stdin"])]
    check("each value reaches kubectl on stdin", sorted(on_stdin) == sorted([hf, ngc, prompt]))


print("\n-- 2. no secret value passed to kubectl as a command-line argument --")
# A secret value is passed through a pipe or a file, never as an argument; these are the argument forms.
ARGV_SECRET = [
    (re.compile(r"--from-literal\b"), "kubectl --from-literal: create the Secret from stdin or --from-file"),
    (re.compile(r"--docker-password\b"), "kubectl --docker-password: create the Secret from stdin or --from-file"),
]
ROOTS = [ROOT, REPO / "inference" / "kubernetes"]
SUFFIXES = {".py", ".sh", ".j2", ".yaml", ".md", ".bash", ".example"}
SKIP_PARTS = {"__pycache__", "tests", "testdata", "fixtures", "results", ".selftest-runtime", ".tasktrace-build"}
hits = []
for root in ROOTS:
    for path in sorted(root.rglob("*")):
        if path.suffix not in SUFFIXES or SKIP_PARTS & set(path.parts) or path.name.startswith("selftest_"):
            continue
        rel = str(path.relative_to(REPO))
        for n, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
            for rx, why in ARGV_SECRET:
                if rx.search(line):
                    hits.append(f"{rel}:{n}: {why}")
for h in hits:
    print(f"       {h}")
check("no source, template or doc passes a secret value in argv", not hits, f"{len(hits)} found")

if fails:
    print(f"\nselftest_secret_argv: {len(fails)} FAILED")
    sys.exit(1)
print("\nselftest_secret_argv: all checks passed")
