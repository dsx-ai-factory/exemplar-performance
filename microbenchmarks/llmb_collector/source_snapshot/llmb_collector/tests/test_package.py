# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the public package API and the README's schema v2 examples."""

import importlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

import llmb_collector
from llmb_collector import CollectReportV2

ROOT = Path(__file__).parent.parent
GOLDEN_V2 = Path(__file__).parent / "fixtures" / "golden" / "collect.v2.json"


def _v2_section_blocks(lang: str) -> list[str]:
    readme = (ROOT / "README.md").read_text()
    section = readme.split("## Report schema v2\n", 1)[1].split("\n## ", 1)[0]
    return re.findall(rf"```{lang}\n(.*?)```", section, re.DOTALL)


def test_public_api_names_are_importable():
    for name in llmb_collector.__all__:
        assert getattr(llmb_collector, name) is not None


def _run_module(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "llmb_collector", *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_python_m_runs_the_cli():
    result = _run_module("--help")
    assert result.returncode == 0
    assert result.stdout.startswith("usage: llmb-collector ")


def test_python_m_reports_errors_as_llmb_collector():
    result = _run_module("--no-such-option")
    assert result.returncode == 2
    assert "llmb-collector: error" in result.stderr


def test_importing_main_module_does_not_run_the_cli(capsys):
    importlib.import_module("llmb_collector.__main__")
    assert capsys.readouterr() == ("", "")


def test_readme_v2_example_is_a_valid_report():
    (example,) = _v2_section_blocks("json")
    report = CollectReportV2.model_validate_json(example)
    sinfo = report.system.domains["software"].commands["sinfo_version"]
    assert sinfo.parsed.version == "23.02.5"


def test_readme_v2_snippet_runs_against_golden_report(tmp_path, monkeypatch, capsys):
    (snippet,) = _v2_section_blocks("python")
    shutil.copy(GOLDEN_V2, tmp_path / "report.json")
    monkeypatch.chdir(tmp_path)
    exec(snippet, {})
    assert capsys.readouterr().out == "0 23.02.5\n"
