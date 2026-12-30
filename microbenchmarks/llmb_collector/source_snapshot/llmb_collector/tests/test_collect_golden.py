# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pin collector output byte-for-byte for a fixed, mocked run."""

import subprocess
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import yaml
from llmb_collector.collect import CollectConfig, _serialize, collect, collect_report
from llmb_collector.models import CollectReportV2
from llmb_collector.parsers.version import VersionInfo

GOLDEN_DIR = Path(__file__).parent / "fixtures" / "golden"
FIXED_NOW = datetime(2026, 10, 31, 20, 50, 3, 893253, tzinfo=UTC)
FIXED_ENV = {
    "CUDA_VISIBLE_DEVICES": "0,1",
    "PATH": "/usr/bin",
    "SLURM_JOB_ID": "123456",
    "SLURM_JOB_TOKEN": "not-a-real-token",
}


class _FixedDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return FIXED_NOW


def _fake_run(cmd, **_kwargs):
    if cmd[0] == "nvidia-smi":
        raise FileNotFoundError(2, "No such file or directory", "nvidia-smi")
    if cmd[0] == "lscpu":
        return subprocess.CompletedProcess(cmd, 0, '{"lscpu": [{"field": "CPU(s):", "data": "8"}]}\n', "")
    if cmd[0] == "dpkg":
        return subprocess.CompletedProcess(cmd, 1, "", "dpkg-query: package 'libnccl2' is not installed\n")
    return subprocess.CompletedProcess(cmd, 0, f"output of {' '.join(cmd)}\n\tsecond line\n", "")


def _fake_run_v2(cmd, **kwargs):
    if cmd[0] == "sinfo":
        return subprocess.CompletedProcess(cmd, 0, "slurm 23.02.5\n", "")
    return _fake_run(cmd, **kwargs)


def golden_data(version: int = 1) -> dict:
    config = CollectConfig(host=True, network=True, container=True, env=True)
    fake_run = _fake_run if version == 1 else _fake_run_v2
    with (
        patch("llmb_collector.collect.subprocess.run", side_effect=fake_run),
        patch("llmb_collector.collect.datetime", _FixedDatetime),
        patch("llmb_collector.collect.time", Mock(monotonic=Mock(return_value=100.0))),
        patch.dict("os.environ", FIXED_ENV, clear=True),
    ):
        if version == 1:
            return collect(config)
        return collect_report(config, version=2).model_dump()


@pytest.mark.parametrize(
    ("fmt", "compact", "filename"),
    [
        ("json", True, "collect.compact.json"),
        ("json", False, "collect.json"),
        ("yaml", True, "collect.yaml"),
        ("text", True, "collect.txt"),
    ],
)
def test_collect_output_matches_golden(fmt, compact, filename):
    expected = (GOLDEN_DIR / filename).read_text()
    assert _serialize(golden_data(), fmt, compact) == expected


def test_collect_v2_output_matches_golden():
    expected = (GOLDEN_DIR / "collect.v2.json").read_text()
    assert _serialize(golden_data(version=2), "json", compact=False) == expected
    report = CollectReportV2.model_validate_json(expected)
    sinfo = report.system.domains["software"].commands["sinfo_version"]
    assert sinfo.parsed == VersionInfo(name="slurm", version="23.02.5")


@pytest.mark.parametrize(
    "stdout",
    [
        "GPU 0\t\tH100\n",
        "Driver Version     : 570.86   \n  CUDA Version : 12.8\n",
        "windows\r\nline\r\n",
        "bell \x07 and escape \x1b[0m\n",
        "  leading spaces\nsecond\n",
        "no newline at end",
    ],
)
def test_collect_v2_yaml_keeps_stdout_exactly(stdout):
    data = golden_data(version=2)
    data["system"]["domains"]["cpu"]["commands"]["lscpu"]["stdout"] = stdout
    text = _serialize(data, "yaml", compact=False)
    loaded = yaml.safe_load(text)
    assert loaded["system"]["domains"]["cpu"]["commands"]["lscpu"]["stdout"] == stdout


def test_collect_v2_yaml_uses_literal_blocks_for_plain_multiline_stdout():
    data = golden_data(version=2)
    data["system"]["domains"]["cpu"]["commands"]["lscpu"]["stdout"] = "line one\nline two\n"
    assert "stdout: |\n" in _serialize(data, "yaml", compact=False)


def test_collect_v2_yaml_loads_back_into_report():
    text = _serialize(golden_data(version=2), "yaml", compact=True)
    report = CollectReportV2.model_validate(yaml.safe_load(text))
    lscpu = report.system.domains["cpu"].commands["lscpu"]
    assert lscpu.stdout == '{"lscpu": [{"field": "CPU(s):", "data": "8"}]}\n'
    sinfo = report.system.domains["software"].commands["sinfo_version"]
    assert sinfo.parsed == VersionInfo(name="slurm", version="23.02.5")
