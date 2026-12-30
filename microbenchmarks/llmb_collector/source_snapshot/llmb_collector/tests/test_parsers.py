# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
from llmb_collector.collect import _run_command
from llmb_collector.models import CommandResult, ParsedOutput, load_parsed
from llmb_collector.parsers import (
    UnknownParserError,
    VersionInfo,
    parse_stdout,
)
from llmb_collector.parsers.version import parse_version

STDOUT_DIR = Path(__file__).parent / "fixtures" / "stdout"


def _stdout(tool: str, name: str) -> str:
    return (STDOUT_DIR / tool / name).read_text()


@pytest.mark.parametrize(
    ("fixture", "expected"),
    [
        ("enroot.txt", VersionInfo(name=None, version="3.4.1")),
        ("sinfo.txt", VersionInfo(name="slurm", version="23.02.5")),
        ("python3.txt", VersionInfo(name="Python", version="3.12.12")),
    ],
)
def test_parse_version_real_output(fixture, expected):
    assert parse_version(_stdout("version", fixture)) == expected


@pytest.mark.parametrize(
    "stdout",
    ["", "\n", "enroot: command not found\n", "Usage: sinfo [OPTIONS]\n"],
)
def test_parse_version_rejects_bad_output(stdout):
    with pytest.raises(ValueError, match="no version string found"):
        parse_version(stdout)


def test_parse_stdout_raises_unknown_parser_error():
    with pytest.raises(UnknownParserError) as excinfo:
        parse_stdout("no_such_parser", "x")
    assert excinfo.value.parser == "no_such_parser"
    assert str(excinfo.value) == (
        "unknown parser 'no_such_parser'; "
        "registered: dmi, dpkg_status, ethtool, free, hostnamectl, ibstat, ibstat_list, "
        "ibv_devices, ibv_devinfo, ip_link, lsb_release, lsblk, lscpu, nvidia_smi, os_release, "
        "rdma_dev, rdma_link, rdma_statistic, uname, version"
    )


def _completed(returncode: int, stdout: str):
    def _run(cmd, **_kwargs):
        return subprocess.CompletedProcess(cmd, returncode, stdout, "")

    return _run


def test_run_command_parses_when_parser_given():
    with patch(
        "llmb_collector.collect.subprocess.run",
        side_effect=_completed(0, "slurm 23.02.5\n"),
    ):
        result = _run_command(["sinfo", "--version"], parser="version")
    assert result.parsed == VersionInfo(name="slurm", version="23.02.5")
    assert result.parse_error is None


@pytest.mark.parametrize(
    ("parser", "expected_lc_all"),
    [("version", "C"), (None, None)],
)
def test_run_command_uses_c_locale_only_when_parsing(parser, expected_lc_all):
    with (
        patch.dict("os.environ", {"LC_ALL": "de_DE.UTF-8", "PATH": "/usr/bin"}),
        patch(
            "llmb_collector.collect.subprocess.run",
            side_effect=_completed(0, "slurm 23.02.5\n"),
        ) as run,
    ):
        _run_command(["sinfo", "--version"], parser=parser)
    env = run.call_args.kwargs["env"]
    if expected_lc_all is None:
        assert env is None
    else:
        assert env["LC_ALL"] == expected_lc_all
        assert env["PATH"] == "/usr/bin"


def test_run_command_records_parse_error():
    with patch("llmb_collector.collect.subprocess.run", side_effect=_completed(0, "garbage\n")):
        result = _run_command(["sinfo", "--version"], parser="version")
    assert result.parsed is None
    assert result.parse_error == "version: no version string found in 'garbage'"


def test_run_command_records_unknown_parser_as_config_error():
    with patch(
        "llmb_collector.collect.subprocess.run",
        side_effect=_completed(0, "slurm 23.02.5\n"),
    ):
        result = _run_command(["sinfo", "--version"], parser="verison")
    assert result.parsed is None
    assert result.parse_error == (
        "config error: unknown parser 'verison'; "
        "registered: dmi, dpkg_status, ethtool, free, hostnamectl, ibstat, ibstat_list, "
        "ibv_devices, ibv_devinfo, ip_link, lsb_release, lsblk, lscpu, nvidia_smi, os_release, "
        "rdma_dev, rdma_link, rdma_statistic, uname, version"
    )


def test_run_command_parses_ethtool_despite_nonzero_exit():
    stdout = "Settings for eth0:\n\tSpeed: 1000Mb/s\n\tLink detected: yes\n"
    with patch("llmb_collector.collect.subprocess.run", side_effect=_completed(123, stdout)):
        result = _run_command(["bash", "-c", "xargs ethtool"], parser="ethtool")
    assert result.returncode == 123
    assert result.parse_error is None
    assert result.parsed.interfaces[0].speed_mbps == 1000


def test_run_command_parses_dmi_despite_missing_files():
    stdout = "/sys/class/dmi/id/sys_vendor:QEMU\n"
    with patch("llmb_collector.collect.subprocess.run", side_effect=_completed(2, stdout)):
        result = _run_command(["grep", "-s", "-H", "."], parser="dmi")
    assert result.returncode == 2
    assert result.parse_error is None
    assert result.parsed.sys_vendor == "QEMU"


@pytest.mark.parametrize(
    ("parser", "returncode", "stdout"),
    [
        ("version", 1, "slurm 23.02.5\n"),
        ("ethtool", 123, "  \n"),
        ("version", 0, ""),
        ("version", 0, "  \n"),
        (None, 0, "slurm 23.02.5\n"),
    ],
)
def test_run_command_skips_parsing(parser, returncode, stdout):
    with patch(
        "llmb_collector.collect.subprocess.run",
        side_effect=_completed(returncode, stdout),
    ):
        result = _run_command(["sinfo", "--version"], parser=parser)
    assert result.parsed is None
    assert result.parse_error is None


def test_parsed_dump_carries_class_name_and_version():
    assert VersionInfo(name="slurm", version="23.02.5").model_dump() == {
        "name": "slurm",
        "version": "23.02.5",
        "class_name": "VersionInfo",
        "class_version": 1,
    }


def test_load_parsed_rebuilds_subclass_from_json():
    original = VersionInfo(name="slurm", version="23.02.5")
    reloaded = load_parsed(json.loads(original.model_dump_json()))
    assert type(reloaded) is VersionInfo
    assert reloaded == original


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"version": "1.0"}, "unknown parsed class_name None"),
        (
            {"class_name": "NoSuchModel", "class_version": 1},
            "unknown parsed class_name",
        ),
        (
            {"class_name": "VersionInfo", "class_version": 99, "version": "1.0"},
            "VersionInfo: unsupported class_version 99",
        ),
        (
            {
                "class_name": "VersionInfo",
                "class_version": 1,
                "version": "1.0",
                "full_version": "1.0",
            },
            "full_version",
        ),
    ],
)
def test_load_parsed_rejects_invalid_data(data, message):
    with pytest.raises(ValueError, match=message):
        load_parsed(data)


def test_command_result_reloads_parsed_from_dict():
    result = CommandResult.model_validate(
        {
            "cmdline": "sinfo --version",
            "parsed": {
                "class_name": "VersionInfo",
                "class_version": 1,
                "name": "slurm",
                "version": "23.02.5",
            },
        }
    )
    assert result.parsed == VersionInfo(name="slurm", version="23.02.5")


def test_duplicate_parsed_class_name_is_rejected():
    with pytest.raises(TypeError, match="Duplicate ParsedOutput class name 'VersionInfo'"):

        class VersionInfo(ParsedOutput):  # noqa: F811
            version: str


def test_parsed_fields_are_excluded_from_v1_dump():
    with patch(
        "llmb_collector.collect.subprocess.run",
        side_effect=_completed(0, "slurm 23.02.5\n"),
    ):
        result = _run_command(["sinfo", "--version"], parser="version")
    assert result.parsed is not None
    assert result.model_dump() == {
        "cmdline": "sinfo --version",
        "returncode": 0,
        "stdout": "slurm 23.02.5\n",
        "stderr": "",
        "exception": None,
    }
