# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from llmb_collector.models import load_parsed
from llmb_collector.parsers import DpkgStatusInfo, parse_stdout
from llmb_collector.parsers.dpkg_status import parse_dpkg_status

FIXTURES = Path(__file__).parent / "fixtures" / "stdout" / "dpkg_status"


def test_parse_dpkg_status_libc6():
    info = parse_dpkg_status((FIXTURES / "libc6.txt").read_text())
    assert info == DpkgStatusInfo(
        package="libc6",
        status="install ok installed",
        version="2.43-2ubuntu2.4",
        architecture="amd64",
        source="glibc",
        installed_size_kib=5798,
    )


def test_parse_dpkg_status_keeps_first_package_record():
    stdout = (
        "Package: libnccl2\nStatus: install ok installed\nVersion: 2.21.5-1+cuda12.4\n"
        "Description: NVIDIA Collective Communication Library (NCCL) Runtime\n"
        " NCCL (pronounced Nickel) is a stand-alone library.\n"
        "\n"
        "Package: libnccl-dev\nVersion: 2.21.5-1+cuda12.4\n"
    )
    info = parse_dpkg_status(stdout)
    assert info.package == "libnccl2"
    assert info.version == "2.21.5-1+cuda12.4"
    assert info.architecture is None
    assert info.installed_size_kib is None


@pytest.mark.parametrize(
    "stdout",
    [
        "",
        "dpkg-query: package 'libnccl2' is not installed\n",
        "Status: install ok installed\n",
    ],
)
def test_parse_dpkg_status_rejects_bad_output(stdout):
    with pytest.raises(ValueError, match="no Package field found"):
        parse_dpkg_status(stdout)


def test_dpkg_status_info_round_trips_through_load_parsed():
    info = parse_stdout("dpkg_status", (FIXTURES / "libc6.txt").read_text())
    assert isinstance(info, DpkgStatusInfo)
    assert load_parsed(json.loads(info.model_dump_json())) == info
