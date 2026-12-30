# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from llmb_collector.models import load_parsed
from llmb_collector.parsers import HostnamectlInfo, parse_stdout
from llmb_collector.parsers.hostnamectl import parse_hostnamectl

FIXTURES = Path(__file__).parent / "fixtures" / "stdout" / "hostnamectl"


def test_parse_hostnamectl_dgx_h100():
    info = parse_hostnamectl((FIXTURES / "dgx-h100.json").read_text())
    assert info == HostnamectlInfo(
        hostname="node-001",
        chassis="server",
        hardware_vendor="NVIDIA",
        hardware_model="DGXH100",
        kernel_name="Linux",
        kernel_release="5.15.0-88-generic",
        kernel_version="#98-Ubuntu SMP Mon Oct 2 15:18:56 UTC 2023",
        os_pretty_name="Ubuntu 22.04.3 LTS",
    )


def test_parse_hostnamectl_reads_firmware_fields():
    info = parse_hostnamectl((FIXTURES / "workstation.json").read_text())
    assert info.firmware_vendor == "Dell Inc."
    assert info.firmware_version == "1.13.1"
    assert info.chassis == "laptop"
    assert info.os_pretty_name == "Ubuntu 26.04.1 LTS"


def test_parse_hostnamectl_drops_machine_identifiers():
    dumped = parse_hostnamectl((FIXTURES / "workstation.json").read_text())
    assert "0" * 32 not in dumped.model_dump_json()


def test_parse_hostnamectl_treats_null_as_unset():
    info = parse_hostnamectl(json.dumps({"Hostname": "node-001", "Chassis": None}))
    assert info.hostname == "node-001"
    assert info.chassis is None


@pytest.mark.parametrize(
    ("stdout", "message"),
    [
        ("Failed to query system properties", "stdout is not JSON"),
        ('{"MachineID": "abc"}', "no hostnamectl fields found"),
    ],
)
def test_parse_hostnamectl_rejects_bad_output(stdout, message):
    with pytest.raises(ValueError, match=message):
        parse_hostnamectl(stdout)


def test_parse_hostnamectl_rejects_wrong_json_type():
    with pytest.raises(TypeError, match="expected a JSON object, got str"):
        parse_hostnamectl('"node-001"')


def test_hostnamectl_info_round_trips_through_load_parsed():
    info = parse_stdout("hostnamectl", (FIXTURES / "dgx-h100.json").read_text())
    assert isinstance(info, HostnamectlInfo)
    assert load_parsed(json.loads(info.model_dump_json())) == info
