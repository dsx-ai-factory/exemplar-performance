# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from llmb_collector.models import load_parsed
from llmb_collector.parsers import (
    IbstatCa,
    IbstatInfo,
    IbstatListInfo,
    IbstatPort,
    parse_stdout,
)
from llmb_collector.parsers.ibstat import parse_ibstat, parse_ibstat_list

FIXTURES = Path(__file__).parent / "fixtures" / "stdout"

TWO_PORT_CA = """\
CA 'mlx5_0'
\tCA type: MT4123
\tNumber of ports: 2
\tFirmware version: 20.31.1014
\tHardware version: 0
\tNode GUID: 0x0000000000000001
\tPort 1:
\t\tState: Active
\t\tPhysical state: LinkUp
\t\tRate: 200
\t\tLink layer: InfiniBand
\tPort 2:
\t\tState: Down
\t\tPhysical state: Disabled
\t\tRate: 10
\t\tLink layer: Ethernet
"""


def test_parse_ibstat_dgx_h100():
    info = parse_ibstat((FIXTURES / "ibstat" / "dgx-h100.txt").read_text())
    assert len(info.cas) == 12
    assert info.cas[0] == IbstatCa(
        name="mlx5_0",
        ca_type="MT4129",
        num_ports=1,
        firmware_version="28.36.2050",
        hardware_version="0",
        ports=[
            IbstatPort(
                port=1,
                state="Active",
                physical_state="LinkUp",
                rate_gbps=400,
                link_layer="InfiniBand",
            )
        ],
    )
    link_layers = {ca.ports[0].link_layer for ca in info.cas}
    assert link_layers == {"InfiniBand", "Ethernet"}


def test_parse_ibstat_keeps_ports_with_their_ca():
    (ca,) = parse_ibstat(TWO_PORT_CA).cas
    assert ca.num_ports == 2
    assert [(port.port, port.state, port.rate_gbps) for port in ca.ports] == [
        (1, "Active", 200),
        (2, "Down", 10),
    ]


def test_parse_ibstat_keeps_fractional_rate():
    stdout = "CA 'mlx5_0'\n\tPort 1:\n\t\tState: Active\n\t\tRate: 2.5\n"
    (port,) = parse_ibstat(stdout).cas[0].ports
    assert port.rate_gbps == 2.5


def test_parse_ibstat_drops_guids():
    dumped = parse_ibstat(TWO_PORT_CA).model_dump_json()
    assert "guid" not in dumped.lower()
    assert "0x0000000000000001" not in dumped


@pytest.mark.parametrize("stdout", ["", "ibstat: command not found\n", "\tState: Active\n"])
def test_parse_ibstat_rejects_bad_output(stdout):
    with pytest.raises(ValueError, match="no ibstat CA found"):
        parse_ibstat(stdout)


def test_ibstat_info_round_trips_through_load_parsed():
    info = parse_stdout("ibstat", (FIXTURES / "ibstat" / "dgx-h100.txt").read_text())
    assert isinstance(info, IbstatInfo)
    assert load_parsed(json.loads(info.model_dump_json())) == info


def test_parse_ibstat_list_dgx_h100():
    info = parse_ibstat_list((FIXTURES / "ibstat_list" / "dgx-h100.txt").read_text())
    assert len(info.cas) == 12
    assert info.cas[:3] == ["mlx5_0", "mlx5_1", "mlx5_10"]


@pytest.mark.parametrize(
    ("stdout", "message"),
    [
        ("", "no CA names found"),
        ("\n\n", "no CA names found"),
        ("mlx5_0\nibstat: unknown option\n", "unexpected ibstat -l line"),
    ],
)
def test_parse_ibstat_list_rejects_bad_output(stdout, message):
    with pytest.raises(ValueError, match=message):
        parse_ibstat_list(stdout)


def test_ibstat_list_info_round_trips_through_load_parsed():
    info = parse_stdout("ibstat_list", "mlx5_0\nmlx5_1\n")
    assert info == IbstatListInfo(cas=["mlx5_0", "mlx5_1"])
    assert load_parsed(json.loads(info.model_dump_json())) == info
