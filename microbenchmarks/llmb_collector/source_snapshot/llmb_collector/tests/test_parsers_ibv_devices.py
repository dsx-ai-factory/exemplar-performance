# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from llmb_collector.models import load_parsed
from llmb_collector.parsers import IbvDevicesInfo, parse_stdout
from llmb_collector.parsers.ibv_devices import parse_ibv_devices

FIXTURE = Path(__file__).parent / "fixtures" / "stdout" / "ibv_devices" / "dgx-h100.txt"

HEADER = "    device          \t   node GUID\n    ------          \t----------------\n"


def test_parse_ibv_devices_dgx_h100():
    info = parse_ibv_devices(FIXTURE.read_text())
    assert len(info.devices) == 12
    assert info.devices[:2] == ["mlx5_0", "mlx5_1"]
    assert info.devices[-1] == "mlx5_11"


def test_parse_ibv_devices_drops_guids():
    stdout = HEADER + "    mlx5_0          \t0000000000000001\n"
    info = parse_ibv_devices(stdout)
    assert info.devices == ["mlx5_0"]
    assert "0000000000000001" not in info.model_dump_json()


def test_parse_ibv_devices_header_only_means_no_devices():
    assert parse_ibv_devices(HEADER).devices == []


@pytest.mark.parametrize("stdout", ["", "Failed to get IB devices list: Function not implemented\n"])
def test_parse_ibv_devices_rejects_bad_output(stdout):
    with pytest.raises(ValueError, match="no ibv_devices header found"):
        parse_ibv_devices(stdout)


@pytest.mark.parametrize(
    "row",
    [
        "Failed to get IB devices list\n",
        "    mlx5_0\n",
        "    mlx5_0          \tnot-a-guid\n",
    ],
)
def test_parse_ibv_devices_rejects_malformed_row(row):
    with pytest.raises(ValueError, match="unexpected ibv_devices row"):
        parse_ibv_devices(HEADER + row)


def test_ibv_devices_info_round_trips_through_load_parsed():
    info = parse_stdout("ibv_devices", FIXTURE.read_text())
    assert isinstance(info, IbvDevicesInfo)
    assert load_parsed(json.loads(info.model_dump_json())) == info
