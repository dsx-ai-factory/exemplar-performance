# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from llmb_collector.models import load_parsed
from llmb_collector.parsers import IbvDevice, IbvDevinfoInfo, IbvPort, parse_stdout
from llmb_collector.parsers.ibv_devinfo import parse_ibv_devinfo

FIXTURES = Path(__file__).parent / "fixtures" / "stdout" / "ibv_devinfo"

TWO_PORT_DEVICE = """\
hca_id:\tmlx5_0
\ttransport:\t\t\tInfiniBand (0)
\tfw_ver:\t\t\t\t20.31.1014
\tnode_guid:\t\t\t0000:0000:0000:0001
\tphys_port_cnt:\t\t\t2
\t\tport:\t1
\t\t\tstate:\t\t\tPORT_ACTIVE (4)
\t\t\tmax_mtu:\t\t4096 (5)
\t\t\tactive_mtu:\t\t4096 (5)
\t\t\tlink_layer:\t\tInfiniBand
\t\tport:\t2
\t\t\tstate:\t\t\tPORT_DOWN (1)
\t\t\tmax_mtu:\t\t4096 (5)
\t\t\tactive_mtu:\t\t1024 (3)
\t\t\tlink_layer:\t\tEthernet
\t\t\tGID[  0]:\t\tfe80:0000:0000:0000:0000:0000:0000:0001, RoCE v2
"""


def test_parse_ibv_devinfo_dgx_h100():
    info = parse_ibv_devinfo((FIXTURES / "dgx-h100.txt").read_text())
    assert len(info.devices) == 12
    assert info.devices[0] == IbvDevice(
        hca_id="mlx5_0",
        transport="InfiniBand",
        fw_ver="28.36.2050",
        vendor_id="0x02c9",
        vendor_part_id=4129,
        hw_ver="0x0",
        board_id="MT_0000000891",
        phys_port_cnt=1,
        ports=[
            IbvPort(
                port=1,
                state="PORT_ACTIVE",
                max_mtu=4096,
                active_mtu=4096,
                link_layer="InfiniBand",
            )
        ],
    )
    ethernet = info.devices[2].ports[0]
    assert (ethernet.state, ethernet.active_mtu, ethernet.link_layer) == (
        "PORT_DOWN",
        1024,
        "Ethernet",
    )


def test_parse_ibv_devinfo_verbose_adds_limits_and_link_details():
    info = parse_ibv_devinfo((FIXTURES / "dgx-h100-verbose.txt").read_text())
    assert len(info.devices) == 12
    device = info.devices[0]
    assert (device.max_qp, device.max_cq, device.max_mr) == (131072, 16777216, 16777216)
    assert (device.max_pd, device.max_srq, device.num_comp_vectors) == (
        8388608,
        8388608,
        63,
    )
    port = device.ports[0]
    assert (port.active_width, port.active_speed, port.phys_state) == (
        "4X",
        "100.0 Gbps",
        "LINK_UP",
    )
    assert info.devices[2].ports[0].phys_state == "DISABLED"


def test_parse_ibv_devinfo_verbose_matches_plain_fields():
    plain = parse_ibv_devinfo((FIXTURES / "dgx-h100.txt").read_text())
    verbose = parse_ibv_devinfo((FIXTURES / "dgx-h100-verbose.txt").read_text())
    for short, full in zip(plain.devices, verbose.devices, strict=True):
        assert (
            full.model_copy(
                update=dict.fromkeys(("max_qp", "max_cq", "max_mr", "max_pd", "max_srq", "num_comp_vectors"))
                | {
                    "ports": [
                        port.model_copy(
                            update={
                                "active_width": None,
                                "active_speed": None,
                                "phys_state": None,
                            }
                        )
                        for port in full.ports
                    ]
                }
            )
            == short
        )


def test_parse_ibv_devinfo_keeps_ports_with_their_device():
    (device,) = parse_ibv_devinfo(TWO_PORT_DEVICE).devices
    assert device.phys_port_cnt == 2
    assert [(port.port, port.state, port.link_layer) for port in device.ports] == [
        (1, "PORT_ACTIVE", "InfiniBand"),
        (2, "PORT_DOWN", "Ethernet"),
    ]


def test_parse_ibv_devinfo_drops_guids_and_gids():
    dumped = parse_ibv_devinfo(TWO_PORT_DEVICE).model_dump_json()
    assert "guid" not in dumped.lower()
    assert "fe80" not in dumped
    assert "0000:0000:0000:0001" not in dumped


@pytest.mark.parametrize(
    "stdout",
    ["", "No IB devices found\n", "\ttransport:\t\t\tInfiniBand (0)\n"],
)
def test_parse_ibv_devinfo_rejects_bad_output(stdout):
    with pytest.raises(ValueError, match="no ibv_devinfo device found"):
        parse_ibv_devinfo(stdout)


def test_parse_ibv_devinfo_rejects_empty_hca_id():
    with pytest.raises(ValueError, match="hca_id has no value"):
        parse_ibv_devinfo("hca_id:\n")


def test_ibv_devinfo_info_round_trips_through_load_parsed():
    info = parse_stdout("ibv_devinfo", (FIXTURES / "dgx-h100-verbose.txt").read_text())
    assert isinstance(info, IbvDevinfoInfo)
    assert load_parsed(json.loads(info.model_dump_json())) == info
