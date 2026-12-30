# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from llmb_collector.models import load_parsed
from llmb_collector.parsers import (
    EthtoolInfo,
    EthtoolInterface,
    IpLink,
    IpLinkInfo,
    parse_stdout,
)
from llmb_collector.parsers.ethtool import parse_ethtool
from llmb_collector.parsers.ip_link import parse_ip_link

FIXTURES = Path(__file__).parent / "fixtures" / "stdout"


def _fixture(tool: str) -> str:
    return (FIXTURES / tool / "dgx-h100.txt").read_text()


def test_parse_ip_link_dgx_h100():
    info = parse_ip_link(_fixture("ip_link"))
    assert len(info.links) == 18
    assert info.links[0] == IpLink(
        index=1,
        name="lo",
        flags=["LOOPBACK", "UP", "LOWER_UP"],
        mtu=65536,
        qdisc="noqueue",
        state="UNKNOWN",
        link_type="loopback",
    )
    eth3 = next(link for link in info.links if link.name == "eth3")
    assert eth3.altnames == ["enp130s0f1", "ens6f1"]
    assert eth3.state == "UP"
    slave = info.links[-1]
    assert slave.master == "bmc-redfish0"
    assert "SLAVE" in slave.flags
    assert {link.link_type for link in info.links} == {
        "loopback",
        "ether",
        "infiniband",
    }


def test_parse_ip_link_drops_addresses():
    dumped = json.dumps(parse_ip_link(_fixture("ip_link")).model_dump())
    assert "02:00:00:00:00" not in dumped
    assert "ff:ff:ff" not in dumped


def test_parse_ip_link_strips_peer_suffix():
    stdout = (
        "7: veth1@if6: <BROADCAST,MULTICAST,UP,LOWER_UP> mtu 1500 qdisc noqueue "
        "master docker0 state UP mode DEFAULT group default\n"
        "    link/ether 02:00:00:00:00:01 brd ff:ff:ff:ff:ff:ff link-netnsid 0\n"
    )
    (link,) = parse_ip_link(stdout).links
    assert link.name == "veth1"
    assert link.master == "docker0"
    assert link.link_type == "ether"


@pytest.mark.parametrize("stdout", ["garbage\n", "    link/ether 02:00:00:00:00:01\n"])
def test_parse_ip_link_rejects_output_without_interfaces(stdout):
    with pytest.raises(ValueError, match="no ip link interfaces found"):
        parse_ip_link(stdout)


def test_parse_ethtool_dgx_h100():
    info = parse_ethtool(_fixture("ethtool"))
    assert len(info.interfaces) == 18
    by_name = {iface.name: iface for iface in info.interfaces}
    assert by_name["ibp94s0"] == EthtoolInterface(
        name="ibp94s0",
        speed_mbps=400000,
        duplex="Full",
        port="Other",
        auto_negotiation=False,
        link_detected=True,
    )
    assert by_name["lo"] == EthtoolInterface(name="lo", link_detected=True)
    assert by_name["eno3"].speed_mbps is None
    assert by_name["eno3"].duplex is None
    assert by_name["eno3"].auto_negotiation is True


def test_parse_ethtool_keeps_first_value_and_skips_stray_lines():
    stdout = (
        "No data available\n"
        "Settings for eth0:\n"
        "\tSpeed: 25000Mb/s\n"
        "\tDuplex: Unknown! (255)\n"
        "\tSpeed: 1Mb/s\n"
        "No data available\n"
    )
    (iface,) = parse_ethtool(stdout).interfaces
    assert iface.speed_mbps == 25000
    assert iface.duplex is None


@pytest.mark.parametrize("stdout", ["No data available\n", "\tSpeed: 1000Mb/s\n"])
def test_parse_ethtool_rejects_output_without_settings(stdout):
    with pytest.raises(ValueError, match="no ethtool settings found"):
        parse_ethtool(stdout)


@pytest.mark.parametrize(
    ("parser", "tool", "model"),
    [("ip_link", "ip_link", IpLinkInfo), ("ethtool", "ethtool", EthtoolInfo)],
)
def test_eth_parsers_round_trip(parser, tool, model):
    parsed = parse_stdout(parser, _fixture(tool))
    assert isinstance(load_parsed(parsed.model_dump(mode="json")), model)
