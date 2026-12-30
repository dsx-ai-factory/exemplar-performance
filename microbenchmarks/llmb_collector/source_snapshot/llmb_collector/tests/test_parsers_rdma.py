# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from llmb_collector.models import load_parsed
from llmb_collector.parsers import (
    RdmaDev,
    RdmaDevInfo,
    RdmaLink,
    RdmaLinkInfo,
    RdmaStatisticInfo,
    parse_stdout,
)
from llmb_collector.parsers.rdma import (
    parse_rdma_dev,
    parse_rdma_link,
    parse_rdma_statistic,
)

FIXTURES = Path(__file__).parent / "fixtures" / "stdout"


def _fixture(tool: str) -> str:
    return (FIXTURES / tool / "dgx-h100.txt").read_text()


def test_parse_rdma_link_dgx_h100():
    info = parse_rdma_link(_fixture("rdma_link"))
    assert len(info.links) == 12
    assert info.links[0] == RdmaLink(device="mlx5_0", port=1, state="ACTIVE", physical_state="LINK_UP")
    assert info.links[2] == RdmaLink(
        device="mlx5_2",
        port=1,
        state="DOWN",
        physical_state="DISABLED",
        netdev="enp41s0f1np1",
    )


def test_parse_rdma_link_drops_subnet_prefix_and_lids():
    stdout = (
        "link mlx5_0/1 subnet_prefix fe80:0000:0000:0000 lid 2437 sm_lid 24 lmc 0 "
        "state ACTIVE physical_state LINK_UP \n"
    )
    dumped = parse_rdma_link(stdout).model_dump_json()
    assert "fe80" not in dumped
    assert "2437" not in dumped


def test_parse_rdma_link_reads_multi_port_devices():
    stdout = "link mlx5_0/1 state ACTIVE\nlink mlx5_0/2 state DOWN\n"
    assert [(link.port, link.state) for link in parse_rdma_link(stdout).links] == [
        (1, "ACTIVE"),
        (2, "DOWN"),
    ]


@pytest.mark.parametrize(
    ("stdout", "message"),
    [
        ("", "no rdma link lines found"),
        ('Object "link" is unknown\n', "no rdma link lines found"),
        ("link mlx5_0 state ACTIVE\n", "unexpected rdma link name 'mlx5_0'"),
        ("link mlx5_0/1 state\n", "unpaired rdma attribute 'state'"),
    ],
)
def test_parse_rdma_link_rejects_bad_output(stdout, message):
    with pytest.raises(ValueError, match=message):
        parse_rdma_link(stdout)


def test_parse_rdma_dev_dgx_h100():
    info = parse_rdma_dev(_fixture("rdma_dev"))
    assert len(info.devices) == 12
    assert info.devices[0] == RdmaDev(index=0, name="mlx5_0", node_type="ca", fw="28.36.2050")
    assert info.devices[-1].name == "mlx5_11"
    assert "guid" not in info.model_dump_json()


@pytest.mark.parametrize(
    ("stdout", "message"),
    [
        ("", "no rdma dev lines found"),
        ("mlx5_0: node_type ca\n", "no rdma dev lines found"),
        ("0: mlx5_0: node_type\n", "unpaired rdma attribute 'node_type'"),
    ],
)
def test_parse_rdma_dev_rejects_bad_output(stdout, message):
    with pytest.raises(ValueError, match=message):
        parse_rdma_dev(stdout)


def test_parse_rdma_statistic_dgx_h100():
    info = parse_rdma_statistic(_fixture("rdma_statistic"))
    assert len(info.links) == 12
    first = info.links[0]
    assert (first.device, first.port) == ("mlx5_0", 1)
    assert first.counters["rx_write_requests"] == -1
    assert first.counters["out_of_sequence"] == 188
    assert first.counters["local_ack_timeout_err"] == 2046
    assert "np_cnp_sent" not in first.counters
    assert info.links[2].counters["np_cnp_sent"] == 0


def test_parse_rdma_statistic_skips_non_integer_values():
    stdout = "link mlx5_0/1 out_of_buffer 0 mode auto\n"
    (link,) = parse_rdma_statistic(stdout).links
    assert link.counters == {"out_of_buffer": 0}


@pytest.mark.parametrize(
    ("stdout", "message"),
    [
        ("", "no rdma link lines found"),
        ("link mlx5_0/1 out_of_buffer\n", "unpaired rdma attribute 'out_of_buffer'"),
    ],
)
def test_parse_rdma_statistic_rejects_bad_output(stdout, message):
    with pytest.raises(ValueError, match=message):
        parse_rdma_statistic(stdout)


@pytest.mark.parametrize(
    ("parser", "model"),
    [
        ("rdma_link", RdmaLinkInfo),
        ("rdma_dev", RdmaDevInfo),
        ("rdma_statistic", RdmaStatisticInfo),
    ],
)
def test_rdma_info_round_trips_through_load_parsed(parser, model):
    info = parse_stdout(parser, _fixture(parser))
    assert isinstance(info, model)
    assert load_parsed(json.loads(info.model_dump_json())) == info
