# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from llmb_collector.models import load_parsed
from llmb_collector.parsers import LscpuInfo, parse_stdout
from llmb_collector.parsers.lscpu import parse_lscpu

FIXTURES = Path(__file__).parent / "fixtures" / "stdout" / "lscpu"


def _lscpu(*entries: dict) -> str:
    return json.dumps({"lscpu": list(entries)})


def test_parse_lscpu_dgx_h100():
    info = parse_lscpu((FIXTURES / "dgx-h100.json").read_text())
    assert info.architecture == "x86_64"
    assert info.vendor_id == "GenuineIntel"
    assert info.model_name == "Intel(R) Xeon(R) Platinum 8480C"
    assert info.cpus == 224
    assert info.threads_per_core == 2
    assert info.cores_per_socket == 56
    assert info.sockets == 2
    assert info.numa_nodes == 2
    assert info.numa_node_cpus == {0: "0-55,112-167", 1: "56-111,168-223"}
    assert "avx512f" in info.flags
    assert "amx_tile" in info.flags


def test_parse_lscpu_workstation():
    info = parse_lscpu((FIXTURES / "workstation.json").read_text())
    assert info.model_name == "Intel(R) Core(TM) Ultra 7 265H"
    assert info.cpus == 16
    assert info.threads_per_core == 1
    assert info.sockets == 1
    assert info.numa_node_cpus == {0: "0-15"}


def test_parse_lscpu_flattens_nested_children():
    stdout = _lscpu(
        {"field": "Architecture:", "data": "aarch64"},
        {
            "field": "Vendor ID:",
            "data": "ARM",
            "children": [
                {"field": "Model name:", "data": "Neoverse-V2"},
                {
                    "field": "Socket(s):",
                    "data": "1",
                    "children": [{"field": "Core(s) per socket:", "data": "72"}],
                },
            ],
        },
    )
    info = parse_lscpu(stdout)
    assert info.architecture == "aarch64"
    assert info.vendor_id == "ARM"
    assert info.model_name == "Neoverse-V2"
    assert info.sockets == 1
    assert info.cores_per_socket == 72


def test_parse_lscpu_keeps_first_value_of_repeated_field():
    stdout = _lscpu(
        {"field": "Model name:", "data": "Neoverse-V2"},
        {"field": "Model name:", "data": "Cortex-A78"},
    )
    assert parse_lscpu(stdout).model_name == "Neoverse-V2"


def test_parse_lscpu_leaves_non_numeric_counts_unset():
    stdout = _lscpu(
        {"field": "CPU(s):", "data": "-"},
        {"field": "Socket(s):", "data": "2"},
    )
    info = parse_lscpu(stdout)
    assert info.cpus is None
    assert info.sockets == 2
    assert info.flags == []


@pytest.mark.parametrize(
    ("stdout", "message"),
    [
        ("lscpu: failed", "stdout is not JSON"),
        ("{}", "no lscpu fields found"),
        ('{"lscpu": []}', "no lscpu fields found"),
        ('{"lscpu": [{}]}', "no known lscpu fields found"),
        (
            _lscpu(
                {"field": "Architektur:", "data": "x86_64"},
                {"field": "Modellname:", "data": "Intel(R) Xeon(R)"},
            ),
            "no known lscpu fields found",
        ),
    ],
)
def test_parse_lscpu_rejects_bad_output(stdout, message):
    with pytest.raises(ValueError, match=message):
        parse_lscpu(stdout)


@pytest.mark.parametrize(
    ("stdout", "message"),
    [
        ("[]", "expected a JSON object, got list"),
        ('{"lscpu": {}}', "expected an lscpu list, got dict"),
        ('{"lscpu": ["x"]}', "expected an lscpu entry object, got str"),
    ],
)
def test_parse_lscpu_rejects_wrong_json_type(stdout, message):
    with pytest.raises(TypeError, match=message):
        parse_lscpu(stdout)


def test_lscpu_info_round_trips_through_load_parsed():
    info = parse_stdout("lscpu", (FIXTURES / "dgx-h100.json").read_text())
    assert isinstance(info, LscpuInfo)
    assert load_parsed(json.loads(info.model_dump_json())) == info
