# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from llmb_collector.models import load_parsed
from llmb_collector.parsers import NvidiaGpu, NvidiaSmiInfo, parse_stdout
from llmb_collector.parsers.nvidia_smi import parse_nvidia_smi

FIXTURES = Path(__file__).parent / "fixtures" / "stdout" / "nvidia_smi"

OLDER_DRIVER = """\

==============NVSMI LOG==============

Timestamp                                 : Mon Jan  8 10:00:00 2024
Driver Version                            : 470.223.02
CUDA Version                              : 11.4

Attached GPUs                             : 1
GPU 00000000:07:00.0
    Product Name                          : NVIDIA A100-SXM4-40GB
    FB Memory Usage
        Total                             : 40536 MiB
    Power Readings
        Power Draw                        : 52.34 W
        Power Limit                       : 400.00 W
    Processes
        GPU instance ID                   : N/A
        Process ID                        : 1001
            Name                          : process
        Process ID                        : 1002
            Name                          : process
"""


def _parse(fixture: str) -> NvidiaSmiInfo:
    return parse_nvidia_smi((FIXTURES / fixture).read_text())


def test_parse_nvidia_smi_dgx_h100():
    info = _parse("dgx-h100.txt")
    assert info.driver_version == "535.129.03"
    assert info.cuda_version == "12.2"
    assert info.attached_gpus == 8
    assert [gpu.bus_id for gpu in info.gpus] == [
        "00000000:1B:00.0",
        "00000000:43:00.0",
        "00000000:52:00.0",
        "00000000:61:00.0",
        "00000000:9D:00.0",
        "00000000:C3:00.0",
        "00000000:D1:00.0",
        "00000000:DF:00.0",
    ]
    assert info.gpus[0] == NvidiaGpu(
        bus_id="00000000:1B:00.0",
        product_name="NVIDIA H100 80GB HBM3",
        product_brand="NVIDIA",
        architecture="Hopper",
        vbios_version="96.00.74.00.14",
        persistence_mode="Enabled",
        mig_mode="Disabled",
        ecc_mode="Enabled",
        compute_mode="Default",
        memory_total_mib=81559,
        pcie_generation_max=5,
        pcie_generation_current=5,
        pcie_link_width_max=16,
        pcie_link_width_current=16,
        power_limit_w=700.0,
        max_graphics_clock_mhz=1980,
        max_sm_clock_mhz=1980,
        max_memory_clock_mhz=2619,
        remapped_rows_pending=False,
    )


def test_parse_nvidia_smi_gpus_share_one_configuration():
    gpus = _parse("dgx-h100.txt").gpus
    configs = {gpu.model_dump_json(exclude={"bus_id"}) for gpu in gpus}
    assert len(configs) == 1


def test_parse_nvidia_smi_newer_driver_on_workstation():
    info = _parse("workstation.txt")
    assert info.driver_version == "580.178.04"
    assert info.cuda_version == "13.0"
    (gpu,) = info.gpus
    assert gpu.architecture == "Blackwell"
    assert gpu.memory_total_mib == 8151
    assert gpu.power_limit_w == 15.0
    assert gpu.pcie_link_width_current == 8


def test_parse_nvidia_smi_turns_not_available_into_none():
    (gpu,) = _parse("workstation.txt").gpus
    assert gpu.mig_mode is None
    assert gpu.ecc_mode is None
    assert gpu.remapped_rows_pending is None


def test_parse_nvidia_smi_turns_header_not_available_into_none():
    stdout = (
        "Driver Version                            : 580.65.06\n"
        "CUDA Version                              : N/A\n"
        "Attached GPUs                             : 0\n"
    )
    info = parse_nvidia_smi(stdout)
    assert info.driver_version == "580.65.06"
    assert info.cuda_version is None
    assert info.attached_gpus == 0
    assert info.gpus == []


def test_parse_nvidia_smi_reads_older_power_readings():
    info = parse_nvidia_smi(OLDER_DRIVER)
    (gpu,) = info.gpus
    assert gpu.product_name == "NVIDIA A100-SXM4-40GB"
    assert gpu.memory_total_mib == 40536
    assert gpu.power_limit_w == 400.0
    assert gpu.pcie_generation_max is None


def test_parse_nvidia_smi_drops_identifiers_and_processes():
    for fixture in ("dgx-h100.txt", "workstation.txt"):
        dumped = _parse(fixture).model_dump_json()
        for leaked in ("SERIAL", "GPU-00000000", "0x000000000000", "process", "1005"):
            assert leaked not in dumped, (fixture, leaked)


@pytest.mark.parametrize(
    "stdout",
    [
        "",
        "No devices were found\n",
        "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\n",
    ],
)
def test_parse_nvidia_smi_rejects_bad_output(stdout):
    with pytest.raises(ValueError, match="no nvidia-smi driver version or GPU found"):
        parse_nvidia_smi(stdout)


@pytest.mark.parametrize(
    ("gpu_sections", "message"),
    [
        (0, r"reports 8 GPUs but has 0 GPU section\(s\)"),
        (1, r"reports 8 GPUs but has 1 GPU section\(s\)"),
    ],
)
def test_parse_nvidia_smi_rejects_attached_gpus_mismatch(gpu_sections, message):
    stdout = (
        "Driver Version                            : 580.65.06\n" "Attached GPUs                             : 8\n"
    ) + "GPU 00000000:1B:00.0\n    Product Name : NVIDIA H100 80GB HBM3\n" * gpu_sections
    with pytest.raises(ValueError, match=message):
        parse_nvidia_smi(stdout)


def test_nvidia_smi_info_round_trips_through_load_parsed():
    info = parse_stdout("nvidia_smi", (FIXTURES / "dgx-h100.txt").read_text())
    assert isinstance(info, NvidiaSmiInfo)
    assert load_parsed(json.loads(info.model_dump_json())) == info
