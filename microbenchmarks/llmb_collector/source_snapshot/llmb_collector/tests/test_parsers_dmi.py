# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from llmb_collector.models import load_parsed
from llmb_collector.parsers import DmiInfo, parse_stdout
from llmb_collector.parsers.dmi import parse_dmi

FIXTURES = Path(__file__).parent / "fixtures" / "stdout" / "dmi"


@pytest.mark.parametrize(
    ("fixture", "expected"),
    [
        (
            "workstation.txt",
            DmiInfo(
                sys_vendor="Dell Inc.",
                product_name="Dell Pro Max 14 Premium MA14250",
                product_family="Dell Pro Max Laptops",
                bios_vendor="Dell Inc.",
                bios_version="1.13.1",
                bios_date="08/03/2026",
                chassis_type=10,
                board_vendor="Dell Inc.",
                board_name="06XRHN",
            ),
        ),
        (
            "server-partial.txt",
            DmiInfo(
                sys_vendor="NVIDIA",
                product_name="DGXH100",
                product_version="To Be Filled By O.E.M.",
                bios_vendor="American Megatrends International, LLC.",
                bios_version="1.06.03",
                bios_date="03/21/2024",
                chassis_type=23,
                board_vendor="NVIDIA",
                board_name="DGXH100",
            ),
        ),
    ],
)
def test_parse_dmi_real_output(fixture, expected):
    assert parse_dmi((FIXTURES / fixture).read_text()) == expected


def test_parse_dmi_ignores_unlisted_files_and_keeps_colons_in_values():
    stdout = (
        "/sys/class/dmi/id/product_serial:ABC123\n"
        "/sys/class/dmi/id/product_name:Model: X\n"
        "/sys/class/dmi/id/chassis_type:unknown\n"
        "no separator here\n"
    )
    assert parse_dmi(stdout) == DmiInfo(product_name="Model: X")


@pytest.mark.parametrize(
    "stdout",
    [
        "",
        "\n",
        "/sys/class/dmi/id/product_uuid:1234\n",
        "/sys/class/dmi/id/sys_vendor: \n",
    ],
)
def test_parse_dmi_rejects_bad_output(stdout):
    with pytest.raises(ValueError, match="no DMI fields found"):
        parse_dmi(stdout)


def test_dmi_info_round_trips_through_load_parsed():
    info = parse_stdout("dmi", (FIXTURES / "server-partial.txt").read_text())
    assert isinstance(info, DmiInfo)
    assert load_parsed(json.loads(info.model_dump_json())) == info
