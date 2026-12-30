# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from llmb_collector.models import load_parsed
from llmb_collector.parsers import LsbReleaseInfo, parse_stdout
from llmb_collector.parsers.lsb_release import parse_lsb_release

FIXTURES = Path(__file__).parent / "fixtures" / "stdout" / "lsb_release"


@pytest.mark.parametrize(
    ("fixture", "expected"),
    [
        (
            "dgx-h100.txt",
            LsbReleaseInfo(
                distributor_id="Ubuntu",
                description="Ubuntu 22.04.3 LTS",
                release="22.04",
                codename="jammy",
            ),
        ),
        (
            "workstation.txt",
            LsbReleaseInfo(
                distributor_id="Ubuntu",
                description="Ubuntu 26.04.1 LTS",
                release="26.04",
                codename="resolute",
            ),
        ),
    ],
)
def test_parse_lsb_release_real_output(fixture, expected):
    assert parse_lsb_release((FIXTURES / fixture).read_text()) == expected


def test_parse_lsb_release_ignores_lsb_version_and_unset_fields():
    stdout = "LSB Version:\tcore-11.1.0ubuntu4\nRelease:\tn/a\nCodename:\t\n"
    info = parse_lsb_release(stdout)
    assert info.release == "n/a"
    assert info.codename is None
    assert info.distributor_id is None


@pytest.mark.parametrize(
    "stdout",
    [
        "",
        "No LSB modules are available.\n",
        "LSB Version:\tcore-11.1.0\n",
        "Release:\n",
        "Distributor ID:\t\nRelease:\t \n",
    ],
)
def test_parse_lsb_release_rejects_bad_output(stdout):
    with pytest.raises(ValueError, match="no lsb_release fields found"):
        parse_lsb_release(stdout)


def test_lsb_release_info_round_trips_through_load_parsed():
    info = parse_stdout("lsb_release", (FIXTURES / "dgx-h100.txt").read_text())
    assert isinstance(info, LsbReleaseInfo)
    assert load_parsed(json.loads(info.model_dump_json())) == info
