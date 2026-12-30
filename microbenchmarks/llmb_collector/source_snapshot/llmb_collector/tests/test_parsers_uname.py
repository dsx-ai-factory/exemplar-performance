# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from llmb_collector.models import load_parsed
from llmb_collector.parsers import UnameInfo, parse_stdout
from llmb_collector.parsers.uname import parse_uname

FIXTURES = Path(__file__).parent / "fixtures" / "stdout" / "uname"


@pytest.mark.parametrize(
    ("fixture", "expected"),
    [
        (
            "workstation.txt",
            UnameInfo(
                kernel_name="Linux",
                kernel_release="7.0.0-43-generic",
                kernel_version="#43-Ubuntu SMP PREEMPT_DYNAMIC Fri Oct 23 13:25:25 UTC 2026",
                machine="x86_64",
            ),
        ),
        (
            "grace-aarch64.txt",
            UnameInfo(
                kernel_name="Linux",
                kernel_release="6.8.0-1015-nvidia-64k",
                kernel_version="#16-Ubuntu SMP PREEMPT_DYNAMIC Fri Sep 13 12:21:04 UTC 2024",
                machine="aarch64",
            ),
        ),
    ],
)
def test_parse_uname_real_output(fixture, expected):
    assert parse_uname((FIXTURES / fixture).read_text()) == expected


def test_parse_uname_keeps_a_one_word_version():
    info = parse_uname("Linux 6.1.0 #1 x86_64\n")
    assert info.kernel_version == "#1"
    assert info.machine == "x86_64"


@pytest.mark.parametrize(
    ("stdout", "message"),
    [
        ("", "expected one uname line, got 0"),
        (
            "Linux 6.1.0 #1 x86_64\nLinux 6.1.0 #1 x86_64\n",
            "expected one uname line, got 2",
        ),
        ("Linux 6.1.0 x86_64\n", "expected kernel name, release, version and machine"),
    ],
)
def test_parse_uname_rejects_bad_output(stdout, message):
    with pytest.raises(ValueError, match=message):
        parse_uname(stdout)


def test_uname_info_round_trips_through_load_parsed():
    info = parse_stdout("uname", (FIXTURES / "workstation.txt").read_text())
    assert isinstance(info, UnameInfo)
    assert load_parsed(json.loads(info.model_dump_json())) == info
