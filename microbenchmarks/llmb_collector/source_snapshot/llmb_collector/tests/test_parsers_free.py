# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from llmb_collector.models import load_parsed
from llmb_collector.parsers import FreeInfo, MemoryUsage, parse_stdout
from llmb_collector.parsers.free import parse_free

FIXTURES = Path(__file__).parent / "fixtures" / "stdout" / "free"

OLD_PROCPS = """\
             total       used       free     shared    buffers     cached
Mem:          7983       7714        268          0        161       5626
-/+ buffers/cache:       1926       6056
Swap:         2047          0       2047
"""


def test_parse_free_dgx_h100():
    info = parse_free((FIXTURES / "dgx-h100.txt").read_text())
    assert info.memory == MemoryUsage(
        total="2.1T",
        used="23G",
        free="2.0T",
        shared="538M",
        buff_cache="2.3G",
        available="2.0T",
    )
    assert info.swap == MemoryUsage(total="0B", used="0B", free="0B")


def test_parse_free_workstation():
    info = parse_free((FIXTURES / "workstation.txt").read_text())
    assert info.memory.total == "65G"
    assert info.memory.available == "11G"
    assert info.swap is not None
    assert info.swap.used == "8.5G"
    assert info.swap.free == "114M"


def test_parse_free_reads_older_procps_columns():
    info = parse_free(OLD_PROCPS)
    assert info.memory == MemoryUsage(
        total="7983",
        used="7714",
        free="268",
        shared="0",
        buffers="161",
        cache="5626",
    )
    assert info.swap == MemoryUsage(total="2047", used="0", free="2047")


def test_parse_free_without_swap_row():
    stdout = "      total  used  free\nMem:    65G  54G  2.7G\n"
    assert parse_free(stdout).swap is None


@pytest.mark.parametrize(
    ("stdout", "message"),
    [
        ("", "no free header line found"),
        ("Mem:  65G  54G\n", "no free header line found"),
        ("      total  used\nSwap:  8.6G  8.5G\n", "no Mem: row found"),
        ("      total  used  free\nMem:  65G\n", "incomplete Mem: row"),
        ("      total  used\nMem:  65G  54G\n", "incomplete Mem: row"),
        (
            "      total  used  free\nMem:  65G  54G  2.7G\nSwap:  8.6G\n",
            "incomplete Swap: row",
        ),
    ],
)
def test_parse_free_rejects_bad_output(stdout, message):
    with pytest.raises(ValueError, match=message):
        parse_free(stdout)


def test_free_info_round_trips_through_load_parsed():
    info = parse_stdout("free", (FIXTURES / "dgx-h100.txt").read_text())
    assert isinstance(info, FreeInfo)
    assert load_parsed(json.loads(info.model_dump_json())) == info
