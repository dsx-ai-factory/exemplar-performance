# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from llmb_collector.parsers._text import read_key_values


def test_read_key_values_splits_on_first_colon_and_strips():
    assert read_key_values("Distributor ID:\tUbuntu\nHomepage: https://x/y\n") == {
        "Distributor ID": "Ubuntu",
        "Homepage": "https://x/y",
    }


def test_read_key_values_skips_continuation_and_non_field_lines():
    stdout = "Description: first\n second line\nnot a field\nVersion: 1\n"
    assert read_key_values(stdout) == {"Description": "first", "Version": "1"}


def test_read_key_values_keeps_first_occurrence():
    assert read_key_values("Version: 1\nVersion: 2\n") == {"Version": "1"}


def test_read_key_values_stops_at_blank_line_after_first_record():
    stdout = "\n\nPackage: a\n\nPackage: b\nVersion: 2\n"
    assert read_key_values(stdout) == {"Package": "a"}
