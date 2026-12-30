# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from llmb_collector.parsers._values import strip_unit, to_float, to_int, to_text


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("  ST512  ", "ST512"),
        (1.5, "1.5"),
    ],
)
def test_to_text(value, expected):
    assert to_text(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("224", 224),
        (" 56\n", 56),
        (8, 8),
        (None, None),
        ("", None),
        ("-", None),
        ("N/A", None),
        ("-1", None),
        ("1.5", None),
        ("²", None),
    ],
)
def test_to_int(value, expected):
    assert to_int(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("700.00", 700.0),
        (" 15 ", 15.0),
        ("-8", -8.0),
        (None, None),
        ("N/A", None),
        ("nan", None),
        ("inf", None),
    ],
)
def test_to_float(value, expected):
    assert to_float(value) == expected


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        ("81559 MiB", "MiB", "81559"),
        ("16x", "x", "16"),
        ("700.00 W", "W", "700.00"),
        ("700.00 W", "MiB", None),
        ("MiB", "MiB", None),
        (None, "W", None),
    ],
)
def test_strip_unit(value, unit, expected):
    assert strip_unit(value, unit) == expected
