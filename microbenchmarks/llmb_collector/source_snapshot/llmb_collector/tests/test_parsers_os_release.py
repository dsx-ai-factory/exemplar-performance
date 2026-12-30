# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from llmb_collector.models import load_parsed
from llmb_collector.parsers import OsReleaseInfo, parse_stdout
from llmb_collector.parsers.os_release import parse_os_release

FIXTURES = Path(__file__).parent / "fixtures" / "stdout" / "os_release"


@pytest.mark.parametrize(
    ("fixture", "expected"),
    [
        (
            "ubuntu-workstation.txt",
            OsReleaseInfo(
                id="ubuntu",
                id_like=["debian"],
                name="Ubuntu",
                version="26.04.1 LTS (Resolute Raccoon)",
                version_id="26.04",
                version_codename="resolute",
                pretty_name="Ubuntu 26.04.1 LTS",
            ),
        ),
        (
            "rocky9.txt",
            OsReleaseInfo(
                id="rocky",
                id_like=["rhel", "centos", "fedora"],
                name="Rocky Linux",
                version="9.4 (Blue Onyx)",
                version_id="9.4",
                pretty_name="Rocky Linux 9.4 (Blue Onyx)",
            ),
        ),
    ],
)
def test_parse_os_release_real_output(fixture, expected):
    assert parse_os_release((FIXTURES / fixture).read_text()) == expected


def test_parse_os_release_handles_quoting_comments_and_reassignment():
    stdout = (
        "# comment\n"
        "\n"
        "ID=debian\n"
        "NAME='Debian GNU/Linux'\n"
        'PRETTY_NAME="Debian \\"bookworm\\""\n'
        "VERSION_ID=\n"
        "ID=debian2\n"
        "not a key value line\n"
    )
    assert parse_os_release(stdout) == OsReleaseInfo(
        id="debian2", name="Debian GNU/Linux", pretty_name='Debian "bookworm"'
    )


def test_parse_os_release_empty_reassignment_clears_the_field():
    stdout = 'ID=rocky\nVERSION_ID="9"\nVERSION_ID=""\n'
    assert parse_os_release(stdout) == OsReleaseInfo(id="rocky")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('"Example \\`stable\\`"', "Example `stable`"),
        ('"costs \\$5"', "costs $5"),
        ('"a \\"quoted\\" word"', 'a "quoted" word'),
        ('"back\\\\slash"', "back\\slash"),
        ('"keeps \\n and \\d"', "keeps \\n and \\d"),
        ("'single \\$ and \\` stay'", "single \\$ and \\` stay"),
        ("'it'\"'\"'s'", "it's"),
        ("plain\\ word", "plain word"),
        ("unquoted", "unquoted"),
    ],
)
def test_parse_os_release_decodes_quoting_and_escapes(raw, expected):
    assert parse_os_release(f"NAME={raw}\n").name == expected


@pytest.mark.parametrize("raw", ['"Broken', "'open", '"ends with \\'])
def test_parse_os_release_keeps_unterminated_values_as_written(raw):
    assert parse_os_release(f"NAME={raw}\n").name == raw


def test_parse_os_release_keeps_malformed_quoting_as_written():
    assert parse_os_release('NAME="Broken\n').name == '"Broken'


@pytest.mark.parametrize(
    "stdout",
    ["", "# only a comment\n", "HOME_URL=https://example.com/\n", "ID=\n"],
)
def test_parse_os_release_rejects_bad_output(stdout):
    with pytest.raises(ValueError, match="no os-release fields found"):
        parse_os_release(stdout)


def test_os_release_info_round_trips_through_load_parsed():
    info = parse_stdout("os_release", (FIXTURES / "rocky9.txt").read_text())
    assert isinstance(info, OsReleaseInfo)
    assert load_parsed(json.loads(info.model_dump_json())) == info
