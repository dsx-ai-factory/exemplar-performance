# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from llmb_collector.models import load_parsed
from llmb_collector.parsers import BlockDevice, LsblkInfo, parse_stdout
from llmb_collector.parsers.lsblk import parse_lsblk

FIXTURES = Path(__file__).parent / "fixtures" / "stdout" / "lsblk"


def _devices() -> dict[str, BlockDevice]:
    info = parse_lsblk((FIXTURES / "dgx-h100.json").read_text())
    return {device.name: device for device in info.devices}


def test_parse_lsblk_dgx_h100_top_level_devices():
    devices = _devices()
    assert len(devices) == 16
    assert devices["nvme0n1"] == BlockDevice(
        name="nvme0n1",
        type="disk",
        size="1.7T",
        model="SAMSUNG MZ1L21T9HCLS-00A07",
        transport="nvme",
        rotational=False,
        read_only=False,
        removable=False,
        children=devices["nvme0n1"].children,
    )
    assert devices["sda"].rotational is True
    assert devices["sda"].removable is True


def test_parse_lsblk_nests_partitions_raid_and_lvm():
    devices = _devices()
    boot, root = devices["nvme1n1"].children
    assert (boot.name, boot.type, boot.fstype) == ("nvme1n1p1", "part", "vfat")
    assert root.fstype == "ext4"
    assert "/local" in root.mountpoints
    (raid,) = devices["nvme2n1"].children
    assert (raid.name, raid.type, raid.size) == ("md127", "raid0", "27.9T")
    assert [lv.mountpoints for lv in raid.children] == [
        ["/raid/scratch"],
        ["/raid"],
        ["/raid/pcc"],
    ]


def test_parse_lsblk_turns_null_mountpoints_into_empty_list():
    assert _devices()["loop0"].mountpoints == []


def test_parse_lsblk_drops_identifiers():
    dumped = parse_lsblk((FIXTURES / "dgx-h100.json").read_text()).model_dump_json()
    assert "SERIAL" not in dumped
    assert "eui." not in dumped
    assert "00000000-0000-4000-8000" not in dumped


def test_parse_lsblk_reads_older_output():
    stdout = json.dumps(
        {
            "blockdevices": [
                {
                    "name": "sda",
                    "type": "disk",
                    "size": "512G",
                    "rota": "1",
                    "ro": "0",
                    "rm": "0",
                    "mountpoint": "/",
                    "model": "ST512   ",
                }
            ]
        }
    )
    (device,) = parse_lsblk(stdout).devices
    assert device.rotational is True
    assert device.read_only is False
    assert device.mountpoints == ["/"]
    assert device.model == "ST512"


@pytest.mark.parametrize(
    ("stdout", "message"),
    [
        ("lsblk: failed", "stdout is not JSON"),
        ("{}", "no blockdevices list found"),
        ('{"blockdevices": null}', "no blockdevices list found"),
    ],
)
def test_parse_lsblk_rejects_bad_output(stdout, message):
    with pytest.raises(ValueError, match=message):
        parse_lsblk(stdout)


@pytest.mark.parametrize(
    ("stdout", "message"),
    [
        ("[]", "expected a JSON object, got list"),
        ('{"blockdevices": {}}', "expected a blockdevices list, got dict"),
        ('{"blockdevices": ["sda"]}', "expected a block device object, got str"),
    ],
)
def test_parse_lsblk_rejects_wrong_json_type(stdout, message):
    with pytest.raises(TypeError, match=message):
        parse_lsblk(stdout)


def test_lsblk_info_round_trips_through_load_parsed():
    info = parse_stdout("lsblk", (FIXTURES / "dgx-h100.json").read_text())
    assert isinstance(info, LsblkInfo)
    assert load_parsed(json.loads(info.model_dump_json())) == info
