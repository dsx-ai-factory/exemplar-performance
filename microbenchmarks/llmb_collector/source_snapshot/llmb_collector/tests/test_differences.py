# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib
import pkgutil

import llmb_collector.parsers
from llmb_collector.consolidate import consolidate
from llmb_collector.differences import explain_command, explain_env, stable
from llmb_collector.models import (
    UNORDERED,
    CollectReportV2,
    CommandResultV2,
    DomainV2,
    RealmV2,
)
from llmb_collector.parsers import VersionInfo
from llmb_collector.parsers.dmi import DmiInfo
from llmb_collector.parsers.lsblk import BlockDevice, LsblkInfo
from llmb_collector.parsers.nvidia_smi import NvidiaGpu, NvidiaSmiInfo
from pydantic import BaseModel

RAID = BlockDevice(name="md127", type="raid0", size="27.9T")
BIG = "SAMSUNG MZTL23T8HCLS-00A07"
SMALL = "SAMSUNG MZ1L21T9HCLS-00A07"


def _result(command_id: str = "uname", stdout: str = "", **changes) -> CommandResultV2:
    return CommandResultV2(
        id=command_id,
        argv=[command_id],
        command=command_id,
        stdout=stdout,
        **({"exit_code": 0} | changes),
    )


def _sinfo(version: str) -> CommandResultV2:
    return _result(
        "sinfo_version",
        f"slurm {version}\n",
        parsed=VersionInfo(name="slurm", version=version),
    )


def _big(name: str) -> BlockDevice:
    return BlockDevice(name=name, type="disk", size="3.5T", model=BIG, children=[RAID])


def _small(name: str) -> BlockDevice:
    return BlockDevice(
        name=name,
        type="disk",
        size="1.7T",
        model=SMALL,
        children=[
            BlockDevice(name=f"{name}p1", type="part", size="500G"),
            BlockDevice(name=f"{name}p2", type="part", size="1.3T"),
        ],
    )


def _lsblk(*devices: BlockDevice) -> CollectReportV2:
    result = _result("lsblk", parsed=LsblkInfo(devices=list(devices)))
    return CollectReportV2(
        collected_at="2026-11-14T12:00:00+00:00",
        system=RealmV2(domains={"storage": DomainV2(commands={"lsblk": result})}),
    )


def _lsblk_reasons(reports: dict[str, CollectReportV2]) -> list[str] | None:
    report = consolidate(reports)
    return report.differences.get("system/storage/lsblk")


def test_env_reasons_group_nodes_by_value():
    assert explain_env({"node01": "0", "node02": "1", "node03": "0"}) == ['"0" on node01, node03; "1" on node02']


def test_env_reasons_name_unset_nodes_and_shorten_long_values():
    reasons = explain_env({"node01": "x" * 100, "node02": None})
    assert reasons == [f'"{"x" * 77}..." on node01; unset on node02']


def test_env_reasons_escape_quotes_and_newlines():
    reasons = explain_env({"node01": 'a" on node02; "b', "node02": "x\ny"})
    assert reasons == ['"a\\" on node02; \\"b" on node01; "x\\ny" on node02']


def test_timeouts_that_differ_only_in_their_message_are_explained():
    def timed_out(seconds: int) -> CommandResultV2:
        message = f"Command 'uname' timed out after {seconds} seconds"
        return _result(timed_out=True, exception=message, exit_code=-1)

    reasons = explain_command({"node01": timed_out(30), "node02": timed_out(60)})
    assert reasons == [
        "exception: \"Command 'uname' timed out after 30 seconds\" on node01; "
        "\"Command 'uname' timed out after 60 seconds\" on node02"
    ]


def test_missing_command_is_reported():
    assert explain_command({"node01": _result(), "node02": None}) == ["not collected on node02"]


def test_missing_command_and_other_differences_are_both_reported():
    reasons = explain_command({"node01": _sinfo("23.02.5"), "node02": _sinfo("23.11.1"), "node03": None})
    assert reasons == [
        "not collected on node03",
        'version: "23.02.5" on node01; "23.11.1" on node02',
    ]


def test_run_outcome_is_reported_before_output():
    reasons = explain_command(
        {
            "node01": _result(stdout="a\n"),
            "node02": _result(stdout="b\n"),
            "node03": _result(exit_code=1),
            "node04": _result(
                timed_out=True,
                exception="Command 'uname' timed out after 30 seconds",
                exit_code=-1,
            ),
            "node05": _result(exception="[Errno 2] No such file", exit_code=-1),
        }
    )
    assert reasons == [
        "exit code 0 on node01, node02; exit code 1 on node03; "
        "timed out on node04; failed to run ([Errno 2] No such file) on node05"
    ]


def test_command_line_differences_are_reported():
    other = _result().model_copy(update={"command": "uname -a"})
    assert explain_command({"node01": _result(), "node02": other}) == ["`uname` on node01; `uname -a` on node02"]


def test_stderr_is_reported_for_failed_commands():
    reasons = explain_command(
        {
            "node01": _result(exit_code=1, stderr="no device\n"),
            "node02": _result(exit_code=1, stderr="busy\n"),
        }
    )
    assert reasons == ["stderr has 2 variants: node01 | node02"]


def test_stdout_variants_are_grouped_largest_first():
    reasons = explain_command(
        {
            "node01": _result(stdout="b\n"),
            "node02": _result(stdout="a\n"),
            "node03": _result(stdout="a\n"),
        }
    )
    assert reasons == ["stdout has 2 variants: node02, node03 | node01"]


def test_stdout_is_compared_when_a_node_has_no_parsed_data():
    unparsed = _result("sinfo_version", "slurm ?\n")
    reasons = explain_command({"node01": _sinfo("23.02.5"), "node02": unparsed})
    assert reasons == ["stdout has 2 variants: node01 | node02"]


def _dmi(product_version: str, chassis_type: int | None = 28) -> CommandResultV2:
    info = DmiInfo(
        sys_vendor="NVIDIA",
        product_version=product_version,
        chassis_type=chassis_type,
    )
    return _result("dmi", parsed=info)


def test_parsed_reasons_name_each_differing_field():
    reasons = explain_command(
        {
            "node01": _dmi("A.3"),
            "node02": _dmi("A.3"),
            "node03": _dmi("A.0", chassis_type=None),
        }
    )
    assert reasons == [
        'product_version: "A.3" on node01, node02; "A.0" on node03',
        "chassis_type: 28 on node01, node02; none on node03",
    ]


def test_parsed_reasons_count_variants_of_nested_fields():
    def gpus(vbios: str) -> CommandResultV2:
        gpu = NvidiaGpu(bus_id="00000000:01:00.0", vbios_version=vbios)
        return _result("nvidia_smi", parsed=NvidiaSmiInfo(gpus=[gpu]))

    reasons = explain_command({"node01": gpus("96.00.89"), "node02": gpus("96.00.9A")})
    assert reasons == ["gpus has 2 variants: node01 | node02"]


def test_different_parsed_types_with_the_same_stdout_are_reported():
    lsblk = _result("sinfo_version", "slurm 23.02.5\n", parsed=LsblkInfo(devices=[]))
    reasons = explain_command({"node01": _sinfo("23.02.5"), "node02": lsblk})
    assert reasons == ["parsed as VersionInfo on node01; LsblkInfo on node02"]
    report = consolidate(
        {
            "node01": CollectReportV2(
                collected_at="2026-11-14T12:00:00+00:00",
                system=RealmV2(domains={"software": DomainV2(commands={"sinfo_version": _sinfo("23.02.5")})}),
            ),
            "node02": CollectReportV2(
                collected_at="2026-11-14T12:00:00+00:00",
                system=RealmV2(domains={"software": DomainV2(commands={"sinfo_version": lsblk})}),
            ),
        }
    )
    assert report.differences == {"system/software/sinfo_version": reasons}


def test_consolidate_records_reasons_for_every_differing_path():
    def report(version: str, procid: str) -> CollectReportV2:
        return CollectReportV2(
            collected_at="2026-11-14T12:00:00+00:00",
            system=RealmV2(domains={"software": DomainV2(commands={"sinfo_version": _sinfo(version)})}),
            env={"SLURM_PROCID": procid},
        )

    for per_node in (False, True):
        consolidated = consolidate(
            {"node01": report("23.02.5", "0"), "node02": report("23.11.1", "1")},
            per_node=per_node,
        )
        assert consolidated.differences == {
            "env/SLURM_PROCID": ['"0" on node01; "1" on node02'],
            "system/software/sinfo_version": ['version: "23.02.5" on node01; "23.11.1" on node02'],
        }


def test_identical_nodes_have_no_differences():
    report = _lsblk(_big("nvme0n1"))
    assert consolidate({"node01": report, "node02": report}).differences == {}


def test_lsblk_device_order_is_ignored():
    reports = {
        "node01": _lsblk(_big("nvme0n1"), _small("nvme1n1")),
        "node02": _lsblk(_small("nvme1n1"), _big("nvme0n1")),
    }
    consolidated = consolidate(reports)
    assert consolidated.differing == []
    assert "lsblk" in consolidated.shared.system.domains["storage"].commands


def test_lsblk_children_order_still_counts():
    disk = _small("nvme1n1")
    swapped = disk.model_copy(update={"children": disk.children[::-1]})
    reports = {"node01": _lsblk(disk), "node02": _lsblk(swapped)}
    assert consolidate(reports).differing == ["system/storage/lsblk"]


def test_lsblk_renamed_disks_are_explained():
    reports = {
        "node01": _lsblk(_big("nvme0n1"), _small("nvme2n1"), _big("nvme4n1")),
        "node02": _lsblk(_big("nvme0n1"), _big("nvme2n1"), _small("nvme4n1")),
        "node03": _lsblk(_big("nvme0n1"), _small("nvme2n1"), _big("nvme4n1")),
    }
    assert _lsblk_reasons(reports) == [
        "same devices on every node, under different names",
        f"nvme2n1 is {SMALL} (1.7T, 2 partitions) on node01, node03; " f"{BIG} (3.5T, in raid0 md127) on node02",
        f"nvme4n1 is {BIG} (3.5T, in raid0 md127) on node01, node03; " f"{SMALL} (1.7T, 2 partitions) on node02",
    ]


def test_lsblk_new_names_for_the_same_disks_are_explained():
    reports = {
        "node01": _lsblk(_small("nvme1n1")),
        "node02": _lsblk(_small("nvme9n1")),
    }
    assert _lsblk_reasons(reports) == [
        "same devices on every node, under different names",
        f"nvme1n1 is {SMALL} (1.7T, 2 partitions) on node01; missing on node02",
        f"nvme9n1 is missing on node01; {SMALL} (1.7T, 2 partitions) on node02",
    ]


def test_lsblk_partition_separator_is_not_part_of_the_layout():
    def disk(name: str, separator: str) -> BlockDevice:
        return BlockDevice(
            name=name,
            type="disk",
            size="1.7T",
            model=SMALL,
            children=[BlockDevice(name=f"{name}{separator}1", type="part", size="500G")],
        )

    reports = {
        "node01": _lsblk(disk("sda", "")),
        "node02": _lsblk(disk("nvme0n1", "p")),
    }
    assert _lsblk_reasons(reports)[0] == ("same devices on every node, under different names")


def test_lsblk_renamed_device_names_sort_naturally():
    reports = {
        "node01": _lsblk(_small("nvme10n1"), _big("nvme2n1")),
        "node02": _lsblk(_big("nvme10n1"), _small("nvme2n1")),
    }
    reasons = _lsblk_reasons(reports)
    assert [reason.split()[0] for reason in reasons[1:]] == ["nvme2n1", "nvme10n1"]


def test_lsblk_hardware_differences_are_explained():
    reports = {
        "node01": _lsblk(_big("nvme0n1"), _big("nvme1n1"), _small("nvme2n1")),
        "node02": _lsblk(_big("nvme0n1"), _small("nvme2n1")),
        "node03": _lsblk(_big("nvme0n1"), _big("nvme1n1"), _small("nvme2n1")),
    }
    assert _lsblk_reasons(reports) == [
        "different devices on some nodes",
        f"{BIG} (3.5T, in raid0 md127): 2 on node01, node03; 1 on node02",
    ]


def test_lsblk_falls_back_to_generic_reasons_for_other_changes():
    disk = _big("nvme0n1")
    readonly = disk.model_copy(update={"read_only": True})
    reports = {"node01": _lsblk(disk), "node02": _lsblk(readonly)}
    assert _lsblk_reasons(reports) == ["devices has 2 variants: node01 | node02"]


def test_stable_sorts_unordered_lists_only():
    first = LsblkInfo(devices=[_big("a"), _big("b")])
    second = LsblkInfo(devices=[_big("b"), _big("a")])
    assert stable(first) == stable(second)
    assert stable(first.devices) != stable(second.devices)


def test_unordered_marks_match_the_expected_fields():
    marked = set()
    for module_info in pkgutil.iter_modules(llmb_collector.parsers.__path__):
        module = importlib.import_module(f"llmb_collector.parsers.{module_info.name}")
        for cls in vars(module).values():
            if not (isinstance(cls, type) and issubclass(cls, BaseModel)):
                continue
            if cls.__module__ != module.__name__:
                continue
            for name, field in cls.model_fields.items():
                if field.json_schema_extra == UNORDERED:
                    marked.add(f"{cls.__name__}.{name}")
    assert marked == {"LsblkInfo.devices"}
