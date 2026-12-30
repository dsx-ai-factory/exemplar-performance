# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from llmb_collector.command_loader import CommandSpec, Realm
from llmb_collector.models import (
    CollectReportV1,
    CollectReportV2,
    CommandResult,
    CommandResultV2,
    ConsolidatedReportV2,
    DomainV2,
    RealmV2,
    ReportBodyV2,
)
from llmb_collector.parsers import VersionInfo
from pydantic import ValidationError

FIXTURE = Path(__file__).parent / "fixtures" / "system_info_v1.json"


def _raw_report() -> dict:
    return {
        "version": "1",
        "collected_at": "2026-10-31T20:50:03.893253+00:00",
        "system": {
            "free": {
                "cmdline": "free -h --si",
                "returncode": 0,
                "stdout": "Mem: 2.1T\n",
                "stderr": "",
                "exception": None,
            },
        },
        "network": None,
        "container": None,
        "env": {"SLURM_JOB_ID": "123456"},
    }


def test_command_result_defaults():
    result = CommandResult(cmdline="missing-tool")
    assert result.model_dump() == {
        "cmdline": "missing-tool",
        "returncode": -1,
        "stdout": "",
        "stderr": "",
        "exception": None,
    }


def test_report_round_trips_raw_collect_dict():
    raw = _raw_report()
    assert CollectReportV1.model_validate(raw).model_dump() == raw


def test_report_round_trips_serialized_file():
    text = FIXTURE.read_text()
    data = json.loads(text)
    report = CollectReportV1.model_validate(data)
    assert report.model_dump(exclude_none=True) == data
    assert json.dumps(report.model_dump(exclude_none=True), indent=2) + "\n" == text


def test_report_rejects_unknown_version():
    raw = _raw_report() | {"version": "2"}
    with pytest.raises(ValidationError):
        CollectReportV1.model_validate(raw)


def test_command_result_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        CommandResult.model_validate({"cmdline": "ls", "exit_code": 0})


SINFO_SPEC = CommandSpec(
    id="sinfo_version",
    realm=Realm.SYSTEM,
    domain="software",
    description="Slurm version.",
    argv=["sinfo", "--version"],
    source="system/software.yaml",
    parser="version",
)

SINFO_RESULT = CommandResult(
    cmdline="sinfo --version",
    returncode=0,
    stdout="slurm 23.02.5\n",
    started_at="2026-11-08T12:00:00+00:00",
    duration_s=0.25,
    parsed=VersionInfo(name="slurm", version="23.02.5"),
)


def _report_v2() -> CollectReportV2:
    result = CommandResultV2.from_run(SINFO_SPEC, SINFO_RESULT)
    return CollectReportV2(
        collected_at="2026-11-08T12:00:00+00:00",
        system=RealmV2(domains={"software": DomainV2(commands={"sinfo_version": result})}),
        env={"SLURM_JOB_ID": "123456"},
    )


def test_v2_result_dump_combines_spec_and_run():
    result = CommandResultV2.from_run(SINFO_SPEC, SINFO_RESULT)
    assert result.model_dump() == {
        "id": "sinfo_version",
        "description": "Slurm version.",
        "argv": ["sinfo", "--version"],
        "command": "sinfo --version",
        "exit_code": 0,
        "stdout": "slurm 23.02.5\n",
        "stderr": "",
        "exception": None,
        "started_at": "2026-11-08T12:00:00+00:00",
        "duration_s": 0.25,
        "timed_out": False,
        "parsed": {
            "name": "slurm",
            "version": "23.02.5",
            "class_name": "VersionInfo",
            "class_version": 1,
        },
        "parse_error": None,
    }


def test_v2_report_round_trips_through_json():
    report = _report_v2()
    reloaded = CollectReportV2.model_validate_json(report.model_dump_json())
    assert reloaded == report
    parsed = reloaded.system.domains["software"].commands["sinfo_version"].parsed
    assert type(parsed) is VersionInfo


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param({"version": "1"}, "version", id="wrong-version"),
        pytest.param({"hostname": "node1"}, "hostname", id="unknown-field"),
        pytest.param(
            {
                "system": {
                    "domains": {
                        "software": {
                            "commands": {
                                "sinfo": {
                                    "id": "sinfo_version",
                                    "argv": ["sinfo"],
                                    "command": "sinfo",
                                }
                            }
                        }
                    }
                }
            },
            "command key 'sinfo' does not match id 'sinfo_version'",
            id="key-id-mismatch",
        ),
    ],
)
def test_v2_report_rejects_invalid_data(change, message):
    data = _report_v2().model_dump(mode="json") | change
    with pytest.raises(ValidationError, match=message):
        CollectReportV2.model_validate(data)


def _consolidated() -> ConsolidatedReportV2:
    report = _report_v2()
    return ConsolidatedReportV2(
        layout="shared",
        consolidated_at="2026-11-08T13:00:00+00:00",
        sources={"node01": report.collected_at, "node02": report.collected_at},
        shared=ReportBodyV2(system=report.system),
        nodes={
            "node01": ReportBodyV2(env={"SLURM_PROCID": "0"}),
            "node02": ReportBodyV2(env={"SLURM_PROCID": "1"}),
        },
        differing=["env/SLURM_PROCID"],
        differences={"env/SLURM_PROCID": ['"0" on node01; "1" on node02']},
    )


def test_consolidated_report_round_trips_through_json():
    report = _consolidated()
    reloaded = ConsolidatedReportV2.model_validate_json(report.model_dump_json())
    assert reloaded == report
    assert reloaded.kind == "consolidated"
    parsed = reloaded.shared.system.domains["software"].commands["sinfo_version"].parsed
    assert type(parsed) is VersionInfo


def test_consolidated_report_without_differences_still_loads():
    data = _consolidated().model_dump(mode="json")
    del data["differences"]
    assert ConsolidatedReportV2.model_validate(data).differences == {}


def test_consolidated_report_per_node_layout_has_no_shared_part():
    data = _consolidated().model_dump(mode="json") | {
        "layout": "per_node",
        "shared": None,
    }
    assert ConsolidatedReportV2.model_validate(data).shared is None


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param({"kind": "report"}, "kind", id="wrong-kind"),
        pytest.param({"layout": "merged"}, "layout", id="wrong-layout"),
        pytest.param({"shared": None}, "shared must be set", id="shared-missing"),
        pytest.param({"layout": "per_node"}, "shared must be set", id="shared-in-per-node"),
        pytest.param(
            {"sources": {"node01": "2026-11-08T12:00:00+00:00"}},
            "same nodes",
            id="nodes-sources-mismatch",
        ),
        pytest.param({"differing": ["system/b", "env/a"]}, "sorted", id="unsorted"),
        pytest.param({"differing": ["env/a", "env/a"]}, "unique", id="duplicate"),
        pytest.param(
            {"differences": {"env/OTHER": ["x"]}},
            "only explain paths in differing",
            id="unknown-difference",
        ),
    ],
)
def test_consolidated_report_rejects_invalid_data(change, message):
    data = _consolidated().model_dump(mode="json") | change
    with pytest.raises(ValidationError, match=message):
        ConsolidatedReportV2.model_validate(data)


def test_collect_report_is_not_a_consolidated_report():
    data = _report_v2().model_dump(mode="json")
    with pytest.raises(ValidationError):
        ConsolidatedReportV2.model_validate(data)
