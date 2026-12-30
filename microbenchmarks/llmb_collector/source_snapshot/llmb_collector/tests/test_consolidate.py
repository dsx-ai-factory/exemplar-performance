# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib
import json
import pkgutil
from pathlib import Path
from unittest.mock import patch

import llmb_collector.parsers
import pytest
import yaml
from llmb_collector.cli import main
from llmb_collector.collect import _serialize
from llmb_collector.consolidate import (
    NoValidReportsError,
    ReportLoadError,
    consolidate,
    consolidate_files,
    load_report,
)
from llmb_collector.models import (
    VOLATILE,
    CollectReportV2,
    CommandResultV2,
    ConsolidatedReportV2,
    DomainV2,
    RealmV2,
    ReportBodyV2,
)
from llmb_collector.parsers import VersionInfo
from llmb_collector.parsers.free import FreeInfo, MemoryUsage
from llmb_collector.parsers.nvidia_smi import NvidiaGpu, NvidiaSmiInfo
from pydantic import BaseModel

GOLDEN = Path(__file__).parent / "fixtures" / "golden"


def _result(command_id: str, stdout: str = "", **changes) -> CommandResultV2:
    return CommandResultV2(
        id=command_id,
        argv=[command_id],
        command=command_id,
        exit_code=0,
        stdout=stdout,
        started_at="2026-11-12T12:00:00+00:00",
        duration_s=0.5,
        **changes,
    )


def _report(*results: CommandResultV2, env: dict[str, str] | None = None) -> CollectReportV2:
    return CollectReportV2(
        collected_at="2026-11-12T12:00:00+00:00",
        system=RealmV2(domains={"os": DomainV2(commands={result.id: result for result in results})}),
        env=env,
    )


def _sinfo(version: str = "23.02.5", stdout: str = "slurm 23.02.5\n") -> CommandResultV2:
    return _result("sinfo_version", stdout, parsed=VersionInfo(name="slurm", version=version))


def _shared_ids(report) -> list[str]:
    if report.shared.system is None or "os" not in report.shared.system.domains:
        return []
    return sorted(report.shared.system.domains["os"].commands)


def _node_ids(report, node: str) -> list[str]:
    system = report.nodes[node].system
    return [] if system is None else sorted(system.domains["os"].commands)


def test_identical_nodes_share_everything():
    reports = {name: _report(_result("uname", "Linux\n"), env={"SLURM_JOB_ID": "1"}) for name in ("node02", "node01")}
    report = consolidate(reports)
    assert report.layout == "shared"
    assert list(report.sources) == ["node01", "node02"]
    assert _shared_ids(report) == ["uname"]
    assert report.shared.env == {"SLURM_JOB_ID": "1"}
    assert report.nodes == {"node01": ReportBodyV2(), "node02": ReportBodyV2()}
    assert report.differing == []


def test_shared_result_drops_timing():
    reports = {name: _report(_result("uname", "Linux\n")) for name in ("node01", "node02")}
    shared = consolidate(reports).shared.system.domains["os"].commands["uname"]
    assert shared.started_at is None
    assert shared.duration_s is None
    assert shared.stdout == "Linux\n"


def test_differing_stdout_without_parser_goes_to_each_node():
    report = consolidate(
        {
            "node01": _report(_result("uname", "Linux\n"), _result("hostname", "a\n")),
            "node02": _report(_result("uname", "Linux\n"), _result("hostname", "b\n")),
        }
    )
    assert _shared_ids(report) == ["uname"]
    assert _node_ids(report, "node01") == ["hostname"]
    assert _node_ids(report, "node02") == ["hostname"]
    node02 = report.nodes["node02"].system.domains["os"].commands["hostname"]
    assert node02.stdout == "b\n"
    assert node02.duration_s == 0.5
    assert report.differing == ["system/os/hostname"]


def test_equal_parsed_data_is_shared_with_first_node_stdout():
    report = consolidate(
        {
            "node02": _report(_sinfo(stdout="slurm 23.02.5 (node02)\n")),
            "node01": _report(_sinfo(stdout="slurm 23.02.5 (node01)\n")),
        }
    )
    shared = report.shared.system.domains["os"].commands["sinfo_version"]
    assert shared.stdout == "slurm 23.02.5 (node01)\n"
    assert report.differing == []


def test_differing_parsed_data_goes_to_each_node():
    report = consolidate({"node01": _report(_sinfo("23.02.5")), "node02": _report(_sinfo("23.11.1"))})
    assert _shared_ids(report) == []
    assert report.differing == ["system/os/sinfo_version"]


def test_parse_failure_on_one_node_compares_stdout():
    failed = _result("sinfo_version", "slurm 23.02.5\n", parse_error="version: bad")
    same_stdout = consolidate({"node01": _report(_sinfo()), "node02": _report(failed)})
    assert same_stdout.differing == []

    other = failed.model_copy(update={"stdout": "slurm ?\n"})
    other_stdout = consolidate({"node01": _report(_sinfo()), "node02": _report(other)})
    assert other_stdout.differing == ["system/os/sinfo_version"]


def _free(total: str, used: str) -> CommandResultV2:
    memory = MemoryUsage(total=total, used=used, available="1.5T")
    return _result("free", f"Mem: {total} {used}\n", parsed=FreeInfo(memory=memory))


def test_volatile_fields_are_ignored_when_comparing():
    report = consolidate(
        {
            "node01": _report(_free("2.1T", "65G")),
            "node02": _report(_free("2.1T", "70G")),
        }
    )
    assert report.differing == []
    shared = report.shared.system.domains["os"].commands["free"]
    assert shared.parsed.memory.used == "65G"


def test_stable_fields_next_to_volatile_ones_still_differ():
    report = consolidate(
        {
            "node01": _report(_free("2.1T", "65G")),
            "node02": _report(_free("1.0T", "65G")),
        }
    )
    assert report.differing == ["system/os/free"]


def _gpus(vbios: str, link_width: int) -> CommandResultV2:
    gpu = NvidiaGpu(
        bus_id="00000000:01:00.0",
        vbios_version=vbios,
        pcie_link_width_max=16,
        pcie_link_width_current=link_width,
    )
    return _result("nvidia_smi", parsed=NvidiaSmiInfo(gpus=[gpu]))


def test_volatile_fields_in_nested_lists_are_ignored():
    same = consolidate(
        {
            "node01": _report(_gpus("96.00.89", 16)),
            "node02": _report(_gpus("96.00.89", 8)),
        }
    )
    assert same.differing == []
    other = consolidate(
        {
            "node01": _report(_gpus("96.00.89", 16)),
            "node02": _report(_gpus("96.00.9A", 16)),
        }
    )
    assert other.differing == ["system/os/nvidia_smi"]


def test_volatile_marks_match_the_expected_fields():
    marked = set()
    for module_info in pkgutil.iter_modules(llmb_collector.parsers.__path__):
        module = importlib.import_module(f"llmb_collector.parsers.{module_info.name}")
        for cls in vars(module).values():
            if not (isinstance(cls, type) and issubclass(cls, BaseModel)):
                continue
            if cls.__module__ != module.__name__:
                continue
            for name, field in cls.model_fields.items():
                if field.json_schema_extra == VOLATILE:
                    marked.add(f"{cls.__name__}.{name}")
    assert marked == {
        "MemoryUsage.used",
        "MemoryUsage.free",
        "MemoryUsage.shared",
        "MemoryUsage.buffers",
        "MemoryUsage.cache",
        "MemoryUsage.buff_cache",
        "MemoryUsage.available",
        "RdmaLinkStatistics.counters",
        "NvidiaGpu.pcie_generation_current",
        "NvidiaGpu.pcie_link_width_current",
    }


@pytest.mark.parametrize(
    "change",
    [
        {"exit_code": 1},
        {"timed_out": True},
        {"exception": "boom"},
        {"command": "uname -a"},
    ],
)
def test_run_outcome_must_match(change):
    other = _result("uname", "Linux\n").model_copy(update=change)
    report = consolidate({"node01": _report(_result("uname", "Linux\n")), "node02": _report(other)})
    assert report.differing == ["system/os/uname"]


def test_command_missing_on_one_node_differs():
    report = consolidate(
        {
            "node01": _report(_result("uname", "Linux\n"), _result("lscpu", "x\n")),
            "node02": _report(_result("uname", "Linux\n")),
        }
    )
    assert _node_ids(report, "node01") == ["lscpu"]
    assert report.nodes["node02"] == ReportBodyV2()
    assert report.differing == ["system/os/lscpu"]


def test_env_is_compared_per_key():
    report = consolidate(
        {
            "node01": _report(env={"SLURM_JOB_ID": "1", "SLURM_PROCID": "0", "ONLY_HERE": "x"}),
            "node02": _report(env={"SLURM_JOB_ID": "1", "SLURM_PROCID": "1"}),
        }
    )
    assert report.shared.env == {"SLURM_JOB_ID": "1"}
    assert report.nodes["node01"].env == {"SLURM_PROCID": "0", "ONLY_HERE": "x"}
    assert report.nodes["node02"].env == {"SLURM_PROCID": "1"}
    assert report.differing == ["env/ONLY_HERE", "env/SLURM_PROCID"]


def test_per_node_keeps_full_reports_and_lists_differences():
    reports = {
        "node01": _report(_result("uname", "Linux\n"), _result("hostname", "a\n"), env={"A": "1"}),
        "node02": _report(_result("uname", "Linux\n"), _result("hostname", "b\n"), env={"A": "2"}),
    }
    report = consolidate(reports, per_node=True)
    assert report.layout == "per_node"
    assert report.shared is None
    for name, source in reports.items():
        assert report.nodes[name] == ReportBodyV2(system=source.system, env=source.env)
    assert report.differing == ["env/A", "system/os/hostname"]


def test_single_report_is_all_shared():
    report = consolidate({"node01": _report(_result("uname", "Linux\n"), env={"A": "1"})})
    assert _shared_ids(report) == ["uname"]
    assert report.nodes == {"node01": ReportBodyV2()}
    assert report.differing == []


def test_realms_and_domains_are_kept_apart():
    def two_realms(stdout: str) -> CollectReportV2:
        return CollectReportV2(
            collected_at="2026-11-12T12:00:00+00:00",
            system=RealmV2(domains={"os": DomainV2(commands={"uname": _result("uname", "L\n")})}),
            network=RealmV2(domains={"interfaces": DomainV2(commands={"ip": _result("ip", stdout)})}),
        )

    report = consolidate({"node01": two_realms("a\n"), "node02": two_realms("b\n")})
    assert report.shared.network == RealmV2(domains={})
    assert list(report.nodes["node01"].network.domains) == ["interfaces"]
    assert report.nodes["node01"].system is None
    assert report.differing == ["network/interfaces/ip"]


def _empty_sections(env: dict[str, str] | None) -> CollectReportV2:
    return CollectReportV2(
        collected_at="2026-11-12T12:00:00+00:00",
        system=RealmV2(domains={"os": DomainV2(commands={"uname": _result("uname", "L\n")})}),
        container=RealmV2(domains={}),
        env=env,
    )


def test_shared_layout_keeps_sections_every_node_collected_empty():
    report = consolidate({"node01": _empty_sections({}), "node02": _empty_sections({})})
    assert report.shared.container == RealmV2(domains={})
    assert report.shared.env == {}
    assert report.shared.network is None
    assert report.nodes["node01"] == ReportBodyV2()


def test_shared_layout_drops_env_some_nodes_did_not_collect():
    report = consolidate({"node01": _empty_sections({}), "node02": _empty_sections(None)})
    assert report.shared.env is None
    assert report.nodes["node01"].env == {}
    assert report.nodes["node02"].env is None


def test_shared_layout_keeps_empty_realm_in_the_nodes_that_collected_it():
    without_container = _empty_sections(None).model_copy(update={"container": None})
    report = consolidate({"node01": _empty_sections(None), "node02": without_container})
    assert report.shared.container is None
    assert report.nodes["node01"].container == RealmV2(domains={})
    assert report.nodes["node02"].container is None
    assert report.nodes["node02"] == ReportBodyV2()


def test_per_node_layout_keeps_each_original_body():
    reports = {"node01": _empty_sections({}), "node02": _empty_sections({"A": "1"})}
    report = consolidate(reports, per_node=True)
    for name, original in reports.items():
        body = report.nodes[name]
        assert body.container == RealmV2(domains={})
        assert body.env == original.env
        assert body.system == original.system


def _failed(stderr: str, exit_code: int = 1) -> CommandResultV2:
    return _result("ibstat", "", stderr=stderr).model_copy(update={"exit_code": exit_code})


def test_failed_commands_with_different_stderr_differ():
    report = consolidate(
        {
            "node01": _report(_failed("Permission denied\n")),
            "node02": _report(_failed("No such device\n")),
        }
    )
    assert report.differing == ["system/os/ibstat"]
    assert report.nodes["node02"].system.domains["os"].commands["ibstat"].stderr == ("No such device\n")


def test_successful_commands_ignore_stderr():
    report = consolidate(
        {
            "node01": _report(_failed("warning: a\n", exit_code=0)),
            "node02": _report(_failed("warning: b\n", exit_code=0)),
        }
    )
    assert report.differing == []


def test_consolidated_report_round_trips():
    report = consolidate({"node01": _report(_sinfo()), "node02": _report(_sinfo("23.11.1"))})
    reloaded = type(report).model_validate_json(report.model_dump_json())
    assert reloaded == report


def test_no_reports_is_an_error():
    with pytest.raises(ValueError, match="no reports to consolidate"):
        consolidate({})


def test_load_report_reads_json():
    report = load_report(GOLDEN / "collect.v2.json")
    assert report.version == "2"
    assert report.system is not None


def test_load_report_reads_yaml(tmp_path):
    data = json.loads((GOLDEN / "collect.v2.json").read_text())
    path = tmp_path / "node01.yaml"
    path.write_text(_serialize(data, "yaml", compact=False))
    assert load_report(path) == load_report(GOLDEN / "collect.v2.json")


def test_load_report_reloads_typed_parsed_data(tmp_path):
    path = tmp_path / "node01.json"
    path.write_text(_report(_sinfo()).model_dump_json())
    result = load_report(path).system.domains["os"].commands["sinfo_version"]
    assert type(result.parsed) is VersionInfo


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        (
            "v1.json",
            (GOLDEN / "collect.json").read_text(),
            "schema v1 reports can't be consolidated",
        ),
        ("bad.json", "{not json", "not valid JSON"),
        ("bad.yaml", "a: [", "not valid YAML"),
        ("list.json", "[]", "not a collector report"),
        (
            "v3.json",
            '{"version": "3", "collected_at": "x"}',
            "not a valid v2 report: version",
        ),
    ],
)
def test_load_report_rejects_bad_files(tmp_path, name, content, message):
    path = tmp_path / name
    path.write_text(content)
    with pytest.raises(ReportLoadError, match=message) as excinfo:
        load_report(path)
    assert str(excinfo.value).startswith(f"{path}: ")


def test_load_report_rejects_consolidated_report(tmp_path):
    path = tmp_path / "job.json"
    path.write_text(consolidate({"node01": _report()}).model_dump_json())
    with pytest.raises(ReportLoadError, match="already a consolidated report"):
        load_report(path)


def test_load_report_rejects_object_without_version(tmp_path):
    path = tmp_path / "job-config.json"
    path.write_text('{"name": "my-job", "nodes": 4}')
    with pytest.raises(ReportLoadError, match="no version field"):
        load_report(path)


def test_load_report_rejects_invalid_utf8(tmp_path):
    path = tmp_path / "report.json.gz"
    path.write_bytes(b"\x1f\x8b\x08\x00\xff\xfe")
    with pytest.raises(ReportLoadError, match="not valid UTF-8"):
        load_report(path)


def test_consolidate_files_skips_yaml_with_invalid_date(tmp_path):
    paths = _write_nodes(tmp_path)
    bad = tmp_path / "node03.yaml"
    bad.write_text('version: "2"\ncollected_at: 2026-13-12\n')
    report, skipped = consolidate_files([*paths, bad])
    assert list(report.sources) == ["node01", "node02"]
    assert [str(e) for e in skipped] == [f"{bad}: not valid YAML"]


def test_consolidate_files_skips_invalid_utf8(tmp_path):
    paths = _write_nodes(tmp_path)
    binary = tmp_path / "node03.json"
    binary.write_bytes(b"\xff\xfe\x00")
    report, skipped = consolidate_files([*paths, binary])
    assert list(report.sources) == ["node01", "node02"]
    assert [str(e) for e in skipped] == [f"{binary}: not valid UTF-8"]


def test_load_report_reports_missing_file(tmp_path):
    path = tmp_path / "missing.json"
    with pytest.raises(ReportLoadError, match="can't read file"):
        load_report(path)


def test_consolidate_files_names_nodes_after_files(tmp_path):
    for name, stdout in (("node01.json", "a\n"), ("node02.yaml", "b\n")):
        report = _report(_result("hostname", stdout))
        fmt = "yaml" if name.endswith(".yaml") else "json"
        (tmp_path / name).write_text(_serialize(report.model_dump(mode="json"), fmt, compact=False))
    report, skipped = consolidate_files([tmp_path / "node02.yaml", tmp_path / "node01.json"])
    assert skipped == []
    assert list(report.sources) == ["node01", "node02"]
    assert report.differing == ["system/os/hostname"]


def test_consolidate_files_rejects_duplicate_node_names(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    paths = [tmp_path / "a" / "node01.json", tmp_path / "b" / "node01.json"]
    for path in paths:
        path.write_text(_report().model_dump_json())
    with pytest.raises(ReportLoadError, match="node name 'node01' is also used by"):
        consolidate_files(paths)


def _write_nodes(tmp_path: Path) -> list[str]:
    paths = []
    for name, stdout in (("node01", "a\n"), ("node02", "b\n")):
        path = tmp_path / f"{name}.json"
        path.write_text(_report(_result("uname", "Linux\n"), _result("hostname", stdout)).model_dump_json())
        paths.append(str(path))
    return paths


def _cli(*args: str) -> None:
    with patch("sys.argv", ["llmb-collector", "consolidate", *args]):
        main()


def test_cli_consolidate_prints_shared_layout(tmp_path, capsys):
    _cli(*_write_nodes(tmp_path))
    report = ConsolidatedReportV2.model_validate_json(capsys.readouterr().out)
    assert report.layout == "shared"
    assert list(report.sources) == ["node01", "node02"]
    assert report.differing == ["system/os/hostname"]


def test_cli_consolidate_per_node_to_yaml_file(tmp_path):
    out = tmp_path / "out" / "job.yaml"
    _cli(*_write_nodes(tmp_path), "--per-node", "--output", str(out))
    report = ConsolidatedReportV2.model_validate(yaml.safe_load(out.read_text()))
    assert report.layout == "per_node"
    assert report.shared is None
    assert report.differing == ["system/os/hostname"]


def test_cli_consolidate_indents_json_on_request(tmp_path, capsys):
    _cli(*_write_nodes(tmp_path), "--no-compact")
    assert capsys.readouterr().out.startswith('{\n  "version": "2"')


def test_cli_consolidate_skips_v1_report_with_warning(tmp_path, capsys):
    _cli(*_write_nodes(tmp_path), str(GOLDEN / "collect.json"))
    captured = capsys.readouterr()
    report = ConsolidatedReportV2.model_validate_json(captured.out)
    assert list(report.sources) == ["node01", "node02"]
    assert captured.err == (
        "llmb-collector consolidate: warning: skipped 1 input(s) that are not valid reports:\n"
        f"  {GOLDEN / 'collect.json'}: schema v1 reports can't be consolidated; "
        "collect with --schema-version 2\n"
    )


def test_cli_consolidate_fails_when_no_input_is_valid(tmp_path, capsys):
    argv = [str(GOLDEN / "collect.json")]
    with pytest.raises(SystemExit) as excinfo:
        _cli(*argv)
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "warning: skipped 1 input(s)" in captured.err
    assert captured.err.endswith("llmb-collector consolidate: error: no valid reports to consolidate\n")


@pytest.mark.parametrize("output", ["report.txt", "results", "{tmp_path}"])
def test_cli_consolidate_rejects_text_and_directory_output(tmp_path, capsys, output):
    argv = [*_write_nodes(tmp_path), "--output", output.format(tmp_path=tmp_path)]
    with pytest.raises(SystemExit) as excinfo:
        _cli(*argv)
    assert excinfo.value.code == 2
    assert "--output must be a .json, .yaml or .yml file" in capsys.readouterr().err


def test_cli_consolidate_requires_reports(capsys):
    with pytest.raises(SystemExit) as excinfo:
        _cli()
    assert excinfo.value.code == 2
    assert "the following arguments are required: REPORT" in capsys.readouterr().err


def test_consolidate_files_expands_wildcard_patterns(tmp_path):
    _write_nodes(tmp_path)
    report, _ = consolidate_files([str(tmp_path / "node*.json")])
    assert list(report.sources) == ["node01", "node02"]


def test_consolidate_files_mixes_patterns_and_paths(tmp_path):
    first, second = _write_nodes(tmp_path)
    report, _ = consolidate_files([first, str(tmp_path / "node0[2].json")])
    assert list(report.sources) == ["node01", "node02"]


def test_consolidate_files_skips_invalid_inputs(tmp_path):
    paths = _write_nodes(tmp_path)
    (tmp_path / "notes.json").write_text("{not json")
    (tmp_path / "job-config.json").write_text('{"name": "my-job"}')
    pattern = str(tmp_path / "missing-*.json")
    report, skipped = consolidate_files([*paths, tmp_path / "notes.json", tmp_path / "job-config.json", pattern])
    assert list(report.sources) == ["node01", "node02"]
    assert [str(e) for e in skipped] == [
        f"{pattern}: no files match",
        f"{tmp_path / 'notes.json'}: not valid JSON",
        f"{tmp_path / 'job-config.json'}: not a collector report (no version field)",
    ]


def test_consolidate_files_without_valid_reports_lists_skipped(tmp_path):
    (tmp_path / "notes.json").write_text("{not json")
    paths = [tmp_path / "notes.json"]
    with pytest.raises(NoValidReportsError, match="no valid reports") as excinfo:
        consolidate_files(paths)
    assert [e.path for e in excinfo.value.skipped] == paths


def test_consolidate_files_reads_existing_file_with_wildcard_in_name(tmp_path):
    path = tmp_path / "node[1].json"
    path.write_text(_report(_result("uname", "Linux\n")).model_dump_json())
    report, _ = consolidate_files([str(path)])
    assert list(report.sources) == ["node[1]"]


def test_cli_consolidate_expands_quoted_pattern(tmp_path, capsys):
    _write_nodes(tmp_path)
    _cli(str(tmp_path / "*.json"))
    report = ConsolidatedReportV2.model_validate_json(capsys.readouterr().out)
    assert list(report.sources) == ["node01", "node02"]
