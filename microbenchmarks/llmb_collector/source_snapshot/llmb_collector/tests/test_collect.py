# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for llmb_collector."""

import json
import os
import subprocess
from datetime import UTC, datetime
from unittest.mock import patch

import pytest
import yaml
from llmb_collector.collect import (
    COMMAND_TIMEOUT_S,
    HOST_COMMANDS,
    HOST_DOMAINS,
    NETWORK_COMMANDS,
    REDACTED_VALUE,
    CollectConfig,
    _detect_secrets_flags_value,
    _expand_names,
    _format_text_report,
    _resolve_commands,
    _run_command,
    _serialize,
    _write_to_dir,
    collect,
    collect_report,
)
from llmb_collector.command_loader import CommandSpec, Realm
from llmb_collector.models import CollectReportV1, CollectReportV2, CommandResult
from llmb_collector.parsers.lscpu import LscpuInfo
from llmb_collector.parsers.version import VersionInfo


def test_run_command_runs_the_command():
    result = _run_command(["echo", "hello"])
    assert result.returncode == 0
    assert "hello" in result.stdout
    assert result.cmdline == "echo hello"
    assert result.exception is None


def test_run_command_nonexistent():
    result = _run_command(["/nonexistent/binary"])
    assert result.returncode == -1
    assert result.exception is not None


class _FixedDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 11, 8, 12, 0, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("run_effect", "returncode", "exception", "timed_out"),
    [
        pytest.param(
            lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, "ok\n", ""),
            0,
            None,
            False,
            id="completed",
        ),
        pytest.param(
            subprocess.TimeoutExpired(["sleep", "5"], COMMAND_TIMEOUT_S),
            -1,
            "Command '['sleep', '5']' timed out after 60 seconds",
            True,
            id="timeout",
        ),
        pytest.param(
            FileNotFoundError(2, "No such file or directory", "sleep"),
            -1,
            "[Errno 2] No such file or directory: 'sleep'",
            False,
            id="not-found",
        ),
    ],
)
def test_run_command_records_timing(run_effect, returncode, exception, timed_out):
    with (
        patch("llmb_collector.collect.subprocess.run", side_effect=run_effect),
        patch("llmb_collector.collect.datetime", _FixedDatetime),
        patch("llmb_collector.collect.time") as mock_time,
    ):
        mock_time.monotonic.side_effect = [100.0, 102.5]
        result = _run_command(["sleep", "5"])
    assert result.started_at == "2026-11-08T12:00:00+00:00"
    assert result.duration_s == 2.5
    assert result.returncode == returncode
    assert result.exception == exception
    assert result.timed_out is timed_out


def test_expand_names_domain():
    got = _expand_names(["cpu", "gpu"], HOST_DOMAINS, list(HOST_COMMANDS))
    assert got == ["lscpu", "nvidia_smi", "nvidia_smi_topology"]


@pytest.mark.parametrize(
    ("domain", "name", "argv"),
    [
        ("hardware", "lspci", ["lspci", "-v"]),
        ("memory", "numa_topology", ["numactl", "-H"]),
        ("memory", "page_size", ["getconf", "PAGE_SIZE"]),
        ("memory", "numa_balancing", ["sysctl", "-n", "kernel.numa_balancing"]),
        ("os", "kernel_cmdline", ["cat", "/proc/cmdline"]),
    ],
)
def test_system_info_command_catalog(domain, name, argv):
    assert name in HOST_DOMAINS[domain]
    assert HOST_COMMANDS[name] == argv


@pytest.mark.parametrize(
    ("name", "executable", "script", "returncode", "stdout", "stderr"),
    [
        ("virtualization", "systemd-detect-virt", "echo none; exit 1", 0, "none\n", ""),
        ("virtualization", "systemd-detect-virt", "echo kvm", 0, "kvm\n", ""),
        (
            "virtualization",
            "systemd-detect-virt",
            "echo 'probe failed' >&2; exit 1",
            1,
            "",
            "probe failed\n",
        ),
        (
            "smmu_messages",
            "dmesg",
            "echo unrelated; echo 'SMMU ready'",
            0,
            "SMMU ready\n",
            "",
        ),
        ("smmu_messages", "dmesg", "echo unrelated", 0, "", ""),
        (
            "smmu_messages",
            "dmesg",
            "echo 'CmdQV ready'; echo 'nvda200c: queue enabled'; "
            "echo 'Kernel command line: cmdqv=on'; "
            "echo 'Unknown kernel command line parameters: nvda200c=on'",
            0,
            "CmdQV ready\nnvda200c: queue enabled\n",
            "",
        ),
        (
            "smmu_messages",
            "dmesg",
            "echo '[    0.000000] Kernel command line: arm-smmu rd.password=example'; "
            "echo '[    0.000001] Command line: arm-smmu rd.password=example'; "
            "echo '[    0.000002] [    T0] Kernel Command Line: arm-smmu rd.password=example'; "
            "echo '[    0.123456] arm-smmu: ready'",
            0,
            "[    0.123456] arm-smmu: ready\n",
            "",
        ),
        (
            "smmu_messages",
            "dmesg",
            "echo 'Kernel command line: arm-smmu rd.password=example'",
            0,
            "",
            "",
        ),
        (
            "smmu_messages",
            "dmesg",
            """echo 'Unknown kernel command line parameters "arm-smmu.foo=1 rd.password=short", """
            """will be passed to user space.'""",
            0,
            "",
            "",
        ),
        (
            "smmu_messages",
            "dmesg",
            """echo 'UNKNOWN KERNEL COMMAND LINE PARAMETERS "arm-smmu.foo=1 cifspass=example tail", """
            """will be passed to user space.'""",
            0,
            "",
            "",
        ),
        (
            "smmu_messages",
            "dmesg",
            """echo 'arm-smmu options "debug=1 rd.password=short"'""",
            0,
            'arm-smmu options "debug=1 rd.password=<redacted>"\n',
            "",
        ),
        (
            "smmu_messages",
            "dmesg",
            "echo 'Operation not permitted' >&2; exit 1",
            1,
            "",
            "Operation not permitted\n",
        ),
        (
            "nvidia_smi_topology",
            "nvidia-smi",
            r"printf '\033[1;32mGPU0\033[0m\n'",
            0,
            "GPU0\n",
            "",
        ),
        (
            "nvidia_smi_topology",
            "nvidia-smi",
            "echo 'no GPU' >&2; exit 7",
            7,
            "",
            "no GPU\n",
        ),
        (
            "slurm_topology_config",
            "scontrol",
            "echo 'TopologyPlugin = topology/tree'; "
            "echo 'TopologyParam = SwitchAsNodeRank'; echo 'OtherSetting = omitted'",
            0,
            "TopologyPlugin = topology/tree\nTopologyParam = SwitchAsNodeRank\n",
            "",
        ),
        (
            "slurm_topology_config",
            "scontrol",
            "echo 'controller unavailable' >&2; exit 1",
            1,
            "",
            "controller unavailable\n",
        ),
    ],
)
def test_system_info_command_wrappers(name, executable, script, returncode, stdout, stderr, tmp_path, monkeypatch):
    command = tmp_path / executable
    command.write_text(f"#!/bin/sh\n{script}\n")
    command.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)

    result = _run_command(HOST_COMMANDS[name], command_id=name)

    assert (result.returncode, result.stdout, result.stderr) == (
        returncode,
        stdout,
        stderr,
    )


def test_expand_names_individual():
    got = _expand_names(["lscpu", "free"], HOST_DOMAINS, list(HOST_COMMANDS))
    assert got == ["lscpu", "free"]


def test_expand_names_mixed():
    got = _expand_names(["cpu", "free"], HOST_DOMAINS, list(HOST_COMMANDS))
    assert "lscpu" in got
    assert "free" in got


@pytest.mark.parametrize(
    ("realm", "collect_list", "exclude_list", "expected"),
    [
        pytest.param(Realm.SYSTEM, None, None, list(HOST_COMMANDS), id="system-all"),
        pytest.param(
            Realm.SYSTEM,
            ["cpu", "gpu"],
            None,
            ["lscpu", "nvidia_smi", "nvidia_smi_topology"],
            id="system-whitelist",
        ),
        pytest.param(
            Realm.SYSTEM,
            None,
            ["gpu"],
            [n for n in HOST_COMMANDS if n not in {"nvidia_smi", "nvidia_smi_topology"}],
            id="system-blacklist",
        ),
        pytest.param(Realm.SYSTEM, ["host"], None, list(HOST_COMMANDS), id="system-alias-host"),
        pytest.param(
            Realm.SYSTEM,
            ["system"],
            None,
            list(HOST_COMMANDS),
            id="system-alias-system",
        ),
        pytest.param(Realm.NETWORK, None, None, list(NETWORK_COMMANDS), id="network-all"),
        pytest.param(
            Realm.NETWORK,
            ["interfaces"],
            None,
            ["ip", "ethtool"],
            id="network-whitelist",
        ),
        pytest.param(Realm.NETWORK, None, ["network"], [], id="network-blacklist-realm"),
        pytest.param(
            Realm.CONTAINER,
            ["gpu"],
            None,
            ["container_nvidia_smi"],
            id="container-whitelist",
        ),
    ],
)
def test_resolve_commands(realm, collect_list, exclude_list, expected):
    assert _resolve_commands(realm, collect_list, exclude_list) == expected


def test_unknown_realm_name_is_rejected():
    with pytest.raises(ValueError, match="'storage' is not a valid Realm"):
        Realm("storage")


@patch.dict(os.environ, {"LLMB_COLLECT_FOO": "1", "PATH": "/usr/bin"}, clear=False)
def test_collect_env():
    config = CollectConfig(
        host=False,
        container=False,
        env=True,
        env_pattern=r"^LLMB_",
    )
    data = collect(config)
    assert data["env"] is not None
    assert "LLMB_COLLECT_FOO" in data["env"]
    assert data["env"]["LLMB_COLLECT_FOO"] == "1"


@patch.dict(
    os.environ,
    {
        "CI": "true",
        "GITHUB_ACTIONS": "true",
        "GITLAB_CI": "true",
        "BUILDKITE_BUILD_ID": "123",
        "JENKINS_URL": "https://jenkins.example",
        "UNRELATED_VAR": "skip",
    },
    clear=True,
)
def test_collect_env_default_pattern_includes_known_pipeline_runners():
    config = CollectConfig(host=False, network=False, container=False, env=True)
    data = collect(config)

    assert data["env"] == {
        "BUILDKITE_BUILD_ID": "123",
        "CI": "true",
        "GITHUB_ACTIONS": "true",
        "GITLAB_CI": "true",
        "JENKINS_URL": "https://jenkins.example",
    }


@patch.dict(
    os.environ,
    {
        "UCX_TLS": "rc,cuda_copy",
        "NVSHMEM_BOOTSTRAP": "PMI",
        "OMPI_COMM_WORLD_RANK": "0",
        "PMIX_RANK": "0",
        "NVIDIA_VISIBLE_DEVICES": "all",
        "PMIX_SECURITY_KEY": "not-a-real-key",
        "UCXX_FOO": "skip",
        "MY_NVIDIA_VAR": "skip",
    },
    clear=True,
)
def test_collect_env_default_pattern_includes_communication_libraries():
    config = CollectConfig(host=False, network=False, container=False, env=True)
    data = collect(config)

    assert data["env"] == {
        "NVIDIA_VISIBLE_DEVICES": "all",
        "NVSHMEM_BOOTSTRAP": "PMI",
        "OMPI_COMM_WORLD_RANK": "0",
        "PMIX_RANK": "0",
        "PMIX_SECURITY_KEY": "<redacted>",
        "UCX_TLS": "rc,cuda_copy",
    }


@patch.dict(
    os.environ,
    {
        "GITHUB_ACTIONS": "true",
        "GITHUB_TOKEN": "ghs_secret",
        "CI_JOB_TOKEN": "gitlab_secret",
        "SYSTEM_ACCESSTOKEN": "azure_secret",
        "BUILDKITE_AGENT_TOKEN": "buildkite_secret",
        "PYTHON_VERSION": "3.12",
    },
    clear=True,
)
def test_collect_env_redacts_sensitive_values_by_default():
    config = CollectConfig(host=False, network=False, container=False, env=True)
    data = collect(config)

    assert data["env"] == {
        "BUILDKITE_AGENT_TOKEN": REDACTED_VALUE,
        "CI_JOB_TOKEN": REDACTED_VALUE,
        "GITHUB_ACTIONS": "true",
        "GITHUB_TOKEN": REDACTED_VALUE,
        "PYTHON_VERSION": "3.12",
        "SYSTEM_ACCESSTOKEN": REDACTED_VALUE,
    }


@patch.dict(os.environ, {"GITHUB_TOKEN": "ghs_secret"}, clear=True)
def test_collect_env_redaction_can_be_disabled():
    config = CollectConfig(
        host=False,
        network=False,
        container=False,
        env=True,
        redact_env=False,
    )
    data = collect(config)

    assert data["env"] == {"GITHUB_TOKEN": "ghs_secret"}


@patch.dict(os.environ, {"CI_RUN_ID": "value-scanner-secret"}, clear=True)
@patch("llmb_collector.collect._detect_secrets_flags_value", return_value=True)
def test_collect_env_uses_optional_value_secret_detection(_mock_detect):
    config = CollectConfig(host=False, network=False, container=False, env=True)
    data = collect(config)

    assert data["env"] == {"CI_RUN_ID": REDACTED_VALUE}


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize(
    ("command_id", "argv"),
    [
        ("kernel_cmdline", ["read-boot-args", "--custom"]),
        ("boot_args", ["cat", "/proc/cmdline"]),
        ("boot_args", ["sh", "-c", "cat /proc/cmdline"]),
    ],
)
def test_collect_redacts_kernel_cmdline_stdout(version, command_id, argv):
    spec = CommandSpec(
        id=command_id,
        argv=argv,
        description="Test boot arguments",
        realm=Realm.SYSTEM,
        domain="os",
        source="test",
    )
    stdout = (
        'quiet iommu.passthrough=1  rd.password="example with spaces" '
        'corp_API_TOKEN=example "rd.cookie=another example" '
        'custom=flagged-by-value empty= console="ttyS0 115200"\n'
    )
    config = CollectConfig(network=False, env=False, redact_env=False, host_collect=[command_id])
    with (
        patch.dict(HOST_COMMANDS, {spec.id: spec.argv}),
        patch.dict("llmb_collector.collect._COMMAND_REGISTRY.commands", {spec.id: spec}),
        patch(
            "llmb_collector.collect.subprocess.run",
            return_value=subprocess.CompletedProcess(spec.argv, 0, stdout, ""),
        ) as run,
        patch(
            "llmb_collector.collect._detect_secrets_flags_value",
            side_effect=lambda value: value == "flagged-by-value",
        ),
    ):
        report = collect_report(config, version=version)

    assert run.call_args.args[0] == spec.argv
    if version == 1:
        result = report.system[command_id]
    else:
        result = report.system.domains["os"].commands[command_id]
    assert result.stdout == (
        "quiet iommu.passthrough=1  rd.password=<redacted> "
        'corp_API_TOKEN=<redacted> rd.cookie=<redacted> '
        'custom=<redacted> empty= console="ttyS0 115200"\n'
    )


@pytest.mark.parametrize(
    ("stdout", "expected"),
    [
        (
            "inst.vncpassword=short rd.password=short",
            "inst.vncpassword=<redacted> rd.password=<redacted>",
        ),
        (
            "cifspass=example bypass=1 iommu.passthrough=1",
            "cifspass=<redacted> bypass=1 iommu.passthrough=1",
        ),
        (
            "sysctl.net.ipv4.tcp_syncookies=1 sysctl.fs.verity.require_signatures=1 " "secretmem.enable=1",
            "sysctl.net.ipv4.tcp_syncookies=1 sysctl.fs.verity.require_signatures=1 " "secretmem.enable=1",
        ),
        (
            "cifsroot=//srv/share,username=u,password=p,pass=q",
            "cifsroot=//srv/share,username=u,password=<redacted>,pass=<redacted>",
        ),
        (
            'cifsroot=//srv/share,password="example, with space",ro',
            "cifsroot=//srv/share,password=<redacted>,ro",
        ),
        (
            'cifsroot="//srv/share, password=two words,ro"',
            'cifsroot="//srv/share, password=<redacted>,ro"',
        ),
        ("cifsroot=//srv/share,username=u,ro", "cifsroot=//srv/share,username=u,ro"),
        (
            "rootflags=password=short rootflags=ro",
            "rootflags=password=<redacted> rootflags=ro",
        ),
        (
            "rd.password=example\u00a0tail\tquiet\viommu.passthrough=1",
            "rd.password=<redacted>\tquiet\viommu.passthrough=1",
        ),
    ],
)
def test_kernel_cmdline_redaction_boundaries(stdout, expected):
    argv = ["cat", "/proc/cmdline"]
    with patch(
        "llmb_collector.collect.subprocess.run",
        return_value=subprocess.CompletedProcess(argv, 0, stdout, ""),
    ):
        result = _run_command(argv, command_id="kernel_cmdline")

    assert result.stdout == expected


@pytest.mark.parametrize(
    ("stdout", "expected"),
    [
        ("inst.repo=https://user:pw@host/os", "inst.repo=<redacted>"),
        ('inst.repo="ftp://user:pw@host/os"', "inst.repo=<redacted>"),
        ("options=repo=https://user:pw@host/os", "options=repo=<redacted>"),
        (
            "options=repo=https://user:pw@host/os,https://user:pw@host/os?k=v,ro",
            "options=repo=<redacted>,<redacted>,ro",
        ),
        ("inst.repo=https://host/os", "inst.repo=https://host/os"),
        ("inst.repo=https://host/os?note=user:pw@host", "inst.repo=https://host/os?note=user:pw@host"),
        ("root=iscsi:alice:pw@192.0.2.1::::iqn.example", "root=<redacted>"),
        (
            "root=iscsi:alice:example/phrase@192.0.2.1::::iqn.2009-06.example:target",
            "root=<redacted>",
        ),
        ("root=iscsi:alice:example?#phrase@192.0.2.1::::iqn.example", "root=<redacted>"),
        ("endpoint=alice:pw@192.0.2.1", "endpoint=alice:pw@192.0.2.1"),
        ("inst.proxy=alice:pw@proxy:3128", "inst.proxy=<redacted>"),
        ("proxy=alice:pw@proxy:3128", "proxy=<redacted>"),
        ("options=proxy=alice:pw@proxy:3128", "options=proxy=<redacted>"),
        ("inst.proxy=proxy:3128", "inst.proxy=proxy:3128"),
        ("inst.proxy=http://proxy:3128", "inst.proxy=http://proxy:3128"),
        ("video=DP-1:1920x1080@60", "video=DP-1:1920x1080@60"),
        (
            "mtdparts=spi0.0:256k(u-boot)@0,512k@0x40000(kernel)",
            "mtdparts=spi0.0:256k(u-boot)@0,512k@0x40000(kernel)",
        ),
        (
            "root=iscsi:192.0.2.1::::iqn.example console=ttyS0,115200",
            "root=iscsi:192.0.2.1::::iqn.example console=ttyS0,115200",
        ),
    ],
)
def test_kernel_cmdline_redacts_userinfo_without_detector(stdout, expected):
    argv = ["cat", "/proc/cmdline"]
    with (
        patch(
            "llmb_collector.collect.subprocess.run",
            return_value=subprocess.CompletedProcess(argv, 0, stdout, ""),
        ),
        patch("llmb_collector.collect._detect_secrets_flags_value", return_value=False),
    ):
        result = _run_command(argv, command_id="kernel_cmdline")

    assert result.stdout == expected


def test_kernel_cmdline_scans_each_comma_field_for_secrets():
    argv = ["cat", "/proc/cmdline"]
    stdout = 'options="before,password=example,flagged-bare,custom=flagged-value,after"'
    with (
        patch(
            "llmb_collector.collect.subprocess.run",
            return_value=subprocess.CompletedProcess(argv, 0, stdout, ""),
        ),
        patch(
            "llmb_collector.collect._detect_secrets_flags_value",
            side_effect=lambda value: value in {"flagged-bare", "flagged-value"},
        ) as scan,
    ):
        result = _run_command(argv, command_id="kernel_cmdline")

    assert result.stdout == 'options="before,password=<redacted>,<redacted>,custom=<redacted>,after"'
    assert [call.args[0] for call in scan.call_args_list] == [
        "before",
        "flagged-bare",
        "flagged-value",
        "after",
    ]


@pytest.mark.parametrize("value", ["short-value", "https://example.org/status"])
def test_detect_secrets_skips_short_values_and_ordinary_urls(value):
    with patch("llmb_collector.collect.importlib.import_module") as import_detector:
        assert not _detect_secrets_flags_value(value)

    import_detector.assert_not_called()


@patch("llmb_collector.collect._run_command")
def test_collect_host_respects_config(mock_run):
    mock_run.return_value = CommandResult(cmdline="test", returncode=0, stdout="out")
    config = CollectConfig(
        host=True,
        network=False,
        container=False,
        env=False,
        host_collect=["lscpu"],
    )
    data = collect(config)
    assert "system" in data
    assert list(data["system"]) == ["lscpu"]
    assert data["network"] is None
    assert data["container"] is None
    assert data["env"] is None


@patch("llmb_collector.collect._run_command")
def test_collect_network_is_own_group(mock_run):
    mock_run.return_value = CommandResult(cmdline="test", returncode=0, stdout="out")
    config = CollectConfig(
        host=True,
        container=False,
        env=False,
        host_collect=["network"],
    )
    data = collect(config)
    assert data["system"] == {}
    assert set(data["network"]) == set(NETWORK_COMMANDS)


def test_collect_has_version_and_timestamp():
    with patch("llmb_collector.collect._run_command") as mock_run:
        mock_run.return_value = CommandResult(cmdline="", returncode=0)
        config = CollectConfig(host=True, container=False, env=False, host_collect=["lscpu"])
        data = collect(config)
    assert data["version"] == "1"
    assert "collected_at" in data


def _fake_run(argv, **_kwargs):
    stdout = "slurm 23.02.5\n" if argv[0] == "sinfo" else '{"lscpu": [{"field": "CPU(s):", "data": "8"}]}\n'
    return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")


def test_collect_report_v2_nests_results_by_realm_and_domain():
    config = CollectConfig(
        host=True,
        network=False,
        container=False,
        env=False,
        host_collect=["sinfo_version", "lscpu"],
    )
    with patch("llmb_collector.collect.subprocess.run", side_effect=_fake_run):
        report = collect_report(config, version=2)

    assert isinstance(report, CollectReportV2)
    assert report.network is None
    assert report.container is None
    assert report.env is None
    domains = report.system.domains
    assert set(domains) == {"cpu", "software"}
    sinfo = domains["software"].commands["sinfo_version"]
    assert sinfo.argv == ["sinfo", "--version"]
    assert sinfo.command == "sinfo --version"
    assert sinfo.exit_code == 0
    assert sinfo.parsed == VersionInfo(name="slurm", version="23.02.5")
    lscpu = domains["cpu"].commands["lscpu"]
    assert lscpu.parsed == LscpuInfo(cpus=8)
    assert lscpu.parse_error is None


def test_collect_report_v1_matches_collect():
    config = CollectConfig(
        host=True,
        network=False,
        container=False,
        env=False,
        host_collect=["sinfo_version"],
    )
    with patch("llmb_collector.collect.subprocess.run", side_effect=_fake_run):
        report = collect_report(config)
        data = collect(config)

    assert isinstance(report, CollectReportV1)
    assert report.system["sinfo_version"].parsed == VersionInfo(name="slurm", version="23.02.5")
    assert data["system"] == report.model_dump()["system"]


def test_collect_report_rejects_unknown_version():
    config = CollectConfig(host=False, network=False, container=False, env=True)
    with pytest.raises(ValueError, match="unsupported schema version: 3"):
        collect_report(config, version=3)


def test_serialize_json():
    data = {"version": "1", "x": 2}
    s = _serialize(data, "json", compact=True)
    assert " " not in s or "\n" not in s
    loaded = json.loads(s)
    assert loaded == data


def test_serialize_json_no_compact():
    data = {"version": "1"}
    s = _serialize(data, "json", compact=False)
    assert "\n" in s
    json.loads(s)


def test_serialize_json_omits_disabled_collectors():
    data = {"version": "1", "system": None, "container": {"x": 1}, "env": None}
    s = _serialize(data, "json", compact=True)
    loaded = json.loads(s)
    assert "system" not in loaded
    assert "env" not in loaded
    assert loaded["container"] == {"x": 1}


def test_serialize_json_omits_none_exception():
    data = {"system": {"lscpu": {"returncode": 0, "exception": None}}}
    s = _serialize(data, "json", compact=True)
    loaded = json.loads(s)
    assert "exception" not in loaded["system"]["lscpu"]


def test_serialize_yaml():
    data = {"version": "1", "a": [1, 2]}
    s = _serialize(data, "yaml", compact=True)
    assert "version" in s
    assert "1" in s
    assert "{version:" not in s
    assert "\na:\n- 1\n- 2\n" in s


def test_serialize_yaml_multiline_strings_use_literal_blocks():
    data = {"stdout": "line1\nline2\n", "stderr": ""}
    s = _serialize(data, "yaml", compact=True)
    assert "stdout: |" in s
    assert "  line1\n  line2\n" in s
    assert "\\n" not in s


def test_serialize_yaml_tabbed_multiline_strings_use_literal_blocks():
    data = {"stdout": "x\n\ty\t \n", "stderr": "a\n\tb\t \n"}
    s = _serialize(data, "yaml", compact=True)
    assert "stdout: |" in s
    assert "stderr: |" in s
    assert "\\n" not in s


@pytest.mark.parametrize("stdout", ["abc\n", "a\nb\n", "a\nb", "a\n\n"])
def test_serialize_yaml_keeps_trailing_newlines(stdout):
    data = {"system": {"cmd": {"stdout": stdout, "stderr": ""}}}
    loaded = yaml.safe_load(_serialize(data, "yaml", compact=True))
    assert loaded["system"]["cmd"]["stdout"] == stdout


def test_serialize_yaml_control_chars_use_literal_blocks():
    data = {"stdout": "line1\n\x1b[31mline2\x1b[0m\n"}
    s = _serialize(data, "yaml", compact=True)
    assert "stdout: |" in s
    assert "\\x1b" not in s
    assert "\\n" not in s


def test_serialize_yaml_parses_json_stdout_as_yaml():
    data = {"system": {"lscpu": {"stdout": "{\"a\": 1, \"b\": [2, 3]}"}}}
    s = _serialize(data, "yaml", compact=True)
    assert "stdout:\n" in s
    assert "  a: 1\n" in s
    assert "  b:\n" in s
    assert "{\\\"a\\\"" not in s


def test_serialize_yaml_omits_disabled_collectors():
    data = {"version": "1", "network": None, "container": {"x": 1}, "env": None}
    s = _serialize(data, "yaml", compact=True)
    assert "\nnetwork:" not in s
    assert "\nenv:" not in s
    assert "\ncontainer:\n" in s


def test_serialize_yaml_omits_none_exception():
    data = {"container": {"container_nvidia_smi": {"returncode": 0, "exception": None}}}
    s = _serialize(data, "yaml", compact=True)
    assert "\nexception:" not in s


def test_serialize_text():
    data = {
        "collected_at": "2025-01-01T00:00:00Z",
        "system": {
            "lscpu": {
                "stdout": "cpu info",
                "stderr": "",
                "cmdline": "",
                "returncode": 0,
                "exception": None,
            }
        },
        "container": None,
        "env": None,
    }
    s = _format_text_report(data)
    assert "=== System" in s or "lscpu" in s
    assert "cpu info" in s


def test_write_to_dir(tmp_path):
    data = {
        "system": {
            "lscpu": {
                "cmdline": "lscpu --json",
                "returncode": 0,
                "stdout": "{}",
                "stderr": "",
                "exception": None,
            },
        },
        "container": None,
        "env": {"FOO": "bar"},
    }
    _write_to_dir(data, tmp_path)
    cloudperf = tmp_path / "_cloudperf"
    assert cloudperf.is_dir()
    env_content = (cloudperf / "job_envs.json").read_text()
    assert json.loads(env_content) == {"FOO": "bar"}
    assert (cloudperf / "lscpu" / "cmdline").read_text() == "lscpu --json"
    assert (cloudperf / "lscpu" / "stdout").read_text() == "{}"
    assert (cloudperf / "lscpu" / "returncode").read_text() == "0"


def test_cli_format_json(capsys):
    with patch("llmb_collector.cli.collect") as mock_collect:
        mock_collect.return_value = {"version": "1", "test": True}
        with patch("sys.argv", ["llmb-collect", "collect", "--format", "json", "--host"]):
            from llmb_collector.cli import main

            main()
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["version"] == "1"
    assert data["test"] is True


def test_cli_format_yaml(capsys):
    with patch("llmb_collector.cli.collect") as mock_collect:
        mock_collect.return_value = {"version": "1"}
        with patch("sys.argv", ["llmb-collect", "collect", "--format", "yaml", "--host"]):
            from llmb_collector.cli import main

            main()
    out = capsys.readouterr().out
    assert "version" in out
    assert "1" in out


def test_cli_output_to_file(tmp_path):
    out_file = tmp_path / "report.json"
    with (
        patch(
            "sys.argv",
            ["llmb-collect", "collect", "--host-collect", "lscpu", "--output", str(out_file)],
        ),
        patch("llmb_collector.cli.collect") as mock_collect,
    ):
        mock_collect.return_value = {"version": "1"}
        from llmb_collector.cli import main

        main()
    assert out_file.exists()
    data = json.loads(out_file.read_text())
    assert data["version"] == "1"


def test_cli_output_to_directory(tmp_path):
    out_dir = tmp_path / "results"
    out_dir.mkdir()
    with (
        patch(
            "sys.argv",
            ["llmb-collect", "collect", "--output", str(out_dir), "--network-collect", "network"],
        ),
        patch("llmb_collector.cli.collect") as mock_collect,
    ):
        mock_collect.return_value = {
            "system": None,
            "container": None,
            "env": {"X": "1"},
        }
        from llmb_collector.cli import main

        main()
    cloudperf = out_dir / "_cloudperf"
    assert cloudperf.is_dir()
    assert (cloudperf / "job_envs.json").exists()


def test_cli_schema_version_2_prints_v2_json(capsys):
    argv = [
        "llmb-collect",
        "collect",
        "--host-collect",
        "sinfo_version",
        "--schema-version",
        "2",
    ]
    with (
        patch("sys.argv", argv),
        patch("llmb_collector.collect.subprocess.run", side_effect=_fake_run),
    ):
        from llmb_collector.cli import main

        main()
    data = json.loads(capsys.readouterr().out)
    assert data["version"] == "2"
    sinfo = data["system"]["domains"]["software"]["commands"]["sinfo_version"]
    assert sinfo["parsed"]["class_name"] == "VersionInfo"
    assert sinfo["parsed"]["version"] == "23.02.5"


@pytest.mark.parametrize("version", ["1", "2"])
def test_cli_collection_summary_reports_failures_in_all_realms(version, capsys):
    argv = [
        "llmb-collect",
        "collect",
        "--host-collect",
        "nvidia_smi,lscpu",
        "--network-collect",
        "ibstat",
        "--container-collect",
        "container_python3_version",
        "--schema-version",
        version,
    ]
    results = [
        subprocess.CompletedProcess(["nvidia-smi", "-q"], 1, "", "failed"),
        subprocess.CompletedProcess(["lscpu", "--json"], 0, "", ""),
        FileNotFoundError("ibstat"),
        subprocess.TimeoutExpired(["python3", "--version"], COMMAND_TIMEOUT_S),
    ]
    with (
        patch("sys.argv", argv),
        patch("llmb_collector.collect.subprocess.run", side_effect=results),
    ):
        from llmb_collector.cli import main

        main()

    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["version"] == version
    assert captured.err == (
        "Collection complete: 4 commands, 1 succeeded, 3 failed " "(nvidia_smi, ibstat, container_python3_version)\n"
    )


def test_cli_collection_summary_after_file_output(tmp_path, capsys):
    path = tmp_path / "report.json"
    argv = ["llmb-collect", "collect", "--host-collect", "lscpu", "--output", str(path)]
    result = subprocess.CompletedProcess(["lscpu", "--json"], 0, "", "")
    with (
        patch("sys.argv", argv),
        patch("llmb_collector.collect.subprocess.run", return_value=result),
    ):
        from llmb_collector.cli import main

        main()

    captured = capsys.readouterr()
    assert json.loads(path.read_text())["system"]["lscpu"]["returncode"] == 0
    assert captured.out == ""
    assert captured.err == "Collection complete: 1 commands, 1 succeeded, 0 failed\n"


def test_cli_no_collection_summary_when_output_fails(capsys):
    with (
        patch("sys.argv", ["llmb-collect", "collect", "--env"]),
        patch("llmb_collector.cli._write_output", side_effect=OSError("output failed")),
        pytest.raises(OSError, match="output failed"),
    ):
        from llmb_collector.cli import main

        main()

    assert capsys.readouterr().err == ""


def test_cli_collection_stdout_stays_json_without_stderr(capsys):
    with (
        patch("sys.argv", ["llmb-collect", "collect", "--env"]),
        patch("sys.stderr", None),
    ):
        from llmb_collector.cli import main

        main()

    captured = capsys.readouterr()
    assert json.loads(captured.out)["version"] == "1"
    assert captured.err == ""


@pytest.mark.parametrize(
    ("output_args", "target"),
    [
        (["--format", "text"], "text output"),
        (["--output", "report.txt"], "text output"),
        (["--output", "{tmp_path}"], "directory output"),
        (["--output", "results"], "directory output"),
    ],
)
def test_cli_schema_version_2_rejects_text_and_directory_output(output_args, target, tmp_path, capsys):
    output_args = [arg.format(tmp_path=tmp_path) for arg in output_args]
    argv = ["llmb-collect", "collect", "--env", "--schema-version", "2", *output_args]
    with (
        patch("sys.argv", argv),
        patch("llmb_collector.cli.collect_report") as mock_collect_report,
    ):
        from llmb_collector.cli import main

        with pytest.raises(SystemExit) as exc_info:
            main()
    assert exc_info.value.code == 2
    assert f"not {target}" in capsys.readouterr().err
    mock_collect_report.assert_not_called()


def test_cli_network_flag_sets_config(capsys):
    with patch("llmb_collector.cli.collect") as mock_collect:
        mock_collect.return_value = {"version": "1"}
        with patch("sys.argv", ["llmb-collect", "collect", "--host", "--format", "json"]):
            from llmb_collector.cli import main

            main()

    _ = capsys.readouterr().out
    config = mock_collect.call_args.args[0]
    assert config.network is False


def test_cli_host_and_host_collect_are_mutually_exclusive():
    with patch("sys.argv", ["llmb-collect", "collect", "--host", "--host-collect", "cpu"]):
        from llmb_collector.cli import main

        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 2


def test_cli_network_and_network_collect_are_mutually_exclusive():
    with patch("sys.argv", ["llmb-collect", "collect", "--network", "--network-collect", "network"]):
        from llmb_collector.cli import main

        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 2


def test_cli_list_prints_and_exits_without_collect(capsys):
    with (
        patch("llmb_collector.cli.collect") as mock_collect,
        patch("sys.argv", ["llmb-collect", "list"]),
    ):
        from llmb_collector.cli import main

        main()

    captured = capsys.readouterr()
    assert "Available domains and sub-collectors:" in captured.out
    assert "Host domains:" in captured.out
    assert "Network domains:" in captured.out
    assert "Container domains:" in captured.out
    assert "cpu: lscpu" in captured.out
    assert "gpu: nvidia_smi, nvidia_smi_topology" in captured.out
    assert "hardware: lspci" in captured.out
    assert "interfaces: ip, ethtool" in captured.out
    assert "infiniband: ibstat, ibstat_list" in captured.out
    assert "runtime: container_python3_version" in captured.out
    assert "gpu: container_nvidia_smi" in captured.out
    mock_collect.assert_not_called()


def test_cli_list_network_prints_network_only(capsys):
    with (
        patch("llmb_collector.cli.collect") as mock_collect,
        patch("sys.argv", ["llmb-collect", "list", "network"]),
    ):
        from llmb_collector.cli import main

        main()

    captured = capsys.readouterr()
    assert "Available network domains and sub-collectors:" in captured.out
    assert "interfaces: ip, ethtool" in captured.out
    assert "infiniband: ibstat, ibstat_list" in captured.out
    assert "Host domains:" not in captured.out
    assert "Container domains:" not in captured.out
    mock_collect.assert_not_called()


def test_cli_requires_at_least_one_collection_target(capsys):
    with (
        patch("llmb_collector.cli.collect") as mock_collect,
        patch("sys.argv", ["llmb-collect", "collect"]),
    ):
        from llmb_collector.cli import main

        main()

    captured = capsys.readouterr()
    assert "At least one collection target must be enabled" in captured.err
    assert "Host/system (enable with --host)" in captured.err
    assert "Network (enable with --network)" in captured.err
    assert "Container (enable with --container)" in captured.err
    assert "Environment (enable with --env)" in captured.err
    assert "nvidia-smi -q" in captured.err
    assert "lscpu --json" in captured.err
    mock_collect.assert_not_called()


def test_cli_validate_config_prints_findings(capsys):
    with patch("sys.argv", ["llmb-collect", "validate-config"]):
        from llmb_collector.cli import main

        main()

    captured = capsys.readouterr()
    assert "Command config findings:" in captured.out
    assert "duplicate_argv" in captured.out
    assert "nvidia_smi" in captured.out
    assert "container_nvidia_smi" in captured.out
    assert "unknown_parser" not in captured.out


def _write_commands(root, realm, domain, commands):
    realm_dir = root / realm
    realm_dir.mkdir(parents=True, exist_ok=True)
    (realm_dir / f"{domain}.yaml").write_text(yaml.safe_dump({"commands": commands}))


def test_cli_validate_config_reports_unknown_parser(tmp_path, capsys):
    _write_commands(
        tmp_path,
        "system",
        "software",
        {
            "sinfo_version": {"argv": ["sinfo", "--version"], "parser": "verison"},
            "enroot_version": {"argv": ["enroot", "version"], "parser": "version"},
            "free": {"argv": ["free"], "parser": None},
        },
    )
    _write_commands(tmp_path, "network", "interfaces", {"ip": {"argv": ["ip", "link"]}})
    _write_commands(tmp_path, "container", "runtime", {"py": {"argv": ["python3", "-V"]}})

    with (
        patch.dict(os.environ, {"LLMB_COMMANDS_DIR": str(tmp_path)}),
        patch("sys.argv", ["llmb-collect", "validate-config"]),
    ):
        from llmb_collector.cli import main

        main()

    out = capsys.readouterr().out
    source = tmp_path / "system" / "software.yaml"
    assert out == (
        "Command config findings:\n"
        "- [error] unknown_parser: sinfo_version\n"
        "  sinfo_version: unknown parser 'verison'; "
        "registered: dmi, dpkg_status, ethtool, free, hostnamectl, ibstat, ibstat_list, "
        "ibv_devices, ibv_devinfo, ip_link, lsb_release, lsblk, lscpu, nvidia_smi, os_release, "
        "rdma_dev, rdma_link, rdma_statistic, uname, version "
        f"({source})\n"
    )


def test_cli_validate_config_ok_message(tmp_path, capsys):
    _write_commands(tmp_path, "system", "software", {"free": {"argv": ["free"]}})
    _write_commands(tmp_path, "network", "interfaces", {"ip": {"argv": ["ip", "link"]}})
    _write_commands(tmp_path, "container", "runtime", {"py": {"argv": ["python3", "-V"]}})

    with (
        patch.dict(os.environ, {"LLMB_COMMANDS_DIR": str(tmp_path)}),
        patch("sys.argv", ["llmb-collect", "validate-config"]),
    ):
        from llmb_collector.cli import main

        main()

    assert capsys.readouterr().out == (
        "Command config OK: no duplicate or near-duplicate commands " "and no unknown parsers found.\n"
    )
