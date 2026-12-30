# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenShell runtime wiring around the Harbor adapter, with every OpenShell CLI call mocked."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import threading
import time
import uuid
from unittest import mock

import pytest
from tasktrace_capture.openshell import client
from tasktrace_capture.runtimes import (
    runtime_cleanup,
    runtime_import_path,
    runtime_preflight_checks,
)

BIN = "/usr/local/bin/openshell"
BIN_ENV = "TASKTRACE_CAPTURE_OPENSHELL_BIN"
OWNER_LABEL = "tasktrace-capture-owner"
CACHE_OK = ("claude-code cache version (expected x)", True, "")
RUN = "tasktrace_capture.openshell.client.subprocess.run"
WHICH = "tasktrace_capture.openshell.client.shutil.which"


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    monkeypatch.delenv(BIN_ENV, raising=False)
    for name in [name for name in os.environ if name.endswith(("_BASE_URL", "_API_BASE"))]:
        monkeypatch.delenv(name)


def _done(returncode=0, stdout="", stderr=""):
    return mock.Mock(returncode=returncode, stdout=stdout, stderr=stderr)


def _sandbox(name, owner="rt123", phase="Ready"):
    return {"name": name, "labels": {OWNER_LABEL: owner}, "phase": phase}


def _listing(*records):
    """``openshell sandbox list -o json`` output as OpenShell v0.1.4 prints it."""
    return _done(stdout=json.dumps({"sandboxes": list(records), "next_page_token": ""}))


def _gateway_info(*drivers):
    """``openshell gateway info -o json`` output as OpenShell v0.1.4 prints it."""
    compute = [{"name": d, "capabilities": {"driver_name": d, "driver_version": "0.1.4"}} for d in drivers]
    return _done(stdout=json.dumps({"compute_drivers": compute, "status": "healthy", "version": "0.1.4"}))


CONNECTED = "Gateway: local\nServer: https://127.0.0.1:17670\nStatus: Connected\nVersion: 0.1.4\n"
DRIVER_OK = ("openshell gateway uses the Docker compute driver (docker)", True, mock.ANY)


HOST_OK = ("Linux kernel 6.2 or newer (6.8.0)", True, "")
HOST_CHECKS = "tasktrace_capture.openshell.host.host_checks"


def _preflight(run_side_effect, which=BIN):
    with mock.patch(WHICH, return_value=which), mock.patch(RUN, side_effect=run_side_effect) as run_mock, mock.patch(
        "tasktrace_capture.runtimes._claude_code_cache_check", return_value=CACHE_OK
    ), mock.patch(HOST_CHECKS, return_value=[HOST_OK]):
        checks = runtime_preflight_checks("openshell")
    return checks, run_mock


def test_registered_import_path_resolves_to_a_harbor_environment():
    from harbor.environments.base import BaseEnvironment

    module_name, _, class_name = runtime_import_path("openshell").partition(":")
    environment = getattr(importlib.import_module(module_name), class_name)
    assert issubclass(environment, BaseEnvironment)


def test_binary_defaults_to_openshell_on_path():
    with mock.patch(WHICH, return_value=BIN) as which:
        assert client.openshell_binary() == BIN
    which.assert_called_once_with("openshell")


def test_binary_override_uses_explicit_executable(tmp_path, monkeypatch):
    explicit = tmp_path / "openshell-0.1.4"
    explicit.write_text("#!/bin/sh\n")
    explicit.chmod(0o755)
    monkeypatch.setenv(BIN_ENV, str(explicit))
    assert client.openshell_binary() == str(explicit)


def test_binary_override_never_falls_back_to_path(tmp_path, monkeypatch):
    on_path = tmp_path / "bin"
    on_path.mkdir()
    (on_path / "openshell").write_text("#!/bin/sh\n")
    (on_path / "openshell").chmod(0o755)
    monkeypatch.setenv("PATH", str(on_path))
    monkeypatch.setenv(BIN_ENV, str(tmp_path / "missing" / "openshell"))
    assert client.openshell_binary() is None


def test_cli_calls_ask_for_plain_output_and_never_read_stdin():
    with mock.patch(RUN, return_value=_done(stdout="openshell 0.1.4")) as run_mock:
        result = client.run(BIN, "--version", timeout=5)
    assert result.stdout == "openshell 0.1.4"
    kwargs = run_mock.call_args.kwargs
    assert kwargs["env"]["NO_COLOR"] == "1" and kwargs["env"]["OPENSHELL_COLOR"] == "never"
    assert kwargs["stdin"] is subprocess.DEVNULL


@pytest.mark.parametrize("error", [subprocess.TimeoutExpired(cmd=[BIN], timeout=5), OSError("exec format error")])
def test_cli_call_that_cannot_complete_returns_none(error):
    with mock.patch(RUN, side_effect=error):
        assert client.run(BIN, "status", timeout=5) is None


def test_preflight_passes_with_cli_and_connected_gateway():
    checks, run_mock = _preflight([_done(stdout="openshell 0.1.4\n"), _done(stdout=CONNECTED), _gateway_info("docker")])
    assert [label for label, _, _ in checks] == [
        HOST_OK[0],
        f"openshell CLI on PATH ({BIN})",
        "openshell CLI runs (openshell 0.1.4)",
        "openshell gateway reachable (`openshell status`)",
        "openshell versions (CLI 0.1.4, gateway 0.1.4)",
        DRIVER_OK[0],
        CACHE_OK[0],
    ]
    assert all(passed for _, passed, _ in checks)
    assert [c.args[0] for c in run_mock.call_args_list] == [
        [BIN, "--version"],
        [BIN, "status"],
        [BIN, "gateway", "info", "-o", "json"],
    ]


def test_preflight_rejects_gateway_without_docker_driver():
    checks, _ = _preflight([_done(stdout="openshell 0.1.4"), _done(stdout=CONNECTED), _gateway_info("podman")])
    label, passed, hint = checks[-2]
    assert label == "openshell gateway uses the Docker compute driver (podman)"
    assert passed is False
    assert "OPENSHELL_COMPUTE_DRIVER=docker" in hint


@pytest.mark.parametrize(
    "info",
    [
        _done(returncode=1, stderr="permission denied"),
        _done(stdout="Gateway Info\n"),
        subprocess.TimeoutExpired(cmd=[BIN], timeout=15),
    ],
    ids=["error", "not-json", "timeout"],
)
def test_preflight_does_not_block_on_unknown_compute_driver(info):
    checks, _ = _preflight([_done(stdout="openshell 0.1.4"), _done(stdout=CONNECTED), info])
    assert checks[-2] == ("openshell compute driver (unknown; Docker required)", True, "")


def test_preflight_missing_cli_points_to_install_and_override():
    checks, run_mock = _preflight([], which=None)
    assert checks == [HOST_OK, ("openshell CLI on PATH", False, mock.ANY), CACHE_OK]
    hint = checks[1][2]
    assert BIN_ENV in hint and client.DOCS_URL in hint
    run_mock.assert_not_called()


def test_preflight_reports_invalid_override_without_path_fallback(tmp_path, monkeypatch):
    missing = str(tmp_path / "nope" / "openshell")
    monkeypatch.setenv(BIN_ENV, missing)
    with mock.patch(RUN) as run_mock, mock.patch(
        "tasktrace_capture.runtimes._claude_code_cache_check", return_value=CACHE_OK
    ), mock.patch(HOST_CHECKS, return_value=[HOST_OK]):
        checks = runtime_preflight_checks("openshell")
    label, passed, hint = checks[1]
    assert label == f"openshell CLI ({BIN_ENV}={missing})"
    assert passed is False
    assert "never falls back to PATH" in hint
    run_mock.assert_not_called()


def test_preflight_uses_override_binary_for_every_call(tmp_path, monkeypatch):
    explicit = tmp_path / "openshell"
    explicit.write_text("#!/bin/sh\n")
    explicit.chmod(0o755)
    monkeypatch.setenv(BIN_ENV, str(explicit))
    with mock.patch(
        RUN,
        side_effect=[
            _done(stdout="openshell 0.1.4"),
            _done(stdout="Status: Connected\nVersion: 0.1.4"),
            _gateway_info("docker"),
        ],
    ) as run_mock, mock.patch("tasktrace_capture.runtimes._claude_code_cache_check", return_value=CACHE_OK), mock.patch(
        HOST_CHECKS, return_value=[HOST_OK]
    ):
        checks = runtime_preflight_checks("openshell")
    assert all(passed for _, passed, _ in checks)
    assert {c.args[0][0] for c in run_mock.call_args_list} == {str(explicit)}


GATEWAY_LABEL = "openshell gateway reachable (`openshell status`)"
TIMEOUT = subprocess.TimeoutExpired(cmd=[BIN], timeout=15)


@pytest.mark.parametrize(
    ("replies", "label", "hint_has"),
    [
        ([_done(returncode=126, stderr="exec format error")], "openshell CLI runs", "--version"),
        (TIMEOUT, "openshell CLI runs", "--version"),
        (
            [_done(stdout="openshell 0.1.4"), _done(stdout="Status: Disconnected\n")],
            GATEWAY_LABEL,
            "Status: Disconnected",
        ),
        (
            [_done(stdout="openshell 0.1.4"), _done(returncode=1, stderr="no active gateway")],
            GATEWAY_LABEL,
            "no active gateway",
        ),
        ([_done(stdout="openshell 0.1.4"), TIMEOUT], GATEWAY_LABEL, client.DOCS_URL),
    ],
    ids=["cli-error", "cli-timeout", "disconnected", "status-error", "status-timeout"],
)
def test_preflight_stops_at_the_first_failing_cli_check(replies, label, hint_has):
    checks, run_mock = _preflight(replies)
    *_, (failed, passed, hint), cache = checks
    assert (failed, passed, cache) == (label, False, CACHE_OK)
    assert hint_has in hint
    assert run_mock.call_count == (1 if label == "openshell CLI runs" else 2)


def test_preflight_reports_unknown_versions_without_failing():
    checks, _ = _preflight(
        [_done(stdout="openshell dev build"), _done(stdout="Status: Connected\n"), _gateway_info("docker")]
    )
    assert ("openshell versions (CLI unknown, gateway unknown)", True, "") in checks


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("openshell 0.1.4", "0.1.4"),
        ("openshell v0.1.4\n", "0.1.4"),
        ("openshell-cli 0.2.0-rc.1 (abc1234)", "0.2.0-rc.1"),
        ("openshell dev", None),
    ],
)
def test_parse_cli_version(output, expected):
    assert client.parse_version(output) == expected


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("Status: Connected\nVersion: 0.1.4", (True, "0.1.4")),
        ("  status: connected\n  version: v0.1.4\n", (True, "v0.1.4")),
        ("Status: Disconnected\nVersion: 0.1.4", (False, "0.1.4")),
        ("Status: Not connected", (False, None)),
        ("", (False, None)),
    ],
)
def test_parse_status(output, expected):
    assert client.parse_status(output) == expected


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (_gateway_info("docker").stdout, ["docker"]),
        (_gateway_info("kubernetes", "docker").stdout, ["kubernetes", "docker"]),
        (json.dumps({"compute_drivers": []}), None),
        (json.dumps({"compute_drivers": [{"capabilities": {}}]}), None),
        (json.dumps({"status": "healthy"}), None),
        (json.dumps(["docker"]), None),
        ("Compute drivers:\n  docker\n", None),
    ],
)
def test_parse_compute_drivers(output, expected):
    assert client.parse_compute_drivers(output) == expected


def test_listing_selects_this_owners_sandboxes():
    listed = _listing(
        _sandbox("tt-a"),
        _sandbox("other-user", owner="rt999"),
        {"name": "unlabelled", "labels": {}, "phase": "Ready"},
        _sandbox("tt-b", phase="Error"),
        "not-a-record",
    )
    with mock.patch(RUN, return_value=listed) as run_mock:
        records = client.owner_sandboxes("rt123", BIN)
    assert [record["name"] for record in records] == ["tt-a", "tt-b"]
    argv = run_mock.call_args.args[0]
    assert argv[:5] == [BIN, "sandbox", "list", "-o", "json"]
    assert argv[argv.index("--selector") + 1] == f"{OWNER_LABEL}=rt123"


def test_listing_without_sandboxes_is_empty():
    with mock.patch(RUN, return_value=_listing()):
        assert client.owner_sandboxes("rt123", BIN) == []


@pytest.mark.parametrize(
    "result",
    [
        _done(returncode=1, stderr="gateway unreachable"),
        _done(stdout="No sandboxes found."),
        _done(stdout=""),
        _done(stdout=json.dumps([_sandbox("tt-a")])),
        _done(stdout=json.dumps({"items": [_sandbox("tt-a")]})),
        None,
    ],
)
def test_listing_in_any_other_shape_is_none(result):
    with mock.patch.object(client, "run", return_value=result):
        assert client.owner_sandboxes("rt123", BIN) is None


def test_listing_without_owner_never_lists():
    with mock.patch(RUN) as run_mock:
        assert client.owner_sandboxes("", BIN) is None
    run_mock.assert_not_called()


def test_cleanup_deletes_only_this_owners_sandboxes():
    listed = _listing(_sandbox("tt-a"), _sandbox("other-user", owner="rt999"), _sandbox("tt-b", phase="Error"))
    with mock.patch(WHICH, return_value=BIN), mock.patch(RUN, side_effect=[listed, _done()]) as run_mock:
        runtime_cleanup("openshell", owner="rt123")
    assert run_mock.call_count == 2
    assert run_mock.call_args_list[1].args[0] == [BIN, "sandbox", "delete", "tt-a", "tt-b"]


def test_cleanup_without_owner_is_noop():
    with mock.patch(RUN) as run_mock:
        runtime_cleanup("openshell")
    run_mock.assert_not_called()


def test_cleanup_without_cli_is_noop():
    with mock.patch(WHICH, return_value=None), mock.patch(RUN) as run_mock:
        runtime_cleanup("openshell", owner="rt123")
    run_mock.assert_not_called()


def test_cleanup_with_no_sandboxes_skips_delete():
    with mock.patch(WHICH, return_value=BIN), mock.patch(RUN, return_value=_listing()) as run_mock:
        runtime_cleanup("openshell", owner="rt123")
    assert run_mock.call_count == 1


@pytest.mark.parametrize(
    "result", [_done(returncode=1), _done(stdout="not json"), _done(stdout=json.dumps([_sandbox("tt-a")]))]
)
def test_cleanup_never_deletes_after_an_unusable_listing(result):
    with mock.patch(WHICH, return_value=BIN), mock.patch(RUN, return_value=result) as run_mock:
        runtime_cleanup("openshell", owner="rt123")
    assert run_mock.call_count == 1


def test_cleanup_swallows_errors():
    with mock.patch.object(client, "delete_owner_sandboxes", side_effect=RuntimeError("gateway gone")):
        runtime_cleanup("openshell", owner="rt123")


def test_monitor_counts_ready_sandboxes_without_blocking_the_sampler():
    from tasktrace_capture.monitor import get_n_containers

    owner = f"rt{uuid.uuid4().hex[:12]}"
    listed = _listing(
        _sandbox("tt-a", owner),
        _sandbox("tt-b", owner, phase="Provisioning"),
        _sandbox("tt-c", owner),
        _sandbox("other-user", "rt999"),
    )
    release = threading.Event()

    def slow_listing(*args, **kwargs):
        release.wait(5)
        return listed

    with mock.patch(WHICH, return_value=BIN), mock.patch(RUN, side_effect=slow_listing) as run_mock:
        assert get_n_containers("openshell", owner=owner) is None
        release.set()
        deadline = time.monotonic() + 5
        while (count := get_n_containers("openshell", owner=owner)) is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert get_n_containers("openshell", owner=owner) == 2
    assert count == 2
    assert run_mock.call_count == 1


def test_monitor_count_is_unknown_without_owner():
    from tasktrace_capture.monitor import get_n_containers

    with mock.patch(RUN) as run_mock:
        assert get_n_containers("openshell") is None
    run_mock.assert_not_called()


@pytest.mark.parametrize("which, result", [(BIN, None), (BIN, _done(returncode=1)), (None, None)])
def test_ready_count_is_unknown_when_sandboxes_cannot_be_listed(which, result):
    with mock.patch(WHICH, return_value=which), mock.patch.object(client, "run", return_value=result):
        assert client.count_ready_sandboxes("rt123") is None


def test_system_versions_record_cli_gateway_and_docker():
    from tasktrace_capture.monitor import _collect_versions

    outputs = {
        (BIN, "--version"): "openshell 0.1.4",
        ("docker", "--version"): "Docker version 28.1.1, build 4eba377",
        ("harbor", "version"): "harbor 0.1.0",
    }
    with mock.patch(WHICH, return_value=BIN), mock.patch(
        RUN, return_value=_done(stdout="Status: Connected\nVersion: 0.1.5\n")
    ), mock.patch("tasktrace_capture.monitor._run", side_effect=lambda command, **kwargs: outputs.get(tuple(command))):
        versions = _collect_versions("openshell")
    assert versions == {
        "openshell": "openshell 0.1.4",
        "openshell_gateway": "0.1.5",
        "docker": "Docker version 28.1.1, build 4eba377",
        "harbor": "harbor 0.1.0",
    }


def test_system_versions_without_cli_still_record_docker_and_harbor():
    from tasktrace_capture.monitor import _collect_versions

    with mock.patch(WHICH, return_value=None), mock.patch(
        "tasktrace_capture.monitor._run", side_effect=lambda command, **kwargs: " ".join(command)
    ):
        versions = _collect_versions("openshell")
    assert versions == {"docker": "docker --version", "harbor": "harbor version"}


@pytest.mark.parametrize(
    ("api_base", "agent_env", "environ", "rejected"),
    [
        ("http://127.0.0.1:8000/v1", [], {}, "AGENT_API_BASE"),
        (None, ["ANTHROPIC_BASE_URL=http://localhost:4000"], {}, "ANTHROPIC_BASE_URL"),
        (None, [], {"OPENAI_BASE_URL": "https://user@inference.test"}, "OPENAI_BASE_URL"),
        (None, ["ANTHROPIC_BASE_URL=https://inference.test"], {"ANTHROPIC_BASE_URL": "http://localhost"}, None),
        (None, ["OPENAI_API_BASE"], {"OPENAI_API_BASE": "http://127.0.0.1:8000/v1"}, "OPENAI_API_BASE"),
        (
            None,
            ["OPENAI_API_BASE=https://x.test", "OPENAI_API_BASE"],
            {"OPENAI_API_BASE": "http://[::1]"},
            "OPENAI_API_BASE",
        ),
        ("https://inference.test/v1", ["OPENAI_BASE_URL=https://other.test:8443"], {}, None),
    ],
)
def test_inference_urls_are_checked_as_harbor_will_see_them(api_base, agent_env, environ, rejected):
    from tasktrace_capture.cli import openshell_inference_url_error

    error = openshell_inference_url_error(api_base, agent_env, environ)
    if rejected is None:
        assert error is None
    else:
        assert error.startswith("--runtime openshell: ") and rejected in error


def _run_main(tmp_path, *cli_args):
    """Run cli.main() with Harbor, sampling, and reporting stubbed out."""
    from tasktrace_capture import cli

    seen = {"owners": [], "cleanup": [], "managed_starts": [], "gateway_owners": []}

    def fake_run_experiment(**kwargs):
        seen["owners"].append(kwargs["owner"])
        return {"n_concurrent": kwargs["n_concurrent"], "error": "stubbed"}, ""

    def fake_cleanup(name, owner=None):
        seen["cleanup"].append((name, owner))

    def fake_managed_start(owner, quiet):
        seen["managed_starts"].append(quiet)
        seen["gateway_owners"].append(owner)

    baseline = {"duration_sec": 5, "avg_cpu_pct": 0.5, "avg_cores_active": 1.0, "peak_cores_active": 1, "n_cores": 4}
    patches = [
        mock.patch.object(cli, "run_experiment", side_effect=fake_run_experiment),
        mock.patch.object(cli, "_start_managed_openshell_gateway", side_effect=fake_managed_start),
        mock.patch.object(cli, "find_latest_harbor_job", return_value=None),
        mock.patch.object(cli, "get_cpu_info", return_value={"model": "Test CPU", "cores_logical": 4}),
        mock.patch.object(cli, "collect_system_info", return_value={}),
        mock.patch("tasktrace_capture.monitor.sample_baseline", return_value=baseline),
        mock.patch("tasktrace_capture.node_telemetry.NodeTelemetryRecorder"),
        mock.patch("tasktrace_capture.plot_scaling.generate_plots"),
        mock.patch("tasktrace_capture.plot_timing.generate_timing_charts", return_value=False),
        mock.patch("tasktrace_capture.runtimes.runtime_cleanup", side_effect=fake_cleanup),
        mock.patch("signal.signal"),
        mock.patch(
            "sys.argv",
            [
                "tasktrace-capture",
                *cli_args,
                "--output-dir",
                str(tmp_path / "out"),
                "--api-base",
                "http://fake:8000/v1",
                "--skip-preflight",
            ],
        ),
    ]
    for p in patches:
        p.start()
    try:
        with pytest.raises(SystemExit):
            cli.main()
    finally:
        for p in patches:
            p.stop()
    return seen


@pytest.mark.parametrize("runtime", ["docker", "openshell"])
def test_cli_gives_harbor_and_cleanup_one_owner(tmp_path, runtime):
    seen = _run_main(tmp_path, "--runtime", runtime, "--concurrency", "1,2")
    owners = seen["owners"]
    assert len(owners) == 2 and owners[0] and owners[0] == owners[1]
    assert seen["cleanup"] == [(runtime, owners[0])] * 2
    assert seen["managed_starts"] == ([False] if runtime == "openshell" else [])
    assert seen["gateway_owners"] == ([owners[0]] if runtime == "openshell" else [])


def test_dry_run_starts_no_managed_gateway(tmp_path):
    seen = _run_main(tmp_path, "--runtime", "openshell", "--dry-run")
    assert seen["managed_starts"] == [] and seen["owners"] == []


def test_preflight_without_the_requested_managed_gateway_checks_only_the_host():
    from tasktrace_capture.openshell import managed

    requirement = ("glibc 2.28 or newer for openshell-gateway (glibc 2.39)", True, "")
    with mock.patch(RUN) as run_mock, mock.patch.object(
        managed, "requirement_checks", return_value=[HOST_OK, requirement]
    ), mock.patch("tasktrace_capture.runtimes._claude_code_cache_check", return_value=CACHE_OK):
        checks = runtime_preflight_checks("openshell", openshell_managed=True)
    assert checks == [HOST_OK, requirement, CACHE_OK]
    run_mock.assert_not_called()


def test_existing_gateway_mode_starts_no_managed_gateway(tmp_path):
    seen = _run_main(tmp_path, "--runtime", "openshell", "--openshell-gateway", "existing")
    assert seen["managed_starts"] == [] and len(seen["owners"]) == 1


def test_quiet_run_starts_the_managed_gateway_silently(tmp_path, capsys):
    from tasktrace_capture import cli
    from tasktrace_capture.openshell import managed

    assert _run_main(tmp_path, "--runtime", "openshell", "--quiet")["managed_starts"] == [True]
    capsys.readouterr()
    with mock.patch.object(managed, "start", return_value=mock.Mock(endpoint="https://127.0.0.1:1")):
        cli._start_managed_openshell_gateway("rtowner", quiet=True)
    assert capsys.readouterr() == ("", "")
