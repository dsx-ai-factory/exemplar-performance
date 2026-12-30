# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import base64
import dataclasses
import io
import json
import logging
import os
import shlex
import subprocess
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import tasktrace_capture.openshell_env as openshell_env
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.paths import TrialPaths
from tasktrace_capture.openshell import policy
from tasktrace_capture.openshell.client import OPENSHELL_BIN_ENV, OPENSHELL_OWNER_LABEL
from tasktrace_capture.openshell.images import CLAUDE_CODE_PATH, PreparedImage
from tasktrace_capture.openshell_env import OpenShellEnvironment
from tasktrace_capture.runtimes import OWNER_ENV
from tasktrace_capture.runtimes._shared import DEFAULT_CLAUDE_CODE_VERSION
from tasktrace_capture.shell_capture import IMAGE_BASH_ENV_ENV

CLAUDE_VERSION_CHECK = 'export PATH="$HOME/.local/bin:$PATH"; claude --version'


def _exec_env(call: tuple[tuple[str, ...], bytes | None]) -> dict[str, str]:
    """The variables an exec call hands its wrapper on stdin."""
    return dict(token.split("=", 1) for token in shlex.split(call[1].decode()))


class FakeCLI:
    """Records `openshell` invocations and answers them from a script of handlers."""

    def __init__(self):
        self.calls: list[tuple[tuple[str, ...], bytes | None]] = []
        self.handlers: list = []

    async def __call__(self, *args, stdin=None, timeout=None, check=True):
        self.calls.append((args, stdin))
        result = next((r for handler in self.handlers if (r := handler(args, stdin)) is not None), (0, b"", b""))
        if check and result[0] != 0:
            raise RuntimeError(result[2].decode())
        return result

    def commands(self, prefix: tuple[str, ...]) -> list[tuple[str, ...]]:
        return [args for args, _ in self.calls if args[: len(prefix)] == prefix]


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch: pytest.MonkeyPatch):
    for name in (
        OWNER_ENV,
        "_TASKTRACE_CAPTURE_AGENT",
        "_TASKTRACE_CAPTURE_CLAUDE_CODE_VERSION",
        "ANTHROPIC_BASE_URL",
        "OPENAI_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def host_claude_cache(monkeypatch: pytest.MonkeyPatch):
    """Stands in for the host claude-code cache, so no test downloads it; empty by default."""
    cache = SimpleNamespace(path=None, versions=[])

    def fake_ensure(version=DEFAULT_CLAUDE_CODE_VERSION, logger=None):
        cache.versions.append(version)
        return cache.path

    monkeypatch.setattr(openshell_env, "ensure_claude_code_cached_on_host", fake_ensure)
    return cache


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch):
    prepared = PreparedImage(
        tag="tasktrace-capture-openshell/test-task:abc123",
        workdir="/app",
        env={"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"},
    )
    calls: dict[str, list] = {"prepare_image": [], "build_policy": []}

    async def fake_prepare_image(**kwargs):
        calls["prepare_image"].append(kwargs)
        baked = CLAUDE_CODE_PATH if kwargs.get("claude_code_binary") else None
        return dataclasses.replace(prepared, claude_code=baked)

    def fake_build_policy(**kwargs):
        calls["build_policy"].append(kwargs)
        return "version: 1\n"

    monkeypatch.setattr(openshell_env, "prepare_image", fake_prepare_image)
    monkeypatch.setattr(openshell_env, "build_policy", fake_build_policy)
    monkeypatch.setattr(openshell_env, "inference_endpoints_from_env", lambda environ: [("inference.test", 443)])
    return calls


def _make_environment(
    tmp_path: Path,
    *,
    docker_image: str | None = "ubuntu:24.04",
    cpus: int | None = None,
    memory_mb: int | None = None,
    gpus: int = 0,
    dockerfile: bool = False,
) -> tuple[OpenShellEnvironment, FakeCLI]:
    environment_dir = tmp_path / "task" / "environment"
    environment_dir.mkdir(parents=True)
    if dockerfile:
        (environment_dir / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    trial_paths = TrialPaths(tmp_path / "trial")
    trial_paths.mkdir()
    environment = OpenShellEnvironment(
        environment_dir=environment_dir,
        environment_name="test-task",
        session_id="test-task__trial",
        trial_paths=trial_paths,
        task_env_config=EnvironmentConfig(
            docker_image=docker_image,
            build_timeout_sec=180,
            cpus=cpus,
            memory_mb=memory_mb,
            gpus=gpus,
        ),
        logger=logging.getLogger("test.openshell"),
    )
    cli = FakeCLI()
    environment._cli = cli  # type: ignore[method-assign]
    return environment, cli


def _create_args(cli: FakeCLI) -> tuple[str, ...]:
    (args,) = cli.commands(("sandbox", "create"))
    return args


def test_start_creates_labelled_sandbox_from_prepared_image(tmp_path, fakes, monkeypatch, host_claude_cache):
    monkeypatch.setenv(OWNER_ENV, "rt123")
    environment, cli = _make_environment(tmp_path, cpus=2, memory_mb=4096)

    asyncio.run(environment.start(force_build=False))

    (prepare_kwargs,) = fakes["prepare_image"]
    assert prepare_kwargs["base_image"] == "ubuntu:24.04"
    assert prepare_kwargs["build_from_dockerfile"] is False
    assert prepare_kwargs["agent"] is None
    assert prepare_kwargs["claude_code_binary"] is None
    assert host_claude_cache.versions == []
    (policy_kwargs,) = fakes["build_policy"]
    assert policy_kwargs["workdir"] == "/app"
    assert policy_kwargs["inference_endpoints"] == [("inference.test", 443)]

    args = _create_args(cli)
    name = args[args.index("--name") + 1]
    assert name.startswith("tt-") and len(name) <= 19
    assert args[args.index("--from") + 1] == "tasktrace-capture-openshell/test-task:abc123"
    assert f"{OPENSHELL_OWNER_LABEL}=rt123" in args
    assert "tasktrace-capture-trial=test-task__trial" in args
    assert args[args.index("--cpu") + 1] == "2"
    assert args[args.index("--memory") + 1] == "4096Mi"
    assert args[-3:] == ("--", "sleep", "infinity")
    assert Path(args[args.index("--policy") + 1]).read_text() == "version: 1\n"
    assert cli.commands(("sandbox", "exec")) == []


def test_invalid_inference_url_fails_before_the_image_build(tmp_path, fakes, monkeypatch):
    monkeypatch.setattr(openshell_env, "inference_endpoints_from_env", policy.inference_endpoints_from_env)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:8000/v1")
    environment, cli = _make_environment(tmp_path)
    with pytest.raises(ValueError, match="ANTHROPIC_BASE_URL"):
        asyncio.run(environment.start(force_build=False))
    assert fakes["prepare_image"] == [] and cli.calls == []


def test_owner_label_is_omitted_without_owner(tmp_path, fakes):
    environment, cli = _make_environment(tmp_path)
    asyncio.run(environment.start(force_build=False))
    assert not any(arg.startswith(f"{OPENSHELL_OWNER_LABEL}=") for arg in _create_args(cli))


@pytest.mark.parametrize(
    ("agent", "version_env", "cached", "expected_versions"),
    [
        ("terminus-2", None, True, []),
        ("mini-swe-agent", None, False, []),
        ("oracle", None, False, []),
        ("claude-code", None, True, [DEFAULT_CLAUDE_CODE_VERSION]),
        ("claude-code", "", True, [DEFAULT_CLAUDE_CODE_VERSION]),
        ("claude-code", "9.9.9", True, ["9.9.9"]),
        ("claude-code", None, False, [DEFAULT_CLAUDE_CODE_VERSION]),
    ],
)
def test_start_bakes_the_host_cached_claude_code_only_for_claude_code(
    tmp_path, fakes, monkeypatch, host_claude_cache, agent, version_env, cached, expected_versions
):
    monkeypatch.setenv("_TASKTRACE_CAPTURE_AGENT", agent)
    if version_env is not None:
        monkeypatch.setenv("_TASKTRACE_CAPTURE_CLAUDE_CODE_VERSION", version_env)
    if cached:
        host_claude_cache.path = tmp_path / "claude"
        host_claude_cache.path.write_bytes(b"binary")
    environment, _ = _make_environment(tmp_path)

    asyncio.run(environment.start(force_build=False))

    baked = cached and agent == "claude-code"
    (prepare_kwargs,) = fakes["prepare_image"]
    assert prepare_kwargs["agent"] == agent
    assert host_claude_cache.versions == expected_versions
    assert prepare_kwargs["claude_code_binary"] == (host_claude_cache.path if baked else None)
    assert environment._image.claude_code == (CLAUDE_CODE_PATH if baked else None)


@pytest.mark.parametrize(
    ("docker_image", "force_build", "dockerfile", "expected"),
    [("ubuntu:24.04", True, True, True), ("ubuntu:24.04", True, False, False), (None, False, True, True)],
)
def test_image_source_follows_harbor_force_build(tmp_path, fakes, docker_image, force_build, dockerfile, expected):
    environment, _ = _make_environment(tmp_path, docker_image=docker_image, dockerfile=dockerfile)
    asyncio.run(environment.start(force_build=force_build))
    assert fakes["prepare_image"][0]["build_from_dockerfile"] is expected


def test_cli_checks_the_exit_code_and_asks_for_plain_output(tmp_path, monkeypatch):
    fake = tmp_path / "openshell"
    fake.write_text('#!/bin/sh\necho "color=$OPENSHELL_COLOR"\necho "boom: $*" >&2\nexit 3\n')
    fake.chmod(0o755)
    monkeypatch.setenv(OPENSHELL_BIN_ENV, str(fake))
    environment, _ = _make_environment(tmp_path)
    del environment._cli
    assert asyncio.run(environment._cli("status", check=False)) == (3, b"color=never\n", b"boom: status\n")
    with pytest.raises(RuntimeError, match="`openshell status` failed with exit code 3: boom: status"):
        asyncio.run(environment._cli("status"))


def test_cli_kills_the_cli_process_when_the_call_is_cancelled(tmp_path, monkeypatch):
    pid_file = tmp_path / "pid"
    fake = tmp_path / "openshell"
    fake.write_text(f"#!/bin/sh\necho $$ > {pid_file}\nexec sleep 30\n")
    fake.chmod(0o755)
    monkeypatch.setenv(OPENSHELL_BIN_ENV, str(fake))
    environment, _ = _make_environment(tmp_path)
    del environment._cli

    async def cancel_once_running():
        task = asyncio.create_task(environment._cli("status"))
        deadline = time.monotonic() + 10
        while not (pid_file.exists() and pid_file.read_text().strip()) and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return int(pid_file.read_text())

    pid = asyncio.run(cancel_once_running())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_create_failure_deletes_sandbox_and_raises(tmp_path, fakes):
    environment, cli = _make_environment(tmp_path)
    cli.handlers.append(lambda args, stdin: (1, b"", b"boom") if args[:2] == ("sandbox", "create") else None)
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(environment.start(force_build=False))
    assert cli.commands(("sandbox", "delete"))
    assert environment._name is None


def test_validate_rejects_gpus_and_missing_image_source(tmp_path):
    with pytest.raises(ValueError, match="GPU"):
        _make_environment(tmp_path / "gpu", gpus=1)
    with pytest.raises(ValueError, match="docker_image or an environment/Dockerfile"):
        _make_environment(tmp_path / "noimage", docker_image=None)


@pytest.mark.parametrize("user", ["root", None])
def test_root_package_step_is_skipped_only_when_requested_as_root(tmp_path, fakes, monkeypatch, user):
    environment, cli = _make_environment(tmp_path)
    asyncio.run(environment.start(force_build=False))
    monkeypatch.setattr(openshell_env, "is_harbor_root_package_step", lambda command: True)
    before = len(cli.calls)
    result = asyncio.run(environment.exec("apt-get install -y curl procps", user=user))
    assert result.return_code == 0
    ran = [args[-1] for args, _ in cli.calls[before:]]
    assert ran == ([] if user == "root" else ["apt-get install -y curl procps"])


HARBOR_INSTALL = "install claude ...; claude --version"


def _version_checks(cli: FakeCLI) -> list[tuple[str, ...]]:
    return [args for args in cli.commands(("sandbox", "exec")) if args[-1] == CLAUDE_VERSION_CHECK]


def _harbor_installs(cli: FakeCLI) -> list[tuple[str, ...]]:
    return [args for args in cli.commands(("sandbox", "exec")) if args[-1] == HARBOR_INSTALL]


def test_claude_install_without_a_baked_binary_runs_harbors_installer(tmp_path, fakes, monkeypatch):
    environment, cli = _make_environment(tmp_path)
    asyncio.run(environment.start(force_build=False))
    monkeypatch.setattr(openshell_env, "is_claude_code_install_command", lambda command: True)
    cli.handlers.append(
        lambda args, stdin: (0, b"2.1.121 (Claude Code)\n", b"") if args[-1] == HARBOR_INSTALL else None
    )

    result = asyncio.run(environment.exec(HARBOR_INSTALL))

    assert (result.return_code, result.stdout) == (0, "2.1.121 (Claude Code)\n")
    assert _version_checks(cli) == []
    (install,) = [call for call in cli.calls if call[0] in _harbor_installs(cli)]
    assert _exec_env(install)["HOME"] == "/sandbox" and install[0][-4:-1] == (
        "-c",
        openshell_env._EXPORT_STDIN_AND_EXEC,
        "tasktrace-capture",
    )


def _start_with_baked_claude_code(tmp_path, monkeypatch, host_claude_cache):
    monkeypatch.setenv("_TASKTRACE_CAPTURE_AGENT", "claude-code")
    host_claude_cache.path = tmp_path / "claude"
    host_claude_cache.path.write_bytes(b"binary")
    environment, cli = _make_environment(tmp_path)
    asyncio.run(environment.start(force_build=False))
    assert environment._image.claude_code == CLAUDE_CODE_PATH
    return environment, cli


def test_claude_install_uses_the_binary_baked_into_the_image(tmp_path, fakes, monkeypatch, host_claude_cache):
    environment, cli = _start_with_baked_claude_code(tmp_path, monkeypatch, host_claude_cache)
    monkeypatch.setattr(openshell_env, "is_claude_code_install_command", lambda command: True)
    cli.handlers.append(
        lambda args, stdin: (0, b"2.1.121 (Claude Code)\n", b"") if args[-1] == CLAUDE_VERSION_CHECK else None
    )

    result = asyncio.run(environment.exec(HARBOR_INSTALL))

    assert (result.return_code, result.stdout) == (0, "2.1.121 (Claude Code)\n")
    assert _harbor_installs(cli) == []
    (check,) = _version_checks(cli)
    assert "HOME=/sandbox" in check


def test_claude_install_falls_back_to_harbor_when_the_baked_binary_fails(
    tmp_path, fakes, monkeypatch, host_claude_cache
):
    environment, cli = _start_with_baked_claude_code(tmp_path, monkeypatch, host_claude_cache)
    monkeypatch.setattr(openshell_env, "is_claude_code_install_command", lambda command: True)
    cli.handlers.append(
        lambda args, stdin: (127, b"", b"claude: not found") if args[-1] == CLAUDE_VERSION_CHECK else None
    )

    asyncio.run(environment.exec(HARBOR_INSTALL))

    assert len(_version_checks(cli)) == 1 and len(_harbor_installs(cli)) == 1


def test_exec_maps_workdir_env_timeout_and_return_code(tmp_path, fakes):
    environment, cli = _make_environment(tmp_path)
    asyncio.run(environment.start(force_build=False))
    cli.handlers.append(
        lambda args, stdin: (7, b"out", b"err") if args[:2] == ("sandbox", "exec") and args[-1] == "make test" else None
    )
    result = asyncio.run(
        environment.exec(
            "make test",
            env={"FOO": "bar", "OPENSHELL_SECRET": "x", "bad-key": "y", "LANG": "en_US.UTF-8"},
            timeout_sec=30,
        )
    )
    assert (result.return_code, result.stdout, result.stderr) == (7, "out", "err")
    args = cli.calls[-1][0]
    assert args[args.index("--workdir") + 1] == "/app"
    assert args[args.index("--timeout") + 1] == "30"
    assert "--no-login-shell" in args and "--env" not in args
    env = _exec_env(cli.calls[-1])
    assert (env["FOO"], env["HOME"], env["LANG"]) == ("bar", "/sandbox", "en_US.UTF-8")
    assert not any(key.startswith(("OPENSHELL_", "bad-key")) for key in env)
    assert env["PATH"] == "/usr/local/bin:/usr/bin:/bin"
    assert args[-5:] == ("sh", "-c", openshell_env._EXPORT_STDIN_AND_EXEC, "tasktrace-capture", "make test")


@pytest.mark.parametrize(
    ("image_env", "harbor_env", "expected_path"),
    [
        ({"PATH": "/usr/local/bin:/usr/bin:/bin"}, None, "/usr/local/bin:/usr/bin:/bin"),
        ({"PATH": "/usr/local/bin:/usr/bin:/bin"}, {"PATH": "/opt/tool/bin:/usr/bin"}, "/opt/tool/bin:/usr/bin"),
        ({}, None, None),
    ],
)
def test_exec_leaves_home_local_bin_off_path(tmp_path, fakes, image_env, harbor_env, expected_path):
    """uv's installer skips writing $HOME/.local/bin/env, which Harbor sources, when that dir is on PATH."""
    environment, cli = _make_environment(tmp_path)
    asyncio.run(environment.start(force_build=False))
    environment._image = dataclasses.replace(environment._image, env=image_env)

    asyncio.run(environment.exec("curl -LsSf https://astral.sh/uv/install.sh | sh", env=harbor_env))

    env = _exec_env(cli.calls[-1])
    assert env.get("PATH") == expected_path
    assert not any(".local/bin" in value for value in env.values())


def test_upload_file_chunks_stdin_under_cli_limit(tmp_path, fakes, monkeypatch):
    environment, cli = _make_environment(tmp_path)
    asyncio.run(environment.start(force_build=False))
    monkeypatch.setattr(openshell_env, "_STDIN_CHUNK_BYTES", 1000)
    payload = bytes(range(256)) * 10
    source = tmp_path / "payload.bin"
    source.write_bytes(payload)
    asyncio.run(environment.upload_file(source, "/logs/agent/payload.bin"))
    chunks = [stdin for args, stdin in cli.calls if stdin is not None]
    assert len(chunks) == 3
    assert all(len(chunk) <= 4 * 1024 * 1024 for chunk in chunks)
    assert b"".join(base64.b64decode(chunk) for chunk in chunks) == payload


def test_download_dir_extracts_tar_stream(tmp_path, fakes):
    environment, cli = _make_environment(tmp_path)
    asyncio.run(environment.start(force_build=False))
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        data = b"reward 1\n"
        info = tarfile.TarInfo("./reward.txt")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    encoded = base64.b64encode(buffer.getvalue())
    cli.handlers.append(
        lambda args, stdin: (0, encoded, b"") if args[:2] == ("sandbox", "exec") and "tar -czf" in args[-1] else None
    )
    target = tmp_path / "out"
    asyncio.run(environment.download_dir("/logs/verifier", target))
    assert (target / "reward.txt").read_bytes() == b"reward 1\n"


def test_download_dir_fails_when_tar_fails(tmp_path, fakes):
    environment, cli = _make_environment(tmp_path)
    asyncio.run(environment.start(force_build=False))
    scripts = []

    def failing_tar(args, stdin):
        if args[:2] == ("sandbox", "exec") and "tar -czf" in args[-1]:
            scripts.append(args[-1])
            return 2, b"", b"tar: cannot read /logs/verifier"
        return None

    cli.handlers.append(failing_tar)
    with pytest.raises(RuntimeError, match="tar: cannot read"):
        asyncio.run(environment.download_dir("/logs/verifier", tmp_path / "out"))
    assert not (tmp_path / "out").exists()
    script = scripts[0].replace("/logs/verifier", str(tmp_path / "missing"))
    result = subprocess.run(["sh", "-c", script], capture_output=True)
    assert result.returncode != 0 and result.stdout == b""


def test_stop_saves_logs_deletes_and_is_idempotent(tmp_path, fakes):
    environment, cli = _make_environment(tmp_path)
    asyncio.run(environment.start(force_build=False))
    cli.handlers.append(lambda args, stdin: (0, b"sandbox log\n", b"") if args[0] == "logs" else None)
    asyncio.run(environment.stop(delete=True))
    asyncio.run(environment.stop(delete=True))
    assert len(cli.commands(("sandbox", "delete"))) == 1
    assert (environment.trial_paths.trial_dir / "openshell-sandbox.log").read_bytes() == b"sandbox log\n"


def test_image_bashrc_maps_to_readable_copy(tmp_path, fakes, monkeypatch):
    environment, cli = _make_environment(tmp_path)
    asyncio.run(environment.start(force_build=False))
    monkeypatch.setenv(IMAGE_BASH_ENV_ENV, "/root/.bashrc")
    asyncio.run(environment.exec("true"))
    assert _exec_env(cli.calls[-1])["BASH_ENV"] == "/etc/tasktrace-capture/image.bashrc"


def test_shell_capture_helpers_are_uploaded_once(tmp_path, fakes, monkeypatch):
    environment, cli = _make_environment(tmp_path)
    asyncio.run(environment.start(force_build=False))
    agent_dir = environment.trial_paths.agent_dir

    def fake_instrument(command, agent, env, directory):
        (directory / openshell_env.CAPTURE_SCRIPT_NAME).write_text("# trace\n")
        return command, {**env, "BASH_ENV": f"/logs/agent/{openshell_env.CAPTURE_SCRIPT_NAME}"}

    monkeypatch.setattr(openshell_env, "shell_capture_enabled", lambda: True)
    monkeypatch.setattr(openshell_env, "instrument_agent_launch", fake_instrument)
    asyncio.run(environment.exec("claude --print hi"))
    asyncio.run(environment.exec("claude --print again"))
    staged = [a for a in cli.commands(("sandbox", "exec")) if a[-1].startswith('mkdir -p "$(dirname')]
    assert len(staged) == 1 and openshell_env.CAPTURE_SCRIPT_NAME in staged[0][-1]
    assert _exec_env(cli.calls[-1])["BASH_ENV"] == f"/logs/agent/{openshell_env.CAPTURE_SCRIPT_NAME}"
    assert (agent_dir / openshell_env.CAPTURE_SCRIPT_NAME).is_file()


def test_env_reaches_the_command_through_stdin_only(tmp_path, fakes):
    environment, cli = _make_environment(tmp_path)
    asyncio.run(environment.start(force_build=False))
    env = {"ANTHROPIC_API_KEY": "sk-test-value", "DATABASE_URL": "postgres://u:pw@db/x", "FOO": "bar"}
    asyncio.run(environment.exec("claude --print hi", env=env))
    flat = " ".join(arg for args, _ in cli.calls for arg in args)
    assert "sk-test-value" not in flat and "pw@db" not in flat and "FOO=bar" not in flat
    assert not [call for call in cli.calls if "secrets" in " ".join(call[0])]
    assert {key: _exec_env(cli.calls[-1])[key] for key in env} == env


def test_every_sandbox_command_skips_login_startup_files(tmp_path, fakes):
    """Startup files under the agent-writable home must not run before later commands, such as the verifier."""
    environment, cli = _make_environment(tmp_path)
    asyncio.run(environment.start(force_build=False))
    asyncio.run(environment.exec("true"))
    source = tmp_path / "f.txt"
    source.write_text("x")
    asyncio.run(environment.upload_file(source, "/tmp/f.txt"))
    execs = cli.commands(("sandbox", "exec"))
    assert execs and all("--no-login-shell" in args[: args.index("--")] for args in execs)


def test_exec_wrapper_exports_stdin_and_runs_the_command_in_bash(tmp_path):
    script = openshell_env._env_script({"API_KEY": "s3cr3t 'value'\nline2", "UID": "5", "EMPTY": ""})
    out = subprocess.run(
        [
            "sh",
            "-c",
            openshell_env._EXPORT_STDIN_AND_EXEC,
            "tasktrace-capture",
            'printf "%s|%s|%s" "$API_KEY" "${EMPTY-unset}" "$BASH_VERSION"',
        ],
        input=script,
        capture_output=True,
        check=True,
    ).stdout.decode()
    value, empty, bash_version = out.split("|")
    assert (value, empty) == ("s3cr3t 'value'\nline2", "") and bash_version


def test_verifier_runs_with_its_own_home(tmp_path, fakes):
    """The verifier's uv must not reuse the agent's ~/.local/bin/uv (OpenShell pins each executable's hash)."""
    from harbor.models.task.config import TaskOS
    from harbor.utils.scripts import build_execution_command

    environment, cli = _make_environment(tmp_path)
    asyncio.run(environment.start(force_build=False))

    def home_of_last_exec():
        return f"HOME={_exec_env(cli.calls[-1])['HOME']}"

    verifier = build_execution_command(
        "/tests/test.sh", stdout_path="/logs/verifier/test-stdout.txt", task_os=TaskOS.LINUX
    )
    asyncio.run(environment.exec(verifier))
    assert home_of_last_exec() == f"HOME={openshell_env.VERIFIER_HOME}"
    asyncio.run(environment.exec("bash /tests/helper.sh"))
    assert home_of_last_exec() == "HOME=/sandbox"


def test_start_records_the_derived_image_for_the_trace(tmp_path, fakes):
    environment, _ = _make_environment(tmp_path)
    asyncio.run(environment.start(force_build=False))
    record = json.loads((environment.trial_paths.trial_dir / openshell_env.RUNTIME_IMAGE_NAME).read_text())
    assert record == {
        "runtime": "openshell",
        "image": "tasktrace-capture-openshell/test-task:abc123",
        "base_image": "ubuntu:24.04",
    }
