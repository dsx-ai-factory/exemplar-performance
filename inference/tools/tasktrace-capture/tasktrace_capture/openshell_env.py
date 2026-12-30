# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Harbor environment backend for NVIDIA OpenShell sandboxes."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import shlex
import tempfile
import uuid
from contextlib import suppress
from pathlib import Path

from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import (
    EnvironmentCapabilities,
    EnvironmentResourceCapabilities,
)
from harbor.environments.definition import should_use_prebuilt_docker_image
from harbor.environments.tar_transfer import (
    extract_dir_from_bytes,
    pack_dir_to_bytes,
    remote_unpack_command,
)
from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.config import ResourceMode
from harbor.models.trial.paths import EnvironmentPaths

from tasktrace_capture.openshell.client import (
    OPENSHELL_BIN_ENV,
    OPENSHELL_OWNER_LABEL,
    PLAIN_OUTPUT_ENV,
    openshell_binary,
    output_tail,
)
from tasktrace_capture.openshell.images import (
    IMAGE_BASHRC_COPY,
    SANDBOX_HOME,
    VERIFIER_HOME,
    PreparedImage,
    is_harbor_root_package_step,
    prepare_image,
)
from tasktrace_capture.openshell.policy import (
    build_policy,
    inference_endpoints_from_env,
)
from tasktrace_capture.runtimes import OWNER_ENV
from tasktrace_capture.runtimes._shared import (
    ENV_KEY_RE,
    agent_matches,
    apply_api_key_rotation,
    ensure_claude_code_cached_on_host,
    forward_env_vars,
    is_agent_command,
    is_claude_code_install_command,
    positive_int_env,
    requested_claude_code_version,
    wait_at_barrier,
)
from tasktrace_capture.shell_capture import (
    CAPTURE_SCRIPT_NAME,
    IMAGE_BASHRC,
    MINI_SWE_TRACE_MODULE_FILE,
    RUNTIME_IMAGE_NAME,
    command_starts_login_shell,
    install_login_shell_capture_command,
    instrument_agent_launch,
    prepare_shell_capture,
    shell_capture_enabled,
    with_image_bash_env,
)

TRIAL_LABEL = "tasktrace-capture-trial"
CREATE_TIMEOUT_ENV = "TASKTRACE_CAPTURE_OPENSHELL_CREATE_TIMEOUT_SECONDS"
_DEFAULT_CREATE_TIMEOUT_SECONDS = 900
_TRANSFER_TIMEOUT_SECONDS = 600
_STDIN_CHUNK_BYTES = 2 * 1024 * 1024
_NAME_PREFIX = "tt-"
_NAME_SUFFIX_LEN = 16
_CLAUDE_CODE_VERSION_CHECK = 'export PATH="$HOME/.local/bin:$PATH"; claude --version'
_EXPORT_STDIN_AND_EXEC = 'set -a; eval "$(cat)"; set +a; exec bash -c "$1"'
_BASH_READONLY = frozenset({"BASHOPTS", "BASH_VERSINFO", "EUID", "PPID", "SHELLOPTS", "UID"})
_CLI_NOT_FOUND = f"openshell CLI not found; install it or set {OPENSHELL_BIN_ENV} to its path"


def _is_verifier_command(command: str) -> bool:
    """Harbor runs a verifier as `(/tests/<script>) > /logs/verifier/<file> 2>&1`."""
    return command.startswith(f"({EnvironmentPaths.tests_dir}/") and f") > {EnvironmentPaths.verifier_dir}/" in command


def _env_script(env: dict[str, str]) -> bytes:
    """``env`` as shell assignments for the exec wrapper to read from stdin, keeping values off any command line."""
    return "".join(
        f"{key}={shlex.quote(value)}\n"
        for key, value in env.items()
        if ENV_KEY_RE.match(key) and not key.startswith("OPENSHELL_") and key not in _BASH_READONLY
    ).encode()


def _sandbox_name() -> str:
    return _NAME_PREFIX + uuid.uuid4().hex[:_NAME_SUFFIX_LEN]


def _decode(data: bytes) -> str:
    return data.decode(errors="replace")


class OpenShellEnvironment(BaseEnvironment):
    """Run a Harbor trial in one OpenShell sandbox."""

    def __init__(
        self,
        environment_dir: Path,
        environment_name: str,
        session_id: str,
        trial_paths,
        task_env_config,
        logger: logging.Logger | None = None,
        **kwargs,
    ):
        self._name: str | None = None
        self._image: PreparedImage | None = None
        self._barrier_passed = False
        self._capture_files_synced: set[str] = set()
        self._login_capture_ready = False
        self._scratch = tempfile.TemporaryDirectory(prefix="tasktrace-capture-openshell-")
        super().__init__(
            environment_dir=environment_dir,
            environment_name=environment_name,
            session_id=session_id,
            trial_paths=trial_paths,
            task_env_config=task_env_config,
            logger=logger,
            **kwargs,
        )

    @staticmethod
    def type() -> EnvironmentType:
        return EnvironmentType.DOCKER

    @classmethod
    def resource_capabilities(cls) -> EnvironmentResourceCapabilities:
        return EnvironmentResourceCapabilities(cpu_limit=True, memory_limit=True)

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        return EnvironmentCapabilities(disable_internet=True, network_allowlist=True)

    @classmethod
    def preflight(cls) -> None:
        if openshell_binary() is None:
            raise SystemExit(_CLI_NOT_FOUND)

    def _validate_definition(self) -> None:
        if self.task_env_config.gpus:
            raise ValueError("OpenShellEnvironment does not yet support GPU task requests")
        if not self.task_env_config.docker_image and not (self.environment_dir / "Dockerfile").is_file():
            raise ValueError("OpenShellEnvironment requires [environment].docker_image or an environment/Dockerfile")

    async def _cli(
        self,
        *args: str,
        stdin: bytes | None = None,
        timeout: float | None = None,
        check: bool = True,
    ) -> tuple[int, bytes, bytes]:
        binary = openshell_binary()
        if binary is None:
            raise RuntimeError(_CLI_NOT_FOUND)
        proc = await asyncio.create_subprocess_exec(
            binary,
            *args,
            stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={**os.environ, **PLAIN_OUTPUT_ENV},
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(stdin), timeout)
            rc = proc.returncode or 0
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            rc, out, err = 124, b"", b"openshell CLI call timed out"
        except BaseException:
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
            raise
        if check and rc != 0:
            raise RuntimeError(f"`openshell {shlex.join(args)}` failed with exit code {rc}: {output_tail(err or out)}")
        return rc, out, err

    async def _sh(self, script: str, *, stdin: bytes | None = None, check: bool = True) -> tuple[int, bytes, bytes]:
        """Run an adapter-internal shell snippet as the sandbox user."""
        name, _ = self._started()
        return await self._cli(
            "sandbox",
            "exec",
            "-n",
            name,
            "--no-tty",
            "--no-login-shell",
            "--env",
            f"HOME={SANDBOX_HOME}",
            "--",
            "sh",
            "-c",
            script,
            stdin=stdin,
            timeout=_TRANSFER_TIMEOUT_SECONDS,
            check=check,
        )

    def _started(self) -> tuple[str, PreparedImage]:
        if self._name is None or self._image is None:
            raise RuntimeError("OpenShell sandbox has not been started")
        return self._name, self._image

    async def start(self, force_build: bool) -> None:
        agent = os.environ.get("_TASKTRACE_CAPTURE_AGENT", "") or None
        inference = inference_endpoints_from_env(os.environ)
        create_timeout = positive_int_env(CREATE_TIMEOUT_ENV, _DEFAULT_CREATE_TIMEOUT_SECONDS)
        claude_code_binary = await self._host_claude_code() if agent_matches(agent, "claude-code") else None
        self._image = await prepare_image(
            base_image=self.task_env_config.docker_image or "",
            task_name=self.environment_name,
            environment_dir=self.environment_dir,
            build_from_dockerfile=not should_use_prebuilt_docker_image(
                self.environment_dir, docker_image=self.task_env_config.docker_image, force_build=force_build
            ),
            workdir=self.task_env_config.workdir,
            agent=agent,
            claude_code_binary=claude_code_binary,
            logger=self.logger,
        )
        (self.trial_paths.trial_dir / RUNTIME_IMAGE_NAME).write_text(
            json.dumps(
                {
                    "runtime": "openshell",
                    "image": self._image.tag,
                    "base_image": self.task_env_config.docker_image or None,
                }
            )
        )
        policy_path = Path(self._scratch.name) / "policy.yaml"
        policy_path.write_text(
            build_policy(
                workdir=self._image.workdir,
                network_policy=self._network_policy,
                agent=agent,
                inference_endpoints=inference,
            )
        )
        self._name = _sandbox_name()
        args = [
            "sandbox",
            "create",
            "--name",
            self._name,
            "--from",
            self._image.tag,
            "--policy",
            str(policy_path),
            "--label",
            f"{TRIAL_LABEL}={self.session_id[:63]}",
            "--detach",
            "--no-tty",
            "--no-auto-providers",
        ]
        owner = os.environ.get(OWNER_ENV, "").strip()
        if owner:
            args += ["--label", f"{OPENSHELL_OWNER_LABEL}={owner}"]
        else:
            self.logger.warning("%s is unset; this sandbox is excluded from owner-scoped cleanup", OWNER_ENV)
        args += self._resource_args()
        args += ["--", "sleep", "infinity"]
        try:
            await self._cli(*args, timeout=create_timeout)
            self.logger.info("Created OpenShell sandbox %s from %s", self._name, self._image.tag)
            await self._upload_environment_dir_after_start()
        except BaseException:
            await self.stop(delete=True)
            raise

    async def _host_claude_code(self) -> Path | None:
        """The host-cached claude-code binary to bake into the image, or None on a cache miss."""
        cached = await asyncio.to_thread(
            ensure_claude_code_cached_on_host, version=requested_claude_code_version(), logger=self.logger
        )
        if cached is None or not cached.is_file():
            self.logger.info("claude-code is not cached on the host; the image will not include it")
            return None
        return cached

    def _resource_args(self) -> list[str]:
        args: list[str] = []
        cpus = self._resource_limit_value("cpu", auto_mode=ResourceMode.LIMIT)
        if cpus is not None:
            args += ["--cpu", str(cpus)]
        memory_mb = self._resource_limit_value("memory", auto_mode=ResourceMode.LIMIT)
        if memory_mb is not None:
            args += ["--memory", f"{memory_mb}Mi"]
        return args

    async def stop(self, delete: bool) -> None:
        name, self._name = self._name, None
        if name is None:
            return
        with suppress(Exception):
            _, out, _ = await self._cli("logs", name, "--since", "24h", timeout=60)
            (self.trial_paths.trial_dir / "openshell-sandbox.log").write_bytes(out)
        if delete:
            rc, out, err = await self._cli("sandbox", "delete", name, timeout=180, check=False)
            if rc != 0:
                self.logger.warning("Failed to delete OpenShell sandbox %s: %s", name, output_tail(err or out))
            else:
                self.logger.info("Deleted OpenShell sandbox %s", name)
        with suppress(Exception):
            self._scratch.cleanup()

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        as_root = str(self._resolve_user(user)) in ("root", "0")
        if as_root and is_harbor_root_package_step(command):
            self.logger.info("Skipping root-only agent package step (provided by the derived image)")
            return ExecResult(stdout=None, stderr=None, return_code=0)
        name, image = self._started()
        if is_claude_code_install_command(command):
            baked = await self._check_baked_claude_code(image)
            if baked is not None:
                return baked

        merged_env = forward_env_vars(self._merge_env(env) or {})
        merged_env = apply_api_key_rotation(merged_env, container_name=self.session_id, logger=self.logger)
        home = VERIFIER_HOME if _is_verifier_command(command) else SANDBOX_HOME
        merged_env = with_image_bash_env({**image.env, "HOME": home, **merged_env})
        if merged_env.get("BASH_ENV") == IMAGE_BASHRC:
            merged_env["BASH_ENV"] = IMAGE_BASHRC_COPY
        agent_hint = os.environ.get("_TASKTRACE_CAPTURE_AGENT", "")
        if not self._barrier_passed and is_agent_command(command, agent_hint):
            self._barrier_passed = True
            await wait_at_barrier(container_name=self.session_id, logger=self.logger)
        if shell_capture_enabled():
            command, merged_env = instrument_agent_launch(command, agent_hint, merged_env, self.trial_paths.agent_dir)
            await self._sync_capture_files()
            if command_starts_login_shell(command, agent_hint):
                await self._prepare_login_shell_capture()

        args = [
            "sandbox",
            "exec",
            "-n",
            name,
            "--no-tty",
            "--no-login-shell",
            "--workdir",
            cwd or image.workdir,
            "--timeout",
            str(int(timeout_sec or 0)),
            "--",
            "sh",
            "-c",
            _EXPORT_STDIN_AND_EXEC,
            "tasktrace-capture",
            command,
        ]
        rc, out, err = await self._cli(
            *args,
            stdin=_env_script(merged_env),
            timeout=(timeout_sec + 60) if timeout_sec else None,
            check=False,
        )
        if as_root and rc != 0:
            self.logger.debug("Root-requested command failed as the sandbox user (rc=%d): %s", rc, command[:200])
        return ExecResult(stdout=_decode(out) or None, stderr=_decode(err) or None, return_code=rc)

    async def _sync_capture_files(self) -> None:
        """Copy shell-capture helpers to /logs/agent; Docker gets them through a bind mount."""
        for name in (CAPTURE_SCRIPT_NAME, MINI_SWE_TRACE_MODULE_FILE):
            local = self.trial_paths.agent_dir / name
            if name in self._capture_files_synced or not local.is_file():
                continue
            await self.upload_file(local, f"{EnvironmentPaths.agent_dir}/{name}")
            self._capture_files_synced.add(name)

    async def _prepare_login_shell_capture(self) -> None:
        """Enable the tracer for a future login shell (Terminus starts one inside tmux)."""
        if self._login_capture_ready:
            return
        prepare_shell_capture(self.trial_paths.agent_dir)
        await self._sync_capture_files()
        rc, _, err = await self._sh(install_login_shell_capture_command(), check=False)
        if rc == 0:
            self._login_capture_ready = True
        else:
            self.logger.warning("Unable to install Bash command timing hook: %s", output_tail(err))

    async def _check_baked_claude_code(self, image: PreparedImage) -> ExecResult | None:
        """``claude --version`` from the baked-in binary, or None to run Harbor's installer."""
        if not image.claude_code:
            return None
        rc, out, err = await self._sh(_CLAUDE_CODE_VERSION_CHECK, check=False)
        if rc != 0:
            self.logger.warning(
                "claude-code baked into %s did not run (rc=%d): %s; running Harbor's installer instead",
                image.tag,
                rc,
                output_tail(err),
            )
            return None
        self.logger.info(
            "Using claude-code baked into %s at %s: %s", image.tag, image.claude_code, _decode(out).strip()
        )
        return ExecResult(stdout=_decode(out) or None, stderr=_decode(err) or None, return_code=0)

    async def _push(self, data: bytes, remote_path: str) -> None:
        quoted = shlex.quote(remote_path)
        await self._sh(f'mkdir -p "$(dirname {quoted})" && : > {quoted}')
        for offset in range(0, len(data), _STDIN_CHUNK_BYTES):
            await self._sh(f"base64 -d >> {quoted}", stdin=base64.b64encode(data[offset : offset + _STDIN_CHUNK_BYTES]))

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        source = Path(source_path)
        if not source.is_file():
            raise FileNotFoundError(f"Source file not found: {source}")
        await self._push(source.read_bytes(), target_path)
        await self._sh(f"chmod {source.stat().st_mode & 0o777:o} {shlex.quote(target_path)}")

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        source = Path(source_dir)
        if not source.is_dir():
            raise FileNotFoundError(f"Source directory not found: {source}")
        archive = f"/tmp/.tasktrace-capture-upload-{uuid.uuid4().hex}.tar.gz"
        await self._push(pack_dir_to_bytes(source, compress=True).getvalue(), archive)
        await self._sh(f"{remote_unpack_command(archive, target_dir)}; rc=$?; rm -f {archive}; exit $rc")

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        _, out, _ = await self._sh(f"base64 -w0 < {shlex.quote(source_path)}")
        destination = Path(target_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_bytes(base64.b64decode(out))
        temporary.replace(destination)

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        archive = f"/tmp/.tasktrace-capture-download-{uuid.uuid4().hex}.tar.gz"
        _, out, _ = await self._sh(
            f"tar -czf {archive} -C {shlex.quote(source_dir)} . && base64 -w0 {archive}; rc=$?; rm -f {archive}; exit $rc"
        )
        extract_dir_from_bytes(base64.b64decode(out), target_dir)
