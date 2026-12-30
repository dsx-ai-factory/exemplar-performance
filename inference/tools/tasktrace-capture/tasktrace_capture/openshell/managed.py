# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A private OpenShell gateway that TaskTrace-capture runs for one invocation."""

from __future__ import annotations

import atexit
import ctypes
import fcntl
import json
import os
import platform
import shlex
import shutil
import signal
import socket
import subprocess
import tarfile
import time
import uuid
from pathlib import Path
from typing import IO

from tasktrace_capture.openshell import client, host
from tasktrace_capture.runtimes._shared import download, node_tmp_dir, user_cache_dir

MANAGED_OPENSHELL_VERSION = "0.1.5"
_RELEASE_URL = "https://github.com/NVIDIA/OpenShell/releases/download/v{version}/{asset}"
_ASSETS: dict[str, dict[str, tuple[str, str]]] = {
    "x86_64": {
        "openshell": (
            "openshell-x86_64-unknown-linux-musl.tar.gz",
            "ca1ad6e6fbb4a6cd407e95763391b8ecff02912e7d9c467e7ca22696fe80af69",
        ),
        "openshell-gateway": (
            "openshell-gateway-x86_64-unknown-linux-gnu.tar.gz",
            "6ed6a6aff420c65250082cc1db48dc6271a6f5eec0e0068133566ffae4aa788b",
        ),
    },
    "aarch64": {
        "openshell": (
            "openshell-aarch64-unknown-linux-musl.tar.gz",
            "30c949b4ac07a9c8245c1248eb82e4eb241615134fcabf3c9bf30dec7d00addf",
        ),
        "openshell-gateway": (
            "openshell-gateway-aarch64-unknown-linux-gnu.tar.gz",
            "125f9f43b8d06da8280c78089904a6da2faa7c4cb03f82db3b31fc980cf6c62d",
        ),
    },
}
_MACHINE_ALIASES = {"amd64": "x86_64", "arm64": "aarch64"}
MIN_GLIBC = (2, 28)

CACHE_DIR_ENV = "TASKTRACE_OPENSHELL_CACHE_DIR"
GATEWAY_NAME = "tasktrace-capture"
NAMESPACE_LABEL = "openshell.ai/sandbox-namespace"
_NAMESPACE_PREFIX = "tasktrace-capture"
_OWNER_LOCK = "owner.lock"
_CLI_OVERRIDES = ("OPENSHELL_GATEWAY_ENDPOINT", "OPENSHELL_GATEWAY_INSECURE", "OPENSHELL_WORKSPACE")
_START_TIMEOUT_SEC = 90
_STOP_TIMEOUT_SEC = 15
_PR_SET_PDEATHSIG = 1


class ManagedGatewayError(RuntimeError):
    """The managed gateway could not be prepared or started."""


def machine() -> str | None:
    """The release architecture for this host, or None when OpenShell publishes none."""
    value = platform.machine().strip().lower()
    value = _MACHINE_ALIASES.get(value, value)
    return value if value in _ASSETS else None


def cache_root() -> Path:
    return user_cache_dir(CACHE_DIR_ENV, "tasktrace", "openshell", MANAGED_OPENSHELL_VERSION)


def glibc_check() -> tuple[str, bool, str]:
    family, version = platform.libc_ver()
    parsed = tuple(int(part) for part in version.split(".")[:2] if part.isdigit())
    return (
        f"glibc 2.28 or newer for openshell-gateway ({' '.join(filter(None, (family, version))) or 'unknown libc'})",
        family == "glibc" and len(parsed) == 2 and parsed >= MIN_GLIBC,
        "The managed gateway is a glibc build; use --openshell-gateway existing with a gateway "
        "installed another way",
    )


def requirement_checks() -> list[tuple[str, bool, str]]:
    """Host checks plus what the managed binaries need."""
    arch = machine()
    return [
        *host.host_checks(),
        (
            f"OpenShell release for this architecture ({platform.machine()})",
            arch is not None,
            "OpenShell publishes Linux x86_64 and aarch64 builds",
        ),
        glibc_check(),
    ]


def _extract_binary(archive: Path, name: str, destination: Path) -> None:
    with tarfile.open(archive, "r:gz") as tar:
        member = next((m for m in tar.getmembers() if m.isfile() and m.name.removeprefix("./") == name), None)
        source = tar.extractfile(member) if member is not None else None
        if source is None:
            raise ManagedGatewayError(f"{archive.name} does not contain {name}")
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("wb") as output:
                shutil.copyfileobj(source, output)
            temporary.chmod(0o755)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)


def ensure_binaries() -> tuple[Path, Path]:
    """The cached ``openshell`` CLI and ``openshell-gateway``, downloaded on first use."""
    arch = machine()
    if arch is None:
        raise ManagedGatewayError(f"OpenShell publishes no release for {platform.machine()}")
    assets = _ASSETS[arch]
    root = cache_root() / arch
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    marker = root / "installed.json"
    expected = {name: sha256 for name, (_, sha256) in assets.items()}
    with (root / ".lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            installed = json.loads(marker.read_text())
        except (OSError, ValueError):
            installed = None
        if installed != expected or not all((root / name).is_file() for name in assets):
            marker.unlink(missing_ok=True)
            for name, (asset, sha256) in assets.items():
                archive = root / asset
                url = _RELEASE_URL.format(version=MANAGED_OPENSHELL_VERSION, asset=asset)
                try:
                    download(url, archive, expected_sha256=sha256)
                    _extract_binary(archive, name, root / name)
                except RuntimeError as exc:
                    raise ManagedGatewayError(str(exc)) from exc
                finally:
                    archive.unlink(missing_ok=True)
            marker.write_text(json.dumps(expected))
    return root / "openshell", root / "openshell-gateway"


def _namespace(owner: str) -> str:
    return f"{_NAMESPACE_PREFIX}-{os.getuid()}-{owner}"


def _owner_exited(state_dir: Path) -> bool:
    """Whether the invocation that created ``state_dir`` has exited, which releases its owner lock."""
    try:
        with (state_dir / _OWNER_LOCK).open("rb") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _namespaced(kind: str) -> list[tuple[str, str]]:
    """``(id, namespace)`` of the Docker containers or volumes any OpenShell gateway labelled."""
    label = '{{.Label "' + NAMESPACE_LABEL + '"}}'
    if kind == "container":
        args = ["ps", "-a", "--filter", f"label={NAMESPACE_LABEL}", "--format", "{{.ID}} " + label]
    else:
        args = ["volume", "ls", "--filter", f"label={NAMESPACE_LABEL}", "--format", "{{.Name}} " + label]
    result = client.run("docker", *args, timeout=60)
    if result is None or result.returncode != 0:
        return []
    return [(ident, namespace) for ident, _, namespace in (line.partition(" ") for line in result.stdout.splitlines())]


def remove_namespace_resources(should_remove) -> None:
    """Force-remove the Docker containers, then volumes, whose namespace ``should_remove`` accepts."""
    for kind, remove in (("container", ("rm", "-f")), ("volume", ("volume", "rm", "-f"))):
        ids = [ident for ident, namespace in _namespaced(kind) if should_remove(namespace)]
        if ids:
            client.run("docker", *remove, *ids, timeout=120)


def _state_prefix() -> str:
    return f"tasktrace-capture-openshell-gateway-{os.getuid()}-"


def reap_stale_gateways() -> None:
    """Remove what this user's earlier managed gateways left behind, once the invocation that started each exited."""
    state_prefix = _state_prefix()
    stale = {
        entry: _namespace(entry.name.removeprefix(state_prefix))
        for entry in Path(node_tmp_dir()).glob(f"{state_prefix}*")
        if entry.is_dir() and _owner_exited(entry)
    }
    if stale:
        namespaces = set(stale.values())
        remove_namespace_resources(lambda namespace: namespace in namespaces)
    for entry in stale:
        shutil.rmtree(entry, ignore_errors=True)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _die_with_parent() -> None:
    """Runs in the gateway child: deliver SIGTERM to it when TaskTrace-capture exits."""
    ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)


def _gateway_toml(namespace: str) -> str:
    return (
        "[openshell]\nversion = 2\n\n"
        '[openshell.gateway]\ncompute_driver = "docker"\n\n'
        f'[openshell.drivers.docker]\nsandbox_label = "{namespace}"\n'
    )


def _write_cli_wrapper(path: Path, cli: Path, config_home: Path, state_home: Path, tls_dir: Path) -> None:
    exports = " ".join(
        f"{name}={shlex.quote(str(value))}"
        for name, value in (
            ("XDG_CONFIG_HOME", config_home),
            ("XDG_STATE_HOME", state_home),
            ("OPENSHELL_LOCAL_TLS_DIR", tls_dir),
            ("OPENSHELL_GATEWAY", GATEWAY_NAME),
        )
    )
    path.write_text(
        "#!/bin/sh\n"
        "# Written by tasktrace-capture: the openshell CLI bound to this invocation's private gateway.\n"
        f"unset {' '.join(_CLI_OVERRIDES)}\n"
        f"export {exports}\n"
        f'exec {shlex.quote(str(cli))} "$@"\n'
    )
    path.chmod(0o700)


def _log_tail(path: Path) -> str:
    try:
        return client.output_tail(path.read_bytes())
    except OSError:
        return ""


def _failure(result: subprocess.CompletedProcess[str] | None) -> str:
    return "it did not run or timed out" if result is None else client.output_tail(result.stderr or result.stdout)


class ManagedGateway:
    """One running private gateway; ``stop()`` tears it and its sandboxes down."""

    def __init__(
        self, root: Path, port: int, namespace: str, cli: Path, process: subprocess.Popen, lock: IO[bytes] | None = None
    ) -> None:
        self.root = root
        self.port = port
        self.namespace = namespace
        self.cli = cli
        self.process = process
        self._lock = lock
        self.log_path = root / "gateway.log"
        self._keep_log: Path | None = None
        self._stopped = False

    @property
    def endpoint(self) -> str:
        return f"https://127.0.0.1:{self.port}"

    def keep_log(self, destination: Path) -> None:
        """Copy the gateway log to ``destination`` when the gateway stops."""
        self._keep_log = destination

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=_STOP_TIMEOUT_SEC)
            except (ProcessLookupError, PermissionError):
                pass
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        remove_namespace_resources(lambda namespace: namespace == self.namespace)
        if self._keep_log is not None:
            try:
                shutil.copyfile(self.log_path, self._keep_log)
            except OSError:
                pass
        shutil.rmtree(self.root, ignore_errors=True)
        if self._lock is not None:
            self._lock.close()


_active: ManagedGateway | None = None


def active() -> ManagedGateway | None:
    """The gateway this process started, if any."""
    return _active


def start(owner: str) -> ManagedGateway:
    """Download OpenShell if needed, start a private gateway, and route the openshell CLI to it."""
    global _active
    if _active is not None:
        return _active
    unmet = [f"{label}: {fix}" for label, ok, fix in requirement_checks() if not ok]
    if unmet:
        raise ManagedGatewayError("this host cannot run OpenShell sandboxes:\n  - " + "\n  - ".join(unmet))
    try:
        gateway = _launch(owner)
    except OSError as exc:
        raise ManagedGatewayError(str(exc)) from exc
    _active = gateway
    atexit.register(gateway.stop)
    try:
        _connect(gateway)
    except BaseException:
        gateway.stop()
        _active = None
        raise
    os.environ[client.OPENSHELL_BIN_ENV] = str(gateway.cli)
    return gateway


def _launch(owner: str) -> ManagedGateway:
    """Start the gateway with its state in a directory that is locked for ``owner`` before stale discovery can see it."""
    cli, gateway_binary = ensure_binaries()
    reap_stale_gateways()
    root = Path(node_tmp_dir()) / f"{_state_prefix()}{owner}"
    hidden = root.with_name(f".{root.name}")
    hidden.mkdir(mode=0o700)
    lock = (hidden / _OWNER_LOCK).open("wb")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        hidden.rename(root)
        config_home, state_home = root / "config", root / "state"
        tls_dir = state_home / "openshell" / "tls"
        for directory in (config_home, state_home):
            directory.mkdir(mode=0o700)
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("OPENSHELL_") or key == "OPENSHELL_TELEMETRY_ENABLED"
        }
        environment.update(
            XDG_CONFIG_HOME=str(config_home),
            XDG_STATE_HOME=str(state_home),
            OPENSHELL_LOCAL_TLS_DIR=str(tls_dir),
            NO_COLOR="1",
        )
        certs = client.run(
            str(gateway_binary),
            *("generate-certs", "--output-dir", str(tls_dir), "--server-san", "host.openshell.internal"),
            timeout=60,
            env=environment,
        )
        if certs is None or certs.returncode != 0:
            raise ManagedGatewayError(f"openshell-gateway generate-certs failed: {_failure(certs)}")

        namespace = _namespace(owner)
        config = root / "gateway.toml"
        config.write_text(_gateway_toml(namespace))
        wrapper = root / "openshell"
        _write_cli_wrapper(wrapper, cli, config_home, state_home, tls_dir)
        port = _free_port()
        with (root / "gateway.log").open("ab") as log:
            process = subprocess.Popen(
                [
                    gateway_binary,
                    "--config", config,
                    "--bind-address", "127.0.0.1",
                    "--port", str(port),
                    "--compute-driver", "docker",
                    "--tls-cert", tls_dir / "server" / "tls.crt",
                    "--tls-key", tls_dir / "server" / "tls.key",
                    "--tls-client-ca", tls_dir / "ca.crt",
                ],  # fmt: skip
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                preexec_fn=_die_with_parent,
            )
        return ManagedGateway(root, port, namespace, wrapper, process, lock)
    except BaseException:
        lock.close()
        shutil.rmtree(hidden, ignore_errors=True)
        shutil.rmtree(root, ignore_errors=True)
        raise


def _connect(gateway: ManagedGateway) -> None:
    """Register the gateway with the wrapper's CLI config and wait until it reports Connected."""
    cli = str(gateway.cli)
    added = client.run(cli, "gateway", "add", gateway.endpoint, "--local", "--name", GATEWAY_NAME, timeout=30)
    if added is None or added.returncode != 0:
        raise ManagedGatewayError(f"`openshell gateway add` failed: {_failure(added)}")
    deadline = time.monotonic() + _START_TIMEOUT_SEC
    while time.monotonic() < deadline:
        if gateway.process.poll() is not None:
            raise ManagedGatewayError(
                f"openshell-gateway exited with code {gateway.process.returncode}:\n{_log_tail(gateway.log_path)}"
            )
        status = client.run(cli, "status", timeout=10)
        if status is not None and status.returncode == 0 and client.parse_status(status.stdout)[0]:
            return
        time.sleep(1)
    raise ManagedGatewayError(
        f"openshell-gateway did not report Connected within {_START_TIMEOUT_SEC}s:\n{_log_tail(gateway.log_path)}"
    )
