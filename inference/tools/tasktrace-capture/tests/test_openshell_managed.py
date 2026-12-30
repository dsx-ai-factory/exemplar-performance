# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The managed OpenShell gateway and its host checks, needing no network, Docker, or OpenShell."""

from __future__ import annotations

import fcntl
import hashlib
import io
import os
import re
import subprocess
import tarfile
from pathlib import Path
from unittest import mock

import pytest
from tasktrace_capture.openshell import host, managed

DOCKER_RUN = "tasktrace_capture.openshell.client.subprocess.run"
RUST_MANAGED = Path(__file__).resolve().parents[2] / "tasktrace" / "src" / "openshell_managed.rs"


def _done(returncode=0, stdout="", stderr=""):
    return mock.Mock(returncode=returncode, stdout=stdout, stderr=stderr)


def _archive(directory: Path, name: str, member: str, content: bytes) -> tuple[str, str]:
    path = directory / name
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo(member)
        info.size = len(content)
        info.mode = 0o755
        tar.addfile(info, io.BytesIO(content))
    return name, hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def release(tmp_path, monkeypatch):
    """A fake OpenShell release for x86_64, served from a file:// URL."""
    served = tmp_path / "release"
    served.mkdir()
    assets = {
        "openshell": _archive(served, "cli.tar.gz", "openshell", b"cli"),
        "openshell-gateway": _archive(served, "gateway.tar.gz", "./openshell-gateway", b"gateway"),
    }
    monkeypatch.setattr(managed, "_ASSETS", {"x86_64": assets})
    monkeypatch.setattr(managed, "_RELEASE_URL", f"file://{served}/{{asset}}")
    monkeypatch.setattr(managed.platform, "machine", lambda: "x86_64")
    monkeypatch.setenv(managed.CACHE_DIR_ENV, str(tmp_path / "cache"))
    return served, assets


def test_binaries_are_downloaded_verified_and_cached(release, tmp_path):
    cli, gateway = managed.ensure_binaries()
    assert cli == tmp_path / "cache" / "x86_64" / "openshell" and cli.read_bytes() == b"cli"
    assert gateway.read_bytes() == b"gateway" and os.access(gateway, os.X_OK)
    assert not list((tmp_path / "cache" / "x86_64").glob("*.tar.gz"))

    served, _ = release
    for archive in served.iterdir():
        archive.unlink()
    assert managed.ensure_binaries() == (cli, gateway)


def test_checksum_mismatch_fails_and_leaves_no_binary(release, tmp_path, monkeypatch):
    served, assets = release
    monkeypatch.setitem(managed._ASSETS["x86_64"], "openshell", (assets["openshell"][0], "0" * 64))
    with pytest.raises(managed.ManagedGatewayError, match="SHA-256"):
        managed.ensure_binaries()
    cache = tmp_path / "cache" / "x86_64"
    assert not (cache / "openshell").exists() and not (cache / "installed.json").exists()


def test_archive_without_the_binary_is_rejected(release, monkeypatch):
    served, _ = release
    monkeypatch.setitem(managed._ASSETS["x86_64"], "openshell", _archive(served, "other.tar.gz", "not-it", b"x"))
    with pytest.raises(managed.ManagedGatewayError, match="does not contain openshell"):
        managed.ensure_binaries()


def test_unsupported_architecture_is_reported(monkeypatch):
    monkeypatch.setattr(managed.platform, "machine", lambda: "riscv64")
    assert managed.machine() is None
    with pytest.raises(managed.ManagedGatewayError, match="no release for riscv64"):
        managed.ensure_binaries()


def test_cache_root_defaults_to_xdg_cache(monkeypatch, tmp_path):
    monkeypatch.delenv(managed.CACHE_DIR_ENV)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert managed.cache_root() == tmp_path / "tasktrace" / "openshell" / managed.MANAGED_OPENSHELL_VERSION


@pytest.mark.parametrize(
    ("libc", "ok"),
    [(("glibc", "2.39"), True), (("glibc", "2.28"), True), (("glibc", "2.17"), False), (("", ""), False)],
)
def test_glibc_check(monkeypatch, libc, ok):
    monkeypatch.setattr(managed.platform, "libc_ver", lambda: libc)
    assert managed.glibc_check()[1] is ok


@pytest.mark.parametrize(
    ("system", "release", "ok"),
    [("Linux", "6.8.0-100-generic", True), ("Linux", "6.2.0", True), ("Linux", "4.18.0-553.el8_10.x86_64", False),
     ("Darwin", "25.6.0", False)],
)  # fmt: skip
def test_kernel_check(monkeypatch, system, release, ok):
    monkeypatch.setattr(host.platform, "system", lambda: system)
    label, passed, _ = host.kernel_check(release)
    assert passed is ok and release in label


def test_landlock_check_reads_the_active_lsm_list(tmp_path):
    lsm = tmp_path / "lsm"
    lsm.write_text("lockdown,capability,landlock,yama,apparmor\n")
    assert host.landlock_check(lsm)[1] is True
    lsm.write_text("capability,selinux\n")
    assert host.landlock_check(lsm)[1] is False
    assert host.landlock_check(tmp_path / "unreadable") is None


@pytest.mark.parametrize(
    ("result", "ok", "fix"),
    [
        (_done(stdout="29.2.1\n"), True, ""),
        (_done(stdout="26.1.3\n"), False, "Upgrade Docker"),
        (_done(returncode=1, stderr="permission denied while trying to connect"), False, "docker group"),
    ],
)
def test_docker_check(monkeypatch, result, ok, fix):
    monkeypatch.setattr(host.shutil, "which", lambda name: "/usr/bin/docker")
    with mock.patch(DOCKER_RUN, return_value=result):
        label, passed, hint = host.docker_check()
    assert passed is ok and fix in hint


def test_docker_check_without_docker(monkeypatch):
    monkeypatch.setattr(host.shutil, "which", lambda name: None)
    assert host.docker_check()[1] is False


def test_unmet_requirements_stop_before_any_download(monkeypatch):
    monkeypatch.setattr(
        managed, "requirement_checks", lambda: [("Linux kernel 6.2 or newer (4.18)", False, "use a newer host")]
    )
    with mock.patch.object(managed, "ensure_binaries") as ensure:
        with pytest.raises(managed.ManagedGatewayError, match="Linux kernel 6.2 or newer .4.18.: use a newer host"):
            managed.start("rtowner")
    ensure.assert_not_called()
    assert managed.active() is None


def test_cli_wrapper_binds_the_private_gateway(tmp_path):
    fake_cli = tmp_path / "fake-openshell"
    fake_cli.write_text(
        "#!/bin/sh\n"
        'echo "args=$*"\n'
        'echo "config=$XDG_CONFIG_HOME state=$XDG_STATE_HOME tls=$OPENSHELL_LOCAL_TLS_DIR gw=$OPENSHELL_GATEWAY"\n'
        'echo "endpoint=${OPENSHELL_GATEWAY_ENDPOINT:-unset} color=${OPENSHELL_COLOR:-unset}"\n'
    )
    fake_cli.chmod(0o755)
    wrapper = tmp_path / "with space" / "openshell"
    wrapper.parent.mkdir()
    managed._write_cli_wrapper(wrapper, fake_cli, tmp_path / "cfg dir", tmp_path / "st", tmp_path / "st" / "tls")
    env = {
        **os.environ,
        "OPENSHELL_GATEWAY": "mine",
        "OPENSHELL_GATEWAY_ENDPOINT": "https://x",
        "OPENSHELL_COLOR": "never",
    }
    out = subprocess.run([str(wrapper), "sandbox", "list", "two words"], env=env, capture_output=True, text=True).stdout
    assert "args=sandbox list two words" in out
    assert f"config={tmp_path}/cfg dir state={tmp_path}/st tls={tmp_path}/st/tls gw={managed.GATEWAY_NAME}" in out
    assert "endpoint=unset color=never" in out


def _listing(*pairs):
    return _done(stdout="".join(f"{ident} {namespace}\n" for ident, namespace in pairs))


def _state_dir(root: Path, name: str, *, locked_by: list | None = None) -> Path:
    path = root / name
    path.mkdir()
    lock = (path / "owner.lock").open("wb")
    if locked_by is None:
        lock.close()
    else:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        locked_by.append(lock)
    return path


def test_only_gateways_whose_owner_exited_are_reaped(monkeypatch, tmp_path):
    uid, held = os.getuid(), []
    monkeypatch.setattr(managed, "node_tmp_dir", lambda: str(tmp_path))
    _state_dir(tmp_path, f"tasktrace-capture-openshell-gateway-{uid}-rtdead")
    _state_dir(tmp_path, f"tasktrace-capture-openshell-gateway-{uid}-rtlive", locked_by=held)
    _state_dir(tmp_path, f"tasktrace-capture-openshell-gateway-{uid + 1}-rtother")
    _state_dir(tmp_path, f".tasktrace-capture-openshell-gateway-{uid}-rthidden")
    (tmp_path / f"tasktrace-capture-openshell-gateway-{uid}-rtstarting").mkdir()
    (tmp_path / "unrelated").mkdir()
    containers = _listing(
        ("c-dead", f"tasktrace-capture-{uid}-rtdead"),
        ("c-live", f"tasktrace-capture-{uid}-rtlive"),
        ("c-invisible", f"tasktrace-capture-{uid}-rtelsewhere"),
        ("c-other-user", f"tasktrace-capture-{uid + 1}-rtother"),
        ("c-other-gateway", "default"),
    )
    volumes = _listing(("v-dead", f"tasktrace-capture-{uid}-rtdead"), ("v-live", f"tasktrace-capture-{uid}-rtlive"))
    removals = []

    def fake_docker(binary, *args, timeout):
        assert binary == "docker"
        if args[0] == "ps":
            return containers
        if args[:2] == ("volume", "ls"):
            return volumes
        removals.append(args)
        return _done()

    monkeypatch.setattr(managed.client, "run", fake_docker)
    managed.reap_stale_gateways()
    assert removals == [("rm", "-f", "c-dead"), ("volume", "rm", "-f", "v-dead")]
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        [
            f"tasktrace-capture-openshell-gateway-{uid}-rtlive",
            f"tasktrace-capture-openshell-gateway-{uid + 1}-rtother",
            f"tasktrace-capture-openshell-gateway-{uid}-rtstarting",
            f".tasktrace-capture-openshell-gateway-{uid}-rthidden",
            "unrelated",
        ]
    )


def test_the_state_directory_is_locked_before_stale_discovery_can_see_it(monkeypatch, tmp_path):
    monkeypatch.setattr(managed, "requirement_checks", lambda: [])
    monkeypatch.setattr(managed, "ensure_binaries", lambda: (tmp_path / "openshell", tmp_path / "openshell-gateway"))
    monkeypatch.setattr(managed, "reap_stale_gateways", lambda: None)
    monkeypatch.setattr(managed, "node_tmp_dir", lambda: str(tmp_path))
    visible_when_locking, visible_at_first_command = [], []
    real_flock = managed.fcntl.flock

    def flock(fd, operation):
        visible_when_locking.append([path.name for path in tmp_path.iterdir() if not path.name.startswith(".")])
        return real_flock(fd, operation)

    def first_command(*args, **kwargs):
        visible_at_first_command.extend((path.name, managed._owner_exited(path)) for path in tmp_path.iterdir())
        return _done(returncode=1, stderr="stop here")

    monkeypatch.setattr(managed.fcntl, "flock", flock)
    monkeypatch.setattr(managed.client, "run", first_command)
    with pytest.raises(managed.ManagedGatewayError, match="stop here"):
        managed.start("rtowner")
    assert visible_when_locking[0] == []
    assert visible_at_first_command == [(f"tasktrace-capture-openshell-gateway-{os.getuid()}-rtowner", False)]
    assert list(tmp_path.iterdir()) == []


def test_a_failed_start_leaves_no_state_and_reports_os_errors(monkeypatch, tmp_path):
    monkeypatch.setattr(managed, "requirement_checks", lambda: [])
    monkeypatch.setattr(managed, "ensure_binaries", lambda: (tmp_path / "openshell", tmp_path / "openshell-gateway"))
    monkeypatch.setattr(managed, "reap_stale_gateways", lambda: None)
    monkeypatch.setattr(managed, "node_tmp_dir", lambda: str(tmp_path))
    monkeypatch.setattr(managed.client, "run", lambda *args, **kwargs: _done())

    def no_wrapper(*args):
        raise PermissionError("cannot write the wrapper")

    monkeypatch.setattr(managed, "_write_cli_wrapper", no_wrapper)
    with pytest.raises(managed.ManagedGatewayError, match="cannot write the wrapper"):
        managed.start("rtowner")
    assert list(tmp_path.iterdir()) == [] and managed.active() is None


def test_connect_waits_for_connected_status(tmp_path):
    process = mock.Mock(poll=mock.Mock(return_value=None))
    gateway = managed.ManagedGateway(tmp_path, 4242, "ns", tmp_path / "openshell", process)
    replies = [
        _done(stdout="added"),
        _done(stdout="Status: Disconnected"),
        _done(stdout="Status: Connected\nVersion: 0.1.5"),
    ]
    with mock.patch.object(managed.client, "run", side_effect=replies) as run, mock.patch.object(managed.time, "sleep"):
        managed._connect(gateway)
    assert run.call_args_list[0].args[1:] == (
        "gateway", "add", "https://127.0.0.1:4242", "--local", "--name", managed.GATEWAY_NAME,
    )  # fmt: skip


def test_connect_reports_a_gateway_that_exits(tmp_path):
    (tmp_path / "gateway.log").write_text("starting\nError: failed to query Docker daemon version\n")
    process = mock.Mock(poll=mock.Mock(return_value=1), returncode=1)
    gateway = managed.ManagedGateway(tmp_path, 4242, "ns", tmp_path / "openshell", process)
    with mock.patch.object(managed.client, "run", return_value=_done()):
        with pytest.raises(managed.ManagedGatewayError, match="exited with code 1:\nstarting\nError: failed to query"):
            managed._connect(gateway)


def test_connect_reports_a_failed_registration(tmp_path):
    gateway = managed.ManagedGateway(tmp_path, 4242, "ns", tmp_path / "openshell", mock.Mock())
    with mock.patch.object(managed.client, "run", return_value=_done(returncode=1, stderr="bad certs")):
        with pytest.raises(managed.ManagedGatewayError, match="gateway add` failed: bad certs"):
            managed._connect(gateway)


def test_stop_ends_the_gateway_removes_its_namespace_and_keeps_the_log(tmp_path, monkeypatch):
    root = tmp_path / "state"
    root.mkdir()
    (root / "gateway.log").write_text("gateway log\n")
    process = subprocess.Popen(["sleep", "60"], start_new_session=True)
    removed = []
    monkeypatch.setattr(
        managed,
        "remove_namespace_resources",
        lambda accept: removed.append([ns for ns in ("ns-mine", "ns-other") if accept(ns)]),
    )
    gateway = managed.ManagedGateway(root, 4242, "ns-mine", root / "openshell", process)
    gateway.keep_log(tmp_path / "openshell-gateway.log")
    gateway.stop()
    gateway.stop()
    assert process.poll() is not None
    assert removed == [["ns-mine"]]
    assert (tmp_path / "openshell-gateway.log").read_text() == "gateway log\n"
    assert not root.exists()


def test_gateway_config_selects_docker_and_its_own_namespace():
    toml = managed._gateway_toml("tasktrace-capture-1000-42")
    assert 'compute_driver = "docker"' in toml and 'sandbox_label = "tasktrace-capture-1000-42"' in toml
    assert toml.startswith("[openshell]\nversion = 2\n")


def test_pinned_release_matches_the_tasktrace_replay_tool():
    if not RUST_MANAGED.is_file():
        pytest.skip(f"{RUST_MANAGED} is not in this checkout")
    rust = RUST_MANAGED.read_text()
    assert re.search(r'MANAGED_OPENSHELL_VERSION: &str = "([^"]+)"', rust).group(1) == managed.MANAGED_OPENSHELL_VERSION
    assert re.search(r'CACHE_DIR_ENV: &str = "([^"]+)"', rust).group(1) == managed.CACHE_DIR_ENV
    rust_assets = set(re.findall(r'"([\w.-]+\.tar\.gz)",\s*"([0-9a-f]{64})"', rust))
    assert rust_assets == {asset for assets in managed._ASSETS.values() for asset in assets.values()}
