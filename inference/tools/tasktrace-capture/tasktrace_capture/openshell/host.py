# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host requirements of the OpenShell Docker compute driver, as preflight checks."""

from __future__ import annotations

import platform
import re
import shutil
from pathlib import Path

from tasktrace_capture.openshell.client import run

MIN_KERNEL = (6, 2)
MIN_DOCKER_MAJOR = 28
_LSM_PATH = Path("/sys/kernel/security/lsm")


def _leading_version(text: str) -> tuple[int, ...] | None:
    match = re.match(r"\s*v?(\d+)\.(\d+)", text)
    return (int(match.group(1)), int(match.group(2))) if match else None


def kernel_check(release: str | None = None) -> tuple[str, bool, str]:
    release = platform.release() if release is None else release
    version = _leading_version(release)
    return (
        f"Linux kernel 6.2 or newer ({release})",
        platform.system() == "Linux" and version is not None and version >= MIN_KERNEL,
        "The OpenShell Docker driver needs Linux 6.2 or newer with Landlock; use a newer host",
    )


def landlock_check(lsm_path: Path = _LSM_PATH) -> tuple[str, bool, str] | None:
    """None when the active LSM list is unreadable, for example without securityfs."""
    try:
        modules = lsm_path.read_text().strip().split(",")
    except OSError:
        return None
    return (
        "Landlock enabled",
        "landlock" in modules,
        "Enable the Landlock LSM (add landlock to the kernel's lsm= boot parameter)",
    )


def docker_check() -> tuple[str, bool, str]:
    label = f"Docker Engine {MIN_DOCKER_MAJOR} or newer, usable without sudo"
    docker = shutil.which("docker")
    if docker is None:
        return label, False, "Install Docker Engine 28 or newer"
    result = run(docker, "version", "--format", "{{.Server.Version}}", timeout=20)
    if result is None or result.returncode != 0 or not result.stdout.strip():
        detail = " ".join(((result.stderr or "") if result else "").split())[:200]
        return (
            label,
            False,
            "Start Docker and make it usable without sudo: add your user to the docker group, then log in again"
            + (f"\n      Docker said: {detail}" if detail else ""),
        )
    server = result.stdout.strip()
    version = _leading_version(server)
    return (
        f"Docker Engine {MIN_DOCKER_MAJOR} or newer ({server})",
        version is not None and version[0] >= MIN_DOCKER_MAJOR,
        "Upgrade Docker Engine to 28 or newer",
    )


def host_checks() -> list[tuple[str, bool, str]]:
    """Kernel, Landlock, and Docker checks for the OpenShell Docker compute driver."""
    checks = [kernel_check()]
    if (landlock := landlock_check()) is not None:
        checks.append(landlock)
    checks.append(docker_check())
    return checks
