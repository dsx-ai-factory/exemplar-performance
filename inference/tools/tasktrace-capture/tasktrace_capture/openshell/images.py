# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Derived Docker images that OpenShell's Docker compute driver can run as a non-root user."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import hashlib
import json
import logging
import os
import posixpath
import re
import shlex
import shutil
import tempfile
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from harbor.models.trial.paths import EnvironmentPaths

from tasktrace_capture.openshell.client import output_tail
from tasktrace_capture.runtimes._shared import agent_matches, sha256_file

_LOGGER = logging.getLogger(__name__)

TEMPLATE_VERSION = "2"
IMAGE_REPOSITORY_PREFIX = "tasktrace-capture-openshell"
IMAGE_ROLE_LABEL = "tasktrace-capture.openshell.image"
SANDBOX_UID = 1000
SANDBOX_HOME = "/sandbox"
VERIFIER_HOME = f"{SANDBOX_HOME}/verifier-home"
DEFAULT_WORKDIR = "/workspace"
IMAGE_BASHRC_COPY = "/etc/tasktrace-capture/image.bashrc"
CLAUDE_CODE_PATH = f"{SANDBOX_HOME}/.local/bin/claude"

VERIFIER_PACKAGES: Mapping[str, tuple[str, ...]] = dict.fromkeys(("apt-get", "apk", "dnf", "yum"), ("curl",))
AGENT_PACKAGES: Mapping[str, Mapping[str, tuple[str, ...]]] = {
    "claude-code": {
        "apt-get": ("curl", "procps"),
        "apk": ("curl", "bash", "nodejs", "npm", "procps"),
        "dnf": ("curl", "procps-ng"),
        "yum": ("curl", "procps-ng"),
    },
    "mini-swe-agent": {
        "apt-get": ("curl", "build-essential", "git"),
        "apk": ("curl", "bash", "build-base", "git", "python3", "py3-pip"),
        "dnf": ("curl", "git", "gcc", "make"),
        "yum": ("curl", "git", "gcc", "make"),
    },
    "terminus": dict.fromkeys(("apt-get", "apk", "dnf", "yum"), ("tmux", "asciinema")),
}

_INSTALLED_AGENT_DIR = "/installed-agent"

_MAX_TASK_COMPONENT = 96
_SAFE_PATH = re.compile(r"/[A-Za-z0-9._@+,:/-]*")
_CLAUDE_CODE_CONTEXT_NAME = "claude"
_BUILD_LOCKS: dict[str, asyncio.Lock] = {}
_INSPECT_FORMAT = '{"id":{{json .Id}},"config":{{json .Config}}}'


def _harbor_dirs() -> tuple[str, ...]:
    """Every directory Harbor expects to create or write as root, parents first."""
    paths = EnvironmentPaths()
    dirs = {str(getattr(paths, field.name)) for field in dataclasses.fields(paths) if field.name.endswith("_dir")}
    dirs.add(_INSTALLED_AGENT_DIR)
    return tuple(sorted(dirs))


HARBOR_DIRS = _harbor_dirs()


@dataclass(frozen=True)
class PreparedImage:
    """A local image the sandbox user can run, plus what the adapter needs from its base."""

    tag: str
    workdir: str
    env: dict[str, str]
    claude_code: str | None = None


class ImagePreparationError(RuntimeError):
    """A docker command needed to prepare an OpenShell image failed."""


class _PackageManager(NamedTuple):
    binary: str
    setup: str | None
    refresh: str | None
    install: str


_PACKAGE_MANAGERS = (
    _PackageManager("apt-get", "export DEBIAN_FRONTEND=noninteractive", "apt-get update", "apt-get install -y"),
    _PackageManager("apk", None, None, "apk add --no-cache"),
    _PackageManager("dnf", None, None, "dnf install -y"),
    _PackageManager("yum", None, None, "yum install -y"),
)
_MANAGER_NAMES = tuple(manager.binary for manager in _PACKAGE_MANAGERS)

_PKG_WORD = r"-{0,2}[A-Za-z0-9][A-Za-z0-9.+_:=~-]*"
_PKG_WORDS = rf"{_PKG_WORD}(?:[ \t]+{_PKG_WORD})*"
_NONINTERACTIVE = r"(?:DEBIAN_FRONTEND=noninteractive[ \t]+)?"
_PKG_INSTALLS = {
    "apk": rf"apk[ \t]+add[ \t]+{_PKG_WORDS}",
    "apt-get": (
        rf"(?:{_NONINTERACTIVE}apt-get[ \t]+update(?:[ \t]+{_PKG_WORD})*[ \t]*&&[ \t]*)?"
        rf"{_NONINTERACTIVE}apt-get[ \t]+install[ \t]+{_PKG_WORDS}"
    ),
    "yum": rf"yum[ \t]+install[ \t]+{_PKG_WORDS}",
    "dnf": rf"dnf[ \t]+install[ \t]+{_PKG_WORDS}",
}
_DEV_NULL = r"(?:&>[ \t]*/dev/null|>[ \t]*/dev/null[ \t]+2>&1)"
_PKG_BRANCH = (
    "(?:"
    + "|".join(
        rf"command[ \t]+-v[ \t]+{re.escape(manager)}[ \t]*{_DEV_NULL}[ \t]*;\s*then\s+{install}[ \t]*;"
        for manager, install in _PKG_INSTALLS.items()
    )
    + ")"
)
_PKG_FALLBACK = r'echo[ \t]+"[^"$`\\]*"[ \t]*>&2[ \t]*;'
_HARBOR_ROOT_PACKAGE_STEP = re.compile(
    r"(?:set[ \t]+-[A-Za-z]+(?:[ \t]+pipefail)?[ \t]*;\s*)*"
    rf"if[ \t]+{_PKG_BRANCH}(?:\s*elif[ \t]+{_PKG_BRANCH})*(?:\s*else\s+{_PKG_FALLBACK})?\s*fi[ \t]*;?"
)


def sanitize_task_name(task_name: str) -> str:
    """Reduce a task name to one valid Docker repository path component."""
    name = re.sub(r"[^a-z0-9]+", "-", task_name.lower()).strip("-")
    return name[:_MAX_TASK_COMPONENT].rstrip("-") or "task"


def is_harbor_root_package_step(command: str) -> bool:
    """True if ``command`` is a Harbor installed agent's root-only system-package step."""
    return _HARBOR_ROOT_PACKAGE_STEP.fullmatch(command.strip()) is not None


def _workdir(path: str | None, source: str) -> str | None:
    """``path`` validated and normalized; None when unset or "/" (Docker's default WORKDIR)."""
    if not path:
        return None
    normalized = posixpath.normpath(path)
    if normalized.startswith("//"):
        normalized = "/" + normalized.lstrip("/")
    if not _SAFE_PATH.fullmatch(normalized):
        raise ValueError(
            f"{source} {path!r} must be an absolute path made of letters, digits, " "and . _ @ + , : / - characters"
        )
    return None if normalized == "/" else normalized


def packages_for_agent(agent: str | None, *, logger: logging.Logger | None = None) -> dict[str, tuple[str, ...]]:
    """Verifier plus ``agent`` packages for each package manager, in install order."""
    agent_packages: Mapping[str, tuple[str, ...]] = {}
    if agent:
        key = next((name for name in AGENT_PACKAGES if agent_matches(agent, name)), None)
        if key is None:
            (logger or _LOGGER).debug(
                "No Harbor root packages are known for agent %r; the OpenShell image "
                "gets the verifier packages only",
                agent,
            )
        else:
            agent_packages = AGENT_PACKAGES[key]
    return {
        manager: tuple(dict.fromkeys((*VERIFIER_PACKAGES.get(manager, ()), *agent_packages.get(manager, ()))))
        for manager in _MANAGER_NAMES
    }


def _install_branch(manager: _PackageManager, packages: Sequence[str]) -> list[str]:
    if not packages:
        return ["true"]
    names = " ".join(shlex.quote(n) for n in dict.fromkeys(packages))
    transaction = f"{manager.install} {names}"
    if manager.refresh:
        transaction = f"{manager.refresh} && {transaction}"
    install = (
        f"{transaction} || for p in {names}; do "
        f'{manager.install} "$p" || echo "tasktrace-capture: could not install $p" >&2; done'
    )
    return [manager.setup, install] if manager.setup else [install]


def _package_script(packages: Mapping[str, Sequence[str]]) -> list[str]:
    unknown = sorted(set(packages) - set(_MANAGER_NAMES))
    if unknown:
        raise ValueError(f"Unsupported package managers for the OpenShell image: {unknown}")
    lines: list[str] = []
    for index, manager in enumerate(_PACKAGE_MANAGERS):
        keyword = "if" if index == 0 else "elif"
        lines.append(f"{keyword} command -v {manager.binary} >/dev/null 2>&1; then")
        lines.extend(f"    {step};" for step in _install_branch(manager, packages.get(manager.binary, ())))
    lines += [
        "else",
        '    echo "tasktrace-capture: no supported package manager; skipping package install" >&2;',
        "fi;",
        "true",
    ]
    return lines


def render_dockerfile(
    *,
    workdir: str,
    packages: Mapping[str, Sequence[str]],
    claude_code: bool = False,
) -> str:
    """Return the derived-image Dockerfile; the base image comes from ``--build-arg BASE_IMAGE``."""
    extra_dirs = (posixpath.dirname(CLAUDE_CODE_PATH),) if claude_code else ()
    owned = " ".join(
        shlex.quote(d) for d in dict.fromkeys((*HARBOR_DIRS, SANDBOX_HOME, VERIFIER_HOME, workdir, *extra_dirs))
    )
    owner = f"{SANDBOX_UID}:{SANDBOX_UID}"
    home = shlex.quote(SANDBOX_HOME)
    bashrc = shlex.quote(IMAGE_BASHRC_COPY)
    bashrc_dir = shlex.quote(posixpath.dirname(IMAGE_BASHRC_COPY))
    copy_claude_code = [f"COPY --chown={owner} {_CLAUDE_CODE_CONTEXT_NAME} {CLAUDE_CODE_PATH}"] if claude_code else []
    return "\n".join(
        [
            f"# tasktrace-capture OpenShell derived image, template v{TEMPLATE_VERSION}",
            "ARG BASE_IMAGE",
            "FROM ${BASE_IMAGE}",
            "USER root",
            "RUN " + " \\\n    ".join(_package_script(packages)),
            f"RUN mkdir -p {owned} \\\n" f"    && chown -R -h {owner} {owned} \\\n" f"    && chmod 0755 {home}",
            f"RUN mkdir -p {bashrc_dir} \\\n"
            f"    && if [ -f /root/.bashrc ]; then cp /root/.bashrc {bashrc}; \\\n"
            f"       else echo '# The base image has no /root/.bashrc.' > {bashrc}; fi \\\n"
            f"    && chmod 0644 {bashrc}",
            *copy_claude_code,
            f"WORKDIR {workdir}",
            "",
        ]
    )


def derived_image_tag(
    *,
    task_name: str,
    base_image_id: str,
    dockerfile: str,
    claude_code_sha256: str | None = None,
) -> str:
    """Deterministic local tag; the Dockerfile already encodes the template version, workdir, and packages."""
    key = json.dumps(
        {"base_image_id": base_image_id, "dockerfile": dockerfile, "claude_code_sha256": claude_code_sha256},
        sort_keys=True,
    )
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    return f"{IMAGE_REPOSITORY_PREFIX}/{sanitize_task_name(task_name)}:{digest}"


async def _docker(*args: str, check: bool = True) -> tuple[int, bytes, bytes]:
    try:
        proc = await asyncio.create_subprocess_exec(
            "docker",
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise ImagePreparationError(
            "The docker CLI was not found on PATH; the OpenShell runtime builds its "
            "sandbox images with the gateway host's Docker daemon"
        ) from exc
    try:
        stdout, stderr = await proc.communicate()
    except asyncio.CancelledError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()
        raise
    returncode = proc.returncode or 0
    if check and returncode != 0:
        raise ImagePreparationError(
            f"`docker {shlex.join(args)}` failed with exit code {returncode}:\n{output_tail(stderr or stdout)}"
        )
    return returncode, stdout, stderr


async def _inspect(reference: str) -> dict | None:
    """The local image's ID and Config, or None when the image is not present."""
    returncode, stdout, _ = await _docker("image", "inspect", "-f", _INSPECT_FORMAT, reference, check=False)
    if returncode != 0:
        return None
    try:
        inspected = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise ImagePreparationError(f"Could not parse `docker image inspect` output for {reference}: {exc}") from exc
    if not isinstance(inspected, dict) or not inspected.get("id"):
        raise ImagePreparationError(f"`docker image inspect` returned no image ID for {reference}")
    return inspected


async def _build_once(tag: str, build: Callable[[], Awaitable[object]], log: logging.Logger) -> None:
    """Run ``build`` to create image ``tag`` unless it exists; concurrent callers share one build."""
    if await _inspect(tag) is not None:
        log.debug("Reusing OpenShell image %s", tag)
        return
    async with _BUILD_LOCKS.setdefault(tag, asyncio.Lock()):
        if await _inspect(tag) is None:
            log.info("Building OpenShell image %s", tag)
            await build()


def _context_digest(directory: Path) -> str:
    """Digest of a build context's paths, modes, symlink targets, and file contents."""
    digest = hashlib.sha256()
    for root, dirs, files in os.walk(directory):
        dirs.sort()
        for name in sorted([*dirs, *files]):
            path = Path(root, name)
            relative = path.relative_to(directory).as_posix().encode()
            if path.is_symlink():
                digest.update(b"L\0" + relative + b"\0" + os.readlink(path).encode() + b"\0")
            elif path.is_file():
                info = path.stat()
                header = f"{info.st_mode & 0o777:o}:{info.st_size}".encode()
                digest.update(b"F\0" + relative + b"\0" + header + b"\0")
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1 << 20), b""):
                        digest.update(chunk)
            elif path.is_dir():
                digest.update(b"D\0" + relative + b"\0")
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    resolved = path.resolve()
    info = resolved.stat()
    return _sha256_of(str(resolved), info.st_size, info.st_mtime_ns)


@functools.lru_cache(maxsize=8)
def _sha256_of(path: str, size: int, mtime_ns: int) -> str:
    """sha256 of ``path``, cached while its size and mtime are unchanged."""
    return sha256_file(Path(path))


async def _build_base_from_dockerfile(environment_dir: Path | None, repository: str, log: logging.Logger) -> str:
    """Build the task's own Dockerfile for the daemon's (host) architecture."""
    if environment_dir is None:
        raise ValueError("build_from_dockerfile requires the task's environment_dir")
    context = Path(environment_dir)
    dockerfile = context / "Dockerfile"
    if not dockerfile.is_file():
        raise ValueError(f"build_from_dockerfile needs {dockerfile}, which does not exist")
    digest = await asyncio.to_thread(_context_digest, context)
    tag = f"{repository}:base-{digest[:16]}"
    await _build_once(
        tag,
        lambda: _docker("build", "-q", "-t", tag, "--label", f"{IMAGE_ROLE_LABEL}=base", str(context)),
        log,
    )
    return tag


async def _build_derived(tag: str, base_reference: str, dockerfile: str, claude_code: Path | None) -> None:
    """Build ``tag``; ``claude_code`` is the host binary to include, if any."""
    with tempfile.TemporaryDirectory(prefix="tasktrace-openshell-build-") as context:
        Path(context, "Dockerfile").write_text(dockerfile, encoding="utf-8")
        if claude_code is not None:
            staged = Path(context, _CLAUDE_CODE_CONTEXT_NAME)
            await asyncio.to_thread(shutil.copyfile, claude_code, staged)
            staged.chmod(0o755)
        await _docker(
            "build",
            "-q",
            "-t",
            tag,
            "--label",
            f"{IMAGE_ROLE_LABEL}=derived",
            "--build-arg",
            f"BASE_IMAGE={base_reference}",
            context,
        )


async def prepare_image(
    *,
    base_image: str,
    task_name: str,
    environment_dir: Path | None = None,
    build_from_dockerfile: bool = False,
    workdir: str | None = None,
    agent: str | None = None,
    claude_code_binary: Path | None = None,
    logger: logging.Logger | None = None,
) -> PreparedImage:
    """Return a local image OpenShell's Docker driver can run as :data:`SANDBOX_UID`."""
    log = logger or _LOGGER
    claude_code = Path(claude_code_binary) if claude_code_binary is not None else None
    if claude_code is not None and not claude_code.is_file():
        raise ValueError(f"claude_code_binary {claude_code} is not a file")
    packages = packages_for_agent(agent, logger=log)
    override = _workdir(workdir, "Task workdir")
    if workdir and override is None:
        raise ValueError("Task workdir '/' cannot be owned by the OpenShell sandbox user")
    repository = f"{IMAGE_REPOSITORY_PREFIX}/{sanitize_task_name(task_name)}"

    if build_from_dockerfile:
        base_reference = await _build_base_from_dockerfile(environment_dir, repository, log)
        inspected = await _inspect(base_reference)
    else:
        if not base_image:
            raise ValueError("prepare_image needs base_image unless build_from_dockerfile is set")
        base_reference = base_image
        inspected = await _inspect(base_reference)
        if inspected is None:
            log.info("Pulling %s for the OpenShell runtime", base_reference)
            await _docker("pull", base_reference)
            inspected = await _inspect(base_reference)
    if inspected is None:
        raise ImagePreparationError(f"Image {base_reference} is missing right after it was built or pulled")
    config = inspected.get("config") or {}
    effective_workdir = (
        override or _workdir(config.get("WorkingDir"), f"WORKDIR of image {base_reference}") or DEFAULT_WORKDIR
    )

    dockerfile = render_dockerfile(workdir=effective_workdir, packages=packages, claude_code=claude_code is not None)
    tag = derived_image_tag(
        task_name=task_name,
        base_image_id=inspected["id"],
        dockerfile=dockerfile,
        claude_code_sha256=(await asyncio.to_thread(_file_sha256, claude_code) if claude_code is not None else None),
    )
    await _build_once(tag, lambda: _build_derived(tag, base_reference, dockerfile, claude_code), log)

    env = {key: value for key, _, value in (item.partition("=") for item in config.get("Env") or () if "=" in item)}
    return PreparedImage(
        tag=tag,
        workdir=effective_workdir,
        env=env,
        claude_code=CLAUDE_CODE_PATH if claude_code is not None else None,
    )
