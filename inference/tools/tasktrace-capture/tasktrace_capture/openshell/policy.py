# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenShell sandbox policy for one trial, translated from Harbor's network policy."""

from __future__ import annotations

import ipaddress
from collections.abc import Mapping, Sequence

import yaml
from harbor.models.task.config import NetworkMode
from harbor.models.task.config import NetworkPolicy as HarborNetworkPolicy

from tasktrace_capture.openshell.images import HARBOR_DIRS, SANDBOX_HOME, SANDBOX_UID
from tasktrace_capture.runtimes._shared import (
    AGENT_SETUP_HOSTS,
    PACKAGE_MIRROR_HOSTS,
    agent_matches,
    configured_inference_urls,
    needs_setup_network,
    parse_inference_url,
)

BASE_WRITABLE_PATHS: tuple[str, ...] = (
    "/tmp",
    "/var/tmp",
    "/dev/null",
    "/dev/shm",
    "/dev/pts",
    "/dev/ptmx",
    "/dev/tty",
)

ALLOWLIST_PORTS: tuple[int, ...] = (443, 80)

DEFAULT_INFERENCE_ENDPOINTS: Mapping[str, tuple[tuple[str, int], ...]] = {
    "claude-code": (("api.anthropic.com", 443),),
    "codex": (("api.openai.com", 443),),
}

DEFAULT_SETUP_HOSTS: tuple[tuple[str, int], ...] = (
    *((host, 443) for host in AGENT_SETUP_HOSTS),
    *((host, 80) for host in PACKAGE_MIRROR_HOSTS),
)

DEFAULT_PUBLIC_HOSTS: tuple[tuple[str, int], ...] = (
    *(
        (host, 443)
        for host in (
            "**.githubusercontent.com",
            "**.pythonhosted.org",
            "api.github.com",
            "codeload.github.com",
            "huggingface.co",
            "**.huggingface.co",
            "**.hf.co",
            "download.pytorch.org",
            "download-r2.pytorch.org",
            "data.rcsb.org",
            "www.rcsb.org",
            "files.rcsb.org",
            "storage.googleapis.com",
        )
    ),
    *DEFAULT_SETUP_HOSTS,
)

_RULE_INFERENCE = "tasktrace_inference"
_RULE_TASK = "tasktrace_task_egress"
_RULE_SETUP = "tasktrace_agent_setup"
_ANY_BINARY_PATH = "/**"


def _reject_local(host: str, *, source: str) -> None:
    """Raise ``ValueError`` for hosts OpenShell never authorizes."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        local = host == "localhost" or host.endswith(".localhost")
    else:
        local = address.is_loopback or address.is_link_local or address.is_unspecified
    if local:
        raise ValueError(f"{source}: OpenShell never authorizes loopback or link-local host {host!r}")


def _allowlist_host(host: str) -> str:
    """A Harbor allowlist host for OpenShell, where ``*`` matches one label: ``*.x.y`` becomes ``**.x.y``."""
    _reject_local(host, source="allowed_hosts")
    if not host.startswith("*."):
        return host
    if host.count(".") < 2:
        raise ValueError(
            f"allowed_hosts: OpenShell wildcard hosts need at least three DNS labels, "
            f"got {host!r}; list the specific hosts instead"
        )
    return f"*{host}"


def _covers(pattern: str, host: str) -> bool:
    """Whether ``pattern`` matches every name ``host`` can; ``**.x.y`` does not cover the apex ``x.y``."""
    if pattern == host:
        return True
    return pattern.startswith("**.") and host.removeprefix("**.").endswith(pattern[2:])


def inference_endpoints_from_env(environ: Mapping[str, str]) -> list[tuple[str, int]]:
    """Return ``(host, port)`` for each configured inference URL; raise ``ValueError`` for unusable ones."""
    endpoints = []
    for name, url in configured_inference_urls(environ):
        host, port = parse_inference_url(name, url)
        _reject_local(host, source=name)
        endpoints.append((host, port))
    return list(dict.fromkeys(endpoints))


def build_policy(
    *,
    workdir: str,
    network_policy: HarborNetworkPolicy,
    agent: str | None,
    inference_endpoints: Sequence[tuple[str, int]],
) -> str:
    """Return the OpenShell policy YAML for one trial sandbox."""
    if not inference_endpoints:
        inference_endpoints = next(
            (hosts for name, hosts in DEFAULT_INFERENCE_ENDPOINTS.items() if agent_matches(agent, name)), ()
        )
    mode = network_policy.network_mode
    if mode == NetworkMode.PUBLIC:
        task: Sequence[tuple[str, int]] = DEFAULT_PUBLIC_HOSTS
    elif mode == NetworkMode.ALLOWLIST:
        task = [(_allowlist_host(host), port) for host in network_policy.allowed_hosts for port in ALLOWLIST_PORTS]
    else:
        task = []
    setup = DEFAULT_SETUP_HOSTS if needs_setup_network(agent) else ()

    allowed: list[tuple[str, int]] = []
    rules: dict[str, list[dict[str, object]]] = {}
    for rule, endpoints in ((_RULE_INFERENCE, inference_endpoints), (_RULE_TASK, task), (_RULE_SETUP, setup)):
        for host, port in endpoints:
            if any(port == allowed_port and _covers(allowed_host, host) for allowed_host, allowed_port in allowed):
                continue
            allowed.append((host, port))
            rules.setdefault(rule, []).append({"host": host, "port": port, "tls": "skip"})

    document: dict[str, object] = {
        "version": 1,
        "filesystem_policy": {
            "include_workdir": True,
            "read_only": ["/"],
            "read_write": list(dict.fromkeys((*BASE_WRITABLE_PATHS, SANDBOX_HOME, workdir, *HARBOR_DIRS))),
        },
        "landlock": {"compatibility": "best_effort"},
        "process": {"run_as_user": str(SANDBOX_UID), "run_as_group": str(SANDBOX_UID)},
    }
    if rules:
        document["network_policies"] = {
            name: {"endpoints": endpoints, "binaries": [{"path": _ANY_BINARY_PATH}]}
            for name, endpoints in rules.items()
        }
    return "# OpenShell sandbox policy generated by tasktrace-capture.\n" + yaml.safe_dump(document, sort_keys=False)
