# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import yaml
from harbor.models.task.config import NetworkMode, NetworkPolicy
from tasktrace_capture.openshell.images import HARBOR_DIRS, SANDBOX_HOME
from tasktrace_capture.openshell.policy import (
    DEFAULT_PUBLIC_HOSTS,
    DEFAULT_SETUP_HOSTS,
    _covers,
    build_policy,
    inference_endpoints_from_env,
)

INFERENCE = [("inference.example.test", 443)]
PUBLIC = NetworkPolicy(network_mode=NetworkMode.PUBLIC)
NO_NETWORK = NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)


def _allowlist(*hosts: str) -> NetworkPolicy:
    return NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=list(hosts))


def _kwargs(**overrides) -> dict:
    kwargs = {
        "workdir": "/app",
        "network_policy": PUBLIC,
        "agent": "claude-code",
        "inference_endpoints": INFERENCE,
    }
    kwargs.update(overrides)
    return kwargs


def _policy(**overrides) -> dict:
    text = build_policy(**_kwargs(**overrides))
    assert "&id" not in text and "*id" not in text
    return yaml.safe_load(text)


def _endpoints(document: dict) -> list[dict]:
    return [endpoint for rule in document.get("network_policies", {}).values() for endpoint in rule["endpoints"]]


def _targets(document: dict) -> set[tuple[str, int]]:
    return {(endpoint["host"], endpoint["port"]) for endpoint in _endpoints(document)}


def _assert_valid_shape(document: dict) -> None:
    assert set(document) <= {"version", "filesystem_policy", "landlock", "process", "network_policies"}
    assert document["version"] == 1
    filesystem = document["filesystem_policy"]
    assert filesystem["include_workdir"] is True
    assert filesystem["read_only"] == ["/"]
    read_write = filesystem["read_write"]
    assert "/" not in read_write and len(read_write) == len(set(read_write))
    assert document["landlock"] == {"compatibility": "best_effort"}
    assert document["process"] == {"run_as_user": "1000", "run_as_group": "1000"}
    for rule in document.get("network_policies", {}).values():
        assert rule["endpoints"] and rule["binaries"] == [{"path": "/**"}]
        for endpoint in rule["endpoints"]:
            assert endpoint["tls"] == "skip"
            assert isinstance(endpoint["port"], int)
            if "*" in endpoint["host"]:
                assert endpoint["host"].startswith("**.") and len(endpoint["host"].split(".")) >= 3
    endpoints = _endpoints(document)
    assert len(_targets(document)) == len(endpoints), "duplicate host+port endpoints"


def test_inference_endpoints_collect_every_variable_once():
    environ = {
        "AGENT_API_BASE": "https://Inference.Example.test/v1",
        "INFERENCE_BASE_URL": "https://inference.example.test/v1/",
        "OPENAI_BASE_URL": "http://10.1.2.3:8000/v1",
    }
    assert inference_endpoints_from_env(environ) == [("inference.example.test", 443), ("10.1.2.3", 8000)]
    assert inference_endpoints_from_env({}) == []


@pytest.mark.parametrize(
    "value",
    ["http://localhost:8000/v1", "http://127.0.0.1:8000/v1", "http://[::1]:8000/v1", "http://169.254.169.254/x"],
)
def test_inference_endpoints_reject_hosts_openshell_never_authorizes(value):
    with pytest.raises(ValueError, match="ANTHROPIC_BASE_URL: OpenShell never authorizes loopback or link-local"):
        inference_endpoints_from_env({"ANTHROPIC_BASE_URL": value})


@pytest.mark.parametrize("network_policy", [PUBLIC, NO_NETWORK, _allowlist("example.com")])
def test_policy_shape_is_valid_for_every_mode(network_policy):
    document = _policy(network_policy=network_policy)
    _assert_valid_shape(document)
    read_write = document["filesystem_policy"]["read_write"]
    for path in ("/dev/pts", "/dev/ptmx", "/dev/null", "/tmp", "/app", SANDBOX_HOME, *HARBOR_DIRS):
        assert path in read_write
    for harbor_dir in ("/logs/agent", "/logs/verifier", "/logs/artifacts", "/tests", "/solution", "/installed-agent"):
        assert harbor_dir in read_write


def test_writable_paths_are_deduplicated():
    read_write = _policy(workdir=SANDBOX_HOME)["filesystem_policy"]["read_write"]
    assert read_write.count(SANDBOX_HOME) == 1


def test_public_mode_uses_default_public_hosts_and_skips_tls_everywhere():
    document = _policy(network_policy=PUBLIC)
    _assert_valid_shape(document)
    rules = document["network_policies"]
    assert rules["tasktrace_inference"]["endpoints"] == [{"host": "inference.example.test", "port": 443, "tls": "skip"}]
    targets = _targets(document)
    for host, port in DEFAULT_PUBLIC_HOSTS:
        assert any(port == allowed_port and _covers(allowed, host) for allowed, allowed_port in targets), host


def test_allowlist_mode_maps_harbor_hosts_and_wildcards():
    document = _policy(network_policy=_allowlist("example.com", "*.example.org"), agent=None)
    _assert_valid_shape(document)
    assert _targets(document) == {
        ("example.com", 443),
        ("example.com", 80),
        ("**.example.org", 443),
        ("**.example.org", 80),
        ("inference.example.test", 443),
    }


def test_allowlist_mode_adds_setup_hosts_for_installer_agents():
    for agent in ("claude-code", "terminus-2", "mini-swe-agent", "codex"):
        document = _policy(network_policy=_allowlist("example.com"), agent=agent)
        setup = document["network_policies"]["tasktrace_agent_setup"]["endpoints"]
        assert {(e["host"], e["port"]) for e in setup} == set(DEFAULT_SETUP_HOSTS)
    for agent in (None, "", "oracle", "claude-codex", "openhands"):
        document = _policy(network_policy=_allowlist("example.com"), agent=agent)
        assert "tasktrace_agent_setup" not in document["network_policies"]


def test_no_network_without_inference_has_no_rules():
    document = _policy(network_policy=NO_NETWORK, agent=None, inference_endpoints=[])
    _assert_valid_shape(document)
    assert "network_policies" not in document


def test_no_network_still_allows_inference():
    document = _policy(network_policy=NO_NETWORK, agent="oracle")
    assert list(document["network_policies"]) == ["tasktrace_inference"]
    assert _targets(document) == {("inference.example.test", 443)}


@pytest.mark.parametrize(
    "agent,expected",
    [
        ("claude-code", {("api.anthropic.com", 443)}),
        ("codex", {("api.openai.com", 443)}),
        ("oracle", set()),
    ],
)
def test_agent_default_inference_endpoint_when_none_configured(agent, expected):
    def inference(**overrides) -> set[tuple[str, int]]:
        rules = _policy(network_policy=NO_NETWORK, agent=agent, **overrides).get("network_policies", {})
        return {(e["host"], e["port"]) for e in rules.get("tasktrace_inference", {}).get("endpoints", [])}

    assert inference(inference_endpoints=[]) == expected
    assert inference() == set(INFERENCE)


def test_inference_endpoint_wins_over_duplicate_task_host():
    document = _policy(network_policy=_allowlist("inference.example.test"), agent=None)
    _assert_valid_shape(document)
    rules = document["network_policies"]
    assert rules["tasktrace_inference"]["endpoints"] == [{"host": "inference.example.test", "port": 443, "tls": "skip"}]
    assert rules["tasktrace_task_egress"]["endpoints"] == [
        {"host": "inference.example.test", "port": 80, "tls": "skip"}
    ]


def test_hosts_a_wildcard_already_covers_are_not_repeated():
    document = _policy(
        network_policy=_allowlist("*.example.test", "deep.api.example.test", "example.test"),
        agent=None,
        inference_endpoints=[("api.example.test", 443)],
    )
    _assert_valid_shape(document)
    targets = _targets(document)
    assert ("api.example.test", 443) in targets
    assert ("deep.api.example.test", 443) not in targets
    assert ("example.test", 443) in targets


@pytest.mark.parametrize("bad_host", ["*.com", "*.localhost", "localhost", "127.0.0.1"])
def test_allowlist_hosts_openshell_cannot_express_are_rejected(bad_host):
    with pytest.raises(ValueError, match="allowed_hosts"):
        build_policy(**_kwargs(network_policy=_allowlist(bad_host)))


def test_default_host_tables_are_valid():
    for host, port in (*DEFAULT_PUBLIC_HOSTS, *DEFAULT_SETUP_HOSTS):
        assert port in (80, 443)
        if "*" in host:
            assert host.startswith("**.") and len(host.split(".")) >= 3
    assert len(set(DEFAULT_PUBLIC_HOSTS)) == len(DEFAULT_PUBLIC_HOSTS)
    assert len(set(DEFAULT_SETUP_HOSTS)) == len(DEFAULT_SETUP_HOSTS)


def test_policy_is_deterministic():
    assert build_policy(**_kwargs()) == build_policy(**_kwargs())
