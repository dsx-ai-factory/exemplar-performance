# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest


@pytest.fixture(autouse=True)
def _no_real_openshell_cli(monkeypatch):
    """Keep unit tests off any real OpenShell gateway or release."""
    monkeypatch.setenv("TASKTRACE_CAPTURE_OPENSHELL_BIN", "/nonexistent/tasktrace-capture-tests/openshell")
    from tasktrace_capture.openshell import managed

    monkeypatch.setattr(managed, "_RELEASE_URL", "file:///nonexistent/tasktrace-capture-tests/{asset}")
    monkeypatch.setenv(managed.CACHE_DIR_ENV, "/nonexistent/tasktrace-capture-tests/openshell-cache")
    yield
    from tasktrace_capture import monitor

    monitor._openshell_counts.clear()
    if managed._active is not None:
        managed._active.stop()
        managed._active = None


@pytest.fixture
def harbor_install_calls(tmp_path):
    """Run a pinned Harbor installed agent's install() and return the ``(user, command)`` it executes."""
    from harbor.agents.installed.claude_code import ClaudeCode
    from harbor.agents.installed.mini_swe_agent import MiniSweAgent
    from harbor.environments.base import ExecResult

    class RecordingEnvironment:
        def __init__(self):
            self.calls: list[tuple[str | int | None, str]] = []

        async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
            self.calls.append((user, command))
            return ExecResult(stdout="ok", stderr=None, return_code=0)

    def install(agent_name: str, **kwargs) -> list[tuple[str | int | None, str]]:
        agent_cls = {"claude-code": ClaudeCode, "mini-swe-agent": MiniSweAgent}[agent_name]
        environment = RecordingEnvironment()
        asyncio.run(agent_cls(logs_dir=tmp_path, **kwargs).install(environment))
        return environment.calls

    return install
