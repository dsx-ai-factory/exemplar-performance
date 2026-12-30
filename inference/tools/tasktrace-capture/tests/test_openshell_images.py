# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import hashlib
import json
import logging
import os
import posixpath
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
from harbor.models.trial.paths import EnvironmentPaths
from tasktrace_capture.openshell import images
from tasktrace_capture.openshell.images import (
    AGENT_PACKAGES,
    CLAUDE_CODE_PATH,
    DEFAULT_WORKDIR,
    HARBOR_DIRS,
    IMAGE_BASHRC_COPY,
    SANDBOX_HOME,
    ImagePreparationError,
    PreparedImage,
    derived_image_tag,
    is_harbor_root_package_step,
    packages_for_agent,
    prepare_image,
    render_dockerfile,
    sanitize_task_name,
)
from tasktrace_capture.runtimes._shared import DEFAULT_CLAUDE_CODE_VERSION

BASE = "registry.example.com/tasks/demo:1"
BASE_ID = "sha256:" + "a" * 64
BASE_CONFIG = {
    "WorkingDir": "/app",
    "Env": ["PATH=/usr/local/bin:/usr/bin:/bin", "OPTS=a=b", "MALFORMED"],
    "User": "app",
}
TAG_RE = re.compile(r"tasktrace-capture-openshell/[a-z0-9]+(?:-[a-z0-9]+)*:[0-9a-f]{16}")
PACKAGES = packages_for_agent(None)
MANAGERS = ("apt-get", "apk", "dnf", "yum")


class _FakeProcess:
    def __init__(self, returncode, stdout=b"", stderr=b"", *, delay=0.0, on_complete=None):
        self.returncode = None
        self._final_returncode = returncode
        self._stdout = stdout
        self._stderr = stderr
        self._delay = delay
        self._on_complete = on_complete
        self.killed = False

    async def communicate(self, input=None):
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._on_complete is not None:
            self._on_complete()
        self.returncode = self._final_returncode
        return self._stdout, self._stderr

    def kill(self):
        self.killed = True

    async def wait(self):
        self.returncode = -9 if self.killed else self._final_returncode
        return self.returncode


class FakeDocker:
    """Stand-in for the docker CLI: a local image store, a registry, and builds."""

    def __init__(self, *, local=None, registry=None, build_delay=0.0, dockerfile_config=None):
        self.images = dict(local or {})
        self.registry = dict(registry or {})
        self.build_delay = build_delay
        self.dockerfile_config = dockerfile_config or {"WorkingDir": "/workspace", "Env": ["A=1"]}
        self.failures: dict[str, tuple[int, bytes]] = {}
        self.calls: list[list[str]] = []
        self.builds: list[dict] = []
        self.processes: list[_FakeProcess] = []

    async def __call__(self, program, *args, **kwargs):
        assert program == "docker"
        assert kwargs["stdin"] == asyncio.subprocess.DEVNULL
        args = list(args)
        self.calls.append(args)
        process = self._handle(args)
        self.processes.append(process)
        return process

    def _handle(self, args):
        if args[0] in self.failures:
            returncode, stderr = self.failures[args[0]]
            return _FakeProcess(returncode, b"", stderr)
        if args[:2] == ["image", "inspect"]:
            assert args[2] == "-f"
            reference = args[4]
            image = self.images.get(reference)
            if image is None:
                return _FakeProcess(1, b"", f"Error: No such image: {reference}\n".encode())
            payload = {"id": image["id"], "config": image["config"]}
            return _FakeProcess(0, json.dumps(payload).encode() + b"\n")
        if args[0] == "pull":
            reference = args[1]
            if reference not in self.registry:
                return _FakeProcess(1, b"", b"Error response from daemon: manifest unknown\n")
            self.images[reference] = self.registry[reference]
            return _FakeProcess(0, b"pulled\n")
        if args[0] == "build":
            return self._build(args)
        raise AssertionError(f"unexpected docker call: {args}")

    def _build(self, args):
        tag = args[args.index("-t") + 1]
        build_args = dict(args[i + 1].split("=", 1) for i, value in enumerate(args) if value == "--build-arg")
        labels = [args[i + 1] for i, value in enumerate(args) if value == "--label"]
        context = Path(args[-1])
        record = {
            "tag": tag,
            "build_args": build_args,
            "labels": labels,
            "context": context,
            "dockerfile": (context / "Dockerfile").read_text(),
            "files": {
                path.name: (path.stat().st_mode & 0o777, path.read_bytes())
                for path in context.iterdir()
                if path.name != "Dockerfile"
            },
        }
        self.builds.append(record)
        if "BASE_IMAGE" in build_args:
            config = self.images[build_args["BASE_IMAGE"]]["config"]
        else:
            config = self.dockerfile_config
        image = {"id": "sha256:" + hashlib.sha256(record["dockerfile"].encode()).hexdigest(), "config": config}

        def finish():
            self.images[tag] = image

        return _FakeProcess(0, image["id"].encode() + b"\n", delay=self.build_delay, on_complete=finish)


@pytest.fixture
def docker(monkeypatch, tmp_path):
    fake = FakeDocker(registry={BASE: {"id": BASE_ID, "config": BASE_CONFIG}})
    monkeypatch.setattr(images.asyncio, "create_subprocess_exec", fake)
    temp_root = tmp_path / "tmp"
    temp_root.mkdir()
    monkeypatch.setattr(images.tempfile, "tempdir", str(temp_root))
    monkeypatch.setattr(images, "_BUILD_LOCKS", {})
    return fake


def _instructions(dockerfile: str) -> list[str]:
    """Dockerfile instructions with line continuations joined and comments dropped."""
    joined = re.sub(r"\s*\\\n\s*", " ", dockerfile)
    return [line for line in joined.splitlines() if line.strip() and not line.startswith("#")]


def _package_run(dockerfile: str) -> str:
    runs = [line for line in _instructions(dockerfile) if line.startswith("RUN ")]
    return next(run[4:] for run in runs if "command -v" in run)


def _branch(script: str, binary: str) -> str:
    start = script.index(f"command -v {binary} ")
    end = min(index for index in (script.find(" elif ", start), script.find(" else ", start)) if index != -1)
    return script[start:end]


def _prepare(**kwargs) -> PreparedImage:
    kwargs.setdefault("base_image", BASE)
    kwargs.setdefault("task_name", "Demo Task")
    return asyncio.run(prepare_image(**kwargs))


def test_harbor_dirs_come_from_environment_paths():
    paths = EnvironmentPaths()
    for directory in (
        paths.logs_dir,
        paths.agent_dir,
        paths.verifier_dir,
        paths.artifacts_dir,
        paths.tests_dir,
        paths.solution_dir,
        paths.default_skills_dir,
    ):
        assert str(directory) in HARBOR_DIRS
    assert "/installed-agent" in HARBOR_DIRS
    assert list(HARBOR_DIRS) == sorted(HARBOR_DIRS)
    assert str(paths.reward_text_path) not in HARBOR_DIRS


def _ownership(dockerfile: str) -> tuple[list[str], list[str], list[str]]:
    """The mkdir, chown, and chmod argument lists of the ownership RUN step."""
    ownership = next(line for line in _instructions(dockerfile) if "chown" in line)
    mkdir_part, chown_part, chmod_part = ownership.split("&&")
    return mkdir_part.split(), chown_part.split(), chmod_part.split()


def test_dockerfile_owns_harbor_dirs_home_and_workdir_as_sandbox_user():
    dockerfile = render_dockerfile(workdir="/app", packages=PACKAGES)
    instructions = _instructions(dockerfile)

    assert instructions[:3] == ["ARG BASE_IMAGE", "FROM ${BASE_IMAGE}", "USER root"]
    assert instructions[-1] == "WORKDIR /app"
    mkdir_args, chown_args, chmod_args = _ownership(dockerfile)
    owned = [*HARBOR_DIRS, "/sandbox", "/sandbox/verifier-home", "/app"]
    assert mkdir_args == ["RUN", "mkdir", "-p", *owned]
    assert chown_args == ["chown", "-R", "-h", "1000:1000", *owned]
    assert chmod_args == ["chmod", "0755", "/sandbox"]
    ownership = next(line for line in instructions if "chown" in line)
    assert instructions.index(ownership) > instructions.index("RUN " + _package_run(dockerfile))


@pytest.mark.parametrize("workdir", ["/tests", "/sandbox"])
def test_dockerfile_does_not_repeat_a_workdir_already_owned(workdir):
    dockerfile = render_dockerfile(workdir=workdir, packages=PACKAGES)
    _, chown_args, _ = _ownership(dockerfile)
    assert chown_args.count(workdir) == 1


def _bashrc_run(dockerfile: str) -> str:
    runs = [line for line in _instructions(dockerfile) if line.startswith("RUN ")]
    return next(run[4:] for run in runs if "/root/.bashrc" in run)


@pytest.mark.parametrize("image_has_bashrc", [True, False])
def test_dockerfile_copies_root_bashrc_to_a_world_readable_path(tmp_path, image_has_bashrc):
    script = _bashrc_run(render_dockerfile(workdir="/app", packages=PACKAGES))
    assert IMAGE_BASHRC_COPY == "/etc/tasktrace-capture/image.bashrc"
    assert IMAGE_BASHRC_COPY in script

    root_bashrc = tmp_path / "image-root-home" / ".bashrc"
    copy = tmp_path / "etc" / "tasktrace-capture" / "image.bashrc"
    root_bashrc.parent.mkdir()
    if image_has_bashrc:
        root_bashrc.write_text("source /opt/conda/bin/activate testbed\n")
        root_bashrc.chmod(0o600)
    local_script = (
        script.replace("-f /root/.bashrc", f"-f {root_bashrc}")
        .replace("cp /root/.bashrc", f"cp {root_bashrc}")
        .replace("/etc/tasktrace-capture", str(copy.parent))
    )
    assert "/root/" not in local_script.replace("no /root/.bashrc", "")
    result = subprocess.run([shutil.which("sh") or "/bin/sh", "-c", local_script], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr
    assert copy.stat().st_mode & 0o777 == 0o644
    if image_has_bashrc:
        assert copy.read_text() == "source /opt/conda/bin/activate testbed\n"
    else:
        assert copy.read_text() == "# The base image has no /root/.bashrc.\n"


def test_dockerfile_installs_packages_the_way_harbor_does():
    packages = packages_for_agent("claude-code")
    script = _package_run(render_dockerfile(workdir="/app", packages=packages))

    apt = _branch(script, "apt-get")
    assert "export DEBIAN_FRONTEND=noninteractive;" in apt
    assert "apt-get update && apt-get install -y curl procps || for p in curl procps; do" in apt
    assert "--no-install-recommends" not in script
    assert "apk add --no-cache curl bash nodejs npm procps || for p in" in _branch(script, "apk")
    assert "dnf install -y curl procps-ng || for p in" in _branch(script, "dnf")
    assert "yum install -y curl procps-ng || for p in" in _branch(script, "yum")
    assert script.index("command -v dnf ") < script.index("command -v yum ")
    assert "microdnf" not in script

    assert "no supported package manager" in script
    assert script.rstrip().endswith("fi; true")


def test_dockerfile_rejects_an_unknown_package_manager():
    with pytest.raises(ValueError, match="pacman"):
        render_dockerfile(workdir="/app", packages={"pacman": ("curl",)})


def test_every_run_step_is_valid_sh():
    dockerfile = render_dockerfile(workdir="/app", packages=packages_for_agent("mini-swe-agent"), claude_code=True)
    runs = [line[4:] for line in _instructions(dockerfile) if line.startswith("RUN ")]
    assert len(runs) == 3
    for script in runs:
        syntax = subprocess.run([shutil.which("sh") or "/bin/sh", "-n", "-c", script], capture_output=True, text=True)
        assert syntax.returncode == 0, (script, syntax.stderr)


def _fake_apt_get(bin_dir: Path, log: Path) -> None:
    """An apt-get that logs its arguments and cannot install procps."""
    bin_dir.mkdir()
    script = bin_dir / "apt-get"
    script.write_text(
        "#!/bin/sh\n"
        f'echo "$DEBIAN_FRONTEND $*" >> {shlex.quote(str(log))}\n'
        '[ "$1" = update ] && exit 0\n'
        'case " $* " in *" procps "*) exit 100;; esac\n'
        "exit 0\n"
    )
    script.chmod(0o755)


def test_package_script_installs_one_by_one_when_the_transaction_fails(tmp_path):
    script = _package_run(render_dockerfile(workdir="/app", packages=packages_for_agent("claude-code")))
    log = tmp_path / "apt-get.log"
    _fake_apt_get(tmp_path / "bin", log)

    result = subprocess.run(
        ["/bin/sh", "-c", script],
        env={"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert log.read_text().splitlines() == [
        "noninteractive update",
        "noninteractive install -y curl procps",
        "noninteractive install -y curl",
        "noninteractive install -y procps",
    ]
    assert "tasktrace-capture: could not install procps" in result.stderr


def test_package_script_degrades_without_a_package_manager():
    script = _package_run(render_dockerfile(workdir="/app", packages=PACKAGES))
    sh = shutil.which("sh")
    assert sh is not None

    result = subprocess.run([sh, "-c", script], env={"PATH": "/nonexistent"}, capture_output=True, text=True)
    assert result.returncode == 0
    assert "no supported package manager" in result.stderr


def test_dockerfile_copies_claude_code_owned_by_the_sandbox_user():
    dockerfile = render_dockerfile(workdir="/app", packages=PACKAGES, claude_code=True)
    instructions = _instructions(dockerfile)

    copy = "COPY --chown=1000:1000 claude /sandbox/.local/bin/claude"
    assert CLAUDE_CODE_PATH == "/sandbox/.local/bin/claude"
    assert instructions.count(copy) == 1
    ownership = next(line for line in instructions if "chown" in line)
    assert instructions.index(ownership) < instructions.index(copy) < len(instructions) - 1
    mkdir_args, chown_args, _ = _ownership(dockerfile)
    assert "/sandbox/.local/bin" in mkdir_args and "/sandbox/.local/bin" in chown_args
    assert "--chmod" not in dockerfile and "--mount" not in dockerfile
    assert "syntax=" not in dockerfile

    plain = render_dockerfile(workdir="/app", packages=PACKAGES)
    assert "COPY" not in plain and ".local" not in plain


_HARBOR_INSTALL_VERBS = {
    "apt-get": "apt-get install -y",
    "apk": "apk add --no-cache",
    "dnf": "dnf install -y",
    "yum": "yum install -y",
}


def _harbor_dispatch_packages(command: str) -> dict[str, tuple[str, ...]]:
    """Packages per manager in a Harbor `if command -v <manager> ...; then <install>; elif ...` block."""
    found = {}
    for manager, verb in _HARBOR_INSTALL_VERBS.items():
        match = re.search(rf"command -v {re.escape(manager)}\b[^;]*;\s*then\s+([^;]*);", command)
        if match:
            found[manager] = tuple(match.group(1).split(verb, 1)[1].split())
    return found


_HARBOR_AGENTS = {"claude-code": {}, "mini-swe-agent": {"model_name": "openai/test-model"}}


def _root_steps(calls) -> list[str]:
    return [command for user, command in calls if user == "root"]


def test_claude_code_packages_match_the_pinned_harbor(harbor_install_calls):
    (root_step,) = _root_steps(harbor_install_calls("claude-code"))
    harbor = _harbor_dispatch_packages(root_step)
    assert set(harbor) == {"apt-get", "apk", "yum"}
    assert AGENT_PACKAGES["claude-code"] == {**harbor, "dnf": harbor["yum"]}


def test_mini_swe_agent_packages_match_the_pinned_harbor(harbor_install_calls):
    (root_step,) = _root_steps(harbor_install_calls("mini-swe-agent", **_HARBOR_AGENTS["mini-swe-agent"]))
    assert AGENT_PACKAGES["mini-swe-agent"] == _harbor_dispatch_packages(root_step)


def test_terminus_packages_match_the_pinned_harbor():
    from harbor.agents.terminus_2.tmux_session import TmuxSession

    harbor = {}
    for manager, verb in _HARBOR_INSTALL_VERBS.items():
        command = TmuxSession._get_combined_install_command(None, {"package_manager": manager}, ["tmux", "asciinema"])
        harbor[manager] = tuple(command.split(verb, 1)[1].split())
    assert AGENT_PACKAGES["terminus"] == harbor


@pytest.mark.parametrize(
    ("agent_name", "kwargs"),
    [
        pytest.param("claude-code", {}, id="claude-code"),
        pytest.param("claude-code", {"version": DEFAULT_CLAUDE_CODE_VERSION}, id="claude-code-pinned"),
        pytest.param("mini-swe-agent", _HARBOR_AGENTS["mini-swe-agent"], id="mini-swe-agent"),
    ],
)
def test_root_package_step_matches_the_pinned_harbor_installed_agents(agent_name, kwargs, harbor_install_calls):
    calls = harbor_install_calls(agent_name, **kwargs)
    root_steps = _root_steps(calls)
    agent_steps = [command for user, command in calls if user != "root"]
    assert len(root_steps) == 1 and agent_steps
    assert is_harbor_root_package_step(root_steps[0])
    assert is_harbor_root_package_step(root_steps[0].removeprefix("set -o pipefail; "))
    assert not any(is_harbor_root_package_step(command) for command in agent_steps)


_APT_STEP = "if command -v apt-get &> /dev/null; then  apt-get update && apt-get install -y curl procps; fi"


def test_root_package_step_tolerates_package_list_and_manager_changes():
    assert is_harbor_root_package_step(_APT_STEP)
    assert is_harbor_root_package_step(
        "set -o pipefail; if command -v dnf >/dev/null 2>&1; then dnf install -y git;"
        " elif command -v apt-get &>/dev/null; then"
        "  DEBIAN_FRONTEND=noninteractive apt-get update -qq &&"
        " DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends curl=8.5.0-2 git; fi"
    )


@pytest.mark.parametrize(
    "command",
    [
        "",
        "ls /tmp",
        "mkdir -p /installed-agent",
        "apt-get update && apt-get install -y curl procps",
        "apt-get install -y curl",
        "pip install requests",
        _APT_STEP + " && rm -rf /work",
        _APT_STEP + "; reboot",
        _APT_STEP.replace("curl procps", "curl $(reboot)"),
        _APT_STEP.replace("curl procps", "curl `reboot`"),
        _APT_STEP.replace("curl procps", "curl\nreboot"),
        _APT_STEP.replace("curl procps", "curl > /etc/passwd"),
        _APT_STEP.replace("curl procps", "curl; reboot;"),
        _APT_STEP.replace("apt-get install", "apt-get remove"),
        "if command -v apk &> /dev/null; then apt-get install -y curl; fi",
        _APT_STEP.replace("; fi", '; else echo "$(reboot)" >&2; fi'),
        _APT_STEP.replace("; fi", "; else reboot; fi"),
    ],
)
def test_root_package_step_rejects_other_commands(command):
    assert not is_harbor_root_package_step(command)


@pytest.mark.parametrize(
    ("agent", "apt_packages"),
    [
        (None, ("curl",)),
        ("claude-code", ("curl", "procps")),
        ("mini-swe-agent", ("curl", "build-essential", "git")),
        ("terminus", ("curl", "tmux", "asciinema")),
        ("terminus-2", ("curl", "tmux", "asciinema")),
        ("claude-codex", ("curl",)),
        ("oracle", ("curl",)),
    ],
)
def test_packages_for_agent_adds_the_agent_set_to_the_verifier_set(agent, apt_packages):
    packages = packages_for_agent(agent)
    assert tuple(packages) == MANAGERS
    assert packages["apt-get"] == apt_packages
    for manager in MANAGERS:
        assert packages[manager][0] == "curl"
        assert len(set(packages[manager])) == len(packages[manager])


def test_unknown_agent_gets_verifier_packages_and_a_debug_log(caplog):
    with caplog.at_level(logging.DEBUG, logger=images.__name__):
        assert packages_for_agent("codex") == PACKAGES
    assert "'codex'" in caplog.text and "verifier packages only" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=images.__name__):
        packages_for_agent(None)
        packages_for_agent("terminus-2")
    assert caplog.text == ""


def test_sanitize_task_name_yields_a_valid_repository_component():
    assert sanitize_task_name("Org/My Task_1!") == "org-my-task-1"
    assert sanitize_task_name("---") == "task"
    long_name = sanitize_task_name("x" * 90 + "-" + "y" * 90)
    assert len(long_name) <= 96 and not long_name.endswith("-")


def test_derived_tag_is_deterministic_and_changes_with_every_input():
    inputs = {"task_name": "demo", "base_image_id": BASE_ID, "dockerfile": "FROM x\n"}
    tag = derived_image_tag(**inputs)
    assert TAG_RE.fullmatch(tag)
    assert derived_image_tag(**inputs) == tag
    assert derived_image_tag(**inputs, claude_code_sha256=None) == tag

    variants = [
        {"base_image_id": "sha256:" + "b" * 64},
        {"dockerfile": "FROM y\n"},
        {"claude_code_sha256": "c" * 64},
        {"claude_code_sha256": "d" * 64},
    ]
    tags = {derived_image_tag(**{**inputs, **change}) for change in variants}
    assert tag not in tags and len(tags) == len(variants)


def test_prepare_image_pulls_a_missing_base_then_builds(docker, tmp_path):
    result = _prepare()

    assert [call[0] for call in docker.calls if call[0] != "image"] == ["pull", "build"]
    assert docker.calls[0][-1] == BASE and docker.calls[1] == ["pull", BASE]
    assert TAG_RE.fullmatch(result.tag)
    assert result.tag.startswith("tasktrace-capture-openshell/demo-task:")
    assert result == PreparedImage(
        tag=result.tag,
        workdir="/app",
        env={"PATH": "/usr/local/bin:/usr/bin:/bin", "OPTS": "a=b"},
        claude_code=None,
    )

    (build,) = docker.builds
    assert build["tag"] == result.tag
    assert build["build_args"] == {"BASE_IMAGE": BASE}
    assert build["labels"] == ["tasktrace-capture.openshell.image=derived"]
    assert build["dockerfile"] == render_dockerfile(workdir="/app", packages=PACKAGES)
    assert build["files"] == {}
    assert not build["context"].exists()
    assert build["context"].parent == tmp_path / "tmp"


def test_prepare_image_installs_the_agents_packages(docker):
    plain = _prepare()
    terminus = _prepare(agent="terminus-2")

    assert terminus.tag != plain.tag
    assert docker.builds[-1]["dockerfile"] == render_dockerfile(
        workdir="/app", packages=packages_for_agent("terminus-2")
    )
    assert "apt-get install -y curl tmux asciinema ||" in docker.builds[-1]["dockerfile"]
    assert _prepare(agent="terminus").tag == terminus.tag
    assert len(docker.builds) == 2


def _claude_binary(tmp_path: Path, content: bytes = b"#!/bin/sh\necho '2.1.121 (Claude Code)'\n") -> Path:
    binary = tmp_path / "cache" / "claude"
    binary.parent.mkdir(exist_ok=True)
    binary.write_bytes(content)
    binary.chmod(0o600)
    return binary


def test_prepare_image_bakes_in_claude_code(docker, tmp_path):
    binary = _claude_binary(tmp_path)

    result = _prepare(agent="claude-code", claude_code_binary=binary)

    assert result.claude_code == CLAUDE_CODE_PATH == "/sandbox/.local/bin/claude"
    (build,) = docker.builds
    assert build["dockerfile"] == render_dockerfile(
        workdir="/app", packages=packages_for_agent("claude-code"), claude_code=True
    )
    assert build["files"] == {"claude": (0o755, binary.read_bytes())}
    assert not build["context"].exists()
    assert binary.stat().st_mode & 0o777 == 0o600

    without = _prepare(agent="claude-code")
    assert without.claude_code is None and without.tag != result.tag
    assert docker.builds[-1]["files"] == {}


def test_claude_code_content_keys_the_tag(docker, tmp_path):
    binary = _claude_binary(tmp_path, b"version one\n")
    first = _prepare(agent="claude-code", claude_code_binary=binary)
    assert _prepare(agent="claude-code", claude_code_binary=binary).tag == first.tag
    assert len(docker.builds) == 1

    previous = binary.stat()
    binary.write_bytes(b"version two\n")
    os.utime(binary, ns=(previous.st_atime_ns, previous.st_mtime_ns + 1_000_000_000))
    second = _prepare(agent="claude-code", claude_code_binary=binary)
    assert second.tag != first.tag and len(docker.builds) == 2
    assert docker.builds[-1]["files"]["claude"] == (0o755, b"version two\n")


def test_prepare_image_skips_pull_and_build_on_cache_hit(docker):
    first = _prepare()
    calls_before = len(docker.calls)

    second = _prepare()

    assert second == first
    later_calls = docker.calls[calls_before:]
    assert [call[0] for call in later_calls] == ["image", "image"]
    assert len(docker.builds) == 1


def test_prepare_image_uses_a_local_base_without_pulling(docker):
    docker.images[BASE] = docker.registry.pop(BASE)
    _prepare()
    assert not any(call[0] == "pull" for call in docker.calls)
    assert len(docker.builds) == 1


@pytest.mark.parametrize(
    ("override", "image_workdir", "expected"),
    [
        ("/srv/task/", "/app", "/srv/task"),
        (None, "/app/", "/app"),
        (None, "", DEFAULT_WORKDIR),
        (None, "/", DEFAULT_WORKDIR),
    ],
)
def test_workdir_prefers_task_override_then_image_then_default(docker, override, image_workdir, expected):
    docker.registry[BASE] = {"id": BASE_ID, "config": {**BASE_CONFIG, "WorkingDir": image_workdir}}
    result = _prepare(workdir=override)
    assert result.workdir == expected
    assert _instructions(docker.builds[-1]["dockerfile"])[-1] == f"WORKDIR {expected}"


def test_image_with_null_config_gets_defaults(docker):
    docker.registry[BASE] = {"id": BASE_ID, "config": None}
    result = _prepare()
    assert (result.workdir, result.env) == (DEFAULT_WORKDIR, {})


def test_default_workdir_is_outside_the_sandbox_home(docker, tmp_path):
    """The home holds the claude-code binary; the task must not run in it."""
    docker.registry[BASE] = {"id": BASE_ID, "config": {**BASE_CONFIG, "WorkingDir": ""}}
    result = _prepare(agent="claude-code", claude_code_binary=_claude_binary(tmp_path))
    assert posixpath.commonpath([result.workdir, SANDBOX_HOME]) == "/"
    assert posixpath.commonpath([result.workdir, result.claude_code]) == "/"
    assert _instructions(docker.builds[-1]["dockerfile"])[-1] == f"WORKDIR {DEFAULT_WORKDIR}"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"workdir": "relative/dir"},
        {"workdir": "/"},
        {"workdir": "/app$(id)"},
        {"base_image": ""},
        {"claude_code_binary": Path("/nonexistent/claude")},
    ],
)
def test_invalid_arguments_fail_before_running_docker(docker, kwargs):
    with pytest.raises(ValueError):
        _prepare(**kwargs)
    assert docker.calls == []


def test_unsafe_image_workdir_is_rejected(docker):
    docker.registry[BASE] = {"id": BASE_ID, "config": {**BASE_CONFIG, "WorkingDir": "/my app"}}
    with pytest.raises(ValueError, match="WORKDIR of image"):
        _prepare()
    assert docker.builds == []


def _environment(tmp_path: Path, body: str = "FROM ubuntu:24.04\n") -> Path:
    environment_dir = tmp_path / "environment"
    environment_dir.mkdir(exist_ok=True)
    (environment_dir / "Dockerfile").write_text(body)
    return environment_dir


def test_build_from_dockerfile_builds_the_base_then_the_derived_image(docker, tmp_path):
    environment_dir = _environment(tmp_path)
    result = _prepare(base_image="ignored:latest", build_from_dockerfile=True, environment_dir=environment_dir)

    assert not any(call[0] == "pull" for call in docker.calls)
    base_build, derived_build = docker.builds
    assert re.fullmatch(r"tasktrace-capture-openshell/demo-task:base-[0-9a-f]{16}", base_build["tag"])
    assert base_build["context"] == environment_dir
    assert base_build["build_args"] == {}
    assert base_build["labels"] == ["tasktrace-capture.openshell.image=base"]
    assert derived_build["build_args"] == {"BASE_IMAGE": base_build["tag"]}
    assert result.tag == derived_build["tag"] != base_build["tag"]
    assert (result.workdir, result.env) == ("/workspace", {"A": "1"})

    assert _prepare(build_from_dockerfile=True, environment_dir=environment_dir) == result
    assert len(docker.builds) == 2

    (environment_dir / "Dockerfile").write_text("FROM ubuntu:24.04\nRUN true\n")
    changed = _prepare(build_from_dockerfile=True, environment_dir=environment_dir)
    assert len(docker.builds) == 4
    assert docker.builds[2]["tag"] != base_build["tag"]
    assert changed.tag != result.tag


def test_build_from_dockerfile_requires_a_dockerfile(docker, tmp_path):
    with pytest.raises(ValueError, match="environment_dir"):
        _prepare(build_from_dockerfile=True)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="Dockerfile"):
        _prepare(build_from_dockerfile=True, environment_dir=empty)
    assert docker.calls == []


def test_build_failure_raises_with_the_tail_of_docker_stderr(docker):
    noise = b"step output line\n" * 2000
    docker.failures["build"] = (1, noise + b"ERROR: process did not complete successfully: exit code: 100\n")

    with pytest.raises(ImagePreparationError) as raised:
        _prepare()

    message = str(raised.value)
    assert message.startswith("`docker build ")
    assert "exit code 1" in message
    assert message.rstrip().endswith("exit code: 100")
    assert len(message) < 3500 < len(noise)


def test_pull_failure_raises_with_docker_stderr(docker):
    docker.registry.clear()
    with pytest.raises(ImagePreparationError, match=r"(?s)`docker pull .*manifest unknown"):
        _prepare()
    assert docker.builds == []


def test_missing_docker_cli_is_reported(monkeypatch, docker):
    async def missing(*args, **kwargs):
        raise FileNotFoundError("docker")

    monkeypatch.setattr(images.asyncio, "create_subprocess_exec", missing)
    with pytest.raises(ImagePreparationError, match="docker CLI was not found"):
        _prepare()


def test_cancellation_kills_the_running_docker_command(docker):
    docker.build_delay = 30

    async def scenario():
        task = asyncio.create_task(prepare_image(base_image=BASE, task_name="demo"))
        while not docker.builds:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert docker.processes[-1].killed


def test_concurrent_prepares_build_each_image_once(docker):
    docker.build_delay = 0.1

    async def scenario():
        return await asyncio.gather(*(prepare_image(base_image=BASE, task_name="demo") for _ in range(3)))

    results = asyncio.run(scenario())
    assert len({result.tag for result in results}) == 1
    assert len(docker.builds) == 1
