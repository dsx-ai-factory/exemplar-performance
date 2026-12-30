# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Combine the v2 reports of a job's nodes into one consolidated report."""

from __future__ import annotations

import glob
import json
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from llmb_collector.differences import (
    explain_command,
    explain_env,
    is_failed,
    stable,
)
from llmb_collector.models import (
    CollectReportV2,
    CommandResultV2,
    ConsolidatedReportV2,
    DomainV2,
    RealmV2,
    ReportBodyV2,
)

REALMS = ("system", "network", "container")

CommandPath = tuple[str, str, str]


class ReportLoadError(ValueError):
    """A report file can't be read as a schema v2 collector report."""

    def __init__(self, path: Path, reason: str) -> None:
        super().__init__(f"{path}: {reason}")
        self.path = path


class NoValidReportsError(ValueError):
    """None of the inputs is a valid schema v2 report."""

    def __init__(self, skipped: list[ReportLoadError]) -> None:
        super().__init__("no valid reports to consolidate")
        self.skipped = skipped


def load_report(path: str | Path) -> CollectReportV2:
    """Read a schema v2 report from a JSON file, or YAML for ``.yaml`` and ``.yml``."""
    path = Path(path)
    is_yaml = path.suffix.lower() in (".yaml", ".yml")
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise ReportLoadError(path, "not valid UTF-8") from e
    except OSError as e:
        raise ReportLoadError(path, f"can't read file: {e.strerror or e}") from e
    try:
        data = yaml.safe_load(text) if is_yaml else json.loads(text)
    except (yaml.YAMLError, ValueError) as e:
        raise ReportLoadError(path, f"not valid {'YAML' if is_yaml else 'JSON'}") from e
    if not isinstance(data, dict):
        raise ReportLoadError(path, "not a collector report")
    if "version" not in data:
        raise ReportLoadError(path, "not a collector report (no version field)")
    if data.get("kind") == "consolidated":
        raise ReportLoadError(path, "already a consolidated report")
    if str(data.get("version")) == "1":
        raise ReportLoadError(
            path,
            "schema v1 reports can't be consolidated; collect with --schema-version 2",
        )
    try:
        return CollectReportV2.model_validate(data)
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "report"
        raise ReportLoadError(path, f"not a valid v2 report: {where}: {first['msg']}") from e


def _expand_patterns(paths: Iterable[str | Path], skipped: list[ReportLoadError]) -> list[Path]:
    """Expand wildcard patterns the shell left unexpanded, such as quoted ones."""
    expanded: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.exists() or not glob.has_magic(str(raw)):
            expanded.append(path)
            continue
        matches = sorted(glob.glob(str(raw)))
        if not matches:
            skipped.append(ReportLoadError(path, "no files match"))
        expanded.extend(Path(match) for match in matches)
    return expanded


def consolidate_files(
    paths: Iterable[str | Path], *, per_node: bool = False
) -> tuple[ConsolidatedReportV2, list[ReportLoadError]]:
    """Load reports and consolidate them, naming each node after its file name.

    Paths may be wildcard patterns, which are expanded in sorted order. Inputs
    that aren't valid v2 reports are skipped and returned with the reason, so
    the caller can warn about them. Raises :class:`ReportLoadError` when two
    reports have the same node name, and :class:`NoValidReportsError` when no
    valid report is left.
    """
    skipped: list[ReportLoadError] = []
    reports: dict[str, CollectReportV2] = {}
    sources: dict[str, Path] = {}
    for path in _expand_patterns(paths, skipped):
        try:
            report = load_report(path)
        except ReportLoadError as e:
            skipped.append(e)
            continue
        node = path.stem
        if node in sources:
            raise ReportLoadError(path, f"node name {node!r} is also used by {sources[node]}")
        sources[node] = path
        reports[node] = report
    if not reports:
        raise NoValidReportsError(skipped)
    return consolidate(reports, per_node=per_node), skipped


def _commands(report: CollectReportV2) -> dict[CommandPath, CommandResultV2]:
    """Every command result in a report, keyed by realm, domain and command ID."""
    found: dict[CommandPath, CommandResultV2] = {}
    for realm in REALMS:
        realm_results: RealmV2 | None = getattr(report, realm)
        if realm_results is None:
            continue
        for domain, domain_results in realm_results.domains.items():
            for command_id, result in domain_results.commands.items():
                found[(realm, domain, command_id)] = result
    return found


def _same_results(results: list[CommandResultV2]) -> bool:
    """Whether results from different nodes count as the same.

    Timing is ignored. The command, exit code, timeout and exception must match,
    and stderr too when the command failed; then parsed data is compared when
    every node has it, without its volatile fields and ignoring the order of
    unordered lists, and stdout otherwise.
    """
    use_parsed = all(result.parsed is not None for result in results)

    def key(result: CommandResultV2) -> tuple[Any, ...]:
        content = stable(result.parsed) if use_parsed else result.stdout
        return (
            result.command,
            result.exit_code,
            result.timed_out,
            result.exception,
            result.stderr if is_failed(result) else None,
            content,
        )

    first = key(results[0])
    return all(key(result) == first for result in results[1:])


def _without_timing(result: CommandResultV2) -> CommandResultV2:
    return result.model_copy(update={"started_at": None, "duration_s": None})


def _body(
    commands: Mapping[CommandPath, CommandResultV2],
    env: dict[str, str] | None,
    collected_realms: Iterable[str] = (),
) -> ReportBodyV2:
    """Group command results back into realms.

    Realms in ``collected_realms`` are kept even when they have no commands,
    so a realm collected empty stays distinct from one not collected.
    """
    realms: dict[str, dict[str, dict[str, CommandResultV2]]] = {realm: {} for realm in collected_realms}
    for (realm, domain, command_id), result in sorted(commands.items()):
        realms.setdefault(realm, {}).setdefault(domain, {})[command_id] = result
    return ReportBodyV2(
        **{
            realm: RealmV2(domains={domain: DomainV2(commands=results) for domain, results in domains.items()})
            for realm, domains in realms.items()
        },
        env=env,
    )


def _node_body(
    report: CollectReportV2,
    commands: Mapping[CommandPath, CommandResultV2],
    env: dict[str, str],
    *,
    shared_realms: Iterable[str],
    env_shared: bool,
) -> ReportBodyV2:
    """What one node keeps in the shared layout.

    Sections this node collected that ``shared`` doesn't hold stay in its body,
    even when empty, so collected-empty stays distinct from not collected.
    """
    own_realms = [realm for realm in REALMS if realm not in shared_realms and getattr(report, realm) is not None]
    if not env and (env_shared or report.env is None):
        node_env = None
    else:
        node_env = env
    return _body(commands, node_env, own_realms)


def _original_body(report: CollectReportV2) -> ReportBodyV2:
    return ReportBodyV2(
        system=report.system,
        network=report.network,
        container=report.container,
        env=report.env,
    )


def consolidate(reports: Mapping[str, CollectReportV2], *, per_node: bool = False) -> ConsolidatedReportV2:
    """Combine reports keyed by node name.

    By default, commands and env keys that are the same on every node go in
    ``shared`` once, without timing, and each node keeps only what differs.
    A shared command matched on parsed data keeps the first node's stdout, in
    node name order. With ``per_node``, every node keeps its full results.
    A command or env key missing on some nodes counts as differing, and each
    differing path gets readable reasons in ``differences``.
    """
    if not reports:
        raise ValueError("no reports to consolidate")
    names = sorted(reports)
    commands = {name: _commands(reports[name]) for name in names}
    envs = {name: reports[name].env or {} for name in names}

    differing: list[str] = []
    differences: dict[str, list[str]] = {}

    def differs(path: str, reasons: list[str]) -> None:
        differing.append(path)
        if reasons:
            differences[path] = reasons

    shared_commands: dict[CommandPath, CommandResultV2] = {}
    for path in sorted({path for found in commands.values() for path in found}):
        results = [commands[name][path] for name in names if path in commands[name]]
        if len(results) == len(names) and _same_results(results):
            shared_commands[path] = _without_timing(results[0])
        else:
            differs(
                "/".join(path),
                explain_command({name: commands[name].get(path) for name in names}),
            )

    shared_env: dict[str, str] = {}
    for key in sorted({key for env in envs.values() for key in env}):
        values = [envs[name].get(key) for name in names]
        if values[0] is not None and all(value == values[0] for value in values):
            shared_env[key] = values[0]
        else:
            differs(f"env/{key}", explain_env(dict(zip(names, values, strict=True))))

    if per_node:
        shared = None
        nodes = {name: _original_body(reports[name]) for name in names}
    else:
        everywhere = [realm for realm in REALMS if all(getattr(reports[name], realm) is not None for name in names)]
        env_everywhere = all(reports[name].env is not None for name in names)
        shared = _body(shared_commands, shared_env if env_everywhere else None, everywhere)
        nodes = {
            name: _node_body(
                reports[name],
                {p: r for p, r in commands[name].items() if p not in shared_commands},
                {k: v for k, v in envs[name].items() if k not in shared_env},
                shared_realms=everywhere,
                env_shared=env_everywhere,
            )
            for name in names
        }

    return ConsolidatedReportV2(
        layout="per_node" if per_node else "shared",
        consolidated_at=datetime.now(UTC).isoformat(),
        sources={name: reports[name].collected_at for name in names},
        shared=shared,
        nodes=nodes,
        differing=sorted(differing),
        differences={path: differences[path] for path in sorted(differences)},
    )
