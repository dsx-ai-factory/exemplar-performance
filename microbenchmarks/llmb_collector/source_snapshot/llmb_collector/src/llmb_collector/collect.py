# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Collect cluster and hardware info; output JSON, YAML, text, or directory layout."""

import importlib
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, overload

import yaml

from llmb_collector.command_loader import Realm, load_command_registry
from llmb_collector.models import (
    CollectReportV1,
    CollectReportV2,
    CommandResult,
    CommandResultV2,
    DomainV2,
    RealmV2,
)
from llmb_collector.parsers import (
    PARSE_ON_NONZERO_EXIT,
    UnknownParserError,
    parse_stdout,
)

_COMMAND_REGISTRY = load_command_registry()

SYSTEM_DOMAINS = _COMMAND_REGISTRY.domains_for_realm(Realm.SYSTEM)
SYSTEM_COMMANDS = _COMMAND_REGISTRY.commands_for_realm(Realm.SYSTEM)
NETWORK_DOMAINS = _COMMAND_REGISTRY.domains_for_realm(Realm.NETWORK)
NETWORK_COMMANDS = _COMMAND_REGISTRY.commands_for_realm(Realm.NETWORK)

# Backward compatibility aliases.
HOST_DOMAINS = SYSTEM_DOMAINS
HOST_COMMANDS = SYSTEM_COMMANDS

CONTAINER_DOMAINS = _COMMAND_REGISTRY.domains_for_realm(Realm.CONTAINER)
CONTAINER_COMMANDS = _COMMAND_REGISTRY.commands_for_realm(Realm.CONTAINER)

DEFAULT_ENV_PATTERN = (
    r"^(SLURM_|CLOUDPERF_|RUN_CONF_|CUDA_|TORCH_|NCCL_|UCX_|NVSHMEM_|OMPI_|"
    r"PMIX_|NVIDIA_|TRANSFORMERS_|TF_|XLA_|JAX_|ENABLE_|NVTE_|HOOPER_|PYTHON|"
    r"CI_|CI$|GITHUB_|"
    r"GITLAB_|CIRCLECI|CIRCLE_|BUILDKITE_|JENKINS_|TRAVIS_|APPVEYOR_|"
    r"AZURE_|TF_BUILD|SYSTEM_|AGENT_|TEAMCITY_|BITBUCKET_|BAMBOO_|"
    r"DRONE_|WOODPECKER_|CODEBUILD_|CODEPIPELINE_|GITEA_|FORGEJO_|"
    r"HARNESS_|SEMAPHORE_|VERCEL_|NETLIFY_).*"
)
DEFAULT_ENV_REDACT_PATTERN = (
    r"(TOKEN|SECRET|PASSWORD|PASSWD|PASS|KEY|CREDENTIAL|CREDENTIALS|AUTH|"
    r"BEARER|COOKIE|SESSION|PRIVATE|CERT|SIGNATURE)"
)
_KERNEL_ARG_REDACT_REGEX = re.compile(
    r"PASSWORD|PASSWD|TOKEN|CREDENTIALS?|PRIVATE|BEARER"
    r"|(?<![a-z0-9])(?:PASS|KEY|AUTH|CERT|SESSION|SECRET|SIGNATURE|COOKIE)(?![a-z0-9])"
    r"|\Acifspass\Z",
    re.IGNORECASE,
)
_KERNEL_ARG_REGEX = re.compile(r'(?:[^\s"]|"[^"]*(?:"|\Z))+', re.ASCII)
_KERNEL_FIELD_REGEX = re.compile(r'(?:[^,"]|"[^"]*(?:"|\Z))+')
_KERNEL_USERINFO_PATTERN = r"[^:/?#@\s]*:[^/?#\s]*@"
_KERNEL_URL_USERINFO_REGEX = re.compile(rf"[a-z][a-z0-9+.-]*://{_KERNEL_USERINFO_PATTERN}", re.I | re.ASCII)
_KERNEL_ISCSI_USERINFO_REGEX = re.compile(r"iscsi:[^:/?#@\s]*:[^@]*@", re.I | re.ASCII)
_KERNEL_PROXY_USERINFO_REGEX = re.compile(_KERNEL_USERINFO_PATTERN, re.ASCII)
REDACTED_VALUE = "<redacted>"
MIN_SECRET_VALUE_LENGTH = 16

NO_OUTPUT = "(no output)"
COMMAND_TIMEOUT_S = 60


class _BlockStyleSafeDumper(yaml.SafeDumper):
    """Safe dumper that prefers literal block scalars for multiline strings."""


def _represent_block_str(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
    if "\n" in value:
        return dumper.represent_scalar("tag:yaml.org,2002:str", value, style="|")
    return dumper.represent_scalar("tag:yaml.org,2002:str", value)


_BlockStyleSafeDumper.add_representer(str, _represent_block_str)


def _expand_names(
    names: list[str],
    domains: dict[str, list[str]],
    all_command_names: list[str],
    realm_aliases: set[str] | None = None,
) -> list[str]:
    """Expand domain names to command names; pass through unknown names as-is."""
    out: list[str] = []
    aliases = realm_aliases or set()
    for name in names:
        name = name.strip()
        if not name:
            continue
        if name in aliases:
            out.extend(all_command_names)
        elif name in domains:
            out.extend(domains[name])
        elif name in all_command_names:
            out.append(name)
    return list(dict.fromkeys(out))  # preserve order, dedupe


_REALM_SELECTORS: dict[Realm, tuple[dict[str, list[str]], dict[str, list[str]], set[str]]] = {
    Realm.SYSTEM: (SYSTEM_COMMANDS, SYSTEM_DOMAINS, {"host", "system"}),
    Realm.NETWORK: (NETWORK_COMMANDS, NETWORK_DOMAINS, {"network"}),
    Realm.CONTAINER: (CONTAINER_COMMANDS, CONTAINER_DOMAINS, {"container"}),
}


def _resolve_commands(realm: Realm, collect_list: list[str] | None, exclude_list: list[str] | None) -> list[str]:
    """Return the realm's command ids, narrowed by a whitelist or a blacklist."""
    commands, domains, realm_aliases = _REALM_SELECTORS[realm]
    all_names = list(commands)
    if collect_list:
        return _expand_names(collect_list, domains, all_names, realm_aliases)
    if exclude_list:
        exclude_set = set(_expand_names(exclude_list, domains, all_names, realm_aliases))
        return [n for n in all_names if n not in exclude_set]
    return all_names


@dataclass
class CollectConfig:
    result_dir: str = "."
    output_path: str | None = None
    format: Literal["json", "yaml", "text"] = "json"
    compact: bool = True
    host: bool = True
    network: bool = True
    container: bool = False
    env: bool = True
    env_pattern: str = field(default_factory=lambda: DEFAULT_ENV_PATTERN)
    env_redact_pattern: str = field(default_factory=lambda: DEFAULT_ENV_REDACT_PATTERN)
    redact_env: bool = True
    host_collect: list[str] | None = None
    host_exclude: list[str] | None = None
    network_collect: list[str] | None = None
    network_exclude: list[str] | None = None
    container_collect: list[str] | None = None
    container_exclude: list[str] | None = None


def _run_command(cmd: list[str], parser: str | None = None, *, command_id: str | None = None) -> CommandResult:
    cmdline = " ".join(cmd)
    started_at = datetime.now(UTC).isoformat()
    start = time.monotonic()

    def _result(**fields) -> CommandResult:
        return CommandResult(
            cmdline=cmdline,
            started_at=started_at,
            duration_s=time.monotonic() - start,
            **fields,
        )

    # Parsers match English labels, so parsed commands run in the C locale.
    env = {**os.environ, "LC_ALL": "C"} if parser else None
    try:
        r = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=COMMAND_TIMEOUT_S,
            check=False,
            env=env,
        )
    except subprocess.TimeoutExpired as e:
        return _result(exception=str(e), timed_out=True)
    except Exception as e:
        return _result(exception=str(e))
    stdout = r.stdout or ""
    if command_id in {"kernel_cmdline", "smmu_messages"} or any("/proc/cmdline" in arg for arg in cmd):
        stdout = _redact_kernel_cmdline(stdout, quoted_lists=command_id == "smmu_messages")
    result = _result(
        returncode=r.returncode,
        stdout=stdout,
        stderr=r.stderr or "",
    )
    exit_ok = result.returncode == 0 or parser in PARSE_ON_NONZERO_EXIT
    if parser and exit_ok and result.stdout.strip():
        try:
            result.parsed = parse_stdout(parser, result.stdout)
        except UnknownParserError as e:
            result.parse_error = f"config error: {e}"
        except Exception as e:
            result.parse_error = f"{parser}: {e}"
    return result


def _collect_realm(
    realm: Realm, collect_list: list[str] | None, exclude_list: list[str] | None
) -> dict[str, CommandResult]:
    """Run the realm's selected commands; names that are not command ids are skipped."""
    commands = _REALM_SELECTORS[realm][0]
    results: dict[str, CommandResult] = {}
    for name in _resolve_commands(realm, collect_list, exclude_list):
        if commands.get(name):
            spec = _COMMAND_REGISTRY.commands[name]
            results[name] = _run_command(spec.argv, spec.parser, command_id=spec.id)
    return results


def _realm_v2(results: dict[str, CommandResult]) -> RealmV2:
    """Group a realm's results by domain, adding each command's config."""
    domains: dict[str, dict[str, CommandResultV2]] = {}
    for name, result in results.items():
        spec = _COMMAND_REGISTRY.commands[name]
        domain = domains.setdefault(spec.domain, {})
        domain[name] = CommandResultV2.from_run(spec, result)
    return RealmV2(domains={name: DomainV2(commands=commands) for name, commands in domains.items()})


def _detect_secrets_flags_value(value: str) -> bool:
    """Return whether optional detect-secrets flags a value."""
    normalized = value.strip()
    if len(normalized) < MIN_SECRET_VALUE_LENGTH:
        return False
    if normalized.lower() in {"true", "false", "yes", "no", "none", "null"}:
        return False
    if normalized.startswith(("http://", "https://")) and not re.search(
        r"(token|secret|password|key|credential|auth)",
        normalized,
        re.IGNORECASE,
    ):
        return False
    try:
        scan_module = importlib.import_module("detect_secrets.core.scan")
        settings_module = importlib.import_module("detect_secrets.settings")
        scan_line = scan_module.scan_line
        default_settings = settings_module.default_settings
    except ImportError:
        return False

    try:
        with default_settings():
            return any(scan_line(f"value = {normalized}"))
    except Exception:
        return False


def _redact_value(
    key: str,
    value: str,
    redact_regex: re.Pattern[str] | None,
) -> str:
    if redact_regex and redact_regex.search(key):
        return REDACTED_VALUE
    if redact_regex and _detect_secrets_flags_value(value):
        return REDACTED_VALUE
    return value


def _redact_kernel_cmdline(stdout: str, *, quoted_lists: bool = False) -> str:
    def has_userinfo(key: str, value: str) -> bool:
        return bool(
            _KERNEL_URL_USERINFO_REGEX.match(value)
            or _KERNEL_ISCSI_USERINFO_REGEX.match(value)
            or (key.lower().endswith("proxy") and _KERNEL_PROXY_USERINFO_REGEX.match(value))
        )

    def redact_field(match: re.Match[str]) -> str:
        field = match[0]
        key, sep, value = field.removeprefix('"').partition("=")
        scan_key = key.strip(" \t\n\r\v\f")
        if not sep or re.search(r"[:/?#@]", scan_key):
            scan_key, sep, value = "", "", field
        scan_value = value.strip(" \t\n\r\v\f").strip('"')
        if (
            has_userinfo(scan_key, scan_value)
            or _redact_value(scan_key, scan_value, _KERNEL_ARG_REDACT_REGEX) == REDACTED_VALUE
        ):
            return f"{key}{sep}{REDACTED_VALUE}" if sep else REDACTED_VALUE
        return field

    def redact_arg(match: re.Match[str]) -> str:
        arg = match[0]
        if quoted_lists and arg.startswith('"'):
            payload, quote, suffix = arg[1:].partition('"')
            return f'"{_redact_kernel_cmdline(payload)}{quote}{suffix}'
        opening = '"' if arg.startswith('"') else ""
        closing = '"' if opening and len(arg) > 1 and arg.endswith('"') else ""
        key, sep, value = arg.removeprefix(opening).removesuffix(closing).partition("=")
        if not sep:
            return arg
        if _KERNEL_ARG_REDACT_REGEX.search(key) or has_userinfo(key, value.lstrip('"')):
            return f"{key}={REDACTED_VALUE}"
        quoted = re.fullmatch(r'"([^"]*)("?)', value)
        fields = quoted[1] if quoted else value
        redacted = _KERNEL_FIELD_REGEX.sub(redact_field, fields)
        if redacted == REDACTED_VALUE:
            return f"{key}={REDACTED_VALUE}"
        if redacted != fields:
            if quoted:
                redacted = f'"{redacted}{quoted[2]}'
            return f"{opening}{key}={redacted}{closing}"
        if ("," in fields or "=" in fields) and _detect_secrets_flags_value(value.strip('"')):
            return f"{key}={REDACTED_VALUE}"
        return arg

    return _KERNEL_ARG_REGEX.sub(redact_arg, stdout)


def _collect_env(pattern: str, redact_pattern: str, redact: bool) -> dict[str, str]:
    regex = re.compile(pattern)
    redact_regex = re.compile(redact_pattern, re.IGNORECASE) if redact else None
    return {k: _redact_value(k, v, redact_regex) for k, v in sorted(os.environ.items()) if regex.search(k)}


@overload
def collect_report(config: CollectConfig, version: Literal[1] = 1) -> CollectReportV1: ...
@overload
def collect_report(config: CollectConfig, version: Literal[2]) -> CollectReportV2: ...
def collect_report(config: CollectConfig, version: Literal[1, 2] = 1) -> CollectReportV1 | CollectReportV2:
    """Run the selected collection and return the report in the given schema version."""
    if version not in (1, 2):
        raise ValueError(f"unsupported schema version: {version!r}")
    collected_at = datetime.now(UTC).isoformat()
    selection = {
        Realm.SYSTEM: (config.host, config.host_collect, config.host_exclude),
        Realm.NETWORK: (config.network, config.network_collect, config.network_exclude),
        Realm.CONTAINER: (
            config.container,
            config.container_collect,
            config.container_exclude,
        ),
    }
    realms = {
        realm: _collect_realm(realm, collect_list, exclude_list) if enabled else None
        for realm, (enabled, collect_list, exclude_list) in selection.items()
    }
    env = _collect_env(config.env_pattern, config.env_redact_pattern, config.redact_env) if config.env else None
    if version == 1:
        return CollectReportV1(
            collected_at=collected_at,
            env=env,
            **{realm.value: results for realm, results in realms.items()},
        )
    return CollectReportV2(
        collected_at=collected_at,
        env=env,
        **{realm.value: _realm_v2(results) if results is not None else None for realm, results in realms.items()},
    )


def collect(config: CollectConfig) -> dict:
    return collect_report(config, version=1).model_dump()


def _write_to_dir(data: dict, root: Path) -> None:
    out = root / "_cloudperf"
    out.mkdir(parents=True, exist_ok=True)
    if data.get("env") is not None:
        (out / "job_envs.json").write_text(json.dumps(data["env"], indent=2))
    for realm in ("system", "network", "container"):
        for name, run_result in (data.get(realm) or {}).items():
            d = out / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "cmdline").write_text(run_result.get("cmdline", ""))
            (d / "returncode").write_text(str(run_result.get("returncode", -1)))
            (d / "stdout").write_text(run_result.get("stdout", ""))
            (d / "stderr").write_text(run_result.get("stderr", ""))
            (d / "exception").write_text(str(run_result.get("exception") or ""))


def _append_command_section(lines: list[str], title: str, section: dict, include_stderr: bool) -> None:
    if not section:
        return
    lines.append(title)
    for name, run_result in section.items():
        lines.append(f"--- {name} ---")
        lines.append(run_result.get("stdout", "") or NO_OUTPUT)
        if include_stderr and run_result.get("stderr"):
            lines.append(f"stderr: {run_result['stderr']}")
        lines.append("")


def _append_env_section(lines: list[str], env: dict | None) -> None:
    if env is None:
        return
    lines.append("=== Env ===")
    for k, v in env.items():
        lines.append(f"{k}={v}")


def _format_text_report(data: dict) -> str:
    lines: list[str] = [f"Collected at: {data.get('collected_at', '')}", ""]
    _append_command_section(lines, "=== System (host) ===", data.get("system"), include_stderr=True)
    _append_command_section(lines, "=== Container ===", data.get("container"), include_stderr=False)
    _append_command_section(lines, "=== Network ===", data.get("network"), include_stderr=True)
    _append_env_section(lines, data.get("env"))
    return "\n".join(lines)


def _serialize(data: dict, fmt: str, compact: bool) -> str:
    serializable_data = _drop_none_exceptions(_drop_none_collectors(data))
    if fmt == "text":
        return _format_text_report(serializable_data)
    if fmt == "json":
        return json.dumps(serializable_data, indent=None if compact else 2)
    if fmt == "yaml":
        # Schema v2 YAML must load back unchanged, so its strings are not rewritten;
        # the dumper quotes the ones that can't be literal blocks.
        if serializable_data.get("version") == "2":
            yaml_data = serializable_data
        else:
            yaml_data = _prepare_for_yaml(serializable_data)
        # Emit block-style YAML mappings and multiline strings as literal blocks.
        return yaml.dump(
            yaml_data,
            Dumper=_BlockStyleSafeDumper,
            default_flow_style=False,
            allow_unicode=True,
            sort_keys=False,
        )
    raise ValueError(f"Unknown format: {fmt}")


def _looks_like_json_payload(text: str) -> bool:
    stripped = text.strip()
    return stripped.startswith(("{", "["))


def _decode_stdout_for_yaml(key: str, value):
    if key not in ("stdout", "stderr") or not isinstance(value, str):
        return _prepare_for_yaml(value)

    normalized = _normalize_multiline_output(value)

    if key == "stderr":
        return normalized

    if not _looks_like_json_payload(normalized):
        return normalized
    try:
        return json.loads(normalized)
    except json.JSONDecodeError:
        return normalized


def _normalize_multiline_output(value: str) -> str:
    # Normalize line endings and replace control characters that force quoted YAML style.
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = "".join(ch if (ch in ("\n", "\t") or ord(ch) >= 32) else " " for ch in value)

    if "\n" not in value:
        return value
    # Remove trailing spaces and tabs, and expand tabs so YAML can emit literal block style.
    lines = [line.expandtabs(8).rstrip() for line in value.split("\n")]
    return "\n".join(lines)


def _drop_none_collectors(data: dict) -> dict:
    collector_keys = {"system", "network", "container", "env"}
    return {k: v for k, v in data.items() if not (k in collector_keys and v is None)}


def _drop_none_exceptions(value):
    if isinstance(value, dict):
        return {k: _drop_none_exceptions(v) for k, v in value.items() if not (k == "exception" and v is None)}
    if isinstance(value, list):
        return [_drop_none_exceptions(v) for v in value]
    return value


def _prepare_for_yaml(value):
    """Normalize schema v1 command output for YAML and expand JSON-looking stdout."""
    if isinstance(value, dict):
        return {k: _decode_stdout_for_yaml(k, v) for k, v in value.items()}
    if isinstance(value, list):
        return [_prepare_for_yaml(v) for v in value]
    return value
