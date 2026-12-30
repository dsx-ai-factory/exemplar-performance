<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# llmb-collector

Scrape cluster and hardware info with machine-friendly report output (JSON, YAML, or formatted text).

## Install

```bash
uv sync
```

Then run with `uv run llmb-collector` or activate the venv and use the script:

```bash
source .venv/bin/activate
llmb-collector --help
```

`python -m llmb_collector` runs the same CLI, for environments where the script isn't on `PATH`.

Install optional deeper secret detection for environment sanitization:

```bash
uv sync --extra secrets
```

Subcommands:

- `llmb-collector collect ...`
- `llmb-collector list`
- `llmb-collector list host|network|container`
- `llmb-collector validate-config`
- `llmb-collector consolidate REPORT [REPORT ...]` — see [Multi-node jobs](#multi-node-jobs)

## Usage

**Host + network YAML to screen:**

```bash
llmb-collector collect --host --network --format yaml
```

**List domains and sub-collectors:**

```bash
llmb-collector list
```

**List only network domains:**

```bash
llmb-collector list network
```

**Host only (all host commands):**

```bash
llmb-collector collect --host --env --output ./results/
```

**Only CPU and GPU host domains:**

```bash
llmb-collector collect --host-collect cpu,gpu --output report.json
```

**Only network domain (separate top-level `network` group):**

```bash
llmb-collector collect --network-collect interfaces --format yaml
```

**Only InfiniBand/RDMA network commands:**

```bash
llmb-collector collect --network-collect infiniband --format yaml
```

**All host except GPU:**

```bash
llmb-collector collect --host --host-exclude gpu --output ./results/
```

**Formatted text report to file:**

```bash
llmb-collector collect --host --format text --output report.txt
```

**YAML to file (format inferred from extension):**

```bash
llmb-collector collect --host --output report.yaml
```

**Directory output (\_cloudperf/ layout for analyze compatibility):**

```bash
llmb-collector collect --host --output ./results/
```

**Container info (run inside workload container):**

```bash
llmb-collector collect --container-collect gpu --output -
```

**Schema v2 report, nested by realm and domain, with parsed output:**

```bash
llmb-collector collect --host --schema-version 2 --output report.json
```

**Validate command config:**

```bash
llmb-collector validate-config
```

## Options

- `list` — Print available domains and sub-collectors, then exit.
- `validate-config` — Report exact duplicate and near-duplicate command definitions for human review.
- `collect --host` / `collect --network` / `collect --container` / `collect --env` — Enable full host, network, container, and env collection via flags (default: all false unless overridden by env vars).
- `--host-collect` — Comma-separated host commands or domains (e.g. `cpu`, `gpu`, `memory`, `storage`, `os`, `software`) to collect as a subset. Mutually exclusive with `--host`.
- `--host-exclude` — Comma-separated host commands or domains to skip when using full host collection.
- `--network-collect` — Comma-separated network commands or domains (e.g. `interfaces`, `infiniband`) to collect as a subset. Mutually exclusive with `--network`.
- `--network-exclude` — Comma-separated network commands or domains to skip when using full network collection.
- `--container-collect` — Comma-separated container commands or domains (`gpu`, `libraries`, `runtime`) to collect as a subset. Mutually exclusive with `--container`.
- `--container-exclude` — Comma-separated container commands or domains to skip when using full container collection.
- `--output PATH` — Write to file (e.g. `report.json`), directory (e.g. `./results/`), or `-` for stdout. Omit to print to screen.
- `--format json|yaml|text` — Output format (default: json).
- `--schema-version 1|2` — Report schema (default: 1). Version 2 works with JSON and YAML output only; see [Report schema v2](#report-schema-v2).
- `--compact` / `--no-compact` — JSON indentation (YAML always uses block style).
- `--env-pattern REGEX` — Regex for env vars to include.

Environment variables `LLMB_COLLECT_HOST`, `LLMB_COLLECT_NETWORK`, `LLMB_COLLECT_CONTAINER`, `LLMB_COLLECT_ENV`, `LLMB_HOST_COLLECT`, `LLMB_HOST_EXCLUDE`, `LLMB_NETWORK_COLLECT`, `LLMB_NETWORK_EXCLUDE`, `LLMB_CONTAINER_COLLECT`, `LLMB_CONTAINER_EXCLUDE` override the corresponding flags.

If all collection toggles are false, `llmb-collector` prints a grouped help message with available commands per subject and exits without collecting data.

After writing a collection report, the CLI prints a one-line summary to stderr with the number of commands attempted, succeeded, and failed, plus the IDs of failed commands. The report on stdout remains machine-readable.

## Command Config

Command argv definitions live in YAML instead of Python code. Config files are organized by realm and domain:

```text
src/llmb_collector/commands_config/
  system/
    cpu.yaml
    gpu.yaml
    hardware.yaml
    memory.yaml
    os.yaml
    software.yaml
    storage.yaml
  network/
    interfaces.yaml
    infiniband.yaml
  container/
    gpu.yaml
    libraries.yaml
    runtime.yaml
```

A realm is the top-level collection area: `system`, `network`, or `container`. A domain is a file inside a realm, such as `cpu`, `interfaces`, or `infiniband`.

Each domain file defines globally unique command IDs:

```yaml
commands:
  lscpu:
    description: CPU topology and capabilities.
    parser: lscpu
    argv:
      - lscpu
      - --json
```

Every bundled command sets `parser:`, either to a registered parser name such as `version` or to `null` to keep stdout unparsed. `validate-config` reports parser names that are not registered. Parser results appear in [schema v2](#report-schema-v2) reports.

Profiles and CLI selectors use command IDs or domain names, not full argv. For example, `--host-collect cpu,lscpu` is resolved through the registry.

Config resolution order:

1. `LLMB_COMMANDS_DIR`, if set. This directory must contain `system/`, `network/`, and `container/`.
2. Config roots discovered through Python entry points in the `llmb` group.
3. Packaged defaults at `llmb_collector/commands_config/`.

The installed wheel includes the packaged defaults. In an editable install, edits to `src/llmb_collector/commands_config/` take effect directly; to try a modified catalog without editing it, point `LLMB_COMMANDS_DIR` at a copy.

## Built-In Commands

System domains:

- `cpu`: `lscpu`
- `gpu`: `nvidia_smi`, `nvidia_smi_topology`
- `hardware`: `lspci`
- `memory`: `free`, `numa_topology`, `page_size`, `numa_balancing`
- `storage`: `lsblk`
- `os`: `dmi`, `hostnamectl`, `lsb_release`, `os_release`, `uname`, `kernel_cmdline`, `virtualization`, `smmu_messages`
- `software`: `enroot_version`, `sinfo_version`, `slurm_topology_config`

`smmu_messages` matches `smmu|cmdqv|nvda200c` case-insensitively and excludes kernel command-line records and unknown-parameter notices. A readable log with no matches is a successful empty result. An unreadable kernel log (common in containers) is recorded as an error without stopping collection.

`kernel_cmdline` masks values of boot arguments and comma-separated sub-fields with secret-like keys (such as `api_token`, `rd.password`, or `cifspass`). When installed, `detect-secrets` scans values on a best-effort basis: values shorter than 16 characters and HTTP(S) URLs without credential-related words are skipped. Built-in key-based redaction applies even when environment collection or environment redaction is disabled.

Network domains:

- `interfaces`: `ip`, `ethtool`
- `infiniband`: `ibstat`, `ibstat_list`, `ibv_devices`, `ibv_devinfo`, `ibv_devinfo_verbose`, `rdma_link`, `rdma_dev`, `rdma_statistic`

Container domains:

- `gpu`: `container_nvidia_smi`
- `libraries`: `container_dpkg_libnccl2`
- `runtime`: `container_python3_version`

## Config Validation

Run:

```bash
llmb-collector validate-config
```

The validator reports:

- Duplicate command IDs as load errors.
- Exact duplicate argv definitions as findings.
- Similar argv definitions as findings, including reordered flags, supersets, and high-overlap argument lists.
- `parser:` names that are not registered parsers, as `unknown_parser` findings. `parser: null` means no parser and is not reported.

Findings include both command IDs, source files, and argv values. Near-duplicate findings do not block normal collection by default; they are intended for review and CI checks.

## Environment Collection

Enable environment collection with:

```bash
llmb-collector collect --env
```

The default env regex includes workload, GPU/ML, and common CI/pipeline variables, including prefixes such as `SLURM_`, `CLOUDPERF_`, `CUDA_`, `TORCH_`, `NCCL_`, `UCX_`, `NVSHMEM_`, `OMPI_`, `PMIX_`, `NVIDIA_`, `PYTHON`, `CI`, `CI_`, `GITHUB_`, `GITLAB_`, `BUILDKITE_`, `JENKINS_`, `AZURE_`, `TEAMCITY_`, `BITBUCKET_`, `DRONE_`, `CODEBUILD_`, `GITEA_`, `HARNESS_`, `VERCEL_`, and `NETLIFY_`.

Override the inclusion regex:

```bash
llmb-collector collect --env --env-pattern '^LLMB_'
```

Environment values are sanitized by default. Variables with secret-like names are emitted as `<redacted>`, for example names containing `TOKEN`, `SECRET`, `PASSWORD`, `KEY`, `CREDENTIAL`, `AUTH`, `COOKIE`, `SESSION`, `PRIVATE`, `CERT`, or `SIGNATURE`.

If installed with the `secrets` extra, `detect-secrets` is also used opportunistically to scan env values in memory:

```bash
uv sync --extra secrets
```

If `detect-secrets` is not installed, sanitization falls back to the built-in name-based redaction. Programmatic callers can customize this with `CollectConfig.env_redact_pattern` or disable it with `CollectConfig.redact_env=False`.

## Output behavior

- Disabled top-level collectors are omitted from output (no `system: null`, etc.).
- `exception` fields are omitted when no exception occurred.
- YAML output is block style and multiline command output is emitted as block scalars.
- Schema v1 YAML tidies command output for readability: tabs are expanded, trailing whitespace is removed, and JSON-looking `stdout` values (for example `lscpu --json`) are emitted as structured YAML.
- Schema v2 YAML keeps `stdout` and `stderr` exactly as the command printed them, so it loads back into `CollectReportV2` unchanged. Output that a literal block can't hold, such as text with tabs or trailing spaces, is written as a quoted string instead.

When writing to a directory, results are emitted under `_cloudperf/`:

```bash
llmb-collector collect --host --output ./results/
```

creates:

```text
./results/_cloudperf/
```

Each command gets a subdirectory containing `cmdline`, `returncode`, `stdout`, `stderr`, and `exception`.

## Report schema v2

`--schema-version 2` nests results by realm, then domain, then command ID, and adds each command's config, timing, and parsed output:

```json
{
  "version": "2",
  "collected_at": "2026-10-31T20:50:03.893253+00:00",
  "system": {
    "domains": {
      "software": {
        "commands": {
          "sinfo_version": {
            "id": "sinfo_version",
            "description": "Slurm sinfo client version.",
            "argv": ["sinfo", "--version"],
            "command": "sinfo --version",
            "exit_code": 0,
            "stdout": "slurm 23.02.5\n",
            "stderr": "",
            "started_at": "2026-10-31T20:50:03.893253+00:00",
            "duration_s": 0.004,
            "timed_out": false,
            "parsed": {
              "name": "slurm",
              "version": "23.02.5",
              "class_name": "VersionInfo",
              "class_version": 1
            },
            "parse_error": null
          }
        }
      }
    }
  },
  "env": {"SLURM_JOB_ID": "123456"}
}
```

- `exit_code` is `-1` when the command could not run; `exception` then holds the error, and `timed_out` is `true` if it exceeded the 60-second limit.
- The command's parser runs when it exits 0 with non-empty stdout. `ethtool` is also parsed after a non-zero exit, because one unreadable interface makes the whole `xargs` run exit 123. `parsed` holds the result, or stays `null` with the reason in `parse_error`. Commands with `parser: null` always have both `null`.
- Commands that have a parser run with `LC_ALL=C`, because parsers match the English output. This also applies to their `stdout` in v1. Commands with `parser: null` keep the caller's locale.
- `parsed` carries `class_name` and `class_version`, so a reader can rebuild the typed model. `class_version` changes when that model's fields change incompatibly.
- Disabled realms and `exception: null` are omitted, as in v1.

Load a v2 report back into typed models:

```python
from pathlib import Path

from llmb_collector import CollectReportV2

report = CollectReportV2.model_validate_json(Path("report.json").read_text())
sinfo = report.system.domains["software"].commands["sinfo_version"]
print(sinfo.exit_code, sinfo.parsed.version)
```

`load_parsed(data)` rebuilds a single `parsed` value from its dictionary. Collect a v2 report in-process with `collect_report(CollectConfig(...), version=2)`; `collect_report(config)` returns the v1 report model.

### Adding a parser

1. In `src/llmb_collector/parsers/<group>.py`, define a `ParsedOutput` subclass with the parsed fields, and a function that parses stdout and returns an instance of that subclass. Raise an exception when stdout can't be parsed; it becomes `parse_error`.
2. Register the function under a name in `PARSERS` in `src/llmb_collector/parsers/__init__.py`.
3. Set `parser: <name>` on the command in `src/llmb_collector/commands_config/`.
4. Add tests built from real, sanitized stdout, plus a bad-stdout case.

`ParsedOutput` subclass names must be unique. Raise the subclass's `SCHEMA_VERSION` when you rename, remove, or retype a field.

## Multi-node jobs

Run the collector on every node of a job, writing one schema v2 report per node, then combine them with `consolidate`:

```bash
# One report per node; sh -c makes each node expand its own hostname:
srun --ntasks-per-node=1 sh -c 'llmb-collector collect --host --network --env \
  --schema-version 2 --output "reports/$(hostname).json"'

# After the job:
llmb-collector consolidate reports/*.json --output job.json
```

Each node is named after its report's file name without the extension, so `reports/node01.json` becomes `node01`; two reports with the same name are an error. Inputs can be JSON or YAML (`.yaml`, `.yml`), and quoted wildcard patterns such as `'reports/*.json'` are expanded by the collector.

Inputs that aren't schema v2 collector reports (schema v1 reports, consolidated reports, unreadable or invalid files, and patterns that match nothing) are skipped, and listed with the reason in a warning on stderr after the report is written. If no input is a valid report, `consolidate` writes nothing and exits with status 2.

By default (`"layout": "shared"`), a command that gives the same result on every node is stored once under `shared`, and each node under `nodes` keeps only what differs. `--per-node` keeps every node's report body unchanged instead (`"layout": "per_node"`, `"shared": null`). A realm or `env` that was collected but came back empty stays empty rather than `null`, so it is distinct from one that wasn't collected: under `shared` when every node collected it, otherwise in the body of each node that did. In both layouts, `differing` lists the paths that differ between nodes, and `differences` says why:

```json
{
  "version": "2",
  "kind": "consolidated",
  "layout": "shared",
  "consolidated_at": "2026-11-12T20:40:00+00:00",
  "sources": {"node01": "2026-11-12T20:30:01+00:00", "node02": "2026-11-12T20:30:02+00:00"},
  "shared": {"system": {"domains": {"software": {"commands": {"sinfo_version": {"...": "..."}}}}}, "env": {"SLURM_JOB_ID": "1234"}},
  "nodes": {
    "node01": {"system": {"domains": {"os": {"commands": {"hostnamectl": {"...": "..."}}}}}, "env": {"SLURM_PROCID": "0"}},
    "node02": {"system": {"domains": {"os": {"commands": {"hostnamectl": {"...": "..."}}}}}, "env": {"SLURM_PROCID": "1"}}
  },
  "differing": ["env/SLURM_PROCID", "system/os/hostnamectl", "system/storage/lsblk"],
  "differences": {
    "env/SLURM_PROCID": ["\"0\" on node01; \"1\" on node02"],
    "system/os/hostnamectl": ["hostname: \"node01\" on node01; \"node02\" on node02"],
    "system/storage/lsblk": [
      "same devices on every node, under different names",
      "nvme2n1 is SAMSUNG MZ1L21T9HCLS-00A07 (1.7T, 2 partitions) on node01; SAMSUNG MZTL23T8HCLS-00A07 (3.5T, in raid0 md127) on node02",
      "nvme4n1 is SAMSUNG MZTL23T8HCLS-00A07 (3.5T, in raid0 md127) on node01; SAMSUNG MZ1L21T9HCLS-00A07 (1.7T, 2 partitions) on node02"
    ]
  }
}
```

Each reason groups the nodes that agree, largest group first. A command missing on some nodes is reported as not collected there. Otherwise the first difference found is reported: the exit code, timeout or start failure, then the command line, then the exception message, then `stderr` when the command failed, then the output. For parsed output, each differing top-level field is named, with its value on each node, or with a count of variants for lists and nested objects. For `lsblk`, the reasons separate disks that only have different names on some nodes from different hardware. Renamed disks matter to jobs that use a fixed `/dev` path. Different hardware is counted per disk model, size and layout. Environment variables show each node's value, shortened past 80 characters. Text values are quoted as JSON strings, so quotes and newlines in them are escaped.

Results count as the same when their command line, exit code, timeout and exception match, and their `stderr` too when the command failed, and then their `parsed` data matches, or their `stdout` when a node has no parsed data. Parsed values that change from moment to moment are ignored: memory in use from `free` (only `total` is compared), RDMA port counters, and the current PCIe generation and link width from `nvidia-smi`. The order `lsblk` lists disks in is ignored. Timing is ignored, and shared results drop `started_at` and `duration_s`. A shared result matched on parsed data keeps the first node's `stdout`, in node name order. Environment variables are compared one by one. A command or variable missing on some nodes counts as differing.

`consolidate` writes JSON or YAML to stdout or to a `.json`, `.yaml` or `.yml` file given with `--output`; `--no-compact` indents JSON.

## Python Integration

The package exposes a runnable provider through the `llmb` Python entry point group:

```toml
[project.entry-points.llmb]
collector = "llmb_collector.provider:get_provider"
commands_config = "llmb_collector.command_loader:get_packaged_commands_config"
```

Another app can discover and run collection:

```python
from importlib.metadata import entry_points

provider = entry_points(group="llmb")["collector"].load()()
data = provider.collect(host=True, network=False, container=False, env=False)
```

The provider object provides:

- `commands_config()` — Return the bundled command config root.
- `command_registry()` — Load this package's command registry.
- `collect(config=None, **overrides)` — Run collection and return a Python dictionary.

The `commands_config` entry point is a lower-level config-only hook for tools that want to inspect or load the packaged YAML catalog without running collection.

This `llmb` group is the `llmb-collector`-aware integration path — callers know the shape of the provider class. For cross-tool consumers that want to stay decoupled from `llmb-collector` entirely, see the [Capability registry](#capability-registry) below.

## Capability registry

For consumers that want to stay decoupled from `llmb-collector` entirely, the same features are advertised as named capabilities under the neutral `llmb_capabilities` entry-point group (shared with `llmb-auth` and any other producer). The group name, the `Capability` shape, and each capability's `invoke` signature are the only contract; neither side imports the other, and any producer can register additional providers for the same capability names.

`Capability` and the `system.collect` / `system.commands-config` name constants are defined by the bundled [`llmb-capabilities`](../llmb_capabilities/) contract package, giving every producer and consumer one shared definition of the entry-point group name, the `Capability` shape, and each capability's supported `version` ceiling. `llmb_collector.capabilities` re-exports `Capability`, so embedders don't need a direct `llmb-capabilities` import just to type-hint against it.

`llmb-collector` ships two capabilities:

| `name`                   | `version` | `invoke(...)` returns | Purpose                                                                                                                                                                                                                                                                                                                               |
| ------------------------ | --------- | --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `system.collect`         | 1         | `dict`                | `invoke(ns, *, prefix=None, config=None)` — a JSON-serializable collection dict. With `config=None` all collectors (host, network, container, env) run with packaged defaults and env redaction on; pass an explicit `llmb_collector.collect.CollectConfig` to narrow scope or tweak knobs. Runs commands in-process (no temp files). |
| `system.commands-config` | 1         | `Traversable`         | `invoke(ns, *, prefix=None)` — the packaged `commands_config` tree as an `importlib.resources` `Traversable`. Consumers that only need the on-disk path can read `metadata["commands_config_path"]` without invoking.                                                                                                                 |

Each `Capability` carries `name`, `version`, `invoke`, an optional `add_arguments(parser, prefix=None)` that contributes the flags the capability needs, `metadata` (always including `{"provider": "llmb-collector"}`; `system.commands-config` also exposes `commands_config_path` so consumers can introspect the packaged catalog without invoking), and `args_model` (`None` for both, since they're Namespace-first rather than model-first — see `llmb-capabilities`' README for the model-first alternative used by other producers). Both capabilities currently set `add_arguments=None` because they take no CLI flags. A consumer discovers, then invokes:

```python
import argparse
from importlib.metadata import entry_points

WANT = "system.collect"

caps = [c for ep in entry_points(group="llmb_capabilities") for c in ep.load() if c.name == WANT]
if not caps:
    raise RuntimeError(f"No provider found for capability: {WANT}")

parser = argparse.ArgumentParser(prog="my-tool")
for cap in caps:
    if cap.add_arguments is not None:
        cap.add_arguments(parser, prefix=cap.metadata.get("provider"))
args = parser.parse_args()

cap = caps[0]
data = cap.invoke(args, prefix=cap.metadata.get("provider"))
```

When several plugins advertise the same capability `name`, disambiguate on `metadata["provider"]` (it also makes a natural per-provider flag prefix, avoiding collisions).

`CAPABILITIES` and `Capability` are re-exported at the package top level for in-process callers that don't need entry-point discovery:

```python
from llmb_collector import CAPABILITIES, Capability
```

## Development

Run tests:

```bash
uv run pytest
```

Build the package:

```bash
uv build
```

## Releasing

Version bumps, `CHANGELOG.md`, git tags, and GitLab Release notes are handled by [python-semantic-release](https://python-semantic-release.readthedocs.io/) on merge to `main`. See [docs/releasing.md](docs/releasing.md) for the commit-prefix rules, manual CI jobs (`Release`, `Publish to Artifactory`), and troubleshooting.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow and Developer Certificate of Origin requirements. Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md). Report vulnerabilities privately by following [SECURITY.md](SECURITY.md).

## License

This project is licensed under the Apache License, Version 2.0. See `LICENSE` for the full license text and `THIRD_PARTY_NOTICES` for dependency attributions.
