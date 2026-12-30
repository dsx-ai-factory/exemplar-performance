# AGENTS.md

These instructions apply to the entire repository. Keep this file focused on how an agent should change and validate the code. User-facing setup, tutorials, CLI examples, and limitations belong in `README.md`; metric definitions belong in `docs/metrics.md`; script usage belongs in `scripts/README.md`.

`CLAUDE.md` imports this file. Keep repository-wide rules here, and use a nested `AGENTS.md` only when a subtree needs genuinely different or additional instructions.

## Project overview

TaskTrace-capture is a Python 3.12+ command-line tool that runs Harbor agent benchmarks at multiple concurrency levels and records timing, host telemetry, inference metrics, trial outcomes, and reports.

The package is under `tasktrace_capture/`, tests are under `tests/`, and dependencies are managed with `uv` through `pyproject.toml` and `uv.lock`.

## Working agreements

- Read the relevant implementation and tests before editing; do not infer behavior from old comments or examples.
- Keep changes scoped. Do not rewrite unrelated code or documentation.
- Preserve the two-line SPDX copyright and Apache-2.0 license headers used by source and test files.
- Do not edit generated sweep output under `jobs/` or commit local runtime artifacts.
- Never put API keys, endpoint credentials, internal hostnames, or other secrets in code, tests, fixtures, examples, logs, or commits.
- Treat `README.md` and `docs/metrics.md` as behavior contracts. Update the appropriate document when a user-visible command, output field, limitation, or metric changes.
- Avoid duplicating long explanations in this file. Add a short instruction and point to the canonical document or test instead.

## Setup and commands

Install the project and development dependencies:

```bash
uv sync
```

Useful local checks:

```bash
uv run tasktrace-capture --help
uv run pytest tests/ -q
git diff --check
```

Run the smallest relevant test set while iterating, then run the full suite before finishing a cross-cutting change. End-to-end runtime smoke tests require external runtimes and credentials; run them only when the environment is configured for them. Do not invent credentials or weaken tests to make an environment-dependent check pass.

This repository does not currently configure a formatter, linter, or static type checker in `pyproject.toml`. Do not claim those checks passed unless you actually configured and ran them as part of the requested change.

## Test routing

- CLI parsing, preflight, and orchestration: `tests/test_cli.py`, `tests/test_cli_runtime.py`, and `tests/test_orchestration.py`.
- YAML experiment configuration: `tests/test_config_loader.py` and the config-related cases in `tests/test_cli.py`.
- Harbor execution and trial parsing: `tests/test_runner.py` and `tests/test_runner_runtime.py`.
- Reports, telemetry, inference metrics, and plots: `tests/test_report.py`, `tests/test_node_telemetry.py`, `tests/test_inference.py`, `tests/test_plots.py`, `tests/test_live_cpu_profile.py`, and `tests/test_shell_capture.py`.
- Shared runtime behavior: `tests/test_runtimes.py` and `tests/test_shared.py`.
- Enroot: `tests/test_enroot.py`.
- Docker: `tests/test_docker_env.py`.
- OpenSandbox: `tests/test_opensandbox.py`.
- OpenShell: `tests/test_openshell*.py`.
- Current container: `tests/test_current_env.py`.
- Apptainer: `tests/test_apptainer*.py` and `tests/test_harbor_singularity.py`.

When behavior changes, add or update a regression test that would have failed before the change. Prefer deterministic unit tests with temporary directories and mocked external processes. Do not require Docker, Enroot, Apptainer, Slurm, a live inference endpoint, or network access in the normal unit-test suite.

## Architecture boundaries

- `tasktrace_capture/cli.py` owns argument parsing, validation, sweep orchestration, and report assembly. Keep CLI validation close to argument handling.
- `tasktrace_capture/runner.py` owns Harbor subprocess execution, monitoring, and parsing trial artifacts. Keep runtime-specific mechanics out of it when the runtime plug-in can own them.
- `tasktrace_capture/monitor.py`, `node_telemetry.py`, `inference_metrics.py`, `live_cpu_profile.py`, and `shell_capture.py` own measurement collection.
- `tasktrace_capture/models.py` defines the typed report and timing structures. Preserve optional values when a metric is unavailable; do not silently turn missing data into zero.
- `tasktrace_capture/runtimes/__init__.py` is the central registry for supported runtimes, Harbor import paths, preflight checks, and cleanup dispatch.
- `tasktrace_capture/runtimes/_shared.py` contains behavior shared by runtime plug-ins, including the startup barrier, environment forwarding, API-key rotation, and the Claude Code binary cache.
- `tasktrace_capture/enroot_env.py`, `docker_env.py`, `apptainer_env.py`, `opensandbox_env.py`, and `openshell_env.py` are Harbor environment adapters. Keep their public import paths stable because the CLI passes them to Harbor.
- `tasktrace_capture/openshell/client.py` is the Harbor-free `openshell` CLI client that the registry and monitor use outside the Harbor subprocess; the adapter's image and policy code lives beside it in `tasktrace_capture/openshell/`. `openshell/managed.py` runs the default private gateway: the CLI process starts it before preflight and routes every `openshell` call to it by setting `TASKTRACE_CAPTURE_OPENSHELL_BIN` to a wrapper script.
- `tasktrace_capture/apptainer_env.py` is the stable facade for the modular implementation in `tasktrace_capture/apptainer/`. The allowed internal dependency graph is enforced by `tests/test_apptainer_architecture.py`; update that graph deliberately rather than introducing an accidental back-edge.

## Behavioral invariants

### CLI and configuration

- YAML mode is exclusive: when `--config` is used, experiment-definition CLI flags are rejected. Only the explicitly allowed operational flags may accompany it. Keep `config_loader.ALLOWED_KEYS`, parser destinations, validation, tests, and README examples synchronized when adding or renaming an option.
- `--prompt`, `--prompt-file`, task selection, and dataset selection have deliberate mutual-exclusion rules. Preserve those rules and their error coverage.
- Supported runtimes are `enroot`, `docker`, `apptainer`, `opensandbox`, `openshell`, and `current`. Adding a runtime requires registry, preflight, cleanup, adapter, CLI, and test updates.
- Agent validation has three outcomes: validated agents proceed, explicitly unsupported agents fail, and other Harbor agents warn because timing attribution may be unavailable. Do not relax these gates without tests and evidence that telemetry remains correct.

### Metrics and reports

- `docs/metrics.md` is the canonical definition of report fields and calculations. Read it before changing collection, aggregation, serialization, or report wording.
- LLM time is client-observed service wait time; it can include network and provider queue latency. Tool time is the remaining agent wall time. Do not describe these as literal GPU-active and CPU-active time.
- Do not interpret the legacy unsupported-agent fallback—zero LLM-service time and the full agent wall time in the tool-side bucket—as measured tool activity. If changing that fallback, update the implementation, tests, and `docs/metrics.md` together.
- Survival/completion and verifier reward measure different things. Preserve that distinction in models, calculations, and report labels.
- Treat existing JSON field names and value shapes as compatibility surfaces. If a schema change is necessary, update models, report generation, plots, tests, and `docs/metrics.md` together.

### Runtime safety

- Enroot does not provide PID namespaces. Never use broad process-kill patterns such as `kill -9 -1`; preserve targeted, invocation-scoped cleanup.
- Preserve per-trial home isolation. Runtime setup must not write task or agent state into the developer's real home directory.
- Enroot imports the Dockerfile base image and handles `WORKDIR` through adapter logic; do not assume it executes arbitrary `RUN` or `COPY` directives.
- The startup barrier is shared, module-level asyncio state inside the Harbor subprocess. Changes to agent-command detection or barrier counts require shared-runtime and runner regression tests.
- Docker, Enroot, Apptainer, OpenSandbox, and OpenShell have different image, GPU, networking, and cleanup capabilities. Do not generalize behavior verified on one runtime to the others.
- Apptainer execution requires native-architecture SIF images and node-local writable state. Preserve preflight checks instead of allowing failures later in a trial.
- Cleanup must be scoped to resources created by the current invocation. Never remove all host containers, networks, caches, or runtime state as a fallback.
- Each invocation has one owner id (`runtimes.new_invocation_owner()`). Host-side code takes it as an `owner` argument; only the Harbor subprocess reads it, from `runtimes.OWNER_ENV`. Do not add per-runtime owner variables.

## Dependency changes

- Keep `pyproject.toml` and `uv.lock` synchronized.
- Harbor is pinned to an exact Git commit. Treat a pin change as an integration change: run the runtime, shared, Docker, Enroot, and Apptainer test groups before the full suite.
- The default Claude Code version and shared-cache behavior live in `tasktrace_capture/runtimes/_shared.py`. When changing the pin, update cache/preflight tests and ensure stale-cache handling remains explicit.
- Do not add a production dependency when the standard library or an existing dependency is sufficient. Explain the need for any new dependency in the change summary.

## Documentation rules

- `README.md`: user-facing purpose, supported configurations, installation, commands, runtime guidance, output examples, and current limitations.
- `docs/metrics.md`: metric fields, formulas, measurement scope, and interpretation.
- `scripts/README.md`: utility-script purpose and usage.
- `AGENTS.md`: durable instructions for coding agents. Do not add release notes, debugging transcripts, dated experiment results, exhaustive CLI examples, or duplicate manuals.
- Keep `CLAUDE.md` as the `@AGENTS.md` import unless the repository intentionally adopts a different Claude Code instruction strategy.

## Completion checklist

Before handing off a change:

1. Review the diff for unrelated edits, generated files, credentials, and stale comments.
2. Run the targeted tests for every affected area.
3. Run `uv run pytest tests/ -q` for cross-cutting changes or explain why it could not run.
4. Run `git diff --check`.
5. Update the canonical user or metric documentation when behavior changed.
6. Report exactly which checks ran and any environment-dependent checks that did not run.
