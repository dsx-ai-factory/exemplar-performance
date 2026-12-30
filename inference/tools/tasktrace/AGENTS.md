# TaskTrace Agent Guide

## Requirements

- Use Linux for replay and profiling workflows.
- Use Rust and Cargo 1.75 or newer to build the native executable.
- Use [`uv`](https://docs.astral.sh/uv/) to run the public command from a checkout and to manage the optional Python test environment.
- Install Docker, Enroot, cgroup, scheduler-tracing, or PMU prerequisites only when the requested workflow needs them; see `README.md` for their capability and privilege boundaries.

## Installation and Quick Start

For a fresh checkout of the public monorepo:

```bash
git clone https://github.com/dsx-ai-factory/exemplar-performance.git
cd exemplar-performance/inference/tools/tasktrace
uv run tasktrace --help
```

Use `uv run tasktrace`; do not invoke Python modules as an alternate public CLI. From a checkout, `uv run` uses the Maturin build backend in `pyproject.toml` to build and expose the native Rust executable on first use. Inspect a command group with `uv run tasktrace <group> --help`, and build the native executable directly with `cargo build --release --locked` when needed.

## Scope and Source of Truth

- The shipped runtime is the Rust binary declared in `Cargo.toml` and dispatched from `src/main.rs`.
- Implement public behavior in `src/`. Do not add a Python command shim, production fallback, or duplicate root-level CLI.
- `offline_replayer/` is included in the Python distribution as a compatibility and differential-test oracle. The public `tasktrace` command does not import it. Change it only when maintaining an intentional parity contract or its tests.
- The nested `offline_replayer/measurement/AGENTS.md` applies only when editing that oracle subtree; it does not define the production implementation path.
- Preserve the public `replay`, `profile`, `run`, and `report` command groups unless the task explicitly includes a migration.
- Read `README.md` for supported workflows and measurement contracts. Use `docs/` for focused supporting procedures that are too detailed for the README.

## Product Boundaries

- Replay executes recorded tool work without calling a model.
- Replay does not rerun the original benchmark verifier. Recorded rewards, command outcomes, and output comparisons are provenance or fidelity evidence, not fresh task validation.
- Keep replay fidelity, task correctness, measurement validity, and performance results as separate gates.
- Execute only trusted trajectories and commands. Do not weaken path, network, workspace, image, or output-directory safety checks.
- Reject unsupported or ambiguous work according to the format contract. Never silently convert missing or invalid evidence into success or zero.
- Preserve controller, source, image, runtime, pacing, environment, network, allocation, timing, cleanup, and validation provenance in reports.

## Project Structure

- `src/main.rs`: public command tree, help, and dispatch.
- `src/transcript_replay.rs`, `src/atif_replay.rs`, `src/trace_replay.rs`: input-format replay.
- `src/transcript_profile.rs`, `src/atif_profile.rs`, `src/trace_profile.rs`, `src/profile_pipeline.rs`: replay-to-profile adapters and coordinated profiling.
- `src/profile_container.rs`, `src/current_profile.rs`, `src/existing_container.rs`, `src/enroot_runtime.rs`, `src/openshell_runtime.rs`: measured runtime execution and lifecycle.
- `src/openshell_managed.rs`: the default private OpenShell gateway. The process that starts it owns and stops it; child profiles reuse it through `TASKTRACE_OPENSHELL_CLI`.
- `src/scheduler_bcc.rs`, `src/scheduler_perf.rs`, `src/proc_stat.rs`, `src/hardware_perf.rs`, `src/process_bpf_reports.rs`: measurement backends.
- `src/network_policy.rs`, `src/network_enforcement.rs`, `src/network_proxy.rs`, `src/enroot_network.rs`: network policy and enforcement.
- `src/run_spec.rs`, `src/run_execute.rs`, `src/run_host.rs`: `tasktrace-run.v1`, `tasktrace-run.v2`, and `tasktrace-run.v3` manifest validation, resolution, execution, and host coordination.
- `src/report_sets.rs` and the other reporting modules: analysis, catalogs, evidence views, and rendered output.
- `tests/`: Rust CLI, parity, native, Docker, Enroot, and privileged integration tests.
- `offline_replayer/`: packaged Python compatibility and differential-test oracle; it is not the public runtime path.
- `docs/`: focused supporting procedures that are too detailed for the README.

## Change Routing

- Add or change a public command in `src/main.rs` and the responsible Rust module; verify the affected subgroup help.
- Put transcript, ATIF, or finalized-trace interpretation in the corresponding `*_replay.rs` module. Keep source-format logic out of runtime collectors.
- Put container lifecycle and cgroup behavior in the relevant runtime/profile module. Do not make replay adapters own sandbox lifecycle.
- Put scheduler, PMU, process, memory, or host-context collection in its measurement backend and feed standard report/evidence structures.
- Put `tasktrace-run.v1`, `tasktrace-run.v2`, and `tasktrace-run.v3` manifest rules and batch scheduling in `run_spec.rs`, `run_execute.rs`, or `run_host.rs`.
- Put result interpretation and rendering in reporting modules. Reporting must not rerun the workload.
- Do not introduce a second campaign, matrix, fleet, assignment, or recommendation abstraction around the YAML runner.

## Measurement Invariants

- Report logical CPUs unless a field explicitly states otherwise.
- Primary average CPU is task-cgroup CPU seconds divided by the validated measured wall interval.
- A quota, cpuset, affinity, `nproc`, `make -j`, or YAML CPU list describes capacity or requested parallelism; it is not observed CPU use.
- Keep containment, exclusivity, and utilization distinct. Affinity proves neither exclusive ownership nor actual use.
- Treat `/proc/stat` as sampled host or allocation context. Never report it as task-scoped average CPU or peak concurrency.
- Report scheduler peak and distributions only when structural checks pass and scheduler runtime reconciles with cgroup CPU within the declared tolerance.
- Missing events, state anomalies, surviving descendants, changed scope, or failed cleanup invalidate scheduler-concurrency results.
- Treat cgroup CPU, cgroup memory, and scheduler concurrency as resource profilers; process tracing as software profiling; and PMU collection as hardware profiling. Profile sets are selection presets.
- Label intrusive profiling separately from clean resource comparisons.
- Native Enroot is wall-time-only. Do not infer CPU use from `taskset` or affinity.
- OpenShell CPU is the sandbox workload container's cgroup between host snapshots around one `openshell sandbox exec`; keep supervisor CPU out of task CPU and keep survivor, cleanup, and download checks fail-closed.
- Current-container profiling requires a fresh, exclusive task sandbox. Keep cgroup, allocation, affinity, process-scope, and descendant checks fail-closed.
- In current mode, `--allocated-cpus` is a reporting denominator, not enforcement. Preserve the observed quota, cpuset, and affinity.
- Current mode cannot establish portable image identity; require callers to retain the immutable image digest and pod manifest externally.

## Timing, Scaling, and Comparison Invariants

- Define the measured boundary before implementing or reporting an experiment: replay-command time, lifecycle-inclusive capacity, or end-to-end service throughput.
- Use one monotonic clock domain for compared task and wave boundaries. Retain raw timestamps, clock identity, resolution, and containment validation.
- Concurrent submission is not proof of concurrent execution. Retain measured start/end windows and calculate achieved overlap.
- Keep controller CPUs separate from worker CPUs when the experiment requires controlled worker capacity, and disclose unaccounted daemon or kernel work.
- Preserve pacing as comparison identity. `recorded`, `llm-gaps`, and `unpaced` are different workloads.
- Require complete teardown and verify that no descendant process or owned sandbox survives an attempt or wave.
- Use immutable trajectories and images for same-ISA comparisons. For cross-ISA runs, pin equivalent source and toolchain inputs and disclose every runtime or image divergence.
- Do not generalize from one wave. Keep allocation repetitions independent and report spread and uncertainty for performance claims.
- Invalid replay, timing, enforcement, overlap, provenance, or cleanup evidence may be retained diagnostically but must not contribute to headline results.

## Documentation Rules

- Keep `README.md` focused on orientation, supported workflows, quick start, primary commands, outputs, measurement semantics, and limitations.
- Put exhaustive setup, schema fields, algorithms, validation procedures, and dated experiment evidence in `docs/` and link to them from the README.
- Keep examples runnable and consistent with the current CLI help.
- Do not add internal repository URLs, Jira references, private hostnames, credentials, inaccessible artifact paths, or claims based only on local unpublished evidence to public-facing documentation.
- Qualify runtime- or format-specific capabilities; do not imply that every profiler works with every runtime.

## Running Tests and Validation

- Inspect `git status` before editing and preserve unrelated user changes.
- Run focused Rust tests for every changed production module with `cargo test --release --locked <test-name-or-filter>`.
- For substantive Rust changes, run:
  - `cargo fmt --check`
  - `cargo test --release --locked`
- When the Python oracle or parity boundary changes, also run:
  - `uv run --extra test python -m pytest -q`
- Verify affected CLI leaves with `uv run tasktrace ... --help`.
- Run real Docker coverage for container lifecycle, cgroup, image, network, existing-container, or parallel-execution changes.
- Run a real allocation test for Enroot behavior.
- Run approved root-capable tests for BCC, `perf`, PMU, or other privileged instrumentation changes; mocks do not establish kernel capability.
- Keep generated reports, images, logs, and proof artifacts outside Git, preferably under `/tmp`.
- Run `git diff --check`. Do not modify `Cargo.lock` or `uv.lock` unless the change intentionally updates dependencies.
