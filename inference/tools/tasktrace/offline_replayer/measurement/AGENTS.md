# Measurement Contributor Guide

This subtree owns one measured execution and profiler collection. Keep a new profiler independent of replay source formats and run orchestration.

Profiler families are resource (cgroup CPU, cgroup memory, scheduler), software (process execution), and hardware (PMU). `cpu-average`, `cpu-peak`, `memory-detail`, `cpu-compare`, `software-deep`, and `hardware-deep` are selection presets, not the taxonomy. Do not put cgroup memory under the hardware family: it is kernel resource accounting, while DRAM or memory-controller PMU evidence would be hardware.

## Minimal Reading Path For A New Profiler

Read only these pieces first:

1. `coordinator.py`: profiler descriptor, lifecycle hooks, registry, and measurement-domain invalidation contracts.
2. `evidence.py`: the standard scalar, event, interval, sample, counter, and aggregate record shapes.
3. The single existing profiler most similar to the new one.
4. In `container_coordinator.py`, locate the existing profiler registration and attachment points with `rg`; do not read the whole file by default.
5. One focused test for the chosen example profiler.

The generic unified renderer consumes standard evidence shapes. Do not modify replay adapters, the runtime loop, or `reporting/unified_view.py` unless the new profiler exposes a genuinely new contract that existing record shapes cannot represent.

## Do Not Load By Default

- Unrelated adapter, sequential run executor, and test modules.
- Memory-allocation recommendation or repeated-limit policy; the product contract here ends at measured peak, limit, observed margin, timeline, pressure, swap, events, and ancestor evidence.
- Full historical architecture or measured-results sections when the task is a scoped implementation change.

Read those only when the requested change explicitly affects their contract.

## Required Boundaries

- Profilers observe one coordinator-owned execution; they never launch or replay the workload themselves.
- Timed evidence declares its source clock and mapping. Unalignable evidence remains explicit rather than receiving an invented timestamp.
- Intrusive profilers declare every measurement domain they perturb.
- Missing, unsupported, dropped, or invalid evidence fails closed and remains visible in the bundle.
- Add focused unit/integration coverage first; run real Docker or privileged E2E only when the profiler's attachment mechanism requires it.
