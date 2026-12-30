# Run metadata

This describes the schema emitted by current `llmb-run` versions. `llmb-run` writes a `llmb-config_<id>.yaml` file alongside run artifacts, recording workload, submission, and execution metadata for tracking, debugging, and later analysis. Most users do not need to inspect or edit it.

## Layout

| Section or field        | Contents                                                                                               |
| ----------------------- | ------------------------------------------------------------------------------------------------------ |
| `schema_version`        | Metadata format identifier, independent of the cluster configuration's version.                        |
| `execution_target`      | Whether the run was submitted to Slurm or Kubernetes.                                                  |
| `run`                   | Run identifiers, submission details, GPU scale/type, profiling, local paths, and invocation overrides. |
| `workload`              | Workload type, framework, model, dtype, benchmark options, and version metadata.                       |
| `cluster`               | Cluster name and available NVLink topology information.                                                |
| `slurm` or `kubernetes` | Settings specific to the selected execution target. Only the applicable section is present.            |
| `containers`            | Recipe-declared container image references.                                                            |

## Run

- `id` identifies this LLMB run; `experiment_id` is a separate configuration/experiment identifier and can be unavailable.
- `user`, `submitted_at`, and `launcher_type` record who submitted the run, when, and the recipe's launcher designation. Submission time is expressed in UTC, for example `"2026-11-12T10:00:00Z"`; it is not job start time.
- `scale` is the total GPU count. `gpu_type` identifies the hardware selected for this run, not every GPU type available in the cluster. `gpus_per_node` is included only for an explicit override.
- `profile_enabled` records the profiling option. `env_overrides` and `mbridge_args` retain invocation details.
- `llmb_install` and `llmb_repo` are paths on the submission machine, not necessarily paths inside the workload containers.

## Workload

- `type` and `framework` identify the benchmark and its implementation.
- `model.name`, `model.size`, and `dtype` retain the recipe's model and precision selections.
- `model.overrides` records explicit legacy model-parameter overrides. Whether they are honored depends on the recipe; these are not resolved model parameters.
- `synthetic_dataset`, `proxy`, and `strong_scaling` describe benchmark options.
- `llmb_version` records the LLMB release. `fw_version` retains the existing image-reference-derived value; it is not necessarily the installed framework/package version.

## Cluster

- `name` identifies the cluster. It is included when the cluster name is configured or detected.
- `nvl_domain` is the maximum NVLink domain size, in GPUs, for the installed product/system configuration. It is not the cluster's total GPU count or this run's scale.
- `nvl_block_sizes` records available topology block sizes in nodes. For example, an NVL576 system can report `nvl_domain: 576` and `nvl_block_sizes: [144, 18]`.

Topology fields are omitted when unavailable. Their presence does not imply runtime topology discovery on Kubernetes.

## Containers and execution settings

`containers.images` lists images declared by the recipe, preserving their order. A launch script can select a different runtime image, so this is not a verified inventory of running containers.

The `slurm` section records the native job ID, account, and configured GPU/CPU partitions. The `kubernetes` section records the namespace and available submission settings, such as a workload reference, node selector, gang scheduler, timeout, workdir PVC, and secret references. Secret contents are not recorded.

These fields can be useful for debugging or future analysis even when a current results processor does not use them.

## Examples

- [Slurm metadata](examples/llmb-config-v2-slurm.yaml)
- [Kubernetes metadata](examples/llmb-config-v2-kubernetes.yaml)

The examples illustrate the layout; they are not generated benchmark results.
