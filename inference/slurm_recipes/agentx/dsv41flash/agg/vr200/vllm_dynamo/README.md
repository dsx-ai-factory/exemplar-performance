# DeepSeek-V4.1-Flash AgentX TP8 on VR200

Run an Agentx-style aggregated Dynamo + vLLM config across two VR200 nodes (8 GPUs) in the same NVLink domain. Each submission starts a fresh server and measures one concurrency point. This is not yet tuned for peak performance.

## Installation

Follow the [LLMB installation guide](../../../../../../../README.md#quick-start-guide), run `./install.sh`, and select `inference_dsv41flash_agentx_agg_vr200` for a VR200 Slurm cluster (four GPUs per node). The cluster needs Pyxis/Enroot container support, and shared storage.

[metadata.yaml](metadata.yaml) pins the serving image digest, model and dataset revisions, and srt-slurm checkout. Check that file for the specific pinned versions.

## Run

From `$LLMB_INSTALL`, submit concurrency 1 with the default recipe:

```bash
./llmb-run submit -w inference_dsv41flash_agentx_agg_vr200 -s 552b --dtype mxfp4 --scale 8
```

For C4 or C8, set `RUN_CONF_AGENTX_RECIPE` to the corresponding relative recipe location. For example:

```bash
RUN_CONF_AGENTX_RECIPE=recipes/dsv41flash-agentx-agg-vr200-c4.yaml \
  ./llmb-run submit -w inference_dsv41flash_agentx_agg_vr200 -s 552b --dtype mxfp4 --scale 8
```

| Concurrency and server sequence cap | Recipe                                            |
| ----------------------------------: | ------------------------------------------------- |
|                                   1 | [C1](recipes/dsv41flash-agentx-agg-vr200-c1.yaml) |
|                                   4 | [C4](recipes/dsv41flash-agentx-agg-vr200-c4.yaml) |
|                                   8 | [C8](recipes/dsv41flash-agentx-agg-vr200-c8.yaml) |

## Artifacts and troubleshooting

The installed workload is under `$LLMB_INSTALL/workloads/inference_dsv41flash_agentx_agg_vr200`.

LLMB prints the job ID and work directory at submission. Experiments are under the installed workload's `experiments/` directory. The job's `logs/` directory contains the orchestration log `sweep_*.log`, main benchmark log `benchmark.out`, the serving logs, and raw exports under `agentx/aiperf_artifacts/`.

Use `./llmb-run jobs` to check progress. Inspect the orchestration log for package-download or engine-startup failures.

When installing, setup sets `use_segment_sbatch_directive: True` in the `srt-slurm/srtslurm.yaml` file in the workload directory, so Slurm allocates both nodes in the same NVLink domain. If the site lacks Slurm segment support, set the option to `False` and use a different method to control node placement.

Each recipe requests 352 CPUs per task. Some clusters may not have this number of Cores available. If that is the case, you must change the line `sbatch_directives.cpus-per-task` in the recipe to match the actual number.

The `recipes` files also set the default Slurm time limit `slurm.time_limit: '3:00:00'`, which should be more than enough, but can be changed if needed.
