# DeepSeek-V4.1-Flash AgentX disaggregated serving on GB300

Run AgentX-style benchmark with DeepSeek V4.1 on GB300 at concurrency 6600 against a disagg Dynamo+VLLM config with 7xDEP2 prefill workers and one DEP16 decode worker.

| Setting                    | Value                                                               |
| -------------------------- | ------------------------------------------------------------------- |
| LLMB workload              | `inference_dsv41flash_agentx_disagg_gb300`                          |
| Model size / dtype / scale | `552b` / `mxfp4` / `32`                                             |
| Model                      | `deepseek-ai/DeepSeek-V4.1-Flash`                                   |
| Prefill                    | Seven 2-GPU workers across four nodes; TP1, DP2, expert parallelism |
| Decode                     | One 16-GPU group across four nodes; TP1, DP16, expert parallelism   |
| Frontend and client        | Share one additional dedicated node                                 |
| Concurrency                | 6600                                                                |
| Replay                     | 3600 seconds, seed 42, ten warmup requests per lane                 |
| Dataset                    | Full, uncapped `semianalysisai/cc-traces-weka-062126` corpus        |
| Recipe override            | `RUN_CONF_AGENTX_RECIPE`                                            |

**Submit with `--scale 32`.** LLMB counts the capacity of the eight 4-GPU engine nodes even though the engines occupy 30 GPUs. Srt-slurm adds a ninth node for the frontend and client, so the complete allocation requests nine nodes with four GPUs each (36 allocated GPUs).

## Installation

Follow the [LLMB installation guide](../../../../../../../README.md#quick-start-guide), run `./install.sh`, and select `inference_dsv41flash_agentx_disagg_gb300` for a GB300 Slurm cluster (four GPUs per node). The cluster needs Pyxis/Enroot container support, shared storage, and working multi-node NCCL/MNNVL and NIXL/UCX communication.

[metadata.yaml](metadata.yaml) pins the serving image digest, model and dataset revisions, and srt-slurm checkout. Check that file for the specific pinned versions.

Compute nodes require network access at job startup. srt-slurm stages and installs Dynamo `1.6.0.dev20261010`; [run.sh](run.sh) creates an isolated Python 3.11 environment and installs `agentx-harness==1.0.14` and `datasets==5.1.0`. Python/package downloads are online. The benchmark uses the installed tokenizer and prepared dataset cache with Hugging Face offline mode enabled.

## Run

From the LLMB installation directory, submit the concurrency-6600 recipe explicitly:

```bash
cd "$LLMB_INSTALL"
RUN_CONF_AGENTX_RECIPE=recipes/dsv41flash-agentx-disagg-gb300-c6600.yaml \
./llmb-run submit \
  -w inference_dsv41flash_agentx_disagg_gb300 \
  -s 552b --dtype mxfp4 --scale 32
```

`RUN_CONF_AGENTX_RECIPE` is optional; [recipes/dsv41flash-agentx-disagg-gb300-c6600.yaml](recipes/dsv41flash-agentx-disagg-gb300-c6600.yaml) is the default when no recipe override is configured. The override path is relative to this workload directory (available after installation under `$LLMB_INSTALL/llmb_repo/inference/slurm_recipes/agentx/dsv41flash/disagg/gb300/vllm_dynamo`).

The recipe uses Dspark speculation, NIXL push transfers, prefill CPU KV offloading, a 14-GPU Engram peer group, decode EPLB, and concurrency-specific graph and batching settings. The Engram peer store is under the job's `/logs/engram-peers/store` mount. Dynamo uses session-header affinity and a decode worker-selection policy.

## Artifacts and troubleshooting

The installed workload lives at `$LLMB_INSTALL/workloads/inference_dsv41flash_agentx_disagg_gb300`. Model files are under `model/`, dataset snapshots under `dataset/`, and the prepared cache under `hf-cache/`.

LLMB prints the job ID and work directory at submission. Experiments are under the installed workload's `experiments/` directory. Inside the job's `logs/` directory, find the orchestration log `sweep_*.log`, main benchmark log `benchmark.out`, the serving logs, and raw exports under `agentx/aiperf_artifacts/`.

Use `./llmb-run jobs` and `squeue --me` to check progress. Inspect the orchestration log for package-download or engine-startup failures.

The `setup.sh` script adds the option `"use_segment_sbatch_directive": True` to the `srt-slurm/srtslurm.yaml` file in the workload directory during installation. It is required in many clusters to guarantee that all the nodes are allocated within the same NVL72 domain. If your cluster does not support this, you may have to update this option to `False`, and then use some other method to guarantee correct node placement.

The `recipes/dsv41flash-agentx-disagg-gb300-c6600.yaml` file requests `sbatch_directives.cpus-per-task: '144'`. Some clusters (on AWS for example) do not have this number of CPU cores available. If that is the case you must change this line to match the actual number of cores available (setting this incorrectly can cause VLLM's GPU NUMA auto-detection to fail).

The `recipes/dsv41flash-agentx-disagg-gb300-c6600.yaml` file also sets the default Slurm time limit `slurm.time_limit: '3:00:00'`, which should be more than enough, but can be changed if needed.
