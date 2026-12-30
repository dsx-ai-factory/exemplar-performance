# DeepSeek-V4.1-Flash AgentX TP4 on GB300

Run AgentX-style benchmark with DeepSeek V4.1 on GB300 at concurrencies 1 to 32 against an aggregated Dynamo+vLLM TP4 config. Each submission starts a fresh server and measures one concurrency point.

| Setting                    | Value                                                        |
| -------------------------- | ------------------------------------------------------------ |
| LLMB workload              | `inference_dsv41flash_agentx_agg_gb300`                      |
| Model size / dtype / scale | `552b` / `mxfp4` / `4`                                       |
| Model                      | `deepseek-ai/DeepSeek-V4.1-Flash`                            |
| Topology                   | One node, one TP4 worker; frontend and client share the node |
| Concurrencies              | 1, 4, 8, 16, 24, 32                                          |
| Speculative decoding       | Dspark, five speculative tokens                              |
| Replay                     | 3600 seconds, seed 42, ten warmup requests per lane          |
| Dataset                    | Full, uncapped `semianalysisai/cc-traces-weka-062126` corpus |
| Recipe override            | `RUN_CONF_AGENTX_RECIPE`                                     |

## Installation

Follow the [LLMB installation guide](../../../../../../../README.md#quick-start-guide), run `./install.sh`, and select `inference_dsv41flash_agentx_agg_gb300` for a GB300 Slurm cluster (four GPUs per node). The cluster needs Pyxis/Enroot container support, and shared storage.

[metadata.yaml](metadata.yaml) pins the serving image digest, model and dataset revisions, and srt-slurm checkout. Check that file for the specific pinned versions.

Compute nodes require network access at job startup. srt-slurm stages and installs Dynamo `1.6.0.dev20261010`; [run.sh](run.sh) creates an isolated Python 3.11 environment and installs `agentx-harness==1.0.14` and `datasets==5.1.0`. Python/package downloads are online. The benchmark uses the installed tokenizer and prepared dataset cache with Hugging Face offline mode enabled.

## Run

From the LLMB installation directory, submit the default concurrency-1 recipe with no recipe override configured:

```bash
cd "$LLMB_INSTALL"
./llmb-run submit \
  -w inference_dsv41flash_agentx_agg_gb300 \
  -s 552b --dtype mxfp4 --scale 4
```

To run a different concurrency, e.g., 32:

```bash
RUN_CONF_AGENTX_RECIPE=recipes/dsv41flash-agentx-agg-gb300-c32.yaml \
./llmb-run submit \
  -w inference_dsv41flash_agentx_agg_gb300 \
  -s 552b --dtype mxfp4 --scale 4
```

All paths below are relative to this workload directory:

| Concurrency | Recipe                                                                                       |
| ----------: | -------------------------------------------------------------------------------------------- |
| 1 (default) | [recipes/dsv41flash-agentx-agg-gb300-c1.yaml](recipes/dsv41flash-agentx-agg-gb300-c1.yaml)   |
|           4 | [recipes/dsv41flash-agentx-agg-gb300-c4.yaml](recipes/dsv41flash-agentx-agg-gb300-c4.yaml)   |
|           8 | [recipes/dsv41flash-agentx-agg-gb300-c8.yaml](recipes/dsv41flash-agentx-agg-gb300-c8.yaml)   |
|          16 | [recipes/dsv41flash-agentx-agg-gb300-c16.yaml](recipes/dsv41flash-agentx-agg-gb300-c16.yaml) |
|          24 | [recipes/dsv41flash-agentx-agg-gb300-c24.yaml](recipes/dsv41flash-agentx-agg-gb300-c24.yaml) |
|          32 | [recipes/dsv41flash-agentx-agg-gb300-c32.yaml](recipes/dsv41flash-agentx-agg-gb300-c32.yaml) |

Select the matching recipe for each point: sequence limits, batching, graph capture sizes, and prefill scheduling vary with concurrency. Keep `--scale 4` for every TP4 point. Each command submits a separate job.

## Artifacts and troubleshooting

The installed workload lives at `$LLMB_INSTALL/workloads/inference_dsv41flash_agentx_agg_gb300`. Model files are under `model/`, dataset snapshots under `dataset/`, and the prepared cache under `hf-cache/`. The `recipes/*.yaml` files can be found at `$LLMB_INSTALL/llmb_repo/inference/slurm_recipes/agentx/dsv41flash/agg/gb300/vllm_dynamo` after installation.

LLMB prints the job ID and work directory at submission. Experiments are under the installed workload's `experiments/` directory. Inside the job's `logs/` directory, find the orchestration log `sweep_*.log`, main benchmark log `benchmark.out`, the serving logs, and raw exports under `agentx/aiperf_artifacts/`.

Use `./llmb-run jobs` and `squeue --me` to check progress. Inspect the orchestration log for package-download or engine-startup failures.

The `recipes/dsv41flash-agentx-agg-gb300-c*.yaml` files request `sbatch_directives.cpus-per-task: '144'`. Some clusters (on AWS for example) do not have this number of CPU cores available. If that is the case you must change this line to match the actual number of cores available (setting this incorrectly can cause VLLM's GPU NUMA auto-detection to fail).

The `recipes/dsv41flash-agentx-agg-gb300-c*.yaml` files also set the default Slurm time limit `slurm.time_limit: '3:00:00'`, which should be more than enough, but can be changed if needed.
