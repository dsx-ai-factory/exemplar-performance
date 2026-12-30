# GLM-5.3 AgentX disaggregated serving on VR200

Run seven GLM-5.3 744B NVFP4 AgentX workloads with TensorRT-LLM on a single Vera Rubin NVL72 fabric. Each point has an SRT-Slurm recipe. Points 05–07 use engine-managed UniPool for KV offload.

| Setting            | Value                                                  |
| ------------------ | ------------------------------------------------------ |
| LLMB workload      | `inference_glm53_agentx_disagg_vr200`                  |
| Model size / dtype | `744b` / `nvfp4`                                       |
| Model              | `nvidia/GLM-5.3-NVFP4`                                 |
| Replay             | 3600 seconds, seed 42, ten warmup requests per lane    |
| Dataset            | 393 traces from `semianalysisai/cc-traces-weka-062126` |
| Recipe override    | `RUN_CONF_AGENTX_RECIPE`                               |

| Recipe                            | Prefill workers × GPUs | Decode workers × GPUs | Nodes | LLMB scale | AgentX concurrency |
| --------------------------------- | ---------------------: | --------------------: | ----: | ---------: | -----------------: |
| [pareto01](recipes/pareto01.yaml) |                  1 × 4 |                1 × 16 |     5 |         20 |                  1 |
| [pareto02](recipes/pareto02.yaml) |                  1 × 4 |                 3 × 4 |     4 |         16 |                 56 |
| [pareto03](recipes/pareto03.yaml) |                  1 × 4 |                 3 × 8 |     7 |         28 |                 50 |
| [pareto04](recipes/pareto04.yaml) |                  1 × 4 |                 3 × 8 |     7 |         28 |                 28 |
| [pareto05](recipes/pareto05.yaml) |                  3 × 4 |                1 × 16 |     7 |         28 |                504 |
| [pareto06](recipes/pareto06.yaml) |                  4 × 4 |                1 × 16 |     8 |         32 |                720 |
| [pareto07](recipes/pareto07.yaml) |                  5 × 4 |                1 × 16 |     9 |         36 |                920 |

## Installation

Follow the [LLMB installation guide](../../../../../../../README.md#quick-start-guide). Use `./install.sh --dev-mode` when testing from a branch. Select Slurm, GPU type `vr`, compute architecture `aarch64`, and the workload above. [metadata.yaml](metadata.yaml) provides the LLMB installer with the pinned model and trace dataset revisions, public TensorRT-LLM image, and SRT-Slurm 2.66.2 checkout. The pinned ARM64 image manifest digest is `sha256:25cb220bc590d3514d06653a79eb3bf45b00df62f120f54d05cb51a1e511dbe1`. The recipes read the installed weights and tokenizer through the `/model` mount. A cached Hugging Face snapshot with relative blob symlinks uses a different mount layout. Use the LLMB-installed standalone model directory.

Compute nodes need Pyxis/Enroot, four VR200 GPUs per node, shared storage, and working multi-node MNNVL and NIXL/UCX communication. The recipes use `nvidia-smi` with passwordless sudo for the HBM clock lock and reset. Check that the site allows these operations.

[setup.sh](setup.sh) checks the pinned SRT-Slurm checkout, prepares the compute-architecture helpers, and verifies offline loading of all 393 traces from the LLMB-installed dataset. It enables `--segment` on a new workload so the requested nodes share an NVL72 fabric on supporting sites. On sites without that Slurm directive, set `use_segment_sbatch_directive: false` in the installed workload's `srt-slurm/srtslurm.yaml` and use the site's fabric placement mechanism. LLMB supplies the cluster's account, partition, and artifact aliases. Check whether the partition requires `--gpus-per-node=4` and review the generated script before submitting.

[run.sh](run.sh) installs and calls `agentx-harness==1.0.14` directly in an isolated Python 3.11 environment. This is the same harness release used by the SRT-Slurm AgentX hook in the reference runs. The job uses the installed tokenizer and trace cache in Hugging Face offline mode. Python and package bootstrap still require compute-side network access or site mirrors. The dataset is pinned to the reference revision `23f152f6f0f9399a85901b89a6458def0ef16729`.

## Run

From the LLMB install directory, dry-run `pareto02` first and then submit it. Use the recipe name and matching scale from the table for the other points.

```bash
llmb-run submit -w inference_glm53_agentx_disagg_vr200 -s 744b --dtype nvfp4 \
  --scale 16 --env RUN_CONF_AGENTX_RECIPE=recipes/pareto02.yaml --dry-run
llmb-run submit -w inference_glm53_agentx_disagg_vr200 -s 744b --dtype nvfp4 \
  --scale 16 --env RUN_CONF_AGENTX_RECIPE=recipes/pareto02.yaml
```

The LLMB dry run shows the workload plan. To inspect the actual scheduler directives before submitting, run the workload venv's `srtctl render` with the recipe and the target cluster's `SRTSLURM_CONFIG`. For `pareto02`, check four nodes, one prefill worker, three decode workers, and a three-hour wall time.

## Artifacts and validation

LLMB prints the job ID and the path under the installed workload's `experiments/` directory. The resolved recipe is `config.yaml`. The orchestrator, worker and benchmark logs are under `logs/`. In `logs/agentic/conc_<concurrency>/`, find `benchmark_command.txt`, `benchmark.log`, and `aiperf_artifacts/profile_export_aiperf.json` and `profile_export.jsonl`.

Check worker readiness, Slurm state `COMPLETED` with exit code `0:0`, and the benchmark profile's successful and failed request counts. For performance comparisons, match concurrency and worker topology, then compare output and total throughput, p90 interactivity, TTFT, inter-token latency, and end-to-end latency. Use the same aggregation for both runs. The raw AIPerf and InferenceX dashboard throughput summaries use different measurement windows. The published InferenceX curve used Dynamo Router and an older image. Its three high-concurrency points used Mooncake for KV offload.

## Troubleshooting

### UCX bind failure during worker startup

If a prefill or decode worker logs `Cannot assign requested address` followed by `Failed to create NIXL backend: UCX`, check which interface UCX tried to open. With `UCX_NET_DEVICES: all`, UCX can try a TCP interface whose address is in a separate routing domain and cannot be bound from the worker container.

Ask the cluster administrator which RDMA devices and ports the job should use, and confirm that they are visible inside the prefill and decode worker containers. For each Pareto point you run, copy its YAML under `recipes/` and set `UCX_NET_DEVICES` in both `roles.prefill.env` and `roles.decode.env` to the target cluster's comma-separated list of device and port pairs. When resubmitting each point, pass its copied YAML through `RUN_CONF_AGENTX_RECIPE`, for example `--env RUN_CONF_AGENTX_RECIPE=recipes/pareto02-custom.yaml`.

```yaml
UCX_NET_DEVICES: '<device-1>:<port-1>,<device-2>:<port-2>'
```
