# TaskTrace recipe — GPU live capture and replay of a SWE-bench Verified run (GB300, GB200)

LLMB recipe that runs one live agentic coding task on a GB300 or GB200 node against a vLLM server on the node's own four GPUs, captures the trajectory (every tool call and LLM call the agent made, with its outcome), and then replays both halves of that fresh trajectory on the same node: the tool side in a fresh container of the same task image, the LLM side against the same server with [AIPerf](https://github.com/ai-dynamo/aiperf). No API key and no external endpoint are involved. The recipe checks that the replay reproduces the live run's recorded outcomes and stages the trajectory with a provenance record ready for promotion into `inference/trajectories/`. [srt-slurm](https://github.com/NVIDIA/srt-slurm) runs the job.

## Properties

| Field                   | Value                                                                                                                                                               |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Workload key**        | `inference_tasktrace_capture_replay_gpu`                                                                                                                            |
| **Launcher**            | srt-slurm 2.0 (`52843d6b`), recipe [`tasktrace-capture-replay-gpu.yaml`](tasktrace-capture-replay-gpu.yaml)                                                         |
| **Capture tool**        | `tasktrace-capture` CLI                                                                                                                                             |
| **Replay tools**        | `tasktrace` CLI (tool side), AIPerf 0.13.0 (LLM side)                                                                                                               |
| **Task**                | SWE-bench Verified `django__django-11490` (Harbor dataset `swebench-verified`)                                                                                      |
| **Agent**               | mini-swe-agent, built-in default profile (step limit 0, cost limit 3.0), with its dependencies as published before 2026-10-12                                       |
| **Model server**        | vLLM, `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4`, TP4, served as `nemotron-3-ultra-nvfp4` ([serving config](../../common/serving/nemotron-3-ultra-nvfp4.env)) |
| **Serving image**       | `nvcr.io/nvidia/ai-dynamo/vllm-runtime@sha256:9fefbd10…` (vLLM 0.20.1; multi-arch, imported by `llmb-install`)                                                      |
| **Task container**      | `ghcr.io/epoch-research/swe-bench.eval.arm64.django__django-11490@sha256:58f9edb89a621c2121dc3132ce311130d61d8a3a8075e250231f2a9d757b9a78`                          |
| **GPU**                 | GB300, GB200 (one node, 4 GPUs)                                                                                                                                     |
| **Trajectory selector** | `-s nemotron-3-ultra-vllm_miniswe_django-11490` (`<model>_<agent-harness>_<task>`)                                                                                  |

## What it measures

An agent run alternates between waiting on the model (LLM calls) and running tool calls in its sandbox. This recipe runs both halves live once, on one node, then re-runs both from the trajectory it just captured:

1. **Capture**: the live run inside the task image against the node's server, recording each tool call's command and outcome, each LLM call's token counts, and the verifier's reward. Like the shipped trajectory, it is written without its timings.
2. **Replay**: both halves of the new trajectory on the same node, as in the [replay GPU recipe](../../tasktrace-replay-gpu/swebench-verified/README.md#what-it-measures).

It answers: does this node reproduce a run it just made, on both the sandbox and the serving side? Without timings there is nothing to compare the replay's time with, so the report shows the replay's own tool and LLM time. If the live run fails, the replay still writes a `FAIL` summary saying why.

The live run is nondeterministic: its trajectory, and possibly its reward, will differ from the trajectory shipped with the [replay GPU recipe](../../tasktrace-replay-gpu/swebench-verified/README.md), which this recipe produced.

## Prerequisites

1. **A Slurm cluster with GB300 or GB200 nodes, enroot and pyxis.** The job takes one whole node and its four GPUs from the GPU partition in `cluster_config.yaml`.
2. **Compute-node access to `github.com`, `pypi.org`, `astral.sh` and the Ubuntu package mirror.** The live run fetches the task and its verifier from GitHub and installs the agent harness inside the task container (apt packages, then uv from astral.sh, then the harness from PyPI).

## Prepare environment

Use the **installer** referenced in the [main README](../../../../../README.md) to prepare the recipe environment. The following directory layout and key variables are used:

- `LLMB_INSTALL`: top-level directory for all benchmarking artifacts.
- `LLMB_WORKLOAD`: `${LLMB_INSTALL}/workloads/inference_tasktrace_capture_replay_gpu`; the `tasktrace` binary lands under `bin/`, `tasktrace-capture` under `venv/`, AIPerf under `aiperf-venv/`, and the pinned srt-slurm checkout under `srt-slurm/`.
- Weights: `${LLMB_INSTALL}/datasets/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4`, a HuggingFace snapshot at revision `183968f8`, shared with the replay GPU recipe.
- Images under `${LLMB_INSTALL}/images/`: `ai-dynamo+vllm-runtime+sha256-9fefbd10b63c.sqsh` (serving) and `epoch-research+swe-bench.eval.arm64.django__django-11490+sha256-58f9edb89a62.sqsh` (task).

# Run benchmark

## Quickstart

```bash
# Navigate to your installation directory
cd $LLMB_INSTALL

# Submit the benchmark
llmb-run submit -w inference_tasktrace_capture_replay_gpu -s nemotron-3-ultra-vllm_miniswe_django-11490 --scale 4
```

`--scale 4` is the only accepted scale: one GB300 or GB200 node. A run takes 30 to 45 minutes: the server's start-up, then mostly the live agent run. The recipe requests 2 hours and gives the capture 100 minutes, enough for an agent run that uses its full 40-minute budget.

## Changing settings

As in the [replay GPU recipe](../../tasktrace-replay-gpu/swebench-verified/README.md#changing-settings), with this recipe's [`tasktrace-capture-replay-gpu.yaml`](tasktrace-capture-replay-gpu.yaml). The settings both steps use are in the capture service's `env` (under `services`), in its `steps_env` block, which the replay's `benchmark.env` merges in. Besides `TT_CPUS`, `TT_TIMEOUT_SEC` and `TT_LLM_TIMEOUT`:

- `TT_AGENT_TIMEOUT` (2400): seconds the live agent may run. The capture's readiness `timeout_seconds` must leave room for it.

## Where outputs land

`llmb-run` creates the experiment directory under `${LLMB_WORKLOAD}/experiments/`, and srt-slurm writes the job's run directory inside it (`<configuration>/<timestamp>/<jobid>/`, printed by `llmb-run jobs log <job_id> --dir`). Under its `logs/`:

- `tasktrace/summary.json`: live-run facts, outcome verdict, both replay summaries, image identity check, server description, secret-scan result.
- `tasktrace/capture/trajectories/<model>/<agent-harness>/<dataset>/<task>/`: the staged trajectory, its `.sha256`, `trace.json` (with `llm_mode: live-server` and the serving config) and `provenance.json`.
- `tasktrace/capture/tasktrace-capture/`: `tasktrace-capture`'s output tree: `report.json`, `report.txt` (including the server's metrics sampled during the run), `scaling_results.json`, `telemetry.raw`, and `runs/<job>/<trial>/` with the Harbor trial (`result.json`, `trial.log`, `agent/`, `verifier/`). The trial's `agent/` directory holds the raw shell event log and the finalized trajectory. Agent-side installs land here too, so this tree is much larger than a replay-only experiment.
- `tasktrace/capture/secret_scan.json`: files scanned for anything shaped like an API key, and any redactions made. `tasktrace/capture/capture.env`: the capture's exit statuses, handed to the replay.
- `tasktrace/server/server.json`, `tasktrace/llm/`, `tasktrace/profile/` and the `cpu_regime.json` files: as in the [replay GPU recipe](../../tasktrace-replay-gpu/swebench-verified/README.md#where-outputs-land).
- `service_capture.out`: the capture's log. `benchmark.out`: the replay's, ending with the verdict.
- `<node>_agg_w0.out`: the server's log, across the live run and the replay.
- `sweep_<jobid>.log`: srt-slurm's log of the job, also shown by `llmb-run jobs log <job_id>`.

## Viewing results

```bash
python3 $LLMB_REPO/inference/slurm_recipes/agentic/common/tasktrace_recipe.py verdict "$(llmb-run jobs log <job_id> --dir)"
```

The report, the per-run table for a whole `experiments/` tree, and what each row and cause means are described once in [Viewing results](../../README.md#viewing-results) in the agentic README.

## Troubleshooting

- Partition, GPU-request and NVLink install problems: see Troubleshooting in the [agentic README](../../README.md#troubleshooting).
- Server, namespace and LLM-side errors (`alias ... does not exist`, a server that never becomes healthy, `allocation exposes N CPUs`, `cannot create a PID namespace`, `the warm-up requests failed`, `llm calls: …`): as in the [replay GPU recipe](../../tasktrace-replay-gpu/swebench-verified/README.md#troubleshooting).
- `the server did not list 'nemotron-3-ultra-nvfp4' within 3600 seconds`: the capture waited for a server that never came up; read `<node>_agg_w0.out`.
- `the endpoint did not answer a chat completion`: the one-token check after warm-up failed; the server's log has the reason.
- `tasktrace-capture missing`, `AIPerf or tasktrace-aiperf missing` or `tasktrace binary missing`: the matching install task did not complete. Check `${LLMB_WORKLOAD}/uv/uv-install.log` and re-run `llmb-install`.
- `capture produced no finalized trajectory`: the live run did not reach a finalized trajectory. `service_capture.out` has the capture's own output and `tasktrace/capture/tasktrace-capture/runs/<job>/<trial>/trial.log` the trial's; common causes are missing egress to `github.com` (Harbor task fetch) or `pypi.org` (agent install inside the container).
- `No other tasktrace-capture process on this node` failing in preflight: a previous capture is still running on the node; the tool allows one instance per node.
- Outcome `FAIL` with `exit_code_mismatch` on network actions: the compute node could not reach the package index the live run used minutes earlier.
