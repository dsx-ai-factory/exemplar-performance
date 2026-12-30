# TaskTrace recipe — GPU replay of a SWE-bench Verified trajectory (GB300, GB200)

LLMB recipe that replays both halves of a recorded agentic coding run on one GB300 or GB200 node. A vLLM server on the node's four GPUs serves the model; the tool side of the trajectory is re-executed inside the original SWE-bench task container as in the [CPU replay recipe](../../tasktrace-replay/swebench-verified/README.md), and [AIPerf](https://github.com/ai-dynamo/aiperf) replays the LLM side against the server. [srt-slurm](https://github.com/NVIDIA/srt-slurm) runs the job.

## Properties

| Field                   | Value                                                                                                                                                               |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Workload key**        | `inference_tasktrace_replay_gpu`                                                                                                                                    |
| **Launcher**            | srt-slurm 2.0 (`52843d6b`), recipe [`tasktrace-replay-gpu.yaml`](tasktrace-replay-gpu.yaml)                                                                         |
| **Tools**               | `tasktrace` CLI (tool side), AIPerf 0.13.0 (LLM side)                                                                                                               |
| **Trajectory**          | `inference/trajectories/nemotron-3-ultra-vllm/mini-swe-agent/swebench-verified/django__django-11490/` (recorded on GB300 against this server)                       |
| **Model server**        | vLLM, `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4`, TP4, served as `nemotron-3-ultra-nvfp4` ([serving config](../../common/serving/nemotron-3-ultra-nvfp4.env)) |
| **Serving image**       | `nvcr.io/nvidia/ai-dynamo/vllm-runtime@sha256:9fefbd10…` (vLLM 0.20.1; multi-arch, imported by `llmb-install`)                                                      |
| **Task container**      | `ghcr.io/epoch-research/swe-bench.eval.arm64.django__django-11490@sha256:58f9edb89a621c2121dc3132ce311130d61d8a3a8075e250231f2a9d757b9a78`                          |
| **GPU**                 | GB300, GB200 (one node, 4 GPUs)                                                                                                                                     |
| **Trajectory selector** | `-s nemotron-3-ultra-vllm_miniswe_django-11490` (`<model>_<agent-harness>_<task>`)                                                                                  |

## What it measures

The CPU replay recipe re-runs only an agent run's tool calls. This recipe also re-runs its LLM calls, against the node's own vLLM server:

1. **Tool side**: every recorded tool call re-run in the task container and checked against its recorded outcome.
2. **LLM side**: every recorded LLM call sent again with the recorded prompt and completion lengths. The prompts are synthetic tokens, not the recorded text; each extends the previous one, as in the live run, so the server's prefix cache is reused the same way.

Both run in the agent's recorded order, as fast as that order allows, after warm-up requests so the server's start-up isn't timed. It answers: does this node reproduce the recorded run, on both the sandbox and the serving side?

A PASS means every tool call reproduced its outcome and every LLM call replayed.

## Prerequisites

1. **A Slurm cluster with GB300 or GB200 nodes, enroot and pyxis.** The job takes one whole node and its four GPUs from the GPU partition in `cluster_config.yaml`.

## Prepare environment

Use the **installer** referenced in the [main README](../../../../../README.md) to prepare the recipe environment. The following directory layout and key variables are used:

- `LLMB_INSTALL`: top-level directory for all benchmarking artifacts.
- `LLMB_WORKLOAD`: `${LLMB_INSTALL}/workloads/inference_tasktrace_replay_gpu`; the `tasktrace` binary lands under `bin/`, AIPerf under `aiperf-venv/`, and the pinned srt-slurm checkout under `srt-slurm/`.
- Weights: `${LLMB_INSTALL}/datasets/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4`, a HuggingFace snapshot at revision `183968f8`, shared with the capture GPU recipe.
- Images under `${LLMB_INSTALL}/images/`: `ai-dynamo+vllm-runtime+sha256-9fefbd10b63c.sqsh` (serving) and `epoch-research+swe-bench.eval.arm64.django__django-11490+sha256-58f9edb89a62.sqsh` (task).

# Run benchmark

## Quickstart

```bash
# Navigate to your installation directory
cd $LLMB_INSTALL

# Submit the benchmark
llmb-run submit -w inference_tasktrace_replay_gpu -s nemotron-3-ultra-vllm_miniswe_django-11490 --scale 4
```

`--scale 4` is the only accepted scale: one GB300 or GB200 node. A run takes about 20 minutes, most of it the server loading the weights. The recipe requests 1 hour, enough for a server that needs its full 30-minute start-up allowance.

## Changing settings

The settings live in the srt-slurm recipe, [`tasktrace-replay-gpu.yaml`](tasktrace-replay-gpu.yaml): the steps' `TT_*` variables under `benchmark.env`, the server's under `roles.agg.env`, the time limit, the start-up allowance (`health_check`) and Slurm options (`sbatch_directives`). To change them, copy the file in this directory of the installed repository (`$LLMB_INSTALL/llmb_repo/...`) and set `RUN_CONF_TASKTRACE_SRT_RECIPE` to the copy's name, exported before `llmb-run submit` or in the `environment:` block of `cluster_config.yaml`. [`tasktrace_steps.sh`](../../common/tasktrace_steps.sh) lists them all at its top; the ones to change, with the defaults shown when they are not set:

- `TT_CPUS` (4): CPUs the replay pins, the first of the node's; the server gets every other one. Set the same value in both `env` blocks.
- `TT_TIMEOUT_SEC`: the per-action timeout in seconds, which otherwise comes from the trajectory (mini-swe-agent's 30 s). Raising it is not a fix for fidelity failures: an action that timed out in the recording counts as a mismatch if the replay lets it finish.
- `TT_LLM_TIMEOUT` (1800): per-call client timeout of the LLM side, in seconds.

srt-slurm writes the job script, so `llmb-run`'s Slurm options (`--slurm-arg`, `--reservation`, `--nodelist`) do not apply to this recipe; set them under `sbatch_directives` in a copy instead. Keep the vLLM arguments as they are: `server.json` describes the server from the serving config.

## Where outputs land

`llmb-run` creates the experiment directory under `${LLMB_WORKLOAD}/experiments/`, and srt-slurm writes the job's run directory inside it (`<configuration>/<timestamp>/<jobid>/`, printed by `llmb-run jobs log <job_id> --dir`). Under its `logs/`:

- `tasktrace/summary.json`: outcome verdict, both replay summaries, the replay's tool time and LLM time (`comparison`, `llm_comparison`), and the server description.
- `tasktrace/server/server.json`: the server as configured and as it ran (vLLM version, its cpuset, GPUs).
- `tasktrace/llm/`: the LLM side. `llm_replay_report.json` has one row per LLM call, the recorded side next to what AIPerf measured. AIPerf's own exports are under `run/`, and its log is `aiperf.log`.
- `tasktrace/profile/pipeline_report.json`: runtime, tool replay outcome. `tasktrace/profile/replay/replay_report.json`: per-action status, return codes, wall times and `outcome_matches_source`.
- `tasktrace/cpu_regime.json`, and the same file in `server/` and `llm/`: the CPUs each step pinned, and whether its cgroup gave it cores of its own.
- `benchmark.out`: the replay's log, ending with the verdict.
- `<node>_agg_w0.out`: the server's log.
- `sweep_<jobid>.log`: srt-slurm's log of the job, also shown by `llmb-run jobs log <job_id>`.

## Viewing results

```bash
python3 $LLMB_REPO/inference/slurm_recipes/agentic/common/tasktrace_recipe.py verdict "$(llmb-run jobs log <job_id> --dir)"
```

The report, the per-run table for a whole `experiments/` tree, and what each row and cause means are described once in [Viewing results](../../README.md#viewing-results) in the agentic README.

## Trajectory provenance

Trajectories live in the shared tree `inference/trajectories/<model>/<agent-harness>/<dataset>/<task>/`, one `trajectory.jsonl` per task with its sha256. This recipe reads `nemotron-3-ultra-vllm/mini-swe-agent/swebench-verified/`, recorded by the [capture GPU recipe](../../tasktrace-capture-replay-gpu/swebench-verified/README.md) against this same server. Its `trace.json` manifest, which the steps resolve the selector against (`TT_SELECTOR` in the recipe), also names the serving config.

| Field           | Value                                                                                                           |
| --------------- | --------------------------------------------------------------------------------------------------------------- |
| Task            | SWE-bench Verified `django__django-11490` (Harbor dataset `swebench-verified`)                                  |
| Agent           | mini-swe-agent 2.4.6, built-in default profile                                                                  |
| Model           | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4` @ `183968f8`, vLLM 0.20.1, TP4 on 4x GB300                     |
| Capture tool    | `tasktrace-capture --instrument-shell-commands --source-image-bashrc --trajectory-timings omit` (Harbor 0.13.2) |
| Captured on     | NVIDIA Grace on a GB300 node, enroot, 2026-10-12, by the capture GPU recipe                                     |
| Schema          | `tasktrace-cpu-trace.v1`                                                                                        |
| Recorded run    | 111 LLM calls, 112 tool calls                                                                                   |
| Recorded reward | 1.0 (the agent solved the task)                                                                                 |
| Checksum        | `trajectory.jsonl.sha256` next to the trajectory (`4a02b654…`)                                                  |

The recorded run has no package or network-dependent tool calls; the replay needs no network.

## Troubleshooting

- Partition, GPU-request and NVLink install problems: see Troubleshooting in the [agentic README](../../README.md#troubleshooting).
- `SRT-Slurm model alias ... does not exist` or `SRT-Slurm container alias ... does not exist`: the installer did not download the weights or import an image; re-run `llmb-install` for this workload.
- The server never becomes healthy and srt-slurm gives up after 30 minutes: read `logs/<node>_agg_w0.out`. A slow filesystem needs more `health_check.max_attempts` in a copy of the recipe; an engine that dies at start-up usually reports the flag or the memory it could not satisfy.
- `allocation exposes N CPUs; after the 4 pinned for the replay, M are left for the server, need at least 8` in the server's log: the node has too few CPUs for the split; lower `TT_CPUS`.
- `tasktrace binary missing` or `AIPerf or tasktrace-aiperf missing`: the `install_tasktrace_replay` or `install_tasktrace_aiperf` task did not complete; re-run `llmb-install`.
- `cannot create a PID namespace for the replay in this container`: the node does not let the container create the namespace the replay runs in. The message lists what each attempt reported.
- `the warm-up requests failed`: the server answered `/health` but could not complete the warm-up requests; `tasktrace/server/warmup/aiperf.log` says which, and the server's log has the engine's stack trace. The run stops before anything is timed.
- `llm calls: N of the replayed LLM calls failed`: see the failed rows in `tasktrace/llm/llm_replay_report.json` (an `error` field each).
- Outcome `FAIL` with `exit_code_mismatch` on network actions: the compute node could not reach the package index the recorded run used.
