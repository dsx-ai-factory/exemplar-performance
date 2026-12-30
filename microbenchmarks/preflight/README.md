# Overview

Use this recipe as a preflight check before running training or inference benchmarks. It validates compute-node health and cluster configuration and flags issues that could affect benchmark runs. For general hardware and software inventory collection, use [llmb-collector](../llmb_collector/README.md).

There are two groups of checks:

- **Universal host checks** validate the machine itself: CPU power and idle settings, GPU health and NVLink/fabric state, and network readiness.
- **Slurm checks** inspect the job environment: whether Slurm can start workload containers with the GPU and communication settings they need.

## How it runs

- **Slurm:** run the single command in [Run](#run). The script runs the host checks first, then the Slurm checks, and writes the results to a log.
- **Kubernetes (nvcre):** the same command submits a one-node WorkloadRun that runs the host checks inside the workload container. The Slurm and enroot checks are replaced by Kubernetes equivalents: GPU visibility, RDMA devices, and IMEX channels inside the pod. See [Running microbenchmarks on Kubernetes](../common/README.md). Inside the pod, the CPU governor and C-state checks report the host, since those sysfs files are not namespaced. The GPU, NVLink and RDMA/InfiniBand checks report the devices allocated to the pod, which are the ones the benchmarks use.

Review the results and address reported issues before starting the full benchmark runs.

# Checks

## Universal host checks

These checks apply to both Slurm and Kubernetes. On Kubernetes they run inside the WorkloadRun pod on one node; run them on other hosts by submitting again.

The host checks help you understand three areas:

- **CPU power and idle states:** whether frequency-scaling and C-state settings allow consistent boost clocks.
- **GPU health and links:** whether GPUs report memory errors, inactive NVLinks, fabric registration problems, or elevated bit-error rates.
- **Network readiness:** whether InfiniBand ports are active and whether driver settings allow GPU-initiated network communication (IBGDA).

<details>
<summary>View commands and warning criteria</summary>

### CPU power and idle states

| Check              | Command or source                                           | What it tells you                                             |
| ------------------ | ----------------------------------------------------------- | ------------------------------------------------------------- |
| CPU power settings | `cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor` | Which CPU frequency policy each core uses.                    |
| CPU idle states    | `/sys/devices/system/cpu/cpu0/cpuidle`                      | Which idle states CPU 0 exposes and whether they are enabled. |

**Warnings:** warns if any core is not using the `performance` frequency governor, which can add frequency-scaling noise to benchmark results. It also warns if CPU 0 exposes two or fewer idle states or any are disabled. These settings can affect CPU boost clocks.

### GPU health and connections

| Check                    | Command or source                                                      | What it tells you                                   |
| ------------------------ | ---------------------------------------------------------------------- | --------------------------------------------------- |
| GPU memory health        | `nvidia-smi --query-gpu=...ecc.errors.uncorrected...,remapped_rows...` | Reported memory errors and row-remapping status.    |
| NVLink and fabric status | `nvidia-smi nvlink -s` + `--query-gpu=fabric.state,fabric.status`      | Whether GPU links and fabric connections are ready. |
| NVLink error rate        | `nvidia-smi nvlink -e`                                                 | Reported bit-error rates on GPU links.              |

**Warnings:** flags uncorrected ECC errors, row-remap failures or pending remaps, inactive NVLinks, and non-baseline bit-error rates. On NVL72 nodes, it also checks for 72 active links per GB200/GB300 node or 144 per Vera Rubin node, and expects every GPU's fabric registration to report `Completed`/`Success`. These two checks use `GPU_TYPE` (`gb200`, `gb300`, or `vr`).

### Network readiness

| Check                  | Command or source                                                                  | What it tells you                                                         |
| ---------------------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| Network port status    | `/sys/class/infiniband/*/ports/*/state`                                            | Whether each RDMA/InfiniBand port (IB, Spectrum-X/RoCE, EFA) is `ACTIVE`. |
| NVIDIA driver settings | `/proc/driver/nvidia/params`, `/sys/module/nvidia/parameters/NVreg_RegistryDwords` | Whether `PeerMappingOverride=1` enables the default IBGDA path.           |
| GDRCopy availability   | `/dev/gdrdrv` or `lsmod`                                                           | Whether the `gdrdrv` driver is available for the CPU-assisted IBGDA path. |

**Warnings:** warns if no RDMA/InfiniBand devices or ports are found (which may indicate a missing RDMA driver/passthrough on multi-node clusters) or if any port is not `ACTIVE`. Unused ports may legitimately be down, such as HCAs wired to NVSwitch on B200/B300.

**IBGDA readiness:** this checks the prerequisites for NVSHMEM's GPU-initiated network communication. Either `PeerMappingOverride=1` or GDRCopy is sufficient; it warns if neither is present.

</details>

## Slurm checks

These checks help identify problems that could prevent a Slurm workload from starting or using the expected resources:

- **Job setup:** checks cluster topology and support for launching distributed jobs.
- **Container setup:** checks the settings used to start workload containers and expose network devices.
- **Access inside a container:** runs a test container to check GPU visibility and the settings and devices needed for communication between GPUs and nodes.

<details>
<summary>View Slurm commands and warning criteria</summary>

### Scheduler and job setup

| Check                   | Command                  | What it tells you                                                                   |
| ----------------------- | ------------------------ | ----------------------------------------------------------------------------------- |
| Cluster topology        | `scontrol show topology` | Whether Slurm reports the cluster's topology; empty output is flagged as a failure. |
| Distributed-job support | `srun --mpi=list`        | Whether the required `pmix` plugin is available.                                    |

LLMB jobs use `--mpi=pmix`, so Slurm must be built with `--with-pmix`.

### Container configuration

| Check                      | Configuration source | What it tells you                                                                                 |
| -------------------------- | -------------------- | ------------------------------------------------------------------------------------------------- |
| Container startup settings | `enroot.conf`        | Whether the recommended `ENROOT_ROOTFS_WRITABLE` and `ENROOT_REMAP_ROOT` settings are configured. |
| Network-device settings    | `environ.d/`         | Which network devices are exposed to a workload container.                                        |

The network-device check flags bare defaults. It passes when `MELLANOX_VISIBLE_DEVICES` is configured, or both `NCCL_IB_HCA` and `NVSHMEM_HCA_LIST` are configured. `MELLANOX_VISIBLE_DEVICES` is preferred because it limits which adapters the container can see.

### Checks inside a container

These commands run through `srun` inside a container to check what the job can actually access.

| Check                       | Command                              | What it tells you                                      |
| --------------------------- | ------------------------------------ | ------------------------------------------------------ |
| GPU visibility              | `nvidia-smi -L`                      | Whether GPUs are visible inside the container.         |
| Distributed-job environment | `env \| grep MASTER_ADDR`            | Whether Enroot's PyTorch startup hook is active.       |
| Cross-node NVLink access    | `ls /dev/nvidia-caps-imex-channels/` | Whether the container can access IMEX channel devices. |

The [`50-slurm-pytorch.sh`](https://github.com/NVIDIA/enroot/tree/main/conf/hooks/extra) hook provides `MASTER_ADDR`, `MASTER_PORT` and `WORLD_SIZE`, which are required for distributed startup.

The IMEX check runs on Slurm and Kubernetes when `NVL_DOMAIN` exceeds `GPUS_PER_NODE`. If either value is unavailable, preflight skips the check. Missing channel devices inside the container produce a warning because cross-node NVLink communication requires them.

</details>

The script treats command failures as non-fatal; failures are reported in output and execution continues.

# Run

On Slurm this recipe runs both check groups above; on Kubernetes it runs the host checks and the Kubernetes equivalents described in [How it runs](#how-it-runs).

```bash
cd $LLMB_INSTALL
llmb-run submit -w microbenchmark_preflight --scale <num_gpus_per_node>
```

# Output

The script writes output to standard SLURM output (`slurm-*.out`) under the experiment directory created by `configured_sbatch`. On Kubernetes the output is the pod log, saved to `pod_logs/` in the experiment directory when the job finishes.

Review the `Preflight Check Summary` at the end of the log. Checks are grouped by status (`FAIL`, `WARN`, `PASS`, `SKIP`) with one-line reasons for any failed, warned, or skipped checks: `WARN` means an alternative setup may still work (review in context), `FAIL` is expected to break benchmark runs, and `SKIP` means the check is not applicable or unavailable on this host. Immediately above the human summary, a `Machine-Readable Summary` section emits `PREFLIGHT_*` `key=value` lines for scripts and agents. Because the script continues running after failures so all checks complete in one job, a completed job still needs its summary reviewed.
