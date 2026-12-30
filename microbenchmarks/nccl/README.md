# Overview

Use this recipe to measure NCCL bandwidth and latency. It uses InfiniBand by default. On Slurm, you can select the [Spectrum-X profile](#spectrum-x-nccl-profile) instead.

## Platform support

- **Slurm:** use the `llmb-run` instructions below to run the automated tests.
- **Kubernetes (nvcre):** each job runs one test from `config/testset.toml`, chosen with `NCCL_TEST`. The Spectrum-X profile requires Slurm. See [Kubernetes](#kubernetes-nvcre).

## System Requirements

- Slurm workload manager, or a Kubernetes cluster with the nvcre operator
- NVIDIA GPUs: GB300, GB200, B300, B200, or H100
- InfiniBand (IB) networking, or a configured Spectrum-X fabric on Slurm
- CUDA toolkit

# Performance Measurement and Analysis

Performance for NCCL is measured by bandwidth and latency. **Open the `.txt` files** directly in the latest `LOG_*` directory to view your results. Each `.txt` file contains the complete benchmark output for one NCCL test (sizes, algorithms, bandwidth, latency).

**Note:** The `LOG_*` directory also contains debug and per-rank folders. Use the `.txt` files for performance analysis and retain the folders to verify fabric and device selection.

Which files to open:

Filenames use the test names from `config/testset.toml`. Each collective has a `_legacy` result; AllReduce, AllGather, and ReduceScatter also have `_symmetric`; AllGather and Alltoall also have `_ce`; AllGather and ReduceScatter also have `_gin`; Alltoall has `_gin_d3` and `_gin_d4` (GIN device API variants, `-D3` and `-D4`).

Spectrum-X filenames use the `_baseline`, `_split`, and `_nonvlink` test names from `config/testset-spx.toml`, with separate results for each registration mode.

```text
# AllReduce (legacy) results (open this .txt file)
$LLMB_WORKLOAD/experiments/microbenchmark_nccl_nccl_fp8_gpus<NUM_GPUS>/<UNIX_TIMESTAMP>/
  <SLURM_JOB_NAME>_container-nccl_<user>_<SLURM_JOBID>/
    LOG_<DATE>-<JOBID>_sweep_N<NUM_NODES>/
      1_1_LOG_all_reduce_legacy_env1_args1_job<JOBID>_iter1.txt

# AllGather (legacy) results (open this .txt file)
$LLMB_WORKLOAD/experiments/microbenchmark_nccl_nccl_fp8_gpus<NUM_GPUS>/<UNIX_TIMESTAMP>/
  <SLURM_JOB_NAME>_container-nccl_<user>_<SLURM_JOBID>/
    LOG_<DATE>-<JOBID>_sweep_N<NUM_NODES>/
      1_2_LOG_all_gather_legacy_env1_args1_job<JOBID>_iter1.txt
```

<details>
<summary>View sample output (AllReduce excerpt)</summary>

```text
# nThread 1 nGpus 1 minBytes 8 maxBytes 17179869184 step: 2(factor) warmup iters: 5 iters: 20 agg iters: 1 validation: 1 graph: 0 side_work: 0 work_sms: 0 direction: H2D
#
# Using devices
#  Rank  0 Group  0 Pid 1006102 on pool0-01806 device  0 [0000:19:00] NVIDIA H100 80GB HBM3
#  Rank  1 Group  0 Pid 1005853 on pool0-01806 device  1 [0000:2d:00] NVIDIA H100 80GB HBM3
#  Rank  2 Group  0 Pid 1006013 on pool0-01806 device  2 [0000:3f:00] NVIDIA H100 80GB HBM3
#  Rank  3 Group  0 Pid 1006017 on pool0-01806 device  3 [0000:66:00] NVIDIA H100 80GB HBM3
#  Rank  4 Group  0 Pid 1005902 on pool0-01806 device  4 [0000:9b:00] NVIDIA H100 80GB HBM3
#  Rank  5 Group  0 Pid 1006015 on pool0-01806 device  5 [0000:ae:00] NVIDIA H100 80GB HBM3
#  Rank  6 Group  0 Pid 1005825 on pool0-01806 device  6 [0000:bf:00] NVIDIA H100 80GB HBM3
#  Rank  7 Group  0 Pid 1005906 on pool0-01806 device  7 [0000:e4:00] NVIDIA H100 80GB HBM3
#
#                                                              out-of-place                       in-place
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
#        (B)    (elements)                               (us)  (GB/s)  (GB/s)            (us)  (GB/s)  (GB/s)
           8             2     float     sum      -1    13.67    0.00    0.00      0    13.03    0.00    0.00      0
          16             4     float     sum      -1    13.00    0.00    0.00      0    13.07    0.00    0.00      0
          32             8     float     sum      -1    68.14    0.00    0.00      0    13.52    0.00    0.00      0
          64            16     float     sum      -1    14.92    0.00    0.01      0    14.72    0.00    0.01      0
         128            32     float     sum      -1    15.87    0.01    0.01      0    15.79    0.01    0.01      0
         256            64     float     sum      -1    16.10    0.02    0.03      0    15.77    0.02    0.03      0
         512           128     float     sum      -1    16.70    0.03    0.05      0    16.01    0.03    0.06      0
        1024           256     float     sum      -1    16.94    0.06    0.11      0    16.17    0.06    0.11      0
        2048           512     float     sum      -1    17.14    0.12    0.21      0    16.43    0.12    0.22      0
        4096          1024     float     sum      -1    23.59    0.17    0.30      0    16.46    0.25    0.44      0
        8192          2048     float     sum      -1    17.40    0.47    0.82      0    16.83    0.49    0.85      0
       16384          4096     float     sum      -1    17.93    0.91    1.60      0    17.24    0.95    1.66      0
       32768          8192     float     sum      -1    19.33    1.70    2.97      0    18.68    1.75    3.07      0
       65536         16384     float     sum      -1    19.54    3.35    5.87      0    18.85    3.48    6.08      0
      131072         32768     float     sum      -1    19.89    6.59   11.53      0    19.19    6.83   11.95      0
      262144         65536     float     sum      -1    20.43   12.83   22.45      0    19.50   13.44   23.52      0
      524288        131072     float     sum      -1    20.66   25.38   44.41      0    19.70   26.61   46.57      0
     1048576        262144     float     sum      -1    27.37   38.31   67.04      0    26.93   38.94   68.14      0
     2097152        524288     float     sum      -1    42.21   49.68   86.94      0    42.09   49.83   87.20      0
     4194304       1048576     float     sum      -1    54.19   77.39  135.44      0    53.82   77.93  136.37      0
     8388608       2097152     float     sum      -1    83.04  101.01  176.77      0    82.03  102.26  178.96      0
    16777216       4194304     float     sum      -1    123.8  135.55  237.21      0    123.0  136.35  238.61      0
    33554432       8388608     float     sum      -1    199.3  168.39  294.69      0    198.9  168.73  295.27      0
    67108864      16777216     float     sum      -1    324.7  206.67  361.67      0    324.7  206.67  361.68      0
   134217728      33554432     float     sum      -1    586.4  228.88  400.53      0    586.0  229.05  400.84      0
   268435456      67108864     float     sum      -1   1112.5  241.29  422.25      0   1113.4  241.09  421.91      0
   536870912     134217728     float     sum      -1   2151.0  249.59  436.79      0   2149.3  249.79  437.13      0
  1073741824     268435456     float     sum      -1   4029.4  266.48  466.33      0   4016.4  267.34  467.85      0
  2147483648     536870912     float     sum      -1   7939.1  270.50  473.37      0   7938.0  270.53  473.43      0
  4294967296    1073741824     float     sum      -1    15749  272.71  477.24      0    15754  272.63  477.10      0
  8589934592    2147483648     float     sum      -1    31307  274.38  480.16      0    31328  274.19  479.84      0
 17179869184    4294967296     float     sum      -1    62648  274.23  479.90      0    62636  274.28  479.99      0
# Out of bounds values : 0 OK
# Avg bus bandwidth    : 159.151
#
```

</details>

Expected results folder structure:

```text
$LLMB_WORKLOAD/experiments/
└── microbenchmark_nccl_nccl_fp8_gpus<NUM_GPUS>/<UNIX_TIMESTAMP>/
    └── <SLURM_JOB_NAME>_container-nccl_<user>_<SLURM_JOBID>/
        └── LOG_<DATE>-<JOBID>_sweep_N<NUM_NODES>/
            ├── 1_1_LOG_all_reduce_legacy_env1_args1_job<JOBID>_iter1.txt        ← Open these .txt files
            ├── 1_2_LOG_all_gather_legacy_env1_args1_job<JOBID>_iter1.txt        ←
            ├── 1_3_LOG_reduce_scatter_legacy_env1_args1_job<JOBID>_iter1.txt    ←
            ├── 1_4_LOG_alltoall_legacy_env1_args1_job<JOBID>_iter1.txt          ←
            ├── 1_5_LOG_sendrecv_legacy_env1_args1_job<JOBID>_iter1.txt          ←
            ├── 1_6_LOG_all_reduce_symmetric_env1_args1_job<JOBID>_iter1.txt     ←
            ├── 1_7_LOG_all_gather_symmetric_env1_args1_job<JOBID>_iter1.txt     ←
            ├── 1_8_LOG_reduce_scatter_symmetric_env1_args1_job<JOBID>_iter1.txt ←
            ├── 1_9_LOG_all_gather_ce_env1_args1_job<JOBID>_iter1.txt            ←
            ├── 1_10_LOG_alltoall_ce_env1_args1_job<JOBID>_iter1.txt             ←
            ├── 1_11_LOG_all_gather_gin_env1_args1_job<JOBID>_iter1.txt          ←
            ├── 1_12_LOG_reduce_scatter_gin_env1_args1_job<JOBID>_iter1.txt      ←
            ├── 1_13_LOG_alltoall_gin_d3_env1_args1_job<JOBID>_iter1.txt         ←
            ├── 1_14_LOG_alltoall_gin_d4_env1_args1_job<JOBID>_iter1.txt         ←
            ├── 1_1_LOG_all_reduce_legacy_env1_args1_job<JOBID>/                 (debug logs)
            ├── 1_1_LOG_all_reduce_legacy_env1_args1_job<JOBID>_iter1/           (per-rank logs)
            ├── *.yml files                                                (ignore - metadata)
            └── ... (similar folders/files for other tests)
```

# Prerequisites

Run `install.sh` and select the NCCL microbenchmark workload.

## Set environment variable (optional)

Only needed if not using `llmb-run`, or if you want to run `llmb-run` from outside `$LLMB_INSTALL`.

```shell
# Set your installation directory
export LLMB_INSTALL=<path to your installation directory> (e.g. /lustre/llmb/)
```

## Spectrum-X NCCL profile

Set `LLMB_NCCL_NETWORK=spx` during setup to select `config/systems-spx.toml` and `config/testset-spx.toml`. InfiniBand remains the default. Changing this variable at submission does not change an already generated launcher.

The benchmark container needs NCCL 2.28 or later, the Spectrum-X NET plugin for the node's CPU architecture, MPI-enabled [nccl-tests](https://github.com/NVIDIA/nccl-tests), Python 3, and access to an RDMA device. The external ENV plugin is optional.

### Select the profile

On a Slurm cluster, export `LLMB_INSTALL` with the path to your installation directory, then regenerate the launcher. The example uses H100 and the default virtual environment; use your GPU type and the workload environment configured in `cluster_config.yaml`.

```bash
source "$LLMB_INSTALL/venvs/microbenchmark_nccl_venv/bin/activate"
cd "$LLMB_INSTALL/llmb_repo/microbenchmarks/nccl"
LLMB_NCCL_NETWORK=spx GPU_TYPE=h100 \
  LLMB_WORKLOAD="$LLMB_INSTALL/workloads/microbenchmark_nccl" \
  ./setup_nccl_launcher.sh
```

Use the [quick start](#quick-start-llmb-run) to submit a job across at least two nodes. To switch back to InfiniBand, rerun setup with `LLMB_NCCL_NETWORK=ib`.

The profile defaults to `spcx` for `NCCL_NET`, `NCCL_NET_PLUGIN`, and `NCCL_ENV_PLUGIN`, with `NCCL_IB_TC=96` and `NCCL_IB_TIMEOUT=18`. If your cluster needs different values, pass them at submission with `--env KEY=value`. Use the same flag with `NCCL_IB_HCA` or `NCCL_SOCKET_IFNAME` to select interfaces, or with `RUN_CONF_IMAGE` to use a different container.

### Coverage

AllReduce, AllGather, ReduceScatter, Alltoall, and SendRecv check correctness across 128 KiB–16 GiB messages with both registration modes (`-R0` and `-R1`).

| Variant        | Communicators                              | Rank placement |
| -------------- | ------------------------------------------ | -------------- |
| Baseline       | All ranks                                  | Block          |
| Split (Modulo) | One GPU per node per group; MNNVL disabled | Block          |
| NoNVLink       | All ranks; MNNVL/P2P/SHM/PXN disabled      | Cyclic         |

Split tests report bandwidth per group. SendRecv reports the minimum iteration time across ranks; the other tests report the average. See the [Spectrum-X test configuration](config/testset-spx.toml) for the full benchmark parameters.

### Verify the results

The dependency check runs on one node and verifies that the container can load the NET plugin and open an RDMA device. A pass does not verify MPI startup, NCCL compatibility with the plugin, which devices NCCL selects, or connectivity between nodes.

After the run, check the result `.txt` files for correctness errors. Use the per-rank logs to confirm NCCL used the Spectrum-X NET plugin and the expected RoCE devices. When comparing runs, match the test variant, registration mode, and message size, and record the network topology and software versions.

# Run NCCL Benchmarks

## Quick Start (llmb-run)

`llmb-run` submits the launcher generated during setup. Set `--scale` to the total number of GPUs. Use at least two nodes to measure network performance between nodes.

```bash
# Navigate to your installation directory
cd $LLMB_INSTALL

# Run a benchmark (scale = total GPUs)
llmb-run submit -w microbenchmark_nccl --scale <NUM_GPUS>

# Examples
llmb-run submit -w microbenchmark_nccl --scale 8
llmb-run submit -w microbenchmark_nccl --scale 16
```

## Kubernetes (nvcre)

On a Kubernetes cluster, `llmb-run` runs the same `launch.sh` with `CLUSTER_TYPE=kubernetes`. `setup_nccl_launcher.sh` writes a Kubernetes branch into it (the whole script when the install host has no `sbatch`), which submits one test from `config/testset.toml` as an nvcre MPI WorkloadRun on `scale / GPUS_PER_NODE` nodes. A second MPI program in the same WorkloadRun fails in `MPI_Init`, so each test is its own job:

```bash
cd $LLMB_INSTALL
llmb-run submit -w microbenchmark_nccl --scale 16 --env NCCL_TEST=all_reduce_legacy

# Every test at several scales
for t in all_reduce_legacy all_gather_legacy reduce_scatter_legacy alltoall_legacy sendrecv_legacy \
         all_reduce_symmetric all_gather_symmetric reduce_scatter_symmetric all_gather_ce alltoall_ce \
         all_gather_gin reduce_scatter_gin alltoall_gin_d3 alltoall_gin_d4; do
  llmb-run submit -w microbenchmark_nccl --scale 8,16,32,64 --env NCCL_TEST=$t
done
```

The scale must be a whole number of nodes. Results are in the launcher pod's log, saved to `pod_logs/` in the experiment directory when the job finishes.

The `NCCL_*` settings of the GPU type's `config/systems.toml` entry (for example `NCCL_NET`, `NCCL_IB_SL`, `NCCL_NET_PLUGIN` and the `NCCL_DEBUG` level) are passed to every rank, as on Slurm. The rest of the entry does not apply: the `srun` options (including `--cpu-bind`) have no Kubernetes equivalent, and the MPI transport settings (`UCX_*`, `OMPI_MCA_*`) are left to nvcre, which sets them per platform. Cluster-specific NCCL/UCX settings are passed as explicit overrides and take precedence; see [Running microbenchmarks on Kubernetes](../common/README.md) for those and the other prerequisites.

## Disable UCC on older GPU drivers

MPI-linked NCCL tests (`*_perf_mpi`) initialize OpenMPI, which can load UCC's CUDA sysinfo plugin (`libucc_sysinfo_cuda.so`). On NVIDIA drivers older than v550 the run fails with:

```text
symbol lookup error: .../ucc/lib/ucc/libucc_sysinfo_cuda.so: undefined symbol: nvmlDeviceGetGpuFabricInfoV
```

H100 jobs disable UCC by default. On other GPUs, add `--env LLMB_DISABLE_UCC=1` to the submission command.
