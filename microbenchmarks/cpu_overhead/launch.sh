#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# For each dataset a user elects to use, the user is responsible for
# checking if the dataset license is fit for the intended purpose.

# Parameters
#SBATCH --exclusive
#SBATCH --job-name="cpu_overhead:microbenchmark"
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:30:00

set -eu -o pipefail

if ((BASH_VERSINFO[0] < 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] < 2))); then
    printf 'Requires Bash 4.2 or greater (running: %s).\n' "${BASH_VERSION:-not Bash}" >&2
    exit 1
fi

CLUSTER_TYPE=${CLUSTER_TYPE:-slurm}

if [[ $CLUSTER_TYPE == "slurm" && $SLURM_JOB_NUM_NODES -ne 1 ]]; then
    echo "This benchmark only supports a single node -- ${SLURM_JOB_NUM_NODES} nodes requested."
    exit 1
fi

export WORKLOAD_TYPE=microbenchmark
export WORKLOAD=cpu_overhead
export FW_VERSION=1.1.0rc5

# Kubernetes (nvcre): on the launch host, submit this script as a one-node WorkloadRun. It requests
# every GPU of the node, so no other GPU workload shares the node's CPUs (the Slurm --exclusive
# above). numactl --membind needs CAP_SYS_NICE under the RuntimeDefault seccomp profile.
if [[ $CLUSTER_TYPE == "kubernetes" && -z ${LLMB_NVCRE_POD:-} ]]; then
    LLMB_REPO=${LLMB_REPO:?LLMB_REPO is set by llmb-run}
    trtllm_commit=$(grep -A2 'trt-llm:' "$LLMB_REPO/microbenchmarks/cpu_overhead/metadata.yaml" | grep -Eo '[0-9a-f]{40}' | head -n1)
    exec python3 "$LLMB_REPO/microbenchmarks/common/nvcre_submit.py" exec \
        --name-prefix cpu-overhead --image "${RUN_CONF_IMAGE:?RUN_CONF_IMAGE is set by llmb-run}" \
        --gpus-per-node "${GPUS_PER_NODE:?GPUS_PER_NODE is set by llmb-run}" --script "${BASH_SOURCE[0]}" \
        --config-file "pytorch_kernel_launch_latency.py=$LLMB_REPO/microbenchmarks/cpu_overhead/pytorch_kernel_launch_latency.py" \
        --pod-env "GPU_TYPE=${GPU_TYPE:?GPU_TYPE is a required variable.}" \
        --pod-env "USE_CASES=${USE_CASES:-kernel_launch tokenization}" \
        --pod-env "NUM_PROMPTS=${NUM_PROMPTS:-100000}" \
        --pod-env "TRTLLM_COMMIT=$trtllm_commit" \
        --cap-add SYS_NICE --hf-token
fi

# Inside the nvcre pod: stage the gpt-oss-120b tokenizer and the TensorRT-LLM dataset script that
# llmb-install downloads on Slurm, then run each use case in place instead of through srun.
if [[ -n ${LLMB_NVCRE_POD:-} ]]; then
    export LLMB_INSTALL=/tmp/llmb
    export CPU_OVERHEAD_SCRIPT=/config/pytorch_kernel_launch_latency.py
    pod_workload=$LLMB_INSTALL/workloads/${WORKLOAD_TYPE}_${WORKLOAD}
    mkdir -p "$pod_workload"
    command -v numactl > /dev/null || { apt-get update -qq && apt-get install -y -qq numactl > /dev/null; }
    if [[ -f /app/tensorrt_llm/benchmarks/cpp/prepare_dataset.py ]]; then
        ln -sfn /app/tensorrt_llm "$pod_workload/TensorRT-LLM"
    else
        git init -q "$pod_workload/TensorRT-LLM"
        git -C "$pod_workload/TensorRT-LLM" remote add origin https://github.com/NVIDIA/TensorRT-LLM.git
        git -C "$pod_workload/TensorRT-LLM" fetch -q --depth 1 --filter=blob:none origin "${TRTLLM_COMMIT:?}"
        git -C "$pod_workload/TensorRT-LLM" checkout -q FETCH_HEAD -- benchmarks/cpp
    fi
    python3 -c "from huggingface_hub import snapshot_download; snapshot_download('openai/gpt-oss-120b', \
local_dir='$pod_workload/gpt-oss-120b', allow_patterns=['*.json', '*.txt', '*.model', '*.jinja'])"
fi

export LLMB_INSTALL=${LLMB_INSTALL:?Please set LLMB_INSTALL to the path of the installation directory for all workloads}
export LLMB_WORKLOAD=$LLMB_INSTALL/workloads/${WORKLOAD_TYPE}_${WORKLOAD}
export LLMB_REPO=${LLMB_REPO:-$LLMB_INSTALL/llmb_repo}
export LLMB_EXPERIMENT_DIR=${LLMB_EXPERIMENT_DIR:?LLMB_EXPERIMENT_DIR must be set by the configured_sbatch launcher}
export IMAGE=${RUN_CONF_IMAGE:-$LLMB_INSTALL/images/tensorrt-llm+release+${FW_VERSION}.sqsh}

export MODEL_PATH=$LLMB_WORKLOAD/gpt-oss-120b
export MOUNT_DIR=$LLMB_WORKLOAD,$LLMB_REPO:$LLMB_REPO:ro
export TRT_DIR=$LLMB_WORKLOAD/TensorRT-LLM
export RESULT_DIR=$LLMB_EXPERIMENT_DIR
export CPU_OVERHEAD_SCRIPT=${CPU_OVERHEAD_SCRIPT:-$LLMB_REPO/microbenchmarks/cpu_overhead/pytorch_kernel_launch_latency.py}
export USE_CASES=${USE_CASES:-"kernel_launch tokenization"}
export NUM_PROMPTS=${NUM_PROMPTS:-100000}

if [ ! -f "$CPU_OVERHEAD_SCRIPT" ]; then
    echo "CPU overhead benchmark script not found: $CPU_OVERHEAD_SCRIPT"
    exit 1
fi

GPU_TYPE=${GPU_TYPE:?GPU_TYPE is a required variable.}
GPU_TYPE=${GPU_TYPE,,}

# Decide binding option based on GPU_TYPE
if [ "$GPU_TYPE" == "b300" ]; then
    CPU_BIND="--physcpubind=0"
else
    CPU_BIND="--cpunodebind=0"
fi

# Pods without CAP_SYS_NICE (e.g. a Kubeflow Trainer that drops the nvcre capability patch) cannot
# set a memory policy. CPU binding alone keeps allocations on node 0 through local allocation.
MEM_BIND="--membind=0"
if [[ -n ${LLMB_NVCRE_POD:-} ]] && ! numactl --membind=0 true 2> /dev/null; then
    echo "numactl --membind is not permitted in this pod (no CAP_SYS_NICE); running with CPU binding only." >&2
    MEM_BIND=""
fi

# Loop over each use case
for value in $USE_CASES; do
    LOG_NAME=${value}_overhead

    if [ ${value} == "kernel_launch" ]; then
        CMD="cd \"$RESULT_DIR\" && numactl ${CPU_BIND} ${MEM_BIND} python \"$CPU_OVERHEAD_SCRIPT\" \
	    --start_size 4 --end_size 512 --iters 1000000"
    elif [ ${value} == "tokenization" ]; then
        export DATASET_FILE=$RESULT_DIR/dataset_1000_1000_${NUM_PROMPTS}.txt
        CMD="set -e; START_TIME=\$(date +%s); \
            python $TRT_DIR/benchmarks/cpp/prepare_dataset.py \
            --stdout --tokenizer $MODEL_PATH \
            token-norm-dist \
            --input-mean 1000 --output-mean 1000 \
            --input-stdev 0 --output-stdev 0 \
            --num-requests $NUM_PROMPTS > $DATASET_FILE; \
            END_TIME=\$(date +%s); \
            ELAPSED=\$((END_TIME - START_TIME)); \
            echo \"Tokenization time: \${ELAPSED}s\""
    fi

    if [[ -n ${LLMB_NVCRE_POD:-} ]]; then
        mkdir -p "$RESULT_DIR"
        echo "=== ${value} ==="
        bash -c "$CMD" 2>&1 | tee "${RESULT_DIR}/${LOG_NAME}.out"
        continue
    fi

    export SLURM_MPI_TYPE="pmix"
    export SRUN_OUTPUT=${RESULT_DIR}/${LOG_NAME}_%N_%j.out
    export SRUN_ERROR=${RESULT_DIR}/${LOG_NAME}_%N_%j.err

    # Run one task with all CPUs in the node allocation.
    srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_ON_NODE" --container-image "$IMAGE" \
        --container-mounts "$MOUNT_DIR" \
        --container-writable \
        --no-container-mount-home bash -c "$CMD"

    echo "Results of Benchmark: $SRUN_OUTPUT"
    echo "Error Log of Benchmark: $SRUN_ERROR"

done
