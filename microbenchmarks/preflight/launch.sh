#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

#SBATCH --job-name="preflight:microbenchmark"
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:15:00

set -u -o pipefail

if ((BASH_VERSINFO[0] < 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] < 2))); then
    printf 'Requires Bash 4.2 or greater (running: %s).\n' "${BASH_VERSION:-not Bash}" >&2
    exit 1
fi

export WORKLOAD_TYPE=microbenchmark
export WORKLOAD=preflight
export FW_VERSION=26.10.01

export LLMB_INSTALL=${LLMB_INSTALL:?Please set LLMB_INSTALL to the path of the installation directory for all workloads}
export IMAGE=${RUN_CONF_IMAGE:-$LLMB_INSTALL/images/nvidia+nemo+$FW_VERSION.sqsh}

# llmb-run provides GPU_TYPE for the NVL72 link-count and fabric checks.
export GPU_TYPE="${GPU_TYPE:-}"
GPU_TYPE="${GPU_TYPE,,}"

# Kubernetes (nvcre): on the launch host, submit this script as a one-node WorkloadRun; inside
# that pod (LLMB_NVCRE_POD=1) it runs the checks below, with the Slurm/enroot steps replaced.
CLUSTER_TYPE=${CLUSTER_TYPE:-slurm}
if [[ $CLUSTER_TYPE == "kubernetes" && -z ${LLMB_NVCRE_POD:-} ]]; then
    exec python3 "${LLMB_REPO:?LLMB_REPO is set by llmb-run}/microbenchmarks/common/nvcre_submit.py" exec \
        --name-prefix preflight --image "$IMAGE" --gpus-per-node "${GPUS_PER_NODE:?}" \
        --script "${BASH_SOURCE[0]}" --pod-env "GPU_TYPE=${GPU_TYPE}" \
        --pod-env "GPUS_PER_NODE=${GPUS_PER_NODE}" \
        --pod-env "NVL_DOMAIN=${NVL_DOMAIN:-}" \
        --pod-env "LLMB_INSTALL=/tmp/llmb" --pod-env "RUN_CONF_IMAGE=$IMAGE"
fi

STEP_IDS=()
STEP_TITLES=()
STEP_STATUSES=()
STEP_REASONS=()
PASSED_STEPS=0
WARNED_STEPS=0
FAILED_STEPS=0
SKIPPED_STEPS=0

print_banner() {
    local title="$1"
    echo
    echo "================================================================================"
    echo "${title}"
    echo "================================================================================"
}

run_step() {
    local step_id="$1"
    local title="$2"
    local cmd="$3"
    local rc=0 out status reasons=""

    print_banner "[${step_id}] ${title}"

    out=$(bash -o pipefail -c "${cmd}" 2>&1)
    rc=$?
    if [[ -n ${out} ]]; then
        printf '%s\n' "${out}"
    fi

    if [[ ${rc} -ne 0 ]] || grep -q '^\[FAILED\]' <<< "${out}"; then
        if [[ ${rc} -ne 0 ]]; then
            echo
            echo "[FAILED] exit code ${rc} (non-fatal, continuing)"
        fi
        status="FAIL"
        FAILED_STEPS=$((FAILED_STEPS + 1))
        reasons=$(sed -n 's/^\[FAILED\][[:space:]]*//p' <<< "${out}")
        if [[ -z ${reasons} && ${rc} -ne 0 ]]; then
            reasons="exit code ${rc}"
        fi
    elif grep -q '^\[WARNING\]' <<< "${out}"; then
        status="WARN"
        WARNED_STEPS=$((WARNED_STEPS + 1))
        reasons=$(sed -n 's/^\[WARNING\][[:space:]]*//p' <<< "${out}")
    elif grep -q '^\[OK\]' <<< "${out}"; then
        status="PASS"
        PASSED_STEPS=$((PASSED_STEPS + 1))
    else
        status="SKIP"
        SKIPPED_STEPS=$((SKIPPED_STEPS + 1))
        reasons=$(sed -n 's/^\[SKIP\][[:space:]]*//p' <<< "${out}")
    fi

    STEP_IDS+=("${step_id}")
    STEP_TITLES+=("${title}")
    STEP_STATUSES+=("${status}")
    STEP_REASONS+=("${reasons}")
}

join_steps_for_status() {
    local target="$1"
    local i joined=""
    for i in "${!STEP_IDS[@]}"; do
        if [[ ${STEP_STATUSES[$i]} == "${target}" ]]; then
            joined="${joined:+${joined},}${STEP_IDS[$i]}"
        fi
    done
    printf '%s' "${joined:-none}"
}

print_machine_summary() {
    local i overall="PASS" cluster="slurm" all_steps=""
    if ((FAILED_STEPS > 0)); then
        overall="FAIL"
    elif ((WARNED_STEPS > 0)); then
        overall="WARN"
    fi
    if [[ -n ${LLMB_NVCRE_POD:-} ]]; then
        cluster="kubernetes"
    fi
    for i in "${!STEP_IDS[@]}"; do
        all_steps="${all_steps:+${all_steps},}${STEP_IDS[$i]}:${STEP_STATUSES[$i]}"
    done

    print_banner "Machine-Readable Summary"
    echo "PREFLIGHT_STATUS=${overall}"
    echo "PREFLIGHT_CLUSTER=${cluster}"
    echo "PREFLIGHT_GPU_TYPE=${GPU_TYPE:-unset}"
    echo "PREFLIGHT_TOTAL=${#STEP_IDS[@]}"
    echo "PREFLIGHT_FAIL=${FAILED_STEPS}"
    echo "PREFLIGHT_WARN=${WARNED_STEPS}"
    echo "PREFLIGHT_PASS=${PASSED_STEPS}"
    echo "PREFLIGHT_SKIP=${SKIPPED_STEPS}"
    echo "PREFLIGHT_FAIL_STEPS=$(join_steps_for_status FAIL)"
    echo "PREFLIGHT_WARN_STEPS=$(join_steps_for_status WARN)"
    echo "PREFLIGHT_SKIP_STEPS=$(join_steps_for_status SKIP)"
    echo "PREFLIGHT_STEPS=${all_steps:-none}"
}

print_summary_group() {
    local status="$1"
    local count="$2"
    local i line
    ((count > 0)) || return 0
    echo
    printf '%s (%d):\n' "${status}" "${count}"
    for i in "${!STEP_IDS[@]}"; do
        if [[ ${STEP_STATUSES[$i]} == "${status}" ]]; then
            printf '  [%s] %s\n' "${STEP_IDS[$i]}" "${STEP_TITLES[$i]}"
            if [[ -n ${STEP_REASONS[$i]} ]]; then
                while IFS= read -r line; do
                    if [[ -n ${line} ]]; then
                        printf '       -> %s\n' "${line}"
                    fi
                done <<< "${STEP_REASONS[$i]}"
            fi
        fi
    done
}

print_summary() {
    print_machine_summary
    print_banner "Preflight Check Summary"
    printf 'Total: %d  |  FAIL: %d  |  WARN: %d  |  PASS: %d  |  SKIP: %d\n' \
        "${#STEP_IDS[@]}" "${FAILED_STEPS}" "${WARNED_STEPS}" "${PASSED_STEPS}" "${SKIPPED_STEPS}"
    print_summary_group "FAIL" "${FAILED_STEPS}"
    print_summary_group "WARN" "${WARNED_STEPS}"
    print_summary_group "PASS" "${PASSED_STEPS}"
    print_summary_group "SKIP" "${SKIPPED_STEPS}"
    echo
    echo "Completed at: $(date -Iseconds)"
}

print_banner "Preflight Checks Start"
echo "Host: $(hostname)"
if [[ -n ${LLMB_NVCRE_POD:-} ]]; then
    echo "Cluster: kubernetes (nvcre pod)"
    echo "Node: ${BENCHMARK_NODE_NAME:-unknown}"
else
    echo "Cluster: slurm"
    echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-unknown}"
fi
echo "GPU_TYPE: ${GPU_TYPE:-unset}"
echo "Image: ${IMAGE}"
echo "LLMB_EXPERIMENT_DIR: ${LLMB_EXPERIMENT_DIR:-unset}"
echo "Timestamp: $(date -Iseconds)"

# ------------------------------------------------------------------------------
# 1. Host CPU checks
# ------------------------------------------------------------------------------

# shellcheck disable=SC2317  # invoked indirectly via declare -f
check_cpu_governor() {
    if ! compgen -G '/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor' > /dev/null; then
        echo "[SKIP] cpufreq not available on this system (no scaling_governor files)."
        return
    fi

    local govs
    govs=$(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor)
    # Count per distinct governor: stays compact on high-core-count systems and
    # still reveals any split when cores disagree.
    printf '%s\n' "${govs}" | sort | uniq -c
    echo

    if [ "$(printf '%s\n' "${govs}" | sort -u)" = "performance" ]; then
        echo "[OK] All cores using performance governor."
    else
        echo "[WARNING] One or more cores not using performance governor."
        echo "          'performance' is recommended for benchmarking to avoid frequency scaling noise."
    fi
}

run_step "1a" "cpufreq scaling_governor - CPU frequency governor per core" \
    "$(declare -f check_cpu_governor); check_cpu_governor"

# shellcheck disable=SC2317  # invoked indirectly via declare -f
check_cpu_cstates() {
    local d=/sys/devices/system/cpu/cpu0/cpuidle
    if [ ! -d "${d}" ] || ! compgen -G "${d}/state*" > /dev/null; then
        echo "[SKIP] cpuidle not available on this system (no states under ${d})."
        return
    fi

    local count=0 disabled=0 f
    for f in "${d}"/state*; do
        [ -d "${f}" ] || continue
        count=$((count + 1))
        printf '  %s: %s (disable=%s)\n' "$(basename "${f}")" \
            "$(cat "${f}/name" 2> /dev/null)" "$(cat "${f}/disable" 2> /dev/null)"
        [ "$(cat "${f}/disable" 2> /dev/null)" = "1" ] && disabled=$((disabled + 1))
    done
    echo

    if [ "${count}" -le 2 ]; then
        echo "[WARNING] Only ${count} CPU idle state(s) exposed on cpu0."
        echo "          Deep C-states may be disabled in firmware; active cores may not reach expected boost clocks."
    elif [ "${disabled}" -gt 0 ]; then
        echo "[WARNING] ${disabled} of ${count} idle states disabled on cpu0 (disable=1)."
    else
        echo "[OK] ${count} CPU idle states exposed on cpu0, none disabled."
    fi
}

run_step "1b" "cpuidle - CPU C-state availability (boost-clock readiness)" \
    "$(declare -f check_cpu_cstates); check_cpu_cstates"

# ------------------------------------------------------------------------------
# 2. Host GPU & NVLink checks
# ------------------------------------------------------------------------------

# shellcheck disable=SC2317  # invoked indirectly via declare -f
check_gpu_ecc_remap() {
    command -v nvidia-smi > /dev/null 2>&1 || {
        echo "[FAILED] nvidia-smi not found."
        return 127
    }

    # nvidia-smi --query-gpu field availability is driver-gated: an older
    # nvidia-smi rejects the whole query at the first selector it doesn't know
    # ("not a valid field to query") rather than returning N/A. ECC and remap
    # are queried separately so an unsupported remap field can't take ECC down
    # with it, and each query degrades (via exit code) instead of failing the
    # step. Row remapping is an Ampere+ feature, so the remap fields are present
    # on H100/GB200 with a current driver; on an older driver the remap query is
    # skipped (not failed). All four remap values come from one NVML call, so the
    # count and boolean fields are gated together -- no benefit to dropping one.
    local warn=0

    echo "--- uncorrected ECC (aggregate) ---"
    local ecc ecc_rc
    ecc=$(nvidia-smi --query-gpu=pci.bus_id,name,ecc.errors.uncorrected.aggregate.total --format=csv 2>&1)
    ecc_rc=$?
    printf '%s\n' "${ecc}"
    echo
    if [ "${ecc_rc}" -ne 0 ]; then
        echo "[WARNING] uncorrected-ECC query unavailable on this driver (exit ${ecc_rc})."
        warn=1
    else
        local ecc_bad
        ecc_bad=$(printf '%s\n' "${ecc}" | awk -F',' 'NR>1 {
            for (i=1;i<=NF;i++) gsub(/^[ \t]+|[ \t]+$/,"",$i);
            if ($3~/^[0-9]+$/ && $3+0>0) print "  " $1 " (" $2 "): uncorr_ecc=" $3 }')
        if [ -n "${ecc_bad}" ]; then
            echo "[WARNING] GPU(s) report uncorrected ECC errors:"
            printf '%s\n' "${ecc_bad}"
            warn=1
        fi
    fi

    echo "--- remapped rows (uncorrectable / failure / pending) ---"
    local remap remap_rc
    remap=$(nvidia-smi --query-gpu=pci.bus_id,name,remapped_rows.uncorrectable,remapped_rows.failure,remapped_rows.pending --format=csv 2>&1)
    remap_rc=$?
    printf '%s\n' "${remap}"
    echo
    if [ "${remap_rc}" -ne 0 ]; then
        echo "[WARNING] remapped-rows query unavailable on this nvidia-smi (exit ${remap_rc}); row-remap health not verified."
        echo "          Row remapping is an Ampere+ feature; a current driver on supported GPUs should expose it."
        warn=1
    else
        # uncorrectable is a count; failure/pending are Yes/No booleans.
        local remap_bad
        remap_bad=$(printf '%s\n' "${remap}" | awk -F',' 'NR>1 {
            for (i=1;i<=NF;i++) gsub(/^[ \t]+|[ \t]+$/,"",$i);
            if (($3~/^[0-9]+$/ && $3+0>0) || toupper($4)=="YES" || toupper($5)=="YES")
                print "  " $1 " (" $2 "): remap_uncorr=" $3 " remap_fail=" $4 " remap_pending=" $5 }')
        if [ -n "${remap_bad}" ]; then
            echo "[WARNING] GPU(s) report uncorrectable row remaps, remap failures, or pending remaps:"
            printf '%s\n' "${remap_bad}"
            warn=1
        fi
    fi

    echo
    if [ "${warn}" -eq 0 ]; then
        echo "[OK] No uncorrected ECC errors or row-remap failures/pending reported."
    fi
}

run_step "2a" "nvidia-smi ECC + remapped rows - GPU memory health" \
    "$(declare -f check_gpu_ecc_remap); check_gpu_ecc_remap"

# shellcheck disable=SC2317  # invoked indirectly via declare -f
check_nvlink_state() {
    command -v nvidia-smi > /dev/null 2>&1 || {
        echo "[FAILED] nvidia-smi not found."
        return 127
    }

    # Capture nvlink -s once and reuse it for display and both counts: a link
    # flapping between separate calls would otherwise desync display vs analysis,
    # and it avoids re-running on large topologies.
    local nvlink nvlink_rc
    nvlink=$(nvidia-smi nvlink -s 2>&1)
    nvlink_rc=$?
    echo "--- nvidia-smi nvlink -s ---"
    printf '%s\n' "${nvlink}"
    echo

    if [ "${nvlink_rc}" -ne 0 ]; then
        echo "[SKIP] nvidia-smi nvlink -s failed (exit ${nvlink_rc}); skipping NVLink checks (not treated as healthy)."
        return 0
    fi

    local inactive up expected_links
    inactive=$(grep -ciE 'inactive' <<< "${nvlink}" || true)
    if [ "${inactive}" -gt 0 ]; then
        echo "[WARNING] ${inactive} NVLink(s) reported inactive."
    fi

    # NVL72 node totals: four GPUs with 18 links each on GB200/GB300 or 36 on Rubin.
    case "${GPU_TYPE:-}" in
        gb200 | gb300) expected_links=72 ;;
        vr) expected_links=144 ;;
        *)
            if [ "${inactive}" -eq 0 ]; then
                echo "[OK] No NVLinks reported inactive."
            fi
            return 0
            ;;
    esac

    up=$(grep -c 'GB/s' <<< "${nvlink}" || true)
    echo "NVLink links reporting bandwidth: ${up} (expected ${expected_links} on ${GPU_TYPE} NVL72)."
    if [ "${up}" -eq "${expected_links}" ]; then
        echo "[OK] ${expected_links} NVLinks up on ${GPU_TYPE}."
    else
        echo "[WARNING] Expected ${expected_links} NVLinks up on ${GPU_TYPE}, found ${up}."
    fi

    # Fabric (NVSwitch) registration must complete for multi-node NVLink.
    # An older nvidia-smi that rejects the fields cannot verify registration.
    local fabric fabric_rc fabric_bad
    fabric=$(nvidia-smi --query-gpu=pci.bus_id,name,fabric.state,fabric.status --format=csv 2>&1)
    fabric_rc=$?
    echo "--- per-GPU fabric state/status ---"
    printf '%s\n' "${fabric}"
    echo
    if [ "${fabric_rc}" -ne 0 ]; then
        echo "[WARNING] fabric-state query unavailable on this nvidia-smi (exit ${fabric_rc}); GPU fabric registration not verified."
    else
        fabric_bad=$(printf '%s\n' "${fabric}" | awk -F',' 'NR>1 {
            gsub(/^[ \t]+|[ \t]+$/,"",$3); gsub(/^[ \t]+|[ \t]+$/,"",$4);
            if ($3!="Completed" || $4!="Success")
                print "  " $1 ": fabric.state=" $3 " fabric.status=" $4
        }')
        if [ -n "${fabric_bad}" ]; then
            echo "[WARNING] GPU fabric not fully registered (expected state=Completed, status=Success):"
            printf '%s\n' "${fabric_bad}"
        else
            echo "[OK] GPU fabric registration complete on all GPUs (state=Completed, status=Success)."
        fi
    fi
}

run_step "2b" "nvidia-smi nvlink -s + fabric state - NVLink/fabric up" \
    "$(declare -f check_nvlink_state); check_nvlink_state"

# shellcheck disable=SC2317  # invoked indirectly via declare -f
check_nvlink_ber() {
    command -v nvidia-smi > /dev/null 2>&1 || {
        echo "[FAILED] nvidia-smi not found."
        return 127
    }

    # Capture with exit status so a failed nvlink -e isn't mistaken for "no BER
    # of concern" (empty grep). Each link reports "Effective BER:" and
    # "Symbol BER:"; 15e-255 is the healthy baseline (effectively zero).
    local raw raw_rc
    raw=$(nvidia-smi nvlink -e 2>&1)
    raw_rc=$?
    if [ "${raw_rc}" -ne 0 ]; then
        printf '%s\n' "${raw}"
        echo "[SKIP] nvidia-smi nvlink -e failed (exit ${raw_rc}); skipping BER check (not treated as healthy)."
        return 0
    fi

    local out
    out=$(printf '%s\n' "${raw}" | grep 'BER:' | grep -v '15e-255' || true)
    if [ -z "${out}" ]; then
        echo "[OK] No NVLink BER values of concern reported."
    else
        printf '%s\n' "${out}"
        echo
        echo "[WARNING] Non-baseline NVLink BER values reported (see above)."
    fi
}

run_step "2c" "nvidia-smi nvlink -e - NVLink bit-error-rate" \
    "$(declare -f check_nvlink_ber); check_nvlink_ber"

# ------------------------------------------------------------------------------
# 3. Host network readiness checks
# ------------------------------------------------------------------------------

# shellcheck disable=SC2317  # invoked indirectly via declare -f
check_ib_port_state() {
    local base=/sys/class/infiniband
    [ -d "${base}" ] || {
        echo "[WARNING] No RDMA/InfiniBand devices found (${base} absent)."
        echo "          InfiniBand, Spectrum-X (RoCE), and EFA devices register here; expected only on TCP-only/single-node hosts."
        return
    }

    local dev port state phys any_down=0 ports_checked=0
    for dev in "${base}"/*; do
        [ -e "${dev}" ] || continue
        for port in "${dev}"/ports/*; do
            [ -d "${port}" ] || continue
            ports_checked=$((ports_checked + 1))
            state=$(cat "${port}/state" 2> /dev/null)
            phys=$(cat "${port}/phys_state" 2> /dev/null)
            printf '  %s port %s: state=%s phys_state=%s\n' \
                "$(basename "${dev}")" "$(basename "${port}")" "${state}" "${phys}"
            case "${state}" in *ACTIVE*) ;; *) any_down=1 ;; esac
        done
    done
    if [ "${ports_checked}" -eq 0 ]; then
        echo "[WARNING] No RDMA/InfiniBand ports found under ${base}."
        echo "          InfiniBand, Spectrum-X (RoCE), and EFA devices register here; check RDMA driver/passthrough setup."
        return
    fi
    echo
    if [ "${any_down}" -eq 0 ]; then
        echo "[OK] All RDMA/InfiniBand ports report state ACTIVE."
    else
        echo "[WARNING] One or more RDMA/InfiniBand ports are not ACTIVE (see above)."
        echo "          This may be normal -- not every port is necessarily wired or in use -- or it"
        echo "          may indicate a link problem. Confirm the set of ports that should be active"
        echo "          for this system with your cluster administrator."
    fi
}

run_step "3a" "RDMA/IB port state - /sys/class/infiniband port up/active" \
    "$(declare -f check_ib_port_state); check_ib_port_state"

# shellcheck disable=SC2317  # invoked indirectly via declare -f
check_ibgda_readiness() {
    # IBGDA (InfiniBand GPUDirect Async -- NVSHMEM's GPU-initiated transport) can run two ways:
    #   1. Default path  -> needs the nvidia kernel module loaded with
    #      PeerMappingOverride=1 (NVreg_RegistryDwords="PeerMappingOverride=1;").
    #   2. CPU-assisted path (NVSHMEM 3.0+, NVSHMEM_IBGDA_NIC_HANDLER=cpu) -> does NOT need
    #      PeerMappingOverride, but relies on the GDRCopy kernel driver (gdrdrv).
    # Either path is sufficient, so only warn when neither is satisfied.

    local peer_ok=0 gdr_ok=0 regdwords=""

    # --- Method 1: PeerMappingOverride on the nvidia kernel module ---
    # Anchor on the exact param: a bare 'RegistryDwords' substring also matches the
    # distinct 'RegistryDwordsPerDevice' line, which is just noise here.
    if [ -r /proc/driver/nvidia/params ]; then
        regdwords=$(grep -iE '^[[:space:]]*RegistryDwords[[:space:]]*:' /proc/driver/nvidia/params 2> /dev/null)
    fi
    if [ -r /sys/module/nvidia/parameters/NVreg_RegistryDwords ]; then
        regdwords="${regdwords} $(cat /sys/module/nvidia/parameters/NVreg_RegistryDwords 2> /dev/null)"
    fi
    printf '  nvidia RegistryDwords: %s\n' "${regdwords:-(unavailable)}"
    if grep -Eqi 'PeerMappingOverride[[:space:]]*=[[:space:]]*1' <<< "${regdwords}"; then
        peer_ok=1
    fi

    # --- Method 2: GDRCopy kernel driver (gdrdrv) for the CPU-assisted path ---
    if [ -e /dev/gdrdrv ]; then
        gdr_ok=1
        echo "  GDRCopy: /dev/gdrdrv present"
    elif lsmod 2> /dev/null | grep -q '^gdrdrv'; then
        gdr_ok=1
        echo "  GDRCopy: gdrdrv kernel module loaded"
    else
        echo "  GDRCopy: gdrdrv not found (no /dev/gdrdrv, module not loaded)"
    fi
    echo

    if [ "${peer_ok}" -eq 1 ]; then
        echo "[OK] PeerMappingOverride=1 set -> default IBGDA path is available."
    elif [ "${gdr_ok}" -eq 1 ]; then
        echo "[OK] PeerMappingOverride not set, but GDRCopy (gdrdrv) is present ->"
        echo "     CPU-assisted IBGDA path is available (NVSHMEM_IBGDA_NIC_HANDLER=cpu)."
    else
        echo "[WARNING] No viable IBGDA path detected."
        echo "          Default IBGDA needs the nvidia module loaded with"
        echo '          NVreg_RegistryDwords="PeerMappingOverride=1;"; the CPU-assisted path'
        echo "          needs the GDRCopy kernel driver (gdrdrv). Neither was found, so"
        echo "          NVSHMEM GPU-initiated workloads may fall back to slower transports."
    fi
}

run_step "3b" "IBGDA readiness - PeerMappingOverride or GDRCopy for NVSHMEM GPU-initiated transport" \
    "$(declare -f check_ibgda_readiness); check_ibgda_readiness"

# ------------------------------------------------------------------------------
# 4-6. Orchestrator & container runtime checks (Kubernetes pod vs. Slurm/Enroot)
# ------------------------------------------------------------------------------

# shellcheck disable=SC2317  # invoked indirectly via declare -f
imex_applicable() {
    local domain="${NVL_DOMAIN:-}" node_gpus="${GPUS_PER_NODE:-}"
    if ! [[ ${domain} =~ ^[1-9][0-9]*$ && ${node_gpus} =~ ^[1-9][0-9]*$ ]]; then
        echo "[SKIP] NVL_DOMAIN and GPUs per node must both be known to check IMEX."
        return 1
    fi
    if ((domain <= node_gpus)); then
        echo "[SKIP] NVLink domain fits within one node; IMEX check not applicable."
        return 1
    fi
}

if [[ -n ${LLMB_NVCRE_POD:-} ]]; then
    # shellcheck disable=SC2317  # invoked indirectly via declare -f
    check_k8s_gpu() {
        command -v nvidia-smi > /dev/null 2>&1 || {
            echo "[FAILED] nvidia-smi not found."
            return 127
        }

        local output rc gpu_count
        output=$(nvidia-smi -L 2>&1)
        rc=$?
        printf '%s\n' "${output}"
        echo
        if [[ ${rc} -ne 0 ]]; then
            echo "[FAILED] nvidia-smi -L returned exit code ${rc}."
            return "${rc}"
        fi

        local expected="${GPUS_PER_NODE:-${JOB_TOTAL_GPUS:-}}"
        gpu_count=$(grep -cE '^GPU [0-9]+:' <<< "${output}" || true)
        if [[ ${gpu_count} -eq 0 ]]; then
            echo "[FAILED] No GPUs visible inside the pod."
            return 1
        elif [[ ${expected} =~ ^[0-9]+$ && ${gpu_count} -lt ${expected} ]]; then
            echo "[FAILED] Expected ${expected} GPU(s) visible inside the pod, found ${gpu_count}."
            return 1
        else
            echo "[OK] ${gpu_count} GPU(s) visible inside the pod."
        fi
    }

    # shellcheck disable=SC2317  # invoked indirectly via declare -f
    check_k8s_rdma() {
        echo "--- /sys/class/infiniband ---"
        ls -1 /sys/class/infiniband/ 2> /dev/null || echo "(none)"
        echo "--- /dev/infiniband ---"
        ls -1 /dev/infiniband/ 2> /dev/null || echo "(none)"
        echo
        if ! compgen -G '/sys/class/infiniband/*' > /dev/null; then
            echo "[FAILED] No RDMA devices visible in /sys/class/infiniband inside the pod."
            return 1
        fi
        if ! compgen -G '/dev/infiniband/uverbs*' > /dev/null; then
            echo "[FAILED] RDMA HCAs appear in /sys/class/infiniband, but no /dev/infiniband/uverbs* devices are exposed to the pod."
            return 1
        fi

        local uverbs uverbs_name ibdev accessible=0 matched=0
        for uverbs in /dev/infiniband/uverbs*; do
            [ -c "${uverbs}" ] || continue
            uverbs_name=$(basename "${uverbs}")
            if (: <> "${uverbs}") 2> /dev/null; then
                accessible=$((accessible + 1))
                ibdev=$(cat "/sys/class/infiniband_verbs/${uverbs_name}/ibdev" 2> /dev/null || true)
                if [ -n "${ibdev}" ] && [ -e "/sys/class/infiniband/${ibdev}" ]; then
                    matched=$((matched + 1))
                    printf '  %s -> %s (open OK)\n' "${uverbs}" "${ibdev}"
                else
                    printf '  %s (open OK)\n' "${uverbs}"
                fi
            else
                printf '  %s (cannot open)\n' "${uverbs}"
            fi
        done
        echo
        if [ "${accessible}" -eq 0 ]; then
            echo "[FAILED] Found /dev/infiniband/uverbs* entries, but none could be opened read/write inside the pod."
            return 1
        elif [ -d /sys/class/infiniband_verbs ] && [ "${matched}" -eq 0 ]; then
            echo "[FAILED] Accessible /dev/infiniband/uverbs* devices do not map to any HCA in /sys/class/infiniband."
            return 1
        elif [ "${matched}" -gt 0 ]; then
            echo "[OK] ${matched} RDMA uverbs device(s) opened and matched to /sys/class/infiniband HCA(s)."
        else
            echo "[OK] ${accessible} RDMA uverbs device(s) opened read/write inside the pod."
        fi
    }

    # shellcheck disable=SC2317  # invoked indirectly via declare -f
    check_k8s_imex() {
        imex_applicable || return 0
        echo "channels:"
        ls -1 /dev/nvidia-caps-imex-channels/ 2> /dev/null || echo "(none)"
        echo
        if compgen -G '/dev/nvidia-caps-imex-channels/channel*' > /dev/null; then
            echo "[OK] IMEX channel devices are visible inside the pod."
        else
            echo "[WARNING] No IMEX channel devices visible inside the pod."
            echo "          Cross-node NVLink (NVLink IPC) requires IMEX channels exposed"
            echo "          to the pod; check the cluster's IMEX / ComputeDomain setup."
        fi
    }

    run_step "4a" "nvidia-smi -L - GPU visibility inside the pod" \
        "$(declare -f check_k8s_gpu); check_k8s_gpu"
    run_step "4b" "RDMA devices - /sys/class/infiniband inside the pod" \
        "$(declare -f check_k8s_rdma); check_k8s_rdma"
    run_step "4c" "IMEX - IMEX channels visible inside the pod" \
        "$(declare -f imex_applicable check_k8s_imex); check_k8s_imex"
else
    # --- 4. Slurm scheduler checks ---

    # shellcheck disable=SC2317  # invoked indirectly via declare -f
    check_slurm_topology() {
        if ! command -v scontrol > /dev/null 2>&1; then
            echo "[FAILED] scontrol command not found."
            return 127
        fi

        local topology rc
        topology=$(scontrol show topology)
        rc=$?
        if [[ -n ${topology} ]]; then
            printf "%s\n" "${topology}"
        fi

        echo
        if [[ ${rc} -ne 0 ]]; then
            echo "[FAILED] scontrol show topology returned exit code ${rc}."
            return "${rc}"
        fi

        if [[ -z ${topology//[[:space:]]/} ]]; then
            echo "[FAILED] scontrol show topology returned empty output."
            echo "         Slurm topology should be configured for benchmark clusters that"
            echo "         span more than one rack or network switch."
            return 1
        fi

        echo "[OK] scontrol show topology returned topology data."
    }

    # shellcheck disable=SC2317  # invoked indirectly via declare -f
    check_slurm_mpi_pmix() {
        local output rc
        output=$(srun --mpi=list 2>&1)
        rc=$?
        printf '%s\n' "${output}"
        echo

        if [[ ${rc} -ne 0 ]]; then
            echo "[FAILED] srun --mpi=list returned exit code ${rc}."
            return "${rc}"
        fi

        if grep -qiE "(^|[[:space:]])pmix" <<< "${output}"; then
            echo "[OK] PMIx MPI plugin is available."
        else
            echo "[FAILED] PMIx MPI plugin not listed by 'srun --mpi=list'."
            echo "         LLMB recipes invoke Slurm with --mpi=pmix; Slurm must be built with --with-pmix."
            return 1
        fi
    }

    run_step "4a" "scontrol show topology - Slurm topology configuration is present" \
        "$(declare -f check_slurm_topology); check_slurm_topology"
    run_step "4b" "srun --mpi=list - Slurm PMIx MPI plugin available" \
        "$(declare -f check_slurm_mpi_pmix); check_slurm_mpi_pmix"

    # --- 5. Enroot configuration checks ---

    # shellcheck disable=SC2317  # invoked indirectly via declare -f
    check_enroot_conf() {
        local conf_files=() f
        [ -f /etc/enroot/enroot.conf ] && conf_files+=("/etc/enroot/enroot.conf")
        if [ -d /etc/enroot/enroot.conf.d ]; then
            for f in /etc/enroot/enroot.conf.d/*.conf; do
                [ -f "${f}" ] && conf_files+=("${f}")
            done
        fi

        if [ "${#conf_files[@]}" -eq 0 ]; then
            echo "[WARNING] Neither /etc/enroot/enroot.conf nor /etc/enroot/enroot.conf.d/*.conf found; cannot verify ENROOT_ROOTFS_WRITABLE or ENROOT_REMAP_ROOT."
            return
        fi

        for f in "${conf_files[@]}"; do
            echo "--- ${f} (non-comment lines) ---"
            grep -v "^[[:space:]]*#" "${f}" | grep -v "^[[:space:]]*$" \
                || echo "(all lines commented or empty)"
        done

        echo
        echo "--- enroot.conf diagnostics ---"
        local var val line raw re
        for var in ENROOT_ROOTFS_WRITABLE ENROOT_REMAP_ROOT; do
            val=""
            re="^[[:space:]]*(export[[:space:]]+)?${var}([[:space:]]*=[[:space:]]*|[[:space:]]+)(.*)$"
            for f in "${conf_files[@]}"; do
                while IFS= read -r line || [ -n "${line}" ]; do
                    [[ ${line} =~ ^[[:space:]]*# ]] && continue
                    if [[ ${line} =~ ${re} ]]; then
                        raw="${BASH_REMATCH[3]}"
                        raw="${raw%%#*}"
                        raw="${raw#"${raw%%[![:space:]]*}"}"
                        raw="${raw%"${raw##*[![:space:]]}"}"
                        case "${raw}" in
                            \"*\" | \'*\') raw="${raw:1:${#raw}-2}" ;;
                        esac
                        [[ -n ${val} ]] || val="${raw,,}"
                    fi
                done < "${f}"
            done
            if [[ ${val} =~ ^(y|yes|true|1)$ ]]; then
                echo "[OK] ${var} enabled (${val})."
            else
                echo "[WARNING] ${var} not enabled (found '${val:-unset}'; expected y, yes, true, or 1)."
                if [ "${var}" = "ENROOT_ROOTFS_WRITABLE" ]; then
                    echo "          LLMB setup and launch paths expect writable container filesystems."
                else
                    echo "          LLMB recipes recommend remapping root in containerized Slurm jobs."
                fi
            fi
        done
    }

    # shellcheck disable=SC2317  # invoked indirectly via declare -f
    enroot_environ_has_nonempty_assignment() {
        local envdir="$1"
        local var_name="$2"
        local f line value

        for f in "${envdir}"/*.env; do
            [ -f "$f" ] || continue
            while IFS= read -r line || [ -n "${line}" ]; do
                [[ ${line} =~ ^[[:space:]]*${var_name}[[:space:]]*= ]] || continue
                value="${line#*=}"
                value="${value#"${value%%[![:space:]]*}"}"
                value="${value%"${value##*[![:space:]]}"}"
                case "${value}" in
                    \"*\" | \'*\')
                        value="${value:1:${#value}-2}"
                        value="${value#"${value%%[![:space:]]*}"}"
                        value="${value%"${value##*[![:space:]]}"}"
                        ;;
                esac
                [ -n "${value}" ] && return 0
            done < "$f"
        done

        return 1
    }

    # shellcheck disable=SC2317  # invoked indirectly via declare -f
    check_enroot_environ() {
        local envdir="/etc/enroot/environ.d"

        echo "--- ${envdir}/ contents ---"
        if [ ! -d "${envdir}" ]; then
            echo "[WARNING] ${envdir}/ directory not found; cannot verify container network/HCA environment."
            return
        fi

        local env_files=("${envdir}"/*.env)
        if [ ! -e "${env_files[0]}" ]; then
            echo "(no .env files found)"
            env_files=()
        fi

        for f in "${env_files[@]}"; do
            [ -f "$f" ] || continue
            printf "# %s\n" "$(basename "$f")"
            cat "$f"
            echo
        done

        echo "--- environ.d diagnostics ---"
        if [ "${#env_files[@]}" -le 1 ]; then
            echo "[WARNING] Only ${#env_files[@]} env file(s) in environ.d -- likely bare defaults."
            echo "          Cluster-specific files (NCCL, Mellanox, NVIDIA, UCX) appear missing."
            echo "          This is a common cause of hard-to-debug failures when containers"
            echo "          do not inherit the required network/GPU environment."
        fi
        if enroot_environ_has_nonempty_assignment "${envdir}" "MELLANOX_VISIBLE_DEVICES"; then
            echo "[OK] MELLANOX_VISIBLE_DEVICES is configured in environ.d (restricts which HCAs are exposed to the container)."
        elif enroot_environ_has_nonempty_assignment "${envdir}" "NCCL_IB_HCA" \
            && enroot_environ_has_nonempty_assignment "${envdir}" "NVSHMEM_HCA_LIST"; then
            echo "[OK] NCCL_IB_HCA and NVSHMEM_HCA_LIST are configured in environ.d."
        elif enroot_environ_has_nonempty_assignment "${envdir}" "NCCL_IB_HCA"; then
            echo "[WARNING] NCCL_IB_HCA is configured, but NVSHMEM_HCA_LIST is not."
            echo "          NCCL settings do not constrain every recipe; NVSHMEM-based workloads"
            echo "          may still select other HCAs unless NVSHMEM_HCA_LIST is configured too."
        else
            echo "[WARNING] HCA selection is incomplete in environ.d."
            echo "          Set MELLANOX_VISIBLE_DEVICES, or set both NCCL_IB_HCA and NVSHMEM_HCA_LIST."
            echo "          This matters for NVSHMEM-based recipes, which do not rely on NCCL for HCA selection."
        fi
    }

    run_step "5a" "enroot config - enroot.conf" \
        "$(declare -f check_enroot_conf); check_enroot_conf"
    run_step "5b" "enroot config - environ.d" \
        "$(declare -f enroot_environ_has_nonempty_assignment); $(declare -f check_enroot_environ); check_enroot_environ"

    # --- 6. In-container runtime checks ---

    # shellcheck disable=SC2317  # invoked indirectly via declare -f
    check_container_gpu() {
        local image="$1"
        local output rc gpu_count

        output=$(srun --nodes=1 --ntasks=1 \
            --container-image "${image}" \
            --container-writable --no-container-mount-home \
            nvidia-smi -L 2>&1)
        rc=$?
        printf '%s\n' "${output}"
        echo

        if [[ ${rc} -ne 0 ]]; then
            echo "[FAILED] srun nvidia-smi -L inside container returned exit code ${rc}."
            return "${rc}"
        fi

        local expected="${GPUS_PER_NODE:-${JOB_TOTAL_GPUS:-}}"
        gpu_count=$(grep -cE '^GPU [0-9]+:' <<< "${output}" || true)
        if [[ ${gpu_count} -eq 0 ]]; then
            echo "[FAILED] No GPUs visible inside the container."
            return 1
        elif [[ ${expected} =~ ^[0-9]+$ && ${gpu_count} -lt ${expected} ]]; then
            echo "[FAILED] Expected ${expected} GPU(s) visible inside the container, found ${gpu_count}."
            return 1
        else
            echo "[OK] ${gpu_count} GPU(s) visible inside the container."
        fi
    }

    # shellcheck disable=SC2317  # invoked indirectly via declare -f
    check_container_slurm_pytorch_hook() {
        local image="$1"
        local output rc

        output=$(env -u MASTER_ADDR -u MASTER_PORT -u WORLD_SIZE \
            srun --nodes=1 --ntasks=1 \
            --container-image "${image}" \
            --container-writable --no-container-mount-home \
            bash -c 'env | grep -E "^(MASTER_ADDR|MASTER_PORT|WORLD_SIZE|LOCAL_RANK|RANK)=" | sort || true' 2>&1)
        rc=$?
        printf '%s\n' "${output}"
        echo

        if [[ ${rc} -ne 0 ]]; then
            echo "[FAILED] srun bash inside container returned exit code ${rc}."
            return "${rc}"
        fi

        local missing=()
        local var
        for var in MASTER_ADDR MASTER_PORT WORLD_SIZE; do
            if ! grep -q "^${var}=[^[:space:]]" <<< "${output}"; then
                missing+=("${var}")
            fi
        done

        if [[ ${#missing[@]} -eq 0 ]]; then
            echo "[OK] MASTER_ADDR, MASTER_PORT, and WORLD_SIZE are set inside the container."
            echo "     Enroot extra hook '50-slurm-pytorch.sh' appears to be installed and configured."
        else
            echo "[FAILED] Missing PyTorch hook vars inside the container: ${missing[*]}"
            echo "         Enroot extra hook '50-slurm-pytorch.sh' is missing or not configured."
            echo "         LLMB recipes rely on this hook to populate MASTER_ADDR/MASTER_PORT/WORLD_SIZE"
            echo "         from Slurm env vars at container start."
            echo "         See https://github.com/NVIDIA/enroot/tree/main/conf/hooks/extra"
            return 1
        fi
    }

    # shellcheck disable=SC2317  # invoked indirectly via declare -f
    check_container_imex() {
        local image="$1"
        local output rc

        imex_applicable || return 0

        # Check what the job's container actually sees, independent of how IMEX is
        # set up on the host (systemd service, Slurm prolog, etc.). Cross-node
        # NVLink (NVLink IPC) needs IMEX channel devices exposed inside the container.
        # shellcheck disable=SC2016  # single quotes intentional: body runs inside the container, not expanded by the host shell
        output=$(srun --nodes=1 --ntasks=1 \
            --container-image "${image}" \
            --container-writable --no-container-mount-home \
            bash -c 'echo "channels:"; ls -1 /dev/nvidia-caps-imex-channels/ 2>/dev/null || echo "(none)"' 2>&1)
        rc=$?
        printf '%s\n' "${output}"
        echo

        if [[ ${rc} -ne 0 ]]; then
            echo "[FAILED] srun IMEX check inside container returned exit code ${rc}."
            return "${rc}"
        fi

        if grep -qE '^channel[0-9]' <<< "${output}"; then
            echo "[OK] IMEX channel devices are visible inside the container."
        else
            echo "[WARNING] No IMEX channel devices visible inside the container."
            echo "          Cross-node NVLink (NVLink IPC) requires IMEX channels exposed"
            echo "          to the container; check the IMEX setup and container device passthrough."
        fi
    }

    run_step "6a" "srun container nvidia-smi -L - GPU visibility inside container" \
        "$(declare -f check_container_gpu); check_container_gpu \"\${IMAGE}\""
    run_step "6b" "srun container env - 50-slurm-pytorch.sh hook sets MASTER_ADDR, MASTER_PORT, WORLD_SIZE" \
        "$(declare -f check_container_slurm_pytorch_hook); check_container_slurm_pytorch_hook \"\${IMAGE}\""
    run_step "6c" "srun container IMEX - IMEX channels visible inside container" \
        "$(declare -f imex_applicable check_container_imex); check_container_imex \"\${IMAGE}\""
fi

print_summary

exit 0
