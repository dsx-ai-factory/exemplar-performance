#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Submit a microbenchmark to an nvcre-managed Kubernetes cluster as a WorkloadRun.

Called from a microbenchmark's launch.sh when llmb-run runs it with CLUSTER_TYPE=kubernetes.
It reads the NVCRE_* settings llmb-run exports from the cluster config's ``kubernetes:`` block,
writes the manifest to LLMB_EXPERIMENT_DIR, submits it with ``nvcrectl workloadrun run``, records
the WorkloadRun in LLMB_EXPERIMENT_DIR/.nvcre_jobs.json (where llmb-run looks it up to track the
job and pull its pod logs), and prints the Task 0 block llmb-run parses.

  exec  one node; runs a bash script inside the workload container
  nccl  one test from nccl/config/testset.toml through the nvcre MPI framework

Only the standard library is used, except tomllib (Python 3.11+) for ``nccl``.
"""

import argparse
import base64
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import uuid
from pathlib import Path

API_VERSION = 'nvcre.nvidia.com/v1alpha1'
REGISTRY_FILE = '.nvcre_jobs.json'
MPIRUN = '/usr/local/mpi/bin/mpirun'
NCCL_TESTS_BIN = '/usr/local/bin'
# Forwarded from the launch environment to every MPI rank, so cluster-specific NCCL/UCX settings
# (HCA names, plugins, channel counts) are explicit cluster-config or `llmb-run -e` overrides.
FORWARD_ENV_PREFIXES = ('NCCL_', 'UCX_', 'OMPI_MCA_', 'SHARP_', 'NVSHMEM_', 'CUDA_CACHE_')
# Settings of the NCCL launch.sh itself, not of NCCL.
NOT_FORWARDED = ('NCCL_TEST', 'NCCL_TESTSET', 'NCCL_SYSTEMS')
# Rank-local NCCL debug files are written inside the worker pods, which are gone after the run.
DROP_SWEEP_ENVS = ('NCCL_DEBUG_FILE', 'NCCL_DEBUG_SUBSYS', 'NCCL_DEBUG')
# Only the NCCL settings of a systems.toml system apply on Kubernetes: nvcre sets the MPI transport
# (UCX, OpenMPI MCA, UCC) per platform, and srun options have no equivalent.
SYSTEM_ENV_PREFIX = 'NCCL_'
SHELL_VAR = re.compile(r'\$\{(\w+)(?::-([^}]*))?\}|\$(\w+)')
DNS_LABEL_MAX = 63


def required_env(name):
    value = os.environ.get(name)
    if not value:
        sys.exit(f'nvcre_submit: {name} is not set (llmb-run sets it for Kubernetes clusters)')
    return value


def workloadrun_name(prefix):
    readable = re.sub(r'[^a-z0-9-]+', '-', prefix.lower()).strip('-')
    suffix = uuid.uuid4().hex[:6]
    return f'{readable[: DNS_LABEL_MAX - len(suffix) - 1].rstrip("-")}-{suffix}'


def base_spec(image, num_nodes, gpus_per_node, framework, hf_token=False):
    """WorkloadRun spec fields shared by every microbenchmark, from the NVCRE_* environment.

    HF_TOKEN is injected only when ``hf_token`` is set, so pods that report their environment
    (preflight, llmb_collector) never hold it.
    """
    spec = {
        'image': image,
        'numNodes': num_nodes,
        'gpusPerNode': gpus_per_node,
        'framework': framework,
        'orchestration': {
            'placement': 'Unpinned',
            'timeoutPerJob': os.environ.get('NVCRE_TIMEOUT_PER_JOB') or '60m',
        },
    }
    selector = os.environ.get('NVCRE_NODE_SELECTOR_JSON')
    if selector:
        spec['target'] = {'nodeSelector': json.loads(selector)}
    env = [{'name': 'BENCHMARK_NODE_NAME', 'valueFrom': {'fieldRef': {'fieldPath': 'spec.nodeName'}}}]
    hf_secret = os.environ.get('NVCRE_HF_TOKEN_SECRET_NAME')
    if hf_token and hf_secret:
        key = os.environ.get('NVCRE_HF_TOKEN_SECRET_KEY') or 'token'
        env.append({'name': 'HF_TOKEN', 'valueFrom': {'secretKeyRef': {'name': hf_secret, 'key': key}}})
    spec['env'] = env
    pull_secret = os.environ.get('NVCRE_IMAGE_PULL_SECRET')
    if pull_secret:
        spec['imagePullSecrets'] = [{'name': pull_secret}]
    gang = os.environ.get('NVCRE_GANG_SCHEDULER_NAME')
    if gang:
        spec['gangScheduler'] = {'schedulerName': gang}
    return spec


def add_capabilities(spec, capabilities):
    """Grant extra Linux capabilities to the workload container (e.g. SYS_NICE for numactl --membind)."""
    if not capabilities:
        return
    container = {'name': 'node', 'securityContext': {'capabilities': {'add': list(capabilities)}}}
    patch = {
        'manager': 'benchmark.nvidia.com/capabilities',
        'trainingRuntimeSpec': {
            'template': {
                'spec': {
                    'replicatedJobs': [
                        {'name': 'node', 'template': {'spec': {'template': {'spec': {'containers': [container]}}}}}
                    ]
                }
            }
        },
    }
    spec['overrides'] = [{'jobTemplate': {'spec': {'workload': {'trainJob': {'runtimePatches': [patch]}}}}, 'when': {}}]


def tar_b64(source_dir):
    """A directory as a base64 gzip tarball, small enough to ship in the WorkloadRun's config map."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tar:
        tar.add(
            source_dir,
            arcname=Path(source_dir).name,
            filter=lambda t: None if re.search(r'/(\.git|__pycache__|tests)(/|$)', t.name) else t,
        )
    return base64.b64encode(buf.getvalue()).decode()


def submit(name, spec, experiment_dir):
    """Write the manifest, submit it, register it for llmb-run, and print the Task 0 block."""
    namespace = required_env('NVCRE_NAMESPACE')
    manifest = {
        'apiVersion': API_VERSION,
        'kind': 'WorkloadRun',
        'metadata': {'name': name, 'namespace': namespace},
        'spec': spec,
    }
    experiment_dir = Path(experiment_dir)
    experiment_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = experiment_dir / 'workloadrun.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')

    nvcrectl = os.environ.get('NVCRECTL') or 'nvcrectl'
    cmd = [nvcrectl, 'workloadrun', 'run', str(manifest_path), '--namespace', namespace, '--name', name]
    print(f'Submitting WorkloadRun: {shlex.join(cmd)}', file=sys.stderr)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(result.stdout + result.stderr)
        sys.exit(f'nvcre_submit: nvcrectl workloadrun run failed (rc={result.returncode})')

    registry = experiment_dir / REGISTRY_FILE
    jobs = json.loads(registry.read_text()) if registry.is_file() else {}
    jobs[name] = {'workloadrun_name': name, 'job_dir': str(experiment_dir)}
    registry.write_text(json.dumps(jobs, indent=2) + '\n')

    print(f'Task 0: {name}')
    print(f'- WorkloadRun: {name} (namespace {namespace})')
    print(f'- Local Directory: {experiment_dir}')


def cmd_exec(args):
    config = {'launch.sh': Path(args.script).read_text()}
    for item in args.config_file or []:
        key, _, path = item.partition('=')
        config[key] = Path(path).read_text()
    for item in args.config_tar or []:
        key, _, path = item.partition('=')
        config[key] = tar_b64(path)
    pod_env = {'CLUSTER_TYPE': 'kubernetes', 'LLMB_NVCRE_POD': '1', 'LLMB_EXPERIMENT_DIR': args.pod_experiment_dir}
    for item in args.pod_env or []:
        key, _, value = item.partition('=')
        pod_env[key] = value

    spec = base_spec(
        args.image,
        1,
        args.gpus_per_node,
        {'exec': {'command': ['/bin/bash', '-c', 'bash /config/launch.sh']}},
        hf_token=args.hf_token,
    )
    spec['env'] = [{'name': k, 'value': v} for k, v in pod_env.items()] + spec['env']
    spec['config'] = {'inline': config}
    add_capabilities(spec, args.cap_add)
    submit(workloadrun_name(args.name_prefix), spec, required_env('LLMB_EXPERIMENT_DIR'))


def nccl_test(testset_path, test_name):
    """(binary, args, envs) for one test, merged with [common] the way nvcomms-perf merges them."""
    import tomllib

    testset = tomllib.loads(Path(testset_path).read_text())
    common = testset.get('common', {})
    tests = {t['name']: t for t in testset.get('test', [])}
    if test_name not in tests:
        sys.exit(f'nvcre_submit: NCCL_TEST={test_name!r} is not in {testset_path}; choose one of: {", ".join(tests)}')
    test = tests[test_name]

    def merged(key, strategy_key):
        base = dict(common.get(key, {}))
        own = test.get(key, {})
        return {**base, **own} if test.get(strategy_key, 'override') == 'override' else {**own, **base}

    sweep_args = merged('sweep_args', 'args_merge_strategy')
    sweep_envs = {k: str(v) for k, v in merged('sweep_envs', 'envs_merge_strategy').items()}
    if 'NCCL_DEBUG_FILE' in sweep_envs:
        # INFO is meant for the per-rank debug files; without them it would go to the launcher log
        # from every rank, so the systems.toml debug settings apply instead.
        for key in DROP_SWEEP_ENVS:
            sweep_envs.pop(key, None)
    args = [str(a) for k, v in sweep_args.items() for a in (k, v)]
    return test['binary'], args, sweep_envs


def system_nccl_envs(systems_path, system):
    """NCCL_* settings of one systems.toml system, merged over [common] the way nvcomms-perf merges
    them, with ${VAR:-default} expanded from the launch environment as the Slurm script's shell does."""
    import tomllib

    systems = tomllib.loads(Path(systems_path).read_text())
    if system not in systems:
        choices = ', '.join(k for k in systems if k != 'common')
        sys.exit(f'nvcre_submit: GPU type {system!r} is not in {systems_path}; choose one of: {choices}')
    values = [v for name in ('common', system) for v in systems.get(name, {}).get('run_params', {}).get('nccl', [])]
    seen = set()
    entries = [v for v in reversed(values) if not (v in seen or seen.add(v))][::-1]

    def expand(value):
        def sub(m):
            name = m.group(1) or m.group(3)
            return os.environ.get(name) or (m.group(2) or '')

        return SHELL_VAR.sub(sub, value)

    envs = {}
    for entry in entries:
        key, _, value = entry.partition('=')
        if key.startswith(SYSTEM_ENV_PREFIX):
            envs[key] = expand(value)
    return envs


def cmd_nccl(args):
    binary, test_args, sweep_envs = nccl_test(args.testset, args.test)
    system_envs = system_nccl_envs(args.systems, args.system.lower())
    # OpenMPI 5 ignores the operator's OMPI_MCA_orte_default_hostfile, and ranks started over SSH
    # do not inherit the worker pod environment, so both are passed to mpirun explicitly.
    # Above 64 nodes OpenMPI spawns daemons and relays control messages through a radix-64 tree, so workers must
    # reach other workers, which nvcre worker pods cannot do (mpirun exits 255, or "NO PATH TO TARGET").
    # Keep both flat so every daemon talks only to the launcher.
    mpi_args = [
        '--allow-run-as-root',
        '--hostfile',
        '/etc/mpi/hostfile',
        '-x',
        'PATH',
        '-x',
        'LD_LIBRARY_PATH',
        '--mca',
        'plm_rsh_no_tree_spawn',
        '1',
        '--prtemca',
        'routed_radix',
        '1024',
    ]
    forwarded = {k: v for k, v in os.environ.items() if k.startswith(FORWARD_ENV_PREFIXES) and k not in NOT_FORWARDED}
    envs = {'NCCL_DEBUG': 'WARN', **system_envs, **sweep_envs, **forwarded}
    for key, value in envs.items():
        mpi_args += ['-x', f'{key}={value}']
    framework = {
        'mpi': {
            'mpirunPath': MPIRUN,
            'binary': f'{NCCL_TESTS_BIN}/{binary}_mpi',
            'args': test_args,
            'mpiArgs': mpi_args,
        }
    }
    spec = base_spec(args.image, args.num_nodes, args.gpus_per_node, framework)
    submit(
        workloadrun_name(f'nccl-{args.test.replace("_", "-")}-n{args.num_nodes}'),
        spec,
        required_env('LLMB_EXPERIMENT_DIR'),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('exec', help='run a bash launch script on one node')
    p.add_argument('--name-prefix', required=True)
    p.add_argument('--image', required=True)
    p.add_argument('--gpus-per-node', type=int, required=True)
    p.add_argument('--script', required=True, help='launch.sh to run inside the pod (as /config/launch.sh)')
    p.add_argument('--config-file', action='append', metavar='KEY=PATH', help='extra file, mounted as /config/KEY')
    p.add_argument(
        '--config-tar', action='append', metavar='KEY=DIR', help='directory shipped as a base64 tarball in /config/KEY'
    )
    p.add_argument('--pod-env', action='append', metavar='KEY=VALUE')
    p.add_argument(
        '--pod-experiment-dir',
        default='/tmp/llmb-experiment',
        help='LLMB_EXPERIMENT_DIR inside the pod; results are printed to the pod log',
    )
    p.add_argument('--cap-add', action='append', metavar='CAPABILITY')
    p.add_argument(
        '--hf-token', action='store_true', help='inject HF_TOKEN from the cluster config\'s Hugging Face secret'
    )
    p.set_defaults(func=cmd_exec)

    p = sub.add_parser('nccl', help='run one NCCL test through the nvcre MPI framework')
    p.add_argument('--image', required=True)
    p.add_argument('--testset', required=True, help='nccl/config/testset.toml')
    p.add_argument('--test', required=True, help='test name from the testset')
    p.add_argument('--systems', required=True, help='nccl/config/systems.toml')
    p.add_argument('--system', required=True, help='system in systems.toml (the GPU type, e.g. gb300)')
    p.add_argument('--num-nodes', type=int, required=True)
    p.add_argument('--gpus-per-node', type=int, required=True)
    p.set_defaults(func=cmd_nccl)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
