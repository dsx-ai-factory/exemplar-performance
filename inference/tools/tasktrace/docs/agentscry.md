# AgentScry

AgentScry is an external eBPF tracer, built on BCC, that records every process's exec, fork, and exit, with the kernel's accounting at exit. It is not part of this repository, and TaskTrace does not download or install it. Obtain it separately, review it, and keep `agentscry.py` and `asidentity.py` together in one host directory. For the CPU cross-check, another tool can stand in if it writes the same CSV columns. Per-process accounting needs AgentScry's `--attribution-metadata` mode, which adds the `ATTR_*` identity columns and a capture metadata file. Normal profiles do not need it.

TaskTrace uses it in two ways:

| Use                                               | How                                                              | Result                                             |
| ------------------------------------------------- | ---------------------------------------------------------------- | -------------------------------------------------- |
| [Per-process accounting](#per-process-accounting) | `--agentscry-dir` and `--agentscry-image` on a Docker profile    | One record per process, assigned to replay actions |
| [CPU cross-check](#cpu-cross-check)               | Run AgentScry by hand, then `tasktrace report compare-agentscry` | Whether AgentScry's CPU agrees with the cgroup CPU |

Both need root-equivalent access: AgentScry runs in a privileged Docker sidecar (`--privileged --pid=host --cgroupns=host`) that uses the host's Python and BCC through `chroot /host`.

## Per-Process Accounting

```bash
uv run tasktrace profile atif /path/to/trajectory.json \
  --image "<prepared-task-image>" \
  --cpuset-cpus 0-3 \
  --agentscry-dir /opt/agentscry \
  --agentscry-image ubuntu:24.04 \
  --output-dir /tmp/atif-process-accounting
```

`profile container`, `atif`, `trace`, and `transcript` accept these options with the Docker runtime. The Docker host needs Python 3, BCC, and BTF (`/sys/kernel/btf/vmlinux`). `--agentscry-image` only provides `/usr/sbin/chroot`, so use a trusted base image, not a task image. TaskTrace records the ID of the image the sidecar ran as `image_id`. `--agentscry-python` defaults to `/usr/bin/python3`.

TaskTrace copies `agentscry.py` and `asidentity.py` into `process_accounting/collector/` in the output, hashes the copies, and runs the copy. The recorded digests are therefore of the files that ran, and nothing else in `--agentscry-dir`, such as another module or stale bytecode, can be imported in their place. It starts the copy with `python3 -B` and `--csv -t -C -e -c --cputime-dev --acct --max-args 128 --attribution-metadata FILE --attribution-root PID`, where `FILE` is `agentscry_capture.json` in the output and `PID` is the profiled container's first process, while that process waits at the start gate. AgentScry therefore follows only the workload's processes. It stops after the command and its descendants finish and before any verification command. Other profilers keep sampling meanwhile. The probes add a small cost to every traced process, so keep runs with and without AgentScry apart when comparing CPU or wall time.

TaskTrace removes the sidecar on every exit path, including a panic. If TaskTrace itself is killed, the sidecar keeps running with its probes attached. It carries the label `tasktrace.agentscry-sidecar`, whose value is that `PID`:

```bash
docker ps --all --filter label=tasktrace.agentscry-sidecar
docker rm --force "<sidecar-name>"
```

The files are under `process_accounting/` in the container profile directory:

- `collector/agentscry.py` and `collector/asidentity.py`: the copies that ran.
- `agentscry_raw.csv`, `agentscry_capture.json`, and `agentscry.stderr.txt`: AgentScry's own output, unchanged.
- `processes.json`: one record per process lifetime, identified by host process ID and start time. Each record has its parent, the programs it ran, and an `exit` with the exit status, `peak_rss_bytes`, `peak_vm_bytes`, and AgentScry's exit columns in lower case (`user`, `sys`, `nthd`, `rchar`, `runq_s`, and so on). `peak_rss_bytes` and `peak_vm_bytes` convert AgentScry's page counts with the host's page size; the I/O counters are already in bytes.
- `action_processes.json` (replay profiles): each action's processes and their summed `user_sec` and `system_sec`. The replay controller is the one process that existed before the first action and forked processes during action windows. Whatever it forks during an action's window, and every descendant of that, belongs to the action. A sum is null when any of its processes has no exit record or no readable CPU.

A persistent session is the exception to that rule. The action that opens one forks its shell, and later actions with the same `session_id`, such as Codex `write_stdin`, feed it. What the session's own processes fork from then on belongs to the latest such action that had started. The shell itself stays with the action that opened it, because one process's counters cannot be split. `cross_action_process_ids` lists an action's processes that were still running when the next action started, such as that shell or a background job: the action's totals may include work they did during later actions.

The attribution is invalid when an action that ran has no start and end time (`missing_action_window`), or when action windows and fork times are not on one clock (`unalignable_replay_clock`). Windows are on the replay's monotonic clock and fork times on the kernel's. They agree unless the container has a time-namespace offset, which TaskTrace reads from the host when the capture starts (`attribution_root_clock`).

The report's `process_accounting` section names the collector (image, Python, and script SHA-256), and records the capture metadata, AgentScry's warnings (`collector_warnings`), file digests, and `exit_cpu_fraction_of_cgroup`. An invalid capture, such as an incomplete one, one with lost events, or one whose sidecar failed, is marked invalid in `processes.json` too, and makes the profile invalid like any requested profiler: `profiling_valid` is false, `profiling_invalid_reasons` names `agentscry-process-accounting`, and the command exits 1. Invalid action attribution does the same under `agentscry-action-attribution`. The cgroup CPU measurement keeps its own validity. With `--profile-set`, the evidence bundle lists both as profilers, with their files as artifacts, and either one being invalid makes the bundle invalid.

### Reading the Counters

- A counter the kernel could not supply is null, not zero. `unavailable_columns` in `processes.json` and in the report gives the reason for each one: an `--acct` feature that AgentScry reported as disabled, or delay accounting switched off on the host (`kernel.task_delayacct` is 0, the default on recent kernels), which empties `blkio_s`, `swapin_s`, `freepg_s`, `wpcopy_s`, `thrash_s`, and `thrash_count`.
- `user` and `sys` exclude children, so they can be summed. The kernel counts them in scheduler ticks, so very short processes can show zero.
- Multithreaded CPU can be incomplete. With several threads left at exit, `--cputime-dev` adds up to 8 live threads but, in the AgentScry versions seen so far, not threads that already finished, such as a compiler's workers. `exit_cpu_fraction_of_cgroup` well below 1 means CPU is missing; for a run that uses only tens of milliseconds, the fraction is noise.
- I/O counters include every child the process reaped, so summing them over a process tree counts the same bytes more than once.
- `rss_pages` (peak RSS) is updated lazily and can be zero for a short process; `vm_pages` is an upper bound.
- `args` can be empty or cut short; `comm` is always present.
- Counters whose kernel option is off read as zero, and AgentScry warns about each one in `collector_warnings`.
- A process still running when AgentScry stops has no exit record.

## CPU Cross-Check

`tasktrace report compare-agentscry` checks whether CPU time from a privileged AgentScry process trace agrees with the container cgroup CPU time for the same offline replay. It is separate from the normal profiler:

| Measurement                                       | Privilege                                                                                 | Scope                                                                                                          |
| ------------------------------------------------- | ----------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `tasktrace profile transcript --strace-mode none` | Docker access only; no `sudo`, `ptrace`, perf, or BPF access                              | Disposable replay container `cpu.stat` across the measured command interval.                                   |
| AgentScry `--exit --cputime`                      | Root-equivalent BPF capability; the comparison procedure uses a privileged Docker sidecar | Host eBPF process exit CPU observations, narrowed to the replay cpuset and attributed to captured descendants. |

The normal profiles do not need this comparison.

### Expected CSV Format

The filtered CSV must contain these columns:

| Column | Type    | Description                                      |
| ------ | ------- | ------------------------------------------------ |
| `PID`  | integer | Process ID.                                      |
| `PPID` | integer | Parent process ID.                               |
| `ARGS` | string  | Command line used to find the replay entrypoint. |
| `USER` | float   | User-mode CPU seconds for the process.           |
| `SYS`  | float   | System-mode CPU seconds for the process.         |

The analyzer also uses these optional columns when present:

| Column     | Type   | Description                                    |
| ---------- | ------ | ---------------------------------------------- |
| `DURATION` | float  | Wall-clock duration apportioned by the filter. |
| `COMM`     | string | Short process name.                            |

When a process has multiple exec rows, such as output from `asfilter --duration`, the comparison sums every retained row instead of deduplicating by PID.

Use `--root-command-substring` to identify the measured replay entrypoint in the `ARGS` column; its default is `/tasktrace-profile-entrypoint.sh`. Use `--tolerance-fraction` to set the maximum acceptable relative difference between AgentScry and cgroup CPU totals; its default is `0.05` (5%).

Its available CPU-time mode records `USER`/`SYS` when a process reaches its exit hook. It can therefore omit a per-process value for descendants that terminate through a signal rather than the exit hook, such as `grep` producers killed when a `head` pipeline closes early. The comparison analyzer reports both numerical CPU agreement and a stricter completeness check so that a close total is not confused with complete process-level accounting.

### Reproducible Comparison Procedure

Use a single fixed trial, image, fixture checkout, and cpuset for both runs. The sidecar command below uses `docker run --privileged --pid=host --cgroupns=host`. This is root-equivalent instrumentation even though it does not issue an interactive host `sudo` command. Require explicit approval and handle it accordingly.

```bash
EXPERIMENT=/tmp/tasktrace-offline-agentscry-comparison
TRANSCRIPT=your_transcripts.jsonl
TASK=your_task_id
TRIAL=your_trial_name
IMAGE=your-task-image:tag
SKILL_DIR=/tmp/your-skill-dir
CPUSET=0-3

# Normal offline measurement: no BPF or ptrace privilege.
uv run tasktrace profile transcript "$TRANSCRIPT" \
  --task-id "$TASK" --trial-name "$TRIAL" \
  --image "$IMAGE" --cpuset-cpus "$CPUSET" \
  --source-workspace /path/to/agent_workspace \
  --pinchbench-skill-dir "$SKILL_DIR" \
  --strace-mode none --timeout-sec 180 \
  --output-dir "$EXPERIMENT/no-sudo-baseline"
```

Obtain AgentScry separately, review it, and place `agentscry.py` and `asfilter.py` outside this repository. Then run the same replay under the privileged sidecar.

The sidecar needs this host access:

- `--pid=host` exposes host process IDs so AgentScry can observe the replay process tree.
- `--cgroupns=host` exposes the host cgroup hierarchy used to scope the replay.
- `-v /:/host:ro` mounts the host filesystem read-only at `/host`.
- `chroot /host` uses the host's Python and BCC installation. The separate experiment-directory mount is writable so the tracer can emit its CSV and diagnostic files.

```bash
# Place reviewed copies of agentscry.py and asfilter.py in the tools directory.
mkdir -p "$EXPERIMENT/agentscry-tools"
cp /path/to/agentscry/agentscry.py "$EXPERIMENT/agentscry-tools/"
cp /path/to/agentscry/asfilter.py "$EXPERIMENT/agentscry-tools/"

TRACER=offline-agentscry-comparison
docker run -d --name "$TRACER" \
  --privileged --pid=host --cgroupns=host \
  -v /:/host:ro -v "$EXPERIMENT":"/host$EXPERIMENT":rw \
  --entrypoint /usr/sbin/chroot "$IMAGE" \
  /host /bin/sh -c "exec /usr/bin/python3 '$EXPERIMENT/agentscry-tools/agentscry.py' \
    --csv -t -C -e -c --cores '$CPUSET' -p '$EXPERIMENT/agentscry.pid' \
    > '$EXPERIMENT/agentscry_raw.csv' 2> '$EXPERIMENT/agentscry.stderr.txt'"
sleep 3

uv run tasktrace profile transcript "$TRANSCRIPT" \
  --task-id "$TASK" --trial-name "$TRIAL" \
  --image "$IMAGE" --cpuset-cpus "$CPUSET" \
  --source-workspace /path/to/agent_workspace \
  --pinchbench-skill-dir "$SKILL_DIR" \
  --strace-mode none --timeout-sec 180 \
  --output-dir "$EXPERIMENT/agentscry-leg"

docker stop --signal=INT --time 10 "$TRACER"
docker rm "$TRACER"
python3 "$EXPERIMENT/agentscry-tools/asfilter.py" --duration --warn \
  "$EXPERIMENT/agentscry_raw.csv" > "$EXPERIMENT/agentscry_filtered.csv" \
  2> "$EXPERIMENT/asfilter.stderr.txt"

uv run tasktrace report compare-agentscry \
  "$EXPERIMENT/agentscry-leg/pipeline_report.json" \
  "$EXPERIMENT/agentscry_filtered.csv" \
  --output "$EXPERIMENT/agentscry_comparison_report.json"
```

The comparison command:

- Roots attribution at `/tasktrace-profile-entrypoint.sh`.
- Follows only captured descendants of that measured replay container command.
- Sums AgentScry CPU portions on every accounted row because `asfilter --duration` proportionally distributes one PID's exit CPU across its retained `exec` rows.
- Compares AgentScry `USER + SYS` against the **same run's** cgroup `usage_sec`.
- Reports numerical CPU agreement separately from strict equivalence.
- Exits nonzero when CPU differs beyond tolerance or any replay descendant lacks AgentScry exit accounting.

### Interpreting the Comparison

A successful comparison shows that the AgentScry descendant `USER + SYS` sum is within the configured numerical tolerance of the same run's cgroup measurement. AgentScry's exit-based mode may still omit accounting for signal-terminated pipeline members, so numerical agreement does not establish complete process-level attribution. The task-scoped cgroup total remains the authoritative container CPU measurement.
