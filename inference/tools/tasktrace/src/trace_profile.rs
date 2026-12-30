// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native profiling adapter for finalized shell-command trace streams (`tasktrace-cpu-trace.v1` and its earlier ids).
//!
//! Format interpretation stays here; disposable Docker lifecycle and cgroup
//! accounting stay in `profile_container`.  The replay controller is the
//! current native executable mounted read-only into the measured sandbox.

use crate::checkpoint::{CheckpointArgs, Setup};
use crate::network_policy::{resolve_cli_network_policy, NetworkPolicy};
use crate::profile_container::{self, ProfileConfig};
use crate::step_range::StepRange;
use crate::trace_replay::{self, TaskTraceTrace};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::env;
use std::error::Error;
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

const TRACE_MOUNT: &str = "/tasktrace-input";
const REPLAY_MOUNT: &str = "/tasktrace";
const CONTROLLER_MOUNT: &str = "/tasktrace-controller";
const CONTROLLER_EXECUTABLE: &str = "/tasktrace-controller/tasktrace";
/// Where the enroot runtime mounts <output-dir>/container_profile (read-write) in the task container.
const LOOP_SYNC_PROFILE_DIR: &str = "/tasktrace-profile-output";
const PIPELINE_SCHEMA_VERSION: &str = "container-trace-profile.v1";

#[derive(Debug)]
struct TraceProfileError(String);

impl TraceProfileError {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for TraceProfileError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for TraceProfileError {}

impl From<io::Error> for TraceProfileError {
    fn from(error: io::Error) -> Self {
        Self(error.to_string())
    }
}

impl From<serde_json::Error> for TraceProfileError {
    fn from(error: serde_json::Error) -> Self {
        Self(error.to_string())
    }
}

#[derive(Clone, Debug)]
struct TraceProfileConfig {
    runtime: String,
    trace: PathBuf,
    /// Disposable image for the docker/enroot runtimes; `None` for `--runtime current`.
    image: Option<String>,
    /// `image` is the trace's `environment.task_image.image` because `--image` was not given (Docker).
    image_from_trace: bool,
    output_dir: PathBuf,
    cpu_limit: Option<f64>,
    cpuset_cpus: Option<String>,
    allocated_cpus: Option<f64>,
    pacing: String,
    timeout_sec: Option<f64>,
    step_range: StepRange,
    checkpoint: CheckpointArgs,
    prepare_command: Option<String>,
    verification_command: Option<String>,
    strace_mode: String,
    string_limit: u64,
    shell: String,
    workdir: String,
    memory_profile: bool,
    memory_sample_interval_sec: f64,
    agentscry: Option<crate::process_accounting::AgentScryConfig>,
    memory_limit_bytes: Option<u64>,
    memory_swap_total_limit_bytes: Option<u64>,
    hardware_perf_binary: String,
    hardware_perf_events: Vec<String>,
    hardware_perf_attach_timeout: Duration,
    hardware_perf_minimum_running_ratio: f64,
    scheduler_concurrency: bool,
    scheduler_backend: String,
    scheduler_bcc_buffer_pages: Option<u64>,
    scheduler_perf_binary: String,
    scheduler_perf_mmap_pages: Option<u64>,
    scheduler_cpu_tolerance_fraction: f64,
    scheduler_cpu_tolerance_sec: f64,
    proc_stat_comparison: bool,
    proc_stat_interval_sec: f64,
    proc_stat_baseline_sec: f64,
    network: Option<String>,
    network_policy: NetworkPolicy,
    network_policy_proxy_image: String,
    network_policy_external_network: String,
    docker: String,
    enroot: String,
    openshell: String,
    /// Run a private gateway for this profile instead of using `openshell`'s own.
    openshell_managed: bool,
    profile_sets: Vec<String>,
    coordinated_baseline: bool,
    attach_timeout: Duration,
    current_container_exclusive: bool,
    /// Replay in the recorded agent loop's order alongside an LLM-side replay (enroot, unpaced).
    loop_order: bool,
    /// `--runtime current`: where the two sides hand off (default <output-dir>/container_profile/loop_order).
    loop_sync_dir: Option<PathBuf>,
    /// `--runtime current`: where the replay gets a private process list.
    pid_namespace: crate::current_profile::PidNamespaceRequest,
    /// `--runtime current`: directories hidden from the replay inside the namespace it creates.
    hide_paths: Vec<PathBuf>,
    pause_on_launch: Option<String>,
}

#[derive(Default)]
struct ParsedArguments {
    trace: Option<PathBuf>,
    image: Option<String>,
    runtime: String,
    output_dir: Option<PathBuf>,
    cpu_limit: Option<f64>,
    cpuset_cpus: Option<String>,
    allocated_cpus: Option<f64>,
    pacing: String,
    timeout_sec: Option<f64>,
    step_range: StepRange,
    checkpoint: CheckpointArgs,
    prepare_command: Option<String>,
    verification_command: Option<String>,
    strace_mode: String,
    string_limit: i64,
    profile_sets: Vec<String>,
    coordinated_baseline: bool,
    scheduler_concurrency: bool,
    scheduler_backend: String,
    scheduler_bcc_buffer_pages: Option<i64>,
    scheduler_perf_binary: String,
    scheduler_perf_mmap_pages: Option<i64>,
    proc_stat_comparison: bool,
    proc_stat_interval_sec: f64,
    proc_stat_baseline_sec: f64,
    memory_profile: bool,
    memory_sample_interval_sec: f64,
    agentscry: crate::process_accounting::AgentScryArguments,
    memory_limit_bytes: Option<i64>,
    memory_swap_total_limit_bytes: Option<i64>,
    hardware_perf_binary: String,
    hardware_perf_events: Vec<String>,
    hardware_perf_attach_timeout_sec: f64,
    hardware_perf_minimum_running_ratio: f64,
    scheduler_attach_timeout_sec: f64,
    scheduler_cpu_tolerance_fraction: f64,
    scheduler_cpu_tolerance_sec: f64,
    shell: String,
    workdir: String,
    network: Option<String>,
    network_mode: Option<String>,
    allowed_hosts: Vec<String>,
    network_proxy_image: String,
    network_external: String,
    docker: String,
    enroot: String,
    openshell: String,
    openshell_gateway: Option<String>,
    current_container_exclusive: bool,
    loop_order: bool,
    loop_sync_dir: Option<PathBuf>,
    pid_namespace: Option<String>,
    hide_paths: Vec<PathBuf>,
    // Presence, not value: `--runtime current --image ""` is still an explicit request to reject.
    image_was_explicit: bool,
    scheduler_backend_was_explicit: bool,
    docker_was_explicit: bool,
    enroot_was_explicit: bool,
    pause_on_launch: Option<String>,
}

impl ParsedArguments {
    fn defaults() -> Self {
        Self {
            runtime: "docker".to_owned(),
            pacing: "recorded".to_owned(),
            strace_mode: "none".to_owned(),
            string_limit: 4096,
            scheduler_backend: "bcc".to_owned(),
            scheduler_perf_binary: "perf".to_owned(),
            proc_stat_interval_sec: 0.5,
            proc_stat_baseline_sec: 5.0,
            memory_sample_interval_sec: 0.1,
            hardware_perf_binary: "perf".to_owned(),
            hardware_perf_attach_timeout_sec: 20.0,
            hardware_perf_minimum_running_ratio: crate::hardware_perf::MINIMUM_RUNNING_RATIO,
            scheduler_attach_timeout_sec: 20.0,
            scheduler_cpu_tolerance_fraction: 0.02,
            scheduler_cpu_tolerance_sec: 0.005,
            shell: "/bin/bash".to_owned(),
            workdir: "/workdir".to_owned(),
            network_proxy_image: "python:3.12-slim".to_owned(),
            network_external: "bridge".to_owned(),
            docker: "docker".to_owned(),
            enroot: "enroot".to_owned(),
            openshell: "openshell".to_owned(),
            ..Self::default()
        }
    }
}

fn text_argument(value: &OsStr, option: &str) -> Result<String, TraceProfileError> {
    value
        .to_str()
        .map(ToOwned::to_owned)
        .ok_or_else(|| TraceProfileError::new(format!("{option} must be valid UTF-8")))
}

fn split_long_option(value: &str) -> (&str, Option<&str>) {
    value
        .split_once('=')
        .map_or((value, None), |(option, argument)| (option, Some(argument)))
}

fn parse_number<T>(value: &str, option: &str) -> Result<T, TraceProfileError>
where
    T: std::str::FromStr,
{
    value
        .parse()
        .map_err(|_| TraceProfileError::new(format!("invalid value for {option}: {value:?}")))
}

fn parse_arguments(
    arguments: &[OsString],
) -> Result<Option<TraceProfileConfig>, TraceProfileError> {
    if arguments.len() == 1 && matches!(arguments[0].to_str(), Some("-h" | "--help")) {
        return Ok(None);
    }
    let mut parsed = ParsedArguments::defaults();
    let mut index = 0;
    while index < arguments.len() {
        let raw = text_argument(&arguments[index], "argument")?;
        if matches!(raw.as_str(), "-h" | "--help") {
            return Ok(None);
        }
        let (option, attached) = split_long_option(&raw);
        let flag = |attached: Option<&str>| -> Result<(), TraceProfileError> {
            if attached.is_some() {
                Err(TraceProfileError::new(format!(
                    "{option} does not take a value"
                )))
            } else {
                Ok(())
            }
        };
        let mut take = || -> Result<String, TraceProfileError> {
            if let Some(value) = attached {
                return Ok(value.to_owned());
            }
            index += 1;
            arguments
                .get(index)
                .ok_or_else(|| {
                    TraceProfileError::new(format!("argument {option}: expected one argument"))
                })
                .and_then(|value| text_argument(value, option))
        };
        match option {
            "--image" => {
                parsed.image = Some(take()?);
                parsed.image_was_explicit = true;
            }
            "--runtime" => parsed.runtime = take()?,
            "--output-dir" => parsed.output_dir = Some(PathBuf::from(take()?)),
            "--cpu-limit" => {
                let value = take()?;
                parsed.cpu_limit = Some(parse_number(&value, option)?);
            }
            "--cpuset-cpus" => parsed.cpuset_cpus = Some(take()?),
            "--allocated-cpus" => {
                let value = take()?;
                parsed.allocated_cpus = Some(parse_number(&value, option)?);
            }
            "--pacing" => parsed.pacing = take()?,
            "--timeout-sec" => {
                let value = take()?;
                parsed.timeout_sec = Some(parse_number(&value, option)?);
            }
            "--from-step" | "--through-step" => parsed
                .step_range
                .set(option, &take()?)
                .map_err(TraceProfileError::new)?,
            "--checkpoint" | "--save-checkpoint" => parsed.checkpoint.set(option, take()?),
            "--prepare-command" => parsed.prepare_command = Some(take()?),
            "--verification-command" => parsed.verification_command = Some(take()?),
            "--strace-mode" => parsed.strace_mode = take()?,
            "--strace-string-limit" => {
                let value = take()?;
                parsed.string_limit = parse_number(&value, option)?;
            }
            "--profile-set" => parsed.profile_sets.push(take()?),
            "--coordinated-baseline" => {
                flag(attached)?;
                parsed.coordinated_baseline = true;
            }
            "--current-container-exclusive" => {
                flag(attached)?;
                parsed.current_container_exclusive = true;
            }
            "--loop-order" => {
                flag(attached)?;
                parsed.loop_order = true;
            }
            "--loop-sync-dir" => parsed.loop_sync_dir = Some(PathBuf::from(take()?)),
            "--pid-namespace" => parsed.pid_namespace = Some(take()?),
            "--hide-path" => parsed.hide_paths.push(PathBuf::from(take()?)),
            "--scheduler-concurrency" => {
                flag(attached)?;
                parsed.scheduler_concurrency = true;
            }
            "--scheduler-backend" => {
                parsed.scheduler_backend = take()?;
                parsed.scheduler_backend_was_explicit = true;
            }
            "--scheduler-bcc-buffer-pages" => {
                let value = take()?;
                parsed.scheduler_bcc_buffer_pages = Some(parse_number(&value, option)?);
            }
            "--scheduler-perf-binary" => parsed.scheduler_perf_binary = take()?,
            "--scheduler-perf-mmap-pages" => {
                let value = take()?;
                parsed.scheduler_perf_mmap_pages = Some(parse_number(&value, option)?);
            }
            "--proc-stat-comparison" => {
                flag(attached)?;
                parsed.proc_stat_comparison = true;
            }
            "--proc-stat-interval-sec" => {
                let value = take()?;
                parsed.proc_stat_interval_sec = parse_number(&value, option)?;
            }
            "--proc-stat-baseline-sec" => {
                let value = take()?;
                parsed.proc_stat_baseline_sec = parse_number(&value, option)?;
            }
            "--memory-profile" => {
                flag(attached)?;
                parsed.memory_profile = true;
            }
            "--memory-sample-interval-sec" => {
                let value = take()?;
                parsed.memory_sample_interval_sec = parse_number(&value, option)?;
            }
            "--memory-limit-bytes" => {
                let value = take()?;
                parsed.memory_limit_bytes = Some(parse_number(&value, option)?);
            }
            "--memory-swap-total-limit-bytes" => {
                let value = take()?;
                parsed.memory_swap_total_limit_bytes = Some(parse_number(&value, option)?);
            }
            "--hardware-perf-binary" => parsed.hardware_perf_binary = take()?,
            "--hardware-perf-event" => parsed.hardware_perf_events.push(take()?),
            "--hardware-perf-attach-timeout-sec" => {
                let value = take()?;
                parsed.hardware_perf_attach_timeout_sec = parse_number(&value, option)?;
            }
            "--hardware-perf-minimum-running-ratio" => {
                let value = take()?;
                parsed.hardware_perf_minimum_running_ratio = parse_number(&value, option)?;
            }
            "--scheduler-attach-timeout-sec" => {
                let value = take()?;
                parsed.scheduler_attach_timeout_sec = parse_number(&value, option)?;
            }
            "--scheduler-cpu-tolerance-fraction" => {
                let value = take()?;
                parsed.scheduler_cpu_tolerance_fraction = parse_number(&value, option)?;
            }
            "--scheduler-cpu-tolerance-sec" => {
                let value = take()?;
                parsed.scheduler_cpu_tolerance_sec = parse_number(&value, option)?;
            }
            "--shell" => parsed.shell = take()?,
            "--workdir" => parsed.workdir = take()?,
            "--network" => parsed.network = Some(take()?),
            "--network-policy" => parsed.network_mode = Some(take()?),
            "--allowed-host" => parsed.allowed_hosts.push(take()?),
            "--network-policy-proxy-image" => parsed.network_proxy_image = take()?,
            "--network-policy-external-network" => parsed.network_external = take()?,
            "--docker" => {
                parsed.docker = take()?;
                parsed.docker_was_explicit = true;
            }
            "--enroot" => {
                parsed.enroot = take()?;
                parsed.enroot_was_explicit = true;
            }
            "--openshell" => parsed.openshell = take()?,
            "--openshell-gateway" => parsed.openshell_gateway = Some(take()?),
            "--agentscry-dir" => parsed.agentscry.dir = Some(take()?),
            "--agentscry-image" => parsed.agentscry.image = Some(take()?),
            "--agentscry-python" => parsed.agentscry.python = Some(take()?),
            "--" => {
                index += 1;
                while index < arguments.len() {
                    if parsed.trace.is_some() {
                        return Err(TraceProfileError::new(format!(
                            "unrecognized arguments: {}",
                            arguments[index].to_string_lossy()
                        )));
                    }
                    parsed.trace = Some(PathBuf::from(&arguments[index]));
                    index += 1;
                }
                break;
            }
            "--pause-on-launch" => parsed.pause_on_launch = Some(take()?),
            value if value.starts_with('-') => {
                return Err(TraceProfileError::new(format!(
                    "unrecognized arguments: {raw}"
                )))
            }
            _ if parsed.trace.is_none() => parsed.trace = Some(PathBuf::from(&arguments[index])),
            _ => {
                return Err(TraceProfileError::new(format!(
                    "unrecognized arguments: {raw}"
                )))
            }
        }
        index += 1;
    }
    validate_arguments(parsed).map(Some)
}

fn positive_finite(value: f64, option: &str) -> Result<f64, TraceProfileError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(TraceProfileError::new(format!("{option} must be positive")))
    }
}

fn positive_bytes(value: i64, option: &str) -> Result<u64, TraceProfileError> {
    u64::try_from(value)
        .ok()
        .filter(|value| *value > 0)
        .ok_or_else(|| TraceProfileError::new(format!("{option} must be positive")))
}

fn validate_arguments(
    mut parsed: ParsedArguments,
) -> Result<TraceProfileConfig, TraceProfileError> {
    let trace = parsed
        .trace
        .ok_or_else(|| TraceProfileError::new("the following arguments are required: trace"))?;
    let mut image = parsed.image.filter(|value| !value.is_empty());
    let output_dir = parsed.output_dir.ok_or_else(|| {
        TraceProfileError::new("the following arguments are required: --output-dir")
    })?;
    if !matches!(
        parsed.runtime.as_str(),
        "docker" | "enroot" | "current" | "openshell"
    ) {
        return Err(TraceProfileError::new(format!(
            "invalid choice for --runtime: {:?} (choose from 'docker', 'enroot', 'current', 'openshell')",
            parsed.runtime
        )));
    }
    let mut image_from_trace = false;
    if parsed.runtime != "current" && image.is_none() && !parsed.checkpoint.resumes() {
        if parsed.runtime == "docker" {
            image = recorded_task_image(&trace)?;
            image_from_trace = image.is_some();
        }
        if image.is_none() {
            return Err(TraceProfileError::new(
                "the following arguments are required: --image (with --runtime docker, unless the trace records environment.task_image.image)",
            ));
        }
    }
    if parsed.runtime == "current" && (image.is_some() || parsed.image_was_explicit) {
        return Err(TraceProfileError::new(
            "--runtime current does not accept --image",
        ));
    }
    if !matches!(parsed.pacing.as_str(), "recorded" | "unpaced") {
        return Err(TraceProfileError::new(format!(
            "invalid choice for --pacing: {:?} (choose from 'recorded', 'unpaced'){}",
            parsed.pacing,
            crate::pacing::former_name_note(&parsed.pacing)
        )));
    }
    let timeout_sec = parsed
        .timeout_sec
        .map(|value| positive_finite(value, "--timeout-sec"))
        .transpose()?;
    if parsed.pause_on_launch.is_some() && parsed.runtime != "docker" {
        return Err(TraceProfileError::new(
            "--pause-on-launch requires --runtime docker",
        ));
    }
    if parsed.loop_order && !matches!(parsed.runtime.as_str(), "enroot" | "current") {
        return Err(TraceProfileError::new(
            "--loop-order needs --runtime enroot or current: the LLM-side replay reads its hand-off files under --output-dir",
        ));
    }
    if parsed.loop_order && parsed.step_range.is_bounded() {
        return Err(TraceProfileError::new(
            "--loop-order follows the whole agent loop and cannot replay a step range",
        ));
    }
    if parsed.loop_order && parsed.pacing != "unpaced" {
        return Err(TraceProfileError::new(
            "--loop-order keeps the recorded order, not the schedule; use --pacing unpaced",
        ));
    }
    if parsed.loop_sync_dir.is_some() && !(parsed.loop_order && parsed.runtime == "current") {
        return Err(TraceProfileError::new(
            "--loop-sync-dir needs --loop-order and --runtime current (the enroot runtime hands off under --output-dir)",
        ));
    }
    let loop_sync_dir = match parsed.loop_sync_dir {
        Some(dir) if dir.is_relative() => Some(env::current_dir()?.join(dir)),
        dir => dir,
    };
    let cpu_limit = parsed
        .cpu_limit
        .map(|value| positive_finite(value, "--cpu-limit"))
        .transpose()?;
    let allocated_cpus = parsed
        .allocated_cpus
        .map(|value| positive_finite(value, "--allocated-cpus"))
        .transpose()?;
    if parsed.runtime != "current" && parsed.cpuset_cpus.is_none() && allocated_cpus.is_none() {
        return Err(TraceProfileError::new(
            "provide --cpuset-cpus or --allocated-cpus for utilization reporting",
        ));
    }
    if let Some(cpuset) = &parsed.cpuset_cpus {
        profile_container::parse_cpuset(cpuset)
            .map_err(|error| TraceProfileError::new(error.to_string()))?;
    }
    if parsed.string_limit <= 0 {
        return Err(TraceProfileError::new(
            "--strace-string-limit must be positive",
        ));
    }
    if !matches!(parsed.strace_mode.as_str(), "execve" | "process" | "none") {
        return Err(TraceProfileError::new(format!(
            "invalid choice for --strace-mode: {:?} (choose from 'execve', 'process', 'none')",
            parsed.strace_mode
        )));
    }
    if parsed.coordinated_baseline && !parsed.profile_sets.is_empty() {
        return Err(TraceProfileError::new(
            "--coordinated-baseline is mutually exclusive with --profile-set",
        ));
    }
    let mut observed = std::collections::BTreeSet::new();
    if parsed
        .profile_sets
        .iter()
        .any(|value| !observed.insert(value.clone()))
    {
        return Err(TraceProfileError::new(
            "profile sets must not contain duplicates",
        ));
    }
    if let Some(unsupported) = parsed.profile_sets.iter().find(|value| {
        !matches!(
            value.as_str(),
            "cpu-average"
                | "cpu-peak"
                | "cpu-compare"
                | "memory-detail"
                | "software-deep"
                | "hardware-deep"
        )
    }) {
        return Err(TraceProfileError::new(format!(
            "native profile trace does not yet support --profile-set {unsupported}; cpu-average, cpu-peak, cpu-compare, memory-detail, software-deep, and hardware-deep are available"
        )));
    }
    let scheduler_requested = parsed.scheduler_concurrency
        || parsed
            .profile_sets
            .iter()
            .any(|value| matches!(value.as_str(), "cpu-peak" | "cpu-compare"));
    if !matches!(parsed.scheduler_backend.as_str(), "bcc" | "perf") {
        return Err(TraceProfileError::new(
            "invalid choice for --scheduler-backend (choose from 'bcc', 'perf')",
        ));
    }
    if !scheduler_requested && parsed.scheduler_backend != "bcc" {
        return Err(TraceProfileError::new(
            "--scheduler-backend requires --scheduler-concurrency",
        ));
    }
    if let Some(value) = parsed.scheduler_bcc_buffer_pages {
        if value <= 0 || (value & (value - 1)) != 0 {
            return Err(TraceProfileError::new(
                "--scheduler-bcc-buffer-pages must be a positive power of two",
            ));
        }
    }
    if !scheduler_requested && parsed.scheduler_bcc_buffer_pages.is_some() {
        return Err(TraceProfileError::new(
            "--scheduler-bcc-buffer-pages requires --scheduler-concurrency or a scheduler profile set",
        ));
    }
    if scheduler_requested
        && parsed.scheduler_backend == "perf"
        && parsed.scheduler_perf_binary.trim().is_empty()
    {
        return Err(TraceProfileError::new(
            "--scheduler-perf-binary must be nonempty",
        ));
    }
    if parsed
        .scheduler_perf_mmap_pages
        .is_some_and(|value| value <= 0)
    {
        return Err(TraceProfileError::new(
            "--scheduler-perf-mmap-pages must be positive",
        ));
    }
    for (value, option) in [
        (parsed.proc_stat_interval_sec, "--proc-stat-interval-sec"),
        (parsed.proc_stat_baseline_sec, "--proc-stat-baseline-sec"),
        (
            parsed.memory_sample_interval_sec,
            "--memory-sample-interval-sec",
        ),
        (
            parsed.scheduler_attach_timeout_sec,
            "--scheduler-attach-timeout-sec",
        ),
        (
            parsed.hardware_perf_attach_timeout_sec,
            "--hardware-perf-attach-timeout-sec",
        ),
    ] {
        positive_finite(value, option)?;
    }
    if parsed.hardware_perf_binary.trim().is_empty() {
        return Err(TraceProfileError::new(
            "--hardware-perf-binary must be nonempty",
        ));
    }
    if !parsed.hardware_perf_minimum_running_ratio.is_finite()
        || parsed.hardware_perf_minimum_running_ratio <= 0.0
        || parsed.hardware_perf_minimum_running_ratio > 1.0
    {
        return Err(TraceProfileError::new(
            "--hardware-perf-minimum-running-ratio must be in (0, 1]",
        ));
    }
    if parsed
        .hardware_perf_events
        .iter()
        .any(|event| event.trim().is_empty())
        || parsed
            .hardware_perf_events
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            != parsed.hardware_perf_events.len()
    {
        return Err(TraceProfileError::new(
            "hardware perf events must be nonempty and unique",
        ));
    }
    if parsed.proc_stat_comparison && parsed.cpuset_cpus.is_none() {
        return Err(TraceProfileError::new(
            "--proc-stat-comparison requires --cpuset-cpus",
        ));
    }
    if parsed.scheduler_cpu_tolerance_fraction < 0.0
        || !parsed.scheduler_cpu_tolerance_fraction.is_finite()
        || parsed.scheduler_cpu_tolerance_sec < 0.0
        || !parsed.scheduler_cpu_tolerance_sec.is_finite()
    {
        return Err(TraceProfileError::new(
            "scheduler CPU tolerances must not be negative",
        ));
    }
    let memory_limit_bytes = parsed
        .memory_limit_bytes
        .map(|value| positive_bytes(value, "--memory-limit-bytes"))
        .transpose()?;
    let memory_swap_total_limit_bytes = parsed
        .memory_swap_total_limit_bytes
        .map(|value| positive_bytes(value, "--memory-swap-total-limit-bytes"))
        .transpose()?;
    if memory_swap_total_limit_bytes.is_some() && memory_limit_bytes.is_none() {
        return Err(TraceProfileError::new(
            "--memory-swap-total-limit-bytes requires --memory-limit-bytes",
        ));
    }
    if memory_swap_total_limit_bytes
        .zip(memory_limit_bytes)
        .is_some_and(|(swap, memory)| swap < memory)
    {
        return Err(TraceProfileError::new(
            "--memory-swap-total-limit-bytes must be at least --memory-limit-bytes",
        ));
    }
    if parsed
        .verification_command
        .as_ref()
        .is_some_and(|value| value.trim().is_empty())
    {
        return Err(TraceProfileError::new(
            "verification command must be a nonempty string",
        ));
    }
    if parsed.verification_command.is_some()
        && !parsed.coordinated_baseline
        && parsed.profile_sets.is_empty()
        && !parsed.proc_stat_comparison
    {
        return Err(TraceProfileError::new(
            "--verification-command requires --profile-set or --coordinated-baseline",
        ));
    }
    let network_policy = resolve_cli_network_policy(
        parsed.network_mode.as_deref(),
        &parsed.allowed_hosts,
        parsed.network.as_deref(),
    )
    .map_err(|error| TraceProfileError::new(error.to_string()))?
    .unwrap_or_default();
    let openshell_managed = crate::openshell_managed::parse_gateway_mode(
        &parsed.runtime,
        parsed.openshell_gateway.as_deref(),
        &parsed.openshell,
        network_policy.effective_mode(),
    )
    .map_err(TraceProfileError::new)?;
    let checkpoint = parsed
        .checkpoint
        .validate(
            || {
                Setup::new(
                    "trace",
                    &trace,
                    &parsed.runtime,
                    &parsed.pacing,
                    &parsed.workdir,
                    &parsed.shell,
                    &[],
                    &[],
                )
            },
            &mut image,
            &mut parsed.step_range,
            parsed
                .prepare_command
                .is_some()
                .then_some("--prepare-command"),
            parsed.verification_command.as_deref(),
            network_policy.effective_mode() == crate::network_policy::NetworkMode::Allowlist,
        )
        .map_err(TraceProfileError::new)?;
    if parsed.runtime == "current" {
        // TaskTrace cannot create, limit, pin or isolate this container: reject those controls.
        if parsed.cpuset_cpus.is_some() {
            return Err(TraceProfileError::new(
                "--runtime current cannot enforce --cpuset-cpus; configure the sandbox allocation",
            ));
        }
        if cpu_limit.is_some() {
            return Err(TraceProfileError::new(
                "--runtime current cannot enforce --cpu-limit; configure the sandbox allocation",
            ));
        }
        let scheduler_options = parsed.scheduler_concurrency
            || parsed.scheduler_backend_was_explicit
            || parsed.scheduler_backend != "bcc"
            || parsed.scheduler_bcc_buffer_pages.is_some()
            || parsed.scheduler_perf_binary != "perf"
            || parsed.scheduler_perf_mmap_pages.is_some()
            || parsed.scheduler_attach_timeout_sec != 20.0
            || parsed.scheduler_cpu_tolerance_fraction != 0.02
            || parsed.scheduler_cpu_tolerance_sec != 0.005;
        if scheduler_options {
            return Err(TraceProfileError::new(
                "scheduler profiling options are not supported by current-container runtime",
            ));
        }
        if parsed.proc_stat_comparison
            || parsed.proc_stat_interval_sec != 0.5
            || parsed.proc_stat_baseline_sec != 5.0
        {
            return Err(TraceProfileError::new(
                "proc-stat sampling options are not supported by current-container runtime",
            ));
        }
        if parsed.memory_profile
            || parsed.memory_sample_interval_sec != 0.1
            || memory_limit_bytes.is_some()
            || memory_swap_total_limit_bytes.is_some()
        {
            return Err(TraceProfileError::new(
                "memory profiling options are not supported by current-container runtime",
            ));
        }
        if !parsed.profile_sets.is_empty() {
            return Err(TraceProfileError::new(
                "--profile-set is not supported by current-container runtime",
            ));
        }
        if parsed.coordinated_baseline {
            return Err(TraceProfileError::new(
                "--coordinated-baseline is not supported by current-container runtime",
            ));
        }
        if parsed.verification_command.is_some() {
            return Err(TraceProfileError::new(
                "--verification-command is not supported by current-container runtime",
            ));
        }
        if parsed.hardware_perf_binary != "perf"
            || !parsed.hardware_perf_events.is_empty()
            || parsed.hardware_perf_attach_timeout_sec != 20.0
            || parsed.hardware_perf_minimum_running_ratio
                != crate::hardware_perf::MINIMUM_RUNNING_RATIO
        {
            return Err(TraceProfileError::new(
                "hardware profiling options are not supported by current-container runtime",
            ));
        }
        if parsed.network_mode.is_some()
            || !parsed.allowed_hosts.is_empty()
            || parsed.network.is_some()
            || parsed.network_proxy_image != "python:3.12-slim"
            || parsed.network_external != "bridge"
        {
            return Err(TraceProfileError::new(
                "network policy controls are not supported by current-container runtime",
            ));
        }
        if parsed.docker_was_explicit
            || parsed.enroot_was_explicit
            || parsed.docker != "docker"
            || parsed.enroot != "enroot"
        {
            return Err(TraceProfileError::new(
                "runtime executable overrides are not supported by current-container runtime",
            ));
        }
    } else if parsed.current_container_exclusive {
        return Err(TraceProfileError::new(
            "--current-container-exclusive requires --runtime current",
        ));
    } else if parsed.pid_namespace.is_some() || !parsed.hide_paths.is_empty() {
        return Err(TraceProfileError::new(
            "--pid-namespace and --hide-path require --runtime current",
        ));
    }
    let agentscry = parsed.agentscry.finish().map_err(TraceProfileError::new)?;
    if agentscry.is_some() && parsed.runtime != "docker" {
        return Err(TraceProfileError::new(
            "--agentscry-dir requires --runtime docker",
        ));
    }
    if parsed.runtime == "openshell" {
        let unsupported = [
            (cpu_limit.is_some(), "--cpu-limit (use --cpuset-cpus)"),
            (parsed.strace_mode != "none", "--strace-mode execve/process"),
            (parsed.scheduler_concurrency, "--scheduler-concurrency"),
            (parsed.proc_stat_comparison, "--proc-stat-comparison"),
            (parsed.memory_profile, "--memory-profile"),
            (
                memory_limit_bytes.is_some() || memory_swap_total_limit_bytes.is_some(),
                "memory limits",
            ),
            (!parsed.profile_sets.is_empty(), "--profile-set"),
            (parsed.coordinated_baseline, "--coordinated-baseline"),
            (
                parsed.verification_command.is_some(),
                "--verification-command",
            ),
            (
                parsed
                    .network
                    .as_deref()
                    .is_some_and(|network| network != "none"),
                "named --network",
            ),
            (parsed.enroot_was_explicit, "--enroot"),
        ];
        let rejected: Vec<_> = unsupported
            .iter()
            .filter(|(requested, _)| *requested)
            .map(|(_, option)| *option)
            .collect();
        if !rejected.is_empty() {
            return Err(TraceProfileError::new(format!(
                "--runtime openshell measures task-cgroup CPU only; unsupported: {}",
                rejected.join(", ")
            )));
        }
    }
    let pid_namespace = match parsed.pid_namespace.as_deref() {
        None => crate::current_profile::PidNamespaceRequest::Auto,
        Some(value) => {
            crate::current_profile::PidNamespaceRequest::parse(value).ok_or_else(|| {
                TraceProfileError::new(format!(
                    "invalid --pid-namespace {value:?} (choose from {})",
                    crate::current_profile::PidNamespaceRequest::choices()
                ))
            })?
        }
    };
    if parsed.runtime == "enroot" {
        if parsed.strace_mode != "none" {
            return Err(TraceProfileError::new(
                "--strace-mode execve/process is currently Docker-only",
            ));
        }
        if cpu_limit.is_some() {
            return Err(TraceProfileError::new(
                "--cpu-limit is Docker-only; use Slurm/taskset CPU allocation for enroot",
            ));
        }
        if parsed.network.is_some()
            || network_policy.effective_mode() != crate::network_policy::NetworkMode::Public
        {
            return Err(TraceProfileError::new(
                "non-public network policy is currently Docker-only",
            ));
        }
        if parsed.scheduler_concurrency {
            return Err(TraceProfileError::new(
                "--scheduler-concurrency is currently Docker-only",
            ));
        }
        if parsed.proc_stat_comparison {
            return Err(TraceProfileError::new(
                "--proc-stat-comparison is currently Docker-only",
            ));
        }
        if parsed.memory_profile {
            return Err(TraceProfileError::new(
                "--memory-profile is currently Docker-only",
            ));
        }
        if memory_limit_bytes.is_some() {
            return Err(TraceProfileError::new(
                "--memory-limit-bytes is currently Docker-only",
            ));
        }
        if memory_swap_total_limit_bytes.is_some() {
            return Err(TraceProfileError::new(
                "--memory-swap-total-limit-bytes is currently Docker-only",
            ));
        }
        if !parsed.profile_sets.is_empty() {
            return Err(TraceProfileError::new(
                "--profile-set currently requires the Docker runtime",
            ));
        }
        if parsed.coordinated_baseline {
            return Err(TraceProfileError::new(
                "--coordinated-baseline currently requires the Docker runtime",
            ));
        }
        if parsed.verification_command.is_some() {
            return Err(TraceProfileError::new(
                "--verification-command currently requires Docker",
            ));
        }
    }
    Ok(TraceProfileConfig {
        runtime: parsed.runtime,
        trace,
        image,
        image_from_trace,
        output_dir,
        cpu_limit,
        cpuset_cpus: parsed.cpuset_cpus,
        allocated_cpus,
        pacing: parsed.pacing,
        timeout_sec,
        step_range: parsed
            .step_range
            .validate()
            .map_err(TraceProfileError::new)?,
        checkpoint,
        prepare_command: parsed.prepare_command,
        verification_command: parsed.verification_command,
        strace_mode: parsed.strace_mode,
        string_limit: parsed.string_limit as u64,
        shell: parsed.shell,
        workdir: parsed.workdir,
        memory_profile: parsed.memory_profile,
        memory_sample_interval_sec: parsed.memory_sample_interval_sec,
        agentscry,
        memory_limit_bytes,
        memory_swap_total_limit_bytes,
        hardware_perf_binary: parsed.hardware_perf_binary,
        hardware_perf_events: if parsed.hardware_perf_events.is_empty() {
            crate::hardware_perf::PORTABLE_HARDWARE_EVENTS
                .iter()
                .map(|event| (*event).to_owned())
                .collect()
        } else {
            parsed.hardware_perf_events
        },
        hardware_perf_attach_timeout: Duration::from_secs_f64(
            parsed.hardware_perf_attach_timeout_sec,
        ),
        hardware_perf_minimum_running_ratio: parsed.hardware_perf_minimum_running_ratio,
        scheduler_concurrency: parsed.scheduler_concurrency,
        scheduler_backend: parsed.scheduler_backend,
        scheduler_bcc_buffer_pages: parsed.scheduler_bcc_buffer_pages.map(|value| value as u64),
        scheduler_perf_binary: parsed.scheduler_perf_binary,
        scheduler_perf_mmap_pages: parsed.scheduler_perf_mmap_pages.map(|value| value as u64),
        scheduler_cpu_tolerance_fraction: parsed.scheduler_cpu_tolerance_fraction,
        scheduler_cpu_tolerance_sec: parsed.scheduler_cpu_tolerance_sec,
        proc_stat_comparison: parsed.proc_stat_comparison,
        proc_stat_interval_sec: parsed.proc_stat_interval_sec,
        proc_stat_baseline_sec: parsed.proc_stat_baseline_sec,
        network: parsed.network,
        network_policy,
        network_policy_proxy_image: parsed.network_proxy_image,
        network_policy_external_network: parsed.network_external,
        docker: parsed.docker,
        enroot: parsed.enroot,
        openshell: parsed.openshell,
        openshell_managed,
        profile_sets: parsed.profile_sets,
        coordinated_baseline: parsed.coordinated_baseline,
        attach_timeout: Duration::from_secs_f64(parsed.scheduler_attach_timeout_sec),
        current_container_exclusive: parsed.current_container_exclusive,
        loop_order: parsed.loop_order,
        loop_sync_dir,
        pid_namespace,
        hide_paths: parsed.hide_paths,
        pause_on_launch: parsed.pause_on_launch,
    })
}

fn sha256_file(path: &Path) -> Result<String, TraceProfileError> {
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn shell_quote(value: &str) -> String {
    if !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_@%+=:,./-".contains(&byte))
    {
        value.to_owned()
    } else {
        format!("'{}'", value.replace('\'', "'\\''"))
    }
}

fn mount(source: &Path, target: &str, readonly: bool) -> Result<String, TraceProfileError> {
    let source = source.to_str().ok_or_else(|| {
        TraceProfileError::new(format!(
            "native Docker bind mount path must be valid UTF-8: {}",
            source.display()
        ))
    })?;
    if source.contains(',') {
        return Err(TraceProfileError::new(format!(
            "native Docker bind mount path must not contain a comma: {source}"
        )));
    }
    Ok(format!(
        "type=bind,src={source},dst={target}{}",
        if readonly { ",readonly" } else { "" }
    ))
}

fn prepare_pipeline_output(path: &Path) -> Result<PathBuf, TraceProfileError> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() {
                return Err(TraceProfileError::new(format!(
                    "pipeline output path must not be a symbolic link: {}",
                    path.display()
                )));
            }
            if !metadata.is_dir() {
                return Err(TraceProfileError::new(format!(
                    "pipeline output path is not a directory: {}",
                    path.display()
                )));
            }
            if fs::read_dir(path)?.next().transpose()?.is_some() {
                return Err(TraceProfileError::new(format!(
                    "pipeline output directory must be new or empty: {}",
                    path.display()
                )));
            }
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            fs::create_dir_all(path).map_err(|error| {
                TraceProfileError::new(format!(
                    "unable to create pipeline output directory {}: {error}",
                    path.display()
                ))
            })?;
        }
        Err(error) => return Err(error.into()),
    }
    let metadata = fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(TraceProfileError::new(format!(
            "pipeline output path changed after preflight: {}",
            path.display()
        )));
    }
    if fs::read_dir(path)?.next().transpose()?.is_some() {
        return Err(TraceProfileError::new(format!(
            "pipeline output directory changed after preflight: {}",
            path.display()
        )));
    }
    let canonical = fs::canonicalize(path)?;
    fs::create_dir(canonical.join("replay"))?;
    Ok(canonical)
}

fn trace_header<'a>(trace: &'a TaskTraceTrace, field: &str) -> &'a Value {
    trace.header().get(field).unwrap_or(&Value::Null)
}

fn replay_command(
    config: &TraceProfileConfig,
    trace_name: &str,
    directory: &str,
    range: StepRange,
) -> String {
    let mut arguments = vec![
        CONTROLLER_EXECUTABLE.to_owned(),
        "replay".to_owned(),
        "trace".to_owned(),
        format!("{TRACE_MOUNT}/{trace_name}"),
        "--output".to_owned(),
        format!("{directory}/replay_report.json"),
        "--cwd".to_owned(),
        config.workdir.clone(),
        "--pacing".to_owned(),
        config.pacing.clone(),
    ];
    if let Some(timeout) = config.timeout_sec {
        arguments.extend(["--timeout-sec".to_owned(), timeout.to_string()]);
    }
    if config.loop_order {
        // the profile output directory, which the host sees as <output-dir>/container_profile
        arguments.extend([
            "--loop-sync-dir".to_owned(),
            format!("{LOOP_SYNC_PROFILE_DIR}/loop_order"),
        ]);
    }
    arguments.extend(range.arguments());
    arguments
        .iter()
        .map(|argument| shell_quote(argument))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The finalized trace plus the native replay controller (this executable), resolved and hashed.
struct TraceSource {
    trace: TaskTraceTrace,
    /// How many actions the step range keeps.
    selected_actions: usize,
    /// The actions replayed before the range, when one of them runs and no
    /// checkpoint already holds their result.
    prefix: Option<StepRange>,
    trace_path: PathBuf,
    trace_sha256: String,
    controller: PathBuf,
    controller_sha256: String,
}

fn load_trace_source(config: &TraceProfileConfig) -> Result<TraceSource, TraceProfileError> {
    let trace = trace_replay::read_trace(&config.trace)
        .map_err(|error| TraceProfileError::new(error.to_string()))?;
    let selected_actions = trace
        .clone()
        .select_steps(config.step_range)
        .map_err(|error| TraceProfileError::new(error.to_string()))?
        .action_count();
    let prefix = config.step_range.prefix(|prefix| {
        !config.checkpoint.resumes() && trace.clone().select_steps(prefix).is_ok()
    });
    let trace_path = config.trace.canonicalize().map_err(|error| {
        TraceProfileError::new(format!(
            "unable to canonicalize TaskTrace trace {}: {error}",
            config.trace.display()
        ))
    })?;
    let trace_sha256 = sha256_file(&trace_path)?;
    let controller = env::current_exe()?.canonicalize()?;
    if !controller.is_file() {
        return Err(TraceProfileError::new(format!(
            "native replay controller is not a regular file: {}",
            controller.display()
        )));
    }
    let controller_sha256 = sha256_file(&controller)?;
    Ok(TraceSource {
        trace,
        selected_actions,
        prefix,
        trace_path,
        trace_sha256,
        controller,
        controller_sha256,
    })
}

struct PreparedProfile {
    profile: ProfileConfig,
    source: TraceSource,
    output_dir: PathBuf,
}

fn prepare_profile(config: &TraceProfileConfig) -> Result<PreparedProfile, TraceProfileError> {
    let image = config.image.clone().ok_or_else(|| {
        TraceProfileError::new("--image is required for the docker, enroot, and openshell runtimes")
    })?;
    let source = load_trace_source(config)?;
    let trace_name = source
        .trace_path
        .file_name()
        .and_then(OsStr::to_str)
        .ok_or_else(|| TraceProfileError::new("TaskTrace trace filename must be valid UTF-8"))?;
    let trace_parent = source
        .trace_path
        .parent()
        .ok_or_else(|| TraceProfileError::new("TaskTrace trace has no parent directory"))?;
    let output_dir = prepare_pipeline_output(&config.output_dir)?;
    let replay_dir = output_dir.join("replay");
    let replay = |directory: &str, range| replay_command(config, trace_name, directory, range);

    let mut profile = ProfileConfig::new(
        image,
        replay(REPLAY_MOUNT, config.step_range),
        output_dir.join("container_profile"),
    );
    profile.prepare_command = StepRange::prepare_command(
        source.prefix,
        Vec::from_iter(config.prepare_command.clone()),
        |prefix| replay(&format!("{REPLAY_MOUNT}/prefix"), prefix),
    );
    profile.verification_command = config.verification_command.clone();
    profile.cpuset_cpus = config.cpuset_cpus.clone();
    profile.allocated_cpus = config.allocated_cpus;
    profile.cpu_limit = config.cpu_limit;
    profile.memory_limit_bytes = config.memory_limit_bytes;
    profile.memory_swap_total_limit_bytes = config.memory_swap_total_limit_bytes;
    profile.memory_profile = config.memory_profile;
    profile.memory_sample_interval_sec = config.memory_sample_interval_sec;
    profile.agentscry = config.agentscry.clone();
    profile.hardware_perf_binary = config.hardware_perf_binary.clone();
    profile.hardware_perf_events = config.hardware_perf_events.clone();
    profile.hardware_perf_attach_timeout = config.hardware_perf_attach_timeout;
    profile.hardware_perf_minimum_running_ratio = config.hardware_perf_minimum_running_ratio;
    profile.scheduler_concurrency = config.scheduler_concurrency;
    profile.scheduler_backend = config.scheduler_backend.clone();
    profile.scheduler_bcc_buffer_pages = config.scheduler_bcc_buffer_pages;
    profile.scheduler_perf_binary = config.scheduler_perf_binary.clone();
    profile.scheduler_perf_mmap_pages = config.scheduler_perf_mmap_pages;
    profile.scheduler_cpu_tolerance_fraction = config.scheduler_cpu_tolerance_fraction;
    profile.scheduler_cpu_tolerance_sec = config.scheduler_cpu_tolerance_sec;
    profile.proc_stat_comparison = config.proc_stat_comparison;
    profile.proc_stat_interval_sec = config.proc_stat_interval_sec;
    profile.proc_stat_baseline_sec = config.proc_stat_baseline_sec;
    profile.workdir = Some(config.workdir.clone());
    profile.shell = config.shell.clone();
    profile.string_limit = config.string_limit;
    profile.network = config.network.clone();
    profile.network_policy = config.network_policy.clone();
    profile.network_policy_proxy_image = config.network_policy_proxy_image.clone();
    profile.network_policy_external_network = config.network_policy_external_network.clone();
    profile.runtime = config.runtime.clone();
    profile.docker = config.docker.clone();
    profile.enroot = config.enroot.clone();
    profile.openshell = config.openshell.clone();
    profile.openshell_managed = config.openshell_managed;
    profile.attach_timeout = config.attach_timeout;
    profile.pause_on_launch = config.pause_on_launch.clone();
    if config.coordinated_baseline {
        profile.set_coordinated_baseline();
    } else if config.profile_sets.is_empty() {
        profile.set_untraced_baseline();
        profile
            .set_strace_mode(&config.strace_mode)
            .map_err(|error| TraceProfileError::new(error.to_string()))?;
    } else {
        profile.profile_sets = config.profile_sets.clone();
    }
    let trace_mount = if config.runtime == "openshell" {
        mount(
            &source.trace_path,
            &format!("{TRACE_MOUNT}/{trace_name}"),
            true,
        )?
    } else {
        mount(trace_parent, TRACE_MOUNT, true)?
    };
    profile.mounts = vec![
        trace_mount,
        mount(&replay_dir, REPLAY_MOUNT, false)?,
        mount(&source.controller, CONTROLLER_EXECUTABLE, true)?,
    ];
    profile.workload_identity = Some(json!({
        "task_name": trace_header(&source.trace, "task_name"),
        "source_trial": trace_header(&source.trace, "source_trial"),
    }));
    profile.source_identity = Some(json!({
        "format": "trace",
        "schema_version": trace_header(&source.trace, "schema_version"),
        "sha256": source.trace_sha256,
        "action_count": source.trace.action_count(),
        "rust_controller_binary_sha256": source.controller_sha256,
    }));
    profile.expected_outcome = Some(json!({
        "kind": "source-recorded-action-outcomes",
        "action_count": source.selected_actions,
    }));
    profile.checkpoint_label = config.checkpoint.image_label();
    Ok(PreparedProfile {
        profile,
        source,
        output_dir,
    })
}

/// `--runtime current`: this executable replays in place, on the container's own filesystem.
fn current_replay_command(
    config: &TraceProfileConfig,
    controller: &Path,
    trace_path: &Path,
    output_dir: &Path,
    directory: &str,
    range: StepRange,
) -> String {
    let mut arguments = vec![
        controller.to_string_lossy().into_owned(),
        "replay".to_owned(),
        "trace".to_owned(),
        trace_path.to_string_lossy().into_owned(),
        "--output".to_owned(),
        output_dir
            .join(directory)
            .join("replay_report.json")
            .to_string_lossy()
            .into_owned(),
        "--cwd".to_owned(),
        config.workdir.clone(),
        "--pacing".to_owned(),
        config.pacing.clone(),
    ];
    if let Some(timeout) = config.timeout_sec {
        arguments.extend(["--timeout-sec".to_owned(), timeout.to_string()]);
    }
    if config.loop_order {
        let sync_dir = config
            .loop_sync_dir
            .clone()
            .unwrap_or_else(|| output_dir.join("container_profile/loop_order"));
        arguments.extend([
            "--loop-sync-dir".to_owned(),
            sync_dir.to_string_lossy().into_owned(),
        ]);
    }
    arguments.extend(range.arguments());
    arguments
        .iter()
        .map(|argument| shell_quote(argument))
        .collect::<Vec<_>>()
        .join(" ")
}

fn current_profile_config(
    config: &TraceProfileConfig,
    source: &TraceSource,
    output_dir: &Path,
) -> Result<crate::current_profile::CurrentProfileConfig, TraceProfileError> {
    let invocation_cwd = env::current_dir()?;
    let controller_source = crate::current_profile::discover_controller_source(&source.controller);
    let task_environment = crate::current_profile::sanitized_controller_environment(
        &source.controller,
        controller_source.as_deref(),
        &invocation_cwd,
    )
    .map_err(|error| TraceProfileError::new(error.to_string()))?;
    let workdir = PathBuf::from(&config.workdir);
    let mut needed = vec![
        ("trace", source.trace_path.as_path()),
        ("profile output directory", output_dir),
        ("workdir", workdir.as_path()),
        ("TaskTrace executable", source.controller.as_path()),
    ];
    if let Some(sync_dir) = &config.loop_sync_dir {
        needed.push(("loop-sync directory", sync_dir));
    }
    crate::current_profile::validate_hide_paths(&config.hide_paths, &needed)
        .map_err(|error| TraceProfileError::new(error.to_string()))?;
    let replay = |directory, range| {
        current_replay_command(
            config,
            &source.controller,
            &source.trace_path,
            output_dir,
            directory,
            range,
        )
    };
    Ok(crate::current_profile::CurrentProfileConfig {
        command: replay("replay", config.step_range),
        prepare_command: StepRange::prepare_command(
            source.prefix,
            Vec::from_iter(config.prepare_command.clone()),
            |prefix| replay("replay/prefix", prefix),
        ),
        output_dir: output_dir.join("container_profile"),
        workdir,
        shell: config.shell.clone(),
        environment: task_environment.assignments,
        unset_environment: task_environment.unset_names,
        strace_mode: config.strace_mode.clone(),
        string_limit: config.string_limit,
        allocated_cpus: config.allocated_cpus,
        exclusive: config.current_container_exclusive,
        adopt_orphans: true,
        pid_namespace: config.pid_namespace,
        hide_paths: config.hide_paths.clone(),
    })
}

/// Normalizes Docker's short forms of an image reference, so `ubuntu` equals `docker.io/library/ubuntu`.
fn normalize_image_reference(reference: &str) -> String {
    let reference = reference.trim();
    let (name, digest) = match reference.split_once('@') {
        Some((name, digest)) => (name, Some(digest)),
        None => (reference, None),
    };
    let last_component = name.rfind('/').map_or(0, |index| index + 1);
    let (repository, tag) = match name[last_component..].rfind(':') {
        Some(index) => (
            &name[..last_component + index],
            Some(&name[last_component + index + 1..]),
        ),
        None => (name, None),
    };
    let repository = repository
        .strip_prefix("docker.io/")
        .or_else(|| repository.strip_prefix("index.docker.io/"))
        .unwrap_or(repository);
    let repository = repository
        .strip_prefix("library/")
        .filter(|rest| !rest.contains('/'))
        .unwrap_or(repository);
    let tag = tag.or(digest.is_none().then_some("latest"));
    let mut normalized = repository.to_owned();
    if let Some(tag) = tag {
        normalized.push(':');
        normalized.push_str(tag);
    }
    if let Some(digest) = digest {
        normalized.push('@');
        normalized.push_str(digest);
    }
    normalized
}

/// The digest-pinned task image the trace records (`environment.task_image.image`), if any.
/// An unreadable trace is an error, so it is not reported as a missing `--image`.
fn recorded_task_image(trace: &Path) -> Result<Option<String>, TraceProfileError> {
    let trace = trace_replay::read_trace(trace)
        .map_err(|error| TraceProfileError::new(error.to_string()))?;
    Ok(trace
        .header()
        .get("environment")
        .and_then(|environment| environment.get("task_image"))
        .and_then(|task_image| task_image.get("image"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|image| !image.is_empty())
        .map(str::to_owned))
}

/// This host's platform in the form `docker image inspect` reports, such as `linux/amd64`.
fn host_platform() -> String {
    let architecture = match env::consts::ARCH {
        "x86_64" => "amd64",
        "aarch64" => "arm64",
        other => other,
    };
    format!("{}/{architecture}", env::consts::OS)
}

/// The repository digests Docker lists for a local image, or `None` when Docker cannot inspect it.
fn image_repo_digests(docker: &str, image: &str) -> Option<Vec<String>> {
    let output = Command::new(docker)
        .args([
            "image",
            "inspect",
            "--format",
            "{{json .RepoDigests}}",
            image,
        ])
        .stderr(Stdio::null())
        .output()
        .ok()
        .filter(|output| output.status.success())?;
    serde_json::from_slice::<Option<Vec<String>>>(&output.stdout)
        .ok()
        .map(Option::unwrap_or_default)
}

/// Compares the replay image and this host with the trace's `environment.task_image`.
///
/// A replay image named differently, such as by tag, is the same image when `replay_digests`
/// lists the recorded digest for it; without its digests, it is `unknown` rather than `different`.
fn task_image(
    trace: &TaskTraceTrace,
    replay_image: Option<&str>,
    replay_digests: impl FnOnce(&str) -> Option<Vec<String>>,
) -> Option<Value> {
    let recorded = trace
        .header()
        .get("environment")
        .and_then(|environment| environment.get("task_image"))
        .filter(|value| value.is_object())?;
    let text = |key: &str| {
        recorded
            .get(key)
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
    };
    let (image, platform) = (text("image"), text("platform"));
    let digest = |reference: &str| {
        reference
            .split_once('@')
            .map(|(_, digest)| digest.trim().to_owned())
    };
    let matches = match (image, replay_image) {
        (Some(image), Some(replay))
            if normalize_image_reference(image) == normalize_image_reference(replay) =>
        {
            "same"
        }
        (Some(image), Some(replay)) => match (digest(image), replay_digests(replay)) {
            (Some(recorded), Some(digests))
                if digests
                    .iter()
                    .any(|listed| digest(listed).as_ref() == Some(&recorded)) =>
            {
                "same"
            }
            (Some(_), Some(_)) => "different",
            _ => "unknown",
        },
        _ => "unknown",
    };
    Some(json!({
        "image": image,
        "platform": platform,
        "replay_image": replay_image,
        "host_platform": host_platform(),
        "matches": matches,
    }))
}

/// Lines for stderr when the replay image or this host's platform is not what the capture recorded.
fn task_image_warnings(block: &Value) -> Vec<String> {
    let text = |key: &str| block.get(key).and_then(Value::as_str);
    let mut warnings = Vec::new();
    if let (Some("different"), Some(image), Some(replay)) =
        (text("matches"), text("image"), text("replay_image"))
    {
        warnings.push(format!(
            "the trace records task image {image}; replaying on {replay}, which may be a different image"
        ));
    }
    if let (Some(platform), Some(host)) = (text("platform"), text("host_platform")) {
        if platform != host {
            warnings.push(format!(
                "the trace's task image is {platform} and this host is {host}; the replay needs the image's {host} variant"
            ));
        }
    }
    warnings
}

/// Pull the trace's task image unless Docker already has it.
fn pull_trace_image(
    docker: &str,
    image: &str,
    public_program: &str,
) -> Result<(), TraceProfileError> {
    let present = Command::new(docker)
        .args(["image", "inspect", image])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success());
    if present {
        return Ok(());
    }
    eprintln!("{public_program}: pulling the trace's task image {image}");
    let status = Command::new(docker)
        .args(["pull", image])
        .stdout(Stdio::null())
        .status()
        .map_err(|error| TraceProfileError::new(format!("unable to run {docker} pull: {error}")))?;
    if status.success() {
        Ok(())
    } else {
        Err(TraceProfileError::new(format!(
            "unable to pull the trace's task image {image}; pull it or pass --image"
        )))
    }
}

/// Compares the replay image with the trace's `environment.runtime_image`: derived, base, different or unknown.
fn source_image(trace: &TaskTraceTrace, replay_image: Option<&str>) -> Option<Value> {
    let recorded = trace
        .header()
        .get("environment")
        .and_then(|environment| environment.get("runtime_image"))
        .filter(|value| !value.is_null())?;
    let text = |key: &str| {
        recorded
            .get(key)
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
    };
    let (image, base_image) = (text("image"), text("base_image"));
    let same = |recorded: Option<&str>, replay: &str| {
        recorded.is_some_and(|recorded| {
            normalize_image_reference(recorded) == normalize_image_reference(replay)
        })
    };
    let matches = match replay_image {
        _ if image.is_none() && base_image.is_none() => "unknown",
        None => "unknown",
        Some(replay) if same(image, replay) => "derived",
        Some(replay) if same(base_image, replay) => "base",
        Some(_) => "different",
    };
    Some(json!({
        "runtime": text("runtime"),
        "image": image,
        "base_image": base_image,
        "replay_image": replay_image,
        "matches": matches,
    }))
}

/// One line for stderr when the replay image is not the image the capture ran on.
fn source_image_warning(block: &Value) -> Option<String> {
    let matches = block.get("matches").and_then(Value::as_str)?;
    if !matches!(matches, "base" | "different") {
        return None;
    }
    let text = |key: &str| block.get(key).and_then(Value::as_str);
    let captured = text("image").or(text("base_image"))?;
    let replay = text("replay_image")?;
    let base = if matches == "base" {
        ", the base image it was derived from,"
    } else {
        ""
    };
    Some(format!(
        "capture ran on {captured}; replaying on {replay}{base} may differ in installed packages and file ownership"
    ))
}

fn report_fields(
    config: &TraceProfileConfig,
    source: &TraceSource,
    output_dir: &Path,
) -> Result<Value, TraceProfileError> {
    let current = config.runtime == "current";
    let controller_identity = if current {
        json!({
            "kind": "rust-current-container-binary",
            "sha256": source.controller_sha256,
            "path": source.controller,
        })
    } else {
        crate::openshell_runtime::host_controller_identity(
            &config.runtime,
            &source.controller_sha256,
            CONTROLLER_EXECUTABLE,
        )
    };
    let mut fields = json!({
        "schema_version": PIPELINE_SCHEMA_VERSION,
        "task_name": trace_header(&source.trace, "task_name"),
        "source_trial": trace_header(&source.trace, "source_trial"),
        "source_reward": trace_header(&source.trace, "reward"),
        "source_trace": source.trace_path.to_string_lossy(),
        "source_trace_sha256": source.trace_sha256,
        "source_trace_schema_version": trace_header(&source.trace, "schema_version"),
        "source_limitations": source.trace.header().get("limitations").cloned().unwrap_or_else(|| json!([])),
        "image": config.image,
        "runtime": config.runtime,
        "pacing": config.pacing,
        "loop_order": config.loop_order,
        "controller_runtime": if current { "image" } else { "rust-host-mount" },
        "controller_identity": controller_identity,
        "current_container_exclusive": if current { json!(config.current_container_exclusive) } else { Value::Null },
    });
    // A resumed profile runs on its checkpoint's image, which holds the save
    // run's --image and its changes.
    let replay_image = config.checkpoint.source_image().or(config.image.as_deref());
    if let Some(block) = source_image(&source.trace, replay_image) {
        fields["source_image"] = block;
    }
    let replay_digests = |image: &str| {
        (config.runtime == "docker")
            .then(|| image_repo_digests(&config.docker, image))
            .flatten()
    };
    if let Some(block) = task_image(&source.trace, replay_image, replay_digests) {
        fields["task_image"] = block;
    }
    config
        .step_range
        .report_into(source.prefix, &mut fields, output_dir);
    config.checkpoint.report_into(&mut fields, output_dir)?;
    Ok(fields)
}

fn warn_on_source_image(fields: &Value, public_program: &str) {
    let warnings = fields
        .get("source_image")
        .and_then(source_image_warning)
        .into_iter()
        .chain(
            fields
                .get("task_image")
                .map(task_image_warnings)
                .unwrap_or_default(),
        );
    for warning in warnings {
        eprintln!("{public_program}: warning: {warning}");
    }
}

fn run_current_trace_profile(
    config: &TraceProfileConfig,
    public_program: &str,
) -> Result<Value, TraceProfileError> {
    let cancelled = || profile_container::process_signal_cancelled();
    if cancelled() {
        return Err(TraceProfileError::new(
            "current-container profile cancelled before output creation",
        ));
    }
    let source = load_trace_source(config)?;
    let (command_env_field, command_env) = source
        .trace
        .command_env()
        .map_err(|error| TraceProfileError::new(error.to_string()))?;
    if command_env_field != Some("command_env") || command_env.is_empty() {
        return Err(TraceProfileError::new(
            "--runtime current replays only traces that record their command environment \
             (environment.command_env in the trace header); capture the trace again with a \
             current tasktrace-capture",
        ));
    }
    let output_dir = prepare_pipeline_output(&config.output_dir)?;
    let fields = report_fields(config, &source, &output_dir)?;
    warn_on_source_image(&fields, public_program);
    let request = current_profile_config(config, &source, &output_dir)?;
    let mut container_report =
        crate::current_profile::run_current_profile_with_cancel(&request, Some(&cancelled))
            .map_err(|error| TraceProfileError::new(error.to_string()))?;
    if cancelled() {
        crate::current_profile::mark_cancelled(&mut container_report);
    }
    let report = crate::profile_pipeline::finish_profiled_replay(
        &container_report,
        &output_dir,
        Path::new("replay/replay_report.json"),
        fields,
        &[],
        false,
    )
    .map_err(|error| TraceProfileError::new(error.to_string()))?;
    if cancelled() {
        return Err(TraceProfileError::new(
            "profile interrupted during pipeline publication",
        ));
    }
    Ok(report)
}

fn run_trace_profile(
    config: &TraceProfileConfig,
    public_program: &str,
) -> Result<Value, TraceProfileError> {
    if config.runtime == "current" {
        return run_current_trace_profile(config, public_program);
    }
    // Pull before prepare_profile creates the output directory, so a failed pull can be retried as is.
    if let (true, Some(image)) = (config.image_from_trace, config.image.as_deref()) {
        eprintln!("{public_program}: replaying on the trace's task image {image}");
        pull_trace_image(&config.docker, image, public_program)?;
    }
    let prepared = prepare_profile(config)?;
    let fields = report_fields(config, &prepared.source, &prepared.output_dir)?;
    warn_on_source_image(&fields, public_program);
    let run = profile_container::run_profile(prepared.profile, None)
        .map_err(|error| TraceProfileError::new(error.to_string()))?;
    if profile_container::process_signal_cancelled() {
        return Err(TraceProfileError::new(
            "profile interrupted before pipeline publication",
        ));
    }
    let report = crate::profile_pipeline::finish_profiled_replay(
        &run.report,
        &prepared.output_dir,
        Path::new("replay/replay_report.json"),
        fields,
        &config.profile_sets,
        config.coordinated_baseline,
    )
    .map_err(|error| TraceProfileError::new(error.to_string()))?;
    if profile_container::process_signal_cancelled() {
        return Err(TraceProfileError::new(
            "profile interrupted during pipeline publication",
        ));
    }
    config
        .checkpoint
        .save(
            config.step_range,
            &report,
            &prepared.output_dir,
            run.checkpoint_image,
        )
        .map_err(TraceProfileError::new)?;
    Ok(report)
}

fn usage(program: &str, output: &mut dyn Write) {
    let _ = writeln!(
        output,
        "usage: {program} [-h] [--image IMAGE] [--runtime {{docker,enroot,current,openshell}}] --output-dir OUTPUT_DIR [--cpu-limit CPU_LIMIT] [--cpuset-cpus CPUSET_CPUS] [--allocated-cpus ALLOCATED_CPUS] [--pacing {{recorded,unpaced}}] [--loop-order] [--loop-sync-dir DIR] [--pid-namespace {{auto,new,container}}] [--hide-path PATH] [options] trace"
    );
}

fn help(program: &str) {
    usage(program, &mut io::stdout());
    println!();
    println!(
        "Profile a finalized TaskTrace shell-action trace in a disposable Docker or Enroot image."
    );
    println!();
    println!("The native replay controller is mounted read-only into the measured sandbox.");
    println!("Supported profiler modes: explicit --strace-mode execve/process, untraced baseline, --memory-profile, --coordinated-baseline, --profile-set cpu-average, --profile-set cpu-peak, --profile-set cpu-compare, --profile-set memory-detail, --profile-set software-deep, --profile-set hardware-deep, and host-context --proc-stat-comparison.");
    println!("Native scheduler tracing supports --scheduler-backend bcc (default) and perf.");
    println!("Native Enroot requests are wall-time-only and do not accept profiler sets.");
    println!("--agentscry-dir DIR --agentscry-image IMAGE [--agentscry-python PATH] (Docker only) records every replay process's exit accounting with a privileged AgentScry sidecar and assigns each process to the action that started it.");
    println!("--runtime current replays inside the container that already runs TaskTrace (no --image, no nested container): CPU accounting comes from this container's cgroup-v2 cpu.stat; without one (a cgroup-v1 node) it counts the replay's reaped processes (getrusage) and the profile is judged on wall time; --current-container-exclusive asserts the sandbox is dedicated to the replay. The trace must record its command environment (environment.command_env).");
    println!("--pid-namespace (current only, default auto): `container` replays in the container's own process list and refuses one that shares the node's; `new` runs the replay as the first process of a PID and mount namespace TaskTrace creates (CPU from reaped processes, judged on wall time); `auto` picks `new` when kernel threads are visible, i.e. the container shares the node's process list (a pyxis container on Slurm), else `container`.");
    println!("--hide-path PATH (current, repeatable; needs a created namespace) covers a directory the task image did not ship, such as a launcher's mount, with an empty read-only tmpfs inside that namespace.");
    println!("--runtime openshell replays in an NVIDIA OpenShell sandbox and reports task-scoped CPU; it requires --network-policy no-network or allowlist. --openshell-gateway managed (the default) downloads and runs OpenShell for this command; --openshell-gateway existing uses the gateway selected in your OpenShell CLI, which --openshell PATH selects. Replayed commands run as UID 1000 with HOME=/sandbox unless the trace's recorded environment sets HOME.");
    println!("When the trace records environment.runtime_image (the image the capture ran on), the report's source_image compares --image (with --checkpoint, the save run's --image) with it, and a warning is printed when --image is the base image or a different image.");
    println!("With --runtime docker, --image defaults to the trace's environment.task_image.image (the digest-pinned image the capture started from), pulled if Docker does not have it. The report's task_image compares the replay image and this host's platform with the recorded ones, and a warning is printed when either differs.");
    println!("--loop-order (enroot or current, --pacing unpaced) replays alongside an LLM-side replay in the recorded agent loop's order, handing off through <output-dir>/container_profile/loop_order; the trace's actions need after_llm_index (tasktrace-capture --trajectory-timings omit).");
    println!("--loop-sync-dir DIR (current, with --loop-order) hands off through DIR instead, for an LLM-side replay in another container of the same pod that shares DIR (a memory-backed volume).");
    println!("--save-checkpoint DIR (Docker, with --through-step) keeps the container's files after the last action; --checkpoint DIR starts at the next action from them instead of replaying the earlier ones.");
    println!("--pause-on-launch LABEL (Docker) labels the container tasktrace.pause-on-launch=LABEL and pauses it before measurement starts; measurement starts after docker unpause.");
}

fn cli_error(program: &str, message: impl fmt::Display) -> i32 {
    usage(program, &mut io::stderr());
    eprintln!("{program}: error: {message}");
    2
}

fn display(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(value)) => value.clone(),
        Some(Value::Null) | None => "None".to_owned(),
        Some(value) => value.to_string(),
    }
}

fn print_cpu(cpu: &Value) {
    println!(
        "Wall time: {:.9} sec",
        cpu["wall_sec"].as_f64().unwrap_or(0.0)
    );
    if let Some(usage) = cpu["usage_sec"].as_f64() {
        println!("CPU time: {usage:.9} sec");
    } else {
        println!("CPU time: n/a (task-scoped cgroup cpu.stat unavailable)");
    }
    if let Some(average) = cpu["average_logical_cores_used"].as_f64() {
        println!("Average logical cores used: {average:.6}");
    } else {
        println!("Average logical cores used: n/a (task-scoped cgroup cpu.stat unavailable)");
    }
    if let (Some(percent), Some(capacity)) = (
        cpu["utilization_percent_of_allocation"].as_f64(),
        cpu["allocated_logical_cpus"].as_f64(),
    ) {
        println!("Allocated CPU utilization: {percent:.3}% of {capacity} logical CPUs");
    }
}

pub fn main(arguments: &[OsString], public_program: &str) -> i32 {
    let config = match parse_arguments(arguments) {
        Ok(Some(config)) => config,
        Ok(None) => {
            help(public_program);
            return 0;
        }
        Err(error) => return cli_error(public_program, error),
    };
    let guard = match profile_container::ProfileSignalGuard::install() {
        Ok(guard) => guard,
        Err(error) => return cli_error(public_program, error),
    };
    let result = run_trace_profile(&config, public_program);
    drop(guard);
    let report = match result {
        Ok(report) => report,
        Err(error) if profile_container::process_signal_cancelled() => {
            eprintln!("{public_program}: interrupted: {error}");
            return 130;
        }
        Err(error) => return cli_error(public_program, error),
    };
    let replay = &report["replay_summary"];
    println!("Task: {}", display(report.get("task_name")));
    println!("Source trial: {}", display(report.get("source_trial")));
    println!(
        "Actions: {}/{} executed, {} timed out, {} source-outcome mismatches",
        replay["actions_executed"],
        replay["actions_recorded"],
        replay["actions_timed_out"],
        replay["source_outcome_mismatch_count"],
    );
    print_cpu(&report["container_cpu"]);
    if let Some(scheduler) = report
        .get("scheduler_concurrency")
        .filter(|value| !value.is_null())
    {
        println!(
            "Peak simultaneous logical cores: {}",
            scheduler["peak_simultaneous_logical_cores"]
        );
        println!(
            "Scheduler/cgroup CPU validation: {}",
            if scheduler["cgroup_validation"]["valid_for_concurrency_reporting"]
                == Value::Bool(true)
            {
                "valid"
            } else {
                "invalid"
            }
        );
    }
    if let Some(peak) = report.pointer("/proc_stat_comparison/measurement/peak_active_logical_cpus")
    {
        println!("Sampled /proc active-CPU peak (comparison only): {}", peak);
    }
    println!(
        "Report: {}",
        config.output_dir.join("pipeline_report.json").display()
    );
    let invalid_memory = report
        .get("container_memory")
        .filter(|value| !value.is_null())
        .is_some_and(|memory| {
            memory.get("valid_for_observed_memory_reporting") != Some(&Value::Bool(true))
        });
    let invalid_scheduler = report
        .get("scheduler_concurrency")
        .filter(|value| !value.is_null())
        .is_some_and(|scheduler| {
            scheduler.pointer("/cgroup_validation/valid_for_concurrency_reporting")
                != Some(&Value::Bool(true))
        });
    (report.get("status").and_then(Value::as_str) != Some("valid")
        || invalid_memory
        || invalid_scheduler) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arguments(values: &[&str]) -> Vec<OsString> {
        values.iter().map(OsString::from).collect()
    }

    #[test]
    fn accepts_native_cpu_average_slice() {
        let parsed = parse_arguments(&arguments(&[
            "trace.jsonl",
            "--image",
            "sha256:image",
            "--output-dir",
            "out",
            "--cpuset-cpus",
            "0-3",
            "--pacing",
            "unpaced",
            "--profile-set",
            "cpu-average",
            "--network-policy",
            "no-network",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(parsed.cpuset_cpus.as_deref(), Some("0-3"));
        assert_eq!(parsed.profile_sets, ["cpu-average"]);
        assert_eq!(
            parsed.network_policy.effective_mode(),
            crate::network_policy::NetworkMode::NoNetwork
        );
    }

    #[test]
    fn accepts_and_maps_native_proc_stat_context() {
        let values = arguments(&[
            "trace.jsonl",
            "--image",
            "sha256:image",
            "--output-dir",
            "out",
            "--cpuset-cpus",
            "0-3",
            "--proc-stat-comparison",
            "--proc-stat-interval-sec",
            "0.05",
            "--proc-stat-baseline-sec",
            "0.15",
        ]);
        let parsed = parse_arguments(&values).unwrap().unwrap();
        assert!(parsed.proc_stat_comparison);
        assert_eq!(parsed.proc_stat_interval_sec, 0.05);
        assert_eq!(parsed.proc_stat_baseline_sec, 0.15);
    }

    #[test]
    fn accepts_native_memory_flag_and_memory_detail_set() {
        let values = arguments(&[
            "trace.jsonl",
            "--image",
            "sha256:image",
            "--output-dir",
            "out",
            "--cpuset-cpus",
            "0-3",
            "--memory-profile",
            "--memory-sample-interval-sec",
            "0.02",
            "--memory-limit-bytes",
            "134217728",
            "--memory-swap-total-limit-bytes",
            "134217728",
        ]);
        let parsed = parse_arguments(&values).unwrap().unwrap();
        assert!(parsed.memory_profile);
        assert!(parsed.profile_sets.is_empty());
        assert_eq!(parsed.memory_sample_interval_sec, 0.02);
        assert_eq!(parsed.memory_limit_bytes, Some(134_217_728));
        assert_eq!(parsed.memory_swap_total_limit_bytes, Some(134_217_728));

        let detail = arguments(&[
            "trace.jsonl",
            "--image",
            "sha256:image",
            "--output-dir",
            "out",
            "--cpuset-cpus",
            "0-3",
            "--profile-set",
            "memory-detail",
        ]);
        let parsed = parse_arguments(&detail).unwrap().unwrap();
        assert!(!parsed.memory_profile);
        assert_eq!(parsed.profile_sets, ["memory-detail"]);
    }

    #[test]
    fn proc_stat_requires_enforced_cpuset() {
        let error = parse_arguments(&arguments(&[
            "trace.jsonl",
            "--image",
            "image",
            "--output-dir",
            "out",
            "--allocated-cpus",
            "2",
            "--proc-stat-comparison",
        ]))
        .unwrap_err();
        assert!(error
            .to_string()
            .contains("--proc-stat-comparison requires --cpuset-cpus"));
    }

    #[test]
    fn perf_scheduler_modes_stay_native_and_preserve_configuration() {
        for mode in [
            vec!["--scheduler-concurrency"],
            vec!["--profile-set", "cpu-peak"],
            vec!["--profile-set", "cpu-compare"],
        ] {
            let mut values = vec![
                "trace.jsonl",
                "--image",
                "image",
                "--output-dir",
                "out",
                "--cpuset-cpus",
                "0-3",
                "--scheduler-backend",
                "perf",
                "--scheduler-perf-binary",
                "/opt/test-perf",
                "--scheduler-perf-mmap-pages",
                "128",
                "--scheduler-attach-timeout-sec",
                "3.5",
                "--scheduler-cpu-tolerance-fraction",
                "0.03",
                "--scheduler-cpu-tolerance-sec",
                "0.007",
            ];
            values.extend(mode);
            let arguments = arguments(&values);
            let parsed = parse_arguments(&arguments).unwrap().unwrap();
            assert_eq!(parsed.scheduler_backend, "perf");
            assert_eq!(parsed.scheduler_perf_binary, "/opt/test-perf");
            assert_eq!(parsed.scheduler_perf_mmap_pages, Some(128));
            assert_eq!(parsed.attach_timeout, Duration::from_secs_f64(3.5));
            assert_eq!(parsed.scheduler_cpu_tolerance_fraction, 0.03);
            assert_eq!(parsed.scheduler_cpu_tolerance_sec, 0.007);
        }
    }

    #[test]
    fn bcc_scheduler_modes_stay_native_and_preserve_buffer_pages() {
        for mode in [
            vec!["--scheduler-concurrency"],
            vec!["--profile-set", "cpu-peak"],
            vec!["--profile-set", "cpu-compare"],
        ] {
            let mut values = vec![
                "trace.jsonl",
                "--image",
                "image",
                "--output-dir",
                "out",
                "--cpuset-cpus",
                "0-3",
                "--scheduler-backend",
                "bcc",
                "--scheduler-bcc-buffer-pages",
                "64",
            ];
            values.extend(mode);
            let arguments = arguments(&values);
            let parsed = parse_arguments(&arguments).unwrap().unwrap();
            assert_eq!(parsed.scheduler_backend, "bcc");
            assert_eq!(parsed.scheduler_bcc_buffer_pages, Some(64));
        }
    }

    #[test]
    fn process_modes_stay_native_and_preserve_coordination_selection() {
        for (mode, expected) in [("execve", "execve"), ("process", "process")] {
            let values = arguments(&[
                "trace.jsonl",
                "--image",
                "image",
                "--output-dir",
                "out",
                "--allocated-cpus",
                "2",
                "--strace-mode",
                mode,
            ]);
            let parsed = parse_arguments(&values).unwrap().unwrap();
            assert_eq!(parsed.strace_mode, expected);
            assert!(parsed.profile_sets.is_empty());
            assert!(!parsed.coordinated_baseline);
        }

        let software_deep = arguments(&[
            "trace.jsonl",
            "--image",
            "image",
            "--output-dir",
            "out",
            "--allocated-cpus",
            "2",
            "--profile-set",
            "software-deep",
        ]);
        let parsed = parse_arguments(&software_deep).unwrap().unwrap();
        assert_eq!(parsed.strace_mode, "none");
        assert_eq!(parsed.profile_sets, ["software-deep"]);
        assert!(!parsed.coordinated_baseline);
    }

    #[test]
    fn enroot_wall_only_requests_parse_and_profiler_modes_fail_locally() {
        let supported = arguments(&[
            "trace.jsonl",
            "--runtime",
            "enroot",
            "--enroot",
            "/opt/enroot",
            "--image",
            "task.sqsh",
            "--output-dir",
            "out",
            "--allocated-cpus",
            "2",
            "--strace-mode",
            "none",
        ]);
        let parsed = parse_arguments(&supported).unwrap().unwrap();
        assert_eq!(parsed.runtime, "enroot");
        assert_eq!(parsed.enroot, "/opt/enroot");
        assert!(parsed.profile_sets.is_empty());

        for (mode, expected) in [
            (
                vec!["--profile-set", "cpu-average"],
                "requires the Docker runtime",
            ),
            (vec!["--scheduler-concurrency"], "currently Docker-only"),
            (vec!["--memory-profile"], "currently Docker-only"),
            (vec!["--cpu-limit", "1"], "Docker-only"),
        ] {
            let mut values = vec![
                "trace.jsonl",
                "--runtime",
                "enroot",
                "--image",
                "task.sqsh",
                "--output-dir",
                "out",
                "--allocated-cpus",
                "2",
                "--strace-mode",
                "none",
            ];
            values.extend(mode);
            let error = parse_arguments(&arguments(&values)).unwrap_err();
            assert!(error.to_string().contains(expected), "{values:?}: {error}");
        }
    }

    #[test]
    fn openshell_requests_parse_the_cpu_slice_and_reject_the_rest_locally() {
        let base = [
            "trace.jsonl",
            "--runtime",
            "openshell",
            "--image",
            "task:latest",
            "--output-dir",
            "out",
            "--cpuset-cpus",
            "2-3",
            "--network-policy",
            "no-network",
        ];
        let parsed = parse_arguments(&arguments(&base)).unwrap().unwrap();
        assert_eq!(parsed.runtime, "openshell");
        assert_eq!(parsed.openshell, "openshell");
        assert!(
            parsed.openshell_managed,
            "managed is the default gateway mode"
        );
        let mut custom = base.to_vec();
        custom.extend(["--openshell", "/opt/openshell", "--prepare-command", "true"]);
        let error = parse_arguments(&arguments(&custom))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("add --openshell-gateway existing"),
            "{error}"
        );
        custom.extend(["--openshell-gateway", "existing"]);
        let parsed = parse_arguments(&arguments(&custom)).unwrap().unwrap();
        assert!(!parsed.openshell_managed);
        assert_eq!(parsed.openshell, "/opt/openshell");
        assert_eq!(parsed.prepare_command.as_deref(), Some("true"));

        let mut unsupported = base.to_vec();
        unsupported.extend(["--cpu-limit", "1", "--memory-profile"]);
        let error = parse_arguments(&arguments(&unsupported))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("unsupported: --cpu-limit (use --cpuset-cpus), --memory-profile"),
            "{error}"
        );
        let public = parse_arguments(&arguments(&base[..base.len() - 2]))
            .unwrap_err()
            .to_string();
        assert!(public.contains("no public mode"), "{public}");
        let docker = parse_arguments(&arguments(&[
            "trace.jsonl",
            "--image",
            "task:latest",
            "--output-dir",
            "out",
            "--allocated-cpus",
            "1",
            "--openshell",
            "/opt/openshell",
        ]))
        .unwrap_err()
        .to_string();
        assert!(
            docker.contains("--openshell requires --runtime openshell"),
            "{docker}"
        );
        let default = parse_arguments(&arguments(&[
            "trace.jsonl",
            "--image",
            "task:latest",
            "--output-dir",
            "out",
            "--allocated-cpus",
            "1",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(default.runtime, "docker");
    }

    #[test]
    fn loop_order_needs_enroot_or_current_and_unpaced_and_hands_off_through_the_profile_dir() {
        let enroot = |extra: &[&'static str]| {
            let mut values = vec![
                "trace.jsonl",
                "--runtime",
                "enroot",
                "--image",
                "task.sqsh",
                "--output-dir",
                "out",
                "--allocated-cpus",
                "2",
                "--strace-mode",
                "none",
                "--loop-order",
            ];
            values.extend(extra);
            parse_arguments(&arguments(&values))
        };
        let config = enroot(&["--pacing", "unpaced"]).unwrap().unwrap();
        assert!(config.loop_order);
        assert!(
            replay_command(&config, "trace.jsonl", REPLAY_MOUNT, StepRange::default())
                .ends_with("--pacing unpaced --loop-sync-dir /tasktrace-profile-output/loop_order")
        );
        let error = enroot(&["--pacing", "unpaced", "--from-step", "2"]).unwrap_err();
        assert!(
            error.to_string().contains("cannot replay a step range"),
            "{error}"
        );

        let error = enroot(&["--pacing", "recorded"]).unwrap_err();
        assert!(
            error.to_string().contains("use --pacing unpaced"),
            "{error}"
        );
        let error = parse_arguments(&arguments(&[
            "trace.jsonl",
            "--image",
            "image",
            "--output-dir",
            "out",
            "--pacing",
            "unpaced",
            "--loop-order",
        ]))
        .unwrap_err();
        assert!(error.to_string().contains("enroot or current"), "{error}");
    }

    #[test]
    fn allowlist_and_backend_overrides_stay_native() {
        let parsed = parse_arguments(&arguments(&[
            "trace.jsonl",
            "--image",
            "image",
            "--output-dir",
            "out",
            "--allocated-cpus",
            "2",
            "--network-policy",
            "allowlist",
            "--allowed-host",
            "Allowed.TEST",
            "--network-policy-proxy-image",
            "fixture-proxy",
            "--network-policy-external-network",
            "fixture-external",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(
            parsed.network_policy.effective_mode(),
            crate::network_policy::NetworkMode::Allowlist
        );
    }

    #[test]
    fn unsupported_profiler_options_fail_before_runtime() {
        let mut values = vec![
            "trace.jsonl",
            "--image",
            "image",
            "--output-dir",
            "out",
            "--allocated-cpus",
            "2",
        ];
        values.extend(["--profile-set", "unknown-deep"]);
        let error = parse_arguments(&arguments(&values)).unwrap_err();
        assert!(error.to_string().contains("does not yet support"));
    }

    #[test]
    fn current_runtime_parses_without_image_and_rejects_docker_only_controls() {
        let parsed = parse_arguments(&arguments(&[
            "trace.jsonl",
            "--runtime",
            "current",
            "--output-dir",
            "out",
            "--allocated-cpus",
            "4",
            "--workdir",
            "/testbed",
            "--current-container-exclusive",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(parsed.runtime, "current");
        assert_eq!(parsed.image, None);
        assert!(parsed.current_container_exclusive);
        assert_eq!(parsed.allocated_cpus, Some(4.0));
        assert_eq!(parsed.workdir, "/testbed");

        let minimal = parse_arguments(&arguments(&[
            "trace.jsonl",
            "--runtime",
            "current",
            "--output-dir",
            "out",
        ]))
        .unwrap()
        .unwrap();
        assert!(!minimal.current_container_exclusive);
        assert_eq!(minimal.allocated_cpus, None);

        for (extra, message) in [
            (
                vec!["--image", "sha256:image"],
                "--runtime current does not accept --image",
            ),
            (vec!["--cpuset-cpus", "0-3"], "cannot enforce --cpuset-cpus"),
            (vec!["--cpu-limit", "2"], "cannot enforce --cpu-limit"),
            (
                vec!["--profile-set", "cpu-average"],
                "--profile-set is not supported by current-container runtime",
            ),
            (
                vec!["--network-policy", "no-network"],
                "network policy controls are not supported",
            ),
            (
                vec!["--memory-profile"],
                "memory profiling options are not supported",
            ),
            (
                vec!["--scheduler-concurrency"],
                "scheduler profiling options are not supported",
            ),
            (vec!["--image", ""], "--runtime current does not accept --image"),
            (
                vec!["--scheduler-backend", "bcc"],
                "scheduler profiling options are not supported",
            ),
            (
                vec!["--docker", "docker"],
                "runtime executable overrides are not supported",
            ),
            (
                vec!["--enroot", "enroot"],
                "runtime executable overrides are not supported",
            ),
        ] {
            let mut values = vec!["trace.jsonl", "--runtime", "current", "--output-dir", "out"];
            values.extend(extra);
            let error = parse_arguments(&arguments(&values))
                .err()
                .expect("current-container runtime rejects Docker-only controls");
            assert!(error.to_string().contains(message), "{error}");
        }

        let error = parse_arguments(&arguments(&[
            "trace.jsonl",
            "--image",
            "sha256:image",
            "--output-dir",
            "out",
            "--allocated-cpus",
            "2",
            "--current-container-exclusive",
        ]))
        .err()
        .expect("exclusivity assertion is current-only");
        assert!(
            error
                .to_string()
                .contains("--current-container-exclusive requires --runtime current"),
            "{error}"
        );
        let error = parse_arguments(&arguments(&["trace.jsonl", "--output-dir", "out"]))
            .err()
            .expect("docker without --image reads the image from the trace");
        assert!(
            error
                .to_string()
                .contains("TaskTrace trace does not exist: trace.jsonl"),
            "{error}"
        );
    }

    #[test]
    fn current_runtime_parses_the_pid_namespace_and_hidden_directories() {
        use crate::current_profile::PidNamespaceRequest;
        let parsed = parse_arguments(&arguments(&[
            "trace.jsonl",
            "--runtime",
            "current",
            "--output-dir",
            "out",
            "--pid-namespace",
            "new",
            "--hide-path",
            "/model",
            "--hide-path=/configs",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(parsed.pid_namespace, PidNamespaceRequest::New);
        assert_eq!(
            parsed.hide_paths,
            vec![PathBuf::from("/model"), PathBuf::from("/configs")]
        );
        let default = parse_arguments(&arguments(&[
            "trace.jsonl",
            "--runtime",
            "current",
            "--output-dir",
            "out",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(default.pid_namespace, PidNamespaceRequest::Auto);
        assert!(default.hide_paths.is_empty());

        for (extra, message) in [
            (
                vec!["--runtime", "current", "--pid-namespace", "host"],
                "invalid --pid-namespace \"host\"",
            ),
            (
                vec![
                    "--runtime",
                    "enroot",
                    "--image",
                    "task.sqsh",
                    "--allocated-cpus",
                    "4",
                    "--pid-namespace",
                    "new",
                ],
                "require --runtime current",
            ),
            (
                vec![
                    "--runtime",
                    "enroot",
                    "--image",
                    "task.sqsh",
                    "--allocated-cpus",
                    "4",
                    "--hide-path",
                    "/model",
                ],
                "require --runtime current",
            ),
        ] {
            let mut full = vec!["trace.jsonl", "--output-dir", "out"];
            full.extend(extra);
            let error = parse_arguments(&arguments(&full)).unwrap_err().to_string();
            assert!(error.contains(message), "{error}");
        }
    }

    #[test]
    fn current_replay_command_targets_local_trace_and_output_without_mounts() {
        let config = parse_arguments(&arguments(&[
            "trace.jsonl",
            "--runtime",
            "current",
            "--output-dir",
            "out",
            "--workdir",
            "/testbed",
            "--pacing",
            "unpaced",
            "--timeout-sec",
            "30",
        ]))
        .unwrap()
        .unwrap();
        let command = current_replay_command(
            &config,
            Path::new("/opt/tasktrace/bin/tasktrace"),
            Path::new("/traces/pytest-7236/trajectory.jsonl"),
            Path::new("/artifacts/run/profile"),
            "replay",
            StepRange::default(),
        );
        assert_eq!(
            command,
            "/opt/tasktrace/bin/tasktrace replay trace /traces/pytest-7236/trajectory.jsonl --output /artifacts/run/profile/replay/replay_report.json --cwd /testbed --pacing unpaced --timeout-sec 30"
        );
        assert!(!command.contains(TRACE_MOUNT));
        assert!(!command.contains(CONTROLLER_EXECUTABLE));
    }

    #[test]
    fn current_loop_order_hands_off_in_place() {
        for (sync_dir, handoff) in [
            (None, "/artifacts/run/profile/container_profile/loop_order"),
            (Some("/tt-handoff/loop_order"), "/tt-handoff/loop_order"),
        ] {
            let mut values = vec![
                "trace.jsonl",
                "--runtime",
                "current",
                "--output-dir",
                "out",
                "--pacing",
                "unpaced",
                "--loop-order",
            ];
            if let Some(dir) = sync_dir {
                values.extend(["--loop-sync-dir", dir]);
            }
            let config = parse_arguments(&arguments(&values)).unwrap().unwrap();
            assert!(config.loop_order);
            let command = current_replay_command(
                &config,
                Path::new("/opt/tasktrace/bin/tasktrace"),
                Path::new("/traces/trajectory.jsonl"),
                Path::new("/artifacts/run/profile"),
                "replay",
                StepRange::default(),
            );
            assert!(
                command.ends_with(&format!("--pacing unpaced --loop-sync-dir {handoff}")),
                "{command}"
            );
            assert!(!command.contains(LOOP_SYNC_PROFILE_DIR));
        }
        let error = parse_arguments(&arguments(&[
            "trace.jsonl",
            "--runtime",
            "current",
            "--output-dir",
            "out",
            "--loop-sync-dir",
            "/tt-handoff/loop_order",
        ]))
        .unwrap_err()
        .to_string();
        assert!(error.contains("--loop-sync-dir needs --loop-order and --runtime current"));
    }

    #[test]
    fn a_relative_loop_sync_directory_is_resolved_where_tasktrace_starts() {
        let config = parse_arguments(&arguments(&[
            "trace.jsonl",
            "--runtime",
            "current",
            "--output-dir",
            "out",
            "--workdir",
            "/testbed",
            "--pacing",
            "unpaced",
            "--loop-order",
            "--loop-sync-dir",
            "handoff",
        ]))
        .unwrap()
        .unwrap();
        let expected = env::current_dir().unwrap().join("handoff");
        assert_eq!(config.loop_sync_dir.as_deref(), Some(expected.as_path()));
        let command = current_replay_command(
            &config,
            Path::new("/opt/tasktrace/bin/tasktrace"),
            Path::new("/traces/trajectory.jsonl"),
            Path::new("/artifacts/run/profile"),
            "replay",
            StepRange::default(),
        );
        assert!(
            command.ends_with(&format!(
                "--loop-sync-dir {}",
                shell_quote(&expected.to_string_lossy())
            )),
            "{command}"
        );
    }

    #[test]
    fn a_hidden_directory_cannot_cover_the_loop_sync_directory() {
        let temp = tempfile::tempdir().unwrap();
        let trace = temp.path().join("trace.jsonl");
        fs::write(
            &trace,
            format!(
                "{}\n{}\n",
                json!({
                    "record_type": "trace",
                    "schema_version": "tasktrace-cpu-trace.v1",
                    "environment": {"command_env": {"PATH": "/usr/bin:/bin"}},
                }),
                json!({"record_type": "action", "action_index": 1, "command": "true"}),
            ),
        )
        .unwrap();
        let handoff = temp.path().join("handoff");
        fs::create_dir(&handoff).unwrap();
        let path = |path: &Path| path.to_str().unwrap().to_owned();
        let config = parse_arguments(&arguments(&[
            &path(&trace),
            "--runtime",
            "current",
            "--output-dir",
            &path(&temp.path().join("out")),
            "--pacing",
            "unpaced",
            "--loop-order",
            "--loop-sync-dir",
            &path(&handoff.join("loop_order")),
            "--hide-path",
            &path(&handoff),
        ]))
        .unwrap()
        .unwrap();
        let source = load_trace_source(&config).unwrap();
        let error = current_profile_config(&config, &source, &temp.path().join("out"))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("overlaps the loop-sync directory"),
            "{error}"
        );
    }

    #[test]
    fn replay_command_uses_native_controller_and_quotes_paths() {
        let config = TraceProfileConfig {
            runtime: "docker".to_owned(),
            trace: PathBuf::from("trace.jsonl"),
            image: Some("image".to_owned()),
            image_from_trace: false,
            output_dir: PathBuf::from("out"),
            cpu_limit: None,
            cpuset_cpus: Some("0".to_owned()),
            allocated_cpus: None,
            pacing: "recorded".to_owned(),
            timeout_sec: Some(2.5),
            step_range: StepRange::default(),
            checkpoint: CheckpointArgs::default(),
            prepare_command: None,
            verification_command: None,
            strace_mode: "none".to_owned(),
            string_limit: 4096,
            shell: "/bin/bash".to_owned(),
            workdir: "/work dir".to_owned(),
            memory_profile: false,
            agentscry: None,
            memory_sample_interval_sec: 0.1,
            memory_limit_bytes: None,
            memory_swap_total_limit_bytes: None,
            hardware_perf_binary: "perf".to_owned(),
            hardware_perf_events: crate::hardware_perf::PORTABLE_HARDWARE_EVENTS
                .iter()
                .map(|event| (*event).to_owned())
                .collect(),
            hardware_perf_attach_timeout: Duration::from_secs(20),
            hardware_perf_minimum_running_ratio: 0.95,
            scheduler_concurrency: false,
            scheduler_backend: "bcc".to_owned(),
            scheduler_bcc_buffer_pages: None,
            scheduler_perf_binary: "perf".to_owned(),
            scheduler_perf_mmap_pages: None,
            scheduler_cpu_tolerance_fraction: 0.02,
            scheduler_cpu_tolerance_sec: 0.005,
            proc_stat_comparison: false,
            proc_stat_interval_sec: 0.5,
            proc_stat_baseline_sec: 5.0,
            network: None,
            network_policy: NetworkPolicy::default(),
            network_policy_proxy_image: "python:3.12-slim".to_owned(),
            network_policy_external_network: "bridge".to_owned(),
            docker: "docker".to_owned(),
            enroot: "enroot".to_owned(),
            openshell: "openshell".to_owned(),
            openshell_managed: false,
            profile_sets: Vec::new(),
            coordinated_baseline: false,
            attach_timeout: Duration::from_secs(20),
            current_container_exclusive: false,
            loop_order: false,
            loop_sync_dir: None,
            pid_namespace: crate::current_profile::PidNamespaceRequest::Auto,
            hide_paths: Vec::new(),
            pause_on_launch: None,
        };
        let command = replay_command(
            &config,
            "trace file.jsonl",
            REPLAY_MOUNT,
            StepRange::default(),
        );
        assert!(command.starts_with("/tasktrace-controller/tasktrace replay trace"));
        assert!(command.contains("'/tasktrace-input/trace file.jsonl'"));
        assert!(command.contains("'/work dir'"));
        assert!(!command.contains("python"));
    }

    fn write_trace(directory: &Path, environment: Value) -> PathBuf {
        let path = directory.join("trace.jsonl");
        let rows = [
            json!({"record_type": "trace", "schema_version": "tasktrace-cpu-trace.v1",
                   "source_trial": "t", "task_name": "task", "limitations": [],
                   "environment": environment}),
            json!({"record_type": "action", "action_index": 1, "command": "true",
                   "returncode": 0, "exception_info": null}),
        ];
        let body: Vec<String> = rows.iter().map(Value::to_string).collect();
        fs::write(&path, body.join("\n") + "\n").unwrap();
        path
    }

    const DERIVED: &str = "tasktrace-capture-openshell/task:0123abcd";

    fn captured_on_openshell() -> Value {
        json!({
            "command_env": {"HOME": "/sandbox", "USER": "1000"},
            "runtime_image": {"runtime": "openshell", "image": DERIVED,
                              "base_image": "ghcr.io/org/task:1.0", "build": {"added": "later"}},
        })
    }

    #[test]
    fn image_references_compare_in_canonical_form() {
        for (left, right) in [
            ("ubuntu", "ubuntu:latest"),
            ("ubuntu", "docker.io/library/ubuntu:latest"),
            (
                "library/ubuntu:22.04",
                "index.docker.io/library/ubuntu:22.04",
            ),
            ("org/task", "docker.io/org/task:latest"),
            ("localhost:5000/task", "localhost:5000/task:latest"),
            (" task:1 ", "task:1"),
        ] {
            assert_eq!(
                normalize_image_reference(left),
                normalize_image_reference(right),
                "{left} vs {right}"
            );
        }
        let digest = format!("task@sha256:{}", "a".repeat(64));
        assert_eq!(normalize_image_reference(&digest), digest);
        for (left, right) in [
            ("ubuntu:22.04", "ubuntu"),
            ("ghcr.io/library/task", "task"),
            ("localhost:5000/task", "task"),
            ("org/task", "task"),
        ] {
            assert_ne!(
                normalize_image_reference(left),
                normalize_image_reference(right),
                "{left} vs {right}"
            );
        }
    }

    #[test]
    fn source_image_reports_whether_replay_uses_the_capture_image() {
        let directory = tempfile::tempdir().unwrap();
        let trace =
            trace_replay::read_trace(&write_trace(directory.path(), captured_on_openshell()))
                .unwrap();
        for (replay, expected) in [
            (Some(DERIVED), "derived"),
            (Some("ghcr.io/org/task:1.0"), "base"),
            (Some("task:latest"), "different"),
            (None, "unknown"),
        ] {
            let block = source_image(&trace, replay).unwrap();
            assert_eq!(
                block,
                json!({"runtime": "openshell", "image": DERIVED,
                       "base_image": "ghcr.io/org/task:1.0", "replay_image": replay,
                       "matches": expected})
            );
            let warning = source_image_warning(&block);
            match expected {
                "derived" | "unknown" => assert_eq!(warning, None, "{expected}"),
                _ => {
                    let warning = warning.unwrap();
                    assert!(
                        warning.starts_with(&format!(
                            "capture ran on {DERIVED}; replaying on {}",
                            replay.unwrap()
                        )) && warning
                            .ends_with("may differ in installed packages and file ownership")
                            && !warning.contains('\n'),
                        "{warning}"
                    );
                    assert_eq!(warning.contains("base image"), expected == "base");
                }
            }
        }

        for environment in [
            json!({"command_env": {"HOME": "/root"}}),
            json!({"command_env": {"HOME": "/root"}, "runtime_image": null}),
            json!({}),
        ] {
            let trace =
                trace_replay::read_trace(&write_trace(directory.path(), environment.clone()))
                    .unwrap();
            assert_eq!(
                source_image(&trace, Some("task:latest")),
                None,
                "{environment}"
            );
        }
        let empty = trace_replay::read_trace(&write_trace(
            directory.path(),
            json!({"runtime_image": {"runtime": "openshell"}}),
        ))
        .unwrap();
        let block = source_image(&empty, Some("task:latest")).unwrap();
        assert_eq!(block["matches"], "unknown");
        assert_eq!(source_image_warning(&block), None);
    }

    const TASK_IMAGE: &str =
        "org/task@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    fn captured_on_docker(platform: &str) -> Value {
        json!({
            "command_env": {"HOME": "/root"},
            "task_image": {"image": TASK_IMAGE, "platform": platform},
        })
    }

    #[test]
    fn docker_replay_defaults_to_the_trace_task_image() {
        let directory = tempfile::tempdir().unwrap();
        let trace = write_trace(directory.path(), captured_on_docker(&host_platform()));
        let trace = trace.to_str().unwrap();
        let config = parse_arguments(&arguments(&[
            trace,
            "--output-dir",
            "out",
            "--allocated-cpus",
            "1",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(config.image.as_deref(), Some(TASK_IMAGE));
        assert!(config.image_from_trace);

        let config = parse_arguments(&arguments(&[
            trace,
            "--image",
            "task:1",
            "--output-dir",
            "out",
            "--allocated-cpus",
            "1",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(config.image.as_deref(), Some("task:1"));
        assert!(!config.image_from_trace);

        let error = parse_arguments(&arguments(&[
            trace,
            "--runtime",
            "enroot",
            "--output-dir",
            "out",
        ]))
        .err()
        .expect("enroot still requires --image");
        assert!(
            error
                .to_string()
                .contains("the following arguments are required: --image"),
            "{error}"
        );

        let missing = directory.path().join("missing.jsonl");
        let error = parse_arguments(&arguments(&[
            missing.to_str().unwrap(),
            "--output-dir",
            "out",
            "--allocated-cpus",
            "1",
        ]))
        .err()
        .expect("an unreadable trace is reported as such");
        assert_eq!(
            error.to_string(),
            format!("TaskTrace trace does not exist: {}", missing.display())
        );

        let bare = write_trace(directory.path(), json!({"command_env": {"HOME": "/root"}}));
        let error = parse_arguments(&arguments(&[bare.to_str().unwrap(), "--output-dir", "out"]))
            .err()
            .expect("a trace without a task image still requires --image");
        assert!(
            error
                .to_string()
                .contains("unless the trace records environment.task_image.image"),
            "{error}"
        );
    }

    #[test]
    fn task_image_reports_the_replay_image_and_host_platform() {
        let directory = tempfile::tempdir().unwrap();
        let host = host_platform();
        let trace =
            trace_replay::read_trace(&write_trace(directory.path(), captured_on_docker(&host)))
                .unwrap();
        let other_digest = format!("org/task@sha256:{}", "b".repeat(64));
        for (replay, digests, expected) in [
            (Some(TASK_IMAGE), None, "same"),
            // The same image passed by tag: Docker lists the recorded digest for it.
            (
                Some("org/task:20251031"),
                Some(vec![TASK_IMAGE.to_owned()]),
                "same",
            ),
            (Some("org/task:1"), Some(vec![other_digest]), "different"),
            // Docker cannot inspect it, as for an Enroot image file.
            (Some("task.sqsh"), None, "unknown"),
            (None, None, "unknown"),
        ] {
            let block = task_image(&trace, replay, |_| digests).unwrap();
            assert_eq!(
                block,
                json!({"image": TASK_IMAGE, "platform": host, "replay_image": replay,
                       "host_platform": host, "matches": expected})
            );
            let warnings = task_image_warnings(&block);
            if expected == "different" {
                assert_eq!(
                    warnings,
                    [format!("the trace records task image {TASK_IMAGE}; replaying on org/task:1, which may be a different image")]
                );
            } else {
                assert!(warnings.is_empty(), "{warnings:?}");
            }
        }

        let other = if host.ends_with("arm64") {
            "linux/amd64"
        } else {
            "linux/arm64"
        };
        let trace =
            trace_replay::read_trace(&write_trace(directory.path(), captured_on_docker(other)))
                .unwrap();
        let warnings =
            task_image_warnings(&task_image(&trace, Some(TASK_IMAGE), |_| None).unwrap());
        assert_eq!(
            warnings,
            [format!("the trace's task image is {other} and this host is {host}; the replay needs the image's {host} variant")]
        );

        let bare = trace_replay::read_trace(&write_trace(directory.path(), json!({}))).unwrap();
        assert_eq!(task_image(&bare, Some(TASK_IMAGE), |_| None), None);
    }

    #[test]
    fn replay_image_digests_come_from_docker_image_inspect() {
        use std::os::unix::fs::PermissionsExt;
        let directory = tempfile::tempdir().unwrap();
        let docker = directory.path().join("docker");
        let expect_inspect =
            "[ \"$1 $2 $3 $5\" = 'image inspect --format org/task:20251031' ] || exit 2\n";
        for (output, expected) in [
            (
                format!("echo '[\"{TASK_IMAGE}\"]'"),
                Some(vec![TASK_IMAGE.to_owned()]),
            ),
            ("echo null".to_owned(), Some(vec![])),
            ("exit 1".to_owned(), None),
        ] {
            fs::write(&docker, format!("#!/bin/sh\n{expect_inspect}{output}\n")).unwrap();
            fs::set_permissions(&docker, fs::Permissions::from_mode(0o755)).unwrap();
            assert_eq!(
                image_repo_digests(docker.to_str().unwrap(), "org/task:20251031"),
                expected
            );
        }
    }

    #[test]
    fn trace_task_image_is_pulled_only_when_docker_lacks_it() {
        use std::os::unix::fs::PermissionsExt;
        let directory = tempfile::tempdir().unwrap();
        let log = directory.path().join("docker.log");
        let docker = directory.path().join("docker");
        let write_docker = |has_image: bool, pull_ok: bool| {
            fs::write(
                &docker,
                format!(
                    "#!/bin/sh\necho \"$@\" >> '{}'\ncase \"$1\" in image) exit {} ;; pull) exit {} ;; esac\n",
                    log.display(),
                    if has_image { 0 } else { 1 },
                    if pull_ok { 0 } else { 1 },
                ),
            )
            .unwrap();
            fs::set_permissions(&docker, fs::Permissions::from_mode(0o755)).unwrap();
            let _ = fs::remove_file(&log);
        };
        let docker_path = docker.to_str().unwrap();

        write_docker(true, true);
        pull_trace_image(docker_path, TASK_IMAGE, "tasktrace").unwrap();
        assert_eq!(
            fs::read_to_string(&log).unwrap(),
            format!("image inspect {TASK_IMAGE}\n")
        );

        write_docker(false, true);
        pull_trace_image(docker_path, TASK_IMAGE, "tasktrace").unwrap();
        assert_eq!(
            fs::read_to_string(&log).unwrap(),
            format!("image inspect {TASK_IMAGE}\npull {TASK_IMAGE}\n")
        );

        write_docker(false, false);
        let error = pull_trace_image(docker_path, TASK_IMAGE, "tasktrace").unwrap_err();
        assert!(
            error.to_string().contains("pull it or pass --image"),
            "{error}"
        );
    }

    #[test]
    fn a_failed_trace_image_pull_leaves_no_output_to_clear() {
        use std::os::unix::fs::PermissionsExt;
        let directory = tempfile::tempdir().unwrap();
        let docker = directory.path().join("docker");
        fs::write(&docker, "#!/bin/sh\nexit 1\n").unwrap();
        fs::set_permissions(&docker, fs::Permissions::from_mode(0o755)).unwrap();
        let trace = write_trace(directory.path(), captured_on_docker(&host_platform()));
        let output = directory.path().join("out");
        let config = parse_arguments(&arguments(&[
            trace.to_str().unwrap(),
            "--docker",
            docker.to_str().unwrap(),
            "--output-dir",
            output.to_str().unwrap(),
            "--allocated-cpus",
            "1",
        ]))
        .unwrap()
        .unwrap();
        let error = run_trace_profile(&config, "tasktrace").unwrap_err();
        assert!(
            error.to_string().contains("pull it or pass --image"),
            "{error}"
        );
        assert!(!output.exists());
    }

    fn prepared(
        runtime: &str,
        environment: Value,
        image: &str,
    ) -> (tempfile::TempDir, PreparedProfile, Value) {
        let directory = tempfile::tempdir().unwrap();
        let trace = write_trace(directory.path(), environment);
        let output = directory.path().join("out");
        let mut values = vec![
            trace.to_string_lossy().into_owned(),
            "--runtime".to_owned(),
            runtime.to_owned(),
            "--image".to_owned(),
            image.to_owned(),
            "--output-dir".to_owned(),
            output.to_string_lossy().into_owned(),
            "--allocated-cpus".to_owned(),
            "1".to_owned(),
        ];
        if runtime == "openshell" {
            values.extend(["--network-policy".to_owned(), "no-network".to_owned()]);
        }
        let values: Vec<&str> = values.iter().map(String::as_str).collect();
        let config = parse_arguments(&arguments(&values)).unwrap().unwrap();
        let prepared = prepare_profile(&config).unwrap();
        let fields = report_fields(&config, &prepared.source, &prepared.output_dir).unwrap();
        (directory, prepared, fields)
    }

    #[test]
    fn profiles_of_every_runtime_carry_the_source_image() {
        let (_directory, _, fields) = prepared("openshell", captured_on_openshell(), DERIVED);
        assert_eq!(fields["source_image"]["matches"], "derived");
        assert_eq!(fields["source_image"]["replay_image"], DERIVED);

        let (_directory, docker, fields) =
            prepared("docker", captured_on_openshell(), "ghcr.io/org/task:1.0");
        assert!(docker.profile.environment.is_empty());
        assert_eq!(fields["source_image"]["matches"], "base");

        let (_directory, _, fields) = prepared(
            "docker",
            json!({"command_env": {"HOME": "/root"}}),
            "task:latest",
        );
        assert!(fields.get("source_image").is_none());
        assert!(fields.get("task_image").is_none());

        let (_directory, _, fields) =
            prepared("docker", captured_on_docker(&host_platform()), TASK_IMAGE);
        assert_eq!(fields["task_image"]["matches"], "same");
        assert_eq!(fields["image"], TASK_IMAGE);
    }

    #[test]
    fn step_range_replays_earlier_actions_in_the_prepare_command() {
        let root = tempfile::tempdir().unwrap();
        let trace = root.path().join("trace.jsonl");
        let records = [
            json!({"record_type": "trace", "schema_version": "tasktrace-cpu-trace.v1"}),
            json!({"record_type": "action", "action_index": 1, "command": "true", "returncode": 0}),
            json!({"record_type": "action", "action_index": 2, "command": "true", "returncode": 0}),
            json!({"record_type": "action", "action_index": 3, "command": "true", "returncode": 0}),
        ];
        let write = |records: &[Value]| {
            let lines: Vec<String> = records.iter().map(Value::to_string).collect();
            fs::write(&trace, lines.join("\n")).unwrap();
        };
        write(&records);
        let plan = |range: &[&str]| {
            let output = root.path().join(format!("out{}", range.len()));
            let mut values = vec![
                trace.to_str().unwrap(),
                "--image",
                "image",
                "--output-dir",
                output.to_str().unwrap(),
                "--allocated-cpus",
                "1",
                "--prepare-command",
                "echo ready",
            ];
            values.extend(range);
            prepare_profile(&parse_arguments(&arguments(&values))?.unwrap())
        };
        let prepared = plan(&["--from-step", "2", "--through-step", "3"]).unwrap();
        assert!(prepared
            .profile
            .command
            .ends_with("--from-step 2 --through-step 3"));
        let prepare = prepared.profile.prepare_command.unwrap();
        assert!(prepare.starts_with("echo ready && { /tasktrace-controller/tasktrace replay trace"));
        assert!(prepare.contains("--output /tasktrace/prefix/replay_report.json"));
        assert!(prepare.ends_with("--through-step 1; [ $? -le 1 ]; }"));
        assert_eq!(
            prepared.profile.expected_outcome.unwrap()["action_count"],
            2
        );
        let error = plan(&["--from-step", "9"]).err().unwrap();
        assert_eq!(
            error.to_string(),
            "steps 9 through the end contain no source-executed actions"
        );

        let mut not_executed = records.clone();
        not_executed[1]["exception_info"] = json!("action was not executed");
        write(&not_executed);
        let prepared = plan(&["--from-step", "2"]).unwrap();
        assert_eq!(
            prepared.profile.prepare_command.as_deref(),
            Some("echo ready")
        );
    }
}
