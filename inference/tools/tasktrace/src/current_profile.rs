// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Read-only profiling inside the controller's current container.
//!
//! This backend cannot create or enforce an allocation.  It observes the
//! scheduler-created cgroup, validates that allocation and process scope stay
//! stable, and reports task-scoped CPU only when the caller explicitly asserts
//! a fresh exclusive container.

use crate::enroot_runtime::executable_file;
use crate::timebase::monotonic_ns;
use crate::transcript_replay::{get_rusage, timeval_seconds, CpuUsage};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Number, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::error::Error;
use std::ffi::{CString, OsStr, OsString};
use std::fmt;
use std::fs;
use std::io::{self, Read};
use std::mem;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Output, Stdio};
use std::thread;
use std::time::{Duration, Instant};

const PROC_SELF_CGROUP: &str = "/proc/self/cgroup";
const PROC_SELF_MOUNTINFO: &str = "/proc/self/mountinfo";
const PROC_ROOT: &str = "/proc";
/// Hidden native dispatch run as the first process of the PID namespace this backend creates.
pub(crate) const NAMESPACE_INTERNAL_COMMAND: &str = "__current-namespace";
const NAMESPACE_EVIDENCE_FILE: &str = "pid_namespace.json";
/// `flags` bit of /proc/<pid>/stat marking a kernel thread.
const PF_KTHREAD: u64 = 0x0020_0000;
const SCOPE_OBSERVATION_INTERVAL: Duration = Duration::from_millis(10);
const PROCESS_GROUP_CLEANUP_TIMEOUT: Duration = Duration::from_secs(2);
const KUBERNETES_IDENTITY_ENV: &[&str] = &[
    "HOSTNAME",
    "KUBERNETES_SERVICE_HOST",
    "KUBERNETES_SERVICE_PORT",
    "POD_NAME",
    "POD_NAMESPACE",
    "POD_UID",
    "CONTAINER_NAME",
    "NODE_NAME",
];

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CurrentProfileError(String);

impl CurrentProfileError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for CurrentProfileError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for CurrentProfileError {}

impl From<io::Error> for CurrentProfileError {
    fn from(error: io::Error) -> Self {
        Self(error.to_string())
    }
}

impl From<serde_json::Error> for CurrentProfileError {
    fn from(error: serde_json::Error) -> Self {
        Self(error.to_string())
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub(crate) struct CgroupV2Location {
    pub(crate) mount_point: PathBuf,
    pub(crate) mount_root: String,
    pub(crate) membership_path: String,
    pub(crate) path: PathBuf,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct AllocationState {
    pub(crate) cpu_max: Option<String>,
    pub(crate) cpu_max_hierarchy: Vec<Value>,
    pub(crate) quota_cores: Option<f64>,
    pub(crate) cpuset: Option<String>,
    pub(crate) cpuset_ids: Vec<u32>,
    pub(crate) affinity_ids: Vec<u32>,
}

#[derive(Clone, Debug)]
pub(crate) struct CurrentProfileConfig {
    pub(crate) command: String,
    pub(crate) prepare_command: Option<String>,
    pub(crate) output_dir: PathBuf,
    pub(crate) workdir: PathBuf,
    pub(crate) shell: String,
    pub(crate) environment: Vec<String>,
    pub(crate) unset_environment: Vec<String>,
    pub(crate) strace_mode: String,
    pub(crate) string_limit: u64,
    pub(crate) allocated_cpus: Option<f64>,
    pub(crate) exclusive: bool,
    /// Make the measured command a child subreaper so helpers its actions orphan stay in its process
    /// tree. Trace replays only: ATIF replays keep long-lived session children.
    pub(crate) adopt_orphans: bool,
    /// Where the measured command gets a private process list.
    pub(crate) pid_namespace: PidNamespaceRequest,
    /// Directories covered by an empty read-only tmpfs in the created namespace.
    pub(crate) hide_paths: Vec<PathBuf>,
}

/// Where the measured command gets a private process list (PID namespace).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PidNamespaceRequest {
    /// The container's own list when it has one, a created namespace when it shares the node's.
    Auto,
    /// Always run the measured command as the first process of a created PID and mount namespace.
    New,
    /// Use the container's own list; refuse a container that shares the node's.
    Container,
}

impl PidNamespaceRequest {
    const ALL: [Self; 3] = [Self::Auto, Self::New, Self::Container];

    pub(crate) fn parse(value: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|request| request.as_str() == value)
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::New => "new",
            Self::Container => "container",
        }
    }

    pub(crate) fn choices() -> String {
        Self::ALL.map(Self::as_str).join(", ")
    }
}

/// Whether the measured command runs as PID 1 of a namespace created for it.
fn resolve_pid_namespace(
    request: PidNamespaceRequest,
    shares_node_process_list: bool,
) -> Result<bool, CurrentProfileError> {
    match (request, shares_node_process_list) {
        (PidNamespaceRequest::New, _) | (PidNamespaceRequest::Auto, true) => Ok(true),
        (PidNamespaceRequest::Auto | PidNamespaceRequest::Container, false) => Ok(false),
        (PidNamespaceRequest::Container, true) => Err(CurrentProfileError::new(
            "--pid-namespace container: this container shares the node's process list (kernel \
             threads are visible), so the replay would see and could signal every process on the \
             node; `profile trace` takes --pid-namespace auto or new, and `profile atif` needs a \
             container with a process list of its own (such as a Kubernetes pod)",
        )),
    }
}

/// Field `index` of /proc/<pid>/stat after "pid (comm) ": 0 state, 1 parent PID, 6 flags.
fn stat_field<T: std::str::FromStr>(stat_path: &Path, index: usize) -> Option<T> {
    let stat = fs::read_to_string(stat_path).ok()?;
    stat.rsplit_once(')')?
        .1
        .split_whitespace()
        .nth(index)?
        .parse()
        .ok()
}

/// Whether this procfs shows the node's process list (its kernel threads are visible).
fn node_process_list_visible(proc_root: &Path) -> bool {
    stat_field::<u64>(&proc_root.join("2/stat"), 6).is_some_and(|flags| flags & PF_KTHREAD != 0)
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct SanitizedTaskEnvironment {
    pub(crate) assignments: Vec<String>,
    pub(crate) unset_names: Vec<String>,
}

fn normalized_environment_path(value: &str, cwd: &Path) -> PathBuf {
    let path = if value.is_empty() {
        Path::new(".")
    } else {
        Path::new(value)
    };
    let path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    };
    fs::canonicalize(&path).unwrap_or(path)
}

fn path_is_within(path: &Path, root: &Path) -> bool {
    path == root || path.starts_with(root)
}

fn sanitized_controller_environment_from(
    values: &BTreeMap<String, String>,
    controller_executable: &Path,
    controller_source: Option<&Path>,
    invocation_cwd: &Path,
) -> Result<SanitizedTaskEnvironment, CurrentProfileError> {
    let executable = fs::canonicalize(controller_executable)
        .unwrap_or_else(|_| controller_executable.to_path_buf());
    let source =
        controller_source.map(|path| fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()));
    let controller_virtualenv = values.get("VIRTUAL_ENV").and_then(|value| {
        let candidate = normalized_environment_path(value, invocation_cwd);
        path_is_within(&executable, &candidate).then_some(candidate)
    });
    let mut assignments = Vec::new();
    let mut unset = BTreeSet::new();

    if let (Some(path), Some(virtualenv)) = (values.get("PATH"), &controller_virtualenv) {
        let mut kept = Vec::new();
        let mut changed = false;
        for entry in path.split(':') {
            let resolved = normalized_environment_path(entry, invocation_cwd);
            if path_is_within(&resolved, virtualenv) {
                changed = true;
            } else {
                kept.push(entry);
            }
        }
        if changed {
            if kept.is_empty() {
                return Err(CurrentProfileError::new(
                    "current-container profiling cannot derive a task PATH after removing the controller virtualenv",
                ));
            }
            assignments.push(format!("PATH={}", kept.join(":")));
        }
    }

    if let Some(pythonpath) = values.get("PYTHONPATH") {
        let mut kept = Vec::new();
        let mut changed = false;
        for entry in pythonpath.split(':') {
            let resolved = normalized_environment_path(entry, invocation_cwd);
            let from_source = source
                .as_ref()
                .is_some_and(|root| path_is_within(&resolved, root));
            let from_virtualenv = controller_virtualenv
                .as_ref()
                .is_some_and(|root| path_is_within(&resolved, root));
            if from_source || from_virtualenv {
                changed = true;
            } else {
                kept.push(entry);
            }
        }
        if changed {
            unset.insert("PYTHONPATH".to_owned());
            if !kept.is_empty() {
                assignments.push(format!("PYTHONPATH={}", kept.join(":")));
            }
        }
    }
    if values.contains_key("UV_RUN_RECURSION_DEPTH") {
        unset.insert("UV_RUN_RECURSION_DEPTH".to_owned());
    }
    if controller_virtualenv.is_some() {
        unset.insert("VIRTUAL_ENV".to_owned());
        if values.contains_key("VIRTUAL_ENV_PROMPT") {
            unset.insert("VIRTUAL_ENV_PROMPT".to_owned());
        }
    }
    Ok(SanitizedTaskEnvironment {
        assignments,
        unset_names: unset.into_iter().collect(),
    })
}

pub(crate) fn sanitized_controller_environment(
    controller_executable: &Path,
    controller_source: Option<&Path>,
    invocation_cwd: &Path,
) -> Result<SanitizedTaskEnvironment, CurrentProfileError> {
    // Only inspect variables that can carry controller state.  `env::vars()`
    // panics when *any unrelated* variable contains non-UTF-8 bytes, which is
    // both unnecessary and an avoidable availability failure for this
    // fail-closed isolation check.  A non-UTF-8 value in one of the variables
    // we must reason about is still rejected explicitly.
    let mut values = BTreeMap::new();
    for name in [
        "PATH",
        "PYTHONPATH",
        "VIRTUAL_ENV",
        "VIRTUAL_ENV_PROMPT",
        "UV_RUN_RECURSION_DEPTH",
    ] {
        if let Some(value) = env::var_os(name) {
            let value = value.into_string().map_err(|_| {
                CurrentProfileError::new(format!(
                    "current-container profiling cannot safely inspect non-UTF-8 {name}"
                ))
            })?;
            values.insert(name.to_owned(), value);
        }
    }
    sanitized_controller_environment_from(
        &values,
        controller_executable,
        controller_source,
        invocation_cwd,
    )
}

pub(crate) fn discover_controller_source(executable: &Path) -> Option<PathBuf> {
    let executable = fs::canonicalize(executable).ok()?;
    executable.ancestors().find_map(|ancestor| {
        (ancestor.join("Cargo.toml").is_file() && ancestor.join("src/main.rs").is_file())
            .then(|| ancestor.to_path_buf())
    })
}

fn decode_mountinfo_path(mut value: String) -> String {
    for (escaped, decoded) in [
        ("\\040", " "),
        ("\\011", "\t"),
        ("\\012", "\n"),
        ("\\134", "\\"),
    ] {
        value = value.replace(escaped, decoded);
    }
    value
}

fn unified_membership(path: &Path) -> Result<String, CurrentProfileError> {
    let text = fs::read_to_string(path).map_err(|error| {
        CurrentProfileError::new(format!(
            "unable to read cgroup membership from {}: {error}",
            path.display()
        ))
    })?;
    for line in text.lines() {
        if let Some(membership) = line.strip_prefix("0::") {
            return Ok(if membership.starts_with('/') {
                membership.to_owned()
            } else {
                format!("/{membership}")
            });
        }
    }
    Err(CurrentProfileError::new(format!(
        "cgroup v2 membership not found in {}",
        path.display()
    )))
}

fn cgroup2_mounts(path: &Path) -> Result<Vec<(String, PathBuf)>, CurrentProfileError> {
    let text = fs::read_to_string(path).map_err(|error| {
        CurrentProfileError::new(format!(
            "unable to read mount information from {}: {error}",
            path.display()
        ))
    })?;
    let mut mounts = Vec::new();
    for line in text.lines() {
        let Some((before, after)) = line.split_once(" - ") else {
            continue;
        };
        let before = before.split_whitespace().collect::<Vec<_>>();
        let after = after.split_whitespace().collect::<Vec<_>>();
        if after.first() != Some(&"cgroup2") || before.len() < 5 {
            continue;
        }
        mounts.push((
            decode_mountinfo_path(before[3].to_owned()),
            PathBuf::from(decode_mountinfo_path(before[4].to_owned())),
        ));
    }
    if mounts.is_empty() {
        return Err(CurrentProfileError::new(format!(
            "cgroup v2 mount not found in {}",
            path.display()
        )));
    }
    Ok(mounts)
}

fn safe_relative(value: &str) -> Option<PathBuf> {
    let path = Path::new(value.trim_start_matches('/'));
    if path
        .components()
        .any(|component| !matches!(component, std::path::Component::Normal(_)))
        && !path.as_os_str().is_empty()
    {
        return None;
    }
    Some(path.to_path_buf())
}

fn mount_candidates(mount_root: &str, mount_point: &Path, membership: &str) -> Vec<PathBuf> {
    let mut relative = Vec::new();
    let root = Path::new(mount_root);
    let member = Path::new(membership);
    if let Ok(value) = member.strip_prefix(root) {
        if let Some(value) = safe_relative(&value.to_string_lossy()) {
            relative.push(value);
        }
    }
    if let Some(value) = safe_relative(membership) {
        if !relative.contains(&value) {
            relative.push(value);
        }
    }
    relative
        .into_iter()
        .map(|value| mount_point.join(value))
        .collect()
}

pub(crate) fn resolve_current_cgroup_from(
    proc_self_cgroup: &Path,
    proc_self_mountinfo: &Path,
) -> Result<CgroupV2Location, CurrentProfileError> {
    let membership = unified_membership(proc_self_cgroup)?;
    let mut attempted = Vec::new();
    for (mount_root, mount_point) in cgroup2_mounts(proc_self_mountinfo)? {
        for candidate in mount_candidates(&mount_root, &mount_point, &membership) {
            attempted.push(candidate.clone());
            if candidate.join("cpu.stat").is_file() && candidate.join("cgroup.procs").is_file() {
                return Ok(CgroupV2Location {
                    mount_point,
                    mount_root,
                    membership_path: membership,
                    path: candidate,
                });
            }
        }
    }
    Err(CurrentProfileError::new(format!(
        "current-container profiling requires readable cgroup v2 cpu.stat and cgroup.procs; checked: {}",
        attempted
            .iter()
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    )))
}

pub(crate) fn resolve_current_cgroup() -> Result<CgroupV2Location, CurrentProfileError> {
    resolve_current_cgroup_from(Path::new(PROC_SELF_CGROUP), Path::new(PROC_SELF_MOUNTINFO))
}

/// Where a run's process scope and CPU accounting come from.
#[derive(Clone, Debug, Eq, PartialEq)]
enum Scope {
    /// The container's cgroup v2: membership polling and its `cpu.stat`.
    Cgroup(CgroupV2Location),
    /// A cgroup-v1 node: this container's own procfs.
    ContainerProcfs {
        proc_root: PathBuf,
        cgroup_membership: Vec<String>,
    },
    /// The PID namespace created for the measured command, listed through its first process.
    Namespace {
        reason: &'static str,
        cgroup_membership: Vec<String>,
    },
}

const CGROUP_V1_REASON: &str =
    "this container has no cgroup-v2 membership (a cgroup-v1 node), so no task-scoped CPU accounting exists";
const CREATED_NAMESPACE_REASON: &str =
    "the replay runs in a PID namespace created inside this container, whose cgroup also counts processes outside that namespace";
/// The `cpu_accounting` of a run without task-scoped cgroup accounting.
const REAPED_PROCESSES: &str = "reaped-processes";

impl Scope {
    fn location(&self) -> Option<&CgroupV2Location> {
        match self {
            Self::Cgroup(location) => Some(location),
            Self::ContainerProcfs { .. } | Self::Namespace { .. } => None,
        }
    }

    fn cpu_accounting(&self) -> &'static str {
        if self.location().is_some() {
            "cgroup-v2"
        } else {
            REAPED_PROCESSES
        }
    }

    fn unavailable_reason(&self) -> Option<&'static str> {
        match self {
            Self::Cgroup(_) => None,
            Self::ContainerProcfs { .. } => Some(CGROUP_V1_REASON),
            Self::Namespace { reason, .. } => Some(reason),
        }
    }

    fn cgroup_membership(&self) -> Option<&[String]> {
        match self {
            Self::Cgroup(_) => None,
            Self::ContainerProcfs {
                cgroup_membership, ..
            }
            | Self::Namespace {
                cgroup_membership, ..
            } => Some(cgroup_membership),
        }
    }

    /// How process scope is observed during the measured window.
    fn method(&self) -> &'static str {
        match self {
            Self::Cgroup(_) => "in-window-cgroup-membership-polling+kernel-read-only-cgroup-v2",
            Self::ContainerProcfs { .. } => "in-window-container-procfs-polling",
            Self::Namespace { .. } => "in-window-created-pid-namespace-procfs-polling",
        }
    }

    /// Process IDs in scope at a run's endpoints; none for a created namespace.
    fn endpoint_pids(&self) -> Result<Vec<u32>, CurrentProfileError> {
        match self {
            Self::Cgroup(location) => cgroup_pids(&location.path),
            Self::ContainerProcfs { proc_root, .. } => procfs_pids(proc_root),
            Self::Namespace { .. } => Ok(Vec::new()),
        }
    }
}

/// The scope of a run: cgroup v2, this container's procfs, or the created namespace.
fn resolve_scope(
    proc_self_cgroup: &Path,
    proc_self_mountinfo: &Path,
    proc_root: &Path,
    create_namespace: bool,
) -> Result<Scope, CurrentProfileError> {
    let text = fs::read_to_string(proc_self_cgroup).map_err(|error| {
        CurrentProfileError::new(format!(
            "unable to read cgroup membership from {}: {error}",
            proc_self_cgroup.display()
        ))
    })?;
    let cgroup_membership = text.lines().map(ToOwned::to_owned).collect::<Vec<_>>();
    let cgroup_v2 = text.lines().any(|line| line.starts_with("0::"));
    if create_namespace {
        let reason = if cgroup_v2 {
            CREATED_NAMESPACE_REASON
        } else {
            CGROUP_V1_REASON
        };
        return Ok(Scope::Namespace {
            reason,
            cgroup_membership,
        });
    }
    if !cgroup_v2 {
        return Ok(Scope::ContainerProcfs {
            proc_root: proc_root.to_path_buf(),
            cgroup_membership,
        });
    }
    resolve_current_cgroup_from(proc_self_cgroup, proc_self_mountinfo).map(Scope::Cgroup)
}

/// What a current-container profile is judged on: average CPU or wall time.
pub(crate) struct ValidityGate {
    /// The `measurement_validity` field that must be true.
    pub(crate) field: &'static str,
    pub(crate) profiler_id: &'static str,
    pub(crate) invalid_reason: &'static str,
}

/// The gate of a current-container report, by the CPU accounting its `measurement_validity` records.
pub(crate) fn validity_gate(measurement_validity: Option<&Value>) -> ValidityGate {
    let accounting = measurement_validity
        .and_then(|validity| validity.get("cpu_accounting"))
        .and_then(Value::as_str);
    if accounting == Some(REAPED_PROCESSES) {
        ValidityGate {
            field: "valid_for_wall_time_reporting",
            profiler_id: "current-container-scope",
            invalid_reason: "current-container measurement is not valid for wall-time reporting",
        }
    } else {
        ValidityGate {
            field: "valid_for_average_cpu_reporting",
            profiler_id: "current-container-cgroup-cpu",
            invalid_reason: "current-container measurement is not valid for average CPU reporting",
        }
    }
}

/// Marks a current-container report cancelled, so neither validity gate holds.
pub(crate) fn mark_cancelled(report: &mut Value) {
    if let Some(validity) = report
        .get_mut("measurement_validity")
        .and_then(Value::as_object_mut)
    {
        for field in [
            "valid_for_average_cpu_reporting",
            "valid_for_wall_time_reporting",
        ] {
            validity.insert(field.to_owned(), Value::Bool(false));
        }
        validity.insert("cancelled".to_owned(), Value::Bool(true));
    }
    if let Some(report) = report.as_object_mut() {
        let cancellation = report
            .entry("cancellation".to_owned())
            .or_insert_with(|| json!({}));
        if let Some(cancellation) = cancellation.as_object_mut() {
            cancellation.insert("requested".to_owned(), Value::Bool(true));
        }
    }
}

pub(crate) fn read_cpu_stat(
    path: &Path,
) -> Result<(String, BTreeMap<String, u64>), CurrentProfileError> {
    let raw = fs::read_to_string(path).map_err(|error| {
        CurrentProfileError::new(format!(
            "unable to read cgroup CPU statistics from {}: {error}",
            path.display()
        ))
    })?;
    let mut stats = BTreeMap::new();
    for line in raw.lines() {
        let fields = line.split_whitespace().collect::<Vec<_>>();
        if fields.len() != 2 {
            continue;
        }
        let value = fields[1].parse::<u64>().map_err(|_| {
            CurrentProfileError::new(format!(
                "invalid cgroup CPU statistic in {}: {line:?}",
                path.display()
            ))
        })?;
        stats.insert(fields[0].to_owned(), value);
    }
    if !stats.contains_key("usage_usec") {
        return Err(CurrentProfileError::new(format!(
            "cgroup CPU statistics have no usage_usec counter: {}",
            path.display()
        )));
    }
    Ok((raw, stats))
}

/// A `cpu.stat` read, timed at its midpoint.
struct CpuStatSnapshot {
    raw: String,
    stats: BTreeMap<String, u64>,
    at_ns: u64,
    read_duration_ns: u64,
}

fn read_timed_cpu_stat_with(
    path: &Path,
    mut clock: impl FnMut() -> u64,
) -> Result<CpuStatSnapshot, CurrentProfileError> {
    let started = clock();
    let (raw, stats) = read_cpu_stat(path)?;
    let finished = clock();
    let duration = finished.checked_sub(started).ok_or_else(|| {
        CurrentProfileError::new(
            "monotonic clock moved backward while reading cgroup CPU statistics",
        )
    })?;
    Ok(CpuStatSnapshot {
        raw,
        stats,
        at_ns: started + duration / 2,
        read_duration_ns: duration,
    })
}

/// A measured-window endpoint: a timed `cpu.stat` read with cgroup v2, else the monotonic clock.
fn window_endpoint(scope: &Scope) -> Result<(Option<CpuStatSnapshot>, u64), CurrentProfileError> {
    let snapshot = scope
        .location()
        .map(|location| read_timed_cpu_stat_with(&location.path.join("cpu.stat"), monotonic_ns))
        .transpose()?;
    let at_ns = snapshot
        .as_ref()
        .map_or_else(monotonic_ns, |snapshot| snapshot.at_ns);
    Ok((snapshot, at_ns))
}

pub(crate) fn parse_cpu_max(value: Option<&str>) -> Result<Option<f64>, CurrentProfileError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let fields = value.split_whitespace().collect::<Vec<_>>();
    if fields.len() != 2 {
        return Err(CurrentProfileError::new(format!(
            "invalid cgroup cpu.max value: {value:?}"
        )));
    }
    let period = fields[1].parse::<u64>().map_err(|_| {
        CurrentProfileError::new(format!("invalid cgroup cpu.max period: {value:?}"))
    })?;
    if period == 0 {
        return Err(CurrentProfileError::new(format!(
            "invalid cgroup cpu.max period: {value:?}"
        )));
    }
    if fields[0] == "max" {
        return Ok(None);
    }
    let quota = fields[0].parse::<u64>().map_err(|_| {
        CurrentProfileError::new(format!("invalid cgroup cpu.max quota: {value:?}"))
    })?;
    if quota == 0 {
        return Err(CurrentProfileError::new(format!(
            "invalid cgroup cpu.max quota: {value:?}"
        )));
    }
    Ok(Some(quota as f64 / period as f64))
}

fn read_optional(path: &Path) -> Result<Option<String>, CurrentProfileError> {
    match fs::read_to_string(path) {
        Ok(value) => Ok((!value.trim().is_empty()).then(|| value.trim().to_owned())),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(CurrentProfileError::new(format!(
            "unable to read cgroup allocation metadata from {}: {error}",
            path.display()
        ))),
    }
}

fn ancestor_paths(location: &CgroupV2Location) -> Result<Vec<PathBuf>, CurrentProfileError> {
    if !location.path.starts_with(&location.mount_point) {
        return Err(CurrentProfileError::new(
            "resolved current cgroup lies outside its cgroup-v2 mount",
        ));
    }
    let mut paths = Vec::new();
    let mut current = location.path.clone();
    loop {
        paths.push(current.clone());
        if current == location.mount_point {
            break;
        }
        current = current
            .parent()
            .ok_or_else(|| {
                CurrentProfileError::new("cgroup ancestor chain ended before its mount root")
            })?
            .to_path_buf();
    }
    Ok(paths)
}

fn read_inherited(
    location: &CgroupV2Location,
    filename: &str,
) -> Result<Option<String>, CurrentProfileError> {
    for path in ancestor_paths(location)? {
        if let Some(value) = read_optional(&path.join(filename))? {
            return Ok(Some(value));
        }
    }
    Ok(None)
}

fn parse_cpuset(value: &str) -> Result<Vec<u32>, CurrentProfileError> {
    let mut ids = BTreeSet::new();
    for segment in value.split(',') {
        let segment = segment.trim();
        if segment.is_empty() {
            return Err(CurrentProfileError::new(format!(
                "invalid cgroup cpuset value: {value:?}"
            )));
        }
        if let Some((start, end)) = segment.split_once('-') {
            let start = start.parse::<u32>().map_err(|_| {
                CurrentProfileError::new(format!("invalid cgroup cpuset value: {value:?}"))
            })?;
            let end = end.parse::<u32>().map_err(|_| {
                CurrentProfileError::new(format!("invalid cgroup cpuset value: {value:?}"))
            })?;
            if end < start {
                return Err(CurrentProfileError::new(format!(
                    "invalid cgroup cpuset value: {value:?}"
                )));
            }
            ids.extend(start..=end);
        } else {
            ids.insert(segment.parse::<u32>().map_err(|_| {
                CurrentProfileError::new(format!("invalid cgroup cpuset value: {value:?}"))
            })?);
        }
    }
    Ok(ids.into_iter().collect())
}

/// User and system CPU of every descendant this process has reaped.
fn reaped_children_cpu() -> Result<CpuUsage, CurrentProfileError> {
    let usage = get_rusage(libc::RUSAGE_CHILDREN).map_err(|error| {
        CurrentProfileError::new(format!("unable to read reaped-process CPU use: {error}"))
    })?;
    Ok(CpuUsage {
        user_sec: timeval_seconds(usage.ru_utime),
        system_sec: timeval_seconds(usage.ru_stime),
    })
}

fn process_affinity() -> Result<Vec<u32>, CurrentProfileError> {
    let mut set = unsafe { mem::zeroed::<libc::cpu_set_t>() };
    let result = unsafe {
        libc::sched_getaffinity(
            0,
            mem::size_of::<libc::cpu_set_t>(),
            &mut set as *mut libc::cpu_set_t,
        )
    };
    if result != 0 {
        return Err(CurrentProfileError::new(format!(
            "unable to read current process CPU affinity: {}",
            io::Error::last_os_error()
        )));
    }
    let ids = crate::run_host::cpu_set_ids(&set);
    if ids.is_empty() {
        return Err(CurrentProfileError::new(
            "current process CPU affinity is empty",
        ));
    }
    Ok(ids)
}

fn read_allocation_state_with_affinity(
    location: &CgroupV2Location,
    affinity_ids: Vec<u32>,
) -> Result<AllocationState, CurrentProfileError> {
    if affinity_ids.is_empty() {
        return Err(CurrentProfileError::new(
            "current process CPU affinity is empty",
        ));
    }
    let mut hierarchy = Vec::new();
    let mut finite_quotas = Vec::new();
    for path in ancestor_paths(location)? {
        if let Some(raw) = read_optional(&path.join("cpu.max"))? {
            let quota = parse_cpu_max(Some(&raw))?;
            if let Some(quota) = quota {
                finite_quotas.push(quota);
            }
            hierarchy.push(json!({
                "path": path.join("cpu.max"),
                "value": raw,
                "quota_cores": quota,
            }));
        }
    }
    let cpu_max = hierarchy
        .first()
        .and_then(|row| row.get("value"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let cpuset = read_inherited(location, "cpuset.cpus.effective")?;
    let cpuset_ids = cpuset
        .as_deref()
        .map(parse_cpuset)
        .transpose()?
        .unwrap_or_default();
    Ok(AllocationState {
        cpu_max,
        cpu_max_hierarchy: hierarchy,
        quota_cores: finite_quotas.into_iter().reduce(f64::min),
        cpuset,
        cpuset_ids,
        affinity_ids,
    })
}

pub(crate) fn read_allocation_state(
    location: &CgroupV2Location,
) -> Result<AllocationState, CurrentProfileError> {
    read_allocation_state_with_affinity(location, process_affinity()?)
}

/// Without a cgroup-v2 scope the observable allocation is the process CPU affinity alone.
fn read_run_allocation(scope: &Scope) -> Result<AllocationState, CurrentProfileError> {
    match scope.location() {
        Some(location) => read_allocation_state(location),
        None => Ok(AllocationState {
            cpu_max: None,
            cpu_max_hierarchy: Vec::new(),
            quota_cores: None,
            cpuset: None,
            cpuset_ids: Vec::new(),
            affinity_ids: process_affinity()?,
        }),
    }
}

fn capacity(
    allocation: &AllocationState,
    override_capacity: Option<f64>,
) -> (Option<f64>, Option<String>, Vec<u32>) {
    let cpuset = allocation
        .cpuset_ids
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    let affinity = allocation
        .affinity_ids
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    let (effective, cpu_source) = if !cpuset.is_empty() && !affinity.is_empty() {
        (
            cpuset.intersection(&affinity).copied().collect::<Vec<_>>(),
            Some("cpuset+affinity"),
        )
    } else if !cpuset.is_empty() {
        (cpuset.into_iter().collect(), Some("cpuset"))
    } else if !affinity.is_empty() {
        (affinity.into_iter().collect(), Some("affinity"))
    } else {
        (Vec::new(), None)
    };
    if let Some(value) = override_capacity {
        return (Some(value), Some("user-supplied".to_owned()), effective);
    }
    let effective_count = (!effective.is_empty()).then_some(effective.len() as f64);
    match (allocation.quota_cores, effective_count) {
        (Some(quota), Some(count)) => (
            Some(quota.min(count)),
            Some(format!(
                "cgroup-v2-cpu.max+{}",
                cpu_source.expect("effective IDs have source")
            )),
            effective,
        ),
        (Some(quota), None) => (Some(quota), Some("cgroup-v2-cpu.max".to_owned()), effective),
        (None, Some(count)) => (Some(count), cpu_source.map(ToOwned::to_owned), effective),
        (None, None) => (None, None, effective),
    }
}

fn read_cgroup_pids(path: &Path, scope: &str) -> Result<BTreeSet<u32>, CurrentProfileError> {
    let text = fs::read_to_string(path).map_err(|error| {
        CurrentProfileError::new(format!(
            "unable to inspect processes in {scope} from {}: {error}",
            path.display()
        ))
    })?;
    let mut pids = BTreeSet::new();
    for value in text.split_whitespace() {
        let pid = value.parse::<u32>().map_err(|_| {
            CurrentProfileError::new(format!(
                "invalid process ID in {}: {value:?}",
                path.display()
            ))
        })?;
        if pid == 0 {
            return Err(CurrentProfileError::new(format!(
                "invalid process ID in {}: {value:?}",
                path.display()
            )));
        }
        pids.insert(pid);
    }
    Ok(pids)
}

fn visit_descendant_cgroups(
    directory: &Path,
    root: &Path,
    pids: &mut BTreeSet<u32>,
) -> Result<(), CurrentProfileError> {
    let entries = fs::read_dir(directory).map_err(|error| {
        CurrentProfileError::new(format!(
            "unable to enumerate descendant cgroups under {}: {error}",
            root.display()
        ))
    })?;
    for entry in entries {
        let entry = entry.map_err(|error| {
            CurrentProfileError::new(format!(
                "unable to enumerate descendant cgroups under {}: {error}",
                root.display()
            ))
        })?;
        let kind = entry.file_type().map_err(|error| {
            CurrentProfileError::new(format!(
                "unable to enumerate descendant cgroups under {}: {error}",
                root.display()
            ))
        })?;
        if !kind.is_dir() || kind.is_symlink() {
            continue;
        }
        let child = entry.path();
        let process_file = child.join("cgroup.procs");
        if process_file.is_file() {
            pids.extend(read_cgroup_pids(&process_file, "descendant cgroup")?);
        }
        visit_descendant_cgroups(&child, root, pids)?;
    }
    Ok(())
}

fn cgroup_pids(path: &Path) -> Result<Vec<u32>, CurrentProfileError> {
    let mut pids = read_cgroup_pids(&path.join("cgroup.procs"), "current cgroup")?;
    visit_descendant_cgroups(path, path, &mut pids)?;
    Ok(pids.into_iter().collect())
}

fn cgroup_filesystem_read_only(path: &Path) -> Result<bool, CurrentProfileError> {
    let path = CString::new(path.as_os_str().as_bytes()).map_err(|_| {
        CurrentProfileError::new(format!(
            "cgroup-v2 mount path contains a NUL byte: {}",
            path.display()
        ))
    })?;
    let mut state = unsafe { mem::zeroed::<libc::statvfs>() };
    if unsafe { libc::statvfs(path.as_ptr(), &mut state) } != 0 {
        return Err(CurrentProfileError::new(format!(
            "unable to inspect cgroup-v2 mount flags: {}",
            io::Error::last_os_error()
        )));
    }
    Ok(state.f_flag & libc::ST_RDONLY != 0)
}

fn visible_cgroup_filesystems_read_only(
    proc_self_mountinfo: &Path,
) -> Result<bool, CurrentProfileError> {
    for (_, mount_point) in cgroup2_mounts(proc_self_mountinfo)? {
        if !cgroup_filesystem_read_only(&mount_point)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn parent_pid_in(proc_root: &Path, pid: u32) -> Option<u32> {
    stat_field(&proc_root.join(pid.to_string()).join("stat"), 1)
}

fn parent_pid(pid: u32) -> Option<u32> {
    parent_pid_in(Path::new(PROC_ROOT), pid)
}

/// Process IDs listed by a procfs.
fn procfs_pids(proc_root: &Path) -> Result<Vec<u32>, CurrentProfileError> {
    let entries = fs::read_dir(proc_root).map_err(|error| {
        CurrentProfileError::new(format!(
            "unable to list processes in {}: {error}",
            proc_root.display()
        ))
    })?;
    let mut pids = BTreeSet::new();
    for entry in entries {
        let entry = entry.map_err(|error| {
            CurrentProfileError::new(format!(
                "unable to list processes in {}: {error}",
                proc_root.display()
            ))
        })?;
        if let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse::<u32>().ok())
        {
            pids.insert(pid);
        }
    }
    Ok(pids.into_iter().collect())
}

/// The first child of `pid`: the namespace's first process when `pid` is the `unshare` that made it.
fn first_child(pid: u32) -> Option<u32> {
    if let Ok(children) = fs::read_to_string(format!("/proc/{pid}/task/{pid}/children")) {
        return children.split_whitespace().next()?.parse().ok();
    }
    procfs_pids(Path::new(PROC_ROOT))
        .ok()?
        .into_iter()
        .find(|candidate| parent_pid(*candidate) == Some(pid))
}

fn ancestor_pids(pid: u32) -> BTreeSet<u32> {
    let mut ancestors = BTreeSet::new();
    let mut current = pid;
    while current > 0 && ancestors.insert(current) {
        let Some(parent) = parent_pid(current) else {
            break;
        };
        current = parent;
    }
    ancestors
}

fn process_details(pids: &[u32]) -> Vec<Value> {
    pids.iter()
        .map(|pid| json!({"pid": pid, "name": process_name(Path::new(PROC_ROOT), *pid)}))
        .collect()
}

fn unrelated_processes(pids: &[u32]) -> Vec<u32> {
    let ancestors = ancestor_pids(std::process::id());
    pids.iter()
        .copied()
        .filter(|pid| !ancestors.contains(pid))
        .collect()
}

/// How a process sampled from the container cgroup relates to the measured command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ancestry {
    Descendant,
    Unrelated,
    /// Exited before its parent chain could be read.
    Vanished,
}

fn process_exists(proc_root: &Path, pid: u32) -> bool {
    proc_root.join(pid.to_string()).exists()
}

/// How long an unreadable PID namespace gets to show that its first process is exiting.
const NAMESPACE_EXIT_GRACE: Duration = Duration::from_millis(50);

/// Whether `pid` is still running: listed in /proc and neither a zombie nor dead.
fn process_running(pid: u32) -> bool {
    stat_field::<String>(Path::new(&format!("/proc/{pid}/stat")), 0)
        .is_some_and(|state| !matches!(state.as_str(), "Z" | "X" | "x"))
}

/// Walks of a chain broken by an exiting ancestor before the process is left unattributed.
const ANCESTRY_WALK_ATTEMPTS: usize = 3;

/// Relate `pid` to the measured command `root` by its parent chain in `proc_root`.
fn classify_ancestry(proc_root: &Path, pid: u32, root: Option<u32>) -> (Ancestry, Vec<u32>) {
    classify_ancestry_with(
        pid,
        root,
        |candidate| parent_pid_in(proc_root, candidate),
        |candidate| process_exists(proc_root, candidate),
    )
}

/// `classify_ancestry` over injectable /proc lookups. Only a chain that ends at pid 0 (or loops)
/// proves a process is outside `root`; one broken by an exiting ancestor is walked again.
fn classify_ancestry_with(
    pid: u32,
    root: Option<u32>,
    parent_of: impl Fn(u32) -> Option<u32>,
    exists: impl Fn(u32) -> bool,
) -> (Ancestry, Vec<u32>) {
    for _ in 0..ANCESTRY_WALK_ATTEMPTS {
        let mut chain = Vec::new();
        let mut current = pid;
        let mut visited = BTreeSet::new();
        let mut broken = false;
        while current > 0 && visited.insert(current) {
            if Some(current) == root {
                return (Ancestry::Descendant, chain);
            }
            chain.push(current);
            match parent_of(current) {
                Some(parent) => current = parent,
                None => {
                    broken = true;
                    break;
                }
            }
        }
        if !exists(pid) {
            return (Ancestry::Vanished, chain);
        }
        if !broken {
            return (Ancestry::Unrelated, chain);
        }
    }
    (Ancestry::Vanished, Vec::new())
}

fn process_name(proc_root: &Path, pid: u32) -> Option<String> {
    fs::read_to_string(proc_root.join(pid.to_string()).join("comm"))
        .ok()
        .map(|value| value.trim().to_owned())
}

#[derive(Debug)]
struct ScopeObservation<'a> {
    scope: &'a Scope,
    proc_self_cgroup: &'a Path,
    proc_self_mountinfo: &'a Path,
    /// The created namespace's first process (its host PID), once seen.
    namespace_init_host_pid: Option<u32>,
    namespace_ended: bool,
    namespace_samples: u64,
    controller_ancestry: BTreeSet<u32>,
    samples: u64,
    first_sample_ns: Option<u64>,
    last_sample_ns: Option<u64>,
    maximum_sample_gap_ns: u64,
    cgroup_path_stable: bool,
    command_membership_stable: bool,
    cgroup_filesystem_read_only: bool,
    observed_membership_paths: BTreeSet<String>,
    observed_unrelated: BTreeMap<u32, (Option<String>, Vec<u32>)>,
    observed_transient: BTreeSet<u32>,
    errors: Vec<String>,
}

impl<'a> ScopeObservation<'a> {
    fn new(scope: &'a Scope, proc_self_cgroup: &'a Path, proc_self_mountinfo: &'a Path) -> Self {
        Self {
            scope,
            proc_self_cgroup,
            proc_self_mountinfo,
            namespace_init_host_pid: None,
            namespace_ended: false,
            namespace_samples: 0,
            controller_ancestry: ancestor_pids(std::process::id()),
            samples: 0,
            first_sample_ns: None,
            last_sample_ns: None,
            maximum_sample_gap_ns: 0,
            cgroup_path_stable: true,
            command_membership_stable: true,
            cgroup_filesystem_read_only: true,
            observed_membership_paths: BTreeSet::new(),
            observed_unrelated: BTreeMap::new(),
            observed_transient: BTreeSet::new(),
            errors: Vec::new(),
        }
    }

    fn record_error(&mut self, message: impl Into<String>) {
        let message = message.into();
        if !self.errors.contains(&message) {
            self.errors.push(message);
        }
    }

    fn sample(&mut self, command_root: Option<u32>) {
        let now = monotonic_ns();
        if let Some(previous) = self.last_sample_ns {
            let Some(gap) = now.checked_sub(previous) else {
                self.record_error("monotonic clock moved backward during scope observation");
                return;
            };
            self.maximum_sample_gap_ns = self.maximum_sample_gap_ns.max(gap);
        } else {
            self.first_sample_ns = Some(now);
        }
        self.last_sample_ns = Some(now);
        self.samples += 1;

        match self.scope {
            Scope::Cgroup(expected_location) => self.sample_cgroup(expected_location, command_root),
            Scope::ContainerProcfs { proc_root, .. } => match procfs_pids(proc_root) {
                Ok(pids) => self.classify(proc_root, pids, command_root, true),
                Err(error) => self.record_error(format!(
                    "unable to inspect processes during measured-window scope observation: {error}"
                )),
            },
            Scope::Namespace { .. } => self.sample_namespace(command_root),
        }
    }

    fn sample_cgroup(&mut self, expected_location: &CgroupV2Location, command_root: Option<u32>) {
        match resolve_current_cgroup_from(self.proc_self_cgroup, self.proc_self_mountinfo) {
            Ok(location) => {
                self.observed_membership_paths
                    .insert(location.membership_path.clone());
                if location != *expected_location {
                    self.cgroup_path_stable = false;
                }
            }
            Err(error) => {
                self.cgroup_path_stable = false;
                self.record_error(format!(
                    "unable to resolve the controller cgroup during measured-window observation: {error}"
                ));
            }
        }

        match visible_cgroup_filesystems_read_only(self.proc_self_mountinfo) {
            Ok(true) => {}
            Ok(false) => self.cgroup_filesystem_read_only = false,
            Err(error) => {
                self.cgroup_filesystem_read_only = false;
                self.record_error(error.to_string());
            }
        }

        if let Some(command_root) = command_root {
            let command_membership = PathBuf::from(format!("/proc/{command_root}/cgroup"));
            match unified_membership(&command_membership) {
                Ok(membership) => {
                    self.observed_membership_paths.insert(membership.clone());
                    if membership != expected_location.membership_path {
                        self.command_membership_stable = false;
                    }
                }
                Err(error) => {
                    self.command_membership_stable = false;
                    self.record_error(format!(
                        "unable to resolve the measured command cgroup during scope observation: {error}"
                    ));
                }
            }
        }

        match cgroup_pids(&expected_location.path) {
            Ok(pids) => self.classify(Path::new(PROC_ROOT), pids, command_root, true),
            Err(error) => self.record_error(format!(
                "unable to inspect processes during measured-window scope observation: {error}"
            )),
        }
    }

    fn sample_namespace(&mut self, command_root: Option<u32>) {
        let Some(command_root) = command_root else {
            return;
        };
        if self.namespace_ended {
            return;
        }
        if self.namespace_init_host_pid.is_none() {
            self.namespace_init_host_pid = first_child(command_root);
        }
        let Some(init) = self.namespace_init_host_pid else {
            return;
        };
        let proc_root = PathBuf::from(format!("/proc/{init}/root/proc"));
        match procfs_pids(&proc_root) {
            Ok(pids) => {
                self.namespace_samples += 1;
                self.classify(&proc_root, pids, Some(1), false);
            }
            Err(_)
                if !process_running(init) || {
                    thread::sleep(NAMESPACE_EXIT_GRACE);
                    !process_running(init)
                } =>
            {
                self.namespace_ended = true
            }
            Err(error) => self.record_error(format!(
                "unable to inspect the replay's PID namespace during scope observation: {error}"
            )),
        }
    }

    /// Relate listed `pids` to the measured command `command_root` through `proc_root`.
    fn classify(
        &mut self,
        proc_root: &Path,
        pids: Vec<u32>,
        command_root: Option<u32>,
        skip_controller: bool,
    ) {
        for pid in pids {
            if skip_controller && self.controller_ancestry.contains(&pid) {
                continue;
            }
            match classify_ancestry(proc_root, pid, command_root) {
                (Ancestry::Descendant, _) => {}
                (Ancestry::Vanished, _) => {
                    if !self.observed_unrelated.contains_key(&pid) {
                        self.observed_transient.insert(pid);
                    }
                }
                (Ancestry::Unrelated, chain) => {
                    self.observed_transient.remove(&pid);
                    self.observed_unrelated
                        .entry(pid)
                        .or_insert_with(|| (process_name(proc_root, pid), chain));
                }
            }
        }
    }

    fn covers_window(&self, start_ns: u64, end_ns: u64) -> bool {
        self.first_sample_ns
            .zip(self.last_sample_ns)
            .is_some_and(|(first, last)| first <= start_ns && last >= end_ns)
    }

    fn complete(&self, start_ns: u64, end_ns: u64) -> bool {
        let namespace_seen =
            !matches!(self.scope, Scope::Namespace { .. }) || self.namespace_samples > 0;
        self.errors.is_empty()
            && self.samples >= 2
            && namespace_seen
            && self.covers_window(start_ns, end_ns)
    }

    fn observed_unrelated_details(&self) -> Vec<Value> {
        self.observed_unrelated
            .iter()
            .map(|(pid, (name, chain))| json!({"pid": pid, "name": name, "parent_chain": chain}))
            .collect()
    }

    fn observed_transient_pids(&self) -> Vec<u32> {
        self.observed_transient.iter().copied().collect()
    }

    /// Where processes were listed when the run has no cgroup-v2 scope.
    fn procfs_report(&self) -> Value {
        match self.scope {
            Scope::Cgroup(_) => Value::Null,
            Scope::ContainerProcfs { proc_root, .. } => {
                json!({"kind": "container-procfs", "proc_root": proc_root})
            }
            Scope::Namespace { .. } => json!({
                "kind": "created-pid-namespace-procfs",
                "namespace_init_host_pid": self.namespace_init_host_pid,
                "namespace_samples": self.namespace_samples,
            }),
        }
    }
}

fn hostname() -> Option<String> {
    let mut buffer = [0_u8; 256];
    let result =
        unsafe { libc::gethostname(buffer.as_mut_ptr().cast::<libc::c_char>(), buffer.len()) };
    if result != 0 {
        return None;
    }
    let length = buffer
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(buffer.len());
    String::from_utf8(buffer[..length].to_vec()).ok()
}

fn os_release() -> Option<Value> {
    let text = fs::read_to_string("/etc/os-release").ok()?;
    let mut result = Map::new();
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let output_key = match key {
            "ID" => "id",
            "VERSION_ID" => "version_id",
            "PRETTY_NAME" => "pretty_name",
            _ => continue,
        };
        result.insert(
            output_key.to_owned(),
            Value::String(value.trim().trim_matches('"').to_owned()),
        );
    }
    (!result.is_empty()).then_some(Value::Object(result))
}

fn environment_identity(scope: &Scope) -> Value {
    let kubernetes = KUBERNETES_IDENTITY_ENV
        .iter()
        .filter_map(|key| {
            env::var(key)
                .ok()
                .filter(|value| !value.is_empty())
                .map(|value| ((*key).to_owned(), Value::String(value)))
        })
        .collect::<Map<_, _>>();
    json!({
        "runtime": "current",
        "hostname": hostname(),
        "controller_executable": env::current_exe().ok(),
        "controller_language": "rust",
        "controller_version": env!("CARGO_PKG_VERSION"),
        "cgroup_v2": scope.location().map(|location| json!({
            "mount_point": location.mount_point,
            "mount_root": location.mount_root,
            "membership_path": location.membership_path,
            "resolved_path": location.path,
            "private_namespace_root": location.membership_path == "/",
        })),
        "cgroup_membership": scope.cgroup_membership(),
        "kubernetes": if kubernetes.is_empty() { Value::Null } else { Value::Object(kubernetes) },
        "os_release": os_release(),
    })
}

type CommandEnvironment = BTreeMap<OsString, OsString>;

fn command_environment(
    assignments: &[String],
    unset_names: &[String],
) -> Result<CommandEnvironment, CurrentProfileError> {
    let mut environment = env::vars_os().collect::<CommandEnvironment>();
    for name in unset_names {
        if name.is_empty() || name.contains('=') || name.contains('\0') {
            return Err(CurrentProfileError::new(format!(
                "invalid environment variable name to unset: {name:?}"
            )));
        }
        environment.remove(OsStr::new(name));
    }
    for assignment in assignments {
        let (key, value) = assignment.split_once('=').ok_or_else(|| {
            CurrentProfileError::new(format!(
                "environment assignment must use KEY=VALUE: {assignment:?}"
            ))
        })?;
        if key.is_empty() || key.contains('\0') || value.contains('\0') {
            return Err(CurrentProfileError::new(format!(
                "environment assignment has an invalid key or value: {assignment:?}"
            )));
        }
        environment.insert(OsString::from(key), OsString::from(value));
    }
    Ok(environment)
}

/// `command` itself when it names a path, otherwise its first executable match on `path`.
fn find_executable(command: &str, path: Option<&OsStr>) -> Option<PathBuf> {
    let candidate = Path::new(command);
    if candidate.components().count() > 1 {
        return executable_file(candidate).then(|| candidate.to_path_buf());
    }
    env::split_paths(path?)
        .map(|directory| directory.join(command))
        .find(|candidate| executable_file(candidate))
}

fn validate_config(
    config: &CurrentProfileConfig,
    environment: &CommandEnvironment,
) -> Result<(), CurrentProfileError> {
    if config.command.is_empty() {
        return Err(CurrentProfileError::new(
            "current-container command is empty",
        ));
    }
    if !config.workdir.is_dir() {
        return Err(CurrentProfileError::new(format!(
            "current-container workdir does not exist: {}",
            config.workdir.display()
        )));
    }
    if !matches!(config.strace_mode.as_str(), "none" | "execve" | "process") {
        return Err(CurrentProfileError::new(format!(
            "unsupported strace mode: {:?}",
            config.strace_mode
        )));
    }
    if config.string_limit == 0 {
        return Err(CurrentProfileError::new(
            "strace string limit must be positive",
        ));
    }
    if config
        .allocated_cpus
        .is_some_and(|value| !value.is_finite() || value <= 0.0)
    {
        return Err(CurrentProfileError::new(
            "allocated CPU count must be positive",
        ));
    }
    let task_path = environment.get(OsStr::new("PATH")).map(OsString::as_os_str);
    if find_executable(&config.shell, task_path).is_none() {
        return Err(CurrentProfileError::new(format!(
            "current-container shell is not executable: {}",
            config.shell
        )));
    }
    if config.strace_mode != "none" && find_executable("strace", task_path).is_none() {
        return Err(CurrentProfileError::new(
            "strace is not installed in the current container",
        ));
    }
    Ok(())
}

fn prepare_output(path: &Path) -> Result<(), CurrentProfileError> {
    if path.exists() {
        if !path.is_dir() {
            return Err(CurrentProfileError::new(format!(
                "profile output path is not a directory: {}",
                path.display()
            )));
        }
        if fs::read_dir(path)?.next().transpose()?.is_some() {
            return Err(CurrentProfileError::new(format!(
                "profile output directory must be new or empty: {}",
                path.display()
            )));
        }
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(path)?;
    Ok(())
}

fn preflight_output(path: &Path) -> Result<(), CurrentProfileError> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() || !metadata.is_dir() {
                return Err(CurrentProfileError::new(format!(
                    "profile output path must be a nonsymlink directory: {}",
                    path.display()
                )));
            }
            if fs::read_dir(path)?.next().transpose()?.is_some() {
                return Err(CurrentProfileError::new(format!(
                    "profile output directory must be new or empty: {}",
                    path.display()
                )));
            }
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            let mut ancestor = path.parent().unwrap_or_else(|| Path::new("."));
            while !ancestor.exists() {
                ancestor = ancestor.parent().ok_or_else(|| {
                    CurrentProfileError::new(format!(
                        "profile output has no existing ancestor: {}",
                        path.display()
                    ))
                })?;
            }
            if !ancestor.is_dir() {
                return Err(CurrentProfileError::new(format!(
                    "profile output ancestor is not a directory: {}",
                    ancestor.display()
                )));
            }
        }
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

pub(crate) fn preflight_current_profile(
    config: &CurrentProfileConfig,
) -> Result<Value, CurrentProfileError> {
    let environment = command_environment(&config.environment, &config.unset_environment)?;
    validate_config(config, &environment)?;
    preflight_output(&config.output_dir)?;
    let location = resolve_current_cgroup()?;
    let allocation = read_allocation_state(&location)?;
    let pids = cgroup_pids(&location.path)?;
    let unrelated = unrelated_processes(&pids);
    let cgroup_read_only = visible_cgroup_filesystems_read_only(Path::new(PROC_SELF_MOUNTINFO))?;
    let (_, stats) = read_cpu_stat(&location.path.join("cpu.stat"))?;
    Ok(json!({
        "schema_version": "tasktrace-profile-preflight.v1",
        "ready": cgroup_read_only,
        "runtime": "current",
        "image_identity": Value::Null,
        "profile_sets": [],
        "cpuset_cpus": Value::Null,
        "allocated_cpus": config.allocated_cpus,
        "checks": [
            {"name": "profile_config", "status": "passed"},
            {"name": "output_directory", "status": "passed"},
            {"name": "runtime", "status": "passed", "runtime": "current"},
            {"name": "cgroup_v2", "status": "passed", "required": true, "path": location.path},
            {
                "name": "cgroup_v2_read_only",
                "status": if cgroup_read_only { "passed" } else { "failed" },
                "required": true,
                "reason": if cgroup_read_only { Value::Null } else { json!("The cgroup-v2 filesystem is writable; current-container scope cannot be accepted as immutable.") },
            },
            {"name": "cgroup_cpu_stat", "status": "passed", "usage_usec": stats["usage_usec"]},
            {"name": "allocation_observation", "status": "passed", "allocation": allocation},
            {
                "name": "exclusive_process_scope",
                "status": "pending",
                "exclusive_asserted": config.exclusive,
                "potential_unrelated_processes_now": process_details(&unrelated),
                "reason": "Final exclusivity requires measured-window scope observation plus survivor scans.",
            },
        ],
        "limitations": [
            "The current runtime observes but cannot enforce the scheduler-created allocation.",
            "The in-container controller cannot establish a portable immutable image identity; retain the pod manifest and image digest externally.",
            "Process membership is sampled throughout the measured window; the report retains the observed resolution and maximum sample gap.",
        ],
    }))
}

fn exit_code(status: ExitStatus) -> i32 {
    status
        .code()
        .unwrap_or_else(|| 128 + status.signal().unwrap_or(0))
}

/// How the measured command enters the PID and mount namespace this backend creates for it.
#[derive(Clone, Debug)]
struct NamespaceLaunch {
    /// `unshare ... --pid --fork --kill-child=SIGKILL --mount-proc`, with the flavor that worked here.
    unshare: Vec<String>,
    flavor: &'static str,
    /// This executable, run as the namespace's first process (`__current-namespace`).
    helper: PathBuf,
    evidence_path: PathBuf,
}

/// What the namespace helper does before it execs the measured command: its one argument.
#[derive(Debug, Deserialize, PartialEq, Serialize)]
struct NamespaceSetup {
    evidence_path: PathBuf,
    hide_paths: Vec<PathBuf>,
}

impl NamespaceLaunch {
    /// `argv` run by the namespace helper, after it hides `hide_paths` and records its evidence.
    fn wrap(
        &self,
        hide_paths: &[PathBuf],
        argv: Vec<OsString>,
    ) -> Result<Vec<OsString>, CurrentProfileError> {
        let setup = serde_json::to_string(&NamespaceSetup {
            evidence_path: self.evidence_path.clone(),
            hide_paths: hide_paths.to_vec(),
        })?;
        let mut wrapped = self.unshare.iter().map(OsString::from).collect::<Vec<_>>();
        wrapped.push("--".into());
        wrapped.push(self.helper.clone().into_os_string());
        wrapped.push(NAMESPACE_INTERNAL_COMMAND.into());
        wrapped.push(setup.into());
        wrapped.extend(argv);
        Ok(wrapped)
    }
}

/// The namespace helper's setup and the command it then execs.
fn namespace_setup(
    arguments: &[OsString],
) -> Result<(NamespaceSetup, &[OsString]), CurrentProfileError> {
    match arguments.split_first() {
        Some((setup, command)) if !command.is_empty() => {
            Ok((serde_json::from_slice(setup.as_bytes())?, command))
        }
        _ => Err(CurrentProfileError::new(
            "the namespace helper needs its setup and a command",
        )),
    }
}

/// The `unshare` that makes the measured command PID 1 of a fresh PID and mount namespace.
fn namespace_launch(output_dir: &Path) -> Result<NamespaceLaunch, CurrentProfileError> {
    let unshare = find_executable("unshare", env::var_os("PATH").as_deref()).ok_or_else(|| {
        CurrentProfileError::new(
            "unshare (util-linux) is not on PATH; it creates the replay's PID namespace",
        )
    })?;
    let namespace = ["--pid", "--fork", "--kill-child=SIGKILL", "--mount-proc"];
    let flavors: [(&[&str], &str); 2] = [
        (&[], "unshare-pid-mount"),
        (&["--user", "--map-current-user"], "unshare-user-pid-mount"),
    ];
    let mut failures = Vec::new();
    for (user, flavor) in flavors {
        let probe = Command::new(&unshare)
            .args(user)
            .args(namespace)
            .arg("/bin/true")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output();
        match probe {
            Ok(output) if output.status.success() => {
                let mut prefix = vec![unshare.to_string_lossy().into_owned()];
                prefix.extend(
                    user.iter()
                        .chain(namespace.iter())
                        .map(|value| (*value).to_owned()),
                );
                return Ok(NamespaceLaunch {
                    unshare: prefix,
                    flavor,
                    helper: env::current_exe()?,
                    evidence_path: output_dir.join(NAMESPACE_EVIDENCE_FILE),
                });
            }
            Ok(output) => failures.push(format!(
                "{flavor}: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            )),
            Err(error) => failures.push(format!("{flavor}: {error}")),
        }
    }
    Err(CurrentProfileError::new(format!(
        "cannot create a PID namespace for the replay in this container ({}); a container that \
         shares the node's process list must allow it",
        failures.join("; ")
    )))
}

fn paths_overlap(first: &Path, second: &Path) -> bool {
    first.starts_with(second) || second.starts_with(first)
}

/// Hidden directories must exist, must not be `/`, and must not cover what the replay needs.
pub(crate) fn validate_hide_paths(
    hide_paths: &[PathBuf],
    protected: &[(&str, &Path)],
) -> Result<(), CurrentProfileError> {
    for path in hide_paths {
        if !path.is_absolute() {
            return Err(CurrentProfileError::new(format!(
                "--hide-path must be absolute: {}",
                path.display()
            )));
        }
        let metadata = fs::symlink_metadata(path).map_err(|error| {
            CurrentProfileError::new(format!("--hide-path {}: {error}", path.display()))
        })?;
        if !metadata.is_dir() {
            return Err(CurrentProfileError::new(format!(
                "--hide-path {} is not a directory",
                path.display()
            )));
        }
        let resolved = fs::canonicalize(path)?;
        if resolved == Path::new("/") {
            return Err(CurrentProfileError::new("--hide-path cannot hide /"));
        }
        for (name, needed) in protected {
            let needed = fs::canonicalize(needed).unwrap_or_else(|_| needed.to_path_buf());
            if paths_overlap(&resolved, &needed) {
                return Err(CurrentProfileError::new(format!(
                    "--hide-path {} overlaps the {name} ({}), which the replay needs",
                    path.display(),
                    needed.display()
                )));
            }
        }
    }
    Ok(())
}

fn c_path(path: &Path) -> Result<CString, CurrentProfileError> {
    CString::new(path.as_os_str().as_bytes()).map_err(|_| {
        CurrentProfileError::new(format!("path contains a NUL byte: {}", path.display()))
    })
}

/// Cover `path` with an empty read-only tmpfs, visible only in this mount namespace.
fn hide_directory(path: &Path) -> Result<(), CurrentProfileError> {
    let metadata = fs::symlink_metadata(path).map_err(|error| {
        CurrentProfileError::new(format!("cannot hide {}: {error}", path.display()))
    })?;
    if !metadata.is_dir() {
        return Err(CurrentProfileError::new(format!(
            "cannot hide {}: not a directory",
            path.display()
        )));
    }
    let target = c_path(path)?;
    let source = CString::new("tasktrace-hidden").expect("static string");
    let filesystem = CString::new("tmpfs").expect("static string");
    let options = CString::new("size=4k,mode=0755").expect("static string");
    let flags = libc::MS_RDONLY | libc::MS_NOSUID | libc::MS_NODEV | libc::MS_NOEXEC;
    let result = unsafe {
        libc::mount(
            source.as_ptr(),
            target.as_ptr(),
            filesystem.as_ptr(),
            flags,
            options.as_ptr().cast(),
        )
    };
    if result != 0 {
        return Err(CurrentProfileError::new(format!(
            "cannot hide {}: {}",
            path.display(),
            io::Error::last_os_error()
        )));
    }
    Ok(())
}

fn namespace_internal(arguments: &[OsString]) -> Result<(), CurrentProfileError> {
    let (setup, command) = namespace_setup(arguments)?;
    if std::process::id() != 1 {
        return Err(CurrentProfileError::new(
            "not the first process of a new PID namespace",
        ));
    }
    if fs::read_link("/proc/self").ok().as_deref() != Some(Path::new("1")) {
        return Err(CurrentProfileError::new(
            "/proc is not this PID namespace's procfs",
        ));
    }
    let root = CString::new("/").expect("static string");
    let private = unsafe {
        libc::mount(
            std::ptr::null(),
            root.as_ptr(),
            std::ptr::null(),
            libc::MS_REC | libc::MS_PRIVATE,
            std::ptr::null(),
        )
    };
    if private != 0 {
        return Err(CurrentProfileError::new(format!(
            "cannot make the replay's mount namespace private: {}",
            io::Error::last_os_error()
        )));
    }
    for path in &setup.hide_paths {
        hide_directory(path)?;
    }
    let link = |name: &str| {
        fs::read_link(format!("/proc/self/ns/{name}"))
            .ok()
            .map(|value| value.to_string_lossy().into_owned())
    };
    write_json(
        &setup.evidence_path,
        &json!({
            "schema_version": "tasktrace-current-pid-namespace.v1",
            "pid_in_namespace": std::process::id(),
            "pid_namespace": link("pid"),
            "mount_namespace": link("mnt"),
            "user_namespace": link("user"),
            "processes_visible_at_start": procfs_pids(Path::new(PROC_ROOT)).map(|pids| pids.len()).ok(),
            "hidden_paths": setup.hide_paths,
        }),
    )?;
    let (program, arguments) = command
        .split_first()
        .expect("the namespace helper command was validated as nonempty");
    let error = Command::new(program).args(arguments).exec();
    Err(CurrentProfileError::new(format!(
        "unable to exec {program:?} in the replay's PID namespace: {error}"
    )))
}

/// First process of the created PID namespace: hides directories, then execs the command.
pub(crate) fn namespace_internal_main(arguments: &[OsString]) -> i32 {
    match namespace_internal(arguments) {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("current-container namespace setup failed: {error}");
            125
        }
    }
}

fn configured_command(
    config: &CurrentProfileConfig,
    environment: &CommandEnvironment,
    namespace: Option<&NamespaceLaunch>,
) -> Result<Command, CurrentProfileError> {
    let mut argv: Vec<OsString> = if config.strace_mode == "none" {
        vec![
            OsString::from(&config.shell),
            "-c".into(),
            OsString::from(&config.command),
        ]
    } else {
        let path = environment
            .get(OsStr::new("PATH"))
            .ok_or_else(|| CurrentProfileError::new("task PATH is unavailable"))?;
        let strace = find_executable("strace", Some(path)).ok_or_else(|| {
            CurrentProfileError::new("strace is not installed in the current container")
        })?;
        let trace_filter = if config.strace_mode == "execve" {
            "execve"
        } else {
            "%process"
        };
        vec![
            strace.into_os_string(),
            "-f".into(),
            "-ttt".into(),
            "-s".into(),
            config.string_limit.to_string().into(),
            "-e".into(),
            format!("trace={trace_filter}").into(),
            "-o".into(),
            config
                .output_dir
                .join("process.strace.log")
                .into_os_string(),
            OsString::from(&config.shell),
            "-c".into(),
            OsString::from(&config.command),
        ]
    };
    if let Some(launch) = namespace {
        argv = launch.wrap(&config.hide_paths, argv)?;
    }
    let (program, arguments) = argv.split_first().expect("measured argv is nonempty");
    let mut command = Command::new(program);
    command.args(arguments);
    command
        .current_dir(&config.workdir)
        .env_clear()
        .envs(environment)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0);
    if config.adopt_orphans {
        // Orphaned helpers are reparented to the nearest child subreaper, so this keeps them in the
        // measured tree instead of under the container's init, where they would look foreign.
        unsafe {
            command.pre_exec(|| {
                let enable: libc::c_ulong = 1;
                let unused: libc::c_ulong = 0;
                // Best effort: PR_SET_CHILD_SUBREAPER only fails on kernels older than 3.4.
                libc::prctl(libc::PR_SET_CHILD_SUBREAPER, enable, unused, unused, unused);
                Ok(())
            });
        }
    }
    Ok(command)
}

#[derive(Debug)]
struct ControlledOutput {
    output: Output,
    cancellation_requested: bool,
    sent_sigterm: bool,
    sent_sigkill: bool,
}

fn read_child_pipe(mut pipe: impl Read) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    pipe.read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn signal_process_group(process_group: i32, signal: i32) -> io::Result<()> {
    let result = unsafe { libc::kill(-process_group, signal) };
    if result == 0 {
        return Ok(());
    }
    let error = io::Error::last_os_error();
    if error.raw_os_error() == Some(libc::ESRCH) {
        Ok(())
    } else {
        Err(error)
    }
}

/// Returns `true` if at least one process in the given process group is still
/// alive, `false` if the group is gone (`ESRCH`), and `Err` for unexpected
/// failures.  `EPERM` is treated as "exists" — the group is there but owned
/// by another user.
fn process_group_exists(process_group: i32) -> io::Result<bool> {
    if process_group <= 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid process group",
        ));
    }
    if unsafe { libc::kill(-process_group, 0) } == 0 {
        return Ok(true);
    }
    let error = io::Error::last_os_error();
    match error.raw_os_error() {
        Some(libc::ESRCH) => Ok(false),
        Some(libc::EPERM) => Ok(true),
        _ => Err(error),
    }
}

/// Kill any surviving descendants in `process_group` and wait for the group to
/// disappear.  This must be called after the leader exits but before joining
/// reader threads, because a surviving background descendant inherits the
/// stdout/stderr pipes and keeps blocking `read_to_end` calls alive forever.
fn reap_surviving_descendants(
    process_group: i32,
) -> Result<(), CurrentProfileError> {
    match process_group_exists(process_group) {
        Ok(false) => return Ok(()),
        Ok(true) => {}
        Err(error) => {
            return Err(CurrentProfileError::new(format!(
                "unable to verify measured command process group after leader exit: {error}"
            )));
        }
    }
    // Background descendants survived — SIGKILL the group and wait.
    signal_process_group(process_group, libc::SIGKILL).map_err(|error| {
        CurrentProfileError::new(format!(
            "unable to kill surviving descendants of measured command: {error}"
        ))
    })?;
    let deadline = Instant::now() + PROCESS_GROUP_CLEANUP_TIMEOUT;
    loop {
        match process_group_exists(process_group) {
            Ok(false) => return Ok(()),
            Ok(true) if Instant::now() < deadline => {
                thread::sleep(SCOPE_OBSERVATION_INTERVAL);
            }
            Ok(true) => {
                return Err(CurrentProfileError::new(
                    "measured command process group did not exit after SIGKILL cleanup; \
                     reader threads may hang",
                ));
            }
            Err(error) => {
                return Err(CurrentProfileError::new(format!(
                    "unable to verify measured command process group cleanup: {error}"
                )));
            }
        }
    }
}

fn execute_controlled_command(
    mut command: Command,
    cancel_requested: Option<&dyn Fn() -> bool>,
    mut scope_observer: Option<&mut ScopeObservation<'_>>,
) -> Result<ControlledOutput, CurrentProfileError> {
    let mut child = command.spawn().map_err(|error| {
        CurrentProfileError::new(format!(
            "unable to execute current-container measured command: {error}"
        ))
    })?;
    let process_group = child.id() as i32;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| CurrentProfileError::new("measured command stdout pipe is unavailable"))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| CurrentProfileError::new("measured command stderr pipe is unavailable"))?;
    let stdout_reader = thread::spawn(move || read_child_pipe(stdout));
    let stderr_reader = thread::spawn(move || read_child_pipe(stderr));

    let mut cancellation_requested = false;
    let mut sent_sigterm = false;
    let mut sent_sigkill = false;
    let mut termination_deadline = None;
    let mut kill_deadline = None;
    let status = loop {
        if let Some(observer) = &mut scope_observer {
            observer.sample(Some(child.id()));
        }
        if let Some(status) = child.try_wait().map_err(|error| {
            CurrentProfileError::new(format!(
                "unable to wait for current-container measured command: {error}"
            ))
        })? {
            break status;
        }
        if !cancellation_requested && cancel_requested.is_some_and(|callback| callback()) {
            cancellation_requested = true;
            signal_process_group(process_group, libc::SIGTERM).map_err(|error| {
                CurrentProfileError::new(format!(
                    "unable to terminate cancelled current-container command group: {error}"
                ))
            })?;
            sent_sigterm = true;
            termination_deadline = Some(Instant::now() + Duration::from_secs(2));
        }
        if sent_sigterm
            && !sent_sigkill
            && termination_deadline.is_some_and(|deadline| Instant::now() >= deadline)
        {
            signal_process_group(process_group, libc::SIGKILL).map_err(|error| {
                CurrentProfileError::new(format!(
                    "unable to kill cancelled current-container command group: {error}"
                ))
            })?;
            sent_sigkill = true;
            kill_deadline = Some(Instant::now() + Duration::from_secs(5));
        }
        if sent_sigkill && kill_deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return Err(CurrentProfileError::new(
                "cancelled current-container command group did not exit after SIGKILL; process scope is uncertain",
            ));
        }
        thread::sleep(SCOPE_OBSERVATION_INTERVAL);
    };

    // The leader exited, but a surviving background descendant may still hold
    // the stdout/stderr pipes open.  Kill the owned process group before
    // joining the reader threads so read_to_end() can reach EOF.
    reap_surviving_descendants(process_group)?;

    let stdout = stdout_reader
        .join()
        .map_err(|_| CurrentProfileError::new("measured command stdout reader panicked"))??;
    let stderr = stderr_reader
        .join()
        .map_err(|_| CurrentProfileError::new("measured command stderr reader panicked"))??;
    Ok(ControlledOutput {
        output: Output {
            status,
            stdout,
            stderr,
        },
        cancellation_requested,
        sent_sigterm,
        sent_sigkill,
    })
}

fn run_prepare(
    config: &CurrentProfileConfig,
    environment: &CommandEnvironment,
    cancel_requested: Option<&dyn Fn() -> bool>,
) -> Result<(), CurrentProfileError> {
    let Some(prepare) = &config.prepare_command else {
        return Ok(());
    };
    let mut command = Command::new(&config.shell);
    command
        .args(["-c", prepare])
        .current_dir(&config.workdir)
        .env_clear()
        .envs(environment)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0);
    let controlled =
        execute_controlled_command(command, cancel_requested, None).map_err(|error| {
            CurrentProfileError::new(format!(
                "unable to execute current-container prepare command: {error}"
            ))
        })?;
    let output = controlled.output;
    fs::write(config.output_dir.join("prepare.stdout.txt"), &output.stdout)?;
    fs::write(config.output_dir.join("prepare.stderr.txt"), &output.stderr)?;
    fs::write(
        config.output_dir.join("prepare_exit_code"),
        format!("{}\n", exit_code(output.status)),
    )?;
    if controlled.cancellation_requested {
        write_json(
            &config.output_dir.join("prepare_cancellation.json"),
            &json!({
                "requested": true,
                "sent_sigterm_to_owned_command_group": controlled.sent_sigterm,
                "sent_sigkill_to_owned_command_group": controlled.sent_sigkill,
            }),
        )?;
        return Err(CurrentProfileError::new(
            "current-container prepare command was cancelled",
        ));
    }
    if !output.status.success() {
        return Err(CurrentProfileError::new(format!(
            "current-container prepare command failed with exit code {}: {}",
            exit_code(output.status),
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    Ok(())
}

fn cpu_delta(
    before: &BTreeMap<String, u64>,
    after: &BTreeMap<String, u64>,
) -> Result<BTreeMap<String, u64>, CurrentProfileError> {
    let keys = before
        .keys()
        .chain(after.keys())
        .cloned()
        .collect::<BTreeSet<_>>();
    let mut delta = BTreeMap::new();
    let mut decreased = Vec::new();
    for key in keys {
        let before = before.get(&key).copied().unwrap_or(0);
        let after = after.get(&key).copied().unwrap_or(0);
        if after < before {
            decreased.push(key);
        } else {
            delta.insert(key, after - before);
        }
    }
    if !decreased.is_empty() {
        return Err(CurrentProfileError::new(format!(
            "current cgroup CPU counters decreased during the measured window: {}",
            decreased.join(", ")
        )));
    }
    Ok(delta)
}

fn rounded(value: f64, digits: i32) -> f64 {
    let factor = 10_f64.powi(digits);
    (value * factor).round() / factor
}

fn numeric(value: f64) -> Value {
    Value::Number(Number::from_f64(value).expect("finite current-container measurement"))
}

fn write_json(path: &Path, value: &Value) -> Result<(), CurrentProfileError> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    fs::write(path, bytes)?;
    Ok(())
}

pub(crate) fn run_current_profile(
    config: &CurrentProfileConfig,
) -> Result<Value, CurrentProfileError> {
    run_current_profile_with_cancel(config, None)
}

pub(crate) fn run_current_profile_with_cancel(
    config: &CurrentProfileConfig,
    cancel_requested: Option<&dyn Fn() -> bool>,
) -> Result<Value, CurrentProfileError> {
    run_current_profile_from(
        config,
        Path::new(PROC_SELF_CGROUP),
        Path::new(PROC_SELF_MOUNTINFO),
        Path::new(PROC_ROOT),
        cancel_requested,
    )
}

fn run_current_profile_from(
    config: &CurrentProfileConfig,
    proc_self_cgroup: &Path,
    proc_self_mountinfo: &Path,
    proc_root: &Path,
    cancel_requested: Option<&dyn Fn() -> bool>,
) -> Result<Value, CurrentProfileError> {
    let environment = command_environment(&config.environment, &config.unset_environment)?;
    validate_config(config, &environment)?;
    let shares_node_process_list = node_process_list_visible(proc_root);
    let create_namespace = resolve_pid_namespace(config.pid_namespace, shares_node_process_list)?;
    if !create_namespace && !config.hide_paths.is_empty() {
        return Err(CurrentProfileError::new(
            "--hide-path needs a PID and mount namespace TaskTrace creates; this run uses the \
             container's own (--pid-namespace new creates one)",
        ));
    }
    prepare_output(&config.output_dir)?;
    let launch = create_namespace
        .then(|| namespace_launch(&config.output_dir))
        .transpose()?;
    run_prepare(config, &environment, cancel_requested)?;

    let scope = resolve_scope(
        proc_self_cgroup,
        proc_self_mountinfo,
        proc_root,
        create_namespace,
    )?;
    let allocation_before = read_run_allocation(&scope)?;
    let identity = environment_identity(&scope);
    let pids_before = scope.endpoint_pids()?;
    let unrelated_before = unrelated_processes(&pids_before);
    let mut scope_observation =
        ScopeObservation::new(&scope, proc_self_cgroup, proc_self_mountinfo);
    scope_observation.sample(None);

    let reaped_before = reaped_children_cpu()?;
    let (cpu_stat_before, start_ns) = window_endpoint(&scope)?;
    let controlled = execute_controlled_command(
        configured_command(config, &environment, launch.as_ref())?,
        cancel_requested,
        Some(&mut scope_observation),
    )?;
    let output = controlled.output;
    let (cpu_stat_after, end_ns) = window_endpoint(&scope)?;
    let reaped = reaped_children_cpu()?.difference(reaped_before);
    scope_observation.sample(None);
    if end_ns <= start_ns {
        return Err(CurrentProfileError::new(
            "current-container measured window has non-positive duration",
        ));
    }

    // Scope and survivors are inspected before any profile artifact writes.
    // Otherwise writing the first artifact could hide a short-lived sibling.
    let scope_after = resolve_scope(
        proc_self_cgroup,
        proc_self_mountinfo,
        proc_root,
        create_namespace,
    )?;
    let pids_after = scope_after.endpoint_pids()?;
    let unrelated_after = unrelated_processes(&pids_after);
    let allocation_after = read_run_allocation(&scope_after)?;
    let namespace_evidence = launch.as_ref().map(|launch| {
        fs::read_to_string(&launch.evidence_path)
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
    });

    if let (Some(before), Some(after)) = (&cpu_stat_before, &cpu_stat_after) {
        fs::write(config.output_dir.join("cpu.stat.before"), &before.raw)?;
        fs::write(config.output_dir.join("cpu.stat.after"), &after.raw)?;
    }
    fs::write(config.output_dir.join("command.stdout.txt"), &output.stdout)?;
    fs::write(config.output_dir.join("command.stderr.txt"), &output.stderr)?;
    fs::write(config.output_dir.join("start_ns"), format!("{start_ns}\n"))?;
    fs::write(config.output_dir.join("end_ns"), format!("{end_ns}\n"))?;
    fs::write(
        config.output_dir.join("exit_code"),
        format!("{}\n", exit_code(output.status)),
    )?;
    fs::write(
        config.output_dir.join("strace_mode"),
        format!("{}\n", config.strace_mode),
    )?;

    let wall_sec = (end_ns - start_ns) as f64 / 1_000_000_000.0;
    let delta = match (&cpu_stat_before, &cpu_stat_after) {
        (Some(before), Some(after)) => Some(cpu_delta(&before.stats, &after.stats)?),
        _ => None,
    };
    let usage_sec = delta.as_ref().map_or(reaped.total(), |delta| {
        delta["usage_usec"] as f64 / 1_000_000.0
    });
    let average_cores = usage_sec / wall_sec;
    let (capacity, capacity_source, effective_cpu_ids) =
        capacity(&allocation_before, config.allocated_cpus);
    let utilization = capacity
        .filter(|value| *value > 0.0)
        .map(|value| average_cores / value);
    let cgroup_scope = scope.location().is_some();
    let endpoint_location_stable = scope == scope_after;
    let location_stable = endpoint_location_stable
        && scope_observation.cgroup_path_stable
        && scope_observation.command_membership_stable;
    let allocation_stable = allocation_before == allocation_after;
    let scope_observation_complete = scope_observation.complete(start_ns, end_ns);
    let scope_observation_covers_window = scope_observation.covers_window(start_ns, end_ns);
    let observed_unrelated = scope_observation.observed_unrelated_details();
    let observed_transient = scope_observation.observed_transient_pids();
    let namespace_established = namespace_evidence.as_ref().map_or(true, Option::is_some);
    let scope_valid = !controlled.cancellation_requested
        && location_stable
        && allocation_stable
        && scope_observation_complete
        && scope_observation.cgroup_filesystem_read_only
        && namespace_established
        && observed_unrelated.is_empty()
        && unrelated_before.is_empty()
        && unrelated_after.is_empty();
    let valid_for_wall_time = config.exclusive && scope_valid;
    let valid = cgroup_scope && valid_for_wall_time;

    let mut warnings = Vec::new();
    if cgroup_scope {
        warnings.push("Current-container cgroup accounting includes every process sharing this container. Comparable results require a fresh, single-task sandbox.".to_owned());
        warnings.push("Process and cgroup membership sampling is periodic; validity relies on the exclusivity assertion and read-only cgroup mounts and does not prove absence of a privileged external process entirely between samples.".to_owned());
    } else {
        warnings.push(format!(
            "No task-scoped cgroup: {}. CPU use is that of the processes the measured command reaped, without throttling counters, and the profile is judged on wall time, as with the Enroot runtime.",
            scope.unavailable_reason().unwrap_or_default()
        ));
        warnings.push("Process membership sampling through procfs is periodic and does not prove absence of a privileged external process entirely between samples.".to_owned());
    }
    if launch.is_some() {
        warnings.push("This container shares the node's process list, so the replay ran as the first process of a PID and mount namespace TaskTrace created for it.".to_owned());
        if !config.hide_paths.is_empty() {
            warnings.push(format!(
                "{} director(ies) were covered by an empty read-only tmpfs inside that namespace.",
                config.hide_paths.len()
            ));
        }
    }
    if !namespace_established {
        warnings.push(
            "The replay's PID namespace did not record that it was established as requested."
                .to_owned(),
        );
    }
    if !unrelated_before.is_empty() {
        warnings.push("Potential unrelated processes existed before replay.".to_owned());
    }
    if !unrelated_after.is_empty() {
        warnings
            .push("Processes outside the controller ancestry remained after replay.".to_owned());
    }
    if !location_stable {
        warnings.push(
            "The controller or measured command changed cgroup scope during replay.".to_owned(),
        );
    }
    if !allocation_stable {
        warnings.push("The CPU allocation changed during replay.".to_owned());
    }
    if config.strace_mode != "none" {
        warnings.push("This run includes strace overhead.".to_owned());
    }
    if !config.exclusive {
        warnings.push("Container exclusivity was not asserted; measurements are diagnostic rather than approved for comparison.".to_owned());
    }
    if controlled.cancellation_requested {
        warnings.push(
            "The measured replay was cancelled; measurements are diagnostic rather than approved for comparison."
                .to_owned(),
        );
    }
    if !scope_observation.cgroup_filesystem_read_only {
        warnings.push(
            "The cgroup-v2 filesystem was writable; immutable current-container scope was not established."
                .to_owned(),
        );
    }
    if !scope_observation_complete {
        warnings.push(
            "Measured-window process and cgroup scope observation was incomplete.".to_owned(),
        );
    }
    if !observed_unrelated.is_empty() {
        warnings.push(
            "A process outside the controller or measured-command ancestry was observed during replay."
                .to_owned(),
        );
    }
    if !observed_transient.is_empty() {
        warnings.push(format!(
            "{} process(es) in scope exited before their ancestry could be read (lifetimes shorter than the {}ms sampling interval); they are reported as transient and do not affect validity.",
            observed_transient.len(),
            SCOPE_OBSERVATION_INTERVAL.as_millis(),
        ));
    }

    let task_environment = json!({
        "unset_variables": config.unset_environment,
        "overridden_variables": config.environment.iter().filter_map(|value| value.split_once('=').map(|(key, _)| key)).collect::<Vec<_>>(),
    });
    let pid_namespace = json!({
        "requested": config.pid_namespace.as_str(),
        "mode": if launch.is_some() { "created" } else { "container" },
        "container_shares_node_process_list": shares_node_process_list,
        "launcher": launch.as_ref().map(|launch| launch.flavor),
        "established": namespace_established,
        "hidden_paths": config.hide_paths,
        "evidence": namespace_evidence.clone().flatten(),
    });
    let not_applicable = |value: bool| {
        if cgroup_scope {
            json!(value)
        } else {
            Value::Null
        }
    };
    let measurement_validity = json!({
        "valid_for_wall_time_reporting": valid_for_wall_time,
        "valid_for_average_cpu_reporting": valid,
        "cpu_accounting": scope.cpu_accounting(),
        "cpu_accounting_unavailable_reason": scope.unavailable_reason(),
        "cancelled": controlled.cancellation_requested,
        "requires_exclusive_single_task_container": true,
        "exclusive_single_task_container_asserted": config.exclusive,
        "pid_namespace": pid_namespace,
        "cgroup_path_stable": not_applicable(location_stable),
        "cgroup_path_stable_at_endpoints": not_applicable(endpoint_location_stable),
        "controller_cgroup_path_stable_during_replay": not_applicable(scope_observation.cgroup_path_stable),
        "measured_command_cgroup_path_stable_during_replay": not_applicable(scope_observation.command_membership_stable),
        "cgroup_filesystem_read_only": not_applicable(scope_observation.cgroup_filesystem_read_only),
        "allocation_stable": allocation_stable,
        "scope_observation_complete": scope_observation_complete,
        "scope_observation_covers_measured_window": scope_observation_covers_window,
        "potential_unrelated_processes_before": process_details(&unrelated_before),
        "processes_outside_controller_or_command_ancestry_during": observed_unrelated,
        "transient_unattributed_processes_during": observed_transient,
        "processes_outside_controller_ancestry_after": process_details(&unrelated_after),
        "scope_observation": {
            "method": scope.method(),
            "procfs_scope": scope_observation.procfs_report(),
            "orphan_adoption": if config.adopt_orphans { "measured-command-child-subreaper" } else { "off" },
            "absence_between_samples_proven": false,
            "external_injector_excluded_by_assertion_not_observation": true,
            "requested_interval_ns": SCOPE_OBSERVATION_INTERVAL.as_nanos(),
            "sample_count": scope_observation.samples,
            "first_sample_ns": scope_observation.first_sample_ns,
            "last_sample_ns": scope_observation.last_sample_ns,
            "maximum_sample_gap_ns": scope_observation.maximum_sample_gap_ns,
            "observed_membership_paths": scope_observation.observed_membership_paths,
            "errors": scope_observation.errors,
        },
    });
    let counter = |delta: &BTreeMap<String, u64>, key: &str| delta.get(key).copied().unwrap_or(0);
    let mut cpu = json!({
        "method": if delta.is_some() { "current-container-cgroup-v2-cpu.stat" } else { "reaped-process-rusage" },
        "scope_path": scope.location().map(|location| &location.path),
        "wall_sec": rounded(wall_sec, 9),
        "usage_sec": rounded(usage_sec, 9),
        "user_sec": rounded(delta.as_ref().map_or(reaped.user_sec, |delta| counter(delta, "user_usec") as f64 / 1_000_000.0), 9),
        "system_sec": rounded(delta.as_ref().map_or(reaped.system_sec, |delta| counter(delta, "system_usec") as f64 / 1_000_000.0), 9),
        "average_logical_cores_used": rounded(average_cores, 9),
        "allocated_logical_cpus": capacity.map(numeric).unwrap_or(Value::Null),
        "allocated_cpu_source": capacity_source,
        "effective_logical_cpu_ids": effective_cpu_ids,
        "effective_logical_cpu_count": if effective_cpu_ids.is_empty() { Value::Null } else { json!(effective_cpu_ids.len()) },
        "cgroup_cpuset": allocation_before.cpuset,
        "cgroup_cpuset_logical_cpu_ids": allocation_before.cpuset_ids,
        "process_affinity_logical_cpu_ids": allocation_before.affinity_ids,
        "enforced_logical_cpu_limit": allocation_before.quota_cores.map(numeric).unwrap_or(Value::Null),
        "enforced_cpu_limit_source": if allocation_before.quota_cores.is_some() { json!("cgroup-v2-cpu.max") } else { Value::Null },
        "cpu_max": allocation_before.cpu_max,
        "cpu_max_hierarchy": allocation_before.cpu_max_hierarchy,
        "utilization_fraction_of_allocation": utilization.map(|value| numeric(rounded(value, 9))).unwrap_or(Value::Null),
        "utilization_percent_of_allocation": utilization.map(|value| numeric(rounded(value * 100.0, 6))).unwrap_or(Value::Null),
        "throttling": delta.as_ref().map(|delta| json!({
            "periods": counter(delta, "nr_periods"),
            "throttled_periods": counter(delta, "nr_throttled"),
            "throttled_sec": rounded(counter(delta, "throttled_usec") as f64 / 1_000_000.0, 9),
            "burst_count": counter(delta, "nr_bursts"),
            "burst_sec": rounded(counter(delta, "burst_usec") as f64 / 1_000_000.0, 9),
        })),
        "raw_cpu_stat_delta": delta,
        "snapshot_read_duration_ns": cpu_stat_before.as_ref().zip(cpu_stat_after.as_ref()).map(|(before, after)| json!({"before": before.read_duration_ns, "after": after.read_duration_ns})),
    });
    if delta.is_some() {
        cpu["reaped_process_cpu"] = json!({
            "usage_sec": rounded(reaped.total(), 9),
            "user_sec": rounded(reaped.user_sec, 9),
            "system_sec": rounded(reaped.system_sec, 9),
        });
    }
    let report = json!({
        "schema_version": "container-command-profile.v1",
        "runtime": "current",
        "scope": "current-container",
        "image": Value::Null,
        "image_identity": Value::Null,
        "container": Value::Null,
        "environment_identity": identity,
        "task_environment": task_environment,
        "measurement_validity": measurement_validity,
        "command": config.command,
        "prepare_command": config.prepare_command,
        "shell": config.shell,
        "strace": {
            "mode": config.strace_mode,
            "log_path": if config.output_dir.join("process.strace.log").is_file() { json!(config.output_dir.join("process.strace.log")) } else { Value::Null },
            "string_limit": config.string_limit,
        },
        "command_exit_code": exit_code(output.status),
        "runtime_returncode": exit_code(output.status),
        "docker_returncode": Value::Null,
        "cancellation": {
            "requested": controlled.cancellation_requested,
            "sent_sigterm_to_owned_command_group": controlled.sent_sigterm,
            "sent_sigkill_to_owned_command_group": controlled.sent_sigkill,
        },
        "cpu": cpu,
        "warning": warnings.join(" "),
    });
    let environment_report = json!({
        "environment_identity": report["environment_identity"],
        "task_environment": report["task_environment"],
        "pid_namespace": report["measurement_validity"]["pid_namespace"],
        "allocation_before": allocation_before,
        "allocation_after": allocation_after,
        "pids_before": process_details(&pids_before),
        "pids_after": process_details(&pids_after),
        "scope_observation": report["measurement_validity"]["scope_observation"],
        "processes_outside_controller_or_command_ancestry_during": report["measurement_validity"]["processes_outside_controller_or_command_ancestry_during"],
        "transient_unattributed_processes_during": report["measurement_validity"]["transient_unattributed_processes_during"],
    });
    write_json(
        &config.output_dir.join("current_environment.json"),
        &environment_report,
    )?;
    write_json(&config.output_dir.join("profile_report.json"), &report)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tempfile::{tempdir, NamedTempFile};

    fn fake_mount() -> (tempfile::TempDir, CgroupV2Location) {
        let directory = tempdir().unwrap();
        let cgroup = directory.path().join("cgroup");
        fs::create_dir(&cgroup).unwrap();
        fs::write(cgroup.join("cpu.stat"), "usage_usec 10\n").unwrap();
        fs::write(
            cgroup.join("cgroup.procs"),
            format!("{}\n", std::process::id()),
        )
        .unwrap();
        let location = CgroupV2Location {
            mount_point: cgroup.clone(),
            mount_root: "/".to_owned(),
            membership_path: "/".to_owned(),
            path: cgroup,
        };
        (directory, location)
    }

    fn fake_proc_cgroup_files(
        directory: &Path,
        mount: &Path,
        membership_value: &str,
    ) -> (PathBuf, PathBuf) {
        let membership = directory.join("membership");
        fs::write(&membership, format!("0::{membership_value}\n")).unwrap();
        let mountinfo = directory.join("mountinfo");
        fs::write(
            &mountinfo,
            format!("29 23 0:26 / {} rw - cgroup2 cgroup rw\n", mount.display()),
        )
        .unwrap();
        (membership, mountinfo)
    }

    fn test_config(directory: &Path, command: impl Into<String>) -> CurrentProfileConfig {
        CurrentProfileConfig {
            command: command.into(),
            prepare_command: None,
            output_dir: directory.join("profile"),
            workdir: directory.to_path_buf(),
            shell: "/bin/bash".to_owned(),
            environment: Vec::new(),
            unset_environment: Vec::new(),
            strace_mode: "none".to_owned(),
            string_limit: 4096,
            allocated_cpus: None,
            exclusive: true,
            adopt_orphans: true,
            pid_namespace: PidNamespaceRequest::Container,
            hide_paths: Vec::new(),
        }
    }

    #[test]
    fn process_running_tells_an_exited_unreaped_process_from_a_running_one() {
        assert!(process_running(std::process::id()));
        assert!(!process_running(u32::MAX));
        let mut child = Command::new("true").spawn().unwrap();
        let pid = child.id();
        let deadline = Instant::now() + Duration::from_secs(5);
        while process_running(pid) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            process_exists(Path::new(PROC_ROOT), pid),
            "an unreaped child keeps its /proc entry"
        );
        assert!(!process_running(pid));
        child.wait().unwrap();
    }

    #[test]
    fn resolves_private_and_host_relative_cgroup_namespaces() {
        let directory = tempdir().unwrap();
        let mount = directory.path().join("cgroup");
        fs::create_dir(&mount).unwrap();
        fs::write(mount.join("cpu.stat"), "usage_usec 0\n").unwrap();
        fs::write(mount.join("cgroup.procs"), "1\n").unwrap();
        let membership = directory.path().join("membership");
        fs::write(&membership, "0::/\n").unwrap();
        let mountinfo = directory.path().join("mountinfo");
        fs::write(
            &mountinfo,
            format!(
                "29 23 0:26 / {} rw,nosuid,nodev,noexec,relatime - cgroup2 cgroup rw\n",
                mount.display()
            ),
        )
        .unwrap();
        assert_eq!(
            resolve_current_cgroup_from(&membership, &mountinfo)
                .unwrap()
                .path,
            mount
        );

        let child = directory.path().join("other").join("container");
        fs::create_dir_all(&child).unwrap();
        fs::write(child.join("cpu.stat"), "usage_usec 0\n").unwrap();
        fs::write(child.join("cgroup.procs"), "1\n").unwrap();
        fs::write(&membership, "0::/kubepods/pod/container\n").unwrap();
        fs::write(
            &mountinfo,
            format!(
                "29 23 0:26 /kubepods/pod {} rw - cgroup2 cgroup rw\n",
                directory.path().join("other").display()
            ),
        )
        .unwrap();
        assert_eq!(
            resolve_current_cgroup_from(&membership, &mountinfo)
                .unwrap()
                .path,
            child
        );
    }

    #[test]
    fn cpu_max_and_timed_snapshot_contracts() {
        assert_eq!(parse_cpu_max(Some("100000 100000")).unwrap(), Some(1.0));
        assert_eq!(parse_cpu_max(Some("250000 100000")).unwrap(), Some(2.5));
        assert_eq!(parse_cpu_max(Some("max 100000")).unwrap(), None);
        let mut file = NamedTempFile::new().unwrap();
        writeln!(file, "usage_usec 10").unwrap();
        let mut times = [100_u64, 200].into_iter();
        let snapshot = read_timed_cpu_stat_with(file.path(), || times.next().unwrap()).unwrap();
        assert_eq!(snapshot.stats["usage_usec"], 10);
        assert_eq!(snapshot.at_ns, 150);
        assert_eq!(snapshot.read_duration_ns, 100);
    }

    #[test]
    fn allocation_uses_tightest_visible_ancestor_quota() {
        let directory = tempdir().unwrap();
        let mount = directory.path().join("cgroup");
        let child = mount.join("child");
        fs::create_dir_all(&child).unwrap();
        fs::write(mount.join("cpu.max"), "200000 100000\n").unwrap();
        fs::write(child.join("cpu.max"), "max 100000\n").unwrap();
        fs::write(child.join("cpuset.cpus.effective"), "0-3\n").unwrap();
        let allocation = read_allocation_state_with_affinity(
            &CgroupV2Location {
                mount_point: mount,
                mount_root: "/".to_owned(),
                membership_path: "/child".to_owned(),
                path: child,
            },
            vec![0, 1, 2, 3],
        )
        .unwrap();
        assert_eq!(allocation.cpu_max.as_deref(), Some("max 100000"));
        assert_eq!(allocation.quota_cores, Some(2.0));
        let (capacity, source, ids) = capacity(&allocation, None);
        assert_eq!(capacity, Some(2.0));
        assert_eq!(source.as_deref(), Some("cgroup-v2-cpu.max+cpuset+affinity"));
        assert_eq!(ids, vec![0, 1, 2, 3]);
    }

    #[test]
    fn invalid_process_ids_and_descendant_read_failures_fail_closed() {
        let (_directory, location) = fake_mount();
        fs::write(location.path.join("cgroup.procs"), "not-a-pid\n").unwrap();
        assert!(cgroup_pids(&location.path)
            .unwrap_err()
            .to_string()
            .contains("invalid process ID"));
    }

    #[test]
    fn scope_observer_reports_a_vanished_pid_as_transient_not_unrelated() {
        const IMPOSSIBLE_LINUX_PID: u32 = 4_000_000_000;

        let (directory, location) = fake_mount();
        let (membership, mountinfo) =
            fake_proc_cgroup_files(directory.path(), &location.mount_point, "/");
        let scope = Scope::Cgroup(location.clone());
        let mut observation = ScopeObservation::new(&scope, &membership, &mountinfo);

        observation.sample(None);
        fs::write(
            location.path.join("cgroup.procs"),
            format!("{}\n{IMPOSSIBLE_LINUX_PID}\n", std::process::id()),
        )
        .unwrap();
        observation.sample(None);
        fs::write(
            location.path.join("cgroup.procs"),
            format!("{}\n", std::process::id()),
        )
        .unwrap();
        observation.sample(None);

        assert_eq!(
            cgroup_pids(&location.path).unwrap(),
            vec![std::process::id()]
        );
        assert!(observation.observed_unrelated.is_empty());
        assert_eq!(
            observation.observed_transient_pids(),
            vec![IMPOSSIBLE_LINUX_PID]
        );
    }

    #[test]
    fn scope_observer_flags_a_live_process_outside_the_command_tree_by_name() {
        let (directory, location) = fake_mount();
        let (membership, mountinfo) =
            fake_proc_cgroup_files(directory.path(), &location.mount_point, "/");
        let scope = Scope::Cgroup(location.clone());
        let mut observation = ScopeObservation::new(&scope, &membership, &mountinfo);
        let mut bystander = Command::new("sleep").arg("30").spawn().unwrap();

        fs::write(
            location.path.join("cgroup.procs"),
            format!("{}\n{}\n", std::process::id(), bystander.id()),
        )
        .unwrap();
        // Not a descendant of the (fictitious) command root.
        observation.sample(Some(4_000_000_000));
        bystander.kill().unwrap();
        bystander.wait().unwrap();

        assert!(observation.observed_transient.is_empty());
        let (name, chain) = observation.observed_unrelated.get(&bystander.id()).unwrap();
        assert_eq!(name, &Some("sleep".to_owned()));
        assert_eq!(chain.first(), Some(&bystander.id()));
    }

    #[test]
    fn scope_observer_accepts_descendants_of_the_command_root() {
        let (directory, location) = fake_mount();
        let (membership, mountinfo) =
            fake_proc_cgroup_files(directory.path(), &location.mount_point, "/");
        let scope = Scope::Cgroup(location.clone());
        let mut observation = ScopeObservation::new(&scope, &membership, &mountinfo);
        let mut helper = Command::new("sleep").arg("30").spawn().unwrap();

        fs::write(
            location.path.join("cgroup.procs"),
            format!("{}\n{}\n", std::process::id(), helper.id()),
        )
        .unwrap();
        observation.sample(Some(std::process::id()));
        helper.kill().unwrap();
        helper.wait().unwrap();

        assert!(observation.observed_unrelated.is_empty());
        assert!(observation.observed_transient.is_empty());
    }

    #[test]
    fn classify_ancestry_distinguishes_descendant_unrelated_and_vanished() {
        let proc_root = Path::new(PROC_ROOT);
        let mut child = Command::new("sleep").arg("30").spawn().unwrap();
        assert_eq!(
            classify_ancestry(proc_root, child.id(), Some(std::process::id())).0,
            Ancestry::Descendant
        );
        let (ancestry, chain) = classify_ancestry(proc_root, child.id(), Some(4_000_000_000));
        assert_eq!(ancestry, Ancestry::Unrelated);
        assert_eq!(chain.first(), Some(&child.id()));
        assert!(chain.contains(&std::process::id()));
        assert_eq!(
            classify_ancestry(proc_root, child.id(), None).0,
            Ancestry::Unrelated
        );
        child.kill().unwrap();
        child.wait().unwrap();
        assert_eq!(
            classify_ancestry(proc_root, 4_000_000_000, Some(std::process::id())).0,
            Ancestry::Vanished
        );
    }

    #[test]
    fn an_ancestor_exiting_mid_walk_does_not_make_a_live_process_unrelated() {
        // 30 -> 20 -> 10 (root); 20 exits mid-walk and 30 is reparented to the root.
        let walks = std::cell::Cell::new(0);
        let parent_of = |pid: u32| match pid {
            30 if walks.get() == 0 => {
                walks.set(1);
                Some(20)
            }
            30 => Some(10),
            _ => None,
        };
        assert_eq!(
            classify_ancestry_with(30, Some(10), parent_of, |_| true).0,
            Ancestry::Descendant
        );

        assert_eq!(
            classify_ancestry_with(30, Some(10), |pid| (pid == 30).then_some(20), |_| true).0,
            Ancestry::Vanished
        );

        let (ancestry, chain) = classify_ancestry_with(
            30,
            Some(10),
            |pid| match pid {
                30 => Some(1),
                1 => Some(0),
                _ => None,
            },
            |_| true,
        );
        assert_eq!(ancestry, Ancestry::Unrelated);
        assert_eq!(chain, vec![30, 1]);
    }

    #[test]
    fn scope_observer_retains_a_transient_controller_cgroup_migration() {
        let (directory, location) = fake_mount();
        let migrated = location.mount_point.join("migrated");
        fs::create_dir(&migrated).unwrap();
        fs::write(migrated.join("cpu.stat"), "usage_usec 10\n").unwrap();
        fs::write(
            migrated.join("cgroup.procs"),
            format!("{}\n", std::process::id()),
        )
        .unwrap();
        let (membership, mountinfo) =
            fake_proc_cgroup_files(directory.path(), &location.mount_point, "/");
        let scope = Scope::Cgroup(location.clone());
        let mut observation = ScopeObservation::new(&scope, &membership, &mountinfo);

        observation.sample(None);
        fs::write(&membership, "0::/migrated\n").unwrap();
        observation.sample(None);
        fs::write(&membership, "0::/\n").unwrap();
        observation.sample(None);

        assert!(!observation.cgroup_path_stable);
        assert_eq!(
            observation
                .observed_membership_paths
                .into_iter()
                .collect::<Vec<_>>(),
            vec!["/".to_owned(), "/migrated".to_owned()]
        );
    }

    #[test]
    fn writable_cgroup_filesystem_is_rejected_by_the_validity_gate() {
        let (directory, location) = fake_mount();
        let (_, mountinfo) = fake_proc_cgroup_files(directory.path(), &location.mount_point, "/");
        assert!(!cgroup_filesystem_read_only(&location.mount_point).unwrap());
        assert!(!visible_cgroup_filesystems_read_only(&mountinfo).unwrap());
    }

    #[test]
    fn environment_overrides_and_unsets_without_leaking_values_to_summary() {
        let environment = command_environment(
            &["TASKTRACE_CURRENT_TEST=task".to_owned()],
            &["VIRTUAL_ENV".to_owned()],
        )
        .unwrap();
        assert_eq!(
            environment.get(OsStr::new("TASKTRACE_CURRENT_TEST")),
            Some(&OsString::from("task"))
        );
        assert!(!environment.contains_key(OsStr::new("VIRTUAL_ENV")));
    }

    #[test]
    fn controller_environment_sanitizer_preserves_unrelated_task_paths() {
        let directory = tempdir().unwrap();
        let controller = directory.path().join("controller");
        let virtualenv = controller.join(".venv");
        let executable = virtualenv.join("bin/tasktrace");
        fs::create_dir_all(executable.parent().unwrap()).unwrap();
        fs::write(&executable, b"binary").unwrap();
        let task_python = directory.path().join("task-python");
        fs::create_dir(&task_python).unwrap();
        let mut values = BTreeMap::new();
        values.insert(
            "PATH".to_owned(),
            format!("{}:/usr/bin:/bin", virtualenv.join("bin").display()),
        );
        values.insert(
            "PYTHONPATH".to_owned(),
            format!("{}:{}", controller.display(), task_python.display()),
        );
        values.insert("VIRTUAL_ENV".to_owned(), virtualenv.display().to_string());
        values.insert("VIRTUAL_ENV_PROMPT".to_owned(), "controller".to_owned());
        values.insert("UV_RUN_RECURSION_DEPTH".to_owned(), "1".to_owned());

        let sanitized = sanitized_controller_environment_from(
            &values,
            &executable,
            Some(&controller),
            directory.path(),
        )
        .unwrap();
        assert_eq!(
            sanitized.assignments,
            vec![
                "PATH=/usr/bin:/bin".to_owned(),
                format!("PYTHONPATH={}", task_python.display()),
            ]
        );
        assert_eq!(
            sanitized.unset_names,
            [
                "PYTHONPATH",
                "UV_RUN_RECURSION_DEPTH",
                "VIRTUAL_ENV",
                "VIRTUAL_ENV_PROMPT",
            ]
        );
    }

    #[test]
    fn controlled_command_cancellation_terminates_only_its_owned_process_group() {
        let directory = tempdir().unwrap();
        let config = CurrentProfileConfig {
            adopt_orphans: false,
            ..test_config(directory.path(), "sleep 30")
        };
        fs::create_dir(&config.output_dir).unwrap();
        let environment = command_environment(&[], &[]).unwrap();
        let polls = AtomicUsize::new(0);
        let cancel = || polls.fetch_add(1, Ordering::SeqCst) >= 2;
        let result = execute_controlled_command(
            configured_command(&config, &environment, None).unwrap(),
            Some(&cancel),
            None,
        )
        .unwrap();
        assert!(result.cancellation_requested);
        assert!(result.sent_sigterm);
        assert!(!result.sent_sigkill);
        assert_eq!(result.output.status.signal(), Some(libc::SIGTERM));
        assert!(result.output.stdout.is_empty());
        assert!(result.output.stderr.is_empty());
    }

    #[test]
    fn current_profile_runs_one_command_and_retains_raw_cpu_math() {
        let directory = tempdir().unwrap();
        let cgroup = directory.path().join("cgroup");
        fs::create_dir(&cgroup).unwrap();
        fs::write(
            cgroup.join("cpu.stat"),
            "usage_usec 1000000\nuser_usec 600000\nsystem_usec 400000\nnr_periods 10\nnr_throttled 1\nthrottled_usec 100000\n",
        )
        .unwrap();
        fs::write(
            cgroup.join("cgroup.procs"),
            format!("{}\n", std::process::id()),
        )
        .unwrap();
        fs::write(cgroup.join("cpu.max"), "100000 100000\n").unwrap();
        let affinity = process_affinity().unwrap();
        fs::write(
            cgroup.join("cpuset.cpus.effective"),
            affinity
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(","),
        )
        .unwrap();
        let membership = directory.path().join("membership");
        fs::write(&membership, "0::/\n").unwrap();
        let mountinfo = directory.path().join("mountinfo");
        fs::write(
            &mountinfo,
            format!("29 23 0:26 / {} rw - cgroup2 cgroup rw\n", cgroup.display()),
        )
        .unwrap();
        let after = "usage_usec 3000000\\nuser_usec 2100000\\nsystem_usec 900000\\nnr_periods 30\\nnr_throttled 6\\nthrottled_usec 1600000\\n";
        let config = test_config(
            directory.path(),
            format!("printf '{after}' > {}", cgroup.join("cpu.stat").display()),
        );

        let fake_proc = directory.path().join("proc");
        fs::create_dir(&fake_proc).unwrap();
        let report =
            run_current_profile_from(&config, &membership, &mountinfo, &fake_proc, None).unwrap();
        assert_eq!(report["runtime"], "current");
        assert_eq!(report["scope"], "current-container");
        assert_eq!(report["cpu"]["usage_sec"], 2.0);
        assert_eq!(report["cpu"]["throttling"]["throttled_periods"], 5);
        assert!(report["cpu"]["reaped_process_cpu"]["usage_sec"].is_number());
        assert_eq!(
            report["measurement_validity"]["valid_for_average_cpu_reporting"],
            false
        );
        assert_eq!(
            report["measurement_validity"]["cgroup_filesystem_read_only"],
            false
        );
        assert!(config.output_dir.join("cpu.stat.before").is_file());
        assert!(config.output_dir.join("cpu.stat.after").is_file());
        assert!(config.output_dir.join("current_environment.json").is_file());
        assert!(config.output_dir.join("profile_report.json").is_file());
        assert_eq!(
            report["measurement_validity"]["scope_observation"]["orphan_adoption"],
            "measured-command-child-subreaper"
        );
    }

    /// Runs a measured command whose child backgrounds a helper and exits, orphaning it, and returns
    /// (measured shell pid, helper's parent pid after orphaning).
    fn orphaned_helper_parent(adopt_orphans: bool) -> (String, String) {
        let directory = tempdir().unwrap();
        let config = CurrentProfileConfig {
            adopt_orphans,
            ..test_config(
                directory.path(),
                "helper=$(sh -c 'sleep 5 >/dev/null 2>&1 & echo $!'); sleep 0.3; \
                 echo \"$$ $(cut -d' ' -f4 /proc/$helper/stat)\"; kill $helper",
            )
        };
        let environment = command_environment(&[], &[]).unwrap();
        let result = execute_controlled_command(
            configured_command(&config, &environment, None).unwrap(),
            None,
            None,
        )
        .unwrap();
        let stdout = String::from_utf8(result.output.stdout).unwrap();
        let fields: Vec<&str> = stdout.split_whitespace().collect();
        assert_eq!(fields.len(), 2, "unexpected measured output {stdout:?}");
        (fields[0].to_owned(), fields[1].to_owned())
    }

    #[test]
    fn measured_command_adopts_helpers_its_children_orphan() {
        let (shell, helper_parent) = orphaned_helper_parent(true);
        assert_eq!(
            helper_parent, shell,
            "the orphaned helper must be reparented to the measured command"
        );
    }

    #[test]
    fn without_adoption_orphaned_helpers_leave_the_measured_tree() {
        let (shell, helper_parent) = orphaned_helper_parent(false);
        assert_ne!(helper_parent, shell);
    }

    #[test]
    fn kernel_threads_reveal_the_nodes_process_list() {
        let directory = tempdir().unwrap();
        let proc_root = directory.path();
        assert!(!node_process_list_visible(proc_root));
        fs::create_dir(proc_root.join("2")).unwrap();
        fs::write(
            proc_root.join("2/stat"),
            "2 (sleep) S 1 2 2 0 -1 4194560 100 0 0 0",
        )
        .unwrap();
        assert!(!node_process_list_visible(proc_root));
        fs::write(
            proc_root.join("2/stat"),
            "2 (kthreadd) S 0 0 0 0 -1 2129984 0 0 0 0",
        )
        .unwrap();
        assert!(node_process_list_visible(proc_root));
    }

    #[test]
    fn the_pid_namespace_request_resolves_against_the_visible_process_list() {
        use PidNamespaceRequest::{Auto, Container, New};
        for (request, shares_node_process_list, creates) in [
            (Auto, true, true),
            (Auto, false, false),
            (New, false, true),
            (Container, false, false),
        ] {
            assert_eq!(
                resolve_pid_namespace(request, shares_node_process_list).unwrap(),
                creates,
                "{request:?}, shares the node's process list: {shares_node_process_list}"
            );
        }
        let error = resolve_pid_namespace(Container, true)
            .unwrap_err()
            .to_string();
        assert!(error.contains("shares the node's process list"), "{error}");
        for value in ["auto", "new", "container"] {
            assert_eq!(PidNamespaceRequest::parse(value).unwrap().as_str(), value);
        }
        assert_eq!(PidNamespaceRequest::parse("host"), None);
    }

    #[test]
    fn cgroup_accounting_is_unavailable_on_cgroup_v1_and_in_a_created_namespace() {
        let directory = tempdir().unwrap();
        let v1 = directory.path().join("v1");
        fs::write(&v1, "13:freezer:/\n2:cpu,cpuacct:/\n1:name=systemd:/\n").unwrap();
        let mountinfo = directory.path().join("mountinfo");
        fs::write(&mountinfo, "").unwrap();
        let proc_root = directory.path();
        let scope = resolve_scope(&v1, &mountinfo, proc_root, false).unwrap();
        assert_eq!(scope.cpu_accounting(), "reaped-processes");
        assert_eq!(scope.unavailable_reason(), Some(CGROUP_V1_REASON));

        let cgroup = directory.path().join("cgroup");
        fs::create_dir(&cgroup).unwrap();
        fs::write(cgroup.join("cpu.stat"), "usage_usec 1\n").unwrap();
        fs::write(cgroup.join("cgroup.procs"), "").unwrap();
        let v2 = directory.path().join("v2");
        fs::write(&v2, "0::/\n").unwrap();
        fs::write(
            &mountinfo,
            format!("29 23 0:26 / {} rw - cgroup2 cgroup rw\n", cgroup.display()),
        )
        .unwrap();
        let created = resolve_scope(&v2, &mountinfo, proc_root, true).unwrap();
        assert_eq!(created.unavailable_reason(), Some(CREATED_NAMESPACE_REASON));
        let container = resolve_scope(&v2, &mountinfo, proc_root, false).unwrap();
        assert_eq!(container.cpu_accounting(), "cgroup-v2");
        assert_eq!(container.location().unwrap().path, cgroup);
    }

    #[test]
    fn a_created_namespace_runs_the_measured_command_behind_the_helper() {
        let launch = NamespaceLaunch {
            unshare: ["/usr/bin/unshare", "--pid", "--fork"]
                .map(String::from)
                .to_vec(),
            flavor: "unshare-pid-mount",
            helper: PathBuf::from("/spike/bin/tasktrace"),
            evidence_path: PathBuf::from("/out/container_profile/pid_namespace.json"),
        };
        let command = ["/bin/bash", "-c", "replay"].map(OsString::from);
        let wrapped = launch
            .wrap(&[PathBuf::from("/model")], command.to_vec())
            .unwrap();
        let helper = [
            "/usr/bin/unshare",
            "--pid",
            "--fork",
            "--",
            "/spike/bin/tasktrace",
            NAMESPACE_INTERNAL_COMMAND,
        ]
        .map(OsString::from);
        assert_eq!(wrapped[..helper.len()], helper);
        let (setup, helper_command) = namespace_setup(&wrapped[helper.len()..]).unwrap();
        assert_eq!(
            setup,
            NamespaceSetup {
                evidence_path: launch.evidence_path.clone(),
                hide_paths: vec![PathBuf::from("/model")],
            }
        );
        assert_eq!(helper_command, command);
        assert!(namespace_setup(&wrapped[helper.len()..helper.len() + 1]).is_err());
    }

    #[test]
    fn hidden_directories_must_exist_and_stay_clear_of_what_the_replay_needs() {
        let directory = tempdir().unwrap();
        let model = directory.path().join("model");
        fs::create_dir(&model).unwrap();
        let logs = directory.path().join("logs");
        let output = logs.join("tasktrace");
        fs::create_dir_all(&output).unwrap();
        let file = directory.path().join("file");
        fs::write(&file, "").unwrap();
        let protected = [("profile output directory", output.as_path())];
        validate_hide_paths(&[model], &protected).unwrap();
        for (path, message) in [
            (PathBuf::from("relative"), "must be absolute"),
            (directory.path().join("missing"), "missing"),
            (file, "is not a directory"),
            (PathBuf::from("/"), "cannot hide /"),
            (logs, "overlaps the profile output directory"),
            (output.clone(), "overlaps the profile output directory"),
        ] {
            let error = validate_hide_paths(&[path], &protected)
                .unwrap_err()
                .to_string();
            assert!(error.contains(message), "{error}");
        }
    }

    #[test]
    fn a_created_namespace_flags_processes_that_entered_it_from_outside() {
        let directory = tempdir().unwrap();
        let proc_root = directory.path();
        let process = |pid: u32, ppid: u32, name: &str| {
            fs::create_dir(proc_root.join(pid.to_string())).unwrap();
            fs::write(
                proc_root.join(format!("{pid}/stat")),
                format!("{pid} ({name}) S {ppid} {pid} {pid} 0 -1 0 0 0 0 0"),
            )
            .unwrap();
            fs::write(proc_root.join(format!("{pid}/comm")), format!("{name}\n")).unwrap();
        };
        process(1, 0, "tasktrace");
        process(7, 1, "bash");
        process(9, 7, "python");
        process(12, 0, "intruder");
        let empty = directory.path().join("empty");
        fs::write(&empty, "").unwrap();
        let scope = Scope::Namespace {
            reason: CREATED_NAMESPACE_REASON,
            cgroup_membership: Vec::new(),
        };
        let mut observation = ScopeObservation::new(&scope, &empty, &empty);
        observation.classify(proc_root, procfs_pids(proc_root).unwrap(), Some(1), false);
        let unrelated = observation.observed_unrelated_details();
        assert_eq!(unrelated.len(), 1, "{unrelated:?}");
        assert_eq!(unrelated[0]["pid"], 12);
        assert_eq!(unrelated[0]["name"], "intruder");
    }

    #[test]
    fn without_cgroup_v2_cpu_counts_reaped_processes_and_scope_uses_procfs() {
        let directory = tempdir().unwrap();
        let membership = directory.path().join("membership");
        fs::write(
            &membership,
            "13:freezer:/\n2:cpu,cpuacct:/\n1:name=systemd:/\n",
        )
        .unwrap();
        let mountinfo = directory.path().join("mountinfo");
        fs::write(&mountinfo, "").unwrap();
        let fake_proc = directory.path().join("proc");
        fs::create_dir(&fake_proc).unwrap();
        let config = test_config(
            directory.path(),
            "(i=0; while [ $i -lt 200000 ]; do i=$((i + 1)); done)",
        );
        let report =
            run_current_profile_from(&config, &membership, &mountinfo, &fake_proc, None).unwrap();
        let validity = &report["measurement_validity"];
        assert_eq!(validity["cpu_accounting"], "reaped-processes");
        assert_eq!(validity["valid_for_average_cpu_reporting"], false);
        assert_eq!(
            validity["valid_for_wall_time_reporting"], true,
            "{validity}"
        );
        assert_eq!(validity["pid_namespace"]["mode"], "container");
        assert_eq!(validity["cgroup_filesystem_read_only"], Value::Null);
        assert_eq!(
            validity["scope_observation"]["method"],
            "in-window-container-procfs-polling"
        );
        let cpu = &report["cpu"];
        assert_eq!(cpu["method"], "reaped-process-rusage");
        assert!(cpu["user_sec"].as_f64().unwrap() > 0.05, "{cpu}");
        let usage = cpu["usage_sec"].as_f64().unwrap();
        let parts = cpu["user_sec"].as_f64().unwrap() + cpu["system_sec"].as_f64().unwrap();
        assert!((usage - parts).abs() < 1e-6, "{cpu}");
        assert!(
            cpu["average_logical_cores_used"].as_f64().unwrap() > 0.0,
            "{cpu}"
        );
        assert!(cpu["wall_sec"].as_f64().unwrap() > 0.0);
        assert_eq!(
            cpu.as_object().unwrap().keys().collect::<Vec<_>>(),
            [
                "method",
                "scope_path",
                "wall_sec",
                "usage_sec",
                "user_sec",
                "system_sec",
                "average_logical_cores_used",
                "allocated_logical_cpus",
                "allocated_cpu_source",
                "effective_logical_cpu_ids",
                "effective_logical_cpu_count",
                "cgroup_cpuset",
                "cgroup_cpuset_logical_cpu_ids",
                "process_affinity_logical_cpu_ids",
                "enforced_logical_cpu_limit",
                "enforced_cpu_limit_source",
                "cpu_max",
                "cpu_max_hierarchy",
                "utilization_fraction_of_allocation",
                "utilization_percent_of_allocation",
                "throttling",
                "raw_cpu_stat_delta",
                "snapshot_read_duration_ns",
            ]
        );
        for key in [
            "scope_path",
            "cgroup_cpuset",
            "enforced_logical_cpu_limit",
            "enforced_cpu_limit_source",
            "cpu_max",
            "throttling",
            "raw_cpu_stat_delta",
            "snapshot_read_duration_ns",
        ] {
            assert_eq!(cpu[key], Value::Null, "{key}");
        }
        assert_eq!(cpu["cgroup_cpuset_logical_cpu_ids"], json!([]));
        assert_eq!(cpu["cpu_max_hierarchy"], json!([]));
        assert!(!config.output_dir.join("cpu.stat.before").exists());
        assert_eq!(report["environment_identity"]["cgroup_v2"], Value::Null);
        assert_eq!(
            report["environment_identity"]["cgroup_membership"][2],
            "1:name=systemd:/"
        );
    }

    #[test]
    fn a_cancelled_report_holds_neither_validity_gate() {
        for accounting in ["cgroup-v2", REAPED_PROCESSES] {
            let mut report = json!({"measurement_validity": {
                "cpu_accounting": accounting,
                "valid_for_average_cpu_reporting": true,
                "valid_for_wall_time_reporting": true,
            }});
            mark_cancelled(&mut report);
            let validity = &report["measurement_validity"];
            let gate = validity_gate(Some(validity));
            assert_eq!(validity[gate.field], false, "{accounting}: {validity}");
            assert_eq!(validity["cancelled"], true);
            assert_eq!(report["cancellation"]["requested"], true);
        }
    }
}
