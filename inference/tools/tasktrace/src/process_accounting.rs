// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-process exit accounting from an optional AgentScry sidecar.
//!
//! AgentScry is an external, privileged eBPF tracer that TaskTrace does not
//! ship. The caller supplies a reviewed copy. TaskTrace starts it in a
//! privileged Docker sidecar while the profiled container is blocked on its
//! start gate, scoped with `--attribution-root` to the container's first
//! process, and stops it after the command and its descendants finish. The
//! sidecar's CSV becomes one record per process lifetime: the processes it
//! executed, its parent, and the kernel accounting AgentScry reads when the
//! process exits.
//!
//! Replay profiles then assign each process to the replay action during whose
//! window the replay controller forked it, or to the action that owns its
//! fork ancestor. Only fork edges establish ancestry; command text, numeric
//! PIDs, and timing proximity are never used to guess an owner.

use crate::openshell_runtime::shell_quote;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::thread;
use std::time::{Duration, Instant};

pub const PROCESSES_SCHEMA_VERSION: &str = "tasktrace-process-accounting.v1";
pub const ACTIONS_SCHEMA_VERSION: &str = "tasktrace-action-process-accounting.v1";
pub const DIRECTORY: &str = "process_accounting";
pub const PROCESSES_FILE: &str = "processes.json";
pub const ACTIONS_FILE: &str = "action_processes.json";
/// How profile reports name this profiler.
pub const PROFILER_ID: &str = "agentscry-process-accounting";
/// How replay profiles name the per-action assignment of its processes.
pub const ATTRIBUTION_PROFILER_ID: &str = "agentscry-action-attribution";
const RAW_FILE: &str = "agentscry_raw.csv";
const CAPTURE_FILE: &str = "agentscry_capture.json";
const STDERR_FILE: &str = "agentscry.stderr.txt";
const SCRIPTS: [&str; 2] = ["agentscry.py", "asidentity.py"];
/// Where a run keeps the copies of the scripts it executes, under DIRECTORY.
const SCRIPTS_DIRECTORY: &str = "collector";
/// Docker label on every sidecar; its value is the profiled container's first
/// host PID. `docker ps --filter label=tasktrace.agentscry-sidecar` finds one
/// that outlived a killed TaskTrace.
pub const SIDECAR_LABEL: &str = "tasktrace.agentscry-sidecar";
const DEFAULT_PYTHON: &str = "/usr/bin/python3";
const POLL: Duration = Duration::from_millis(50);
/// How long a SIGKILLed sidecar may take to exit before stop() gives up.
const KILL_GRACE: Duration = Duration::from_secs(10);

/// AgentScry flags TaskTrace always passes. `--attribution-metadata` and
/// `--attribution-root` follow; AgentScry rejects `--cores` with them.
/// `--cputime-dev` adds the CPU time of threads still running at exit, which
/// plain `-c` misses; AgentScry falls back to `-c` on kernels that cannot walk
/// a thread group and says so on stderr.
const COLLECTOR_FLAGS: [&str; 9] = [
    "--csv",
    "-t",
    "-C",
    "-e",
    "-c",
    "--cputime-dev",
    "--acct",
    "--max-args",
    "128",
];

/// Exit-time columns written by `-e -c --acct`, in AgentScry's order.
const ACCOUNTING_COLUMNS: [&str; 24] = [
    "USER",
    "SYS",
    "NTHD",
    "WALL",
    "RD_BYTES",
    "WR_BYTES",
    "RCHAR",
    "WCHAR",
    "SYSCR",
    "SYSCW",
    "RSS_PAGES",
    "VM_PAGES",
    "MIN_FLT",
    "MAJ_FLT",
    "NVCSW",
    "NIVCSW",
    "BLKIO_S",
    "SWAPIN_S",
    "FREEPG_S",
    "WPCOPY_S",
    "THRASH_S",
    "THRASH_COUNT",
    "RUNQ_S",
    "RUNQ_COUNT",
];

/// Identity columns added by AgentScry's `--attribution-metadata` mode.
const IDENTITY_COLUMNS: [&str; 9] = [
    "ATTR_EVENT_ID",
    "ATTR_KTIME_NS",
    "ATTR_TGID",
    "ATTR_START_NS",
    "ATTR_PARENT_TGID",
    "ATTR_PARENT_START_NS",
    "ATTR_TID",
    "ATTR_KIND",
    "ATTR_CAPTURE_ID",
];

pub const HELP_LINES: [&str; 5] = [
    "  --agentscry-dir DIR         per-process exit accounting from a privileged",
    "                               AgentScry sidecar (Docker only; host directory",
    "                               holding reviewed agentscry.py and asidentity.py)",
    "  --agentscry-image IMAGE     image whose /usr/sbin/chroot starts the sidecar",
    "  --agentscry-python PATH     host Python with BCC (default /usr/bin/python3)",
];

#[derive(Clone, Debug, PartialEq)]
pub struct AgentScryConfig {
    pub dir: PathBuf,
    pub image: String,
    pub python: String,
}

/// The three `--agentscry-*` options as given on a command line.
#[derive(Clone, Debug, Default)]
pub struct AgentScryArguments {
    pub dir: Option<String>,
    pub image: Option<String>,
    pub python: Option<String>,
}

impl AgentScryArguments {
    pub fn is_empty(&self) -> bool {
        self.dir.is_none() && self.image.is_none() && self.python.is_none()
    }

    pub fn finish(self) -> Result<Option<AgentScryConfig>, String> {
        if self.is_empty() {
            return Ok(None);
        }
        let dir = self
            .dir
            .ok_or("--agentscry-image and --agentscry-python require --agentscry-dir")?;
        let image = self
            .image
            .filter(|image| !image.trim().is_empty())
            .ok_or("--agentscry-dir requires --agentscry-image")?;
        let config = AgentScryConfig {
            dir: PathBuf::from(dir),
            image,
            python: self.python.unwrap_or_else(|| DEFAULT_PYTHON.to_owned()),
        };
        config.validate()?;
        Ok(Some(config))
    }
}

impl AgentScryConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.dir.is_absolute() {
            return Err("--agentscry-dir must be an absolute host path".to_owned());
        }
        if !self.python.starts_with('/') {
            return Err("--agentscry-python must be an absolute host path".to_owned());
        }
        if self.image.starts_with('-') {
            return Err("--agentscry-image must name an image, not a Docker option".to_owned());
        }
        for name in SCRIPTS {
            let path = self.dir.join(name);
            let metadata = fs::symlink_metadata(&path)
                .map_err(|error| format!("AgentScry script {}: {error}", path.display()))?;
            if !metadata.file_type().is_file() {
                return Err(format!(
                    "AgentScry script {} must be a regular file, not a symlink",
                    path.display()
                ));
            }
        }
        Ok(())
    }

    /// Copy the scripts into the run's own directory and hash the copies, so
    /// the digests describe what Python reads even if `--agentscry-dir`
    /// changes afterwards. Python imports from the running script's
    /// directory first; the copies' directory holds nothing else.
    fn copy_scripts(&self, directory: &Path) -> Result<(PathBuf, Value), String> {
        let private = directory.join(SCRIPTS_DIRECTORY);
        fs::create_dir(&private)
            .and_then(|()| fs::set_permissions(&private, fs::Permissions::from_mode(0o755)))
            .map_err(|error| format!("unable to create {}: {error}", private.display()))?;
        let mut digests = Map::new();
        for name in SCRIPTS {
            let copy = private.join(name);
            fs::copy(self.dir.join(name), &copy)
                .and_then(|_| fs::set_permissions(&copy, fs::Permissions::from_mode(0o444)))
                .map_err(|error| format!("unable to copy AgentScry script {name}: {error}"))?;
            digests.insert(name.to_owned(), Value::String(sha256_file(&copy)?));
        }
        Ok((private, Value::Object(digests)))
    }
}

/// The profiled container's monotonic clock as the host sees it, read while
/// the container's first process is still blocked on the start gate.
fn root_clock(root_pid: u32) -> Value {
    json!({
        "kernel_has_time_namespaces": fs::symlink_metadata("/proc/self/ns/time").is_ok(),
        "time_namespace": fs::read_link(format!("/proc/{root_pid}/ns/time"))
            .ok()
            .map(|link| link.to_string_lossy().into_owned()),
        "time_namespace_monotonic_offset_ns": crate::timebase::time_namespace_offsets(
            Path::new(&format!("/proc/{root_pid}/timens_offsets")),
        )
        .map(|(monotonic, _)| monotonic),
    })
}

/// A running AgentScry sidecar. Call [`AgentScrySidecar::stop`] after the
/// measured command and [`AgentScrySidecar::close`] on every exit path.
#[derive(Debug)]
pub struct AgentScrySidecar {
    docker: String,
    name: String,
    directory: PathBuf,
    config: AgentScryConfig,
    image_id: String,
    scripts: Value,
    arguments: Vec<String>,
    root_pid: u32,
    root_clock: Value,
    removed: bool,
}

impl Drop for AgentScrySidecar {
    /// Best effort for a panic or an early return that never reached close():
    /// a privileged container with host-wide probes must not be left running.
    fn drop(&mut self) {
        let _ = self.close();
    }
}

impl AgentScrySidecar {
    /// Start AgentScry and wait until its probes are attached. `root_pid` is
    /// the host PID of the profiled container's first process; it must still
    /// be blocked on the start gate so every workload process is forked after
    /// the probes attach.
    pub fn start(
        docker: &str,
        config: &AgentScryConfig,
        output_dir: &Path,
        root_pid: u32,
        timeout: Duration,
        poll: &mut Poll,
    ) -> Result<Self, String> {
        config.validate()?;
        let directory = output_dir.join(DIRECTORY);
        // Only the caller may write here: the sidecar runs scripts from it.
        fs::create_dir(&directory)
            .and_then(|()| fs::set_permissions(&directory, fs::Permissions::from_mode(0o755)))
            .map_err(|error| {
                format!(
                    "unable to create AgentScry output {}: {error}",
                    directory.display()
                )
            })?;
        let directory = directory
            .canonicalize()
            .map_err(|error| format!("unable to resolve {}: {error}", directory.display()))?;
        let (private, scripts) = config.copy_scripts(&directory)?;
        // -B keeps Python from writing bytecode beside the copies.
        let mut arguments = vec![
            config.python.clone(),
            "-B".to_owned(),
            private.join("agentscry.py").to_string_lossy().into_owned(),
        ];
        arguments.extend(COLLECTOR_FLAGS.iter().map(|flag| (*flag).to_owned()));
        arguments.extend([
            "--attribution-metadata".to_owned(),
            directory.join(CAPTURE_FILE).to_string_lossy().into_owned(),
            "--attribution-root".to_owned(),
            root_pid.to_string(),
        ]);
        let script = format!(
            "exec {} > {} 2> {}",
            arguments
                .iter()
                .map(|argument| shell_quote(argument))
                .collect::<Vec<_>>()
                .join(" "),
            shell_quote(&directory.join(RAW_FILE).to_string_lossy()),
            shell_quote(&directory.join(STDERR_FILE).to_string_lossy()),
        );
        let name = format!("tasktrace-agentscry-{}", random_hex()?);
        let host_directory = directory.to_string_lossy();
        // chroot /host runs the host's Python and BCC against the host kernel.
        // Only the output directory is writable.
        let output = run_polled(
            Command::new(docker)
                .args(["run", "--detach", "--name", &name])
                .args(["--label", &format!("{SIDECAR_LABEL}={root_pid}")])
                .args(["--privileged", "--pid=host", "--cgroupns=host"])
                .args(["--network", "none"])
                .args(["--mount", "type=bind,src=/,dst=/host,readonly"])
                .arg("--mount")
                .arg(format!(
                    "type=bind,src={host_directory},dst=/host{host_directory}"
                ))
                .args(["--entrypoint", "/usr/sbin/chroot", &config.image])
                .args(["/host", "/bin/sh", "-c", &script]),
            poll,
        );
        let mut sidecar = Self {
            docker: docker.to_owned(),
            name,
            directory,
            config: config.clone(),
            image_id: String::new(),
            scripts,
            arguments,
            root_pid,
            root_clock: root_clock(root_pid),
            removed: false,
        };
        match output {
            Ok(output) if output.status.success() => {}
            Ok(output) => {
                let error = format!(
                    "unable to start the AgentScry sidecar: {}",
                    stderr_text(&output)
                );
                return Err(sidecar.fail(error));
            }
            Err(error) => return Err(sidecar.fail(error)),
        }
        match sidecar.running_image_id(poll) {
            Ok(image_id) => sidecar.image_id = image_id,
            Err(error) => return Err(sidecar.fail(error)),
        }
        let deadline = Instant::now() + timeout;
        loop {
            if capture_state(&sidecar.directory)
                .is_some_and(|state| state.get("ready") == Some(&Value::Bool(true)))
            {
                return Ok(sidecar);
            }
            match sidecar.state(poll) {
                Ok((true, _)) => {}
                Ok((false, code)) => {
                    let error = format!(
                        "AgentScry exited with status {code} before attaching its probes: {}",
                        sidecar.stderr_tail()
                    );
                    return Err(sidecar.fail(error));
                }
                Err(error) => return Err(sidecar.fail(error)),
            }
            if let Err(error) = poll() {
                return Err(sidecar.fail(error));
            }
            if Instant::now() >= deadline {
                let error = format!(
                    "AgentScry did not attach within {:.1} s: {}",
                    timeout.as_secs_f64(),
                    sidecar.stderr_tail()
                );
                return Err(sidecar.fail(error));
            }
            thread::sleep(POLL);
        }
    }

    /// Interrupt AgentScry so it detaches, drains its event buffer, and
    /// finalizes its capture metadata, then convert the capture into
    /// `processes.json`. Returns the report section for this profiler.
    pub fn stop(&mut self, timeout: Duration, poll: &mut Poll) -> Result<Value, String> {
        let interrupted = self.docker_polled(&["kill", "--signal", "INT", &self.name], poll);
        let deadline = Instant::now() + timeout;
        let mut forced_at: Option<Instant> = None;
        let mut kill_error = None;
        let exit_code = loop {
            let (running, code) = self.state(poll)?;
            if !running {
                break code;
            }
            match forced_at {
                None if Instant::now() >= deadline => {
                    // A killed collector cannot finalize its metadata, so the
                    // capture is reported incomplete rather than repaired.
                    forced_at = Some(Instant::now());
                    kill_error = self.docker_polled(&["kill", &self.name], poll).err();
                }
                Some(at) if at.elapsed() >= KILL_GRACE.min(timeout) => {
                    // Leave removal to close(), which forces it.
                    let mut error = format!(
                        "AgentScry sidecar {} is still running after SIGINT and SIGKILL",
                        self.name
                    );
                    if let Some(kill_error) = kill_error {
                        let _ = write!(error, " ({kill_error})");
                    }
                    return Err(error);
                }
                _ => {}
            }
            poll()?;
            thread::sleep(POLL);
        };
        self.docker_polled(&["rm", &self.name], poll)?;
        self.removed = true;
        let mut reasons = Vec::new();
        if let Err(error) = interrupted {
            reasons.push(format!(
                "AgentScry was not running when interrupted: {error}"
            ));
        }
        if forced_at.is_some() {
            reasons.push("AgentScry did not drain before the stop timeout".to_owned());
        }
        if exit_code != 0 {
            reasons.push(format!("AgentScry exited with status {exit_code}"));
        }
        let collector = json!({
            "name": "agentscry",
            "image": self.config.image,
            "image_id": self.image_id,
            "python": self.config.python,
            "scripts": self.scripts,
            "arguments": self.arguments,
            "attribution_root_host_pid": self.root_pid,
            "attribution_root_clock": self.root_clock,
            "exit_code": exit_code,
            "privilege": "docker --privileged --pid=host --cgroupns=host",
        });
        Ok(summarize_capture(&self.directory, collector, reasons))
    }

    /// Remove the sidecar if it is still present. Safe to call repeatedly.
    pub fn close(&mut self) -> Result<(), String> {
        if self.removed {
            return Ok(());
        }
        self.docker(&["rm", "--force", &self.name])?;
        self.removed = true;
        Ok(())
    }

    fn fail(&mut self, error: impl Into<String>) -> String {
        let mut error = error.into();
        if let Err(cleanup) = self.close() {
            let _ = write!(error, "; AgentScry cleanup also failed: {cleanup}");
        }
        error
    }

    fn state(&self, poll: &mut Poll) -> Result<(bool, i64), String> {
        let output = self.docker_polled(
            &[
                "inspect",
                "--format",
                "{{.State.Running}} {{.State.ExitCode}}",
                &self.name,
            ],
            poll,
        )?;
        let text = String::from_utf8_lossy(&output.stdout);
        let mut fields = text.split_whitespace();
        let running = fields.next() == Some("true");
        let code = fields
            .next()
            .and_then(|code| code.parse().ok())
            .unwrap_or(-1);
        Ok((running, code))
    }

    /// The immutable ID of the image the sidecar is running, so the report
    /// names what ran rather than whatever a tag points at.
    fn running_image_id(&self, poll: &mut Poll) -> Result<String, String> {
        let output =
            self.docker_polled(&["inspect", "--format", "{{.Image}}", &self.name], poll)?;
        let id = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        if id.starts_with("sha256:") {
            Ok(id)
        } else {
            Err(format!(
                "Docker reported no image ID for the AgentScry sidecar: {id:?}"
            ))
        }
    }

    fn stderr_tail(&self) -> String {
        let text = fs::read_to_string(self.directory.join(STDERR_FILE)).unwrap_or_default();
        let lines: Vec<&str> = text.lines().collect();
        lines[lines.len().saturating_sub(5)..].join(" | ")
    }

    fn docker(&self, arguments: &[&str]) -> Result<Output, String> {
        self.docker_polled(arguments, &mut || Ok(()))
    }

    fn docker_polled(&self, arguments: &[&str], poll: &mut Poll) -> Result<Output, String> {
        let output = run_polled(Command::new(&self.docker).args(arguments), poll)?;
        if output.status.success() {
            Ok(output)
        } else {
            Err(format!(
                "{} {} failed: {}",
                self.docker,
                arguments.first().copied().unwrap_or_default(),
                stderr_text(&output)
            ))
        }
    }
}

/// Called while TaskTrace waits on Docker or AgentScry so the profile's other
/// observers, such as the cgroup memory sampler, keep their sampling cadence.
/// An error aborts the wait.
pub type Poll<'a> = dyn FnMut() -> Result<(), String> + 'a;

/// Run one short Docker command, calling `poll` until it exits.
fn run_polled(command: &mut Command, poll: &mut Poll) -> Result<Output, String> {
    let program = command.get_program().to_string_lossy().into_owned();
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| format!("unable to run {program}: {error}"))?;
    // Docker's replies here are a few lines, well under a pipe's capacity.
    while child
        .try_wait()
        .map_err(|error| format!("unable to wait for {program}: {error}"))?
        .is_none()
    {
        if let Err(error) = poll() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error);
        }
        thread::sleep(Duration::from_millis(10));
    }
    child
        .wait_with_output()
        .map_err(|error| format!("unable to read {program} output: {error}"))
}

fn capture_state(directory: &Path) -> Option<Value> {
    // AgentScry rewrites this file in place; a torn read just means "not yet".
    let text = fs::read_to_string(directory.join(CAPTURE_FILE)).ok()?;
    serde_json::from_str(&text).ok()
}

/// Exit columns the kernel could not supply for this capture, in the lower
/// case `processes.json` uses, each with the reason. AgentScry writes zero in
/// them and says why only on stderr. Delay accounting can also be switched
/// off while the kernel runs (`kernel.task_delayacct`), which AgentScry does
/// not see.
fn unavailable_columns(
    warnings: &[String],
    delay_accounting: Option<&str>,
) -> BTreeMap<String, String> {
    const IO_BYTES: [&str; 2] = ["RD_BYTES", "WR_BYTES"];
    const IO_SYSCALLS: [&str; 4] = ["RCHAR", "WCHAR", "SYSCR", "SYSCW"];
    const DELAYS: [&str; 4] = ["BLKIO_S", "SWAPIN_S", "FREEPG_S", "WPCOPY_S"];
    const THRASHING: [&str; 2] = ["THRASH_S", "THRASH_COUNT"];
    const RUN_QUEUE: [&str; 2] = ["RUNQ_S", "RUNQ_COUNT"];
    let mut unavailable = BTreeMap::new();
    let mut mark = |groups: &[&[&str]], reason: &str| {
        for column in groups.iter().copied().flatten() {
            unavailable
                .entry(column.to_ascii_lowercase())
                .or_insert_with(|| reason.to_owned());
        }
    };
    for warning in warnings {
        let Some(feature) = warning.strip_prefix("agentscry: --acct") else {
            continue;
        };
        if feature.starts_with(" disabled") || feature.starts_with(": accounting columns") {
            // Everything --acct adds after USER, SYS, and NTHD.
            mark(&[&ACCOUNTING_COLUMNS[3..]], warning);
        } else if feature.starts_with(" I/O bytes disabled") {
            // AgentScry reads the syscall counters only when it has the bytes.
            mark(&[&IO_BYTES, &IO_SYSCALLS], warning);
        } else if feature.starts_with(" syscall I/O disabled") {
            mark(&[&IO_SYSCALLS], warning);
        } else if feature.starts_with(" delay accounting disabled") {
            mark(&[&DELAYS, &THRASHING], warning);
        } else if feature.starts_with(" thrashing delay disabled") {
            mark(&[&THRASHING], warning);
        } else if feature.starts_with(" runqueue wait disabled") {
            mark(&[&RUN_QUEUE], warning);
        }
    }
    if delay_accounting.map(str::trim) == Some("0") {
        mark(
            &[&DELAYS, &THRASHING],
            "kernel.task_delayacct is 0: delay accounting is off on this host",
        );
    }
    unavailable
}

/// Replace the zeros AgentScry wrote in unavailable columns with null, and
/// name those columns in the document.
fn blank_unavailable_columns(document: &mut Value, unavailable: &BTreeMap<String, String>) {
    for row in document["processes"].as_array_mut().into_iter().flatten() {
        let Some(exit) = row.get_mut("exit").filter(|exit| exit.is_object()) else {
            continue;
        };
        for column in unavailable.keys() {
            if let Some(value) = exit["accounting"].get_mut(column) {
                *value = Value::Null;
            }
        }
        for (pages, bytes) in [
            ("rss_pages", "peak_rss_bytes"),
            ("vm_pages", "peak_vm_bytes"),
        ] {
            if unavailable.contains_key(pages) {
                exit[bytes] = Value::Null;
            }
        }
    }
    document["unavailable_columns"] = json!(unavailable);
}

/// Build `processes.json` from a stopped capture and return the report
/// section that describes it.
fn summarize_capture(directory: &Path, collector: Value, mut reasons: Vec<String>) -> Value {
    let capture = capture_state(directory).unwrap_or(Value::Null);
    let raw = fs::read(directory.join(RAW_FILE));
    let processes = match (&raw, capture.is_object()) {
        (Ok(raw), true) => build_processes(raw, &capture, page_size()),
        (Err(error), _) => Err(format!("AgentScry CSV is unavailable: {error}")),
        (_, false) => Err("AgentScry capture metadata is missing or unreadable".to_owned()),
    };
    let mut files = Map::new();
    for name in [RAW_FILE, CAPTURE_FILE, STDERR_FILE] {
        if let Ok(digest) = sha256_file(&directory.join(name)) {
            files.insert(name.to_owned(), file_descriptor(name, digest));
        }
    }
    // AgentScry reports kernel features it could not use only as stderr
    // warnings. Without --cputime-dev the CPU columns are plain -c values;
    // an --acct counter it could not read is written as zero.
    let warnings: Vec<String> = fs::read_to_string(directory.join(STDERR_FILE))
        .unwrap_or_default()
        .lines()
        .filter(|line| line.starts_with("agentscry:"))
        .map(str::to_owned)
        .collect();
    let unavailable = unavailable_columns(
        &warnings,
        fs::read_to_string("/proc/sys/kernel/task_delayacct")
            .ok()
            .as_deref(),
    );
    let mut summary = Map::new();
    match processes {
        Ok(mut document) => {
            // processes.json is read on its own, so it carries everything the
            // profile knows about the capture: the container's clock, the
            // columns the kernel could not supply, and a failed sidecar.
            document["attribution_root_clock"] = collector["attribution_root_clock"].clone();
            blank_unavailable_columns(&mut document, &unavailable);
            if let Some(document_reasons) = document["reasons"].as_array() {
                reasons.extend(
                    document_reasons
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned),
                );
            }
            document["valid"] = json!(reasons.is_empty());
            document["reasons"] = json!(reasons);
            let path = directory.join(PROCESSES_FILE);
            match write_json(&path, &document).and_then(|()| sha256_file(&path)) {
                Ok(digest) => {
                    files.insert(
                        PROCESSES_FILE.to_owned(),
                        file_descriptor(PROCESSES_FILE, digest),
                    );
                }
                Err(error) => reasons.push(error),
            }
            for field in ["process_count", "processes_without_exit", "page_size_bytes"] {
                summary.insert(field.to_owned(), document[field].clone());
            }
            summary.insert("exit_cpu_sec".to_owned(), json!(exit_cpu_sec(&document)));
        }
        Err(error) => reasons.push(error),
    }
    summary.insert("collector".to_owned(), collector);
    summary.insert("collector_warnings".to_owned(), json!(warnings));
    summary.insert("unavailable_columns".to_owned(), json!(unavailable));
    summary.insert("capture".to_owned(), capture);
    summary.insert("files".to_owned(), Value::Object(files));
    summary.insert(
        "status".to_owned(),
        Value::String(
            if reasons.is_empty() {
                "valid"
            } else {
                "invalid"
            }
            .to_owned(),
        ),
    );
    summary.insert("reasons".to_owned(), json!(reasons));
    summary.insert(
        "intrusive".to_owned(),
        Value::String(
            "eBPF probes on exec, fork, and exit add a small cost to every traced process"
                .to_owned(),
        ),
    );
    Value::Object(summary)
}

fn file_descriptor(name: &str, sha256: String) -> Value {
    json!({"path": format!("{DIRECTORY}/{name}"), "sha256": sha256})
}

/// One process lifetime: a host TGID plus its group leader's birth time.
type ProcessKey = (u64, u64);

#[derive(Default)]
struct Process {
    parent: Option<ProcessKey>,
    fork: Option<Value>,
    execs: Vec<Value>,
    exits: Vec<Value>,
}

/// Turn AgentScry's raw CSV into one record per process lifetime.
fn build_processes(raw: &[u8], capture: &Value, page_size: u64) -> Result<Value, String> {
    let text = String::from_utf8_lossy(raw);
    let mut records = crate::agentscry_comparison::parse_csv_records(&text).into_iter();
    let header = records.next().ok_or("AgentScry CSV is empty")?;
    let columns: BTreeMap<&str, usize> = header
        .iter()
        .enumerate()
        .map(|(index, name)| (name.trim(), index))
        .collect();
    let missing: Vec<&str> = ["EPOCH", "COMM", "EXEC_RET", "EXIT", "ARGS"]
        .iter()
        .chain(ACCOUNTING_COLUMNS.iter())
        .chain(IDENTITY_COLUMNS.iter())
        .copied()
        .filter(|name| !columns.contains_key(name))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "AgentScry CSV lacks columns {}; TaskTrace requires an AgentScry with --acct and --attribution-metadata",
            missing.join(", ")
        ));
    }
    let mut reasons = BTreeSet::new();
    for (field, reason) in [
        ("complete", "capture_incomplete"),
        ("drained", "capture_not_drained"),
    ] {
        if capture.get(field) != Some(&Value::Bool(true)) {
            reasons.insert(reason.to_owned());
        }
    }
    for field in ["lost_events", "identity_errors"] {
        if capture.get(field).and_then(Value::as_u64) != Some(0) {
            reasons.insert(field.to_owned());
        }
    }
    if capture.get("error").is_some_and(|error| !error.is_null()) {
        reasons.insert("capture_error".to_owned());
    }
    let capture_id = capture.get("capture_id").and_then(Value::as_str);
    let mut processes: BTreeMap<ProcessKey, Process> = BTreeMap::new();
    let mut order: Vec<ProcessKey> = Vec::new();
    let mut remember = |key: ProcessKey, processes: &mut BTreeMap<ProcessKey, Process>| {
        if !processes.contains_key(&key) {
            processes.insert(key, Process::default());
            order.push(key);
        }
    };
    let mut events = 0u64;
    for record in records {
        events += 1;
        let row = Row {
            record: &record,
            columns: &columns,
        };
        let cell = |name: &str| row.get(name);
        if cell("ATTR_EVENT_ID").parse::<u64>().ok() != Some(events) {
            reasons.insert("event_sequence_mismatch".to_owned());
        }
        if Some(cell("ATTR_CAPTURE_ID")) != capture_id {
            reasons.insert("capture_id_mismatch".to_owned());
        }
        let key = (unsigned(cell("ATTR_TGID")), unsigned(cell("ATTR_START_NS")));
        if key.0 == 0 || key.1 == 0 {
            reasons.insert("invalid_process_identity".to_owned());
            continue;
        }
        let ktime_ns = unsigned(cell("ATTR_KTIME_NS"));
        let epoch = number(cell("EPOCH"));
        match cell("ATTR_KIND") {
            "fork" => {
                let parent = (
                    unsigned(cell("ATTR_PARENT_TGID")),
                    unsigned(cell("ATTR_PARENT_START_NS")),
                );
                if parent == key {
                    // A new thread in an existing process.
                    continue;
                }
                if parent.0 == 0 || parent.1 == 0 {
                    reasons.insert("invalid_parent_identity".to_owned());
                    continue;
                }
                remember(parent, &mut processes);
                remember(key, &mut processes);
                let process = processes.get_mut(&key).expect("remembered process");
                if process.fork.is_some() {
                    reasons.insert("duplicate_process_fork".to_owned());
                    continue;
                }
                process.parent = Some(parent);
                process.fork = Some(json!({"ktime_ns": ktime_ns, "epoch": epoch}));
            }
            "exec" => {
                remember(key, &mut processes);
                processes
                    .get_mut(&key)
                    .expect("remembered process")
                    .execs
                    .push(json!({
                        "ktime_ns": ktime_ns,
                        "epoch": epoch,
                        "comm": cell("COMM"),
                        "args": cell("ARGS"),
                        "exec_ret": signed(cell("EXEC_RET")),
                    }));
            }
            "exit" => {
                remember(key, &mut processes);
                let exit = exit_record(&row, ktime_ns, epoch, page_size);
                processes
                    .get_mut(&key)
                    .expect("remembered process")
                    .exits
                    .push(exit);
            }
            _ => {
                reasons.insert("unknown_event_kind".to_owned());
            }
        }
    }
    if capture.get("event_count").and_then(Value::as_u64) != Some(events) {
        reasons.insert("event_count_mismatch".to_owned());
    }
    let ids: BTreeMap<ProcessKey, String> = order
        .iter()
        .enumerate()
        .map(|(index, key)| (*key, format!("p{}", index + 1)))
        .collect();
    let mut without_exit = 0u64;
    let mut rows = Vec::new();
    for key in &order {
        let process = &processes[key];
        // Every thread a group exit kills passes through do_group_exit, and so
        // does every thread an execve kills, while the process lives on. Only
        // snapshots after the last successful exec end the process; the latest
        // of them has folded in the most finished threads.
        let last_exec_ns = process
            .execs
            .iter()
            .filter(|exec| exec["exec_ret"] == 0)
            .filter_map(|exec| exec["ktime_ns"].as_u64())
            .max()
            .unwrap_or(0);
        let final_exits: Vec<&Value> = process
            .exits
            .iter()
            .filter(|exit| exit["ktime_ns"].as_u64().unwrap_or(0) > last_exec_ns)
            .collect();
        let exit = final_exits
            .iter()
            .max_by_key(|exit| exit["ktime_ns"].as_u64().unwrap_or(0))
            .copied();
        if exit.is_none() {
            without_exit += 1;
        }
        rows.push(json!({
            "process_id": ids[key],
            "host_tgid": key.0,
            "start_boottime_ns": key.1,
            "parent_process_id": process.parent.map(|parent| ids[&parent].clone()),
            "fork": process.fork,
            "execs": process.execs,
            "exit": exit,
            "exit_snapshot_count": final_exits.len(),
        }));
    }
    Ok(json!({
        "schema_version": PROCESSES_SCHEMA_VERSION,
        "source": {
            "collector": "agentscry",
            "capture_id": capture_id,
            "raw_csv_sha256": format!("{:x}", Sha256::digest(raw)),
        },
        "clocks": {
            "ktime_ns": "CLOCK_MONOTONIC (bpf_ktime_get_ns)",
            "start_boottime_ns": "CLOCK_BOOTTIME (group leader start)",
            "epoch": "CLOCK_REALTIME seconds",
        },
        "accounting_semantics": "AgentScry --acct values from the process's latest do_group_exit snapshot after its last exec; columns keep AgentScry's names in lower case. CPU, faults, and context switches exclude child processes; I/O counters include children the process reaped. With --cputime-dev, CPU includes up to 8 threads still running at exit; other counters cover the exiting thread and threads that already finished.",
        "page_size_bytes": page_size,
        "valid": reasons.is_empty(),
        "reasons": reasons.into_iter().collect::<Vec<_>>(),
        "process_count": rows.len(),
        "processes_without_exit": without_exit,
        "processes": rows,
    }))
}

/// One CSV record addressed by column name.
struct Row<'r> {
    record: &'r [String],
    columns: &'r BTreeMap<&'r str, usize>,
}

impl<'r> Row<'r> {
    fn get(&self, name: &str) -> &'r str {
        self.columns
            .get(name)
            .and_then(|index| self.record.get(*index))
            .map(|value| value.trim())
            .unwrap_or_default()
    }
}

fn exit_record(row: &Row, ktime_ns: u64, epoch: Value, page_size: u64) -> Value {
    let cell = |name: &str| row.get(name);
    let status = cell("EXIT").parse::<u64>().ok();
    let signal = status
        .map(|status| status & 0x7f)
        .filter(|signal| *signal != 0);
    let mut accounting = Map::new();
    for column in ACCOUNTING_COLUMNS {
        accounting.insert(column.to_ascii_lowercase(), number(cell(column)));
    }
    let bytes = |column: &str| {
        cell(column)
            .parse::<u64>()
            .ok()
            .and_then(|pages| pages.checked_mul(page_size))
    };
    json!({
        "ktime_ns": ktime_ns,
        "epoch": epoch,
        "comm": cell("COMM"),
        "wait_status": status,
        "exit_code": status.filter(|_| signal.is_none()).map(|status| status >> 8),
        "signal": signal,
        "core_dumped": status.map(|status| status & 0x80 != 0),
        "peak_rss_bytes": bytes("RSS_PAGES"),
        "peak_vm_bytes": bytes("VM_PAGES"),
        "accounting": accounting,
    })
}

/// A replay action's measured window on the host monotonic clock.
struct ActionWindow {
    index: u64,
    tool: Value,
    /// The persistent session the action started or fed, if any.
    session: Option<String>,
    start_ns: u64,
    end_ns: u64,
}

/// Whether the replay's timestamps are on the kernel's monotonic clock, the
/// one AgentScry stamps its events with. The profile reads the container's
/// time-namespace offset from the host when the capture starts; the replay's
/// own record, read inside the container, may be missing but must not
/// contradict it.
fn replay_clock_is_kernel_monotonic(processes: &Value, replay_report: &Value) -> bool {
    let host = &processes["attribution_root_clock"];
    let host_agrees = match host["kernel_has_time_namespaces"].as_bool() {
        Some(true) => host["time_namespace_monotonic_offset_ns"].as_i64() == Some(0),
        Some(false) => true,
        None => false,
    };
    let replay = &replay_report["clock_reference"]["time_namespace_monotonic_offset_ns"];
    host_agrees && (replay.is_null() || replay.as_i64() == Some(0))
}

/// Assign every process in `processes.json` to a replay action.
///
/// The replay controller is the one process that already existed when the
/// first action started and that forked processes during action windows. A
/// process the controller forks during an action's window is one of that
/// action's roots; every fork descendant of a root belongs to the same action,
/// including descendants that outlive it.
///
/// A persistent session is the exception. The action that starts one forks
/// its shell, and later actions with the same `session_id` feed that shell.
/// What the session's own processes fork from then on belongs to the latest
/// such action that had started, not to the one that opened the session.
pub fn attribute_actions(processes: &Value, replay_report: &Value) -> Value {
    let mut reasons = BTreeSet::new();
    if processes.get("valid") != Some(&Value::Bool(true)) {
        reasons.insert("process_accounting_invalid".to_owned());
    }
    // Windows and fork times are compared directly, so they must share a clock.
    if !replay_clock_is_kernel_monotonic(processes, replay_report) {
        reasons.insert("unalignable_replay_clock".to_owned());
    }
    let mut windows = Vec::new();
    for action in replay_report["actions"].as_array().into_iter().flatten() {
        let window = (|| {
            let window = ActionWindow {
                index: action["action_index"].as_u64()?,
                tool: action["tool"].clone(),
                session: match &action["session_id"] {
                    Value::Null => None,
                    Value::String(session) => Some(session.clone()),
                    session => Some(session.to_string()),
                },
                start_ns: action["replay_start_monotonic_ns"].as_u64()?,
                end_ns: action["replay_end_monotonic_ns"].as_u64()?,
            };
            (window.end_ns >= window.start_ns).then_some(window)
        })();
        match window {
            Some(window) => windows.push(window),
            // Metadata and skipped actions run nothing and have no window.
            None if matches!(
                action["status"].as_str(),
                Some("ignored_metadata" | "skipped_not_executed")
            ) => {}
            // Whatever such an action forked would count as the controller's.
            None => {
                reasons.insert("missing_action_window".to_owned());
            }
        }
    }
    windows.sort_by_key(|window| window.start_ns);
    if windows
        .windows(2)
        .any(|pair| pair[0].end_ns > pair[1].start_ns)
    {
        reasons.insert("overlapping_action_windows".to_owned());
    }
    let rows: Vec<&Value> = processes
        .get("processes")
        .and_then(Value::as_array)
        .map(|rows| rows.iter().collect())
        .unwrap_or_default();
    let window_of = |ns: u64| {
        windows
            .iter()
            .position(|window| window.start_ns <= ns && ns <= window.end_ns)
    };
    let mut children: BTreeMap<String, Vec<&Value>> = BTreeMap::new();
    for row in rows.iter().copied() {
        if let Some(parent) = row["parent_process_id"].as_str() {
            children.entry(parent.to_owned()).or_default().push(row);
        }
    }
    let first_start = windows.first().map(|window| window.start_ns);
    let controllers: Vec<String> = rows
        .iter()
        .filter(|row| match (fork_ns(row), first_start) {
            (Some(forked), Some(first)) => forked < first,
            (None, Some(_)) => true,
            (_, None) => false,
        })
        .filter(|row| {
            children.get(&id(row)).is_some_and(|forked| {
                forked
                    .iter()
                    .any(|child| fork_ns(child).and_then(window_of).is_some())
            })
        })
        .map(|row| id(row))
        .collect();
    let controller = match controllers.as_slice() {
        [single] => Some(single.clone()),
        [] => None,
        _ => {
            reasons.insert("ambiguous_replay_controller".to_owned());
            None
        }
    };
    // The latest action of `opened`'s session that had started by `ns`.
    let session_action = |opened: usize, ns: u64| {
        let session = windows[opened].session.as_ref()?;
        windows
            .iter()
            .rposition(|window| window.session.as_ref() == Some(session) && window.start_ns <= ns)
    };
    // Owner per process: Some(window position) for an action, None for the
    // controller's own work outside every action window.
    let mut owners: BTreeMap<String, Option<usize>> = BTreeMap::new();
    let mut roots: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    if let Some(controller) = &controller {
        // Each entry: a process, its owner, and the action that forked its root.
        let mut pending: Vec<(String, Option<usize>, Option<usize>)> = children
            .get(controller)
            .into_iter()
            .flatten()
            .map(|root| {
                let owner = fork_ns(root).and_then(window_of);
                if let Some(position) = owner {
                    roots.entry(position).or_default().push(id(root));
                }
                (id(root), owner, owner)
            })
            .collect();
        while let Some((process, owner, opened)) = pending.pop() {
            for child in children.get(&process).into_iter().flatten() {
                // A session's process that still belongs to the action that
                // opened the session forks for whichever action fed it last.
                let fed = (owner == opened)
                    .then(|| session_action(opened?, fork_ns(child)?))
                    .flatten()
                    .filter(|position| Some(*position) != owner);
                if let Some(position) = fed {
                    roots.entry(position).or_default().push(id(child));
                }
                pending.push((id(child), fed.or(owner), opened));
            }
            owners.insert(process, owner);
        }
    }
    let by_id: BTreeMap<String, &Value> = rows.iter().map(|row| (id(row), *row)).collect();
    let group = |members: Vec<String>| {
        let without_exit = members
            .iter()
            .filter(|member| by_id[*member]["exit"].is_null())
            .count();
        // AgentScry writes `?` for CPU it could not read; such a process
        // makes the total unknown rather than smaller.
        let without_cpu = members
            .iter()
            .filter(|member| {
                !by_id[*member]["exit"].is_null() && exit_cpu(by_id[*member]).is_none()
            })
            .count();
        let total = |field: &str| {
            (without_exit == 0 && without_cpu == 0).then(|| {
                members
                    .iter()
                    .filter_map(|member| {
                        by_id[member]
                            .pointer(&format!("/exit/accounting/{field}"))
                            .and_then(Value::as_f64)
                    })
                    // An empty f64 sum is -0.0.
                    .fold(0.0, |total, value| total + value)
            })
        };
        json!({
            "process_count": members.len(),
            "processes_without_exit": without_exit,
            "processes_without_cpu": without_cpu,
            "user_sec": total("user"),
            "system_sec": total("sys"),
            "process_ids": members,
        })
    };
    let actions: Vec<Value> = windows
        .iter()
        .enumerate()
        .map(|(position, window)| {
            let members: Vec<String> = owners
                .iter()
                .filter(|(_, owner)| **owner == Some(position))
                .map(|(process, _)| process.clone())
                .collect();
            // Members still running when the next action started. Their
            // totals may include work done during later actions.
            let crossing: Vec<String> = windows
                .get(position + 1)
                .into_iter()
                .flat_map(|next| {
                    members.iter().filter(|member| {
                        by_id[*member]
                            .pointer("/exit/ktime_ns")
                            .and_then(Value::as_u64)
                            .map_or(true, |exit| exit >= next.start_ns)
                    })
                })
                .cloned()
                .collect();
            let mut entry = group(members);
            let object = entry.as_object_mut().expect("group is an object");
            object.insert(
                "cross_action_process_count".to_owned(),
                json!(crossing.len()),
            );
            object.insert("cross_action_process_ids".to_owned(), json!(crossing));
            object.insert("action_index".to_owned(), json!(window.index));
            object.insert("tool".to_owned(), window.tool.clone());
            object.insert(
                "replay_start_monotonic_ns".to_owned(),
                json!(window.start_ns),
            );
            object.insert("replay_end_monotonic_ns".to_owned(), json!(window.end_ns));
            object.insert(
                "root_process_ids".to_owned(),
                json!(roots.get(&position).cloned().unwrap_or_default()),
            );
            entry
        })
        .collect();
    let outside = owners
        .iter()
        .filter(|(_, owner)| owner.is_none())
        .map(|(process, _)| process.clone())
        .collect();
    let harness = rows
        .iter()
        .map(|row| id(row))
        .filter(|process| !owners.contains_key(process) && Some(process) != controller.as_ref())
        .collect();
    json!({
        "schema_version": ACTIONS_SCHEMA_VERSION,
        "rule": "A process belongs to the replay action during whose window the replay controller forked it, or to the action that owns its fork ancestor. What a persistent session's own processes fork belongs to the latest action that had fed the session.",
        "valid": reasons.is_empty(),
        "reasons": reasons.into_iter().collect::<Vec<_>>(),
        "controller_process_id": controller,
        "actions": actions,
        "controller_outside_actions": group(outside),
        "outside_replay": group(harness),
    })
}

/// Add action attribution to a replay pipeline's process accounting. Reads
/// `processes.json` from the container profile, writes `action_processes.json`
/// beside it, and returns the pipeline report section.
pub fn pipeline_section(
    container_section: &Value,
    container_dir: &Path,
    container_prefix: &str,
    replay_report_path: &Path,
) -> Value {
    let mut section = container_section.clone();
    let Some(object) = section.as_object_mut() else {
        return section;
    };
    if let Some(files) = object.get_mut("files").and_then(Value::as_object_mut) {
        for descriptor in files.values_mut() {
            if let Some(path) = descriptor["path"].as_str().map(str::to_owned) {
                descriptor["path"] = Value::String(format!("{container_prefix}/{path}"));
            }
        }
    }
    let directory = container_dir.join(DIRECTORY);
    let attribution = (|| -> Result<Value, String> {
        let processes = read_json(&directory.join(PROCESSES_FILE))?;
        let replay = read_json(replay_report_path)?;
        let document = attribute_actions(&processes, &replay);
        let path = directory.join(ACTIONS_FILE);
        write_json(&path, &document)?;
        Ok(json!({
            "path": format!("{container_prefix}/{DIRECTORY}/{ACTIONS_FILE}"),
            "sha256": sha256_file(&path)?,
            "valid": document["valid"],
            "reasons": document["reasons"],
            "controller_process_id": document["controller_process_id"],
        }))
    })();
    object.insert(
        "action_attribution".to_owned(),
        attribution.unwrap_or_else(|error| json!({"valid": false, "reasons": [error]})),
    );
    section
}

/// A process's user plus system CPU, if its exit record has both.
fn exit_cpu(row: &Value) -> Option<f64> {
    let accounting = row.pointer("/exit/accounting")?;
    Some(accounting["user"].as_f64()? + accounting["sys"].as_f64()?)
}

/// User plus system CPU over every process with an exit record, or None when
/// any of them has CPU AgentScry could not read.
fn exit_cpu_sec(document: &Value) -> Option<f64> {
    document["processes"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|row| !row["exit"].is_null())
        .map(exit_cpu)
        .try_fold(0.0, |total, cpu| Some(total + cpu?))
}

/// Mark a profile report invalid because of a failed AgentScry result, the way
/// other requested profilers do. The cgroup CPU measurement keeps its own
/// validity.
pub fn invalidate_profile(report: &mut Map<String, Value>, profiler_id: &str, reasons: &Value) {
    let entry = json!({"profiler_id": profiler_id, "status": "invalid", "reasons": reasons});
    let list = report
        .entry("profiling_invalid_reasons")
        .or_insert_with(|| Value::Array(Vec::new()));
    if !list.is_array() {
        *list = Value::Array(Vec::new());
    }
    let list = list.as_array_mut().expect("normalized invalid reasons");
    if !list.contains(&entry) {
        list.push(entry);
    }
    report.insert("profiling_valid".to_owned(), Value::Bool(false));
}

/// Compare the per-process CPU with the container's cgroup CPU. AgentScry
/// misses CPU it cannot see at exit (see the docs), so a low fraction marks
/// per-process CPU that should not be summed as if it were complete.
pub fn add_cgroup_comparison(section: &mut Value, cgroup_usage_sec: Option<f64>) {
    let fraction = section["exit_cpu_sec"]
        .as_f64()
        .zip(cgroup_usage_sec.filter(|usage| *usage > 0.0))
        .map(|(accounted, usage)| accounted / usage);
    if let Some(object) = section.as_object_mut() {
        object.insert("cgroup_cpu_sec".to_owned(), json!(cgroup_usage_sec));
        object.insert("exit_cpu_fraction_of_cgroup".to_owned(), json!(fraction));
    }
}

/// AgentScry's entry in a coordinated profile's profiler lists. It has no
/// streams: its records are per process, not samples on the profile timeline.
fn profiler_row(section: &Value) -> Value {
    let valid = section["status"] == "valid";
    let collector = &section["collector"];
    json!({
        "profiler_id": PROFILER_ID,
        "profiler_version": PROCESSES_SCHEMA_VERSION,
        "status": if valid { "valid" } else { "invalid" },
        "reasons": section["reasons"].as_array().cloned().unwrap_or_default(),
        "stream_ids": [],
        "intrusive": true,
        "configuration": {
            "method": "agentscry-exit-accounting",
            "image": collector["image"],
            "python": collector["python"],
            "scripts": collector["scripts"],
            "arguments": collector["arguments"],
        },
        "provenance": {
            "requirements": ["privileged-docker-sidecar", "host-bcc", "kernel-btf"],
            "intrusive_reason": section["intrusive"],
            "scope": "processes descended from the container's first process",
        },
        "extensions": {
            "measurement_domains": ["software.process"],
            "measurement_perturbations": ["cpu.capacity"],
            "invalidates_measurement_domains": [],
            "invalidates_metrics": [],
        },
    })
}

/// Count AgentScry among a coordinated profile's selected profilers, before
/// the evidence bundle is written: the profiler, its request, its files, its
/// report and status, and, when it is invalid, the bundle's overall verdict.
/// A capture file that was listed but can no longer be read is an error.
pub fn add_to_evidence_bundle(
    bundle: &mut Value,
    section: &Value,
    output_dir: &Path,
) -> Result<(), String> {
    let row = profiler_row(section);
    if let Some(profilers) = bundle.get_mut("profilers").and_then(Value::as_array_mut) {
        profilers.push(row.clone());
    }
    if let Some(request) = bundle
        .pointer_mut("/provenance/profile_request")
        .and_then(Value::as_object_mut)
    {
        if let Some(profilers) = request.get_mut("profilers").and_then(Value::as_array_mut) {
            profilers.push(json!(PROFILER_ID));
        }
        if let Some(configuration) = request
            .get_mut("configuration")
            .and_then(Value::as_object_mut)
        {
            configuration.insert(PROFILER_ID.to_owned(), row["configuration"].clone());
        }
    }
    if let Some(artifacts) = bundle.get_mut("artifacts").and_then(Value::as_array_mut) {
        for (name, descriptor) in section["files"].as_object().into_iter().flatten() {
            let Some(path) = descriptor["path"].as_str() else {
                continue;
            };
            let metadata = fs::metadata(output_dir.join(path)).map_err(|error| {
                format!("AgentScry capture file {path} is no longer available: {error}")
            })?;
            let media_type = match Path::new(name).extension().and_then(|value| value.to_str()) {
                Some("csv") => "text/csv",
                Some("json") => "application/json",
                _ => "text/plain",
            };
            artifacts.push(json!({
                "artifact_id": format!("{PROFILER_ID}-{}", name.replace(['.', '_'], "-")),
                "relative_path": path,
                "media_type": media_type,
                "sha256": descriptor["sha256"],
                "size_bytes": metadata.len(),
                "provenance": {},
            }));
        }
    }
    let Some(extensions) = bundle.get_mut("extensions").and_then(Value::as_object_mut) else {
        return Ok(());
    };
    let valid = section["status"] == "valid";
    for (field, value) in [
        ("raw_profiler_reports", section.clone()),
        ("profiler_statuses", row["status"].clone()),
    ] {
        if let Some(entries) = extensions.get_mut(field).and_then(Value::as_object_mut) {
            entries.insert(PROFILER_ID.to_owned(), value);
        }
    }
    if valid {
        return Ok(());
    }
    extensions.insert("evidence_status".to_owned(), json!("invalid"));
    extensions.insert("all_selected_profilers_valid".to_owned(), json!(false));
    extensions.insert("all_selected_profilers_usable".to_owned(), json!(false));
    if let Some(reasons) = extensions
        .get_mut("evidence_invalid_reasons")
        .and_then(Value::as_array_mut)
    {
        for reason in section["reasons"].as_array().into_iter().flatten() {
            reasons.push(json!(format!(
                "{PROFILER_ID}: {}",
                reason.as_str().unwrap_or_default()
            )));
        }
    }
    Ok(())
}

/// List AgentScry in a profile report's summary of its evidence bundle, the
/// way add_to_evidence_bundle listed it in the bundle itself.
pub fn add_to_bundle_summary(summary: &mut Map<String, Value>, section: &Value) {
    let row = profiler_row(section);
    for field in ["resolved_profiler_ids", "intrusive_profiler_ids"] {
        if let Some(ids) = summary.get_mut(field).and_then(Value::as_array_mut) {
            ids.push(json!(PROFILER_ID));
        }
    }
    if let Some(manifests) = summary
        .get_mut("profiler_manifests")
        .and_then(Value::as_array_mut)
    {
        manifests.push(json!({
            "profiler_id": PROFILER_ID,
            "profiler_version": row["profiler_version"],
            "status": row["status"],
            "stream_ids": row["stream_ids"],
            "reasons": row["reasons"],
            "intrusive": true,
        }));
    }
    if let Some(profilers) = summary.get_mut("profilers").and_then(Value::as_array_mut) {
        profilers.push(row);
    }
    if section["status"] != "valid" {
        summary.insert("evidence_status".to_owned(), json!("invalid"));
        summary.insert("all_selected_profilers_valid".to_owned(), json!(false));
    }
}

/// The replay pipeline's entry for the per-action assignment of AgentScry's
/// processes, which it derives from the capture and the replay report.
pub fn attribution_profiler_row(attribution: &Value) -> Value {
    let valid = attribution["valid"] == true;
    json!({
        "profiler_id": ATTRIBUTION_PROFILER_ID,
        "profiler_version": ACTIONS_SCHEMA_VERSION,
        "status": if valid { "valid" } else { "invalid" },
        "reasons": attribution["reasons"].as_array().cloned().unwrap_or_default(),
        "stream_ids": [],
        "intrusive": false,
        "configuration": {},
        "provenance": {
            "method": "fork-ancestry-from-replay-action-windows",
            "does_not_execute_workload": true,
        },
        "extensions": {
            "measurement_domains": ["software.process"],
            "measurement_perturbations": [],
            "invalidates_measurement_domains": [],
            "invalidates_metrics": [],
        },
    })
}

fn fork_ns(row: &Value) -> Option<u64> {
    row.pointer("/fork/ktime_ns").and_then(Value::as_u64)
}

fn id(row: &Value) -> String {
    row["process_id"].as_str().unwrap_or_default().to_owned()
}

fn unsigned(text: &str) -> u64 {
    text.parse().unwrap_or(0)
}

fn signed(text: &str) -> Value {
    text.parse::<i64>().map(Value::from).unwrap_or(Value::Null)
}

/// AgentScry leaves exit columns empty on fork and exec rows and writes `?`
/// for values it could not read. Neither becomes a measured zero.
fn number(text: &str) -> Value {
    if let Ok(integer) = text.parse::<u64>() {
        return Value::from(integer);
    }
    text.parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
        .and_then(serde_json::Number::from_f64)
        .map(Value::Number)
        .unwrap_or(Value::Null)
}

fn page_size() -> u64 {
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    u64::try_from(size).unwrap_or(4096)
}

fn random_hex() -> Result<String, String> {
    let mut bytes = [0u8; 6];
    File::open("/dev/urandom")
        .and_then(|mut file| file.read_exact(&mut bytes))
        .map_err(|error| format!("unable to read /dev/urandom: {error}"))?;
    Ok(bytes.iter().fold(String::new(), |mut text, byte| {
        let _ = write!(text, "{byte:02x}");
        text
    }))
}

fn stderr_text(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).trim().to_owned()
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes =
        fs::read(path).map_err(|error| format!("unable to read {}: {error}", path.display()))?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text = fs::read_to_string(path)
        .map_err(|error| format!("unable to read {}: {error}", path.display()))?;
    serde_json::from_str(&text)
        .map_err(|error| format!("invalid JSON in {}: {error}", path.display()))
}

fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    let mut text = serde_json::to_string_pretty(value)
        .map_err(|error| format!("unable to encode {}: {error}", path.display()))?;
    text.push('\n');
    fs::write(path, text).map_err(|error| format!("unable to write {}: {error}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    const PAGE: u64 = 4096;

    /// One AgentScry event: (kind, tgid, birth, parent tgid, parent birth,
    /// ktime, args, exit status, user, sys, rss pages).
    type Event<'a> = (
        &'a str,
        u64,
        u64,
        u64,
        u64,
        u64,
        &'a str,
        &'a str,
        &'a str,
        &'a str,
        &'a str,
    );

    fn csv(events: &[Event]) -> String {
        let mut header = vec!["EPOCH", "COMM", "PPID", "PID"];
        header.extend(ACCOUNTING_COLUMNS);
        header.extend(["EXEC_RET", "EXIT", "ARGS"]);
        header.extend(IDENTITY_COLUMNS);
        let mut text = header.join(",") + "\n";
        for (
            number,
            (kind, tgid, birth, parent, parent_birth, ktime, args, status, user, sys, rss),
        ) in events.iter().enumerate()
        {
            let mut cells = vec![
                format!("{}.5", 1_700_000_000 + ktime),
                "comm".to_owned(),
                parent.to_string(),
                tgid.to_string(),
            ];
            for column in ACCOUNTING_COLUMNS {
                cells.push(match (*kind, column) {
                    ("exit", "USER") => (*user).to_owned(),
                    ("exit", "SYS") => (*sys).to_owned(),
                    ("exit", "RSS_PAGES") => (*rss).to_owned(),
                    ("exit", _) => "0".to_owned(),
                    _ => String::new(),
                });
            }
            cells.push(if *kind == "exec" { "0" } else { "" }.to_owned());
            cells.push((*status).to_owned());
            let args = match *kind {
                "fork" => "[fork]",
                "exit" => "[exit_group]",
                _ => args,
            };
            cells.push(format!("\"{}\"", args.replace('"', "\"\"")));
            cells.extend([
                (number + 1).to_string(),
                ktime.to_string(),
                tgid.to_string(),
                birth.to_string(),
                parent.to_string(),
                parent_birth.to_string(),
                tgid.to_string(),
                (*kind).to_owned(),
                "cap".to_owned(),
            ]);
            text += &(cells.join(",") + "\n");
        }
        text
    }

    fn capture(events: usize) -> Value {
        json!({
            "schema_version": 1, "capture_id": "cap", "complete": true, "drained": true,
            "lost_events": 0, "identity_errors": 0, "event_count": events,
        })
    }

    /// The container's first process (100) forks a helper (500) and the
    /// command shell (200), which becomes the replay controller. Action 0
    /// starts a build whose background child outlives the action, action 1
    /// forks nothing, and action 2's process is killed by SIGKILL.
    fn replay_events() -> Vec<Event<'static>> {
        vec![
            ("fork", 500, 5000, 100, 1000, 20, "", "", "", "", ""),
            ("exit", 500, 5000, 100, 1000, 25, "", "0", "0", "0", "1"),
            ("fork", 200, 2000, 100, 1000, 50, "", "", "", "", ""),
            (
                "exec",
                200,
                2000,
                100,
                1000,
                55,
                "/bin/bash -c tasktrace replay",
                "",
                "",
                "",
                "",
            ),
            (
                "exec",
                200,
                2000,
                100,
                1000,
                60,
                "/tasktrace replay atif",
                "",
                "",
                "",
                "",
            ),
            ("fork", 300, 3000, 200, 2000, 110, "", "", "", "", ""),
            (
                "exec",
                300,
                3000,
                200,
                2000,
                111,
                "/bin/bash -c \"make, then test\"",
                "",
                "",
                "",
                "",
            ),
            ("fork", 301, 3010, 300, 3000, 120, "", "", "", "", ""),
            (
                "exec",
                301,
                3010,
                300,
                3000,
                121,
                "gcc -O2 a.c",
                "",
                "",
                "",
                "",
            ),
            ("fork", 302, 3020, 300, 3000, 130, "", "", "", "", ""),
            // A new thread in 302 is not a new process.
            ("fork", 302, 3020, 302, 3020, 131, "", "", "", "", ""),
            (
                "exit", 301, 3010, 300, 3000, 150, "", "0", "0.5", "0.1", "1000",
            ),
            (
                "exit", 300, 3000, 200, 2000, 160, "", "256", "0.01", "0.02", "200",
            ),
            ("exit", 302, 3020, 1, 1, 260, "", "0", "1.25", "0.25", "?"),
            ("fork", 400, 4000, 200, 2000, 320, "", "", "", "", ""),
            ("exit", 400, 4000, 200, 2000, 330, "", "9", "0", "0", "10"),
            ("exit", 200, 2000, 100, 1000, 450, "", "0", "2", "1", "3000"),
        ]
    }

    fn replay_report() -> Value {
        json!({
            "clock_reference": {"time_namespace": "time:[4026531834]", "time_namespace_monotonic_offset_ns": 0},
            "actions": [
                {"action_index": 0, "tool": "exec_command", "replay_start_monotonic_ns": 100, "replay_end_monotonic_ns": 200},
                {"action_index": 1, "tool": "claude_read", "replay_start_monotonic_ns": 210, "replay_end_monotonic_ns": 300},
                {"action_index": 2, "tool": "exec_command", "replay_start_monotonic_ns": 310, "replay_end_monotonic_ns": 400},
            ],
        })
    }

    /// The container's clock as the host reads it: no time-namespace offset.
    fn host_clock(offset: Value) -> Value {
        json!({
            "kernel_has_time_namespaces": true,
            "time_namespace": "time:[4026531834]",
            "time_namespace_monotonic_offset_ns": offset,
        })
    }

    fn processes(events: &[Event]) -> Value {
        let mut document =
            build_processes(csv(events).as_bytes(), &capture(events.len()), PAGE).unwrap();
        document["attribution_root_clock"] = host_clock(json!(0));
        document
    }

    fn by_tgid(document: &Value, tgid: u64) -> Value {
        document["processes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["host_tgid"] == tgid)
            .cloned()
            .unwrap()
    }

    #[test]
    fn each_process_lifetime_becomes_one_record() {
        let document = processes(&replay_events());
        assert_eq!(document["valid"], true, "{document}");
        // 100 is known only as a parent.
        assert_eq!(document["process_count"], 7);
        assert_eq!(document["processes_without_exit"], 1);
        let controller = by_tgid(&document, 200);
        assert_eq!(controller["execs"].as_array().unwrap().len(), 2);
        assert_eq!(
            controller["parent_process_id"],
            by_tgid(&document, 100)["process_id"]
        );
        let build = by_tgid(&document, 300);
        assert_eq!(
            build["execs"][0]["args"],
            "/bin/bash -c \"make, then test\""
        );
        assert_eq!(build["exit"]["exit_code"], 1);
        assert_eq!(build["exit"]["signal"], Value::Null);
        assert_eq!(build["exit"]["peak_rss_bytes"], 200 * PAGE);
        assert_eq!(build["exit"]["accounting"]["user"], 0.01);
        let killed = by_tgid(&document, 400);
        assert_eq!(killed["exit"]["signal"], 9);
        assert_eq!(killed["exit"]["exit_code"], Value::Null);
        // AgentScry's "?" is unknown, not zero.
        let background = by_tgid(&document, 302);
        assert_eq!(background["exit"]["accounting"]["rss_pages"], Value::Null);
        assert_eq!(background["exit"]["peak_rss_bytes"], Value::Null);
    }

    #[test]
    fn a_multithreaded_exit_keeps_its_latest_snapshot() {
        let mut events = replay_events();
        // Two threads still running when 301 exits each reach do_group_exit.
        events.push((
            "exit", 301, 3010, 300, 3000, 152, "", "0", "0.7", "0.1", "1000",
        ));
        events.push((
            "exit", 301, 3010, 300, 3000, 151, "", "0", "0.6", "0.1", "1000",
        ));
        let document = processes(&events);
        assert_eq!(document["valid"], true, "{document}");
        let build = by_tgid(&document, 301);
        assert_eq!(build["exit_snapshot_count"], 3);
        assert_eq!(build["exit"]["ktime_ns"], 152);
        assert_eq!(build["exit"]["accounting"]["user"], 0.7);
    }

    #[test]
    fn threads_an_exec_kills_do_not_end_the_process() {
        let mut events = replay_events();
        // 300 is multithreaded when it execs again; the exec kills a thread.
        events.push(("exit", 300, 3000, 200, 2000, 155, "", "9", "0", "0", "10"));
        events.push((
            "exec",
            300,
            3000,
            200,
            2000,
            156,
            "/bin/true",
            "",
            "",
            "",
            "",
        ));
        let document = processes(&events);
        let build = by_tgid(&document, 300);
        assert_eq!(build["exit_snapshot_count"], 1);
        assert_eq!(build["exit"]["ktime_ns"], 160);
        assert_eq!(build["exit"]["exit_code"], 1);
        // Without a later exit, the process was still running.
        let events: Vec<Event> = events
            .into_iter()
            .filter(|event| !(event.0 == "exit" && event.1 == 300 && event.5 == 160))
            .collect();
        let document = processes(&events);
        assert_eq!(by_tgid(&document, 300)["exit"], Value::Null);
    }

    #[test]
    fn processes_belong_to_the_action_whose_window_their_root_was_forked_in() {
        let document = processes(&replay_events());
        let attribution = attribute_actions(&document, &replay_report());
        assert_eq!(attribution["valid"], true, "{attribution}");
        let id = |tgid| by_tgid(&document, tgid)["process_id"].clone();
        assert_eq!(attribution["controller_process_id"], id(200));
        let build = &attribution["actions"][0];
        assert_eq!(build["root_process_ids"], json!([id(300)]));
        assert_eq!(
            build["process_count"], 3,
            "background child stays with its action"
        );
        assert_eq!(build["user_sec"], 0.5 + 0.01 + 1.25);
        assert_eq!(build["system_sec"], 0.1 + 0.02 + 0.25);
        assert_eq!(
            build["cross_action_process_ids"],
            json!([id(302)]),
            "302 was still running when action 1 started"
        );
        assert_eq!(attribution["actions"][1]["process_count"], 0);
        assert_eq!(attribution["actions"][1]["user_sec"].to_string(), "0.0");
        assert_eq!(attribution["actions"][2]["process_ids"], json!([id(400)]));
        assert_eq!(
            attribution["controller_outside_actions"]["process_count"],
            0
        );
        let outside = attribution["outside_replay"]["process_ids"]
            .as_array()
            .unwrap();
        assert!(outside.contains(&id(100)) && outside.contains(&id(500)));
        assert_eq!(
            attribution["outside_replay"]["user_sec"],
            Value::Null,
            "100 never exits"
        );
    }

    #[test]
    fn the_cgroup_comparison_reports_the_accounted_fraction() {
        let document = processes(&replay_events());
        let mut section = json!({"exit_cpu_sec": exit_cpu_sec(&document)});
        // Exits: 500 (0), 301 (0.6), 300 (0.03), 302 (1.5), 400 (0), 200 (3).
        assert!((section["exit_cpu_sec"].as_f64().unwrap() - 5.13).abs() < 1e-9);
        add_cgroup_comparison(&mut section, Some(10.26));
        assert!((section["exit_cpu_fraction_of_cgroup"].as_f64().unwrap() - 0.5).abs() < 1e-9);
        add_cgroup_comparison(&mut section, Some(0.0));
        assert_eq!(section["exit_cpu_fraction_of_cgroup"], Value::Null);
    }

    #[test]
    fn unknown_cpu_makes_the_totals_unknown() {
        let mut events = replay_events();
        // AgentScry could not read 301's user CPU.
        for event in events.iter_mut() {
            if event.0 == "exit" && event.1 == 301 {
                event.8 = "?";
            }
        }
        let document = processes(&events);
        assert_eq!(exit_cpu_sec(&document), None);
        let attribution = attribute_actions(&document, &replay_report());
        let build = &attribution["actions"][0];
        assert_eq!(build["processes_without_cpu"], 1);
        assert_eq!(build["user_sec"], Value::Null);
        assert_eq!(build["system_sec"], Value::Null);
        assert_eq!(attribution["actions"][2]["user_sec"], 0.0);
    }

    #[test]
    fn a_failed_result_invalidates_the_profile_once() {
        let mut report = Map::new();
        report.insert("profiling_valid".to_owned(), json!(true));
        for _ in 0..2 {
            invalidate_profile(
                &mut report,
                "agentscry-process-accounting",
                &json!(["lost_events"]),
            );
        }
        assert_eq!(report["profiling_valid"], false);
        assert_eq!(
            report["profiling_invalid_reasons"],
            json!([{
                "profiler_id": "agentscry-process-accounting",
                "status": "invalid",
                "reasons": ["lost_events"],
            }])
        );
    }

    /// A `docker` stand-in whose `inspect` prints `inspect` and whose `kill`
    /// exits with `kill_status`.
    fn fake_docker(directory: &Path, inspect: &str, kill_status: i32) -> String {
        let path = directory.join("docker");
        fs::write(
            &path,
            format!(
                "#!/bin/sh\ncase \"$1\" in\n  inspect) echo '{inspect}' ;;\n  kill) exit {kill_status} ;;\n  *) exit 0 ;;\nesac\n"
            ),
        )
        .unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        path.to_string_lossy().into_owned()
    }

    fn sidecar(docker: String, directory: &Path) -> AgentScrySidecar {
        AgentScrySidecar {
            docker,
            name: "tasktrace-agentscry-test".to_owned(),
            directory: directory.to_owned(),
            config: AgentScryConfig {
                dir: directory.to_owned(),
                image: "ubuntu".to_owned(),
                python: DEFAULT_PYTHON.to_owned(),
            },
            image_id: "sha256:test".to_owned(),
            scripts: Value::Null,
            arguments: Vec::new(),
            root_pid: 1,
            root_clock: Value::Null,
            removed: false,
        }
    }

    #[test]
    fn a_sidecar_dropped_without_close_is_removed() {
        let directory = TempDir::new().unwrap();
        let log = directory.path().join("docker.log");
        let docker = directory.path().join("docker");
        fs::write(
            &docker,
            format!("#!/bin/sh\necho \"$@\" >> {}\n", log.display()),
        )
        .unwrap();
        fs::set_permissions(&docker, fs::Permissions::from_mode(0o755)).unwrap();
        // As after a panic or an early return between start() and close().
        drop(sidecar(
            docker.to_string_lossy().into_owned(),
            directory.path(),
        ));
        assert_eq!(
            fs::read_to_string(&log).unwrap(),
            "rm --force tasktrace-agentscry-test\n"
        );
    }

    #[test]
    fn stop_gives_up_on_a_sidecar_that_survives_sigkill() {
        let directory = TempDir::new().unwrap();
        let docker = fake_docker(directory.path(), "true 0", 1);
        let mut sidecar = sidecar(docker, directory.path());
        let started = Instant::now();
        let error = sidecar
            .stop(Duration::from_millis(100), &mut || Ok(()))
            .unwrap_err();
        assert!(
            error.contains("still running after SIGINT and SIGKILL"),
            "{error}"
        );
        assert!(error.contains("kill failed"), "{error}");
        assert!(started.elapsed() < Duration::from_secs(5));
        assert!(!sidecar.removed);
        sidecar.close().unwrap();
        assert!(sidecar.removed);
    }

    #[test]
    fn an_invalid_capture_fails_the_evidence_bundle() {
        let directory = TempDir::new().unwrap();
        fs::create_dir(directory.path().join(DIRECTORY)).unwrap();
        fs::write(directory.path().join(DIRECTORY).join(RAW_FILE), "EPOCH\n").unwrap();
        let bundle = || {
            json!({
                "profilers": [{"profiler_id": "cgroup-cpu"}],
                "artifacts": [],
                "provenance": {"profile_request": {
                    "profilers": ["cgroup-memory"],
                    "configuration": {"cgroup-cpu": {}},
                }},
                "extensions": {
                    "evidence_status": "valid",
                    "evidence_invalid_reasons": [],
                    "all_selected_profilers_valid": true,
                    "all_selected_profilers_usable": true,
                    "profiler_statuses": {"cgroup-cpu": "valid"},
                    "raw_profiler_reports": {"cgroup-cpu": {}},
                },
            })
        };
        let section = |files: Value| {
            json!({
                "status": "valid",
                "reasons": [],
                "files": files,
                "collector": {"image": "ubuntu:24.04", "python": "/usr/bin/python3"},
                "exit_cpu_fraction_of_cgroup": 0.9,
            })
        };
        let raw = json!({"path": format!("{DIRECTORY}/{RAW_FILE}"), "sha256": "abc"});
        let mut valid = bundle();
        add_to_evidence_bundle(
            &mut valid,
            &section(json!({RAW_FILE: raw.clone()})),
            directory.path(),
        )
        .unwrap();
        assert_eq!(valid["extensions"]["all_selected_profilers_valid"], true);
        assert_eq!(
            valid["extensions"]["profiler_statuses"][PROFILER_ID],
            "valid"
        );
        assert_eq!(
            valid["extensions"]["raw_profiler_reports"][PROFILER_ID]["exit_cpu_fraction_of_cgroup"],
            0.9
        );
        let profiler = &valid["profilers"][1];
        assert_eq!(profiler["profiler_id"], PROFILER_ID);
        assert_eq!(profiler["status"], "valid");
        assert_eq!(profiler["intrusive"], true);
        assert_eq!(profiler["stream_ids"], json!([]));
        assert_eq!(profiler["configuration"]["image"], "ubuntu:24.04");
        let request = &valid["provenance"]["profile_request"];
        assert_eq!(request["profilers"], json!(["cgroup-memory", PROFILER_ID]));
        assert_eq!(
            request["configuration"][PROFILER_ID],
            profiler["configuration"]
        );
        assert_eq!(
            valid["artifacts"],
            json!([{
                "artifact_id": format!("{PROFILER_ID}-agentscry-raw-csv"),
                "relative_path": format!("{DIRECTORY}/{RAW_FILE}"),
                "media_type": "text/csv",
                "sha256": "abc",
                "size_bytes": 6,
                "provenance": {},
            }])
        );
        // A listed file that is gone fails the bundle instead of being left out.
        let gone = json!({
            RAW_FILE: raw,
            CAPTURE_FILE: {"path": format!("{DIRECTORY}/{CAPTURE_FILE}"), "sha256": "def"},
        });
        let error =
            add_to_evidence_bundle(&mut bundle(), &section(gone), directory.path()).unwrap_err();
        assert!(error.contains(CAPTURE_FILE), "{error}");
        let mut invalid = bundle();
        add_to_evidence_bundle(
            &mut invalid,
            &json!({"status": "invalid", "reasons": ["lost_events"]}),
            directory.path(),
        )
        .unwrap();
        assert_eq!(invalid["profilers"][1]["status"], "invalid");
        assert_eq!(invalid["profilers"][1]["reasons"], json!(["lost_events"]));
        let extensions = &invalid["extensions"];
        assert_eq!(extensions["evidence_status"], "invalid");
        assert_eq!(extensions["all_selected_profilers_valid"], false);
        assert_eq!(extensions["all_selected_profilers_usable"], false);
        assert_eq!(extensions["profiler_statuses"][PROFILER_ID], "invalid");
        assert_eq!(
            extensions["evidence_invalid_reasons"],
            json!([format!("{PROFILER_ID}: lost_events")])
        );
        assert_eq!(
            extensions["raw_profiler_reports"][PROFILER_ID]["status"],
            "invalid"
        );
    }

    #[test]
    fn the_report_summary_lists_agentscry_like_the_bundle() {
        let summary = || {
            json!({
                "evidence_status": "valid",
                "all_selected_profilers_valid": true,
                "resolved_profiler_ids": ["cgroup-cpu"],
                "intrusive_profiler_ids": [],
                "profilers": [{"profiler_id": "cgroup-cpu"}],
                "profiler_manifests": [{"profiler_id": "cgroup-cpu"}],
            })
        };
        let mut valid = summary();
        add_to_bundle_summary(
            valid.as_object_mut().unwrap(),
            &json!({"status": "valid", "reasons": []}),
        );
        assert_eq!(
            valid["resolved_profiler_ids"],
            json!(["cgroup-cpu", PROFILER_ID])
        );
        assert_eq!(valid["intrusive_profiler_ids"], json!([PROFILER_ID]));
        assert_eq!(valid["profilers"][1]["profiler_id"], PROFILER_ID);
        assert_eq!(valid["profiler_manifests"][1]["status"], "valid");
        assert_eq!(valid["evidence_status"], "valid");
        let mut invalid = summary();
        add_to_bundle_summary(
            invalid.as_object_mut().unwrap(),
            &json!({"status": "invalid", "reasons": ["lost_events"]}),
        );
        assert_eq!(
            invalid["profiler_manifests"][1]["reasons"],
            json!(["lost_events"])
        );
        assert_eq!(invalid["evidence_status"], "invalid");
        assert_eq!(invalid["all_selected_profilers_valid"], false);
    }

    #[test]
    fn stop_reports_a_sidecar_that_left_no_capture_as_invalid() {
        let directory = TempDir::new().unwrap();
        let docker = fake_docker(directory.path(), "false 0", 0);
        let mut sidecar = sidecar(docker, directory.path());
        let section = sidecar
            .stop(Duration::from_secs(1), &mut || Ok(()))
            .unwrap();
        assert!(sidecar.removed);
        assert_eq!(section["status"], "invalid");
        assert!(
            section["reasons"]
                .to_string()
                .contains("AgentScry CSV is unavailable"),
            "{section}"
        );
    }

    #[test]
    fn a_missing_exit_withholds_the_action_cpu_total() {
        let events: Vec<Event> = replay_events()
            .into_iter()
            .filter(|event| !(event.0 == "exit" && event.1 == 302))
            .collect();
        let attribution = attribute_actions(&processes(&events), &replay_report());
        let build = &attribution["actions"][0];
        assert_eq!(build["processes_without_exit"], 1);
        assert_eq!(build["user_sec"], Value::Null);
    }

    #[test]
    fn two_preexisting_processes_forking_in_windows_are_ambiguous() {
        let mut events = replay_events();
        // The helper 500 never exited and forks during action 2.
        events.retain(|event| !(event.0 == "exit" && event.1 == 500));
        events.push(("fork", 600, 6000, 500, 5000, 315, "", "", "", "", ""));
        let attribution = attribute_actions(&processes(&events), &replay_report());
        assert_eq!(attribution["valid"], false);
        assert_eq!(
            attribution["reasons"],
            json!(["ambiguous_replay_controller"])
        );
        assert_eq!(attribution["controller_process_id"], Value::Null);
        assert_eq!(attribution["actions"][0]["process_count"], 0);
    }

    #[test]
    fn a_replay_on_another_clock_cannot_be_attributed() {
        let attribute = |host: Value, replay_offset: Value| {
            let mut document = processes(&replay_events());
            document["attribution_root_clock"] = host;
            let mut replay = replay_report();
            replay["clock_reference"]["time_namespace_monotonic_offset_ns"] = replay_offset;
            attribute_actions(&document, &replay)
        };
        // The host's reading decides; a replay that could not read its own is fine.
        assert_eq!(attribute(host_clock(json!(0)), Value::Null)["valid"], true);
        let no_namespaces = json!({"kernel_has_time_namespaces": false});
        assert_eq!(attribute(no_namespaces, Value::Null)["valid"], true);
        for (host, replay_offset) in [
            (host_clock(json!(5)), json!(0)),
            // The host has time namespaces but could not read the container's.
            (host_clock(Value::Null), Value::Null),
            (Value::Null, json!(0)),
            // The replay contradicts the host.
            (host_clock(json!(0)), json!(5)),
        ] {
            let attribution = attribute(host, replay_offset);
            assert_eq!(attribution["valid"], false);
            assert_eq!(attribution["reasons"], json!(["unalignable_replay_clock"]));
        }
    }

    #[test]
    fn what_a_session_forks_belongs_to_the_action_that_fed_it() {
        // Action 0 opens session 7, whose shell (600) stays up. Action 1 feeds
        // it: the shell forks 610, which forks 611 after the action returned.
        // The shell forks 620 during action 2, which is not a session action.
        let mut events = replay_events();
        events.extend([
            ("fork", 600, 6000, 200, 2000, 140, "", "", "", "", ""),
            ("fork", 610, 6100, 600, 6000, 250, "", "", "", "", ""),
            ("fork", 611, 6110, 610, 6100, 305, "", "", "", "", ""),
            ("exit", 611, 6110, 610, 6100, 308, "", "0", "0.25", "0", "1"),
            ("exit", 610, 6100, 600, 6000, 309, "", "0", "0.5", "0", "1"),
            ("fork", 620, 6200, 600, 6000, 350, "", "", "", "", ""),
            (
                "exit", 620, 6200, 600, 6000, 360, "", "0", "0.125", "0", "1",
            ),
        ]);
        events.sort_by_key(|event| event.5);
        let document = processes(&events);
        let id = |tgid| by_tgid(&document, tgid)["process_id"].clone();
        let mut replay = replay_report();
        replay["actions"][0]["session_id"] = json!("7");
        replay["actions"][1]["session_id"] = json!("7");
        let attribution = attribute_actions(&document, &replay);
        assert_eq!(attribution["valid"], true, "{attribution}");
        let (opened, fed) = (&attribution["actions"][0], &attribution["actions"][1]);
        assert_eq!(opened["root_process_ids"], json!([id(300), id(600)]));
        assert_eq!(fed["root_process_ids"], json!([id(610), id(620)]));
        assert_eq!(fed["process_count"], 3);
        assert_eq!(fed["user_sec"], 0.5 + 0.25 + 0.125);
        // The shell's own CPU cannot be split between the actions it served.
        let crossing = opened["cross_action_process_ids"].as_array().unwrap();
        assert!(crossing.contains(&id(600)), "{opened}");
        assert_eq!(fed["cross_action_process_ids"], json!([id(620)]));
        assert_eq!(attribution["actions"][2]["process_ids"], json!([id(400)]));

        // Without a session, the same forks stay with the action that started them.
        let attribution = attribute_actions(&document, &replay_report());
        assert_eq!(attribution["actions"][0]["process_count"], 7);
        assert_eq!(attribution["actions"][1]["process_count"], 0);
    }

    #[test]
    fn an_action_that_ran_without_a_window_is_not_attributed() {
        let document = processes(&replay_events());
        let attribute = |status: &str| {
            let mut replay = replay_report();
            replay["actions"]
                .as_array_mut()
                .unwrap()
                .push(json!({"action_index": 3, "tool": "exec_command", "status": status}));
            attribute_actions(&document, &replay)
        };
        assert_eq!(attribute("ignored_metadata")["valid"], true);
        assert_eq!(attribute("skipped_not_executed")["valid"], true);
        assert_eq!(attribute("ok")["reasons"], json!(["missing_action_window"]));
    }

    #[test]
    fn counters_the_kernel_cannot_supply_are_null_not_zero() {
        let warnings = [
            "agentscry: --cputime-dev disabled: need list_head.next".to_owned(),
            "agentscry: --acct syscall I/O disabled: CONFIG_TASK_XACCT not enabled".to_owned(),
            "agentscry: --acct runqueue wait disabled: CONFIG_SCHED_INFO not enabled".to_owned(),
        ];
        let unavailable = unavailable_columns(&warnings, Some("0\n"));
        assert_eq!(
            unavailable.keys().collect::<Vec<_>>(),
            [
                "blkio_s",
                "freepg_s",
                "rchar",
                "runq_count",
                "runq_s",
                "swapin_s",
                "syscr",
                "syscw",
                "thrash_count",
                "thrash_s",
                "wchar",
                "wpcopy_s"
            ]
        );
        assert!(unavailable["rchar"].contains("CONFIG_TASK_XACCT"));
        assert!(unavailable["blkio_s"].contains("kernel.task_delayacct"));
        assert!(unavailable_columns(&[], Some("1\n")).is_empty());
        assert!(unavailable_columns(&[], None).is_empty());
        let everything = unavailable_columns(
            &["agentscry: --acct disabled: missing /sys/kernel/btf/vmlinux".to_owned()],
            None,
        );
        assert_eq!(everything.len(), ACCOUNTING_COLUMNS.len() - 3);
        assert!(!everything.contains_key("user") && everything.contains_key("rss_pages"));

        let mut document = processes(&replay_events());
        blank_unavailable_columns(&mut document, &everything);
        let exit = &by_tgid(&document, 301)["exit"];
        assert_eq!(exit["accounting"]["user"], 0.5);
        assert_eq!(exit["accounting"]["rchar"], Value::Null);
        assert_eq!(exit["peak_rss_bytes"], Value::Null);
        assert_eq!(document["unavailable_columns"]["wall"], everything["wall"]);
    }

    #[test]
    fn processes_json_carries_a_failed_sidecar_and_the_host_clock() {
        let directory = TempDir::new().unwrap();
        let events = replay_events();
        fs::write(directory.path().join(RAW_FILE), csv(&events)).unwrap();
        write_json(&directory.path().join(CAPTURE_FILE), &capture(events.len())).unwrap();
        let collector = json!({"attribution_root_clock": host_clock(json!(0))});
        let failed = "AgentScry exited with status 1".to_owned();
        let section = summarize_capture(directory.path(), collector, vec![failed.clone()]);
        assert_eq!(section["status"], "invalid");
        let written = read_json(&directory.path().join(PROCESSES_FILE)).unwrap();
        assert_eq!(written["valid"], false);
        assert_eq!(written["reasons"], json!([failed]));
        assert_eq!(written["attribution_root_clock"], host_clock(json!(0)));
        assert_eq!(
            attribute_actions(&written, &replay_report())["reasons"],
            json!(["process_accounting_invalid"])
        );
    }

    #[test]
    fn the_sidecar_runs_private_copies_of_the_scripts() {
        let source = TempDir::new().unwrap();
        let run = TempDir::new().unwrap();
        for name in SCRIPTS {
            fs::write(source.path().join(name), format!("# {name}\n")).unwrap();
        }
        // Neither a stray module nor stale bytecode follows the scripts.
        fs::write(source.path().join("bcc.py"), "raise SystemExit\n").unwrap();
        fs::create_dir(source.path().join("__pycache__")).unwrap();
        let config = AgentScryConfig {
            dir: source.path().to_owned(),
            image: "ubuntu".to_owned(),
            python: DEFAULT_PYTHON.to_owned(),
        };
        let (private, digests) = config.copy_scripts(run.path()).unwrap();
        assert_eq!(private, run.path().join(SCRIPTS_DIRECTORY));
        let mut copied: Vec<_> = fs::read_dir(&private)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        copied.sort();
        assert_eq!(copied, SCRIPTS);
        for name in SCRIPTS {
            let copy = private.join(name);
            assert_eq!(digests[name], sha256_file(&copy).unwrap());
            assert_eq!(
                fs::metadata(&copy).unwrap().permissions().mode() & 0o777,
                0o444
            );
        }
        // A later change to --agentscry-dir does not reach the copies.
        fs::write(source.path().join(SCRIPTS[0]), "changed\n").unwrap();
        assert_eq!(
            digests[SCRIPTS[0]],
            sha256_file(&private.join(SCRIPTS[0])).unwrap()
        );
    }

    #[test]
    fn an_incomplete_capture_is_kept_but_invalid() {
        let events = replay_events();
        let mut metadata = capture(events.len());
        metadata["complete"] = json!(false);
        metadata["lost_events"] = json!(3);
        let mut document = build_processes(csv(&events).as_bytes(), &metadata, PAGE).unwrap();
        assert_eq!(document["valid"], false);
        assert_eq!(
            document["reasons"],
            json!(["capture_incomplete", "lost_events"])
        );
        assert_eq!(document["process_count"], 7);
        document["attribution_root_clock"] = host_clock(json!(0));
        let attribution = attribute_actions(&document, &replay_report());
        assert_eq!(
            attribution["reasons"],
            json!(["process_accounting_invalid"])
        );
    }

    #[test]
    fn a_count_or_sequence_mismatch_is_invalid() {
        let events = replay_events();
        let document =
            build_processes(csv(&events).as_bytes(), &capture(events.len() + 1), PAGE).unwrap();
        assert_eq!(document["reasons"], json!(["event_count_mismatch"]));
        let text = csv(&events).replacen(",cap\n", ",other\n", 1);
        let document = build_processes(text.as_bytes(), &capture(events.len()), PAGE).unwrap();
        assert_eq!(document["reasons"], json!(["capture_id_mismatch"]));
    }

    #[test]
    fn a_csv_without_accounting_or_identity_columns_is_refused() {
        let text = "EPOCH,COMM,PPID,PID,EXEC_RET,EXIT,ARGS\n1.0,sh,1,2,0,,sh\n";
        let error = build_processes(text.as_bytes(), &capture(1), PAGE).unwrap_err();
        assert!(error.contains("lacks columns USER, SYS"), "{error}");
        assert!(error.contains("ATTR_EVENT_ID"), "{error}");
    }

    #[test]
    fn the_pipeline_section_points_at_the_container_profile_files() {
        let root = TempDir::new().unwrap();
        let container = root.path().join("container_profile");
        fs::create_dir_all(container.join(DIRECTORY)).unwrap();
        let events = replay_events();
        write_json(
            &container.join(DIRECTORY).join(PROCESSES_FILE),
            &processes(&events),
        )
        .unwrap();
        let replay = root.path().join("replay_report.json");
        write_json(&replay, &replay_report()).unwrap();
        let section = json!({
            "status": "valid",
            "files": {"processes.json": {"path": "process_accounting/processes.json", "sha256": "x"}},
        });
        let section = pipeline_section(&section, &container, "container_profile", &replay);
        assert_eq!(
            section["files"]["processes.json"]["path"],
            "container_profile/process_accounting/processes.json"
        );
        let attribution = &section["action_attribution"];
        assert_eq!(attribution["valid"], true, "{section}");
        assert_eq!(
            attribution["path"],
            "container_profile/process_accounting/action_processes.json"
        );
        let written = read_json(&container.join(DIRECTORY).join(ACTIONS_FILE)).unwrap();
        assert_eq!(
            attribution["sha256"],
            sha256_file(&container.join(DIRECTORY).join(ACTIONS_FILE)).unwrap()
        );
        assert_eq!(written["actions"][0]["process_count"], 3);
        let missing = pipeline_section(
            &section,
            &container,
            "container_profile",
            &root.path().join("none.json"),
        );
        assert_eq!(missing["action_attribution"]["valid"], false);
    }

    #[test]
    fn agentscry_options_need_a_directory_an_image_and_both_scripts() {
        let directory = TempDir::new().unwrap();
        let dir = directory.path().to_string_lossy().into_owned();
        let arguments = |dir: Option<&str>, image: Option<&str>| AgentScryArguments {
            dir: dir.map(str::to_owned),
            image: image.map(str::to_owned),
            python: None,
        };
        assert_eq!(arguments(None, None).finish(), Ok(None));
        assert!(arguments(Some(&dir), None)
            .finish()
            .unwrap_err()
            .contains("--agentscry-image"));
        assert!(arguments(None, Some("ubuntu"))
            .finish()
            .unwrap_err()
            .contains("--agentscry-dir"));
        assert!(arguments(Some("relative"), Some("ubuntu"))
            .finish()
            .unwrap_err()
            .contains("absolute"));
        assert!(arguments(Some(&dir), Some("ubuntu"))
            .finish()
            .unwrap_err()
            .contains("agentscry.py"));
        fs::write(directory.path().join("agentscry.py"), "").unwrap();
        std::os::unix::fs::symlink(
            directory.path().join("agentscry.py"),
            directory.path().join("asidentity.py"),
        )
        .unwrap();
        assert!(arguments(Some(&dir), Some("ubuntu"))
            .finish()
            .unwrap_err()
            .contains("not a symlink"));
        fs::remove_file(directory.path().join("asidentity.py")).unwrap();
        fs::write(directory.path().join("asidentity.py"), "").unwrap();
        let config = arguments(Some(&dir), Some("ubuntu"))
            .finish()
            .unwrap()
            .unwrap();
        assert_eq!(config.python, "/usr/bin/python3");
        assert_eq!(config.image, "ubuntu");
        assert!(arguments(Some(&dir), Some("--volume=/:/x"))
            .finish()
            .unwrap_err()
            .contains("not a Docker option"));
    }
}
