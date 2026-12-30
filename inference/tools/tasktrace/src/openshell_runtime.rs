// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! NVIDIA OpenShell sandbox lifecycle for cgroup-measured replays.

use crate::network_policy::{NetworkMode, NetworkPolicy};
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::error::Error;
use std::ffi::OsStr;
use std::fmt;
use std::fs::{self, File};
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::ExitStatusExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread;
use std::time::Duration;

pub const RUNTIME_SCHEMA_VERSION: &str = "tasktrace-openshell-runtime.v1";
pub const CONTROLLER_KIND: &str = "rust-openshell-uploaded-binary";
pub const CONTROLLER_TRANSPORT: &str = "docker-cp-into-openshell-workload-container";
/// Non-root user and group every OpenShell sandbox process runs as.
pub const SANDBOX_UID: u32 = 1000;
/// HOME the capture adapter runs agent commands with.
pub const SANDBOX_HOME: &str = "/sandbox";
/// OpenShell rejects longer sandbox names.
const SANDBOX_NAME_MAX_LEN: usize = 19;
const SANDBOX_NAME_PREFIX: &str = "tt-";
/// OpenShell's Docker driver places every sandbox in this workspace.
const DOCKER_WORKSPACE: &str = "default";
const SUPERVISOR_SUFFIX: &str = "-supervisor";
const DERIVED_IMAGE_REPOSITORY: &str = "tasktrace-openshell";
const DERIVED_IMAGE_RECIPE: &str = "tasktrace-openshell-derived-image.v2";
const DERIVED_IMAGE_BASE_LABEL: &str = "org.nvidia.tasktrace.openshell.base-image-id";
const DERIVED_IMAGE_RECIPE_LABEL: &str = "org.nvidia.tasktrace.openshell.recipe";
/// Names the sandbox before it is created, so a supervising `tasktrace run` can remove it.
pub const SANDBOX_MARKER_FILE: &str = "openshell_sandbox_name";
pub const BASE_READ_WRITE_PATHS: &[&str] = &[
    "/dev/null",
    "/dev/ptmx",
    "/dev/pts",
    "/dev/shm",
    "/dev/tty",
    SANDBOX_HOME,
    "/tmp",
    "/var/tmp",
];
/// Same ports as the Docker allowlist proxy.
pub const ALLOWLIST_PORTS: &[u16] = &[80, 443];
const POLL: Duration = Duration::from_millis(10);
const DELETE_POLL: Duration = Duration::from_millis(500);
const TERMINATE_GRACE: Duration = Duration::from_secs(2);
const DELETE_VERIFY_TIMEOUT: Duration = Duration::from_secs(60);
const HELPER_EXEC_TIMEOUT_SEC: &str = "600";

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpenShellError(String);

impl OpenShellError {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for OpenShellError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for OpenShellError {}

impl From<io::Error> for OpenShellError {
    fn from(error: io::Error) -> Self {
        Self(error.to_string())
    }
}

/// OpenShell has no allow-all egress mode.
pub fn reject_public_network(mode: NetworkMode) -> Result<(), OpenShellError> {
    if mode == NetworkMode::Public {
        return Err(OpenShellError::new(
            "--runtime openshell requires network policy no-network or allowlist: OpenShell sandboxes deny egress by default and have no public mode",
        ));
    }
    Ok(())
}

/// Identity kind of the host's Rust controller as the sandbox receives it.
pub fn host_controller_kind(runtime: &str) -> &'static str {
    if runtime == "openshell" {
        CONTROLLER_KIND
    } else {
        "rust-host-mounted-binary"
    }
}

pub fn host_controller_identity(runtime: &str, sha256: &str, container_path: &str) -> Value {
    let mut identity = json!({
        "kind": host_controller_kind(runtime),
        "sha256": sha256,
        "container_path": container_path,
    });
    if runtime == "openshell" {
        identity["transport"] = json!(CONTROLLER_TRANSPORT);
    }
    identity
}

pub fn sandbox_name(random: u64) -> String {
    format!("{SANDBOX_NAME_PREFIX}{random:016x}")
}

fn validate_sandbox_name(name: &str) -> Result<(), OpenShellError> {
    let bytes = name.as_bytes();
    let valid = !bytes.is_empty()
        && bytes.len() <= SANDBOX_NAME_MAX_LEN
        && bytes[0].is_ascii_lowercase()
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'-')
        && !name.ends_with('-');
    if valid {
        Ok(())
    } else {
        Err(OpenShellError::new(format!(
            "invalid OpenShell sandbox name {name:?}: use 1-{SANDBOX_NAME_MAX_LEN} lowercase letters, digits, or '-', starting with a letter"
        )))
    }
}

fn workload_container_prefix(name: &str) -> String {
    format!("openshell-{DOCKER_WORKSPACE}--{name}-")
}

fn exec_arguments<'a>(
    name: &'a str,
    workdir: Option<&'a str>,
    environment: &'a [String],
    timeout_sec: Option<&'a str>,
    argv: impl IntoIterator<Item = &'a str>,
) -> Vec<&'a str> {
    let mut arguments = vec!["sandbox", "exec", "-n", name, "--no-tty"];
    if let Some(workdir) = workdir {
        arguments.extend(["--workdir", workdir]);
    }
    for assignment in environment {
        arguments.extend(["--env", assignment.as_str()]);
    }
    if let Some(timeout) = timeout_sec {
        arguments.extend(["--timeout", timeout]);
    }
    arguments.push("--");
    arguments.extend(argv);
    arguments
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SandboxContainers {
    pub workload: String,
    pub supervisor: Option<String>,
}

/// The workload and supervisor containers of sandbox `name`, matched on their exact prefix.
pub fn sandbox_container_names(
    docker: &str,
    name: &str,
    include_stopped: bool,
) -> Result<Vec<String>, OpenShellError> {
    let prefix = workload_container_prefix(name);
    let filter = format!("name={prefix}");
    let mut arguments = vec!["ps", "--no-trunc", "--filter", &filter];
    arguments.extend(["--format", "{{.Names}}"]);
    if include_stopped {
        arguments.push("--all");
    }
    let listing = command_text(
        docker,
        arguments,
        "unable to list OpenShell sandbox containers",
    )?;
    Ok(listing
        .lines()
        .map(|line| line.trim().trim_start_matches('/'))
        .filter(|line| {
            line.strip_prefix(prefix.as_str())
                .is_some_and(|suffix| !suffix.is_empty())
        })
        .map(ToOwned::to_owned)
        .collect())
}

/// Exactly one running workload container must match.
pub fn find_sandbox_containers(
    docker: &str,
    name: &str,
) -> Result<SandboxContainers, OpenShellError> {
    let names = sandbox_container_names(docker, name, false)?;
    let workloads: Vec<&str> = names
        .iter()
        .map(String::as_str)
        .filter(|candidate| !candidate.ends_with(SUPERVISOR_SUFFIX))
        .collect();
    let workload = match workloads.as_slice() {
        [single] => (*single).to_owned(),
        [] => {
            return Err(OpenShellError::new(format!(
                "no running OpenShell workload container matches {}<id>; TaskTrace measures OpenShell sandboxes only through the Docker driver",
                workload_container_prefix(name)
            )))
        }
        many => {
            return Err(OpenShellError::new(format!(
                "OpenShell sandbox {name:?} resolved to more than one workload container: {}",
                many.join(", ")
            )))
        }
    };
    let supervisor_name = format!("{workload}{SUPERVISOR_SUFFIX}");
    let supervisor = names.contains(&supervisor_name).then_some(supervisor_name);
    Ok(SandboxContainers {
        workload,
        supervisor,
    })
}

fn validate_sandbox_path(path: &str, label: &str) -> Result<(), OpenShellError> {
    let candidate = Path::new(path);
    if !candidate.is_absolute()
        || path == "/"
        || path.len() > 4096
        || path.chars().any(char::is_control)
        || candidate
            .components()
            .any(|component| !matches!(component, Component::RootDir | Component::Normal(_)))
    {
        return Err(OpenShellError::new(format!(
            "{label} must be an absolute, normalized sandbox path other than '/': {path:?}"
        )));
    }
    Ok(())
}

/// The sandbox policy: `read_write` paths writable, and the hosts of an allowlist `network` reachable.
pub fn policy_yaml(
    read_write: &[String],
    network: &NetworkPolicy,
) -> Result<String, OpenShellError> {
    reject_public_network(network.effective_mode())?;
    let mut paths: BTreeSet<&str> = BASE_READ_WRITE_PATHS.iter().copied().collect();
    for path in read_write {
        validate_sandbox_path(path, "OpenShell read-write path")?;
        paths.insert(path);
    }
    let user = SANDBOX_UID.to_string();
    let mut policy = json!({
        "version": 1,
        "filesystem_policy": {"include_workdir": true, "read_only": ["/"], "read_write": paths},
        "landlock": {"compatibility": "best_effort"},
        "process": {"run_as_user": user, "run_as_group": user},
    });
    if network.effective_mode() == NetworkMode::Allowlist {
        let endpoints: Vec<Value> = network
            .allowed_hosts()
            .iter()
            .map(|host| json!({"host": host, "ports": ALLOWLIST_PORTS, "tls": "skip"}))
            .collect();
        policy["network_policies"] = json!({
            "tasktrace_allowlist": {"endpoints": endpoints, "binaries": [{"path": "/**"}]},
        });
    }
    serde_yaml::to_string(&policy)
        .map_err(|error| OpenShellError::new(format!("unable to render OpenShell policy: {error}")))
}

pub fn shell_quote(value: &str) -> String {
    if !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_@%+=:,./-".contains(&byte))
    {
        return value.to_owned();
    }
    format!("'{}'", value.replace('\'', "'\"'\"'"))
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DerivedImageSpec {
    pub base_reference: String,
    pub base_image_id: String,
    /// Chowned recursively to the sandbox user: OpenShell requires a writable WORKDIR.
    pub workdir: String,
    pub owned_directories: Vec<String>,
    /// Paths the policy makes writable, such as ATIF `--patch-root`s, owned recursively by the sandbox user.
    pub writable_trees: Vec<String>,
}

impl DerivedImageSpec {
    fn validate(&self) -> Result<(), OpenShellError> {
        if self.base_reference.trim().is_empty()
            || self.base_reference.contains(char::is_whitespace)
        {
            return Err(OpenShellError::new(
                "OpenShell base image reference must be a nonempty reference without whitespace",
            ));
        }
        let digest = self
            .base_image_id
            .strip_prefix("sha256:")
            .unwrap_or_default();
        if digest.len() != 64 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(OpenShellError::new(
                "OpenShell base image identity must be an immutable sha256 image ID",
            ));
        }
        validate_sandbox_path(&self.workdir, "OpenShell working directory")?;
        for path in &self.owned_directories {
            validate_sandbox_path(path, "OpenShell output directory")?;
        }
        for path in &self.writable_trees {
            validate_sandbox_path(path, "OpenShell writable path")?;
        }
        Ok(())
    }

    /// [`Self::writable_trees`] not already writable through the workdir or [`BASE_READ_WRITE_PATHS`].
    fn sorted_writable_trees(&self) -> Vec<String> {
        let writable = |path: &str| {
            std::iter::once(self.workdir.as_str())
                .chain(BASE_READ_WRITE_PATHS.iter().copied())
                .any(|base| Path::new(path).starts_with(base))
        };
        self.writable_trees
            .iter()
            .filter(|path| !writable(path))
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    /// The transfer directories plus [`SANDBOX_HOME`], each created empty and owned by the sandbox user.
    fn sorted_directories(&self) -> Vec<String> {
        self.owned_directories
            .iter()
            .cloned()
            .chain([SANDBOX_HOME.to_owned()])
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    pub fn dockerfile(&self) -> Result<String, OpenShellError> {
        self.validate()?;
        let owner = format!("{SANDBOX_UID}:{SANDBOX_UID}");
        let directories = self
            .sorted_directories()
            .iter()
            .map(|path| shell_quote(path))
            .collect::<Vec<_>>()
            .join(" ");
        let recursive = std::iter::once(self.workdir.clone())
            .chain(self.sorted_writable_trees())
            .map(|path| shell_quote(&path))
            .collect::<Vec<_>>()
            .join(" ");
        let script = format!(
            "mkdir -p {recursive} {directories} && chown -hR {owner} {recursive} && chown {owner} {directories} && chmod 0755 {}",
            shell_quote(SANDBOX_HOME)
        );
        Ok(format!(
            "# {DERIVED_IMAGE_RECIPE}\nFROM {}\nUSER root\nRUN [\"/bin/sh\", \"-c\", {}]\nWORKDIR {}\nLABEL {DERIVED_IMAGE_RECIPE_LABEL}={} {DERIVED_IMAGE_BASE_LABEL}={}\n",
            self.base_reference,
            json!(script),
            json!(self.workdir),
            json!(DERIVED_IMAGE_RECIPE),
            json!(self.base_image_id),
        ))
    }

    /// Content-addressed, so a cached derived image is reused only for an identical recipe.
    pub fn tag(&self) -> Result<String, OpenShellError> {
        let mut digest = Sha256::new();
        digest.update(DERIVED_IMAGE_RECIPE.as_bytes());
        digest.update([0]);
        digest.update(self.base_image_id.as_bytes());
        digest.update([0]);
        digest.update(self.dockerfile()?.as_bytes());
        let hex = format!("{:x}", digest.finalize());
        Ok(format!("{DERIVED_IMAGE_REPOSITORY}:{}", &hex[..32]))
    }

    pub fn recipe(&self) -> Result<Value, OpenShellError> {
        Ok(json!({
            "recipe": DERIVED_IMAGE_RECIPE,
            "tag": self.tag()?,
            "dockerfile_sha256": format!("{:x}", Sha256::digest(self.dockerfile()?.as_bytes())),
            "base_reference": self.base_reference,
            "base_image_id": self.base_image_id,
            "workdir": self.workdir,
            "owned_directories": self.sorted_directories(),
            "writable_trees": self.sorted_writable_trees(),
            "sandbox_uid": SANDBOX_UID,
            "sandbox_home": SANDBOX_HOME,
        }))
    }
}

fn truncate(value: &str, limit: usize) -> String {
    let trimmed = value.trim();
    if trimmed.chars().count() <= limit {
        trimmed.to_owned()
    } else {
        format!("{}...", trimmed.chars().take(limit).collect::<String>())
    }
}

fn command_output(
    program: &str,
    arguments: impl IntoIterator<Item = impl AsRef<OsStr>>,
) -> Result<std::process::Output, OpenShellError> {
    Command::new(program)
        .args(arguments)
        .stdin(Stdio::null())
        .output()
        .map_err(|error| OpenShellError::new(format!("unable to execute {program:?}: {error}")))
}

/// Stdout of a command that must succeed; `description` prefixes the failure diagnostic.
pub fn command_text(
    program: &str,
    arguments: impl IntoIterator<Item = impl AsRef<OsStr>>,
    description: &str,
) -> Result<String, OpenShellError> {
    let output = command_output(program, arguments)?;
    if !output.status.success() {
        return Err(OpenShellError::new(format!(
            "{description}: {}",
            output_diagnostic(&output)
        )));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn output_diagnostic(output: &std::process::Output) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    truncate(
        if stderr.trim().is_empty() {
            &stdout
        } else {
            &stderr
        },
        600,
    )
}

fn exit_code(status: ExitStatus) -> i32 {
    status
        .code()
        .unwrap_or_else(|| 128 + status.signal().unwrap_or(0))
}

pub fn gateway_status(openshell: &str) -> Result<Value, OpenShellError> {
    let status = command_text(
        openshell,
        ["status"],
        &format!("`{openshell} status` failed (is an OpenShell gateway running and registered?)"),
    )?;
    let version = command_text(openshell, ["--version"], "openshell --version")
        .ok()
        .map(|version| truncate(&version, 200));
    Ok(json!({
        "executable": openshell,
        "version": version,
        "status": truncate(&status, 2000),
    }))
}

#[derive(Clone, Debug)]
pub struct ExecOutcome {
    pub exit_code: i32,
    pub start_ns: u64,
    pub end_ns: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct UploadCheck {
    pub sandbox_uid: String,
    pub start_ns: u64,
    pub end_ns: u64,
}

/// Dropping it without [`OpenShellSandbox::delete`] still deletes the sandbox.
pub struct OpenShellSandbox {
    openshell: String,
    docker: String,
    name: String,
    active: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DeleteEvidence {
    pub delete_returncode: Option<i32>,
    pub delete_diagnostic: String,
    pub containers_absent: bool,
    pub remaining_containers: Vec<String>,
    pub start_ns: u64,
    pub end_ns: u64,
}

/// Delete `name` and wait until Docker no longer lists its containers.
pub fn delete_sandbox(openshell: &str, docker: &str, name: &str) -> DeleteEvidence {
    let start_ns = crate::timebase::monotonic_ns();
    let (delete_returncode, delete_diagnostic) =
        match command_output(openshell, ["sandbox", "delete", name]) {
            Ok(output) => (Some(exit_code(output.status)), output_diagnostic(&output)),
            Err(error) => (None, error.to_string()),
        };
    let deadline = std::time::Instant::now() + DELETE_VERIFY_TIMEOUT;
    let mut remaining = vec!["<not listed>".to_owned()];
    while std::time::Instant::now() < deadline {
        match sandbox_container_names(docker, name, true) {
            Ok(names) if names.is_empty() => {
                remaining.clear();
                break;
            }
            Ok(names) => remaining = names,
            Err(error) => remaining = vec![error.to_string()],
        }
        thread::sleep(DELETE_POLL);
    }
    DeleteEvidence {
        delete_returncode,
        delete_diagnostic,
        containers_absent: remaining.is_empty(),
        remaining_containers: remaining,
        start_ns,
        end_ns: crate::timebase::monotonic_ns(),
    }
}

impl OpenShellSandbox {
    /// Creates the sandbox; `--detach` returns once it accepts `sandbox exec`.
    pub fn create(
        openshell: &str,
        docker: &str,
        name: &str,
        image: &str,
        policy: &Path,
        log_dir: &Path,
    ) -> Result<(Self, ExecOutcome), OpenShellError> {
        validate_sandbox_name(name)?;
        let sandbox = Self {
            openshell: openshell.to_owned(),
            docker: docker.to_owned(),
            name: name.to_owned(),
            active: true,
        };
        let policy = policy.to_string_lossy();
        let mut arguments = vec!["sandbox", "create", "--name", name, "--from", image];
        arguments.extend(["--policy", &policy, "--detach", "--no-tty"]);
        arguments.extend(["--no-auto-providers", "--", "sleep", "infinity"]);
        let stderr = log_dir.join("openshell_create.stderr.txt");
        let outcome = run_to_files(
            openshell,
            &arguments,
            &log_dir.join("openshell_create.stdout.txt"),
            &stderr,
            &|| false,
        )?;
        if outcome.exit_code != 0 {
            let diagnostic = fs::read_to_string(&stderr).unwrap_or_default();
            return Err(OpenShellError::new(format!(
                "`openshell sandbox create` failed with exit code {}: {}",
                outcome.exit_code,
                truncate(&diagnostic, 600)
            )));
        }
        Ok((sandbox, outcome))
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Runs `argv` in the sandbox with output to files; cancellation stops only the CLI client.
    pub fn exec_to_files(
        &self,
        workdir: Option<&str>,
        environment: &[String],
        argv: &[String],
        stdout: &Path,
        stderr: &Path,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<ExecOutcome, OpenShellError> {
        let argv = argv.iter().map(String::as_str);
        let arguments = exec_arguments(&self.name, workdir, environment, None, argv);
        run_to_files(&self.openshell, &arguments, stdout, stderr, cancelled)
    }

    /// Checks inside the sandbox, as its user, that every upload arrived with its SHA-256.
    pub fn verify_uploads(
        &self,
        uploads: &[UploadEvidence],
    ) -> Result<UploadCheck, OpenShellError> {
        let script = "id -u && { [ \"$#\" -eq 0 ] || sha256sum \"$@\"; }";
        let argv = ["/bin/sh", "-c", script, "sh"]
            .into_iter()
            .chain(uploads.iter().map(|upload| upload.destination.as_str()));
        let start_ns = crate::timebase::monotonic_ns();
        let output = command_output(
            &self.openshell,
            exec_arguments(&self.name, None, &[], Some(HELPER_EXEC_TIMEOUT_SEC), argv),
        )?;
        let end_ns = crate::timebase::monotonic_ns();
        let text = String::from_utf8_lossy(&output.stdout);
        let mut lines = text.lines();
        let sandbox_uid = lines.next().unwrap_or_default().trim().to_owned();
        let observed: Vec<&str> = lines
            .map(|line| {
                let line = line.strip_prefix('\\').unwrap_or(line);
                line.split_whitespace().next().unwrap_or_default()
            })
            .collect();
        let expected: Vec<&str> = uploads
            .iter()
            .map(|upload| upload.sha256.as_str())
            .collect();
        if !output.status.success() || observed != expected {
            return Err(OpenShellError::new(format!(
                "uploads did not verify inside OpenShell sandbox {} (exit code {}, expected sha256 {expected:?}, observed {observed:?}): {}",
                self.name,
                exit_code(output.status),
                output_diagnostic(&output)
            )));
        }
        if sandbox_uid != SANDBOX_UID.to_string() {
            return Err(OpenShellError::new(format!(
                "OpenShell sandbox {} runs commands as UID {sandbox_uid:?}, not {SANDBOX_UID}; replays must run as the unprivileged sandbox user",
                self.name
            )));
        }
        Ok(UploadCheck {
            sandbox_uid,
            start_ns,
            end_ns,
        })
    }

    pub fn delete(&mut self) -> DeleteEvidence {
        self.active = false;
        delete_sandbox(&self.openshell, &self.docker, &self.name)
    }
}

impl Drop for OpenShellSandbox {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let _ = command_output(&self.openshell, ["sandbox", "delete", &self.name]);
        }
    }
}

/// Runs the OpenShell CLI with its output in files; cancellation stops only the client.
fn run_to_files(
    openshell: &str,
    arguments: &[&str],
    stdout: &Path,
    stderr: &Path,
    cancelled: &dyn Fn() -> bool,
) -> Result<ExecOutcome, OpenShellError> {
    let stdout = File::create(stdout)?;
    let stderr = File::create(stderr)?;
    let start_ns = crate::timebase::monotonic_ns();
    let mut child = Command::new(openshell)
        .args(arguments)
        .stdin(Stdio::null())
        .stdout(stdout)
        .stderr(stderr)
        .spawn()
        .map_err(|error| {
            OpenShellError::new(format!("unable to execute {openshell:?}: {error}"))
        })?;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if cancelled() {
            terminate(&mut child);
            return Err(OpenShellError::new("OpenShell sandbox exec was cancelled"));
        }
        thread::sleep(POLL);
    };
    Ok(ExecOutcome {
        exit_code: exit_code(status),
        start_ns,
        end_ns: crate::timebase::monotonic_ns(),
    })
}

fn terminate(child: &mut Child) {
    let pid = child.id() as libc::pid_t;
    unsafe {
        libc::kill(pid, libc::SIGTERM);
    }
    let deadline = std::time::Instant::now() + TERMINATE_GRACE;
    while std::time::Instant::now() < deadline {
        if matches!(child.try_wait(), Ok(Some(_))) {
            return;
        }
        thread::sleep(POLL);
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn docker_cp(docker: &str, source: &str, destination: &str) -> Result<(), OpenShellError> {
    let description = format!("`{docker} cp {source} {destination}` failed");
    command_text(docker, ["cp", source, destination], &description).map(drop)
}

#[derive(Clone, Debug, Serialize)]
pub struct UploadEvidence {
    pub source: PathBuf,
    pub destination: String,
    pub bytes: usize,
    pub sha256: String,
    pub mode: &'static str,
}

/// Copies `source` into the workload container, staged so the sandbox user can read it.
pub fn upload_file(
    docker: &str,
    container: &str,
    source: &Path,
    destination: &str,
    executable: bool,
    staged: &Path,
) -> Result<UploadEvidence, OpenShellError> {
    validate_sandbox_path(destination, "OpenShell upload destination")?;
    let bytes = fs::read(source)?;
    let (mode, bits) = if executable {
        ("0555", 0o555)
    } else {
        ("0444", 0o444)
    };
    fs::write(staged, &bytes)?;
    fs::set_permissions(staged, fs::Permissions::from_mode(bits))?;
    docker_cp(
        docker,
        &staged.to_string_lossy(),
        &format!("{container}:{destination}"),
    )?;
    Ok(UploadEvidence {
        source: source.to_owned(),
        destination: destination.to_owned(),
        bytes: bytes.len(),
        sha256: format!("{:x}", Sha256::digest(&bytes)),
        mode,
    })
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct DownloadEvidence {
    pub source: String,
    pub destination: PathBuf,
    pub files: u64,
    pub directories: u64,
    pub symlinks: u64,
    pub bytes: u64,
}

/// Copies `source` out of the workload container into `destination`.
pub fn download_directory(
    docker: &str,
    container: &str,
    source: &str,
    destination: &Path,
) -> Result<DownloadEvidence, OpenShellError> {
    validate_sandbox_path(source, "OpenShell download source")?;
    docker_cp(
        docker,
        &format!("{container}:{source}/."),
        &destination.to_string_lossy(),
    )?;
    let mut evidence = DownloadEvidence {
        source: source.to_owned(),
        destination: destination.to_owned(),
        ..DownloadEvidence::default()
    };
    let mut pending = vec![destination.to_owned()];
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_symlink() {
                evidence.symlinks += 1;
            } else if kind.is_dir() {
                evidence.directories += 1;
                pending.push(entry.path());
            } else {
                evidence.files += 1;
                evidence.bytes += entry.metadata()?.len();
            }
        }
    }
    Ok(evidence)
}

/// Pins the workload container to `cpus` with `docker update --cpuset-cpus`.
pub fn apply_cpuset(docker: &str, container: &str, cpus: &str) -> Result<(), OpenShellError> {
    let description =
        format!("unable to apply --cpuset-cpus {cpus} to OpenShell workload container {container}");
    command_text(
        docker,
        ["update", "--cpuset-cpus", cpus, container],
        &description,
    )
    .map(drop)
}

pub fn read_sandbox_marker(profile_output: &Path) -> Result<Option<String>, OpenShellError> {
    let path = profile_output.join(SANDBOX_MARKER_FILE);
    match fs::read_to_string(&path) {
        Ok(text) => {
            let name = text.trim().to_owned();
            validate_sandbox_name(&name)?;
            Ok(Some(name))
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::MetadataExt;
    use tempfile::TempDir;

    /// A `docker` that appends its arguments to `docker.log` in `root`, then runs `body`.
    fn fake_docker(root: &Path, body: &str) -> String {
        let docker = root.join("docker");
        let log = root.join("docker.log");
        fs::write(
            &docker,
            format!("#!/bin/sh\necho \"$*\" >> {}\n{body}\n", log.display()),
        )
        .unwrap();
        fs::set_permissions(&docker, fs::Permissions::from_mode(0o755)).unwrap();
        docker.to_string_lossy().into_owned()
    }

    #[test]
    fn sandbox_names_fit_the_openshell_limit() {
        let name = sandbox_name(u64::MAX);
        assert_eq!(name, "tt-ffffffffffffffff");
        assert_eq!(name.len(), SANDBOX_NAME_MAX_LEN);
        validate_sandbox_name(&name).unwrap();
        validate_sandbox_name(&sandbox_name(0)).unwrap();
        for invalid in ["", "Tt-1", "tt_1", "1tt", "tt-", "tt-00000000000000000"] {
            assert!(validate_sandbox_name(invalid).is_err(), "{invalid:?}");
        }
    }

    #[test]
    fn only_openshell_uploads_the_controller() {
        assert_eq!(
            host_controller_identity("openshell", "c", "/tasktrace-controller/tasktrace"),
            json!({
                "kind": CONTROLLER_KIND,
                "sha256": "c",
                "container_path": "/tasktrace-controller/tasktrace",
                "transport": CONTROLLER_TRANSPORT,
            })
        );
        assert_eq!(
            host_controller_identity("docker", "d", "/c"),
            json!({"kind": "rust-host-mounted-binary", "sha256": "d", "container_path": "/c"})
        );
    }

    #[test]
    fn container_resolution_requires_one_exact_workload() {
        let root = TempDir::new().unwrap();
        let listing = root.path().join("listing");
        let docker = fake_docker(root.path(), &format!("cat {}", listing.display()));
        let find = |names: &str| {
            fs::write(&listing, names).unwrap();
            find_sandbox_containers(&docker, "tt-1")
        };
        let resolved = find(
            "openshell-default--tt-1-1b2c3d4e-aaaa-bbbb-cccc-0123456789ab\n\
             openshell-default--tt-1-1b2c3d4e-aaaa-bbbb-cccc-0123456789ab-supervisor\n\
             openshell-default--tt-10-ffff-other\n\
             xopenshell-default--tt-1-decoy\n\
             openshell-default--tt-1-\n",
        )
        .unwrap();
        assert_eq!(
            resolved.workload,
            "openshell-default--tt-1-1b2c3d4e-aaaa-bbbb-cccc-0123456789ab"
        );
        assert_eq!(
            resolved.supervisor.as_deref(),
            Some("openshell-default--tt-1-1b2c3d4e-aaaa-bbbb-cccc-0123456789ab-supervisor")
        );

        let without_supervisor = find("openshell-default--tt-1-abc\n").unwrap();
        assert_eq!(without_supervisor.supervisor, None);

        let missing = find("openshell-default--tt-1-abc-supervisor\n")
            .unwrap_err()
            .to_string();
        assert!(missing.contains("Docker driver"), "{missing}");
        let ambiguous = find("openshell-default--tt-1-abc\nopenshell-default--tt-1-def\n")
            .unwrap_err()
            .to_string();
        assert!(ambiguous.contains("more than one"), "{ambiguous}");
        let calls = fs::read_to_string(root.path().join("docker.log")).unwrap();
        assert!(calls.starts_with(
            "ps --no-trunc --filter name=openshell-default--tt-1- --format {{.Names}}\n"
        ));
    }

    #[test]
    fn policy_matches_the_capture_side_shape() {
        let no_network = NetworkPolicy::parse("no-network", Vec::<String>::new()).unwrap();
        let yaml = policy_yaml(
            &["/tasktrace", "/app", "/tmp", "/app"].map(String::from),
            &no_network,
        )
        .unwrap();
        let parsed: serde_yaml::Value = serde_yaml::from_str(&yaml).unwrap();
        assert_eq!(parsed["version"], serde_yaml::Value::from(1));
        let filesystem = &parsed["filesystem_policy"];
        assert_eq!(filesystem["include_workdir"], serde_yaml::Value::from(true));
        assert_eq!(
            filesystem["read_only"],
            serde_yaml::to_value(["/"]).unwrap()
        );
        let mut expected: Vec<&str> = BASE_READ_WRITE_PATHS.to_vec();
        expected.extend(["/app", "/tasktrace"]);
        expected.sort_unstable();
        assert!(expected.contains(&SANDBOX_HOME));
        assert_eq!(
            filesystem["read_write"],
            serde_yaml::to_value(expected).unwrap()
        );
        assert_eq!(
            parsed["landlock"]["compatibility"],
            serde_yaml::Value::from("best_effort")
        );
        for key in ["run_as_user", "run_as_group"] {
            assert_eq!(parsed["process"][key], serde_yaml::Value::from("1000"));
        }
        assert!(parsed.get("network_policies").is_none());

        let allowlist =
            NetworkPolicy::parse("allowlist", ["files.example.com", "Example.com"]).unwrap();
        let yaml = policy_yaml(&["/app".to_owned()], &allowlist).unwrap();
        let parsed: serde_yaml::Value = serde_yaml::from_str(&yaml).unwrap();
        let rule = &parsed["network_policies"]["tasktrace_allowlist"];
        for (index, host) in ["example.com", "files.example.com"].iter().enumerate() {
            let endpoint = &rule["endpoints"][index];
            assert_eq!(endpoint["host"], serde_yaml::Value::from(*host));
            assert_eq!(endpoint["ports"], serde_yaml::to_value([80, 443]).unwrap());
            assert_eq!(endpoint["tls"], serde_yaml::Value::from("skip"));
        }
        assert_eq!(rule["binaries"][0]["path"], serde_yaml::Value::from("/**"));

        let empty_allowlist = NetworkPolicy::parse("allowlist", Vec::<String>::new()).unwrap();
        assert!(!policy_yaml(&[], &empty_allowlist)
            .unwrap()
            .contains("network_policies"));
        assert!(policy_yaml(&[], &NetworkPolicy::default())
            .unwrap_err()
            .to_string()
            .contains("no public mode"));
        for invalid in ["/", "relative", "/a/../b", "/a\nb"] {
            assert!(
                policy_yaml(&[invalid.to_owned()], &no_network).is_err(),
                "{invalid:?}"
            );
        }
    }

    fn spec() -> DerivedImageSpec {
        DerivedImageSpec {
            base_reference: "task@sha256:".to_owned() + &"a".repeat(64),
            base_image_id: format!("sha256:{}", "b".repeat(64)),
            workdir: "/app".to_owned(),
            owned_directories: ["/tasktrace-input", "/tasktrace", "/tasktrace-controller"]
                .map(String::from)
                .to_vec(),
            writable_trees: vec!["/tmp".to_owned()],
        }
    }

    #[test]
    fn derived_image_recipe_is_deterministic_and_owned_by_the_sandbox_user() {
        let dockerfile = spec().dockerfile().unwrap();
        assert!(dockerfile.contains(&format!("FROM task@sha256:{}\n", "a".repeat(64))));
        assert!(dockerfile.contains("USER root\n"));
        assert!(dockerfile.contains(
            "mkdir -p /app /sandbox /tasktrace /tasktrace-controller /tasktrace-input && chown -hR 1000:1000 /app && chown 1000:1000 /sandbox /tasktrace /tasktrace-controller /tasktrace-input && chmod 0755 /sandbox"
        ));
        assert!(dockerfile.starts_with("# tasktrace-openshell-derived-image.v2\n"));
        let mut no_transfers = spec();
        no_transfers.owned_directories.clear();
        assert!(no_transfers.dockerfile().unwrap().contains(
            "mkdir -p /app /sandbox && chown -hR 1000:1000 /app && chown 1000:1000 /sandbox && chmod 0755 /sandbox"
        ));
        assert_ne!(no_transfers.tag().unwrap(), spec().tag().unwrap());
        assert!(dockerfile.contains("WORKDIR \"/app\"\n"));
        assert!(dockerfile.contains(&format!(
            "{DERIVED_IMAGE_BASE_LABEL}=\"sha256:{}\"",
            "b".repeat(64)
        )));
        let tag = spec().tag().unwrap();
        assert!(tag.starts_with("tasktrace-openshell:"));
        assert_eq!(tag.len(), "tasktrace-openshell:".len() + 32);
        let mut reordered = spec();
        reordered.owned_directories.reverse();
        assert_eq!(reordered.tag().unwrap(), tag);
        let mut other_workdir = spec();
        other_workdir.workdir = "/testbed".to_owned();
        assert_ne!(other_workdir.tag().unwrap(), tag);
        let mut unpinned = spec();
        unpinned.base_image_id = "latest".to_owned();
        assert!(unpinned.dockerfile().is_err());
        let mut root_workdir = spec();
        root_workdir.workdir = "/".to_owned();
        assert!(root_workdir.dockerfile().is_err());
    }

    #[test]
    fn derived_image_gives_patch_roots_to_the_sandbox_user() {
        let mut patched = spec();
        patched.writable_trees = [
            "/usr/local/share",
            "/tmp/x",
            "/app/sub",
            "/scratch",
            "/scratch",
        ]
        .map(String::from)
        .to_vec();
        assert!(patched.dockerfile().unwrap().contains(
            "mkdir -p /app /scratch /usr/local/share /sandbox /tasktrace /tasktrace-controller /tasktrace-input && chown -hR 1000:1000 /app /scratch /usr/local/share && chown 1000:1000 /sandbox"
        ));
        assert_eq!(
            patched.recipe().unwrap()["writable_trees"],
            json!(["/scratch", "/usr/local/share"])
        );
        assert_ne!(patched.tag().unwrap(), spec().tag().unwrap());
        let mut covered = spec();
        covered.writable_trees = ["/tmp", "/var/tmp/x", "/app/src", "/sandbox/cache"]
            .map(String::from)
            .to_vec();
        assert_eq!(covered.tag().unwrap(), spec().tag().unwrap());
        let mut root = spec();
        root.writable_trees = vec!["/".to_owned()];
        assert!(root.dockerfile().is_err());
    }

    #[test]
    fn transfers_use_docker_cp_with_readable_staged_copies() {
        let root = TempDir::new().unwrap();
        let log = root.path().join("docker.log");
        let docker = fake_docker(
            root.path(),
            &format!(
                "if [ -d \"$3\" ]; then mkdir \"$3/sub\" && printf 12345 > \"$3/sub/report.json\" && ln -s /etc/passwd \"$3/link\"; else stat -c %a \"$2\" >> {}; fi",
                log.display()
            ),
        );
        let source = root.path().join("private.json");
        fs::write(&source, b"{}").unwrap();
        fs::set_permissions(&source, fs::Permissions::from_mode(0o600)).unwrap();
        let staged = root.path().join("staged");
        let upload = upload_file(&docker, "ctr", &source, "/in/t.json", false, &staged).unwrap();
        assert_eq!(upload.sha256, format!("{:x}", Sha256::digest(b"{}")));
        assert_eq!(fs::metadata(&staged).unwrap().mode() & 0o777, 0o444);
        let executable = root.path().join("staged-exe");
        upload_file(&docker, "ctr", &source, "/c/tt", true, &executable).unwrap();
        assert_eq!(fs::metadata(&executable).unwrap().mode() & 0o777, 0o555);

        let destination = root.path().join("out");
        fs::create_dir(&destination).unwrap();
        let download = download_directory(&docker, "ctr", "/tasktrace", &destination).unwrap();
        assert_eq!(
            (
                download.files,
                download.directories,
                download.symlinks,
                download.bytes
            ),
            (1, 1, 1, 5)
        );
        let calls = fs::read_to_string(&log).unwrap();
        assert!(calls.contains(&format!("cp {} ctr:/in/t.json\n444\n", staged.display())));
        assert!(calls.contains(&format!("cp ctr:/tasktrace/. {}", destination.display())));
        assert!(upload_file(&docker, "ctr", &source, "/a/../b", false, &staged).is_err());
        assert!(download_directory(&docker, "ctr", "relative", &destination).is_err());
    }

    #[test]
    fn sandbox_marker_round_trips_and_rejects_foreign_names() {
        let root = TempDir::new().unwrap();
        assert_eq!(read_sandbox_marker(root.path()).unwrap(), None);
        fs::write(
            root.path().join(SANDBOX_MARKER_FILE),
            "tt-00000000000000ab\n",
        )
        .unwrap();
        assert_eq!(
            read_sandbox_marker(root.path()).unwrap().as_deref(),
            Some("tt-00000000000000ab")
        );
        fs::write(root.path().join(SANDBOX_MARKER_FILE), "--all\n").unwrap();
        assert!(read_sandbox_marker(root.path()).is_err());
    }

    #[test]
    fn uploads_verify_only_as_the_sandbox_user() {
        let root = TempDir::new().unwrap();
        let openshell = root.path().join("openshell");
        let sandbox = |uid: &str| {
            fs::write(&openshell, format!("#!/bin/sh\necho {uid}\n")).unwrap();
            fs::set_permissions(&openshell, fs::Permissions::from_mode(0o755)).unwrap();
            OpenShellSandbox {
                openshell: openshell.to_string_lossy().into_owned(),
                docker: "docker".to_owned(),
                name: "tt-00000000000000ab".to_owned(),
                active: false,
            }
        };
        assert_eq!(
            sandbox("1000").verify_uploads(&[]).unwrap().sandbox_uid,
            "1000"
        );
        let error = sandbox("0").verify_uploads(&[]).unwrap_err().to_string();
        assert!(error.contains("UID \"0\", not 1000"), "{error}");
    }
}
