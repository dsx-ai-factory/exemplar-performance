// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! A private OpenShell gateway that TaskTrace downloads, starts, and stops itself.
use crate::network_policy::NetworkMode;
use crate::openshell_runtime::{command_text, reject_public_network, shell_quote, OpenShellError};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::env;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read};
use std::net::TcpListener;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const MANAGED_OPENSHELL_VERSION: &str = "0.1.5";
/// The OpenShell CLI a managed gateway's owner hands to its child processes.
pub const CLI_ENV: &str = "TASKTRACE_OPENSHELL_CLI";
pub const CACHE_DIR_ENV: &str = "TASKTRACE_OPENSHELL_CACHE_DIR";
pub const GATEWAY_LOG_FILE: &str = "openshell-gateway.log";
const GATEWAY_NAME: &str = "tasktrace";
const RELEASE_URL: &str = "https://github.com/NVIDIA/OpenShell/releases/download";
/// Docker label the OpenShell driver puts on every sandbox container and volume.
const NAMESPACE_LABEL: &str = "openshell.ai/sandbox-namespace";
const NAMESPACE_PREFIX: &str = "tasktrace-replay";
const OWNER_LOCK: &str = "owner.lock";
/// CLI variables that would point the wrapper at a different gateway or workspace.
const CLI_OVERRIDES: &[&str] = &[
    "OPENSHELL_GATEWAY_ENDPOINT",
    "OPENSHELL_GATEWAY_INSECURE",
    "OPENSHELL_WORKSPACE",
];
const MIN_KERNEL: (u32, u32) = (6, 2);
const MIN_DOCKER_MAJOR: u32 = 28;
const MIN_GLIBC: (u32, u32) = (2, 28);
const START_TIMEOUT: Duration = Duration::from_secs(90);
const STOP_TIMEOUT: Duration = Duration::from_secs(15);
const INTERRUPTED: &str = "interrupted while the managed OpenShell gateway was starting";

/// `(binary, release archive, SHA-256 of the archive)` for each binary.
type Asset = (&'static str, &'static str, &'static str);

fn release_assets(arch: &str) -> Option<[Asset; 2]> {
    match arch {
        "x86_64" => Some([
            (
                "openshell",
                "openshell-x86_64-unknown-linux-musl.tar.gz",
                "ca1ad6e6fbb4a6cd407e95763391b8ecff02912e7d9c467e7ca22696fe80af69",
            ),
            (
                "openshell-gateway",
                "openshell-gateway-x86_64-unknown-linux-gnu.tar.gz",
                "6ed6a6aff420c65250082cc1db48dc6271a6f5eec0e0068133566ffae4aa788b",
            ),
        ]),
        "aarch64" => Some([
            (
                "openshell",
                "openshell-aarch64-unknown-linux-musl.tar.gz",
                "30c949b4ac07a9c8245c1248eb82e4eb241615134fcabf3c9bf30dec7d00addf",
            ),
            (
                "openshell-gateway",
                "openshell-gateway-aarch64-unknown-linux-gnu.tar.gz",
                "125f9f43b8d06da8280c78089904a6da2faa7c4cb03f82db3b31fc980cf6c62d",
            ),
        ]),
        _ => None,
    }
}

/// `~/.cache/tasktrace/openshell/<version>`, which tasktrace-capture also uses.
pub fn cache_root() -> Result<PathBuf, OpenShellError> {
    if let Some(configured) = env::var_os(CACHE_DIR_ENV).filter(|value| !value.is_empty()) {
        return Ok(PathBuf::from(configured));
    }
    let base = env::var_os("XDG_CACHE_HOME")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            env::var_os("HOME")
                .filter(|value| !value.is_empty())
                .map(|home| PathBuf::from(home).join(".cache"))
        })
        .ok_or_else(|| {
            OpenShellError::new(format!(
                "set HOME, XDG_CACHE_HOME, or {CACHE_DIR_ENV} to a directory only you can write"
            ))
        })?;
    Ok(base
        .join("tasktrace")
        .join("openshell")
        .join(MANAGED_OPENSHELL_VERSION))
}

fn leading_version(text: &str) -> Option<(u32, u32)> {
    let mut parts = text.trim().trim_start_matches('v').split(['.', '-', ' ']);
    let major = parts.next()?.parse().ok()?;
    let minor = parts
        .next()?
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .ok()?;
    Some((major, minor))
}

fn kernel_problem(release: Option<&str>) -> Option<String> {
    match release.and_then(leading_version) {
        Some(version) if version >= MIN_KERNEL => None,
        _ => Some(format!(
            "Linux 6.2 or newer with Landlock is required (this host runs {})",
            release.map(str::trim).unwrap_or("an unknown kernel")
        )),
    }
}

fn landlock_problem(lsm: Option<&str>) -> Option<String> {
    let lsm = lsm?;
    (!lsm.trim().split(',').any(|module| module == "landlock")).then(|| {
        "the Landlock LSM is not enabled (add landlock to the kernel's lsm= boot parameter)"
            .to_owned()
    })
}

fn docker_problem(server_version: Result<String, OpenShellError>) -> Option<String> {
    match server_version {
        Ok(version) => match leading_version(&version) {
            Some((major, _)) if major >= MIN_DOCKER_MAJOR => None,
            _ => Some(format!(
                "Docker Engine 28 or newer is required (found {})",
                version.trim()
            )),
        },
        Err(detail) => Some(format!(
            "Docker must be usable without sudo: add your user to the docker group, then log in again ({detail})"
        )),
    }
}

fn glibc_problem(getconf: Option<&str>) -> Option<String> {
    match getconf
        .and_then(|text| text.trim().strip_prefix("glibc "))
        .and_then(leading_version)
    {
        Some(version) if version >= MIN_GLIBC => None,
        _ => Some(
            "openshell-gateway needs glibc 2.28 or newer; use --openshell-gateway existing with a gateway installed another way"
                .to_owned(),
        ),
    }
}

/// What keeps this host from running a managed gateway, if anything.
pub fn host_problems() -> Vec<String> {
    let release = fs::read_to_string("/proc/sys/kernel/osrelease").ok();
    let lsm = fs::read_to_string("/sys/kernel/security/lsm").ok();
    let architecture = (release_assets(env::consts::ARCH).is_none()).then(|| {
        format!(
            "OpenShell publishes Linux x86_64 and aarch64 builds, not {}",
            env::consts::ARCH
        )
    });
    [
        kernel_problem(release.as_deref()),
        landlock_problem(lsm.as_deref()),
        docker_problem(command_text(
            "docker",
            ["version", "--format", "{{.Server.Version}}"],
            "docker version",
        )),
        glibc_problem(
            command_text("getconf", ["GNU_LIBC_VERSION"], "getconf")
                .ok()
                .as_deref(),
        ),
        architecture,
    ]
    .into_iter()
    .flatten()
    .collect()
}

fn unique_suffix() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or_default();
    format!("{}-{nanos:x}", std::process::id())
}

/// Runs `command` like `Command::output`, killing it if `cancelled` turns true first.
fn output_unless_cancelled(
    command: &mut Command,
    cancelled: &dyn Fn() -> bool,
) -> Result<Output, OpenShellError> {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    loop {
        if child.try_wait()?.is_some() {
            return Ok(child.wait_with_output()?);
        }
        if cancelled() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(OpenShellError::new(INTERRUPTED));
        }
        thread::sleep(Duration::from_millis(100));
    }
}

/// Takes an exclusive `flock` on `file`, giving up if `cancelled` turns true while another process holds it.
fn lock_unless_cancelled(file: &File, cancelled: &dyn Fn() -> bool) -> Result<(), OpenShellError> {
    loop {
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            return Ok(());
        }
        let failure = io::Error::last_os_error();
        if failure.kind() != io::ErrorKind::WouldBlock {
            return Err(failure.into());
        }
        if cancelled() {
            return Err(OpenShellError::new(INTERRUPTED));
        }
        thread::sleep(Duration::from_millis(100));
    }
}

fn download(
    url: &str,
    destination: &Path,
    sha256: &str,
    cancelled: &dyn Fn() -> bool,
) -> Result<(), OpenShellError> {
    let temporary = destination.with_file_name(format!(".download-{}", unique_suffix()));
    let result = (|| {
        let mut curl = Command::new("curl");
        curl.args(["-fsSL", "--retry", "3", "--connect-timeout", "30"])
            .args(["--speed-limit", "1", "--speed-time", "60", "-o"])
            .arg(&temporary)
            .arg(url);
        let output = output_unless_cancelled(&mut curl, cancelled).map_err(|failure| {
            if cancelled() {
                failure
            } else {
                OpenShellError::new(format!("curl is required to download OpenShell: {failure}"))
            }
        })?;
        if !output.status.success() {
            return Err(OpenShellError::new(format!(
                "could not download {url}: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            )));
        }
        if format!("{:x}", Sha256::digest(fs::read(&temporary)?)) != sha256 {
            return Err(OpenShellError::new(format!(
                "{url} failed SHA-256 verification"
            )));
        }
        fs::rename(&temporary, destination)?;
        Ok(())
    })();
    let _ = fs::remove_file(&temporary);
    result
}

fn extract(archive: &Path, binary: &str, destination: &Path) -> Result<(), OpenShellError> {
    let staging = destination.with_file_name(format!(".extract-{}", unique_suffix()));
    let result = (|| {
        fs::create_dir(&staging)?;
        let status = Command::new("tar")
            .arg("-xzf")
            .arg(archive)
            .arg("-C")
            .arg(&staging)
            .stdin(Stdio::null())
            .status()?;
        let extracted = staging.join(binary);
        if !status.success() || !extracted.is_file() {
            return Err(OpenShellError::new(format!(
                "{} does not contain {binary}",
                archive.display()
            )));
        }
        fs::set_permissions(&extracted, fs::Permissions::from_mode(0o755))?;
        fs::rename(&extracted, destination)?;
        Ok(())
    })();
    let _ = fs::remove_dir_all(&staging);
    result
}

/// The cached `openshell` CLI and `openshell-gateway`, downloaded on first use.
pub fn ensure_binaries(cancelled: &dyn Fn() -> bool) -> Result<(PathBuf, PathBuf), OpenShellError> {
    let assets = release_assets(env::consts::ARCH).ok_or_else(|| {
        OpenShellError::new(format!(
            "OpenShell publishes no release for {}",
            env::consts::ARCH
        ))
    })?;
    let root = cache_root()?.join(env::consts::ARCH);
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&root)?;
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(root.join(".lock"))?;
    lock_unless_cancelled(&lock, cancelled)?;
    let marker = root.join("installed.json");
    let expected = Value::Object(
        assets
            .iter()
            .map(|(binary, _, sha256)| ((*binary).to_owned(), Value::String((*sha256).to_owned())))
            .collect::<Map<_, _>>(),
    );
    let installed = fs::read_to_string(&marker)
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok());
    if installed.as_ref() != Some(&expected)
        || !assets
            .iter()
            .all(|(binary, ..)| root.join(binary).is_file())
    {
        let _ = fs::remove_file(&marker);
        for (binary, archive, sha256) in assets {
            let path = root.join(archive);
            let url = format!("{RELEASE_URL}/v{MANAGED_OPENSHELL_VERSION}/{archive}");
            let result = download(&url, &path, sha256, cancelled)
                .and_then(|()| extract(&path, binary, &root.join(binary)));
            let _ = fs::remove_file(&path);
            result?;
        }
        fs::write(&marker, expected.to_string())?;
    }
    drop(lock);
    Ok((root.join("openshell"), root.join("openshell-gateway")))
}

fn node_tmp() -> PathBuf {
    env::var_os("SLURM_TMPDIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(env::temp_dir)
}

fn uid() -> u32 {
    unsafe { libc::getuid() }
}

fn state_prefix() -> String {
    format!("tasktrace-replay-openshell-gateway-{}-", uid())
}

fn new_owner() -> io::Result<String> {
    let mut bytes = [0u8; 8];
    File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    Ok(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

fn namespace(owner: &str) -> String {
    format!("{NAMESPACE_PREFIX}-{}-{owner}", uid())
}

/// Whether the invocation that created `state_dir` has exited, which releases its owner lock.
fn owner_exited(state_dir: &Path) -> bool {
    File::open(state_dir.join(OWNER_LOCK)).is_ok_and(|lock| unsafe {
        libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) == 0
    })
}

/// `(id, namespace)` of the Docker containers or volumes an OpenShell gateway labelled.
fn namespaced(kind: &str) -> Vec<(String, String)> {
    let (list, ident): (&[&str], &str) = if kind == "container" {
        (&["ps", "-a"], "{{.ID}}")
    } else {
        (&["volume", "ls"], "{{.Name}}")
    };
    let filter = format!("label={NAMESPACE_LABEL}");
    let format = format!("{ident} {{{{.Label \"{NAMESPACE_LABEL}\"}}}}");
    let mut arguments = list.to_vec();
    arguments.extend(["--filter", &filter, "--format", &format]);
    command_text("docker", arguments, "docker")
        .map(|text| {
            text.lines()
                .filter_map(|line| line.split_once(' '))
                .map(|(ident, namespace)| (ident.to_owned(), namespace.to_owned()))
                .collect()
        })
        .unwrap_or_default()
}

/// Force-remove the Docker containers, then volumes, whose namespace `remove` accepts.
fn remove_namespace_resources(remove: impl Fn(&str) -> bool) {
    for (kind, command) in [
        ("container", &["rm", "-f"][..]),
        ("volume", &["volume", "rm", "-f"][..]),
    ] {
        let ids: Vec<String> = namespaced(kind)
            .into_iter()
            .filter(|(_, namespace)| remove(namespace))
            .map(|(ident, _)| ident)
            .collect();
        if !ids.is_empty() {
            let _ = Command::new("docker")
                .args(command)
                .args(&ids)
                .stdin(Stdio::null())
                .output();
        }
    }
}

/// Creates `root` holding its owner lock: locked under a hidden name stale discovery skips, then renamed.
fn create_owned_state(root: &Path) -> io::Result<File> {
    let name = root.file_name().unwrap_or_default().to_string_lossy();
    let hidden = root.with_file_name(format!(".{name}"));
    fs::DirBuilder::new().mode(0o700).create(&hidden)?;
    let locked = File::create(hidden.join(OWNER_LOCK)).and_then(|lock| {
        if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return Err(io::Error::last_os_error());
        }
        fs::rename(&hidden, root)?;
        Ok(lock)
    });
    if locked.is_err() {
        let _ = fs::remove_dir_all(&hidden);
    }
    locked
}

/// This user's gateway state directories in `tmp` whose owner exited, with their sandbox namespaces.
fn stale_states(tmp: &Path) -> Vec<(PathBuf, String)> {
    let prefix = state_prefix();
    fs::read_dir(tmp)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            let owner = name.strip_prefix(&prefix)?.to_owned();
            let path = entry.path();
            (path.is_dir() && owner_exited(&path)).then(|| (path, namespace(&owner)))
        })
        .collect()
}

/// Remove what this user's earlier managed gateways left behind, once the invocation that started each exited.
fn reap_stale_gateways() {
    let stale = stale_states(&node_tmp());
    if stale.is_empty() {
        return;
    }
    remove_namespace_resources(|candidate| {
        stale.iter().any(|(_, namespace)| namespace == candidate)
    });
    for (path, _) in &stale {
        let _ = fs::remove_dir_all(path);
    }
}

fn gateway_toml(namespace: &str) -> String {
    format!(
        "[openshell]\nversion = 2\n\n[openshell.gateway]\ncompute_driver = \"docker\"\n\n[openshell.drivers.docker]\nsandbox_label = \"{namespace}\"\n"
    )
}

fn write_cli_wrapper(
    path: &Path,
    cli: &Path,
    config_home: &Path,
    state_home: &Path,
    tls_dir: &Path,
) -> io::Result<()> {
    let quote = |path: &Path| shell_quote(&path.to_string_lossy());
    fs::write(
        path,
        format!(
            "#!/bin/sh\n# Written by tasktrace: the openshell CLI bound to this invocation's private gateway.\nunset {}\nexport XDG_CONFIG_HOME={} XDG_STATE_HOME={} OPENSHELL_LOCAL_TLS_DIR={} OPENSHELL_GATEWAY={GATEWAY_NAME}\nexec {} \"$@\"\n",
            CLI_OVERRIDES.join(" "),
            quote(config_home),
            quote(state_home),
            quote(tls_dir),
            quote(cli),
        ),
    )?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))
}

/// Inherited OPENSHELL_* settings would reconfigure the gateway; a telemetry opt-out still applies.
fn gateway_environment(command: &mut Command, state_home: &Path, config_home: &Path, tls: &Path) {
    for (key, _) in env::vars_os() {
        let name = key.to_string_lossy();
        if name.starts_with("OPENSHELL_") && name != "OPENSHELL_TELEMETRY_ENABLED" {
            command.env_remove(&key);
        }
    }
    command
        .env("XDG_STATE_HOME", state_home)
        .env("XDG_CONFIG_HOME", config_home)
        .env("OPENSHELL_LOCAL_TLS_DIR", tls)
        .env("NO_COLOR", "1");
}

fn log_tail(path: &Path) -> String {
    let text = fs::read_to_string(path).unwrap_or_default();
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(20)..].join("\n")
}

fn status_connected(stdout: &str) -> bool {
    stdout.lines().any(|line| {
        line.trim()
            .to_ascii_lowercase()
            .strip_prefix("status:")
            .is_some_and(|value| value.trim_start().starts_with("connected"))
    })
}

/// One running private gateway; stopping it removes its sandboxes and state.
pub struct ManagedGateway {
    root: PathBuf,
    namespace: String,
    cli: PathBuf,
    child: Child,
    keep_log: PathBuf,
    stopped: bool,
    _owner_lock: File,
}

/// Removes a starting gateway's state directory unless `start` hands it to a `ManagedGateway`.
struct PendingState(Option<PathBuf>);

impl Drop for PendingState {
    fn drop(&mut self) {
        if let Some(root) = self.0.take() {
            let _ = fs::remove_dir_all(root);
        }
    }
}

impl ManagedGateway {
    fn log_path(&self) -> PathBuf {
        self.root.join("gateway.log")
    }

    fn stop(&mut self) {
        if self.stopped {
            return;
        }
        self.stopped = true;
        if matches!(self.child.try_wait(), Ok(None)) {
            let group = -(self.child.id() as libc::pid_t);
            unsafe { libc::kill(group, libc::SIGTERM) };
            let deadline = Instant::now() + STOP_TIMEOUT;
            while matches!(self.child.try_wait(), Ok(None)) && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(100));
            }
            if matches!(self.child.try_wait(), Ok(None)) {
                unsafe { libc::kill(group, libc::SIGKILL) };
                let _ = self.child.wait();
            }
        }
        let namespace = self.namespace.clone();
        remove_namespace_resources(|candidate| candidate == namespace);
        if let Some(parent) = self.keep_log.parent() {
            if parent.is_dir() {
                let _ = fs::copy(self.log_path(), &self.keep_log);
            }
        }
        let _ = fs::remove_dir_all(&self.root);
    }

    fn connect(&mut self, port: u16, cancelled: &dyn Fn() -> bool) -> Result<(), OpenShellError> {
        let endpoint = format!("https://127.0.0.1:{port}");
        let run = |arguments: &[&str]| {
            let mut command = Command::new(&self.cli);
            command
                .args(arguments)
                .env("NO_COLOR", "1")
                .env("OPENSHELL_COLOR", "never");
            output_unless_cancelled(&mut command, cancelled)
        };
        let added = run(&[
            "gateway",
            "add",
            &endpoint,
            "--local",
            "--name",
            GATEWAY_NAME,
        ])?;
        if !added.status.success() {
            return Err(OpenShellError::new(format!(
                "`openshell gateway add` failed: {}",
                String::from_utf8_lossy(&added.stderr).trim()
            )));
        }
        let deadline = Instant::now() + START_TIMEOUT;
        while Instant::now() < deadline {
            if cancelled() {
                return Err(OpenShellError::new(INTERRUPTED));
            }
            if let Some(status) = self.child.try_wait()? {
                return Err(OpenShellError::new(format!(
                    "openshell-gateway exited with {status}:\n{}",
                    log_tail(&self.log_path())
                )));
            }
            if let Ok(output) = run(&["status"]) {
                if output.status.success()
                    && status_connected(&String::from_utf8_lossy(&output.stdout))
                {
                    return Ok(());
                }
            }
            thread::sleep(Duration::from_secs(1));
        }
        Err(OpenShellError::new(format!(
            "openshell-gateway did not report Connected within {}s:\n{}",
            START_TIMEOUT.as_secs(),
            log_tail(&self.log_path())
        )))
    }
}

impl Drop for ManagedGateway {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Deliver SIGTERM to the gateway if this process dies without stopping it.
#[cfg(target_os = "linux")]
fn terminate_with_parent(command: &mut Command) {
    unsafe {
        command.pre_exec(|| {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
            Ok(())
        });
    }
}

#[cfg(not(target_os = "linux"))]
fn terminate_with_parent(_command: &mut Command) {}

fn start(log_dir: &Path, cancelled: &dyn Fn() -> bool) -> Result<ManagedGateway, OpenShellError> {
    let problems = host_problems();
    if !problems.is_empty() {
        return Err(OpenShellError::new(format!(
            "this host cannot run a managed OpenShell gateway:\n  - {}",
            problems.join("\n  - ")
        )));
    }
    let (cli, gateway_binary) = ensure_binaries(cancelled)?;
    reap_stale_gateways();

    let owner = new_owner()?;
    let root = node_tmp().join(format!("{}{owner}", state_prefix()));
    let owner_lock = create_owned_state(&root)?;
    let mut pending = PendingState(Some(root.clone()));
    let (config_home, state_home) = (root.join("config"), root.join("state"));
    let tls = state_home.join("openshell").join("tls");
    fs::create_dir(&config_home)?;
    fs::create_dir(&state_home)?;

    let mut certs = Command::new(&gateway_binary);
    certs
        .args(["generate-certs", "--output-dir"])
        .arg(&tls)
        .args(["--server-san", "host.openshell.internal"])
        .stdin(Stdio::null());
    gateway_environment(&mut certs, &state_home, &config_home, &tls);
    let generated = certs.output();
    match generated {
        Ok(output) if output.status.success() => {}
        Ok(output) => {
            return Err(OpenShellError::new(format!(
                "openshell-gateway generate-certs failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            )));
        }
        Err(failure) => {
            return Err(OpenShellError::new(format!(
                "openshell-gateway generate-certs failed: {failure}"
            )));
        }
    }

    let namespace = namespace(&owner);
    let config = root.join("gateway.toml");
    fs::write(&config, gateway_toml(&namespace))?;
    let wrapper = root.join("openshell");
    write_cli_wrapper(&wrapper, &cli, &config_home, &state_home, &tls)?;
    let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
    let log = File::create(root.join("gateway.log"))?;

    let mut command = Command::new(&gateway_binary);
    command
        .arg("--config")
        .arg(&config)
        .args(["--bind-address", "127.0.0.1", "--port", &port.to_string()])
        .args(["--compute-driver", "docker", "--tls-cert"])
        .arg(tls.join("server").join("tls.crt"))
        .arg("--tls-key")
        .arg(tls.join("server").join("tls.key"))
        .arg("--tls-client-ca")
        .arg(tls.join("ca.crt"))
        .stdin(Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log)
        .process_group(0);
    gateway_environment(&mut command, &state_home, &config_home, &tls);
    terminate_with_parent(&mut command);
    let child = command.spawn()?;
    pending.0 = None;
    let mut gateway = ManagedGateway {
        root,
        namespace,
        cli: wrapper,
        child,
        keep_log: log_dir.join(GATEWAY_LOG_FILE),
        stopped: false,
        _owner_lock: owner_lock,
    };
    gateway.connect(port, cancelled)?;
    Ok(gateway)
}

/// Whether a profile runs a managed gateway; also rejects the public network policy.
pub fn parse_gateway_mode(
    runtime: &str,
    mode: Option<&str>,
    openshell: &str,
    network: NetworkMode,
) -> Result<bool, String> {
    if let Some(other) = mode.filter(|mode| !matches!(*mode, "managed" | "existing")) {
        return Err(format!(
            "invalid choice for --openshell-gateway: {other:?} (choose from 'managed', 'existing')"
        ));
    }
    if runtime != "openshell" {
        if openshell != "openshell" {
            return Err("--openshell requires --runtime openshell".to_owned());
        }
        return match mode {
            Some(_) => Err("--openshell-gateway requires --runtime openshell".to_owned()),
            None => Ok(false),
        };
    }
    reject_public_network(network).map_err(|error| error.to_string())?;
    let managed = mode != Some("existing");
    if managed && openshell != "openshell" {
        return Err(
            "--openshell selects the CLI of an existing gateway; add --openshell-gateway existing"
                .to_owned(),
        );
    }
    Ok(managed)
}

/// The OpenShell CLI an ancestor's managed gateway handed down, if any.
pub fn inherited_cli() -> Option<String> {
    env::var_os(CLI_ENV)
        .filter(|value| !value.is_empty())
        .map(|value: OsString| value.to_string_lossy().into_owned())
}

/// The CLI for a managed gateway: an inherited one, or a new one the caller owns until it drops it.
pub fn inherit_or_start(
    log_dir: &Path,
    cancelled: &dyn Fn() -> bool,
) -> Result<(String, Option<ManagedGateway>), OpenShellError> {
    if let Some(cli) = inherited_cli() {
        return Ok((cli, None));
    }
    let gateway = start(log_dir, cancelled)?;
    Ok((gateway.cli.to_string_lossy().into_owned(), Some(gateway)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gateway_mode_defaults_to_managed_for_openshell_only() {
        let parse = |runtime, mode, openshell| {
            parse_gateway_mode(runtime, mode, openshell, NetworkMode::NoNetwork)
        };
        assert_eq!(parse("openshell", None, "openshell"), Ok(true));
        assert_eq!(parse("openshell", Some("managed"), "openshell"), Ok(true));
        assert_eq!(parse("openshell", Some("existing"), "/opt/x"), Ok(false));
        assert_eq!(parse("docker", None, "openshell"), Ok(false));
        let error = |runtime, mode, openshell| parse(runtime, mode, openshell).unwrap_err();
        assert!(error("docker", Some("existing"), "openshell").contains("requires --runtime"));
        assert!(error("docker", None, "/opt/x").contains("--openshell requires --runtime"));
        assert!(error("openshell", None, "/opt/x").contains("add --openshell-gateway existing"));
        assert!(error("openshell", Some("mine"), "openshell").contains("invalid choice"));
        let public = |runtime| parse_gateway_mode(runtime, None, "openshell", NetworkMode::Public);
        assert!(public("openshell").unwrap_err().contains("no public mode"));
        assert_eq!(public("docker"), Ok(false));
    }

    #[test]
    fn versions_parse_from_kernel_docker_and_glibc_strings() {
        assert_eq!(leading_version("6.8.0-100-generic"), Some((6, 8)));
        assert_eq!(
            leading_version("6.12.0-124.38.1.el10_1.x86_64"),
            Some((6, 12))
        );
        assert_eq!(leading_version("29.2.1\n"), Some((29, 2)));
        assert_eq!(leading_version("v0.1.5"), Some((0, 1)));
        assert_eq!(leading_version("unknown"), None);
    }

    #[test]
    fn host_problems_explain_each_unmet_requirement() {
        assert!(kernel_problem(Some("6.8.0-100-generic")).is_none());
        assert!(kernel_problem(Some("4.18.0-553.el8_10.x86_64"))
            .unwrap()
            .contains("4.18.0-553.el8_10.x86_64"));
        assert!(kernel_problem(None).is_some());
        assert!(landlock_problem(Some("lockdown,capability,landlock,yama\n")).is_none());
        assert!(landlock_problem(Some("capability,selinux")).is_some());
        assert!(landlock_problem(None).is_none());
        assert!(docker_problem(Ok("29.2.1\n".to_owned())).is_none());
        assert!(docker_problem(Ok("26.1.3".to_owned()))
            .unwrap()
            .contains("26.1.3"));
        assert!(
            docker_problem(Err(OpenShellError::new("permission denied")))
                .unwrap()
                .contains("docker group")
        );
        assert!(glibc_problem(Some("glibc 2.39\n")).is_none());
        assert!(glibc_problem(Some("glibc 2.17")).is_some());
        assert!(glibc_problem(None).is_some());
    }

    #[test]
    fn connected_status_is_recognized() {
        assert!(status_connected(
            "Server Status\n\n  Gateway: tasktrace\n  Status: Connected\n  Version: 0.1.5\n"
        ));
        assert!(!status_connected("  Status: Disconnected\n"));
        assert!(!status_connected("No gateway configured."));
    }

    /// Another test's child process can hold a copy of a lock for a moment, so the stale set is polled.
    fn settled_stale_states(tmp: &Path, expected: usize) -> Vec<(PathBuf, String)> {
        let mut found = stale_states(tmp);
        for _ in 0..200 {
            if found.len() == expected {
                break;
            }
            thread::sleep(Duration::from_millis(10));
            found = stale_states(tmp);
        }
        found
    }

    #[test]
    fn only_states_whose_owner_exited_are_stale() {
        let tmp = tempfile::tempdir().unwrap();
        let prefix = state_prefix();
        let state = |name: &str| {
            let path = tmp.path().join(name);
            fs::create_dir(&path).unwrap();
            File::create(path.join(OWNER_LOCK)).unwrap()
        };
        drop(state(&format!("{prefix}dead")));
        let live = state(&format!("{prefix}live"));
        assert_eq!(
            unsafe { libc::flock(live.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
            0
        );
        drop(state(&format!(
            "tasktrace-replay-openshell-gateway-{}-other",
            uid() + 1
        )));
        drop(state("unrelated"));
        drop(state(&format!(".{prefix}hidden")));
        fs::create_dir(tmp.path().join(format!("{prefix}starting"))).unwrap();
        assert_eq!(
            settled_stale_states(tmp.path(), 1),
            vec![(tmp.path().join(format!("{prefix}dead")), namespace("dead"))]
        );
        drop(live);
        assert_eq!(settled_stale_states(tmp.path(), 2).len(), 2);
    }

    #[test]
    fn new_state_is_visible_only_once_locked() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join(format!("{}new", state_prefix()));
        let lock = create_owned_state(&root).unwrap();
        let names: Vec<_> = fs::read_dir(tmp.path())
            .unwrap()
            .flatten()
            .map(|entry| entry.file_name())
            .collect();
        assert_eq!(names, [root.file_name().unwrap()]);
        assert!(!owner_exited(&root));
        drop(lock);
        assert_eq!(settled_stale_states(tmp.path(), 1).len(), 1);
    }

    #[test]
    fn cancellation_stops_a_running_helper() {
        let started = Instant::now();
        let error = output_unless_cancelled(Command::new("sleep").arg("30"), &|| true).unwrap_err();
        assert_eq!(error.to_string(), INTERRUPTED);
        assert!(started.elapsed() < Duration::from_secs(5));
        let output = output_unless_cancelled(
            Command::new("sh").args(["-c", "echo out; echo err >&2; exit 3"]),
            &|| false,
        )
        .unwrap();
        assert_eq!(output.status.code(), Some(3));
        assert_eq!(
            (&output.stdout[..], &output.stderr[..]),
            (&b"out\n"[..], &b"err\n"[..])
        );
    }

    #[test]
    fn cancellation_stops_the_wait_for_a_connected_gateway() {
        let root = tempfile::tempdir().unwrap();
        let cli = root.path().join("openshell");
        fs::write(
            &cli,
            "#!/bin/sh\n[ \"$1\" = status ] && exec sleep 30\necho added\n",
        )
        .unwrap();
        fs::set_permissions(&cli, fs::Permissions::from_mode(0o755)).unwrap();
        let mut gateway = ManagedGateway {
            root: root.path().to_owned(),
            namespace: "tasktrace-replay-test".to_owned(),
            cli,
            child: Command::new("sleep").arg("30").spawn().unwrap(),
            keep_log: root.path().join("kept.log"),
            stopped: true,
            _owner_lock: File::create(root.path().join(OWNER_LOCK)).unwrap(),
        };
        let started = Instant::now();
        let after_a_moment = || started.elapsed() > Duration::from_millis(300);
        let error = gateway.connect(1, &after_a_moment).unwrap_err();
        assert_eq!(error.to_string(), INTERRUPTED);
        assert!(started.elapsed() < Duration::from_secs(5));
        let _ = gateway.child.kill();
        let _ = gateway.child.wait();
    }

    #[test]
    fn cancellation_stops_the_wait_for_the_cache_lock() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join(".lock");
        let holder = File::create(&path).unwrap();
        lock_unless_cancelled(&holder, &|| false).unwrap();
        let waiter = File::open(&path).unwrap();
        let started = Instant::now();
        let after_a_moment = || started.elapsed() > Duration::from_millis(300);
        let error = lock_unless_cancelled(&waiter, &after_a_moment).unwrap_err();
        assert_eq!(error.to_string(), INTERRUPTED);
        assert!(started.elapsed() < Duration::from_secs(5));
        drop(holder);
        lock_unless_cancelled(&waiter, &|| false).unwrap();
    }

    #[test]
    fn cli_wrapper_binds_the_private_gateway() {
        let root = tempfile::tempdir().unwrap();
        let fake = root.path().join("fake-openshell");
        fs::write(
            &fake,
            "#!/bin/sh\necho \"args=$*\"\necho \"config=$XDG_CONFIG_HOME gw=$OPENSHELL_GATEWAY endpoint=${OPENSHELL_GATEWAY_ENDPOINT:-unset}\"\n",
        )
        .unwrap();
        fs::set_permissions(&fake, fs::Permissions::from_mode(0o755)).unwrap();
        let wrapper = root.path().join("openshell");
        let config = root.path().join("it's config");
        write_cli_wrapper(&wrapper, &fake, &config, root.path(), root.path()).unwrap();
        let output = Command::new(&wrapper)
            .args(["sandbox", "list"])
            .env("OPENSHELL_GATEWAY", "mine")
            .env("OPENSHELL_GATEWAY_ENDPOINT", "https://elsewhere")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("args=sandbox list"));
        assert!(stdout.contains(&format!(
            "config={} gw={GATEWAY_NAME} endpoint=unset",
            config.display()
        )));
    }
}
