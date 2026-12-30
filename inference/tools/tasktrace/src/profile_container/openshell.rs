// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Task-cgroup CPU profiles of replays inside NVIDIA OpenShell sandboxes.

use super::*;
use crate::openshell_runtime::{
    self as runtime, DerivedImageSpec, DownloadEvidence, OpenShellSandbox, SandboxContainers,
    UploadCheck, UploadEvidence,
};

const CONTROLLER_PATH: &str = "/tasktrace-controller/tasktrace";
const MEASUREMENT_BOUNDARY: &str = "host-cgroup-snapshots-around-openshell-sandbox-exec";

impl From<runtime::OpenShellError> for ProfileError {
    fn from(error: runtime::OpenShellError) -> Self {
        Self(error.to_string())
    }
}

/// Uploads are (host file, sandbox path, executable); downloads are (sandbox dir, host dir).
#[derive(Clone, Debug, Default, PartialEq)]
struct Transfers {
    uploads: Vec<(PathBuf, String, bool)>,
    downloads: Vec<(String, PathBuf)>,
}

impl Transfers {
    /// Sandbox directories the derived image must create for the sandbox user.
    fn owned_directories(&self) -> Vec<String> {
        let mut directories = BTreeSet::new();
        for (_, destination, _) in &self.uploads {
            if let Some(parent) = Path::new(destination).parent() {
                directories.insert(parent.to_string_lossy().into_owned());
            }
        }
        for (source, _) in &self.downloads {
            directories.insert(source.clone());
        }
        directories.into_iter().collect()
    }
}

/// Turns read-only file binds into uploads and writable directory binds into downloads.
fn plan_transfers(mounts: &[String]) -> Result<Transfers, ProfileError> {
    let mut transfers = Transfers::default();
    for mount in mounts {
        let invalid = || ProfileError::new(format!("invalid bind mount specification: {mount:?}"));
        let source = PathBuf::from(parse_mount_source(mount).ok_or_else(invalid)?);
        let destination = parse_mount_destination(mount)
            .ok_or_else(invalid)?
            .to_owned();
        let read_only = mount_read_only(mount);
        let parent = Path::new(&destination).parent();
        if !source.is_absolute()
            || !Path::new(&destination).is_absolute()
            || parent.is_none()
            || (read_only && parent == Some(Path::new("/")))
        {
            return Err(ProfileError::new(format!(
                "OpenShell transfers need absolute host and sandbox paths; uploaded files must sit below a top-level directory: {mount:?}"
            )));
        }
        if read_only {
            transfers
                .uploads
                .push((source, destination.clone(), destination == CONTROLLER_PATH));
        } else {
            transfers.downloads.push((destination, source));
        }
    }
    Ok(transfers)
}

fn verify_upload_sources(transfers: &Transfers) -> Result<(), ProfileError> {
    for (source, destination, _) in &transfers.uploads {
        if !source.is_file() {
            return Err(ProfileError::new(format!(
                "OpenShell can upload only regular files; read-only input for {destination} is not a file: {}",
                source.display()
            )));
        }
    }
    Ok(())
}

/// Checks the download targets, which exist only once the output directory is created.
fn verify_download_targets(transfers: &Transfers) -> Result<(), ProfileError> {
    for (destination, source) in &transfers.downloads {
        if !source.is_dir() {
            return Err(ProfileError::new(format!(
                "OpenShell writable output {destination} needs an existing host directory: {}",
                source.display()
            )));
        }
    }
    Ok(())
}

/// Writable sandbox paths beyond [`runtime::BASE_READ_WRITE_PATHS`].
fn read_write_paths(config: &ProfileConfig, transfers: &Transfers) -> Vec<String> {
    let mut paths: BTreeSet<String> = transfers.owned_directories().into_iter().collect();
    if let Some(workdir) = &config.workdir {
        paths.insert(workdir.clone());
    }
    paths.extend(config.openshell_read_write.iter().cloned());
    paths.into_iter().collect()
}

/// Pins HOME to [`runtime::SANDBOX_HOME`] unless the profile sets or unsets it; returns whether it did.
fn default_sandbox_home(environment: &mut Vec<String>) -> bool {
    let mentions_home = environment
        .iter()
        .any(|entry| entry.split('=').next() == Some("HOME"));
    if !mentions_home {
        environment.push(format!("HOME={}", runtime::SANDBOX_HOME));
    }
    !mentions_home
}

pub(super) fn validate(config: &ProfileConfig) -> Result<(), ProfileError> {
    let mut unsupported = Vec::new();
    for (requested, option) in [
        (config.cpu_limit.is_some(), "--cpu-limit"),
        (
            config.memory_limit_bytes.is_some() || config.memory_swap_total_limit_bytes.is_some(),
            "memory limits",
        ),
        (config.memory_enabled(), "memory profiling"),
        (config.scheduler_enabled(), "scheduler concurrency"),
        (config.hardware_enabled(), "hardware counters"),
        (config.proc_stat_comparison, "/proc/stat comparison"),
        (
            config.is_coordinated(),
            "--profile-set and --coordinated-baseline",
        ),
        (
            config.effective_strace_mode() != StraceMode::None,
            "--strace-mode execve/process",
        ),
        (
            config.verification_command.is_some(),
            "--verification-command",
        ),
        (config.run_wave_start_gate, "--run-wave-start-gate"),
        (config.user.is_some(), "a container user override"),
        (
            config
                .network
                .as_deref()
                .is_some_and(|network| network != "none"),
            "named Docker networks",
        ),
    ] {
        if requested {
            unsupported.push(option);
        }
    }
    if !unsupported.is_empty() {
        return Err(ProfileError::new(format!(
            "OpenShell profiles measure task-cgroup CPU only; unsupported with --runtime openshell: {}",
            unsupported.join(", ")
        )));
    }
    runtime::reject_public_network(config.network_policy.effective_mode())?;
    if config.workdir.is_none() {
        return Err(ProfileError::new(
            "--runtime openshell requires a working directory",
        ));
    }
    if config.openshell.trim().is_empty() {
        return Err(ProfileError::new("OpenShell executable must be nonempty"));
    }
    validate_mounts(&config.mounts)?;
    validate_environment(&config.environment)?;
    plan_transfers(&config.mounts)?;
    Ok(())
}

struct StaticPreflight {
    image: Value,
    gateway: Value,
    controller: Value,
    controller_warning: Option<String>,
    transfers: Transfers,
    read_write: Vec<String>,
    policy: String,
}

fn static_preflight(config: &ProfileConfig) -> Result<StaticPreflight, ProfileError> {
    preflight_cgroup_v2(false)?;
    let transfers = plan_transfers(&config.mounts)?;
    verify_upload_sources(&transfers)?;
    let read_write = read_write_paths(config, &transfers);
    let policy = runtime::policy_yaml(&read_write, &config.network_policy)?;
    let image = image_identity(config)?;
    let executable = env::current_exe()?;
    let architecture = match env::consts::ARCH {
        "x86_64" => Some("amd64"),
        "aarch64" => Some("arm64"),
        _ => None,
    };
    let statically_linked = cfg!(target_feature = "crt-static");
    if let (Some(controller), Some(image_architecture)) = (
        architecture,
        image.get("architecture").and_then(Value::as_str),
    ) {
        if controller != image_architecture {
            return Err(ProfileError::new(format!(
                "the TaskTrace controller is built for {controller} but image {} is {image_architecture}; OpenShell runs the uploaded controller inside the image",
                config.image
            )));
        }
    }
    let controller_warning = (!statically_linked).then(|| {
        "the uploaded TaskTrace controller is dynamically linked; images with an older glibc fail with GLIBC_2.xx not found. Run a static (musl) build for --runtime openshell.".to_owned()
    });
    let gateway = runtime::gateway_status(&config.openshell)?;
    Ok(StaticPreflight {
        image,
        gateway,
        controller: json!({
            "path": executable,
            "sha256": sha256_file(&executable)?,
            "statically_linked": statically_linked,
            "architecture": architecture,
        }),
        controller_warning,
        transfers,
        read_write,
        policy,
    })
}

pub(super) fn preflight(config: &ProfileConfig) -> Result<Value, ProfileError> {
    let checks = static_preflight(config)?;
    let mut limitations = vec![
        "The OpenShell sandbox, its Docker workload container, and its cgroup are created at run time; container resolution, CPU placement, and cleanup remain pending.".to_owned(),
        "The measurement window is bounded by host cgroup snapshots around one `openshell sandbox exec`, not by in-sandbox gates; exec startup inside the sandbox is included.".to_owned(),
    ];
    if let Some(warning) = &checks.controller_warning {
        limitations.push(warning.clone());
    }
    Ok(json!({
        "schema_version": "tasktrace-profile-preflight.v1",
        "ready": true,
        "runtime": "openshell",
        "image_identity": checks.image,
        "profile_sets": config.profile_sets,
        "cpuset_cpus": config.cpuset_cpus,
        "allocated_cpus": config.allocated_cpus,
        "proc_stat_comparison": false,
        "scheduler_concurrency": false,
        "hardware_perf": Value::Null,
        "memory_profile": false,
        "checks": [
            {"name": "profile_config", "status": "passed"},
            {"name": "output_directory", "status": "passed"},
            {"name": "cpu_allocation", "status": "passed", "enforcement": if config.cpuset_cpus.is_some() { "docker-update-cpuset" } else { "none" }},
            {"name": "runtime", "status": "passed", "runtime": "openshell", "gateway": checks.gateway},
            {"name": "cgroup_v2", "status": "passed", "required": true, "controllers": ["cpu"]},
            {"name": "image", "status": "passed", "kind": "docker-image"},
            {"name": "controller", "status": "passed", "identity": checks.controller},
            {"name": "sandbox_policy", "status": "passed", "read_write": checks.read_write, "home": runtime::SANDBOX_HOME, "sha256": sha256_bytes(checks.policy.as_bytes())},
        ],
        "limitations": limitations,
    }))
}

/// Everything observed while the sandbox exists.
struct Measurement {
    containers: SandboxContainers,
    workload: ContainerInspection,
    supervisor: Option<ContainerInspection>,
    cgroup: PathBuf,
    cgroup_inode: u64,
    cgroup_device: u64,
    supervisor_cgroup: Option<PathBuf>,
    placement: CpuPlacement,
    uploads: Vec<UploadEvidence>,
    upload_check: UploadCheck,
    prepare_exit_code: Option<i32>,
    baseline_pids: Vec<u32>,
    leaf_before: CpuSourceSnapshot,
    ancestors_before: Vec<CpuSourceSnapshot>,
    leaf_after: CpuSourceSnapshot,
    ancestors_after: Vec<CpuSourceSnapshot>,
    supervisor_before: Option<CpuSourceSnapshot>,
    supervisor_after: Option<CpuSourceSnapshot>,
    exec: runtime::ExecOutcome,
    drain: DescendantDrain,
    namespaces: WorkloadNamespaces,
    downloads: Vec<DownloadEvidence>,
    download_errors: Vec<String>,
}

/// The workload's time namespaces, read while its container is still running.
struct WorkloadNamespaces {
    time: Option<String>,
    time_for_children: Option<String>,
    monotonic_offset_ns: Option<i64>,
}

impl WorkloadNamespaces {
    fn read(pid: u32) -> Self {
        Self {
            time: read_link_text(format!("/proc/{pid}/ns/time")),
            time_for_children: read_link_text(format!("/proc/{pid}/ns/time_for_children")),
            monotonic_offset_ns: time_namespace_offset(pid),
        }
    }
}

/// Reads the workload's processes before running `prepare`, so whatever it leaves running is a survivor.
fn baseline_before_prepare<T>(
    cgroup: &Path,
    prepare: impl FnOnce() -> Result<T, ProfileError>,
) -> Result<(BTreeSet<u32>, T), ProfileError> {
    let mut baseline = BTreeSet::new();
    read_cgroup_pids(cgroup, &mut baseline)?;
    Ok((baseline, prepare()?))
}

/// Unsets use an `env -u` prefix because `sandbox exec --env` can only set variables.
fn replay_argv(config: &ProfileConfig, command: &str) -> Vec<String> {
    let unsets: Vec<&String> = config
        .environment
        .iter()
        .filter(|entry| !entry.contains('='))
        .collect();
    let mut argv = Vec::new();
    if !unsets.is_empty() {
        argv.push("/usr/bin/env".to_owned());
        for name in unsets {
            argv.extend(["-u".to_owned(), name.clone()]);
        }
    }
    argv.extend([config.shell.clone(), "-c".to_owned(), command.to_owned()]);
    argv
}

fn exec_environment(config: &ProfileConfig) -> Vec<String> {
    config
        .environment
        .iter()
        .filter(|entry| entry.contains('='))
        .cloned()
        .collect()
}

fn measure(
    config: &ProfileConfig,
    sandbox: &OpenShellSandbox,
    transfers: &Transfers,
    controller_digest: &str,
    staging: &Path,
    output_dir: &Path,
    cancelled: &dyn Fn() -> bool,
) -> Result<Measurement, ProfileError> {
    let containers = runtime::find_sandbox_containers(&config.docker, sandbox.name())?;
    if let Some(cpus) = &config.cpuset_cpus {
        runtime::apply_cpuset(&config.docker, &containers.workload, cpus)?;
    }
    let workload = inspect_container(&config.docker, &containers.workload)?;
    let namespaces = WorkloadNamespaces::read(workload.pid);
    let supervisor = containers
        .supervisor
        .as_deref()
        .map(|name| inspect_container(&config.docker, name))
        .transpose()?;
    let cgroup = cgroup_for_pid(workload.pid)?;
    let cgroup_metadata = fs::metadata(&cgroup)?;
    let supervisor_cgroup = supervisor
        .as_ref()
        .map(|inspection| cgroup_for_pid(inspection.pid))
        .transpose()?;
    if supervisor_cgroup.as_ref() == Some(&cgroup) {
        return Err(ProfileError::new(
            "OpenShell workload and supervisor containers share one cgroup; task CPU cannot be separated",
        ));
    }
    let placement = validate_cpu_placement(
        config,
        workload.pid,
        &cgroup,
        &workload.cpuset_cpus,
        workload.nano_cpus,
    )?;
    let mut uploads = Vec::new();
    for (index, (source, destination, executable)) in transfers.uploads.iter().enumerate() {
        let evidence = runtime::upload_file(
            &config.docker,
            &containers.workload,
            source,
            destination,
            *executable,
            &staging.join(format!("upload-{index}")),
        )?;
        if destination == CONTROLLER_PATH && evidence.sha256 != controller_digest {
            return Err(ProfileError::new(format!(
                "the uploaded TaskTrace controller differs from the one identified at preflight ({controller_digest})"
            )));
        }
        uploads.push(evidence);
    }
    let upload_check = sandbox.verify_uploads(&uploads)?;
    let workdir = config.workdir.as_deref();
    let environment = exec_environment(config);
    let (baseline, prepare_exit_code) = baseline_before_prepare(&cgroup, || {
        let Some(prepare) = &config.prepare_command else {
            return Ok(None);
        };
        let outcome = sandbox.exec_to_files(
            workdir,
            &environment,
            &replay_argv(config, prepare),
            &output_dir.join("prepare.stdout.txt"),
            &output_dir.join("prepare.stderr.txt"),
            cancelled,
        )?;
        atomic_write(
            &output_dir.join("prepare_exit_code"),
            format!("{}\n", outcome.exit_code).as_bytes(),
        )?;
        if outcome.exit_code != 0 {
            return Err(ProfileError::new(format!(
                "OpenShell prepare command failed with exit code {}; see {}",
                outcome.exit_code,
                output_dir.join("prepare.stderr.txt").display()
            )));
        }
        Ok(Some(outcome.exit_code))
    })?;
    let argv = replay_argv(config, &config.command);
    let supervisor_before = supervisor_cgroup.as_deref().map(capture_cpu_source);
    let (leaf_before, ancestors_before) = capture_chain(&cgroup)?;
    let exec = sandbox.exec_to_files(
        workdir,
        &environment,
        &argv,
        &output_dir.join("command.stdout.txt"),
        &output_dir.join("command.stderr.txt"),
        cancelled,
    )?;
    let drain = wait_for_descendants(false, &cgroup, &baseline, None, Some(cancelled), None)?;
    let (leaf_after, ancestors_after) = capture_chain(&cgroup)?;
    let supervisor_after = supervisor_cgroup.as_deref().map(capture_cpu_source);
    let mut downloads = Vec::new();
    let mut download_errors = Vec::new();
    for (source, destination) in &transfers.downloads {
        match runtime::download_directory(&config.docker, &containers.workload, source, destination)
        {
            Ok(evidence) => downloads.push(evidence),
            Err(error) => download_errors.push(error.to_string()),
        }
    }
    if cancelled() {
        return Err(ProfileError::new(
            "interrupted after the replay command finished",
        ));
    }
    Ok(Measurement {
        containers,
        workload,
        supervisor,
        cgroup,
        cgroup_inode: cgroup_metadata.ino(),
        cgroup_device: cgroup_metadata.dev(),
        supervisor_cgroup,
        placement,
        uploads,
        upload_check,
        prepare_exit_code,
        baseline_pids: baseline.into_iter().collect(),
        leaf_before,
        ancestors_before,
        leaf_after,
        ancestors_after,
        supervisor_before,
        supervisor_after,
        exec,
        drain,
        namespaces,
        downloads,
        download_errors,
    })
}

fn supervisor_report(measurement: &Measurement) -> Value {
    let (Some(before), Some(after), Some(container)) = (
        measurement.supervisor_before.as_ref(),
        measurement.supervisor_after.as_ref(),
        measurement.supervisor.as_ref(),
    ) else {
        return json!({
            "available": false,
            "reason": "the OpenShell supervisor container was not found",
            "included_in_task_cpu": false,
        });
    };
    let pair = source_pair_report(before, after, true);
    let usage = |key: &str| {
        pair.pointer(&format!("/cpu_stat_delta/{key}"))
            .and_then(Value::as_u64)
            .map(|value| value as f64 / 1_000_000.0)
    };
    json!({
        "available": pair["evidence_valid"] == Value::Bool(true),
        "container": container.name,
        "cgroup_path": before.relative_path,
        "window_start_ns": before.acquisition_end_ns,
        "window_end_ns": after.acquisition_end_ns,
        "usage_sec": usage("usage_usec"),
        "user_sec": usage("user_usec"),
        "system_sec": usage("system_usec"),
        "evidence_errors": pair["evidence_errors"],
        "included_in_task_cpu": false,
        "meaning": "CPU charged to the OpenShell supervisor container (network proxy and exec relay) between snapshots taken just outside the task window. Sandbox overhead, not task CPU.",
    })
}

/// Rejects an unrelated image retagged under the content-addressed derived tag.
fn extends_base_layers(derived: &Value, base: &Value) -> bool {
    let layers = |image: &Value| image["rootfs"]["layers"].as_array().cloned();
    match (layers(derived), layers(base)) {
        (Some(derived), Some(base)) => !base.is_empty() && derived.starts_with(&base),
        _ => false,
    }
}

/// Reuse or build the derived image for `spec`; returns (tag, built, identity).
fn ensure_derived_image(
    config: &ProfileConfig,
    spec: &DerivedImageSpec,
    base: &Value,
    build_log: &Path,
) -> Result<(String, bool, Value), ProfileError> {
    let tag = spec.tag()?;
    if let Some(identity) = image_identity_for(config, &tag)
        .ok()
        .filter(|identity| extends_base_layers(identity, base))
    {
        return Ok((tag, false, identity));
    }
    let log = File::create(build_log)?;
    let mut child = Command::new(&config.docker)
        .args(["build", "--tag", &tag, "-"])
        .stdin(Stdio::piped())
        .stdout(log.try_clone()?)
        .stderr(log)
        .spawn()
        .map_err(|error| {
            ProfileError::new(format!("unable to execute {:?}: {error}", config.docker))
        })?;
    child
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(spec.dockerfile()?.as_bytes())?;
    let status = child.wait()?;
    if !status.success() {
        return Err(ProfileError::new(format!(
            "building the OpenShell derived image {tag} failed with exit code {}; see {}",
            exit_code(status),
            build_log.display()
        )));
    }
    let identity = image_identity_for(config, &tag)?;
    if !extends_base_layers(&identity, base) {
        return Err(ProfileError::new(format!(
            "derived image {tag} does not extend the base image layers"
        )));
    }
    Ok((tag, true, identity))
}

pub(super) fn run(
    mut config: ProfileConfig,
    cancel_requested: Option<&dyn Fn() -> bool>,
) -> Result<ProfileRun, ProfileError> {
    preflight_output(&config.output_dir)?;
    let _gateway = if config.openshell_managed {
        let (cli, gateway) =
            crate::openshell_managed::inherit_or_start(&config.output_dir, &|| {
                cancellation_requested(cancel_requested)
            })
            .map_err(|error| ProfileError::new(format!("managed OpenShell gateway: {error}")))?;
        config.openshell = cli;
        gateway
    } else {
        None
    };
    let checks = static_preflight(&config)?;
    let home_defaulted = default_sandbox_home(&mut config.environment);
    if cancellation_requested(cancel_requested) {
        return Err(ProfileError::new(
            "profile cancelled before output creation",
        ));
    }
    verify_download_targets(&checks.transfers)?;
    let (output_dir, _output_claim) = create_output(&config.output_dir)?;
    config.output_dir = output_dir.clone();
    let cancelled = || cancellation_requested(cancel_requested);
    let harness = HarnessFile::create()?;
    let profile_run_id = run_id()?;
    let profile_started_at = utc_now()?;
    let run_start_ns = monotonic_ns();
    let controller_digest = checks.controller["sha256"]
        .as_str()
        .expect("controller digest is a string")
        .to_owned();
    let (mut plan, _) = execution_plan(&config, &checks.image, &controller_digest)?;
    let image_id = checks.image["id"]
        .as_str()
        .ok_or_else(|| ProfileError::new("Docker image identity omitted immutable ID"))?
        .to_owned();
    let workdir = config.workdir.clone().expect("validated OpenShell workdir");
    let spec = DerivedImageSpec {
        base_reference: config.image.clone(),
        base_image_id: image_id,
        workdir,
        owned_directories: checks.transfers.owned_directories(),
        writable_trees: config.openshell_read_write.clone(),
    };
    let recipe = spec.recipe()?;
    let derive_start_ns = monotonic_ns();
    let (derived_tag, derived_built, derived_identity) = ensure_derived_image(
        &config,
        &spec,
        &checks.image,
        &output_dir.join("openshell_image_build.log"),
    )?;
    let derive_end_ns = monotonic_ns();
    let policy_path = output_dir.join("openshell_policy.yaml");
    atomic_write(&policy_path, checks.policy.as_bytes())?;
    let policy_sha256 = sha256_bytes(checks.policy.as_bytes());
    if let Some(extensions) = plan.get_mut("extensions").and_then(Value::as_object_mut) {
        extensions.insert(
            "openshell".to_owned(),
            json!({
                "executable": config.openshell,
                "derived_image_id": derived_identity["id"],
                "derived_image_recipe": recipe,
                "policy_sha256": policy_sha256,
                "sandbox_uid": runtime::SANDBOX_UID,
            }),
        );
    }
    let plan_digest = canonical_digest(&plan)?;
    let name = runtime::sandbox_name(u64::from_ne_bytes(random_bytes::<8>()?));
    atomic_write(
        &output_dir.join(runtime::SANDBOX_MARKER_FILE),
        format!("{name}\n").as_bytes(),
    )?;
    let (mut sandbox, create) = OpenShellSandbox::create(
        &config.openshell,
        &config.docker,
        &name,
        &derived_tag,
        &policy_path,
        &output_dir,
    )?;
    let measured = measure(
        &config,
        &sandbox,
        &checks.transfers,
        &controller_digest,
        &harness.directory,
        &output_dir,
        &cancelled,
    );
    let cleanup = sandbox.delete();
    let run_end_ns = monotonic_ns();
    let measurement = match measured {
        Ok(measurement) => measurement,
        Err(error) => {
            let mut message = error.to_string();
            if !cleanup.containers_absent {
                message.push_str(&format!(
                    "; OpenShell sandbox {name} cleanup also failed: {:?}",
                    cleanup.remaining_containers
                ));
            }
            return Err(ProfileError::new(message));
        }
    };
    let command_exit_code = measurement.exec.exit_code;
    atomic_write(
        &output_dir.join("exit_code"),
        format!("{command_exit_code}\n").as_bytes(),
    )?;
    write_cpu_source_artifacts(
        &output_dir,
        &measurement.leaf_before,
        &measurement.leaf_after,
        &measurement.ancestors_before,
        &measurement.ancestors_after,
    )?;
    let measured_start_ns = measurement.leaf_before.acquisition_end_ns;
    let measured_end_ns = measurement.leaf_after.acquisition_end_ns;
    atomic_write(
        &output_dir.join("start_ns"),
        format!("{measured_start_ns}\n").as_bytes(),
    )?;
    atomic_write(
        &output_dir.join("end_ns"),
        format!("{measured_end_ns}\n").as_bytes(),
    )?;
    let root_pid = measurement.workload.pid;
    let identity = json!({
        "runtime": "openshell",
        "sandbox_name": name,
        "container_name": measurement.containers.workload,
        "container_id": measurement.workload.id,
        "root_pid": root_pid,
        "cgroup_path": measurement.cgroup,
        "cgroup_inode": measurement.cgroup_inode,
        "cgroup_device": measurement.cgroup_device,
        "image_identity": checks.image,
        "derived_image_id": derived_identity["id"],
        "time_namespace": measurement.namespaces.time,
        "time_for_children_namespace": measurement.namespaces.time_for_children,
        "time_namespace_monotonic_offset_ns": measurement.namespaces.monotonic_offset_ns,
        "boot_id": fs::read_to_string("/proc/sys/kernel/random/boot_id").ok().map(|value| value.trim().to_owned()),
        "cpu_placement": measurement.placement.to_json(),
    });
    let scope_id = format!("openshell-cgroup-{}", &canonical_digest(&identity)?[..24]);
    let mut cpu = cpu_report(
        &config,
        &scope_id,
        measured_start_ns,
        measured_end_ns,
        &measurement.leaf_before,
        &measurement.leaf_after,
        &measurement.ancestors_before,
        &measurement.ancestors_after,
        &measurement.drain,
    )?;
    let supervisor = supervisor_report(&measurement);
    {
        let object = cpu.as_object_mut().expect("CPU report is an object");
        object.insert(
            "method".to_owned(),
            json!("openshell-workload-container-cgroup-v2-cpu.stat"),
        );
        object.insert("timing_boundary".to_owned(), json!(MEASUREMENT_BOUNDARY));
        object.insert("enforced_cpu_limit_source".to_owned(), Value::Null);
        object.insert(
            "cpuset_enforcement".to_owned(),
            if config.cpuset_cpus.is_some() {
                json!("docker-update-cpuset-on-openshell-workload-container")
            } else {
                Value::Null
            },
        );
        object.insert("supervisor_overhead".to_owned(), supervisor.clone());
        object.insert(
            "exec_client_window".to_owned(),
            json!({
                "start_ns": measurement.exec.start_ns,
                "end_ns": measurement.exec.end_ns,
                "meaning": "Host lifetime of the `openshell sandbox exec` client that ran the replay; nested inside the cgroup snapshot window.",
            }),
        );
    }
    let mut invalid_reasons: Vec<String> = cpu["invalid_reasons"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(ToOwned::to_owned)
        .collect();
    if !cleanup.containers_absent {
        invalid_reasons.push(format!(
            "OpenShell sandbox cleanup could not verify container removal: {:?}",
            cleanup.remaining_containers
        ));
    }
    for error in &measurement.download_errors {
        invalid_reasons.push(format!("OpenShell output download failed: {error}"));
    }
    let profiling_valid = invalid_reasons.is_empty();
    let clock = clock_reference();
    let markers = vec![
        marker("run_start", run_start_ns),
        marker("derived_image_start", derive_start_ns),
        marker("derived_image_end", derive_end_ns),
        marker("sandbox_create_start", create.start_ns),
        marker("sandbox_create_end", create.end_ns),
        marker("upload_check_end", measurement.upload_check.end_ns),
        marker("measured_work_start", measured_start_ns),
        marker("exec_start", measurement.exec.start_ns),
        marker("exec_end", measurement.exec.end_ns),
        marker("measured_work_end", measured_end_ns),
        marker("sandbox_delete_start", cleanup.start_ns),
        marker("sandbox_delete_end", cleanup.end_ns),
        marker("run_end", run_end_ns),
    ];
    let lifecycle = json!({
        "clock_id": "host-monotonic",
        "clock_name": "CLOCK_MONOTONIC",
        "origin_ns": measured_start_ns,
        "start_ns": run_start_ns,
        "end_ns": run_end_ns,
        "lifecycle_markers": markers,
    });
    let scope = json!({
        "scope_id": scope_id,
        "kind": "openshell-workload-container-cgroup-subtree",
        "identity": identity,
        "includes_descendants": true,
        "description": "OpenShell workload container leaf cgroup and its descendants between host snapshots taken immediately before and after the replay's `openshell sandbox exec`. The supervisor container is outside this scope.",
        "extensions": {
            "canonical_clock": "CLOCK_MONOTONIC",
            "measurement_method": "linux-cgroup-v2-descendant-subtree",
            "measurement_boundary": MEASUREMENT_BOUNDARY,
            "run_id": profile_run_id,
        },
    });
    let openshell = json!({
        "schema_version": runtime::RUNTIME_SCHEMA_VERSION,
        "sandbox_name": name,
        "gateway": checks.gateway,
        "derived_image": {
            "tag": derived_tag,
            "built": derived_built,
            "identity": derived_identity,
            "recipe": recipe,
        },
        "policy": {
            "path": policy_path,
            "sha256": policy_sha256,
            "read_write": checks.read_write,
            "run_as_user": runtime::SANDBOX_UID,
        },
        "home": {
            "path": runtime::SANDBOX_HOME,
            "exec_default_applied": home_defaulted,
        },
        "controller": checks.controller,
        "controller_warning": checks.controller_warning,
        "create": {
            "start_ns": create.start_ns,
            "end_ns": create.end_ns,
            "returncode": create.exit_code,
        },
        "transfer": runtime::CONTROLLER_TRANSPORT,
        "upload_check": measurement.upload_check,
        "workload_container": measurement.workload,
        "supervisor_container": measurement.supervisor,
        "supervisor_cgroup_path": measurement.supervisor_cgroup,
        "uploads": measurement.uploads,
        "downloads": measurement.downloads,
        "download_errors": measurement.download_errors,
        "prepare_exit_code": measurement.prepare_exit_code,
        "baseline_cgroup_pids": measurement.baseline_pids,
        "surviving_processes": measurement.drain.remaining,
        "survivor_drain_wait_sec": round(measurement.drain.waited_ns as f64 / 1_000_000_000.0, 9),
        "cleanup": cleanup,
    });
    let mut network_policy = network_report(&config)?;
    if let Some(object) = network_policy.as_object_mut() {
        let allowlist = config.network_policy.effective_mode() == NetworkMode::Allowlist;
        object.insert(
            "enforcement".to_owned(),
            json!({
                "mechanism": "openshell-sandbox-policy",
                "policy_sha256": policy_sha256,
                "network_rules_present": allowlist,
                "allowed_ports": if allowlist { json!(runtime::ALLOWLIST_PORTS) } else { json!([]) },
                "tls": if allowlist { json!("skip") } else { Value::Null },
                "workload_network_mode": measurement.workload.network_mode,
                "egress_probed": false,
                "meaning": "OpenShell's supervisor proxy enforces the sandbox policy (default-deny egress). TaskTrace retains the policy it applied and the workload container's Docker network mode but does not probe egress.",
            }),
        );
    }
    let mut warning = "This OpenShell run reports task-scoped cgroup CPU for the sandbox workload container only. The window is bounded by host cgroup snapshots around `openshell sandbox exec`, so it includes the in-sandbox share of exec startup; supervisor CPU is reported separately under cpu.supervisor_overhead and excluded.".to_owned();
    if let Some(controller_warning) = &checks.controller_warning {
        warning.push(' ');
        warning.push_str(controller_warning);
    }
    let report = json!({
        "schema_version": PROFILE_SCHEMA_VERSION,
        "runtime": "openshell",
        "scope": "disposable-openshell-sandbox",
        "measurement_scope": scope,
        "image": config.image,
        "image_identity": checks.image,
        "container": Value::Null,
        "command": config.command,
        "prepare_command": config.prepare_command,
        "network": legacy_network(&config),
        "network_policy": network_policy,
        "shell": config.shell,
        "strace": {
            "mode": "none",
            "log_path": Value::Null,
            "structured_report_path": Value::Null,
            "raw_artifact": Value::Null,
            "structured_artifact": Value::Null,
            "string_limit": config.string_limit,
        },
        "process_exec": Value::Null,
        "command_exit_code": command_exit_code,
        "docker_returncode": command_exit_code,
        "cpu": cpu,
        "scheduler_concurrency": Value::Null,
        "hardware_perf": Value::Null,
        "memory": Value::Null,
        "warning": warning,
        "run_id": profile_run_id,
        "profile_started_at_utc": profile_started_at,
        "canonical_clock_reference": clock,
        "canonical_lifecycle": lifecycle,
        "verification": {"requested": false},
        "profiling_valid": profiling_valid,
        "profiling_invalid_reasons": invalid_reasons,
        "execution_plan": plan,
        "execution_plan_digest": plan_digest,
        "execution_plan_sha256": plan_digest,
        "openshell": openshell,
    });
    let report_path = output_dir.join("profile_report.json");
    write_json(&report_path, &report)?;
    Ok(ProfileRun {
        report,
        report_path,
        evidence_bundle_path: None,
        command_exit_code,
        checkpoint_image: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(mounts: &[&str]) -> ProfileConfig {
        let mut config = ProfileConfig::new("task:latest", "true", "/tmp/out");
        config.runtime = "openshell".to_owned();
        config.set_untraced_baseline();
        config.allocated_cpus = Some(2.0);
        config.workdir = Some("/app".to_owned());
        config.network_policy = NetworkPolicy::parse("no-network", Vec::<String>::new()).unwrap();
        config.mounts = mounts.iter().map(|mount| (*mount).to_owned()).collect();
        config
    }

    const MOUNTS: &[&str] = &[
        "type=bind,src=/in/trajectory.json,dst=/tasktrace-input/trajectory.json,readonly",
        "type=bind,src=/out/replay,dst=/tasktrace",
        "type=bind,src=/bin/tasktrace,dst=/tasktrace-controller/tasktrace,readonly",
    ];

    #[test]
    fn bind_mounts_translate_to_uploads_and_downloads() {
        let transfers = plan_transfers(&config(MOUNTS).mounts).unwrap();
        assert_eq!(
            transfers.uploads,
            vec![
                (
                    PathBuf::from("/in/trajectory.json"),
                    "/tasktrace-input/trajectory.json".to_owned(),
                    false
                ),
                (
                    PathBuf::from("/bin/tasktrace"),
                    CONTROLLER_PATH.to_owned(),
                    true
                ),
            ]
        );
        assert_eq!(
            transfers.downloads,
            vec![("/tasktrace".to_owned(), PathBuf::from("/out/replay"))]
        );
        assert_eq!(
            transfers.owned_directories(),
            ["/tasktrace", "/tasktrace-controller", "/tasktrace-input"]
        );
        let mut extra = config(MOUNTS);
        extra.openshell_read_write = vec!["/scratch".to_owned()];
        assert_eq!(
            read_write_paths(&extra, &transfers),
            [
                "/app",
                "/scratch",
                "/tasktrace",
                "/tasktrace-controller",
                "/tasktrace-input",
            ]
        );
        for invalid in [
            "type=bind,src=/x,dst=/top-level,readonly",
            "type=bind,src=relative/out,dst=/tasktrace",
        ] {
            assert!(plan_transfers(&[invalid.to_owned()]).is_err(), "{invalid}");
        }
    }

    #[test]
    fn validation_accepts_the_cpu_slice_and_rejects_everything_else() {
        validate(&config(MOUNTS)).unwrap();
        let mut allowlist = config(MOUNTS);
        allowlist.network_policy = NetworkPolicy::parse("allowlist", ["example.com"]).unwrap();
        validate(&allowlist).unwrap();

        let cases: Vec<(Box<dyn Fn(&mut ProfileConfig)>, &str)> = vec![
            (
                Box::new(|config| config.network_policy = NetworkPolicy::default()),
                "no public mode",
            ),
            (
                Box::new(|config| config.cpu_limit = Some(1.0)),
                "--cpu-limit",
            ),
            (
                Box::new(|config| config.memory_profile = true),
                "memory profiling",
            ),
            (
                Box::new(|config| config.scheduler_concurrency = true),
                "scheduler",
            ),
            (
                Box::new(|config| config.proc_stat_comparison = true),
                "/proc/stat",
            ),
            (
                Box::new(|config| config.profile_sets = vec!["cpu-average".to_owned()]),
                "--profile-set",
            ),
            (
                Box::new(|config| config.set_strace_mode("execve").unwrap()),
                "--strace-mode",
            ),
            (
                Box::new(|config| config.run_wave_start_gate = true),
                "--run-wave-start-gate",
            ),
            (
                Box::new(|config| config.verification_command = Some("true".to_owned())),
                "--verification-command",
            ),
            (
                Box::new(|config| config.workdir = None),
                "working directory",
            ),
            (
                Box::new(|config| config.network = Some("bridge".to_owned())),
                "named Docker",
            ),
        ];
        for (mutate, expected) in cases {
            let mut candidate = config(MOUNTS);
            mutate(&mut candidate);
            let error = validate(&candidate).unwrap_err().to_string();
            assert!(error.contains(expected), "{expected}: {error}");
        }
    }

    #[test]
    fn replay_argv_sets_and_unsets_environment_like_docker() {
        let mut config = config(MOUNTS);
        config.environment = vec!["A=1".to_owned(), "HOME".to_owned(), "B=x=y".to_owned()];
        assert_eq!(exec_environment(&config), ["A=1", "B=x=y"]);
        assert_eq!(
            replay_argv(&config, "echo hi"),
            ["/usr/bin/env", "-u", "HOME", "/bin/bash", "-c", "echo hi"]
        );
        config.environment.clear();
        assert_eq!(
            replay_argv(&config, "echo hi"),
            ["/bin/bash", "-c", "echo hi"]
        );
    }

    #[test]
    fn replays_without_a_recorded_environment_get_the_sandbox_home() {
        let mut atif = config(MOUNTS);
        atif.environment = vec!["A=1".to_owned()];
        assert!(default_sandbox_home(&mut atif.environment));
        assert_eq!(exec_environment(&atif), ["A=1", "HOME=/sandbox"]);
        assert_eq!(replay_argv(&atif, "true"), ["/bin/bash", "-c", "true"]);
        assert!(!default_sandbox_home(&mut atif.environment));
        assert_eq!(atif.environment, ["A=1", "HOME=/sandbox"]);
        let mut explicit = vec!["HOME=/work/home".to_owned()];
        assert!(!default_sandbox_home(&mut explicit));
        assert_eq!(explicit, ["HOME=/work/home"]);
        let mut unset = vec!["HOME".to_owned()];
        assert!(!default_sandbox_home(&mut unset));
        assert_eq!(unset, ["HOME"]);
        let mut similar = vec!["HOMEBREW=1".to_owned()];
        assert!(default_sandbox_home(&mut similar));
        assert_eq!(similar, ["HOMEBREW=1", "HOME=/sandbox"]);
    }

    #[test]
    fn survivors_exclude_baseline_processes() {
        let root = tempfile::TempDir::new().unwrap();
        fs::write(root.path().join("cgroup.procs"), "1\n77\n").unwrap();
        let drain =
            |baseline| wait_for_descendants(false, root.path(), &baseline, None, None, None);
        let drained = drain(BTreeSet::from([1, 77])).unwrap();
        assert!(drained.initial.is_empty() && drained.remaining.is_empty());
        let survived = drain(BTreeSet::from([1])).unwrap();
        assert_eq!(survived.remaining.len(), 1);
        assert_eq!(survived.remaining[0]["pid"], json!(77));
        assert!(survived.signaled_term.pids.is_empty() && survived.signaled_kill.pids.is_empty());
    }

    #[test]
    fn processes_the_prepare_command_leaves_running_are_survivors() {
        let root = tempfile::TempDir::new().unwrap();
        let procs = root.path().join("cgroup.procs");
        fs::write(&procs, "1\n").unwrap();
        let (baseline, ()) = baseline_before_prepare(root.path(), || {
            fs::write(&procs, "1\n77\n").unwrap();
            Ok(())
        })
        .unwrap();
        assert_eq!(baseline, BTreeSet::from([1]));
        let drained =
            wait_for_descendants(false, root.path(), &baseline, None, None, None).unwrap();
        assert_eq!(drained.remaining.len(), 1);
        assert_eq!(drained.remaining[0]["pid"], json!(77));
    }

    #[test]
    fn workload_namespaces_are_read_from_the_running_process() {
        let own = WorkloadNamespaces::read(std::process::id());
        assert_eq!(own.time, read_link_text("/proc/self/ns/time"));
        assert_eq!(
            own.time_for_children,
            read_link_text("/proc/self/ns/time_for_children")
        );
        let gone = WorkloadNamespaces::read(u32::MAX);
        assert!(gone.time.is_none() && gone.time_for_children.is_none());
        assert!(gone.monotonic_offset_ns.is_none());
    }

    #[test]
    fn cached_derived_images_must_extend_the_base_layers() {
        let image = |layers: &[&str]| json!({"rootfs": {"layers": layers}});
        let base = image(&["sha256:l1", "sha256:l2"]);
        assert!(extends_base_layers(
            &image(&["sha256:l1", "sha256:l2", "sha256:l3"]),
            &base
        ));
        assert!(!extends_base_layers(
            &image(&["sha256:other", "sha256:l3"]),
            &base
        ));
        assert!(!extends_base_layers(&json!({}), &base));
        assert!(!extends_base_layers(&image(&["sha256:l1"]), &image(&[])));
    }
}
