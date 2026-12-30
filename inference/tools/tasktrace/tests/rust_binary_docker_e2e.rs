// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opt-in real-Docker gate for the native Rust container controller.
//!
//! The gate is ignored by default because it needs daemon access, cgroup v2,
//! a runner-owned cpuset, and a preloaded immutable native image containing
//! Bash. Run it explicitly against the frozen Rust implementation:
//!
//! ```text
//! TASKTRACE_RUST_DOCKER_TEST_IMAGE=sha256:<64-lowercase-hex> \
//! TASKTRACE_RUST_DOCKER_CPUSET=16-19 \
//! cargo test --test rust_binary_docker_e2e -- --ignored --nocapture
//! ```
//!
//! `TASKTRACE_LEGACY_PYTHON` is forced to a nonexistent executable as a negative
//! canary: the native public path must never try to start it.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::env;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output};
use std::thread;
use std::time::{Duration, Instant};
use tempfile::TempDir;

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_tasktrace")
}

fn file_sha256(path: &Path) -> String {
    format!(
        "{:x}",
        Sha256::digest(fs::read(path).expect("read artifact for SHA-256"))
    )
}

fn representative_atif_fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("offline_replayer/tests/fixtures/representative_atif")
        .join("swebenchpro-codex__fixture/agent/trajectory.json")
}

fn command_output(command: &mut Command, description: &str) -> Output {
    command
        .output()
        .unwrap_or_else(|error| panic!("unable to {description}: {error}"))
}

fn assert_success(output: &Output, description: &str) {
    assert!(
        output.status.success(),
        "{description} failed with {:?}\nstdout:\n{}\nstderr:\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

fn immutable_digest(value: &str) -> bool {
    let digest = value.rsplit_once('@').map_or(value, |(_, digest)| digest);
    let Some(hex) = digest.strip_prefix("sha256:") else {
        return false;
    };
    hex.len() == 64
        && hex
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn local_image_id(image: &str) -> String {
    let output = command_output(
        Command::new("docker")
            .arg("image")
            .arg("inspect")
            .arg("--format")
            .arg("{{.Id}}")
            .arg(image),
        "inspect the preloaded Docker fixture image",
    );
    assert_success(&output, "Docker image inspection");
    String::from_utf8(output.stdout)
        .expect("Docker image ID is UTF-8")
        .trim()
        .to_owned()
}

fn scoped_profile_containers(output_dir: &Path) -> Vec<String> {
    let listed = command_output(
        Command::new("docker")
            .arg("ps")
            .arg("--all")
            .arg("--filter")
            .arg("name=tasktrace-profile-")
            .arg("--format")
            .arg("{{.ID}}"),
        "list profiler containers",
    );
    assert_success(&listed, "Docker profiler-container listing");
    let expected_source = output_dir
        .canonicalize()
        .expect("canonicalize Rust Docker E2E output directory");
    let mut matched = Vec::new();
    for id in String::from_utf8_lossy(&listed.stdout)
        .lines()
        .filter(|line| !line.is_empty())
    {
        let inspected = command_output(
            Command::new("docker").arg("inspect").arg(id),
            "inspect a profiler container",
        );
        if !inspected.status.success() {
            // A correctly cleaned container can disappear between list and
            // inspect; any still-observable scoped container is checked below.
            continue;
        }
        let payload: Value = serde_json::from_slice(&inspected.stdout)
            .expect("parse Docker container inspection JSON");
        let Some(container) = payload.as_array().and_then(|items| items.first()) else {
            continue;
        };
        let scoped = container["Mounts"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|mount| {
                mount["Destination"].as_str() == Some("/tasktrace-profile-output")
                    && mount["Source"]
                        .as_str()
                        .map(Path::new)
                        .and_then(|source| source.canonicalize().ok())
                        .as_deref()
                        == Some(expected_source.as_path())
            });
        if scoped {
            matched.push(id.to_owned());
        }
    }
    matched
}

fn labelled_containers(label: &str, status: Option<&str>) -> Vec<String> {
    let mut command = Command::new("docker");
    command
        .arg("ps")
        .arg("--all")
        .arg("--quiet")
        .arg("--filter")
        .arg(format!("label=tasktrace.pause-on-launch={label}"));
    if let Some(status) = status {
        command.arg("--filter").arg(format!("status={status}"));
    }
    let listed = command_output(&mut command, "list labelled profiler containers");
    assert_success(&listed, "Docker labelled-container listing");
    String::from_utf8_lossy(&listed.stdout)
        .lines()
        .map(str::to_owned)
        .collect()
}

/// User plus system CPU ticks a process has used, from `/proc/PID/stat`.
fn cpu_ticks(pid: u32) -> u64 {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).expect("read profiler CPU time");
    let (_, fields) = stat.rsplit_once(')').expect("stat names the command");
    // The split starts at field 3, so utime and stime (fields 14 and 15) are 11 and 12.
    let fields: Vec<&str> = fields.split_whitespace().collect();
    fields[11].parse::<u64>().expect("utime") + fields[12].parse::<u64>().expect("stime")
}

/// Profiles still running when the test ends: SIGTERM lets each one remove its
/// paused container, so a failed assertion leaves nothing behind.
struct RunningProfiles(Vec<Child>);

impl RunningProfiles {
    fn cpu_ticks(&self) -> Vec<u64> {
        self.0.iter().map(|child| cpu_ticks(child.id())).collect()
    }
}

impl Drop for RunningProfiles {
    fn drop(&mut self) {
        for child in &mut self.0 {
            if matches!(child.try_wait(), Ok(None)) {
                unsafe {
                    libc::kill(child.id() as libc::pid_t, libc::SIGTERM);
                }
                let _ = child.wait();
            }
        }
    }
}

#[test]
#[ignore = "requires Docker and a native Rust profile-container controller"]
fn rust_controller_profiles_one_container_and_removes_its_sandbox() {
    let image = env::var("TASKTRACE_RUST_DOCKER_TEST_IMAGE")
        .expect("set TASKTRACE_RUST_DOCKER_TEST_IMAGE to a preloaded immutable image");
    assert!(
        immutable_digest(&image),
        "TASKTRACE_RUST_DOCKER_TEST_IMAGE must be repo@sha256:<64 lowercase hex> or a local image ID"
    );
    let cpuset = env::var("TASKTRACE_RUST_DOCKER_CPUSET")
        .expect("set TASKTRACE_RUST_DOCKER_CPUSET to runner-owned logical CPUs");

    let server = command_output(
        Command::new("docker")
            .arg("version")
            .arg("--format")
            .arg("{{.Server.Version}}"),
        "query the Docker server",
    );
    assert_success(&server, "Docker server preflight");
    let expected_image_id = local_image_id(&image);

    let temp = TempDir::new().expect("create temporary Docker E2E root");
    let output_dir = temp.path().join("container-profile");
    let result = command_output(
        Command::new(binary())
            .arg("profile")
            .arg("container")
            .arg("--image")
            .arg(&image)
            .arg("--cpuset-cpus")
            .arg(&cpuset)
            .arg("--workdir")
            .arg("/tmp")
            .arg("--network-policy")
            .arg("no-network")
            .arg("--strace-mode")
            .arg("none")
            .arg("--profile-set")
            .arg("cpu-average")
            .arg("--command")
            .arg("python -c 'import time; end=time.monotonic()+0.2; exec(\"while time.monotonic() < end: pass\")'")
            .arg("--output-dir")
            .arg(&output_dir)
            .env(
                "TASKTRACE_LEGACY_PYTHON",
                temp.path().join("python-fallback-must-not-run"),
            ),
        "run the native Rust Docker profile",
    );
    assert_success(&result, "native Rust Docker profile");

    let report: Value = serde_json::from_slice(
        &fs::read(output_dir.join("profile_report.json")).expect("read Docker profile report"),
    )
    .expect("parse Docker profile report JSON");
    assert_eq!(
        report["schema_version"].as_str(),
        Some("container-command-profile.v1")
    );
    assert_eq!(report["runtime"].as_str(), Some("docker"));
    assert_eq!(report["scope"].as_str(), Some("disposable-image-container"));
    assert_eq!(report["command_exit_code"].as_i64(), Some(0));
    assert_eq!(
        report["image_identity"]["id"].as_str(),
        Some(expected_image_id.as_str())
    );
    assert_eq!(
        report["cpu"]["method"].as_str(),
        Some("container-cgroup-v2-cpu.stat")
    );
    assert!(report["cpu"]["usage_sec"].as_f64().unwrap_or_default() > 0.0);
    assert!(report["cpu"]["wall_sec"].as_f64().unwrap_or_default() > 0.0);
    assert!(
        scoped_profile_containers(&output_dir).is_empty(),
        "native Rust Docker controller left its disposable container behind"
    );
}

#[test]
#[ignore = "requires Docker, cgroup v2, and runner-owned logical CPUs"]
fn rust_proc_stat_context_profiles_one_workload_and_cleans_up() {
    let image = env::var("TASKTRACE_RUST_DOCKER_TEST_IMAGE")
        .expect("set TASKTRACE_RUST_DOCKER_TEST_IMAGE to a preloaded immutable image");
    assert!(
        immutable_digest(&image),
        "TASKTRACE_RUST_DOCKER_TEST_IMAGE must be repo@sha256:<64 lowercase hex> or a local image ID"
    );
    let expected_image_id = local_image_id(&image);
    let cpuset = env::var("TASKTRACE_RUST_DOCKER_CPUSET")
        .expect("set TASKTRACE_RUST_DOCKER_CPUSET to runner-owned logical CPUs");
    let temp = TempDir::new().expect("create temporary proc-stat Docker E2E root");
    let output_dir = temp.path().join("proc-stat-profile");
    let result = command_output(
        Command::new(binary())
            .arg("profile")
            .arg("container")
            .arg("--image")
            .arg(&image)
            .arg("--cpuset-cpus")
            .arg(&cpuset)
            .arg("--workdir")
            .arg("/tmp")
            .arg("--network-policy")
            .arg("no-network")
            .arg("--profile-set")
            .arg("cpu-average")
            .arg("--proc-stat-comparison")
            .arg("--proc-stat-interval-sec")
            .arg("0.05")
            .arg("--proc-stat-baseline-sec")
            .arg("0.15")
            .arg("--command")
            .arg("python -c 'import time; end=time.monotonic()+0.25; exec(\"while time.monotonic() < end: pass\")'")
            .arg("--output-dir")
            .arg(&output_dir)
            .env(
                "TASKTRACE_LEGACY_PYTHON",
                temp.path().join("python-fallback-must-not-run"),
            ),
        "run the native Rust proc-stat comparison profile",
    );
    assert_success(&result, "native Rust proc-stat comparison profile");

    let report: Value = serde_json::from_slice(
        &fs::read(output_dir.join("profile_report.json")).expect("read proc-stat profile report"),
    )
    .expect("parse proc-stat profile report");
    let proc_stat = &report["proc_stat_comparison"];
    assert_eq!(
        report["image_identity"]["id"].as_str(),
        Some(expected_image_id.as_str())
    );
    assert_eq!(
        proc_stat["method"].as_str(),
        Some("tasktrace-style-proc-stat-sampling")
    );
    assert_eq!(proc_stat["instrumentation_valid"].as_bool(), Some(true));
    assert_eq!(
        proc_stat["reference_comparison"]["peak_values_are_equivalent"].as_bool(),
        Some(false)
    );
    assert!(proc_stat["baseline"]["sample_count"].as_u64().unwrap_or(0) >= 1);
    assert!(
        proc_stat["measurement"]["sample_count"]
            .as_u64()
            .unwrap_or(0)
            >= 1
    );
    assert!(
        proc_stat["baseline_window"]["end_ns"].as_u64().unwrap()
            <= report["cpu"]["window_start_ns"].as_u64().unwrap()
    );
    assert!(
        proc_stat["measurement_window"]["start_ns"]
            .as_u64()
            .unwrap()
            >= report["cpu"]["window_start_ns"].as_u64().unwrap()
    );
    assert!(
        proc_stat["measurement_window"]["end_ns"].as_u64().unwrap()
            >= report["cpu"]["window_end_ns"].as_u64().unwrap()
    );
    assert!(report["warning"]
        .as_str()
        .unwrap_or_default()
        .contains("not task peak concurrency"));
    assert!(output_dir.join("proc_stat_samples.json").is_file());

    let evidence_path = PathBuf::from(
        report["evidence_bundle"]["path"]
            .as_str()
            .expect("proc-stat profile retains evidence path"),
    );
    let evidence: Value =
        serde_json::from_slice(&fs::read(evidence_path).expect("read proc-stat evidence bundle"))
            .expect("parse proc-stat evidence bundle");
    assert!(evidence["profilers"]
        .as_array()
        .expect("proc-stat profiler list")
        .iter()
        .any(|profiler| {
            profiler["profiler_id"].as_str() == Some("proc-stat-host-context")
                && profiler["provenance"]["task_attributed"].as_bool() == Some(false)
        }));
    let proc_artifact = evidence["artifacts"]
        .as_array()
        .expect("proc-stat artifact list")
        .iter()
        .find(|artifact| artifact["artifact_id"].as_str() == Some("proc-stat-samples"))
        .expect("proc-stat raw artifact descriptor");
    let proc_samples = output_dir.join(
        proc_artifact["relative_path"]
            .as_str()
            .expect("proc-stat artifact path is textual"),
    );
    assert_eq!(
        proc_artifact["size_bytes"].as_u64(),
        Some(fs::metadata(&proc_samples).unwrap().len())
    );
    assert_eq!(
        proc_artifact["sha256"].as_str(),
        Some(file_sha256(&proc_samples).as_str())
    );
    let rendered = command_output(
        Command::new(binary())
            .arg("report")
            .arg("unified-view")
            .arg(
                report["evidence_bundle"]["path"]
                    .as_str()
                    .expect("proc-stat evidence path is textual"),
            )
            .arg("--output-dir")
            .arg(temp.path().join("proc-stat-view"))
            .env(
                "TASKTRACE_LEGACY_PYTHON",
                temp.path().join("python-fallback-must-not-run"),
            ),
        "render the proc-stat evidence bundle natively",
    );
    assert_success(&rendered, "native proc-stat unified view");
    assert!(
        scoped_profile_containers(&output_dir).is_empty(),
        "native proc-stat controller left its disposable container behind"
    );
}

#[test]
#[ignore = "requires Docker, cgroup v2, and four runner-owned logical CPUs"]
fn rust_atif_controller_runs_inside_measured_container_and_cleans_up() {
    let image = env::var("TASKTRACE_RUST_DOCKER_TEST_IMAGE")
        .expect("set TASKTRACE_RUST_DOCKER_TEST_IMAGE to a preloaded immutable image");
    assert!(
        immutable_digest(&image),
        "TASKTRACE_RUST_DOCKER_TEST_IMAGE must be repo@sha256:<64 lowercase hex> or a local image ID"
    );
    let cpuset = env::var("TASKTRACE_RUST_DOCKER_CPUSET")
        .expect("set TASKTRACE_RUST_DOCKER_CPUSET to runner-owned logical CPUs");
    let expected_image_id = local_image_id(&image);
    let temp = TempDir::new().expect("create temporary Rust ATIF Docker E2E root");
    let output_dir = temp.path().join("atif-profile");

    let result = command_output(
        Command::new("timeout")
            .arg("--signal=TERM")
            .arg("--kill-after=5s")
            .arg("60s")
            .arg(binary())
            .arg("profile")
            .arg("atif")
            .arg(representative_atif_fixture())
            .arg("--image")
            .arg(&image)
            .arg("--cpuset-cpus")
            .arg(&cpuset)
            .arg("--controller-runtime")
            .arg("rust-host-mount")
            .arg("--pacing")
            .arg("unpaced")
            .arg("--network-policy")
            .arg("no-network")
            .arg("--workdir")
            .arg("/tmp")
            .arg("--patch-root")
            .arg("/tmp")
            .arg("--strace-mode")
            .arg("none")
            .arg("--profile-set")
            .arg("cpu-average")
            .arg("--output-dir")
            .arg(&output_dir)
            .env(
                "TASKTRACE_LEGACY_PYTHON",
                temp.path().join("python-fallback-must-not-run"),
            ),
        "run the measured native Rust ATIF controller",
    );
    assert_success(&result, "measured native Rust ATIF controller");

    let report: Value = serde_json::from_slice(
        &fs::read(output_dir.join("pipeline_report.json")).expect("read ATIF pipeline report"),
    )
    .expect("parse ATIF pipeline report JSON");
    assert_eq!(
        report["schema_version"].as_str(),
        Some("container-atif-trajectory-profile.v1")
    );
    assert_eq!(report["status"].as_str(), Some("valid"));
    assert_eq!(report["profiling_valid"].as_bool(), Some(true));
    assert_eq!(
        report["controller_runtime"].as_str(),
        Some("rust-host-mount")
    );
    assert_eq!(
        report["controller_identity"]["kind"].as_str(),
        Some("rust-host-mounted-binary")
    );
    let controller_sha = report["controller_identity"]["sha256"]
        .as_str()
        .expect("controller identity has SHA-256");
    assert_eq!(controller_sha.len(), 64);
    assert_eq!(
        report["execution_plan"]["source_identity"]["rust_controller_binary_sha256"].as_str(),
        Some(controller_sha)
    );
    let controller_mount = report["execution_plan"]["mounts"]
        .as_array()
        .expect("execution plan retains mounts")
        .iter()
        .find(|mount| mount["target"].as_str() == Some("/tasktrace-controller/tasktrace"))
        .expect("execution plan retains Rust controller mount");
    assert_eq!(
        controller_mount["source_identity"]["kind"].as_str(),
        Some("rust-controller-binary")
    );
    assert_eq!(
        controller_mount["source_identity"]["sha256"].as_str(),
        Some(controller_sha)
    );
    let command = report["execution_plan"]["command"][2]
        .as_str()
        .expect("execution plan retains shell command");
    assert!(command.contains("/tasktrace-controller/tasktrace replay atif"));
    assert!(!command.contains("python"));
    assert_eq!(
        report["image_identity"]["id"].as_str(),
        Some(expected_image_id.as_str())
    );
    assert_eq!(
        report["container_cpu"]["method"].as_str(),
        Some("container-cgroup-v2-cpu.stat")
    );
    assert_eq!(
        report["container_cpu"]["valid_for_cpu_performance"].as_bool(),
        Some(true)
    );
    assert!(
        report["container_cpu"]["usage_sec"]
            .as_f64()
            .unwrap_or_default()
            > 0.0
    );
    assert_eq!(
        report["replay_summary"]["source_outcome_mismatch_count"].as_u64(),
        Some(0)
    );
    assert_eq!(
        report["evidence_bundle"]["authoritative"].as_bool(),
        Some(true)
    );
    assert_eq!(
        report["evidence_bundle"]["generation_method"].as_str(),
        Some("verified-direct-coordinator-bundle-augmentation")
    );
    assert_eq!(
        report["unified_profile_artifacts"]["workload_executions"].as_u64(),
        Some(1)
    );
    let evidence_path = PathBuf::from(
        report["evidence_bundle"]["path"]
            .as_str()
            .expect("pipeline report retains authoritative evidence path"),
    );
    assert_eq!(evidence_path, output_dir.join("evidence_bundle.json"));
    let evidence: Value = serde_json::from_slice(
        &fs::read(&evidence_path).expect("read replay-augmented evidence bundle"),
    )
    .expect("parse replay-augmented evidence bundle");
    assert!(evidence["profilers"]
        .as_array()
        .expect("evidence profiler list")
        .iter()
        .any(|profiler| profiler["profiler_id"].as_str() == Some("replay-actions")));
    assert!(evidence["artifacts"]
        .as_array()
        .expect("evidence artifact list")
        .iter()
        .any(|artifact| artifact["artifact_id"].as_str() == Some("raw-replay-report")));
    assert!(output_dir.join("unified_profile_artifacts.json").is_file());
    assert!(
        scoped_profile_containers(&output_dir).is_empty(),
        "native Rust ATIF controller left its disposable container behind"
    );
}

#[test]
#[ignore = "requires Docker, cgroup v2, and runner-owned logical CPUs"]
fn paused_profiles_idle_while_held_and_start_together() {
    let image = env::var("TASKTRACE_RUST_DOCKER_TEST_IMAGE")
        .expect("set TASKTRACE_RUST_DOCKER_TEST_IMAGE to a preloaded immutable image");
    assert!(
        immutable_digest(&image),
        "TASKTRACE_RUST_DOCKER_TEST_IMAGE must be repo@sha256:<64 lowercase hex> or a local image ID"
    );
    let cpuset = env::var("TASKTRACE_RUST_DOCKER_CPUSET")
        .expect("set TASKTRACE_RUST_DOCKER_CPUSET to runner-owned logical CPUs");
    let temp = TempDir::new().expect("create temporary pause Docker E2E root");
    let label = format!("tasktrace-pause-e2e-{}", std::process::id());
    let output_dirs: Vec<PathBuf> = (1..=3)
        .map(|index| temp.path().join(format!("paused-{index}")))
        .collect();
    let log = |index: usize| {
        fs::read_to_string(output_dirs[index].with_extension("log")).unwrap_or_default()
    };
    // The guard exists before the first start, so a later failed start still
    // stops the profiles already running.
    let mut profiles = RunningProfiles(Vec::new());
    for output_dir in &output_dirs {
        let log_file =
            File::create(output_dir.with_extension("log")).expect("create paused profile log");
        profiles.0.push(
            Command::new(binary())
                .arg("profile")
                .arg("atif")
                .arg(representative_atif_fixture())
                .arg("--image")
                .arg(&image)
                .arg("--cpuset-cpus")
                .arg(&cpuset)
                .arg("--controller-runtime")
                .arg("rust-host-mount")
                .arg("--pacing")
                .arg("unpaced")
                .arg("--network-policy")
                .arg("no-network")
                .arg("--workdir")
                .arg("/tmp")
                .arg("--patch-root")
                .arg("/tmp")
                .arg("--strace-mode")
                .arg("none")
                .arg("--profile-set")
                .arg("cpu-average")
                .arg("--pause-on-launch")
                .arg(&label)
                .arg("--output-dir")
                .arg(output_dir)
                .env(
                    "TASKTRACE_LEGACY_PYTHON",
                    temp.path().join("python-fallback-must-not-run"),
                )
                .stdout(log_file.try_clone().expect("share paused profile log"))
                .stderr(log_file)
                .spawn()
                .expect("start a paused ATIF profile"),
        );
    }

    let deadline = Instant::now() + Duration::from_secs(120);
    let paused = loop {
        let paused = labelled_containers(&label, Some("paused"));
        if paused.len() == profiles.0.len() {
            break paused;
        }
        for (index, child) in profiles.0.iter_mut().enumerate() {
            assert!(
                child.try_wait().expect("poll a paused profile").is_none(),
                "profile {index} exited before pausing:\n{}",
                log(index)
            );
        }
        assert!(
            Instant::now() < deadline,
            "only {} of {} profiles paused",
            paused.len(),
            profiles.0.len()
        );
        thread::sleep(Duration::from_millis(100));
    };

    // Each held profile waits in poll() for the thaw; it must not spin meanwhile.
    let held = Duration::from_secs(2);
    let before = profiles.cpu_ticks();
    let holding = Instant::now();
    thread::sleep(held);
    let after = profiles.cpu_ticks();
    let ticks_per_sec = unsafe { libc::sysconf(libc::_SC_CLK_TCK) } as f64;
    for (index, (before, after)) in before.iter().zip(&after).enumerate() {
        let busy = (after - before) as f64 / ticks_per_sec / holding.elapsed().as_secs_f64();
        assert!(
            busy < 0.25,
            "held profile {index} used {:.0}% of a CPU",
            busy * 100.0
        );
    }

    let unpaused = command_output(
        Command::new("docker").arg("unpause").args(&paused),
        "unpause the held profiles",
    );
    assert_success(&unpaused, "Docker unpause");
    let deadline = Instant::now() + Duration::from_secs(120);
    for (index, child) in profiles.0.iter_mut().enumerate() {
        let status = loop {
            if let Some(status) = child.try_wait().expect("poll a released profile") {
                break status;
            }
            assert!(
                Instant::now() < deadline,
                "released profile {index} did not finish:\n{}",
                log(index)
            );
            thread::sleep(Duration::from_millis(100));
        };
        assert!(
            status.success(),
            "released profile {index} failed with {status:?}:\n{}",
            log(index)
        );
    }

    let mut seen_ns = Vec::new();
    for output_dir in &output_dirs {
        let report: Value = serde_json::from_slice(
            &fs::read(output_dir.join("pipeline_report.json"))
                .expect("read paused ATIF pipeline report"),
        )
        .expect("parse paused ATIF pipeline report JSON");
        assert_eq!(report["status"].as_str(), Some("valid"));
        let pause = &report["launch_pause"];
        assert_eq!(pause["label"].as_str(), Some(label.as_str()));
        assert!(pause["held_sec"].as_f64().unwrap_or_default() >= held.as_secs_f64());
        let unpaused_ns = pause["unpaused_ns"].as_u64().expect("unpause time");
        assert!(
            report["container_cpu"]["window_start_ns"]
                .as_u64()
                .expect("measured window start")
                >= unpaused_ns,
            "the measured window opened before the unpause"
        );
        seen_ns.push(unpaused_ns);
    }
    // One docker unpause thaws the containers within about a millisecond, and each
    // profile wakes on the thaw itself; a 10 ms poll spreads them up to 10 ms.
    let spread_ms = (seen_ns.iter().max().unwrap() - seen_ns.iter().min().unwrap()) as f64 / 1e6;
    assert!(
        spread_ms < 5.0,
        "profiles saw one docker unpause {spread_ms:.2} ms apart"
    );
    assert!(
        labelled_containers(&label, None).is_empty(),
        "paused profiles left containers behind"
    );
}

/// Write an ATIF trajectory of `commands`, one Codex `exec_command` per step,
/// each recorded as exiting 0.
fn write_steps_trajectory(path: &Path, commands: &[&str]) {
    let steps: Vec<Value> = commands
        .iter()
        .enumerate()
        .map(|(index, command)| {
            json!({
                "step_id": index + 1,
                "timestamp": format!("2026-05-24T01:00:0{index}+00:00"),
                "tool_calls": [{
                    "tool_call_id": format!("c{index}"),
                    "function_name": "exec_command",
                    "arguments": {"cmd": command},
                }],
                "observation": {"content": "Process exited with code 0"},
            })
        })
        .collect();
    let trajectory = json!({
        "schema_version": "ATIF-v1.5",
        "session_id": "checkpoint-e2e",
        "agent": {"name": "codex"},
        "steps": steps,
    });
    fs::write(path, trajectory.to_string()).expect("write ATIF trajectory");
}

/// Run this as a non-root user that can reach Docker, with an image whose
/// default user is root, to cover the container-runtime signal path; as root
/// it covers the host `kill()` path.
#[test]
#[ignore = "requires Docker, cgroup v2, and runner-owned logical CPUs"]
fn rust_atif_profile_stops_leftover_processes_the_runner_does_not_own() {
    let image = env::var("TASKTRACE_RUST_DOCKER_TEST_IMAGE")
        .expect("set TASKTRACE_RUST_DOCKER_TEST_IMAGE to a preloaded immutable image");
    assert!(
        immutable_digest(&image),
        "TASKTRACE_RUST_DOCKER_TEST_IMAGE must be repo@sha256:<64 lowercase hex> or a local image ID"
    );
    let cpuset = env::var("TASKTRACE_RUST_DOCKER_CPUSET")
        .expect("set TASKTRACE_RUST_DOCKER_CPUSET to runner-owned logical CPUs");
    let user = command_output(
        Command::new("docker")
            .args(["image", "inspect", "--format", "{{.Config.User}}"])
            .arg(&image),
        "inspect the image's default user",
    );
    assert_success(&user, "image user inspection");
    let through_runtime_expected = unsafe { libc::geteuid() } != 0
        && matches!(
            String::from_utf8_lossy(&user.stdout).trim(),
            "" | "0" | "root" | "0:0" | "root:root"
        );
    let temp = TempDir::new().expect("create temporary leftover-process E2E root");
    // Kept apart from the output directory, which may not share a bind mount.
    let trajectory = temp.path().join("input/trajectory.json");
    fs::create_dir(temp.path().join("input")).expect("create input directory");
    // The second leftover ignores SIGTERM, so only SIGKILL stops it.
    write_steps_trajectory(
        &trajectory,
        &[
            "setsid sleep 4761 </dev/null >/dev/null 2>&1 &",
            "setsid sh -c 'trap \"\" TERM; exec sleep 4762' </dev/null >/dev/null 2>&1 &",
        ],
    );
    let output_dir = temp.path().join("profile");
    let result = command_output(
        Command::new("timeout")
            .args(["--signal=TERM", "--kill-after=5s", "120s", binary()])
            .args(["profile", "atif"])
            .arg(&trajectory)
            .args(["--image", &image, "--cpuset-cpus", &cpuset])
            .args(["--pacing", "unpaced", "--network-policy", "no-network"])
            .args(["--workdir", "/tmp", "--profile-set", "cpu-average"])
            .arg("--output-dir")
            .arg(&output_dir)
            .env(
                "TASKTRACE_LEGACY_PYTHON",
                temp.path().join("python-fallback-must-not-run"),
            ),
        "profile an ATIF trajectory that leaves processes running",
    );
    assert_success(&result, "ATIF profile with leftover processes");

    let read = |name: &str| -> Value {
        serde_json::from_slice(&fs::read(output_dir.join(name)).expect("read report"))
            .expect("parse report")
    };
    let status = read("pipeline_report.json")["status"].clone();
    assert_eq!(status, "valid");
    let evidence = read("evidence_bundle.json");
    let runtime = &evidence["extensions"]["runtime_report"];
    let pid_of = |command: &str| {
        runtime["descendant_processes_at_finish_gate"]
            .as_array()
            .expect("finish-gate process list")
            .iter()
            .find(|process| process["cmdline"].as_str() == Some(command))
            .and_then(|process| process["pid"].as_u64())
            .unwrap_or_else(|| panic!("{command} was not running at the finish gate: {runtime}"))
    };
    let (exits_on_term, ignores_term) = (pid_of("sleep 4761"), pid_of("sleep 4762"));
    let pids = |value: &Value| -> Vec<u64> {
        value
            .as_array()
            .expect("PID list")
            .iter()
            .filter_map(Value::as_u64)
            .collect()
    };
    let signaled = &runtime["descendants_signaled_at_finish"];
    let sigterm = pids(&signaled["sigterm"]);
    assert!(
        sigterm.contains(&exits_on_term) && sigterm.contains(&ignores_term),
        "{runtime}"
    );
    assert_eq!(pids(&signaled["sigkill"]), [ignores_term], "{runtime}");
    assert!(
        pids(&runtime["remaining_descendant_pids_at_finish_gate"]).is_empty(),
        "{runtime}"
    );
    if through_runtime_expected {
        let through_runtime = &signaled["through_container_runtime"];
        let sigkill = pids(&through_runtime["sigkill"]);
        assert_eq!(pids(&through_runtime["sigterm"]), sigterm, "{runtime}");
        assert_eq!(sigkill, [ignores_term], "{runtime}");
    }
    assert!(
        scoped_profile_containers(&output_dir).is_empty(),
        "the profile left its container behind"
    );
}

#[test]
#[ignore = "requires Docker, cgroup v2, and runner-owned logical CPUs"]
fn rust_atif_checkpoint_resumes_from_the_saved_files_without_the_env_values() {
    let image = env::var("TASKTRACE_RUST_DOCKER_TEST_IMAGE")
        .expect("set TASKTRACE_RUST_DOCKER_TEST_IMAGE to a preloaded immutable image");
    assert!(
        immutable_digest(&image),
        "TASKTRACE_RUST_DOCKER_TEST_IMAGE must be repo@sha256:<64 lowercase hex> or a local image ID"
    );
    let cpuset = env::var("TASKTRACE_RUST_DOCKER_CPUSET")
        .expect("set TASKTRACE_RUST_DOCKER_CPUSET to runner-owned logical CPUs");
    let temp = TempDir::new().expect("create temporary checkpoint E2E root");
    // The profile mounts the trajectory's directory, so keep it apart from
    // the output directories.
    let trajectory = temp.path().join("input/trajectory.json");
    fs::create_dir(temp.path().join("input")).expect("create input directory");
    // Step 3 passes only if the resumed profile starts from step 1's file, and
    // step 2 only if it passes the `--env` value again.
    write_steps_trajectory(
        &trajectory,
        &[
            "printf a > log.txt",
            "test \"$TASKTRACE_E2E_SECRET\" = checkpoint-secret && printf b >> log.txt",
            "test \"$(cat log.txt)\" = ab",
        ],
    );
    let checkpoint = temp.path().join("checkpoint");
    let profile = |output: &Path, extra: &[&OsStr]| {
        command_output(
            Command::new("timeout")
                .arg("--signal=TERM")
                .arg("--kill-after=5s")
                .arg("120s")
                .arg(binary())
                .arg("profile")
                .arg("atif")
                .arg(&trajectory)
                .arg("--cpuset-cpus")
                .arg(&cpuset)
                .arg("--pacing")
                .arg("unpaced")
                .arg("--network-policy")
                .arg("no-network")
                .arg("--workdir")
                .arg("/tmp")
                .arg("--env")
                .arg("TASKTRACE_E2E_SECRET=checkpoint-secret")
                .args(extra)
                .arg("--output-dir")
                .arg(output)
                .env(
                    "TASKTRACE_LEGACY_PYTHON",
                    temp.path().join("python-fallback-must-not-run"),
                ),
            "run an ATIF checkpoint profile",
        )
    };

    let save_dir = temp.path().join("save");
    let saved = profile(
        &save_dir,
        &[
            OsStr::new("--image"),
            OsStr::new(&image),
            OsStr::new("--through-step"),
            OsStr::new("1"),
            OsStr::new("--save-checkpoint"),
            checkpoint.as_os_str(),
        ],
    );
    assert_success(&saved, "ATIF checkpoint save");
    let manifest: Value = serde_json::from_slice(
        &fs::read(checkpoint.join("checkpoint.json")).expect("read checkpoint manifest"),
    )
    .expect("parse checkpoint manifest");
    assert_eq!(manifest["valid"].as_bool(), Some(true), "{manifest}");
    let tag = manifest["saved_image"]["tag"]
        .as_str()
        .expect("checkpoint manifest names the saved image")
        .to_owned();
    assert!(tag.starts_with("tasktrace-checkpoint:checkpoint-"), "{tag}");
    assert!(
        scoped_profile_containers(&save_dir).is_empty(),
        "the save run left its container behind"
    );
    let config = command_output(
        Command::new("docker")
            .args(["image", "inspect", "--format", "{{json .Config}}"])
            .arg(&tag),
        "inspect the checkpoint image",
    );
    assert_success(&config, "checkpoint image inspection");
    let config = String::from_utf8_lossy(&config.stdout);
    assert!(config.contains("\"TASKTRACE_E2E_SECRET=\""), "{config}");
    assert!(!config.contains("checkpoint-secret"), "{config}");
    assert!(
        config.contains("\"tasktrace.pause-on-launch\":\"\""),
        "{config}"
    );

    let resume_dir = temp.path().join("resume");
    let resumed = profile(
        &resume_dir,
        &[OsStr::new("--checkpoint"), checkpoint.as_os_str()],
    );
    let removed = command_output(
        Command::new("docker").args(["image", "rm"]).arg(&tag),
        "remove the checkpoint image",
    );
    assert_success(&resumed, "ATIF profile resumed from the checkpoint");
    assert_success(&removed, "checkpoint image removal");
    let report: Value = serde_json::from_slice(
        &fs::read(resume_dir.join("pipeline_report.json")).expect("read resumed pipeline report"),
    )
    .expect("parse resumed pipeline report");
    assert_eq!(report["status"].as_str(), Some("valid"), "{report}");
    assert_eq!(report["step_range"]["from_step"].as_u64(), Some(2));
    assert!(report["step_range"]["prefix"]["checkpoint"].is_string());
    assert_eq!(
        report["replay_summary"]["tool_actions_replayed"].as_u64(),
        Some(2)
    );
    assert_eq!(
        report["replay_summary"]["source_outcome_mismatch_count"].as_u64(),
        Some(0)
    );
    assert!(
        scoped_profile_containers(&resume_dir).is_empty(),
        "the resumed profile left its container behind"
    );
}

/// Opt-in privileged gate for AgentScry process accounting. It runs only when
/// `TASKTRACE_AGENTSCRY_DIR` is set, so the Docker gate above still passes
/// with its image and cpuset alone. Besides those, it needs BCC and BTF on the
/// Docker host, permission to run privileged containers, and:
///
/// ```text
/// TASKTRACE_AGENTSCRY_DIR=<absolute directory holding agentscry.py and asidentity.py>
/// TASKTRACE_AGENTSCRY_IMAGE=<trusted image containing /usr/sbin/chroot>
/// ```
#[test]
#[ignore = "requires Docker, host BCC and BTF, privileged containers, and a reviewed AgentScry"]
fn agentscry_accounts_every_replay_process_and_assigns_it_to_its_action() {
    let Ok(agentscry_dir) = env::var("TASKTRACE_AGENTSCRY_DIR") else {
        eprintln!("skipping: TASKTRACE_AGENTSCRY_DIR is not set");
        return;
    };
    let image = env::var("TASKTRACE_RUST_DOCKER_TEST_IMAGE")
        .expect("set TASKTRACE_RUST_DOCKER_TEST_IMAGE to a preloaded image with Bash");
    let cpuset = env::var("TASKTRACE_RUST_DOCKER_CPUSET")
        .expect("set TASKTRACE_RUST_DOCKER_CPUSET to runner-owned logical CPUs");
    let agentscry_image =
        env::var("TASKTRACE_AGENTSCRY_IMAGE").expect("set TASKTRACE_AGENTSCRY_IMAGE");
    let temp = TempDir::new().expect("create temporary AgentScry E2E root");
    // The profile refuses a trajectory mount that overlaps its output.
    let trajectory = temp.path().join("trajectory/trajectory.json");
    fs::create_dir_all(trajectory.parent().unwrap()).unwrap();
    fs::copy(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("offline_replayer/tests/fixtures/representative_atif")
            .join("claude-code__fixture/agent/trajectory.json"),
        &trajectory,
    )
    .expect("copy the Claude Code ATIF fixture");
    let output_dir = temp.path().join("profile");

    let result = command_output(
        Command::new("timeout")
            .arg("--signal=TERM")
            .arg("--kill-after=5s")
            .arg("300s")
            .arg(binary())
            .arg("profile")
            .arg("atif")
            .arg(&trajectory)
            .arg("--image")
            .arg(&image)
            .arg("--cpuset-cpus")
            .arg(&cpuset)
            .arg("--controller-runtime")
            .arg("rust-host-mount")
            .arg("--pacing")
            .arg("unpaced")
            .arg("--network-policy")
            .arg("no-network")
            .arg("--workdir")
            .arg("/tmp")
            .arg("--strace-mode")
            .arg("none")
            .arg("--agentscry-dir")
            .arg(&agentscry_dir)
            .arg("--agentscry-image")
            .arg(&agentscry_image)
            .arg("--output-dir")
            .arg(&output_dir),
        "run an ATIF profile with AgentScry process accounting",
    );
    assert_success(&result, "ATIF profile with AgentScry");

    let read = |path: &Path| -> Value {
        serde_json::from_slice(
            &fs::read(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display())),
        )
        .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()))
    };
    let report = read(&output_dir.join("pipeline_report.json"));
    assert_eq!(report["status"].as_str(), Some("valid"));
    let accounting = &report["process_accounting"];
    assert_eq!(accounting["status"].as_str(), Some("valid"), "{accounting}");
    assert_eq!(accounting["capture"]["lost_events"].as_u64(), Some(0));
    let collector = &accounting["collector"];
    assert_eq!(collector["exit_code"].as_i64(), Some(0));
    // The sidecar ran the run's own copies of the scripts, by image ID, and
    // is gone; the host read the container's clock with no offset.
    assert!(
        collector["image_id"]
            .as_str()
            .is_some_and(|id| id.starts_with("sha256:")),
        "{collector}"
    );
    let copies = output_dir.join("container_profile/process_accounting/collector");
    for (name, digest) in collector["scripts"].as_object().expect("script digests") {
        assert_eq!(
            Some(file_sha256(&copies.join(name)).as_str()),
            digest.as_str()
        );
    }
    assert!(
        collector["arguments"][2]
            .as_str()
            .is_some_and(|script| script.ends_with("process_accounting/collector/agentscry.py")),
        "{collector}"
    );
    assert_eq!(
        collector["attribution_root_clock"]["time_namespace_monotonic_offset_ns"].as_i64(),
        Some(0),
        "{collector}"
    );
    let leftover = command_output(
        Command::new("docker")
            .args(["ps", "--all", "--quiet", "--filter"])
            .arg(format!(
                "label=tasktrace.agentscry-sidecar={}",
                collector["attribution_root_host_pid"]
            )),
        "list AgentScry sidecars",
    );
    assert_success(&leftover, "Docker sidecar listing");
    assert!(
        leftover.stdout.is_empty(),
        "the AgentScry sidecar was left behind"
    );
    let attribution = &accounting["action_attribution"];
    assert_eq!(attribution["valid"].as_bool(), Some(true), "{attribution}");
    for descriptor in accounting["files"]
        .as_object()
        .expect("process accounting lists its files")
        .values()
        .chain([attribution])
    {
        let path = output_dir.join(descriptor["path"].as_str().unwrap());
        assert_eq!(
            Some(file_sha256(&path).as_str()),
            descriptor["sha256"].as_str()
        );
    }

    let processes = read(&output_dir.join("container_profile/process_accounting/processes.json"));
    let actions = read(&output_dir.join(attribution["path"].as_str().unwrap()));
    let rows = processes["processes"].as_array().unwrap();
    let row = |id: &Value| rows.iter().find(|row| &row["process_id"] == id).unwrap();
    // The kernel's process name survives even when AgentScry's argv read fails.
    let controller = row(&actions["controller_process_id"]);
    assert!(
        controller["execs"]
            .as_array()
            .unwrap()
            .iter()
            .any(|exec| exec["comm"].as_str() == Some("tasktrace")),
        "{controller}"
    );
    let replayed = actions["actions"].as_array().unwrap();
    assert_eq!(replayed.len(), 6);
    for action in replayed {
        if action["tool"].as_str() == Some("exec_command") {
            assert!(!action["root_process_ids"].as_array().unwrap().is_empty());
            assert_eq!(action["processes_without_exit"].as_u64(), Some(0));
            for id in action["process_ids"].as_array().unwrap() {
                let exit = &row(id)["exit"];
                assert_eq!(exit["exit_code"].as_u64(), Some(0), "{exit}");
                assert!(exit["accounting"]["user"].is_number(), "{exit}");
            }
        } else {
            // Claude Code's file tools run inside the controller.
            assert_eq!(action["process_count"].as_u64(), Some(0), "{action}");
        }
    }

    let sidecars = command_output(
        Command::new("docker").args([
            "ps",
            "--all",
            "--quiet",
            "--filter",
            "name=tasktrace-agentscry-",
        ]),
        "list AgentScry sidecars",
    );
    assert_success(&sidecars, "AgentScry sidecar listing");
    assert!(
        sidecars.stdout.is_empty(),
        "AgentScry sidecar left behind: {}",
        String::from_utf8_lossy(&sidecars.stdout)
    );
}
