// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `tasktrace profile trace --runtime current` in a PID and mount namespace TaskTrace creates.

use serde_json::{json, Value};
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use tempfile::TempDir;

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_tasktrace")
}

fn namespaces_available() -> bool {
    let user_flavors: [&[&str]; 2] = [&[], &["--user", "--map-current-user"]];
    user_flavors.iter().any(|user| {
        Command::new("unshare")
            .args(*user)
            .args([
                "--pid",
                "--fork",
                "--kill-child=SIGKILL",
                "--mount-proc",
                "/bin/true",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    })
}

fn write_trace(directory: &Path, commands: &[String]) {
    let mut rows = vec![json!({
        "record_type": "trace",
        "schema_version": "tasktrace-cpu-trace.v1",
        "source_trial": "namespace__trial",
        "task_name": "namespace",
        "environment": {
            "action_timeout_sec": 30,
            "shell": "/bin/bash",
            "cwd": "",
            "command_env": {
                "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                "HOME": "/root",
            },
        },
        "limitations": [],
        "replay_supported": true,
    })];
    for (index, command) in commands.iter().enumerate() {
        let started = 10.0 + index as f64;
        rows.push(json!({
            "record_type": "action",
            "action_index": index + 1,
            "command": command,
            "started_at_epoch": started,
            "finished_at_epoch": started + 0.5,
            "wall_time_sec": 0.5,
            "returncode": 0,
            "exception_info": null,
        }));
    }
    let lines: Vec<String> = rows.iter().map(Value::to_string).collect();
    fs::write(directory.join("trace.jsonl"), lines.join("\n") + "\n").unwrap();
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn a_created_namespace_isolates_the_replay_and_hides_directories() {
    if !namespaces_available() {
        eprintln!("skipping: this environment cannot create PID namespaces");
        return;
    }
    let directory = TempDir::new().unwrap();
    let root = directory.path();
    let hidden = root.join("launcher-mount");
    fs::create_dir(&hidden).unwrap();
    fs::write(hidden.join("weights.bin"), "not for the replay").unwrap();
    let workdir = root.join("work");
    fs::create_dir(&workdir).unwrap();
    write_trace(
        root,
        &[
            "test \"$(cat /proc/1/comm)\" = tasktrace".to_owned(),
            "test \"$(ls -d /proc/[0-9]* | wc -l)\" -lt 10".to_owned(),
            "! grep -q kthreadd /proc/2/stat 2>/dev/null".to_owned(),
            format!("test -z \"$(ls -A {})\"", hidden.display()),
            "sleep 30 > /dev/null 2>&1 &".to_owned(),
            "grep -qx sleep /proc/[0-9]*/comm".to_owned(),
        ],
    );
    let output_dir = root.join("profile");
    let output = Command::new(binary())
        .args(["profile", "trace"])
        .arg(root.join("trace.jsonl"))
        .args([
            "--runtime",
            "current",
            "--pid-namespace",
            "new",
            "--current-container-exclusive",
            "--pacing",
            "unpaced",
        ])
        .arg("--hide-path")
        .arg(&hidden)
        .arg("--workdir")
        .arg(&workdir)
        .arg("--output-dir")
        .arg(&output_dir)
        .output()
        .unwrap();
    let diagnostics = format!(
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.status.success(), "{diagnostics}");

    let replay = read_json(&output_dir.join("replay/replay_report.json"));
    assert_eq!(
        replay["summary"]["source_outcome_mismatch_count"], 0,
        "{replay}"
    );
    assert_eq!(replay["orphan_adoption"]["pid_namespace_init"], true);
    let killed = replay["orphan_adoption"]["helpers_killed_after_last_action"].to_string();
    assert!(killed.contains("sleep"), "{killed}");

    let pipeline = read_json(&output_dir.join("pipeline_report.json"));
    assert_eq!(pipeline["status"], "valid", "{pipeline}");
    let validity = &pipeline["measurement_validity"];
    assert_eq!(validity["pid_namespace"]["mode"], "created");
    assert_eq!(validity["pid_namespace"]["established"], true);
    assert_eq!(validity["pid_namespace"]["evidence"]["pid_in_namespace"], 1);
    assert_eq!(validity["cpu_accounting"], "reaped-processes");
    assert_eq!(validity["valid_for_wall_time_reporting"], true);
    assert_eq!(pipeline["container_cpu"]["method"], "reaped-process-rusage");
    assert!(
        pipeline["container_cpu"]["usage_sec"].is_number(),
        "{pipeline}"
    );

    assert!(hidden.join("weights.bin").is_file());
}
