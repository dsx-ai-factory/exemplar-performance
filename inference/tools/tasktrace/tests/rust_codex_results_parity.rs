// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trajectory-only CodeMode results must bind identically without telemetry.
use serde_json::{json, Value};
use std::{env, fs, path::Path, process::Command};

fn printed(values: Vec<Value>) -> Value {
    let mut blocks = vec![json!({"type":"input_text", "text":"Script completed\nOutput:\n"})];
    blocks.extend(
        values
            .into_iter()
            .map(|v| json!({"type":"input_text", "text":v.to_string()})),
    );
    json!({"content":blocks})
}

fn trajectory(calls: Vec<(&str, Value)>) -> Value {
    json!({
        "schema_version":"ATIF-v1.5",
        "agent":{"name":"codex","extra":{"originator":"codex_exec"}},
        "steps":calls.into_iter().enumerate().map(|(i,(source,observation))| json!({
            "step_id":i+1,"timestamp":i,
            "tool_calls":[{"tool_call_id":format!("call-{i}"),"function_name":"exec","arguments":{"input":source}}],
            "observation":observation
        })).collect::<Vec<_>>()
    })
}

fn run(root: &Path, payload: &Value, native: bool, unavailable: Option<u64>) -> Value {
    let work = root.join(if native { "rust" } else { "python" });
    fs::create_dir_all(&work).unwrap();
    let input = work.join("trajectory.json");
    let report = work.join("report.json");
    fs::write(&input, payload.to_string()).unwrap();
    let mut command = Command::new("timeout");
    command.args(["--signal=KILL", "--kill-after=2s", "15s"]);
    if native {
        command
            .arg(env!("CARGO_BIN_EXE_tasktrace"))
            .args(["replay", "atif"]);
        command.env("TASKTRACE_LEGACY_PYTHON", "/must-not-use-python-fallback");
    } else {
        command
            .arg(env::var_os("TASKTRACE_PARITY_PYTHON").unwrap_or_else(|| "python3".into()))
            .args(["-m", "offline_replayer.adapters.atif_replay"])
            .env("PYTHONPATH", env!("CARGO_MANIFEST_DIR"));
    }
    let output = command
        .arg(input)
        .arg("--output")
        .arg(&report)
        .arg("--cwd")
        .arg(&work)
        .args(["--pacing", "unpaced", "--timeout-sec", "2"])
        .output()
        .unwrap();
    assert_eq!(
        output.status.success(),
        unavailable == Some(0),
        "native={native}, status={}\nstdout={}\nstderr={}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    if unavailable.is_none() {
        assert!(!work.join("must-not-run").exists());
        assert!(
            !report.exists(),
            "malformed evidence must fail before replay"
        );
        return Value::Null;
    }
    let report: Value = serde_json::from_slice(&fs::read(report).unwrap()).unwrap();
    assert_eq!(report["summary"]["source_outcome_mismatch_count"], 0);
    assert_eq!(
        report["summary"]["source_outcome_comparison_unavailable_count"],
        unavailable.unwrap()
    );
    json!({
        "actions":report["actions"].as_array().unwrap().iter().map(|action| json!({
            "tool":action["tool"],"status":action["status"],"returncode":action["returncode"],
            "source_status":action["source_status"],"source_returncode":action["source_returncode"],
            "outcome_matches_source":action["outcome_matches_source"],
            "parallel_group_id":action["parallel_group_id"],"parallel_execution":action["parallel_execution"]
        })).collect::<Vec<_>>(),
        "actual":fs::read_to_string(work.join("actual")).ok()
    })
}

#[test]
fn trajectory_only_results_match_python_without_telemetry() {
    let examples = [
        trajectory(vec![("text(await tools.exec_command({cmd:'printf direct'}));",
            printed(vec![json!({"exit_code":0,"output":"direct"})]))]),
        trajectory(vec![("const r = await Promise.allSettled([tools.exec_command({cmd:'printf done > actual'}),tools.exec_command({cmd:'exit 7'}),tools.web__run({open:[]})]); for(let i=0;i<r.length;i++) text({i,...r[i]});",
            printed(vec![json!({"i":2,"status":"fulfilled","value":"web metadata"}),
                json!({"i":1,"status":"fulfilled","value":{"exit_code":7,"output":""}}),
                json!({"i":0,"status":"fulfilled","value":{"exit_code":0,"output":""}})]))]),
        trajectory(vec![
            ("text(await tools.exec_command({cmd:'read value; printf %s \"$value\" > actual',yield_time_ms:1}));",
                printed(vec![json!({"session_id":44,"output":""})])),
            ("const r = await tools.write_stdin({session_id:44,chars:'done\\n'}); text(r);",
                printed(vec![json!({"exit_code":0,"output":""})])),
        ]),
        trajectory(vec![("text(await tools.exec_command({cmd:'true'}));", json!({"content":
            "[{'type':'input_text','text':'Script completed\\nOutput:\\n'},{'type':'input_text','text':'{\"exit_code\":0,\"output\":\"\"}'}]"}))]),
    ];
    for (index, payload) in examples.iter().enumerate() {
        let temporary = tempfile::tempdir().unwrap();
        let native = run(temporary.path(), payload, true, Some(0));
        let python = run(temporary.path(), payload, false, Some(0));
        assert_eq!(native, python, "example {index}");
        if matches!(index, 1 | 2) {
            assert_eq!(native["actual"], "done");
        }
    }
}

#[test]
fn trajectory_only_malformed_results_fail_before_commands() {
    let source = "const r = await Promise.all([tools.exec_command({cmd:'touch must-not-run'}),tools.exec_command({cmd:'true'})]); r.forEach((r,i)=>{text(JSON.stringify({i,...r}));});";
    let examples = [
        trajectory(vec![(
            source,
            printed(vec![
                json!({"i":0,"exit_code":0}),
                json!({"i":0,"exit_code":0}),
            ]),
        )]),
        trajectory(vec![(source, printed(vec![json!({"i":0,"exit_code":0})]))]),
        trajectory(vec![(
            "text(await tools.exec_command({cmd:'touch must-not-run'}));",
            json!({"content":"[__import__('os').system('touch must-not-run')]"}),
        )]),
    ];
    for payload in examples {
        let temporary = tempfile::tempdir().unwrap();
        run(temporary.path(), &payload, true, None);
        run(temporary.path(), &payload, false, None);
    }
}

#[test]
fn rejected_tool_promises_do_not_certify_replayed_shell_failures() {
    let payload = trajectory(vec![(
        "const r = await Promise.allSettled([tools.exec_command({cmd:'printf attempted > actual; exit 7'})]); for(let i=0;i<r.length;i++) text({i,...r[i]});",
        printed(vec![json!({"i":0,"status":"rejected","reason":"tool unavailable before process start"})]),
    )]);
    let temporary = tempfile::tempdir().unwrap();
    // Native diagnostic replay may complete with unknown source outcomes; Python
    // exits 1. Neither may certify the shell failure as equivalent to rejection.
    let native = run(temporary.path(), &payload, true, Some(1));
    let python = run(temporary.path(), &payload, false, Some(1));
    assert_eq!(native, python);
    assert_eq!(native["actual"], "attempted");
    assert_eq!(native["actions"][0]["status"], "failed");
    assert_eq!(native["actions"][0]["returncode"], 7);
    assert_eq!(native["actions"][0]["source_status"], "unknown");
    assert!(native["actions"][0]["source_returncode"].is_null());
    assert!(native["actions"][0]["outcome_matches_source"].is_null());
}

#[test]
fn mapped_all_settled_keeps_result_and_group_identity() {
    let payload = trajectory(vec![(
        "const commands = ['printf first', 'exit 7']; const r = await Promise.allSettled(commands.map(cmd => tools.exec_command({cmd}))); for(let i=0;i<r.length;i++) text({i,...r[i]});",
        printed(vec![json!({"i":1,"status":"fulfilled","value":{"exit_code":7,"output":""}}),
            json!({"i":0,"status":"fulfilled","value":{"exit_code":0,"output":"first"}})]),
    )]);
    let temporary = tempfile::tempdir().unwrap();
    let native = run(temporary.path(), &payload, true, Some(0));
    let python = run(temporary.path(), &payload, false, Some(0));
    assert_eq!(native, python);
    assert!(native["actions"][0]["parallel_group_id"]
        .as_str()
        .unwrap()
        .contains(":promise_all_settled:"));
}

#[test]
fn diagnostic_catalog_and_plain_web_output_preserve_direct_result_binding() {
    let mut mixed = printed(vec![json!({"exit_code":0,"output":"first"})]);
    mixed["content"]
        .as_array_mut()
        .unwrap()
        .push(json!({"type":"input_text","text":"Database File Format\nPlain web response"}));
    let payload = trajectory(vec![
        ("const r=await tools.exec_command({cmd:'printf catalog'}); text(r); text(ALL_TOOLS.filter(x=>/terminal|python|file/i.test(x.name+\" \"+x.description)).map(x=>({name:x.name,description:x.description.slice(0,110)})).slice(0,60));",
            printed(vec![json!({"exit_code":0,"output":"catalog"}),json!([{"name":"exec_command","description":"Execute a command"}])])),
        ("text(await tools.exec_command({cmd:'printf first'})); text(await tools.web__run({open:[]}));", mixed),
        ("text({exit_code:127,output:'only diagnostic'}); text(await tools.exec_command({cmd:'true'})); text('done');",
            printed(vec![json!({"exit_code":127,"output":"only diagnostic"}),json!({"exit_code":0,"output":""}),json!("done")])),
    ]);
    let temporary = tempfile::tempdir().unwrap();
    assert_eq!(
        run(temporary.path(), &payload, true, Some(0)),
        run(temporary.path(), &payload, false, Some(0))
    );
}

#[test]
fn incomplete_or_duplicated_direct_results_fail_before_execution() {
    for (source, exits) in [
        ("text(await tools.exec_command({cmd:'touch must-not-run'}));", vec![0, 0]),
        ("text(await tools.exec_command({cmd:'touch must-not-run'}));", vec![0, 127]),
        ("text(await tools.exec_command({cmd:'touch must-not-run'})); text(await tools.exec_command({cmd:'true'}));", vec![0]),
        ("const r=await tools.exec_command({cmd:'touch must-not-run'}); text(r); text(r);", vec![0, 0]),
        ("const r=await tools.exec_command({cmd:'touch must-not-run'}); text(r); text(r);", vec![0, 127]),
    ] {
        let payload = trajectory(vec![(source, printed(exits.into_iter().map(|code|json!({"exit_code":code,"output":""})).collect()))]);
        let temporary = tempfile::tempdir().unwrap();
        run(temporary.path(), &payload, true, None);
        run(temporary.path(), &payload, false, None);
    }
}

#[test]
fn dynamic_prints_cannot_establish_direct_result_provenance() {
    for diagnostic in [
        "text(text({exit_code:127}));",
        "text((r={exit_code:127}));",
        "text(ALL_TOOLS.map(x=>text(x)));",
    ] {
        let source =
            format!("const r=await tools.exec_command({{cmd:'true'}}); {diagnostic} text(r);");
        let payload = trajectory(vec![(
            &source,
            printed(vec![json!({"exit_code":0,"output":""})]),
        )]);
        let temporary = tempfile::tempdir().unwrap();
        assert_eq!(
            run(temporary.path(), &payload, true, Some(1)),
            run(temporary.path(), &payload, false, Some(1))
        );
    }
}
