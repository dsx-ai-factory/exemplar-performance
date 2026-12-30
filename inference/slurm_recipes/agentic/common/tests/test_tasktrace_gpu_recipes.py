# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The gpu recipes against the serving config and the trajectory they replay
(run: python -m pytest inference/slurm_recipes/agentic/common/tests)."""

import importlib.util
import pathlib
import re
import subprocess

import pytest

yaml = pytest.importorskip("yaml")

COMMON = pathlib.Path(__file__).resolve().parents[1]
AGENTIC_ROOT = COMMON.parent
TRAJECTORIES = AGENTIC_ROOT.parents[1] / "trajectories"
spec = importlib.util.spec_from_file_location("tasktrace_recipe", COMMON / "tasktrace_recipe.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)

RECIPES = ["tasktrace-capture-replay-gpu", "tasktrace-replay-gpu"]
TOOL_MOUNTS = {
    "$LLMB_WORKLOAD/bin": "/tasktrace/bin",
    "$LLMB_REPO/inference/slurm_recipes/agentic/common": "/tasktrace/common",
    "$LLMB_REPO/inference/trajectories": "/tasktrace/trajectories",
    "$LLMB_WORKLOAD/aiperf-venv": "$LLMB_WORKLOAD/aiperf-venv",
    "$LLMB_WORKLOAD/uv": "$LLMB_WORKLOAD/uv",
}


def load(recipe):
    workload_dir = AGENTIC_ROOT / recipe / "swebench-verified"
    metadata = yaml.safe_load((workload_dir / "metadata.yaml").read_text())
    srt_recipe = yaml.safe_load((workload_dir / metadata["run"]["srt_slurm"]["recipe"]).read_text())
    return metadata, srt_recipe


def trace_manifest(srt_recipe):
    """The trace.json of the trajectory the recipe's steps replay (their TT_SELECTOR)."""
    selector = srt_recipe["benchmark"]["env"]["TT_SELECTOR"]
    (manifest,) = [m for _, m in tr.load_trace_manifests(TRAJECTORIES) if m.get("selector") == selector]
    return manifest


def serving_config(srt_recipe):
    """The serving config the steps read for the recipe's trajectory: scalars, vLLM arguments, environment."""
    manifest = trace_manifest(srt_recipe)
    path = COMMON / "serving" / f"{manifest.get('serving_config') or manifest['model']}.env"
    script = (
        'source "$1"; '
        "for v in SERVING_MODEL_REPO SERVING_MODEL_REVISION SERVING_MODEL_DIR_NAME SERVING_SERVED_MODEL_NAME "
        "SERVING_IMAGE_REF SERVING_TP SERVING_MAX_MODEL_LEN SERVING_GPU_MEM_UTIL SERVING_STARTUP_TIMEOUT_SEC; do "
        'printf "%s=%s\\0" "$v" "${!v}"; done; printf "\\0"; '
        'printf "%s\\0" "${SERVING_EXTRA_ARGS[@]}"; printf "\\0"; printf "%s\\0" "${SERVING_ENV[@]}"'
    )
    out = subprocess.run(["bash", "-c", script, "bash", str(path)], check=True, capture_output=True, text=True).stdout
    scalars, args, env = (part.strip("\0").split("\0") for part in out.split("\0\0"))
    return dict(item.split("=", 1) for item in scalars), args, env


def vllm_flags(argv):
    """`--name value` and bare `--flag` words as {name: value or True}."""
    flags, i = {}, 0
    while i < len(argv):
        assert argv[i].startswith("--"), argv[i]
        if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            flags[argv[i][2:]] = argv[i + 1]
            i += 2
        else:
            flags[argv[i][2:]] = True
            i += 1
    return flags


def same_value(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    try:
        return float(a) == float(b)
    except ValueError:
        return str(a) == str(b)


@pytest.mark.parametrize("recipe", RECIPES)
def test_metadata_installs_what_the_recipe_runs(recipe):
    metadata, srt_recipe = load(recipe)
    scalars, _, _ = serving_config(srt_recipe)
    assert re.fullmatch(r"[0-9a-f]{40}", metadata["repositories"]["srt_slurm"]["commit"])
    for image in metadata["container"]["images"]:
        assert ":sha256:" in image["url"]
        assert tr.image_file_name(image["url"]) == f"{image['name']}.sqsh"
    (weights,) = metadata["downloads"]["huggingface"]["repos"]
    assert (weights["repo_type"], weights["repo_id"], weights["revision"], weights["target"], weights["name"]) == (
        "model",
        scalars["SERVING_MODEL_REPO"],
        scalars["SERVING_MODEL_REVISION"],
        "shared",
        scalars["SERVING_MODEL_DIR_NAME"],
    )
    gpu_configs = metadata["run"]["gpu_configs"]
    assert set(gpu_configs) <= set(weights["when"]["gpu"])
    selector = trace_manifest(srt_recipe)["selector"]
    assert {config["model_configs"][0]["model_size"] for config in gpu_configs.values()} == {selector}


@pytest.mark.parametrize("recipe", RECIPES)
def test_srt_recipe_serves_the_serving_config(recipe):
    metadata, srt_recipe = load(recipe)
    scalars, extra_args, serving_env = serving_config(srt_recipe)
    agg = srt_recipe["roles"]["agg"]

    expected = vllm_flags(extra_args) | {
        "served-model-name": scalars["SERVING_SERVED_MODEL_NAME"],
        "tensor-parallel-size": scalars["SERVING_TP"],
        "max-model-len": scalars["SERVING_MAX_MODEL_LEN"],
        "gpu-memory-utilization": scalars["SERVING_GPU_MEM_UTIL"],
        "trust-remote-code": True,
    }
    assert set(agg["args"]) == set(expected)
    assert all(same_value(agg["args"][name], value) for name, value in expected.items()), agg["args"]
    for entry in serving_env:
        name, value = entry.split("=", 1)
        assert agg["env"][name] == value
    assert agg["gpus"] == int(scalars["SERVING_TP"]) == srt_recipe["resources"]["gpus_per_node"]
    health = srt_recipe["health_check"]
    assert health["max_attempts"] * health["interval_seconds"] >= int(scalars["SERVING_STARTUP_TIMEOUT_SEC"])
    assert srt_recipe["model"]["path"] == scalars["SERVING_MODEL_DIR_NAME"]
    images = {image["name"]: image["url"] for image in metadata["container"]["images"]}
    assert images[srt_recipe["model"]["container"]] == scalars["SERVING_IMAGE_REF"]


@pytest.mark.parametrize("recipe", RECIPES)
def test_srt_recipe_runs_the_tasktrace_steps(recipe):
    metadata, srt_recipe = load(recipe)
    manifest = trace_manifest(srt_recipe)
    images = {image["name"] for image in metadata["container"]["images"]}
    task_image = tr.image_file_name(manifest["image"]["reference"]).removesuffix(".sqsh")
    assert task_image in images
    assert srt_recipe["model"]["container"] in images
    assert srt_recipe["model"]["path"] in {repo["name"] for repo in metadata["downloads"]["huggingface"]["repos"]}
    assert srt_recipe["engine"]["vllm_serve_binary"] == "/tasktrace/common/tasktrace_vllm_serve.sh"
    assert srt_recipe["observability"]["tachometer"]["enabled"] is False
    assert TOOL_MOUNTS.items() <= srt_recipe["container_mounts"].items()

    mode = recipe.removesuffix("-gpu")
    steps = [srt_recipe["benchmark"]] + srt_recipe.get("services", [])
    if mode == "tasktrace-capture-replay":
        (capture,) = srt_recipe["services"]
        assert capture["command"] == ["bash", "/tasktrace/common/tasktrace_steps.sh", "capture"]
        assert capture["readiness"]["file"]["path"] == "tasktrace/capture/capture.env"
        assert capture["env"]["TT_TRAJECTORY_TIMINGS"] == "omit"
        for path in ("$LLMB_WORKLOAD/venv", "$LLMB_WORKLOAD/venv.version", "$LLMB_WORKLOAD/uv"):
            assert srt_recipe["container_mounts"][path] == path
    else:
        assert "services" not in srt_recipe
    assert srt_recipe["benchmark"]["command"] == "bash /tasktrace/common/tasktrace_steps.sh replay"
    for step in steps:
        assert step.get("container_image", step.get("container")) == task_image
        assert step["env"]["TT_MODE"] == mode
        assert step["env"]["TT_SELECTOR"] == manifest["selector"]
        assert step["env"].get("TT_LAYOUT", "inline") == "inline"
        assert step["env"]["TT_SERVER_URL"] == "http://localhost:8000"
    agg_env = srt_recipe["roles"]["agg"]["env"]
    assert {step["env"]["TT_CPUS"] for step in steps} == {agg_env["TT_CPUS"]}
    assert steps[-1]["env"]["TT_SERVER_RECORD"] == agg_env["TT_SERVER_RECORD"]
    assert len({step["env"]["TT_HIDE_PATHS"] for step in steps}) == 1
