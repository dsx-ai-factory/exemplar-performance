# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A Kubernetes install provisions images, HuggingFace assets and tools in-cluster, not locally."""

import os
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from llmb_install.cluster.kubernetes import WORKLOADRUN_CRD, check_kubernetes_prerequisites
from llmb_install.config.models import InstallConfig, KubernetesConfig, SlurmConfig
from llmb_install.constants import NVCRE_URL
from llmb_install.core import installer
from llmb_install.core.installer import Installer

LOCAL_SETUP = (
    "setup_compute_uv_binaries",
    "setup_compute_managed_python",
    "get_required_images",
    "fetch_container_images",
    "download_huggingface_files_for_workloads",
    "fetch_and_install_tools",
)


def _config(tmp_path, kubernetes=None):
    return InstallConfig(
        install_path=str(tmp_path / "install"),
        venv_type="uv",
        gpu_type="gb300",
        node_architecture="aarch64",
        selected_workloads=["w1"],
        kubernetes=kubernetes,
        slurm=(
            None if kubernetes else SlurmConfig(account="a", gpu_partition="g", cpu_partition="c", gpu_partition_gres=4)
        ),
        nvl_domain=72,
        dev_mode=True,
    )


@pytest.fixture
def local_setup(monkeypatch):
    """Patch everything a local install would do, and return the mocks that must not run."""
    mocks = {name: Mock(return_value={}) for name in LOCAL_SETUP}
    # A local install would try these for real (enroot, GitHub downloads).
    mocks["get_required_tools"] = Mock(return_value=[("nsys", "1.0")])
    for name, mock in mocks.items():
        monkeypatch.setattr(f"llmb_install.core.installer.{name}", mock)
    for name in (
        "install_state_exists",
        "clear_install_state",
        "save_install_state",
        "create_llmb_run_symlink",
        "print_dependency_group_summary",
        "run_setup_tasks",
        "save_system_config",
        "create_virtual_environment",
    ):
        monkeypatch.setattr(f"llmb_install.core.installer.{name}", Mock(return_value=False))
    monkeypatch.setattr("llmb_install.core.installer.check_kubernetes_prerequisites", Mock(return_value=None))
    monkeypatch.setattr("llmb_install.core.installer.ensure_nvcrectl", Mock(return_value="/tools/nvcrectl"))
    monkeypatch.setattr("llmb_install.core.installer.get_venv_environment", Mock(return_value={}))
    return mocks


def test_kubernetes_install_does_not_download_images_assets_or_tools(tmp_path, local_setup):
    config = _config(tmp_path, KubernetesConfig(namespace="ns", workdir_pvc="pvc"))

    Installer()._perform_installation(config, {"w1": {"name": "w1", "path": "/repo/w1"}})

    for name, mock in local_setup.items():
        assert not mock.called, f"{name} must not run for a Kubernetes install"


def test_kubernetes_install_runs_the_standard_venv_and_clone_flow(tmp_path, local_setup, monkeypatch):
    """Only images/HF/tools are skipped: venvs and git clones go through the standard machinery."""
    create_venv = Mock()
    install_deps = Mock()
    clone = Mock()
    monkeypatch.setattr("llmb_install.core.installer.create_virtual_environment", create_venv)
    monkeypatch.setattr("llmb_install.core.installer.install_dependencies", install_deps)
    monkeypatch.setattr("llmb_install.core.installer.clone_git_repos", clone)

    config = _config(tmp_path, KubernetesConfig(namespace="ns"))
    workloads = {
        "w1": {
            "name": "w1",
            "path": "/repo/w1",
            "setup": {
                "dependencies": {
                    "git": {"megatron_bridge": {"url": "https://example.com/mb.git", "commit": "abc"}},
                    "pip": [{"package": "nemo_run", "url": "https://example.com/run.git", "commit": "def"}],
                }
            },
        }
    }

    Installer()._perform_installation(config, workloads)

    create_venv.assert_called_once()
    install_deps.assert_called_once()
    clone.assert_called_once()

    # The venv is created under the install path and both the dependency
    # install and the recorded workload config point at it, so the launcher
    # can activate it.
    venv_path = create_venv.call_args.args[0]
    assert venv_path.startswith(str(config.install_path) + "/venvs/")
    assert install_deps.call_args.args[0] == venv_path
    cluster_config = yaml.safe_load((Path(config.install_path) / "cluster_config.yaml").read_text())
    assert cluster_config["workloads"]["config"]["w1"]["venv_path"] == venv_path
    assert cluster_config["execution_target"] == "kubernetes"
    # and the local downloads are still skipped
    for name, mock in local_setup.items():
        assert not mock.called, f"{name} must not run for a Kubernetes install"


def test_slurm_install_still_downloads_images_assets_and_tools(tmp_path, local_setup, monkeypatch):
    config = _config(tmp_path)
    python_dir = str(tmp_path / "python")
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", python_dir)

    Installer()._perform_installation(config, {"w1": {"name": "w1", "path": "/repo/w1"}})

    for name in LOCAL_SETUP:
        assert local_setup[name].called, f"{name} should run for a Slurm install"
    assert os.environ["UV_PYTHON_INSTALL_DIR"] == python_dir
    cluster_config = yaml.safe_load((Path(config.install_path) / "cluster_config.yaml").read_text())
    assert "UV_PYTHON_INSTALL_DIR" not in cluster_config["environment"]


def test_ngc_key_from_the_prompt_reaches_image_pull_secret_creation(tmp_path, local_setup, monkeypatch):
    create_secrets = Mock()
    monkeypatch.setattr("llmb_install.cluster.kubernetes.create_image_pull_secrets", create_secrets)
    config = _config(
        tmp_path,
        KubernetesConfig(namespace="ns", image_pull_secrets=["ngc-secret"], ngc_api_key="nvapi-KEY"),
    )

    Installer()._perform_installation(config, {"w1": {"name": "w1", "path": "/repo/w1"}})

    create_secrets.assert_called_once()
    assert create_secrets.call_args.kwargs["ngc_api_key"] == "nvapi-KEY"
    assert create_secrets.call_args.kwargs["secret_names"] == ["ngc-secret"]


@pytest.mark.parametrize("action", ["abort", "continue"])
def test_nvcre_gate_does_not_checkpoint_pending_pull_secrets(tmp_path, local_setup, monkeypatch, action):
    installer.check_kubernetes_prerequisites.return_value = "Controller missing."
    monkeypatch.setattr(installer.sys.stdin, "isatty", lambda: True)
    ui = Mock()
    ui.prompt_select.return_value = action
    monkeypatch.setattr(Installer, "create_ui", lambda self, mode: ui)
    calls = Mock()
    calls.attach_mock(installer.save_install_state, "save_state")
    monkeypatch.setattr("llmb_install.cluster.kubernetes.create_image_pull_secrets", calls.create_secrets)
    config = _config(
        tmp_path, KubernetesConfig(namespace="ns", image_pull_secrets=["ngc-secret"], ngc_api_key="<API_KEY>")
    )
    config.dev_mode = False
    workloads = {"w1": {"name": "w1", "path": "/repo/w1"}}

    if action == "abort":
        with pytest.raises(RuntimeError, match="Controller missing"):
            Installer()._perform_installation(config, workloads)
        assert calls.mock_calls == []
    else:
        Installer()._perform_installation(config, workloads)
        assert [call[0] for call in calls.mock_calls[:2]] == ["create_secrets", "save_state"]


@pytest.mark.parametrize(
    "stderr",
    [
        "Error from server (Forbidden): access denied",
        "Error from server (Forbidden): access denied\nAdditional diagnostic information",
        "error: You must be logged in to the server (Unauthorized)",
    ],
)
def test_nvcre_check_reports_denied_reads_as_a_readiness_problem(monkeypatch, stderr):
    monkeypatch.setattr("llmb_install.cluster.kubernetes.shutil.which", lambda name: name)
    run = Mock(return_value=subprocess.CompletedProcess(["kubectl"], 1, "", stderr))
    monkeypatch.setattr("llmb_install.cluster.kubernetes.subprocess.run", run)

    assert check_kubernetes_prerequisites().startswith("Access denied when checking CRD")


def test_nvcre_check_raises_with_last_line_for_query_failure(monkeypatch):
    monkeypatch.setattr("llmb_install.cluster.kubernetes.shutil.which", lambda name: name)
    stderr = "Discovery warning\n  The connection to the server was refused  \n"
    run = Mock(return_value=subprocess.CompletedProcess(["kubectl"], 1, "", stderr))
    monkeypatch.setattr("llmb_install.cluster.kubernetes.subprocess.run", run)

    with pytest.raises(RuntimeError, match="Could not reach or query") as exc:
        check_kubernetes_prerequisites()
    assert str(exc.value).splitlines() == [
        f"Could not reach or query the Kubernetes cluster (checking CRD '{WORKLOADRUN_CRD}').",
        "  kubectl: The connection to the server was refused",
        "Check your kubeconfig and cluster credentials, then re-run the installer.",
    ]
    assert "Discovery warning" not in str(exc.value)


def test_ready_cluster_is_not_modified_with_setup_opt_in(tmp_path, local_setup, monkeypatch, capsys):
    run = Mock()
    monkeypatch.setattr(installer.subprocess, "run", run)
    k8s = KubernetesConfig(run_nvcrectl_init=True)
    installer.ensure_nvcrectl.side_effect = lambda path: print("nvcrectl provisioning") or "/tools/nvcrectl"

    Installer()._ensure_nvcre(_config(tmp_path, k8s), k8s, allow_prompt=False)

    run.assert_not_called()
    heading = "Checking NVCRE (Kubernetes)"
    assert capsys.readouterr().out.splitlines()[1:] == [
        heading,
        "-" * len(heading),
        "nvcrectl provisioning",
        "",
        "Checking the WorkloadRun CRD and NVCRE controller on the cluster...",
        "  ✓ NVCRE WorkloadRun CRD and controller are ready.",
    ]


@pytest.mark.parametrize(
    ("problem", "actions", "after_setup", "aborts"),
    [
        ("Controller missing.", ["abort"], None, True),
        ("Controller missing.", ["continue"], None, False),
        ("Access denied.", ["continue"], None, False),
        ("Controller missing.", ["setup"], None, False),
        ("Controller missing.", ["setup", "continue"], "Controller missing.", False),
        ("Controller missing.", ["setup", "abort"], "Controller missing.", True),
    ],
)
def test_interactive_nvcre_readiness_choices(
    tmp_path, local_setup, monkeypatch, capsys, problem, actions, after_setup, aborts
):
    readiness = Mock(side_effect=[problem, after_setup])
    monkeypatch.setattr(installer, "check_kubernetes_prerequisites", readiness)
    monkeypatch.setattr(installer.sys.stdin, "isatty", lambda: True)
    ui = Mock(spec=["prompt_select"])
    ui.prompt_select.side_effect = actions
    monkeypatch.setattr(Installer, "create_ui", lambda self, mode: ui)
    run = Mock()
    monkeypatch.setattr(installer.subprocess, "run", run)
    k8s = KubernetesConfig()
    config = _config(tmp_path, k8s)

    if aborts:
        with pytest.raises(RuntimeError, match="Controller missing.*Ask your cluster admin"):
            Installer()._ensure_nvcre(config, k8s, allow_prompt=True)
    else:
        Installer()._ensure_nvcre(config, k8s, allow_prompt=True)
    setup = actions[0] == "setup"
    assert [call.args[0] for call in run.call_args_list] == ([["/tools/nvcrectl", "setup", "init"]] if setup else [])
    assert readiness.call_count == (2 if setup else 1)
    assert ui.prompt_select.call_count == len(actions)
    for i, call in enumerate(ui.prompt_select.call_args_list):
        assert call.kwargs["default"] == "abort"
        assert {choice["value"] for choice in call.kwargs["choices"]} == (
            {"setup", "continue", "abort"} if i == 0 else {"continue", "abort"}
        )
    if actions[-1] == "continue":
        output = capsys.readouterr().out
        assert "Warning: Continuing installation:" in output
        assert "Ask your cluster admin" in output
        assert NVCRE_URL in output


@pytest.mark.parametrize("message", ["'kubectl' is not on PATH", "Could not reach or query the Kubernetes cluster"])
def test_nvcre_override_does_not_bypass_cluster_query_failure(tmp_path, local_setup, monkeypatch, message):
    installer.check_kubernetes_prerequisites.side_effect = RuntimeError(message)
    run = Mock()
    monkeypatch.setattr(installer.subprocess, "run", run)
    k8s = KubernetesConfig(run_nvcrectl_init=True, allow_unready_nvcre=True)

    with pytest.raises(RuntimeError, match=message) as exc:
        Installer()._ensure_nvcre(_config(tmp_path, k8s), k8s, allow_prompt=False)
    assert str(exc.value) == message
    run.assert_not_called()


@pytest.mark.parametrize(
    ("opt_in", "allow_unready", "setup_exit", "ready_after_setup", "error"),
    [
        (False, False, 0, False, "no ready replicas or is missing"),
        (False, True, 0, False, None),
        (True, True, 1, False, "setup init' failed"),
        (True, False, 0, False, "still not ready after setup"),
        (True, True, 0, False, None),
        (True, False, 0, True, None),
    ],
)
def test_nvcre_requires_a_running_controller_even_when_crd_exists(
    tmp_path, monkeypatch, capsys, opt_in, allow_unready, setup_exit, ready_after_setup, error
):
    monkeypatch.setattr(installer, "ensure_nvcrectl", lambda path: "/tools/nvcrectl")
    monkeypatch.setattr("llmb_install.cluster.kubernetes.shutil.which", lambda name: name)
    setup_ran = False

    def run_command(cmd, **kwargs):
        nonlocal setup_ran
        if cmd[:3] == ["/tools/nvcrectl", "setup", "init"]:
            setup_ran = True
            if setup_exit:
                raise subprocess.CalledProcessError(setup_exit, cmd)
            return subprocess.CompletedProcess(cmd, 0)
        if cmd[0] == "kubectl" and "crd" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "CRD present", "")
        if cmd[0] == "kubectl" and "nvcre-manager" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "1" if setup_ran and ready_after_setup else "", "")
        raise AssertionError(f"Unexpected command: {cmd}")

    run = Mock(side_effect=run_command)
    monkeypatch.setattr(installer.subprocess, "run", run)
    k8s = KubernetesConfig(
        kubeconfig="/cluster/config",
        run_nvcrectl_init=opt_in,
        allow_unready_nvcre=allow_unready,
        nvcrectl_chart_version="v0.16.0",
    )
    config = _config(tmp_path, k8s)
    if error:
        with pytest.raises(RuntimeError, match=error) as exc:
            Installer()._ensure_nvcre(config, k8s, allow_prompt=False)
        assert "Ask your cluster admin" in str(exc.value)
    else:
        Installer()._ensure_nvcre(config, k8s, allow_prompt=False)
        if allow_unready:
            assert "Continuing installation:" in capsys.readouterr().out
    commands = [call.args[0] for call in run.call_args_list]
    setup_commands = [cmd for cmd in commands if cmd[0] == "/tools/nvcrectl"]
    if opt_in:
        assert setup_commands == [
            [
                "/tools/nvcrectl",
                "setup",
                "init",
                "--kubeconfig",
                "/cluster/config",
                "--version",
                "v0.16.0",
                "--auto-approve",
            ]
        ]
    else:
        assert setup_commands == []
    assert sum(cmd[0] == "kubectl" and "nvcre-manager" in cmd for cmd in commands) == (
        2 if opt_in and setup_exit == 0 else 1
    )


def _resume_edit(tmp_path, resume_config, monkeypatch):
    """Run the resume 'edit' prompts with every Slurm prompt wired to fail."""

    def slurm_prompt_must_not_run(*args, **kwargs):
        raise AssertionError("a Kubernetes install must not be asked for Slurm settings")

    monkeypatch.setattr("llmb_install.ui.prompts.slurm.prompt_slurm_info", slurm_prompt_must_not_run)
    monkeypatch.setattr("llmb_install.core.installer.prompt_image_download_method", slurm_prompt_must_not_run)
    monkeypatch.setattr(
        "llmb_install.ui.prompts.environment.prompt_environment_variables", lambda ui, **kw: {"HF_TOKEN": "hf_x"}
    )
    installer = Installer()
    installer.workloads = {}
    return installer._collect_limited_configuration(
        ui_mode="simple", resume_config=resume_config, completed_workloads=["w1"], args=None
    )


def test_resume_edit_of_a_kubernetes_install_keeps_the_kubernetes_target(tmp_path, monkeypatch):
    resume = _config(tmp_path, KubernetesConfig(namespace="ns", workdir_pvc="pvc"))

    edited = _resume_edit(tmp_path, resume, monkeypatch)

    assert edited.kubernetes == resume.kubernetes
    assert edited.slurm is None
    assert edited.image_download_method == "local"


def test_resume_edit_of_a_slurm_install_still_prompts_for_slurm(tmp_path, monkeypatch):
    resume = _config(tmp_path)
    prompted = []
    monkeypatch.setattr(
        "llmb_install.ui.prompts.slurm.prompt_slurm_info",
        lambda ui, defaults, express_mode: (
            prompted.append(defaults) or {"slurm": {"account": "a", "gpu_partition": "g", "cpu_partition": "c"}}
        ),
    )
    monkeypatch.setattr("llmb_install.core.installer.prompt_image_download_method", lambda ui, d, express_mode: "slurm")
    monkeypatch.setattr("llmb_install.ui.prompts.environment.prompt_environment_variables", lambda ui, **kw: {})
    installer = Installer()
    installer.workloads = {}

    edited = installer._collect_limited_configuration(
        ui_mode="simple", resume_config=resume, completed_workloads=["w1"], args=None
    )

    assert prompted and edited.slurm.account == "a"
    assert edited.kubernetes is None
    assert edited.image_download_method == "slurm"
