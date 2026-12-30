# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kubernetes readiness checks and setup utilities."""

import base64
import json
import shutil
import subprocess
from typing import List, Optional

from llmb_install.utils.logging import get_logger

logger = get_logger(__name__)

# The CRD that llmb-run's WorkloadRun launcher applies against.
WORKLOADRUN_CRD = "workloadruns.nvcre.nvidia.com"

_KUBECTL_TIMEOUT_SECONDS = 15


def _kubectl(args: List[str], kubeconfig: Optional[str]) -> subprocess.CompletedProcess:
    cmd = ["kubectl"]
    if kubeconfig:
        cmd += ["--kubeconfig", kubeconfig]
    cmd += args
    return subprocess.run(cmd, capture_output=True, text=True, timeout=_KUBECTL_TIMEOUT_SECONDS)


def _get_nvcre_resource(args: list[str], kubeconfig: str | None, resource: str) -> tuple[str, str | None]:
    message = f"Could not reach or query the Kubernetes cluster (checking {resource})."
    guidance = "Check your kubeconfig and cluster credentials, then re-run the installer."
    try:
        result = _kubectl(args, kubeconfig)
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError(f"{message}\n  kubectl: {e}\n{guidance}") from e

    if result.returncode == 0:
        return result.stdout.strip(), None
    stderr = result.stderr.strip()
    status = stderr.lower()
    if "(notfound)" in status:
        return "", f"{resource} is missing."
    if "(forbidden)" in status or "(unauthorized)" in status:
        return "", f"Access denied when checking {resource}."
    last_line = stderr.splitlines()[-1].strip() if stderr else ""
    detail = f"\n  kubectl: {last_line}" if last_line else ""
    raise RuntimeError(f"{message}{detail}\n{guidance}")


def check_kubernetes_prerequisites(kubeconfig: str | None = None) -> str | None:
    """Return a readiness problem, or raise for a cluster query failure."""
    if not shutil.which("kubectl"):
        raise RuntimeError("'kubectl' is not on PATH. Install it and configure access to the target cluster.")

    _, crd_problem = _get_nvcre_resource(["get", "crd", WORKLOADRUN_CRD], kubeconfig, f"CRD '{WORKLOADRUN_CRD}'")
    ready, controller_problem = _get_nvcre_resource(
        ["get", "deployment", "nvcre-manager", "-n", "nvcre", "-o", "jsonpath={.status.readyReplicas}"],
        kubeconfig,
        "NVCRE deployment 'nvcre/nvcre-manager'",
    )
    if problem := crd_problem or controller_problem:
        return problem
    if not ready or int(ready) < 1:
        return "NVCRE deployment 'nvcre/nvcre-manager' has no ready replicas or is missing."
    return None


def _apply_secret(manifest: dict, kubeconfig: Optional[str]) -> subprocess.CompletedProcess:
    """Apply a Secret manifest through ``kubectl apply -f -``.

    The manifest travels over stdin, never in argv, where any local user could read the
    secret from the process list. ``apply`` also replaces an already-existing secret.
    """
    apply_cmd = ["kubectl", "apply", "-f", "-"]
    if kubeconfig:
        apply_cmd += ["--kubeconfig", kubeconfig]
    return subprocess.run(
        apply_cmd,
        input=json.dumps(manifest),
        capture_output=True,
        text=True,
        timeout=_KUBECTL_TIMEOUT_SECONDS,
    )


def _b64(value: str) -> str:
    return base64.b64encode(value.encode()).decode()


def create_image_pull_secrets(
    secret_names: List[str],
    ngc_api_key: str,
    namespace: str,
    kubeconfig: Optional[str] = None,
) -> None:
    """Create NGC docker-registry pull secrets in the given namespace.

    Each secret is a ``kubernetes.io/dockerconfigjson`` secret for ``nvcr.io`` using
    ``$oauthtoken`` as the username and the NGC API key as the password. Existing secrets
    with the same name are replaced (``kubectl apply``). Every secret is attempted; a
    RuntimeError then names the ones that could not be created.
    """
    print("\nCreating image pull secrets.")
    print("----------------------------")

    if not ngc_api_key:
        print("  ⚠️  No NGC API key provided; skipping secret creation.")
        return

    username = "$oauthtoken"
    docker_config = {
        "auths": {
            "nvcr.io": {
                "username": username,
                "password": ngc_api_key,
                "auth": _b64(f"{username}:{ngc_api_key}"),
            }
        }
    }

    failed: List[str] = []
    for name in secret_names:
        manifest = {
            "apiVersion": "v1",
            "kind": "Secret",
            "metadata": {"name": name, "namespace": namespace},
            "type": "kubernetes.io/dockerconfigjson",
            "data": {".dockerconfigjson": _b64(json.dumps(docker_config))},
        }
        try:
            result = _apply_secret(manifest, kubeconfig)
            if result.returncode == 0:
                print(f"  ✓ Secret '{name}' created/updated in namespace '{namespace}'")
            else:
                print(f"  ⚠️  Failed to apply secret '{name}': {result.stderr.strip()}")
                failed.append(name)
        except (OSError, subprocess.SubprocessError) as e:
            print(f"  ⚠️  Error creating secret '{name}': {e}")
            failed.append(name)

    if failed:
        # Without the secret every later nvcr.io pull fails, so do not let the install report success.
        raise RuntimeError(f"Failed to create image pull secret(s): {', '.join(failed)}")


def create_hf_token_secret(
    secret_name: str,
    hf_token: str,
    namespace: str,
    secret_key: str = "hf-token",
    kubeconfig: Optional[str] = None,
) -> bool:
    """Create a generic Kubernetes Secret holding the HuggingFace token.

    Uses ``kubectl apply`` so an existing secret is updated in place. The default key,
    ``hf-token``, is the one the inference Helm charts read. Returns True on success.
    """
    print("\nCreating HuggingFace token secret.")
    print("-----------------------------------")

    manifest = {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": secret_name, "namespace": namespace},
        "type": "Opaque",
        "data": {secret_key: _b64(hf_token)},
    }
    try:
        result = _apply_secret(manifest, kubeconfig)
        if result.returncode == 0:
            print(f"  ✓ HF token secret '{secret_name}' created/updated in namespace '{namespace}'")
            return True
        print(f"  ⚠️  Failed to apply HF token secret '{secret_name}': {result.stderr.strip()}")
        return False
    except (OSError, subprocess.SubprocessError) as e:
        print(f"  ⚠️  Error creating HF token secret '{secret_name}': {e}")
        return False
