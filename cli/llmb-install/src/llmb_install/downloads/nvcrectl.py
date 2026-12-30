# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install the NVCRE client on the launch host if it isn't already available."""

import hashlib
import os
import platform
import re
import shutil
import tempfile
from pathlib import Path

from llmb_install.constants import NVCRE_URL, NVCRE_VERSION
from llmb_install.utils.download import download_file


def _sha256(path: Path) -> str:
    with path.open("rb") as binary:
        return hashlib.file_digest(binary, "sha256").hexdigest()


def ensure_nvcrectl(install_path: str) -> str:
    """Use the user's client, or install a verified release under the LLMB install directory."""
    if client := shutil.which("nvcrectl"):
        print(f"Using nvcrectl from PATH: {client}")
        return client

    system, machine = platform.system().lower(), platform.machine().lower()
    arch = {"x86_64": "amd64", "aarch64": "arm64"}.get(machine, machine)
    asset = f"nvcrectl-{system}-{arch}"
    release_url = f"{NVCRE_URL}/releases/download/{NVCRE_VERSION}"

    bin_dir = Path(install_path).resolve() / "bin"
    dest = bin_dir / "nvcrectl"
    bin_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=bin_dir) as staging_dir:
        staging = Path(staging_dir)
        manifest = staging / "checksums.txt"
        print(f"Fetching published SHA-256 checksums for nvcrectl {NVCRE_VERSION}...")
        download_file(f"{release_url}/{manifest.name}", manifest)
        entry = re.search(
            rf"^([0-9a-fA-F]{{64}})[ \t]+{re.escape(asset)}$", manifest.read_text(encoding="utf-8"), re.MULTILINE
        )
        if not entry:
            raise RuntimeError(
                f"No SHA-256 entry for {asset} in the NVCRE {NVCRE_VERSION} release checksums. "
                f"Install nvcrectl from {NVCRE_URL}."
            )
        checksum = entry[1].lower()
        if dest.is_file() and os.access(dest, os.X_OK) and _sha256(dest) == checksum:
            print(f"Reusing verified nvcrectl {NVCRE_VERSION} at {dest}")
            return str(dest)

        print(f"Downloading nvcrectl {NVCRE_VERSION} for {system}/{arch}...")
        binary = staging / asset
        download_file(f"{release_url}/{asset}", binary)
        if _sha256(binary) != checksum:
            raise RuntimeError(f"nvcrectl {NVCRE_VERSION} SHA-256 mismatch for {asset}; binary not installed.")
        binary.chmod(0o755)
        binary.replace(dest)
    return str(dest)
