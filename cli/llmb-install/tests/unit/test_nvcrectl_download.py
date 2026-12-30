# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from llmb_install.downloads import nvcrectl


def test_nvcrectl_on_path_is_used_without_downloading(tmp_path, monkeypatch, capsys):
    client = tmp_path / "nvcrectl"
    client.write_text("existing client")
    monkeypatch.setattr(nvcrectl.shutil, "which", lambda name: str(client))
    download = Mock()
    monkeypatch.setattr(nvcrectl, "download_file", download)

    assert nvcrectl.ensure_nvcrectl(str(tmp_path)) == str(client)
    assert client.read_text() == "existing client"
    download.assert_not_called()
    assert f"Using nvcrectl from PATH: {client}" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("manifest_asset", "matches", "error"),
    [
        ("nvcrectl-darwin-arm64", True, None),
        ("nvcrectl-darwin-arm64", False, "SHA-256 mismatch"),
        ("nvcrectl-darwin-arm64.sigstore.json", True, "No SHA-256 entry for nvcrectl-darwin-arm64"),
    ],
)
def test_nvcrectl_verifies_published_checksum(tmp_path, monkeypatch, capsys, manifest_asset, matches, error):
    monkeypatch.setattr(nvcrectl.shutil, "which", lambda name: None)
    monkeypatch.setattr(nvcrectl.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(nvcrectl.platform, "machine", lambda: "arm64")
    upstream = b"upstream binary"
    digest = hashlib.sha256(upstream).hexdigest()

    def download_file(url, path):
        if url.endswith("/checksums.txt"):
            path.write_text(f"{digest}  {manifest_asset}\n")
        else:
            path.write_bytes(upstream if matches else b"not the upstream binary")

    download = Mock(side_effect=download_file)
    monkeypatch.setattr(nvcrectl, "download_file", download)

    release = f"{nvcrectl.NVCRE_URL}/releases/download/{nvcrectl.NVCRE_VERSION}"
    urls = [f"{release}/checksums.txt"]
    if manifest_asset == "nvcrectl-darwin-arm64":
        urls.append(f"{release}/nvcrectl-darwin-arm64")
    if error:
        with pytest.raises(RuntimeError, match=error):
            nvcrectl.ensure_nvcrectl(str(tmp_path))
        assert list((tmp_path / "bin").iterdir()) == []
    else:
        client = Path(nvcrectl.ensure_nvcrectl(str(tmp_path)))
        assert client == tmp_path / "bin" / "nvcrectl"
        assert client.read_bytes() == upstream
        assert os.access(client, os.X_OK)
        assert "Downloading nvcrectl" in capsys.readouterr().out
        assert nvcrectl.ensure_nvcrectl(str(tmp_path)) == str(client)
        assert "Reusing verified nvcrectl" in capsys.readouterr().out
        urls.append(f"{release}/checksums.txt")

    assert [call.args[0] for call in download.call_args_list] == urls
