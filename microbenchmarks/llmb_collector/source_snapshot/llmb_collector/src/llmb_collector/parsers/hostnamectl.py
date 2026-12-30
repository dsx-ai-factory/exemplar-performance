# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parser for ``hostnamectl --json=pretty``."""

from __future__ import annotations

from llmb_collector.models import ParsedOutput
from llmb_collector.parsers._json import load_json_object

# Machine, boot and product IDs, serials and asset tags are left out on purpose.
_FIELDS = {
    "Hostname": "hostname",
    "Chassis": "chassis",
    "HardwareVendor": "hardware_vendor",
    "HardwareModel": "hardware_model",
    "FirmwareVendor": "firmware_vendor",
    "FirmwareVersion": "firmware_version",
    "KernelName": "kernel_name",
    "KernelRelease": "kernel_release",
    "KernelVersion": "kernel_version",
    "OperatingSystemPrettyName": "os_pretty_name",
}


class HostnamectlInfo(ParsedOutput):
    hostname: str | None = None
    chassis: str | None = None
    hardware_vendor: str | None = None
    hardware_model: str | None = None
    firmware_vendor: str | None = None
    firmware_version: str | None = None
    kernel_name: str | None = None
    kernel_release: str | None = None
    kernel_version: str | None = None
    os_pretty_name: str | None = None


def parse_hostnamectl(stdout: str) -> HostnamectlInfo:
    """Parse host, hardware, kernel and OS fields; newer systemd adds firmware fields."""
    data = load_json_object(stdout)
    if not _FIELDS.keys() & data.keys():
        raise ValueError("no hostnamectl fields found")
    return HostnamectlInfo(**{field: data[key] for key, field in _FIELDS.items() if key in data})
