# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed parsers for collector command stdout, selected by the command's ``parser:`` key."""

from __future__ import annotations

from collections.abc import Callable

from llmb_collector.models import ParsedOutput
from llmb_collector.parsers.dmi import DmiInfo, parse_dmi
from llmb_collector.parsers.dpkg_status import DpkgStatusInfo, parse_dpkg_status
from llmb_collector.parsers.ethtool import EthtoolInfo, EthtoolInterface, parse_ethtool
from llmb_collector.parsers.free import FreeInfo, MemoryUsage, parse_free
from llmb_collector.parsers.hostnamectl import HostnamectlInfo, parse_hostnamectl
from llmb_collector.parsers.ibstat import (
    IbstatCa,
    IbstatInfo,
    IbstatListInfo,
    IbstatPort,
    parse_ibstat,
    parse_ibstat_list,
)
from llmb_collector.parsers.ibv_devices import IbvDevicesInfo, parse_ibv_devices
from llmb_collector.parsers.ibv_devinfo import (
    IbvDevice,
    IbvDevinfoInfo,
    IbvPort,
    parse_ibv_devinfo,
)
from llmb_collector.parsers.ip_link import IpLink, IpLinkInfo, parse_ip_link
from llmb_collector.parsers.lsb_release import LsbReleaseInfo, parse_lsb_release
from llmb_collector.parsers.lsblk import BlockDevice, LsblkInfo, parse_lsblk
from llmb_collector.parsers.lscpu import LscpuInfo, parse_lscpu
from llmb_collector.parsers.nvidia_smi import NvidiaGpu, NvidiaSmiInfo, parse_nvidia_smi
from llmb_collector.parsers.os_release import OsReleaseInfo, parse_os_release
from llmb_collector.parsers.rdma import (
    RdmaDev,
    RdmaDevInfo,
    RdmaLink,
    RdmaLinkInfo,
    RdmaLinkStatistics,
    RdmaStatisticInfo,
    parse_rdma_dev,
    parse_rdma_link,
    parse_rdma_statistic,
)
from llmb_collector.parsers.uname import UnameInfo, parse_uname
from llmb_collector.parsers.version import VersionInfo, parse_version

PARSERS: dict[str, Callable[[str], ParsedOutput]] = {
    "dmi": parse_dmi,
    "dpkg_status": parse_dpkg_status,
    "ethtool": parse_ethtool,
    "free": parse_free,
    "hostnamectl": parse_hostnamectl,
    "ibstat": parse_ibstat,
    "ibstat_list": parse_ibstat_list,
    "ibv_devices": parse_ibv_devices,
    "ibv_devinfo": parse_ibv_devinfo,
    "ip_link": parse_ip_link,
    "lsb_release": parse_lsb_release,
    "lsblk": parse_lsblk,
    "lscpu": parse_lscpu,
    "nvidia_smi": parse_nvidia_smi,
    "os_release": parse_os_release,
    "rdma_dev": parse_rdma_dev,
    "rdma_link": parse_rdma_link,
    "rdma_statistic": parse_rdma_statistic,
    "uname": parse_uname,
    "version": parse_version,
}

# Parsers whose command can exit non-zero yet still print usable stdout,
# e.g. ``xargs ethtool`` exits 123 when any one interface fails, and
# ``grep`` over DMI files exits 2 when a file is missing.
PARSE_ON_NONZERO_EXIT: frozenset[str] = frozenset({"dmi", "ethtool"})

__all__ = [
    "PARSERS",
    "PARSE_ON_NONZERO_EXIT",
    "BlockDevice",
    "DmiInfo",
    "DpkgStatusInfo",
    "EthtoolInfo",
    "EthtoolInterface",
    "FreeInfo",
    "HostnamectlInfo",
    "IbstatCa",
    "IbstatInfo",
    "IbstatListInfo",
    "IbstatPort",
    "IbvDevice",
    "IbvDevicesInfo",
    "IbvDevinfoInfo",
    "IbvPort",
    "IpLink",
    "IpLinkInfo",
    "LsbReleaseInfo",
    "LsblkInfo",
    "LscpuInfo",
    "MemoryUsage",
    "NvidiaGpu",
    "NvidiaSmiInfo",
    "OsReleaseInfo",
    "RdmaDev",
    "RdmaDevInfo",
    "RdmaLink",
    "RdmaLinkInfo",
    "RdmaLinkStatistics",
    "RdmaStatisticInfo",
    "UnameInfo",
    "UnknownParserError",
    "VersionInfo",
    "parse_stdout",
]


class UnknownParserError(LookupError):
    """The ``parser:`` name in a command spec is not registered."""

    def __init__(self, parser: str) -> None:
        super().__init__(f"unknown parser {parser!r}; registered: {', '.join(sorted(PARSERS))}")
        self.parser = parser


def parse_stdout(parser: str, stdout: str) -> ParsedOutput:
    """Run the named parser on ``stdout``.

    Raises :class:`UnknownParserError` for an unregistered name; any other
    exception means the output could not be parsed.
    """
    func = PARSERS.get(parser)
    if func is None:
        raise UnknownParserError(parser)
    return func(stdout)
