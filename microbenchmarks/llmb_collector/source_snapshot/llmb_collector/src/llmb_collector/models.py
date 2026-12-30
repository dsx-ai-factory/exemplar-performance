# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pydantic models for collector output."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SerializeAsAny,
    computed_field,
    model_validator,
)

if TYPE_CHECKING:
    from llmb_collector.command_loader import CommandSpec

VOLATILE: dict[str, Any] = {"volatile": True}
"""``json_schema_extra`` marking a parsed field whose value changes from moment
to moment, such as memory in use; consolidation ignores it when comparing nodes."""

UNORDERED: dict[str, Any] = {"unordered": True}
"""``json_schema_extra`` marking a parsed list whose order carries no meaning,
such as block devices; consolidation ignores the order when comparing nodes."""


class ParsedOutput(BaseModel):
    """Base for typed parser results.

    Dumps carry ``class_name`` and ``class_version`` so :func:`load_parsed` can
    rebuild the concrete subclass from JSON. Bump ``SCHEMA_VERSION`` on a
    subclass whenever its fields change incompatibly.
    """

    model_config = ConfigDict(extra="forbid")

    SCHEMA_VERSION: ClassVar[int] = 1
    _registry: ClassVar[dict[str, type[ParsedOutput]]] = {}

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        existing = ParsedOutput._registry.get(cls.__name__)
        if existing is not None and existing is not cls:
            raise TypeError(
                f"Duplicate ParsedOutput class name {cls.__name__!r}: " f"{existing.__module__} and {cls.__module__}"
            )
        ParsedOutput._registry[cls.__name__] = cls

    @computed_field
    @property
    def class_name(self) -> str:
        return type(self).__name__

    @computed_field
    @property
    def class_version(self) -> int:
        return type(self).SCHEMA_VERSION


def load_parsed(data: dict[str, Any]) -> ParsedOutput:
    """Rebuild a :class:`ParsedOutput` subclass from its JSON dump."""
    import llmb_collector.parsers  # noqa: F401  (registers the built-in subclasses)

    name = data.get("class_name")
    cls = ParsedOutput._registry.get(name) if isinstance(name, str) else None
    if cls is None:
        raise ValueError(f"unknown parsed class_name {name!r}")
    version = data.get("class_version")
    if version != cls.SCHEMA_VERSION:
        raise ValueError(f"{name}: unsupported class_version {version!r} (expected {cls.SCHEMA_VERSION})")
    fields = {k: v for k, v in data.items() if k not in ("class_name", "class_version")}
    return cls.model_validate(fields)


Parsed = Annotated[
    SerializeAsAny[ParsedOutput] | None,
    BeforeValidator(lambda v: load_parsed(v) if isinstance(v, dict) else v),
]
"""A parsed result that dumps with its subclass fields and reloads from a dict."""


class CommandResult(BaseModel):
    """Result of running one collector command."""

    model_config = ConfigDict(extra="forbid")

    cmdline: str
    returncode: int = -1
    stdout: str = ""
    stderr: str = ""
    exception: str | None = None
    # Not part of the v1 wire format.
    started_at: str | None = Field(default=None, exclude=True)
    duration_s: float | None = Field(default=None, exclude=True)
    timed_out: bool = Field(default=False, exclude=True)
    parsed: Parsed = Field(default=None, exclude=True)
    parse_error: str | None = Field(default=None, exclude=True)


class CollectReportV1(BaseModel):
    """Version 1 collector report: realms map command ids to results."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["1"] = "1"
    collected_at: str
    system: dict[str, CommandResult] | None = None
    network: dict[str, CommandResult] | None = None
    container: dict[str, CommandResult] | None = None
    env: dict[str, str] | None = None


class CommandResultV2(BaseModel):
    """Version 2 result: the command's config plus everything its run produced."""

    model_config = ConfigDict(extra="forbid")

    id: str
    description: str = ""
    argv: list[str]
    command: str
    exit_code: int = -1
    stdout: str = ""
    stderr: str = ""
    exception: str | None = None
    started_at: str | None = None
    duration_s: float | None = None
    timed_out: bool = False
    parsed: Parsed = None
    parse_error: str | None = None

    @classmethod
    def from_run(cls, spec: CommandSpec, result: CommandResult) -> CommandResultV2:
        return cls(
            id=spec.id,
            description=spec.description,
            argv=list(spec.argv),
            command=result.cmdline,
            exit_code=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
            exception=result.exception,
            started_at=result.started_at,
            duration_s=result.duration_s,
            timed_out=result.timed_out,
            parsed=result.parsed,
            parse_error=result.parse_error,
        )


class DomainV2(BaseModel):
    """One command YAML file's results, keyed by command id."""

    model_config = ConfigDict(extra="forbid")

    commands: dict[str, CommandResultV2]

    @model_validator(mode="after")
    def _keys_match_ids(self) -> DomainV2:
        for key, result in self.commands.items():
            if key != result.id:
                raise ValueError(f"command key {key!r} does not match id {result.id!r}")
        return self


class RealmV2(BaseModel):
    """One realm's results, keyed by domain."""

    model_config = ConfigDict(extra="forbid")

    domains: dict[str, DomainV2]


class CollectReportV2(BaseModel):
    """Version 2 collector report: realm, then domain, then command."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["2"] = "2"
    collected_at: str
    system: RealmV2 | None = None
    network: RealmV2 | None = None
    container: RealmV2 | None = None
    env: dict[str, str] | None = None


class ReportBodyV2(BaseModel):
    """One node's realms and environment, without the report header."""

    model_config = ConfigDict(extra="forbid")

    system: RealmV2 | None = None
    network: RealmV2 | None = None
    container: RealmV2 | None = None
    env: dict[str, str] | None = None


class ConsolidatedReportV2(BaseModel):
    """Version 2 reports from the nodes of one job, combined into one.

    In the ``shared`` layout, results that are the same on every node are in
    ``shared`` and ``nodes`` holds only what differs. In the ``per_node`` layout,
    ``nodes`` holds every node's full results. Both list the differing paths,
    such as ``system/software/sinfo_version`` or ``env/SLURM_PROCID``, and
    ``differences`` maps differing paths to readable reasons.
    """

    model_config = ConfigDict(extra="forbid")

    version: Literal["2"] = "2"
    kind: Literal["consolidated"] = "consolidated"
    layout: Literal["shared", "per_node"]
    consolidated_at: str
    sources: dict[str, str]
    shared: ReportBodyV2 | None = None
    nodes: dict[str, ReportBodyV2]
    differing: list[str] = Field(default_factory=list)
    differences: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _consistent(self) -> ConsolidatedReportV2:
        if (self.layout == "shared") != (self.shared is not None):
            raise ValueError("shared must be set exactly when layout is 'shared'")
        if set(self.nodes) != set(self.sources):
            raise ValueError("nodes and sources must name the same nodes")
        if self.differing != sorted(set(self.differing)):
            raise ValueError("differing must be sorted and unique")
        if not set(self.differences) <= set(self.differing):
            raise ValueError("differences may only explain paths in differing")
        return self
