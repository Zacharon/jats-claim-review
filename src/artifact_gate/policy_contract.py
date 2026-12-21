"""Declarative policy schema only. Resolution and execution belong to M4."""
from typing import Annotated, Literal
from pydantic import Field
from .contracts import ClaimClass, ClaimState, Digest, Nonempty, Strict


class PolicyImport(Strict):
    path: Nonempty
    sha256: Digest


class Match(Strict):
    central: bool | None = None
    classes: Annotated[list[ClaimClass], Field(min_length=1)]
    states: Annotated[list[ClaimState], Field(min_length=1)]
    confidence_below: Annotated[float, Field(ge=0, le=1)] | None = None


class Rule(Strict):
    id: Nonempty
    when: Match
    action: Literal["reject", "warn", "ignore"]
    reason: Nonempty


class OverridePolicy(Strict):
    allowed: bool = False
    require_identity: Literal[True] = True
    require_reason: Literal[True] = True
    require_authorization_receipt: Literal[True] = True


class Policy(Strict):
    schema_version: Literal["1.0"] = "1.0"
    id: Nonempty
    imports: list[PolicyImport]
    rules: list[Rule]
    overrides: dict[str, Rule]
    default_action: Literal["accept", "reject"] = "reject"
    human_override: OverridePolicy
