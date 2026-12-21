"""Versioned contracts. Evidence classification and policy execution are not implemented."""
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Confidence = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Nonempty = Annotated[str, Field(min_length=1, pattern=r"\S")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ClaimState(StrEnum):
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    INSUFFICIENT = "insufficient"
    UNVERIFIABLE = "unverifiable"


class ClaimClass(StrEnum):
    NUMERIC = "numeric_consistency"
    CITATION = "citation_support"
    RETRACTION = "retracted_source"


class Span(Strict):
    document_sha256: Digest
    start: Annotated[int, Field(ge=0, strict=True)]
    end: Annotated[int, Field(gt=0, strict=True)]
    quote: Nonempty

    @model_validator(mode="after")
    def ordered(self):
        if self.end <= self.start or self.end - self.start != len(self.quote):
            raise ValueError("span offsets must match Unicode code-point quote length")
        return self


class Provenance(Strict):
    implementation: Nonempty
    model: Nonempty  # 'none' for deterministic modules
    model_digest: Digest | None
    prompt_version: Nonempty
    prompt_sha256: Digest
    parameters: dict

    @model_validator(mode="after")
    def model_pin(self):
        if self.model != "none" and self.model_digest is None:
            raise ValueError("model inference requires a model digest")
        return self


class Claim(Strict):
    id: Nonempty
    span: Span
    section: Nonempty
    central: bool
    central_reason: Nonempty
    tagger_version: Nonempty
    eligible_classes: list[ClaimClass]  # empty means extracted, outside v1 checking scope
    extraction_confidence: Confidence
    confidence_kind: Literal["heuristic_uncalibrated", "model_uncalibrated", "manual_uncalibrated"]


class SourceAccess(Strict):
    source_id: Nonempty
    status: Literal["inaccessible", "unparseable"]
    reason: Nonempty


class Classification(Strict):
    claim_id: Nonempty
    claim_class: ClaimClass
    state: ClaimState
    confidence: Confidence
    claim_spans: Annotated[list[Span], Field(min_length=1)]
    evidence_spans: list[Span]
    access_failures: list[SourceAccess]
    provenance: Provenance

    @model_validator(mode="after")
    def grounded(self):
        if self.state in {ClaimState.SUPPORTS, ClaimState.CONTRADICTS} and not self.evidence_spans:
            raise ValueError("supports/contradicts require evidence spans")
        if self.state == ClaimState.UNVERIFIABLE and not self.access_failures:
            raise ValueError("unverifiable requires access failure provenance")
        if self.state != ClaimState.UNVERIFIABLE and self.access_failures:
            raise ValueError("access failures must remain unverifiable")
        return self


class Artifact(Strict):
    name: Nonempty
    sha256: Digest


class Override(Strict):
    identity: Nonempty
    identity_issuer: Nonempty
    reason: Nonempty
    recorded_at: Nonempty
    prior_decision_sha256: Digest
    rule_ids: Annotated[list[Nonempty], Field(min_length=1)]
    from_outcome: Literal["accept", "reject"]
    to_outcome: Literal["accept", "reject"]
    authorization_receipt_sha256: Digest


class Decision(Strict):
    schema_version: Literal["1.0"] = "1.0"
    outcome: Literal["accept", "reject"]
    artifact: Artifact
    evidence_package: list[Artifact]
    claims: list[Claim]
    classifications: list[Classification]
    extraction_provenance: Provenance
    mapper_provenance: Provenance
    policy_sha256: Digest
    policy_bundle: Annotated[list[Artifact], Field(min_length=1)]
    failed_rule_ids: list[Nonempty]
    overrides: list[Override]

    @model_validator(mode="after")
    def references(self):
        ids = {c.id for c in self.claims}
        if len(ids) != len(self.claims):
            raise ValueError("duplicate claim IDs")
        for result in self.classifications:
            if result.claim_id not in ids:
                raise ValueError("classification references unknown claim")
            claim = next(c for c in self.claims if c.id == result.claim_id)
            if claim.span not in result.claim_spans:
                raise ValueError("classification omits the exact extracted claim span")
        return self


class Subject(Strict):
    name: Nonempty
    digest: Annotated[dict[Literal["sha256"], Digest], Field(min_length=1)]

    @model_validator(mode="after")
    def has_digest(self):
        if "sha256" not in self.digest:
            raise ValueError("subject SHA256 required")
        return self


class Statement(Strict):
    """Unsigned in-toto Statement v1. Serialization must use by_alias=True."""
    type: Literal["https://in-toto.io/Statement/v1"] = Field(
        default="https://in-toto.io/Statement/v1", alias="_type")
    subject: Annotated[list[Subject], Field(min_length=1)]
    predicateType: Literal["urn:scientific-artifact-gate:decision:v1"] = "urn:scientific-artifact-gate:decision:v1"
    predicate: Decision

    @model_validator(mode="after")
    def binds_artifact(self):
        if not any(s.digest["sha256"] == self.predicate.artifact.sha256 for s in self.subject):
            raise ValueError("statement must bind the input artifact")
        return self
