"""Pure candidate preparation and strict span admission; no scientific judgments."""
import json
import re
from typing import Protocol

from .contracts import Claim, Span
from .documents import digest, verify_document

RULE_VERSION = "sentence-candidates-v1"
TAGGER_VERSION = "abstract-results-we-v1"
RULE_TEXT = "Extract declarative numerical or empirical assertion sentences; exclude questions and references. v1"


class CentralTagger(Protocol):
    version: str

    def tag(self, section: str, text: str) -> tuple[bool, str]: ...


class CrudeCentralTagger:
    version = TAGGER_VERSION

    def tag(self, section, text):
        if "abstract" in section.split(" / "):
            return True, "abstract"
        if re.search(r"\bresults?\b", section):
            return True, "results"
        if re.search(r"\bwe\s+(show|find|demonstrate)\b", text, re.I):
            return True, "author-assertion"
        return False, "peripheral"


def sentences(doc):
    verify_document(doc)
    for block in doc["blocks"]:
        if block["kind"] not in {"p", "caption"}:
            continue
        text = doc["text"][block["start"]:block["end"]]
        # Deliberately crude v1. Decimal periods do not split; abbreviations can.
        for match in re.finditer(r"\S[\s\S]*?(?:[.!?](?=\s+[A-Z])|$)", text):
            quote = match.group().rstrip()
            if len(quote) < 35:
                continue
            start = block["start"] + match.start()
            yield {"start": start, "end": start + len(quote), "quote": quote,
                   "section": block["section"]}


def eligible_classes(text):
    result = []
    if re.search(r"\d", text):
        result.append("numeric_consistency")
    if re.search(r"\[\s*\d|\(.*?\b(?:19|20)\d{2}[a-z]?\b.*?\)", text):
        result.extend(["citation_support", "retracted_source"])
    return result


def baseline_proposals(doc):
    for item in sentences(doc):
        text = item["quote"]
        if text.endswith("?"):
            continue
        if (re.search(r"\b(is|are|was|were|show\w*|found|find\w*|demonstrat\w*|"
                      r"increase\w*|decrease\w*|associat\w*|suggest\w*|observ\w*|"
                      r"report\w*|indicat\w*|achiev\w*|outperform\w*)\b", text, re.I)
                and (re.search(r"\d", text) or re.search(
                    r"\b(show\w*|found|find\w*|demonstrat\w*|associat\w*|observ\w*|suggest\w*)\b", text, re.I))):
            yield {**item, "confidence": 0.5}


def admit(doc, proposals, *, kind="heuristic_uncalibrated", tagger=None):
    verify_document(doc)
    tagger = tagger or CrudeCentralTagger()
    claims, failures, seen = [], [], set()
    for index, proposal in enumerate(proposals):
        try:
            span = Span(document_sha256=doc["text_sha256"], **{
                k: proposal[k] for k in ("start", "end", "quote")})
            if doc["text"][span.start:span.end] != span.quote:
                raise ValueError("quote does not exist at the proposed offsets")
            blocks = [b for b in doc["blocks"] if b["start"] <= span.start and span.end <= b["end"]]
            if len(blocks) != 1:
                raise ValueError("span crosses blocks")
            section = blocks[0]["section"]  # Never trust model-supplied section/centrality.
            central, reason = tagger.tag(section, span.quote)
            claim = Claim(id=digest(f'{doc["text_sha256"]}:{span.start}:{span.end}'.encode())[:24],
                          span=span, section=section, central=central, central_reason=reason,
                          tagger_version=tagger.version, eligible_classes=eligible_classes(span.quote),
                          extraction_confidence=proposal["confidence"], confidence_kind=kind)
            key = (span.start, span.end)
            if key not in seen:
                claims.append(claim.model_dump(mode="json"))
                seen.add(key)
        except (ValueError, KeyError, TypeError) as exc:
            failures.append({"proposal_index": index, "reason": str(exc), "proposal": proposal})
    return claims, failures


def baseline(doc):
    proposals = list(baseline_proposals(doc))
    claims, failures = admit(doc, proposals)
    return {"schema_version": "1.0", "kind": "extraction_only", "document_sha256": doc["text_sha256"],
            "raw_sha256": doc["raw_sha256"], "provenance": {
                "implementation": RULE_VERSION, "model": "none", "model_digest": None,
                "prompt_version": RULE_VERSION, "prompt_sha256": digest(RULE_TEXT.encode()), "parameters": {}},
            "coverage": "all parsed body and abstract paragraphs/captions", "claims": claims,
            "proposed_count": len(proposals), "invalid_proposals": failures, "proposals": proposals}


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
