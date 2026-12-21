"""Immutable review revisions. Local OS identity is attribution, not human authentication."""
import getpass
from datetime import datetime, timezone
from .documents import digest, verify_document
from .extraction import admit, canonical


def correction(doc, extraction, patch, *, recorded_at=None):
    verify_document(doc)
    parent = digest(canonical(extraction))
    if patch["expected_sha256"] != parent:
        raise ValueError("stale extraction revision")
    if extraction["document_sha256"] != doc["text_sha256"]:
        raise ValueError("review document mismatch")
    if extraction["raw_sha256"] != doc["raw_sha256"]:
        raise ValueError("review raw artifact mismatch")
    # A revision hash binds bytes, not their validity. Revalidate retained claims too.
    for claim in extraction["claims"]:
        checked, failures = admit(doc, [{**claim["span"], "confidence": claim["extraction_confidence"]}],
                                  kind=claim["confidence_kind"])
        if failures or checked != [claim]:
            raise ValueError("existing claim failed validation")
    if len({c["id"] for c in extraction["claims"]}) != len(extraction["claims"]):
        raise ValueError("duplicate existing claim")
    if not patch.get("reason", "").strip():
        raise ValueError("correction reason required")
    if set(patch) != {"expected_sha256", "reason", "remove_ids", "add"}:
        raise ValueError("unknown correction fields")
    ids = {c["id"] for c in extraction["claims"]}
    if not set(patch["remove_ids"]) <= ids:
        raise ValueError("unknown claim to remove")
    claims, failures = admit(doc, patch["add"], kind="manual_uncalibrated")
    if failures:
        raise ValueError("correction contains invalid spans")
    retained = [c for c in extraction["claims"] if c["id"] not in patch["remove_ids"]]
    if {c["id"] for c in retained} & {c["id"] for c in claims}:
        raise ValueError("duplicate correction")
    return {**extraction, "claims": retained + claims,
            "corrections": extraction.get("corrections", []) + [{
                "parent_sha256": parent, "patch_sha256": digest(canonical(patch)),
                "actor": getpass.getuser(), "identity_kind": "local_os_user_not_human_verified",
                "recorded_at": recorded_at or datetime.now(timezone.utc).isoformat(), "patch": patch}]}


def review_text(extraction):
    lines = ["Extraction review — no scientific decision", ""]
    for claim in extraction["claims"]:
        s = claim["span"]
        lines += [f'{claim["id"]} | {claim["section"]} | central={claim["central"]}',
                  f'[{s["start"]}:{s["end"]}] {s["quote"]}', ""]
    return "\n".join(lines)
