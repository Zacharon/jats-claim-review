"""M1 extraction metrics only, not manuscript false-positive/negative evaluation."""
from .documents import digest
from .extraction import canonical, admit


def measure(records, documents, annotations=None):
    proposals = invalid = admitted = verification_failures = 0
    index = {}
    for paper_id, record in records.items():
        doc = documents[paper_id]
        if record["document_sha256"] != doc["text_sha256"]:
            raise ValueError("evaluation document mismatch")
        if record.get("corrections"):
            raise ValueError("evaluate original extraction; corrections are separate")
        kind = "model_uncalibrated" if record["provenance"]["model"] != "none" else "heuristic_uncalibrated"
        checked, failures = admit(doc, record["proposals"], kind=kind)
        if record["proposed_count"] != len(record["proposals"]):
            raise ValueError("proposal denominator mismatch")
        if checked != record["claims"] or failures != record["invalid_proposals"]:
            raise ValueError("extraction receipt differs from replay")
        proposals += record["proposed_count"]
        invalid += len(record["invalid_proposals"])
        admitted += len(record["claims"])
        for claim in record["claims"]:
            s = claim["span"]
            verification_failures += doc["text"][s["start"]:s["end"]] != s["quote"]
            index[(paper_id, claim["id"])] = (claim, digest(canonical(record)))
    metrics = {"papers": len(records), "proposed_spans": proposals,
               "invalid_proposed_spans": invalid, "admitted_claims": admitted,
               "proposal_span_failure_rate": invalid / proposals if proposals else None,
               "admitted_span_failures": verification_failures,
               "admitted_span_failure_rate": verification_failures / admitted if admitted else None,
               "human_extraction_precision": None, "human_central_precision": None,
               "agent_extraction_precision": None, "agent_central_precision": None,
               "human_reviewed": 0, "agent_reviewed": 0,
               "scientific_FN_rate": None, "scientific_FP_rate": None,
               "extraction_recall": None}
    seen = set()
    counts = {kind: [0, 0, 0, 0] for kind in ["human", "agent"]}
    for row in annotations or []:
        key = (row["paper_id"], row["claim_id"])
        if key in seen:
            raise ValueError("duplicate annotation")
        seen.add(key)
        claim, rev = index[key]
        if row["extraction_sha256"] != rev:
            raise ValueError("stale annotation")
        kind = row["reviewer_kind"]
        if kind not in counts or not row["reviewer"].strip() or not row["reason"].strip():
            raise ValueError("review provenance required")
        if any(value is not None and type(value) is not bool for value in (row["is_claim"], row["is_central"])):
            raise ValueError("annotation labels must be boolean or unknown/null")
        count = counts[kind]
        if row["is_claim"] is not None:
            count[0] += 1
            count[1] += row["is_claim"]
        # An unknown centrality must not erase a known extraction label.
        if claim["central"] and (row["is_claim"] is False or
                                 (row["is_claim"] is True and row["is_central"] is not None)):
            count[2] += 1
            count[3] += bool(row["is_claim"] and row["is_central"])
    for kind, (n, correct, central_n, central_correct) in counts.items():
        metrics[kind + "_reviewed"] = n
        metrics[kind + "_correct"] = correct
        metrics[kind + "_predicted_central_reviewed"] = central_n
        metrics[kind + "_correct_central"] = central_correct
        metrics[kind + "_extraction_precision"] = correct / n if n else None
        metrics[kind + "_central_precision"] = central_correct / central_n if central_n else None
    return metrics
