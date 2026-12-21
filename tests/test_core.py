import json
from pathlib import Path
import pytest
import yaml
from pydantic import ValidationError
from artifact_gate.cli import main, load, save
from artifact_gate.contracts import Classification, ClaimState
from artifact_gate.documents import digest, from_jats
from artifact_gate.extraction import admit, baseline, canonical
from artifact_gate.evaluation import measure
from artifact_gate.local_model import request, verify_pin
from artifact_gate.policy_contract import Policy
from artifact_gate.review import correction


@pytest.fixture
def doc(tmp_path):
    p = tmp_path / "paper.xml"
    p.write_text('<article><front><article-meta><abstract><p>We find that growth increased by 25% in treated plants.</p></abstract></article-meta></front><body><sec><title>Results</title><p>The mean was 3.14 kg, compared with 2.7 kg in controls.</p></sec><sec><title>Methods</title><p>Plants were watered at 10 am each day for 3 weeks.</p></sec></body></article>', encoding="utf-8")
    return from_jats(p)


def test_span_mutation_and_replay(doc):
    record = baseline(doc)
    assert len(record["claims"]) == 3
    assert record["invalid_proposals"] == []
    assert record == baseline(doc)
    p = {**record["proposals"][0], "quote": "A" * len(record["proposals"][0]["quote"])}
    claims, errors = admit(doc, [p])
    assert not claims and len(errors) == 1
    assert errors[0]["proposal"] == p


def test_hash_mutation(doc):
    doc["text"] += "x"
    with pytest.raises(ValueError, match="hash"):
        baseline(doc)


def test_duplicate_and_section_spoof(doc):
    p = baseline(doc)["proposals"][-1]
    claims, failures = admit(doc, [{**p, "section": "abstract"}, p])
    assert not failures and len(claims) == 1 and not claims[0]["central"]


@pytest.mark.parametrize("value", [-1, 1.1, float("nan"), None])
def test_invalid_confidence(doc, value):
    p = baseline(doc)["proposals"][0]
    assert len(admit(doc, [{**p, "confidence": value}])[1]) == 1


def test_unicode_offsets():
    text = "The Δ rate was 25% for 🧪 samples in this trial."
    doc = {"text": text, "text_sha256": digest(text.encode()), "raw_sha256": "0"*64,
           "blocks": [{"start": 0, "end": len(text), "section": "results", "kind": "p"}]}
    assert baseline(doc)["claims"][0]["span"]["end"] == len(text)


def test_correction_stale_and_immutable(doc, tmp_path):
    record = baseline(doc)
    patch = {"expected_sha256": digest(canonical(record)), "remove_ids": [record["claims"][-1]["id"]],
             "add": [], "reason": "Procedure, not a scientific assertion"}
    changed = correction(doc, record, patch)
    assert len(changed["claims"]) == 2 and len(record["claims"]) == 3
    assert changed["corrections"][0]["parent_sha256"] == patch["expected_sha256"]
    with pytest.raises(ValueError, match="stale"):
        correction(doc, changed, patch)
    path = tmp_path / "out.json"
    save(path, record); save(path, record)
    with pytest.raises(ValueError, match="exists"):
        save(path, changed)
    assert load(path) == record


def test_cli_shared_core_and_restart(doc, tmp_path, capsys):
    source, result = tmp_path / "doc.json", tmp_path / "extraction.json"
    save(source, doc)
    assert main(["extract", str(source), "--out", str(result)]) == 0
    assert load(result) == baseline(doc)
    assert main(["review", str(result)]) == 0
    assert "growth increased" in capsys.readouterr().out


def test_unknown_metrics_and_stale_annotation(doc):
    record = baseline(doc)
    m = measure({"p": record}, {"p": doc})
    assert m["human_extraction_precision"] is None
    assert m["scientific_FP_rate"] is None
    row = {"paper_id": "p", "claim_id": record["claims"][0]["id"], "extraction_sha256": "0"*64}
    with pytest.raises(ValueError, match="stale"):
        measure({"p": record}, {"p": doc}, [row])


def test_four_states_and_bare_label_rejected(doc):
    assert len(ClaimState) == 4
    with pytest.raises(ValidationError):
        Classification(claim_id="x", state="supports", confidence=1)
    r = baseline(doc)
    base = dict(claim_id="x", claim_class="citation_support", state="unverifiable", confidence=.2,
                claim_spans=[r["claims"][0]["span"]], evidence_spans=[], access_failures=[], provenance=r["provenance"])
    with pytest.raises(ValidationError, match="access failure"):
        Classification(**base)
    base["access_failures"] = [{"source_id": "doi:fixture", "status": "inaccessible", "reason": "offline"}]
    Classification(**base)
    base["state"] = "insufficient"
    with pytest.raises(ValidationError):
        Classification(**base)


def test_policy_schema_example():
    root = Path(__file__).resolve().parents[1]
    policy = yaml.safe_load((root / "policies/author-draft.yaml").read_text())
    Policy.model_validate(policy)
    policy["rules"][0]["when"]["states"] = ["unknown"]
    with pytest.raises(ValidationError):
        Policy.model_validate(policy)


@pytest.mark.parametrize("endpoint", ["https://example.com", "http://localhost:11434", "http://127.0.0.1.evil:11434", "http://user:pw@127.0.0.1:11434", "http://127.0.0.1:11434/path"])
def test_cloud_and_ambiguous_endpoint_denied(endpoint):
    with pytest.raises(ValueError, match="loopback"):
        request(endpoint, "/api/tags")


def test_model_pin_mismatch(monkeypatch):
    monkeypatch.setattr("artifact_gate.local_model.request", lambda *a: {"models": [{"name": "local", "digest": "b", "size": 1}]})
    with pytest.raises(ValueError, match="digest"):
        verify_pin({"endpoint": "http://127.0.0.1:11434", "model": "local", "digest": "a"})


def test_xml_entities_refused(tmp_path):
    p = tmp_path / "evil.xml"
    p.write_text('<!DOCTYPE x [<!ENTITY y SYSTEM "file:///not-readable">]><article>&y;</article>')
    with pytest.raises(Exception):
        from_jats(p)


def test_correction_revalidates_retained_claims(doc):
    record = baseline(doc)
    record["claims"][0]["span"]["quote"] = "X" * len(record["claims"][0]["span"]["quote"])
    patch = {"expected_sha256": digest(canonical(record)), "remove_ids": [], "add": [], "reason": "review"}
    with pytest.raises(ValueError, match="existing claim"):
        correction(doc, record, patch)


def test_correct_command_retry_is_idempotent(doc, tmp_path):
    record = baseline(doc)
    patch = {"expected_sha256": digest(canonical(record)), "remove_ids": [record["claims"][-1]["id"]], "add": [], "reason": "procedure"}
    for name, value in [("doc", doc), ("record", record), ("patch", patch)]:
        save(tmp_path / (name + ".json"), value)
    args = ["correct", str(tmp_path/"doc.json"), str(tmp_path/"record.json"), str(tmp_path/"patch.json"), "--out", str(tmp_path/"out.json")]
    assert main(args) == 0
    original = (tmp_path/"out.json").read_bytes()
    assert main(args) == 0
    assert (tmp_path/"out.json").read_bytes() == original
    patch["reason"] = "different payload"
    (tmp_path/"patch.json").write_bytes(canonical(patch))
    assert main(args) == 2
    assert (tmp_path/"out.json").read_bytes() == original


def test_unknown_centrality_has_independent_denominator(doc):
    record = baseline(doc)
    row = {"paper_id": "p", "claim_id": record["claims"][0]["id"],
           "extraction_sha256": digest(canonical(record)), "reviewer_kind": "agent",
           "reviewer": "test-agent", "reason": "claim clear, centrality uncertain",
           "is_claim": True, "is_central": None}
    metrics = measure({"p": record}, {"p": doc}, [row])
    assert metrics["agent_extraction_precision"] == 1
    assert metrics["agent_central_precision"] is None
    assert metrics["agent_predicted_central_reviewed"] == 0
    row["is_claim"] = None
    assert measure({"p": record}, {"p": doc}, [row])["agent_extraction_precision"] is None


@pytest.mark.parametrize("field,value", [("id", "forged-id"), ("central", False), ("central_reason", "spoofed")])
def test_correction_revalidates_metadata(doc, field, value):
    record = baseline(doc)
    record["claims"][0][field] = value
    patch = {"expected_sha256": digest(canonical(record)), "remove_ids": [], "add": [], "reason": "review"}
    with pytest.raises(ValueError, match="existing claim"):
        correction(doc, record, patch)


def test_local_model_invalid_output_is_not_admitted(doc, monkeypatch):
    from artifact_gate.local_model import extract
    monkeypatch.setattr("artifact_gate.local_model.verify_pin", lambda config: None)
    monkeypatch.setattr("artifact_gate.local_model.request", lambda *args, **kwargs: {
        "done": True, "response": json.dumps({"claims": [
            {"sentence_id": 0, "quote": "fabricated", "confidence": .9},
            {"sentence_id": 99999, "quote": "invalid index", "confidence": .8}]})})
    record = extract(doc, {"endpoint": "http://127.0.0.1:11434", "model": "fixture", "digest": "0"*64})
    assert not record["claims"]
    assert record["proposed_count"] == 2 and len(record["invalid_proposals"]) == 2
    assert len(record["responses"]) == 1
