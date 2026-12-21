# JATS Claim Review

Find candidate claims in a JATS XML paper, check each quote against the normalized text, and save corrections as a new revision. The included fictional plant study shows a common false positive. Watering a plant at 10 am is a procedure even though it contains a number.

## Try it

Use Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). After dependency installation the default extractor works offline.

```sh
uv sync --locked
uv run artifact-gate ingest examples/plants.xml --out runs/paper.json
uv run artifact-gate extract runs/paper.json --out runs/extraction.json
uv run artifact-gate review runs/extraction.json
uv run pytest -q
```

Look for three candidates. The default extractor is deterministic. It cannot tell whether a claim is true or a paper is ready for publication. No human accuracy estimate is available.

## Review a correction

Run `uv run artifact-gate revision runs/extraction.json`. Copy the revision hash and the watering claim's ID into a file named `runs/patch.json`.

```json
{
  "expected_sha256": "<revision hash>",
  "reason": "Watering describes the procedure.",
  "remove_ids": ["<claim ID>"],
  "add": []
}
```

```sh
uv run artifact-gate correct runs/paper.json runs/extraction.json runs/patch.json --out runs/reviewed.json
uv run artifact-gate review runs/reviewed.json
```

Keep run files private. They can include paper text, the local account name, correction notes and timestamps. Use a new output name for each change. Offsets count Unicode code points in normalized text. Inline whitespace is collapsed. The reader does not parse PDFs or interpret table values.

This is the extraction component of Scientific Artifact Gate. The example uses the core test fixture. The optional local model backend needs a separately installed model matching the pinned configuration. Policy schemas are drafts. This snapshot omits the research corpus, study workflows, labels and evaluation records.

[MIT license](LICENSE)
