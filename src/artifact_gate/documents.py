"""Canonical text is an explicit derived artifact, never confused with raw XML bytes."""
import hashlib
import re
from pathlib import Path

from defusedxml import ElementTree as ET

PARSER_VERSION = "jats-blocks-v1"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def from_jats(path: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) > 20_000_000:
        raise ValueError("document exceeds 20 MB")
    root = ET.fromstring(raw)
    blocks, parts = [], []
    cursor = 0

    def visit(element, section):
        nonlocal cursor
        if element.tag in {"ref-list", "ack", "permissions"}:
            return
        if element.tag == "abstract":
            section = "abstract"
        elif element.tag == "sec":
            title = element.find("title")
            if title is not None:
                section = section + " / " + "".join(title.itertext()).strip().lower()
        if element.tag in {"p", "title", "table", "caption"}:
            text = re.sub(r"\s+", " ", "".join(element.itertext())).strip()
            if text:
                parts.append(text)
                blocks.append({"start": cursor, "end": cursor + len(text), "section": section,
                               "kind": element.tag})
                cursor += len(text) + 2
            return
        for child in element:
            visit(child, section)

    for abstract in root.findall("./front/article-meta/abstract"):
        visit(abstract, "abstract")
    body = root.find("body")
    if body is None:
        raise ValueError("no full-text body; abstract-only inputs are not full papers")
    visit(body, "body")
    text = "\n\n".join(parts)
    if not text:
        raise ValueError("empty document")
    return {"schema_version": "1.0", "raw_sha256": digest(raw),
            "text_sha256": digest(text.encode()), "parser_version": PARSER_VERSION,
            "text": text, "blocks": blocks}


def verify_document(doc: dict):
    if digest(doc["text"].encode()) != doc["text_sha256"]:
        raise ValueError("document hash mismatch")
    end = 0
    for block in doc["blocks"]:
        if not end <= block["start"] < block["end"] <= len(doc["text"]):
            raise ValueError("invalid block bounds")
        end = block["end"]
