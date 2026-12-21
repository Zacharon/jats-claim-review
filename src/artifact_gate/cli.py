import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from .documents import from_jats, digest
from .extraction import baseline, canonical
from .review import correction, review_text


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    """Atomic create-only commit; identical retries are idempotent, conflicts fail."""
    path = Path(path)
    content = canonical(value) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() == content:
            return
        raise ValueError("output exists with different content; choose a new revision path")
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(name, path)  # no replacement if another writer won
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError("concurrent output conflict")
    finally:
        os.unlink(name)


def main(argv=None):
    parser = argparse.ArgumentParser(description="M1 claim extraction; never issues manuscript acceptance")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ingest", help="Normalize full-text JATS XML to a hashed text artifact")
    p.add_argument("source"); p.add_argument("--out", required=True)
    p = sub.add_parser("extract", help="Extract span-verified candidates")
    p.add_argument("document"); p.add_argument("--out", required=True)
    p.add_argument("--backend", choices=["baseline", "ollama"], default="baseline")
    p.add_argument("--config", default="config/local-model.json")
    p = sub.add_parser("review", help="Display only extracted spans for correction")
    p.add_argument("extraction")
    p = sub.add_parser("correct", help="Apply a revision-bound correction; preserve the original")
    p.add_argument("document"); p.add_argument("extraction"); p.add_argument("patch")
    p.add_argument("--out", required=True)
    p = sub.add_parser("revision", help="Print the canonical extraction revision hash")
    p.add_argument("extraction")
    args = parser.parse_args(argv)
    try:
        if args.command == "ingest":
            save(args.out, from_jats(Path(args.source)))
        elif args.command == "extract":
            doc = load(args.document)
            if args.backend == "baseline":
                result = baseline(doc)
            else:
                from .local_model import extract
                result = extract(doc, load(args.config))
            save(args.out, result)
        elif args.command == "review":
            print(review_text(load(args.extraction)))
        elif args.command == "revision":
            print(digest(canonical(load(args.extraction))))
        elif args.command == "correct":
            # Reuse only the original commit time. All other bytes are recomputed
            # and save() rejects a changed target, patch, actor or revision.
            previous = load(args.out) if Path(args.out).exists() else None
            recorded_at = previous["corrections"][-1]["recorded_at"] if previous else None
            save(args.out, correction(load(args.document), load(args.extraction), load(args.patch),
                                     recorded_at=recorded_at))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"artifact-gate: {type(exc).__name__}: operation failed; no output replacement", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
