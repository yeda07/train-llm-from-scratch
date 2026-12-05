"""Validate completed files and aggregate metadata for a sharded raw corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", required=True)
    args = parser.parse_args()

    corpus_dir = Path(args.corpus_dir)
    manifest_path = corpus_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    partials = sorted(corpus_dir.glob("*.part"))
    if partials:
        raise SystemExit(f"Found incomplete shard files: {[path.name for path in partials]}")

    counts = {"train": 0, "validation": 0, "marketing_candidates": 0}
    tokens = {"train": 0, "validation": 0}
    characters = {"train": 0, "validation": 0}
    hashes: set[str] = set()
    duplicate_hashes = 0

    for expected_index, shard in enumerate(manifest["shards"]):
        if shard["index"] != expected_index:
            raise SystemExit(f"Unexpected shard index {shard['index']}; expected {expected_index}")
        for split in ("train", "validation", "marketing"):
            path = corpus_dir / shard["files"][split]
            if not path.is_file():
                raise SystemExit(f"Missing shard file: {path}")
            actual_hash = file_sha256(path)
            if actual_hash != shard["file_sha256"][split]:
                raise SystemExit(f"File hash mismatch: {path}")

            file_count = 0
            file_tokens = 0
            file_characters = 0
            with path.open(encoding="utf-8") as source:
                for line_number, line in enumerate(source, start=1):
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise SystemExit(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
                    file_count += 1
                    if split != "marketing":
                        file_tokens += int(record["token_count"])
                        file_characters += len(record["text"])
                        if record["sha256"] in hashes:
                            duplicate_hashes += 1
                        hashes.add(record["sha256"])

            if file_count != shard["counts"][split]:
                raise SystemExit(f"Record count mismatch: {path}")
            if split == "marketing":
                counts["marketing_candidates"] += file_count
            else:
                if file_tokens != shard["tokens"][split]:
                    raise SystemExit(f"Token count mismatch: {path}")
                if file_characters != shard["characters"][split]:
                    raise SystemExit(f"Character count mismatch: {path}")
                counts[split] += file_count
                tokens[split] += file_tokens
                characters[split] += file_characters

    if duplicate_hashes:
        raise SystemExit(f"Found {duplicate_hashes} duplicate documents")
    for split in ("train", "validation", "marketing_candidates"):
        if counts[split] != manifest["counts"][split]:
            raise SystemExit(f"Manifest document count mismatch for {split}")
    for split in ("train", "validation"):
        if tokens[split] != manifest["tokens"][split]:
            raise SystemExit(f"Manifest token count mismatch for {split}")
        if characters[split] != manifest["characters"][split]:
            raise SystemExit(f"Manifest character count mismatch for {split}")
    if sum(tokens.values()) != manifest["tokens"]["total"]:
        raise SystemExit("Manifest total token count mismatch")

    print(
        f"VALID | status={manifest['status']} | shards={len(manifest['shards'])} | "
        f"documents={counts['train'] + counts['validation']:,} | "
        f"tokens={manifest['tokens']['total']:,} | duplicates=0"
    )


if __name__ == "__main__":
    main()
