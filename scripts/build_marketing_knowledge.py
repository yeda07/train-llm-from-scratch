"""Build the compact local knowledge file used by the marketing assistant."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.retrieval.marketing import build_knowledge_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        action="append",
        default=None,
        help="Source JSONL; repeat for multiple files.",
    )
    parser.add_argument("--output", default="data/knowledge/marketing_chunks.jsonl")
    parser.add_argument("--max-words", type=int, default=140)
    parser.add_argument("--overlap-words", type=int, default=24)
    args = parser.parse_args()
    inputs = args.input or ["data/raw/marketing/wikipedia_marketing_train.jsonl"]
    missing = [path for path in inputs if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(f"Missing input files: {', '.join(missing)}")
    count = build_knowledge_file(
        inputs,
        args.output,
        max_words=args.max_words,
        overlap_words=args.overlap_words,
    )
    print(f"Built {count:,} marketing chunks -> {args.output}")


if __name__ == "__main__":
    main()
