"""Stream a licensed Spanish Wikipedia base corpus and label marketing documents."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from tqdm import tqdm


DATASET_NAME = "wikimedia/wikipedia"
DATASET_CONFIG = "20231101.es"
LICENSE = "CC BY-SA 3.0 and GFDL; see dataset card and article history"


def normalize_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold())


def compile_terms(terms: list[str]) -> list[re.Pattern[str]]:
    return [re.compile(rf"(?<!\w){re.escape(term.casefold())}(?!\w)") for term in terms]


def relevance(
    title: str,
    text: str,
    strong: list[re.Pattern[str]],
    weak: list[re.Pattern[str]],
) -> int:
    normalized_title = normalize_for_match(title)
    normalized_text = normalize_for_match(text)
    title_hits = sum(len(pattern.findall(normalized_title)) for pattern in strong)
    strong_hits = sum(min(3, len(pattern.findall(normalized_text))) for pattern in strong)
    weak_hits = sum(1 for pattern in weak if pattern.search(normalized_text))
    return title_hits * 6 + strong_hits * 2 + min(3, weak_hits)


def split_for(document_id: str, validation_percent: int) -> str:
    bucket = int(hashlib.sha256(document_id.encode()).hexdigest()[:8], 16) % 100
    return "validation" if bucket < validation_percent else "train"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topics", default="config/marketing_topics.json")
    parser.add_argument("--output-dir", default="data/raw/spanish_base")
    parser.add_argument("--max-documents", type=int, default=100_000)
    parser.add_argument("--min-chars", type=int, default=500)
    parser.add_argument("--validation-percent", type=int, default=2)
    parser.add_argument("--marketing-score", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--shuffle-buffer", type=int, default=10_000)
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit('Install dataset support with: pip install -e ".[train]"') from exc

    topics = json.loads(Path(args.topics).read_text(encoding="utf-8"))
    strong_keywords = compile_terms(topics["strong_keywords"])
    weak_keywords = compile_terms(topics["weak_keywords"])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    retrieved_at = datetime.now(timezone.utc).isoformat()

    writers = {
        split: (output_dir / f"wikipedia_es_{split}.jsonl").open("w", encoding="utf-8")
        for split in ("train", "validation", "marketing_candidates")
    }
    counts = {"train": 0, "validation": 0, "marketing_candidates": 0, "skipped": 0}
    characters = {"train": 0, "validation": 0, "marketing_candidates": 0}
    seen_hashes: set[str] = set()

    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, split="train", streaming=True)
    if args.shuffle_buffer > 1:
        dataset = dataset.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)
    accepted = 0
    try:
        for row in tqdm(dataset, total=args.max_documents, unit="doc"):
            if accepted >= args.max_documents:
                break
            text = (row.get("text") or "").strip()
            if len(text) < args.min_chars:
                counts["skipped"] += 1
                continue
            text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if text_hash in seen_hashes:
                counts["skipped"] += 1
                continue
            seen_hashes.add(text_hash)
            document_id = str(row.get("id") or text_hash)
            score = relevance(row.get("title", ""), text, strong_keywords, weak_keywords)
            split = split_for(document_id, args.validation_percent)
            record = {
                "id": f"eswiki-{document_id}",
                "text": text,
                "title": row.get("title", ""),
                "source": "Wikipedia en español via wikimedia/wikipedia",
                "source_url": row.get("url", ""),
                "license": LICENSE,
                "retrieved_at": retrieved_at,
                "domain": "marketing_digital" if score >= args.marketing_score else "spanish_general",
                "marketing_score": score,
                "sha256": text_hash,
            }
            writers[split].write(json.dumps(record, ensure_ascii=False) + "\n")
            counts[split] += 1
            characters[split] += len(text)
            if score >= args.marketing_score:
                writers["marketing_candidates"].write(json.dumps(record, ensure_ascii=False) + "\n")
                counts["marketing_candidates"] += 1
                characters["marketing_candidates"] += len(text)
            accepted += 1
    finally:
        for writer in writers.values():
            writer.close()

    manifest = {
        "dataset": DATASET_NAME,
        "config": DATASET_CONFIG,
        "license": LICENSE,
        "retrieved_at": retrieved_at,
        "max_documents": args.max_documents,
        "validation_percent": args.validation_percent,
        "marketing_score_threshold": args.marketing_score,
        "seed": args.seed,
        "shuffle_buffer": args.shuffle_buffer,
        "counts": counts,
        "characters": characters,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"counts": counts, "characters": characters}, indent=2))


if __name__ == "__main__":
    main()
