"""Build a resumable, sharded Spanish Wikipedia corpus with exact token counts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import TextIO

from tqdm import tqdm

from src.tokenization import SentencePieceTokenizer


DATASET_NAME = "wikimedia/wikipedia"
DATASET_CONFIG = "20231101.es"
LICENSE = "CC BY-SA 3.0 and GFDL; see dataset card and article history"
STATE_VERSION = 1


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def compile_terms(terms: list[str]) -> list[re.Pattern[str]]:
    return [re.compile(rf"(?<!\w){re.escape(term.casefold())}(?!\w)") for term in terms]


def relevance(
    title: str,
    text: str,
    strong: list[re.Pattern[str]],
    weak: list[re.Pattern[str]],
) -> int:
    normalized_title = " ".join(title.casefold().split())
    normalized_text = " ".join(text.casefold().split())
    title_hits = sum(len(pattern.findall(normalized_title)) for pattern in strong)
    strong_hits = sum(min(3, len(pattern.findall(normalized_text))) for pattern in strong)
    weak_hits = sum(1 for pattern in weak if pattern.search(normalized_text))
    return title_hits * 6 + strong_hits * 2 + min(3, weak_hits)


def split_for(document_id: str, validation_percent: int) -> str:
    bucket = int(hashlib.sha256(document_id.encode()).hexdigest()[:8], 16) % 100
    return "validation" if bucket < validation_percent else "train"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_seen_hashes(output_dir: Path) -> set[str]:
    hashes: set[str] = set()
    for pattern in ("train-*.jsonl", "validation-*.jsonl"):
        for path in sorted(output_dir.glob(pattern)):
            with path.open(encoding="utf-8") as source:
                for line in source:
                    try:
                        hashes.add(json.loads(line)["sha256"])
                    except (json.JSONDecodeError, KeyError):
                        raise RuntimeError(f"Invalid completed shard: {path}") from None
    return hashes


def initial_state(settings: dict) -> dict:
    return {
        "version": STATE_VERSION,
        "status": "collecting",
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "settings": settings,
        "rows_seen": 0,
        "next_shard": 0,
        "counts": {"train": 0, "validation": 0, "marketing_candidates": 0, "skipped": 0},
        "tokens": {"train": 0, "validation": 0, "total": 0},
        "characters": {"train": 0, "validation": 0},
        "shards": [],
    }


def validate_state(state: dict, settings: dict) -> None:
    if state.get("version") != STATE_VERSION:
        raise ValueError(f"Unsupported state version: {state.get('version')}")
    previous = state.get("settings", {})
    mismatches = {
        key: (previous.get(key), value)
        for key, value in settings.items()
        if previous.get(key) != value
    }
    if mismatches:
        details = ", ".join(f"{key}: {old!r} != {new!r}" for key, (old, new) in mismatches.items())
        raise ValueError(f"Resume settings do not match the existing corpus: {details}")


class ShardWriters:
    def __init__(self, output_dir: Path, index: int) -> None:
        self.output_dir = output_dir
        self.index = index
        self.paths = {
            split: output_dir / f"{split}-{index:05d}.jsonl"
            for split in ("train", "validation", "marketing")
        }
        self.parts = {split: path.with_suffix(".jsonl.part") for split, path in self.paths.items()}
        self.files: dict[str, TextIO] = {
            split: path.open("w", encoding="utf-8") for split, path in self.parts.items()
        }
        self.counts = {"train": 0, "validation": 0, "marketing": 0}
        self.tokens = {"train": 0, "validation": 0}
        self.characters = {"train": 0, "validation": 0}

    def write(self, split: str, record: dict) -> None:
        self.files[split].write(json.dumps(record, ensure_ascii=False) + "\n")
        self.counts[split] += 1
        if split != "marketing":
            self.tokens[split] += record["token_count"]
            self.characters[split] += len(record["text"])

    def close(self) -> None:
        for target in self.files.values():
            target.close()

    def discard(self) -> None:
        self.close()
        for part in self.parts.values():
            part.unlink(missing_ok=True)

    def commit(self) -> dict:
        self.close()
        for split, part in self.parts.items():
            os.replace(part, self.paths[split])
        return {
            "index": self.index,
            "files": {split: path.name for split, path in self.paths.items()},
            "file_sha256": {split: file_sha256(path) for split, path in self.paths.items()},
            "counts": self.counts,
            "tokens": self.tokens,
            "characters": self.characters,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topics", default="config/marketing_topics.json")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer/tokenizer.model")
    parser.add_argument("--output-dir", default="data/raw/spanish_base_production")
    parser.add_argument("--target-tokens", type=int, default=260_000_000)
    parser.add_argument("--shard-documents", type=int, default=10_000)
    parser.add_argument("--max-new-documents", type=int)
    parser.add_argument("--min-chars", type=int, default=500)
    parser.add_argument("--validation-percent", type=int, default=5)
    parser.add_argument("--marketing-score", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--shuffle-buffer", type=int, default=10_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.target_tokens <= 0 or args.shard_documents <= 0:
        raise SystemExit("--target-tokens and --shard-documents must be positive")
    if not 0 <= args.validation_percent < 100:
        raise SystemExit("--validation-percent must be between 0 and 99")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit('Install dataset support with: pip install -e ".[train]"') from exc

    tokenizer_path = Path(args.tokenizer)
    tokenizer = SentencePieceTokenizer(str(tokenizer_path))
    tokenizer_hash = file_sha256(tokenizer_path)
    topics = json.loads(Path(args.topics).read_text(encoding="utf-8"))
    strong_keywords = compile_terms(topics["strong_keywords"])
    weak_keywords = compile_terms(topics["weak_keywords"])

    settings = {
        "dataset": DATASET_NAME,
        "dataset_config": DATASET_CONFIG,
        "license": LICENSE,
        "tokenizer": str(tokenizer_path),
        "tokenizer_sha256": tokenizer_hash,
        "vocab_size": tokenizer.vocab_size,
        "target_tokens": args.target_tokens,
        "shard_documents": args.shard_documents,
        "min_chars": args.min_chars,
        "validation_percent": args.validation_percent,
        "marketing_score": args.marketing_score,
        "seed": args.seed,
        "shuffle_buffer": args.shuffle_buffer,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "manifest.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        validate_state(state, settings)
    else:
        state = initial_state(settings)
        atomic_write_json(state_path, state)

    if state["tokens"]["total"] >= args.target_tokens:
        print(f"Corpus already complete: {state['tokens']['total']:,} tokens")
        return

    seen_hashes = load_seen_hashes(output_dir)
    if len(seen_hashes) != state["counts"]["train"] + state["counts"]["validation"]:
        raise RuntimeError("Manifest counts do not match completed shard contents")

    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, split="train", streaming=True)
    if args.shuffle_buffer > 1:
        dataset = dataset.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)
    if state["rows_seen"]:
        dataset = dataset.skip(state["rows_seen"])

    new_documents = 0
    current_documents = 0
    writer = ShardWriters(output_dir, state["next_shard"])
    progress = tqdm(
        total=args.target_tokens,
        initial=state["tokens"]["total"],
        unit="tok",
        unit_scale=True,
        desc="Collecting",
    )

    def commit_shard() -> None:
        nonlocal writer, current_documents
        if current_documents == 0:
            writer.discard()
            return
        shard = writer.commit()
        shard["rows_seen_end"] = state["rows_seen"]
        state["shards"].append(shard)
        state["next_shard"] += 1
        for split in ("train", "validation"):
            state["counts"][split] += shard["counts"][split]
            state["tokens"][split] += shard["tokens"][split]
            state["characters"][split] += shard["characters"][split]
        state["counts"]["marketing_candidates"] += shard["counts"]["marketing"]
        state["tokens"]["total"] = state["tokens"]["train"] + state["tokens"]["validation"]
        state["updated_at"] = utc_now()
        state["status"] = "complete" if state["tokens"]["total"] >= args.target_tokens else "collecting"
        atomic_write_json(state_path, state)
        current_documents = 0
        writer = ShardWriters(output_dir, state["next_shard"])

    try:
        for row in dataset:
            state["rows_seen"] += 1
            text = (row.get("text") or "").strip()
            if len(text) < args.min_chars:
                state["counts"]["skipped"] += 1
                continue
            text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if text_hash in seen_hashes:
                state["counts"]["skipped"] += 1
                continue
            seen_hashes.add(text_hash)

            document_id = str(row.get("id") or text_hash)
            score = relevance(row.get("title", ""), text, strong_keywords, weak_keywords)
            split = split_for(document_id, args.validation_percent)
            token_count = len(tokenizer.encode(text, add_eos=True))
            record = {
                "id": f"eswiki-{document_id}",
                "text": text,
                "title": row.get("title", ""),
                "source": "Wikipedia en español via wikimedia/wikipedia",
                "source_url": row.get("url", ""),
                "license": LICENSE,
                "retrieved_at": utc_now(),
                "domain": "marketing_digital" if score >= args.marketing_score else "spanish_general",
                "marketing_score": score,
                "token_count": token_count,
                "sha256": text_hash,
            }
            writer.write(split, record)
            if score >= args.marketing_score:
                writer.write("marketing", record)
            new_documents += 1
            current_documents += 1
            progress.update(token_count)

            projected_tokens = state["tokens"]["total"] + writer.tokens["train"] + writer.tokens["validation"]
            reached_target = projected_tokens >= args.target_tokens
            reached_run_limit = bool(
                args.max_new_documents and new_documents >= args.max_new_documents
            )
            if current_documents >= args.shard_documents or reached_target or reached_run_limit:
                commit_shard()
            if reached_target or reached_run_limit:
                break
    except BaseException:
        writer.discard()
        raise
    else:
        commit_shard()
    finally:
        progress.close()

    print(
        f"Status: {state['status']} | total={state['tokens']['total']:,} tokens | "
        f"train={state['counts']['train']:,} docs | validation={state['counts']['validation']:,} docs | "
        f"rows_seen={state['rows_seen']:,}"
    )
    if state["status"] != "complete":
        print("Run the same command again to resume from the last committed shard.")


if __name__ == "__main__":
    main()
