"""Train the versioned 16K SentencePiece tokenizer used by the 13M model."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import tempfile
import unicodedata
from pathlib import Path

import zstandard as zstd


SPECIAL_TOKENS = ["<|system|>", "<|user|>", "<|assistant|>"]


def _files(inputs: list[str]) -> list[Path]:
    found: list[Path] = []
    for value in inputs:
        path = Path(value)
        if path.is_dir():
            found.extend(p for p in path.rglob("*") if p.suffix in {".txt", ".jsonl", ".zst"})
        elif path.is_file():
            found.append(path)
        else:
            raise FileNotFoundError(value)
    return sorted(set(found))


def _lines(path: Path):
    if path.suffix == ".zst":
        with path.open("rb") as raw:
            reader = zstd.ZstdDecompressor().stream_reader(raw)
            yield from io.TextIOWrapper(reader, encoding="utf-8")
    else:
        with path.open(encoding="utf-8") as source:
            yield from source


def _documents(path: Path):
    is_jsonl = path.name.endswith(".jsonl") or path.name.endswith(".jsonl.zst")
    for line in _lines(path):
        if is_jsonl:
            try:
                text = json.loads(line).get("text", "")
            except json.JSONDecodeError:
                continue
        else:
            text = line
        text = unicodedata.normalize("NFKC", text)
        text = " ".join(text.replace("\x00", " ").split())
        if text:
            yield text


def _chunks(text: str, max_chars: int):
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            word_boundary = text.rfind(" ", start, end)
            if word_boundary > start:
                end = word_boundary
        yield text[start:end].strip()
        start = end
        while start < len(text) and text[start].isspace():
            start += 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True, help="text/JSONL/Zstandard files or directories")
    parser.add_argument("--output-dir", default="artifacts/tokenizer")
    parser.add_argument("--vocab-size", type=int, default=16_000)
    parser.add_argument("--model-type", choices=("bpe", "unigram"), default="bpe")
    parser.add_argument("--max-sentences", type=int, default=2_000_000)
    parser.add_argument("--max-sentence-chars", type=int, default=4_000)
    args = parser.parse_args()

    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise SystemExit("sentencepiece is required; run: pip install -e .") from exc

    sources = _files(args.input)
    if not sources:
        raise SystemExit("No supported input files found")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_source = max(1, args.max_sentences // len(sources))
    count = 0
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as sample:
        sample_path = sample.name
        for source in sources:
            source_count = 0
            for document in _documents(source):
                for chunk in _chunks(document, args.max_sentence_chars):
                    if source_count >= per_source:
                        break
                    if chunk:
                        sample.write(chunk + "\n")
                        count += 1
                        source_count += 1
                if source_count >= per_source:
                    break

    if count < 100:
        os.unlink(sample_path)
        raise SystemExit(f"Only {count} usable lines found; provide at least 100")

    prefix = out_dir / "tokenizer"
    try:
        spm.SentencePieceTrainer.train(
            input=sample_path,
            model_prefix=str(prefix),
            vocab_size=args.vocab_size,
            model_type=args.model_type,
            character_coverage=1.0,
            byte_fallback=True,
            hard_vocab_limit=False,
            normalization_rule_name="nmt_nfkc",
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            pad_piece="<pad>",
            unk_piece="<unk>",
            bos_piece="<bos>",
            eos_piece="<eos>",
            user_defined_symbols=SPECIAL_TOKENS,
            split_digits=True,
            shuffle_input_sentence=True,
            input_sentence_size=count,
            max_sentence_length=max(8_192, args.max_sentence_chars * 2),
        )
    finally:
        os.unlink(sample_path)

    model_path = prefix.with_suffix(".model")
    metadata = {
        "format": "sentencepiece",
        "model_type": args.model_type,
        "requested_vocab_size": args.vocab_size,
        "training_sentences": count,
        "max_sentence_chars": args.max_sentence_chars,
        "sources": [str(path) for path in sources],
        "special_tokens": SPECIAL_TOKENS,
        "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }
    (out_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Trained tokenizer from {count:,} lines -> {model_path}")


if __name__ == "__main__":
    main()
