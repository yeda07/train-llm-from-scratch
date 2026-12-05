"""Stream local text/JSONL corpora into flat-token HDF5 shards."""

from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
from pathlib import Path

import h5py
import numpy as np
import zstandard as zstd
from tqdm import tqdm

from src.tokenization import SentencePieceTokenizer


def iter_lines(path: Path):
    if path.suffix == ".zst":
        with path.open("rb") as raw:
            reader = zstd.ZstdDecompressor().stream_reader(raw)
            yield from io.TextIOWrapper(reader, encoding="utf-8")
    else:
        with path.open(encoding="utf-8") as source:
            yield from source


def iter_documents(paths: list[Path]):
    for path in paths:
        is_jsonl = path.name.endswith(".jsonl") or path.name.endswith(".jsonl.zst")
        for line in iter_lines(path):
            if is_jsonl:
                try:
                    text = json.loads(line).get("text")
                except json.JSONDecodeError:
                    continue
            else:
                text = line.strip()
            if text:
                yield text


def resolve_inputs(values: list[str]) -> list[Path]:
    paths: list[Path] = []
    for value in values:
        matches = [Path(match) for match in glob.glob(value)]
        if matches:
            paths.extend(path for path in matches if path.is_file() and not path.name.endswith(".part"))
        else:
            path = Path(value)
            if path.is_file():
                paths.append(path)
            else:
                raise FileNotFoundError(f"No input files matched: {value}")
    unique = sorted(set(paths))
    if not unique:
        raise SystemExit("No input files found")
    return unique


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--tokenizer", default="artifacts/tokenizer/tokenizer.model")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--write-chunk", type=int, default=1_000_000)
    args = parser.parse_args()

    paths = resolve_inputs(args.input)
    tokenizer = SentencePieceTokenizer(args.tokenizer)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.uint16 if tokenizer.vocab_size <= 65_535 else np.int32
    model_hash = hashlib.sha256(Path(args.tokenizer).read_bytes()).hexdigest()

    total = 0
    buffer: list[int] = []
    with h5py.File(output, "w") as target:
        tokens = target.create_dataset("tokens", (0,), maxshape=(None,), dtype=dtype, chunks=True)
        target.attrs["tokenizer_sha256"] = model_hash
        target.attrs["vocab_size"] = tokenizer.vocab_size
        target.attrs["eos_id"] = tokenizer.eos_id

        def flush() -> None:
            nonlocal total, buffer
            if not buffer:
                return
            if args.max_tokens:
                buffer = buffer[: max(0, args.max_tokens - total)]
            array = np.asarray(buffer, dtype=dtype)
            tokens.resize(total + array.size, axis=0)
            tokens[total:total + array.size] = array
            total += array.size
            buffer = []

        for document in tqdm(iter_documents(paths), unit="doc"):
            buffer.extend(tokenizer.encode(document, add_eos=True))
            if len(buffer) >= args.write_chunk:
                flush()
            if args.max_tokens and total >= args.max_tokens:
                break
        flush()
    print(f"Wrote {total:,} tokens ({np.dtype(dtype).name}) -> {output}")


if __name__ == "__main__":
    main()
