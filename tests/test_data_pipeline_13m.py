"""End-to-end smoke test for tokenizer training and HDF5 corpus encoding."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import h5py
import numpy as np
import torch

from data_loader.data_loader import get_batch_iterator


def test_data_pipeline() -> None:
    repo = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        corpus = root / "corpus.jsonl"
        with corpus.open("w", encoding="utf-8") as target:
            for index in range(120):
                target.write(json.dumps({"text": f"Documento número {index}: ¿cómo está Bogotá?"}) + "\n")

        tokenizer_dir = root / "tokenizer"
        subprocess.run(
            [sys.executable, "scripts/train_tokenizer.py", "--input", str(corpus),
             "--output-dir", str(tokenizer_dir), "--vocab-size", "320",
             "--max-sentences", "120"],
            cwd=repo, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        model_path = tokenizer_dir / "tokenizer.model"
        output = root / "tokens.h5"
        subprocess.run(
            [sys.executable, "scripts/tokenize_corpus.py", "--input", str(corpus),
             "--tokenizer", str(model_path), "--output", str(output)],
            cwd=repo, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        with h5py.File(output, "r") as source:
            assert source["tokens"].shape[0] > 120
            assert source["tokens"].dtype.itemsize == 2
            assert int(source.attrs["vocab_size"]) <= 320
            assert source.attrs["tokenizer_sha256"] == hashlib.sha256(model_path.read_bytes()).hexdigest()

        iterator = get_batch_iterator(str(output), batch_size=2, context_length=8)
        xb, yb = next(iterator)
        iterator.close()
        assert xb.dtype == torch.long
        assert yb.dtype == torch.long
        assert torch.equal(xb[:, 1:], yb[:, :-1])

        np.random.seed(123)
        continuous = get_batch_iterator(str(output), batch_size=2, context_length=8)
        for _ in range(5):
            next(continuous)
        expected_x, expected_y = next(continuous)

        np.random.seed(123)
        resumed = get_batch_iterator(str(output), batch_size=2, context_length=8, start_batch=5)
        actual_x, actual_y = next(resumed)
        assert torch.equal(actual_x, expected_x)
        assert torch.equal(actual_y, expected_y)
        continuous.close()
        resumed.close()


if __name__ == "__main__":
    test_data_pipeline()
    print("13M DATA PIPELINE TEST PASSED")
