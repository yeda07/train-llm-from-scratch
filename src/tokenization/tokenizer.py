from __future__ import annotations

from pathlib import Path
from typing import Iterable


class SentencePieceTokenizer:
    """Small compatibility wrapper around a versioned SentencePiece model."""

    def __init__(self, model_path: str) -> None:
        try:
            import sentencepiece as spm
        except ImportError as exc:
            raise RuntimeError("Install the project dependencies to use SentencePiece") from exc

        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Tokenizer model not found: {path}")
        self.model_path = str(path)
        self.processor = spm.SentencePieceProcessor(model_file=str(path))

    @property
    def vocab_size(self) -> int:
        return self.processor.vocab_size()

    @property
    def bos_id(self) -> int:
        return self.processor.bos_id()

    @property
    def eos_id(self) -> int:
        return self.processor.eos_id()

    @property
    def pad_id(self) -> int:
        return self.processor.pad_id()

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = list(self.processor.encode(text, out_type=int))
        if add_bos:
            ids.insert(0, self.bos_id)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        return self.encode(text)

    def encode_ordinary_batch(self, texts: Iterable[str]) -> list[list[int]]:
        return [self.encode(text) for text in texts]

    def decode(self, ids: Iterable[int]) -> str:
        valid = [int(token) for token in ids if 0 <= int(token) < self.vocab_size]
        return self.processor.decode(valid)

    def piece_id(self, piece: str) -> int:
        token_id = self.processor.piece_to_id(piece)
        if token_id == self.processor.unk_id() and piece != self.processor.id_to_piece(token_id):
            raise KeyError(f"Tokenizer does not define special piece {piece!r}")
        return token_id
