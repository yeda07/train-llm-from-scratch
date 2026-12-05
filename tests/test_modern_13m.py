"""CPU checks for the modern 13M architecture and custom tokenizer path."""

from pathlib import Path
import tempfile

import sentencepiece as spm
import torch

from config.loader import load_config
from config.post_training_config import PretrainConfig
from src.post_training import chat_template as chat
from src.post_training.utils import build_model_from_config
from src.tokenization import SentencePieceTokenizer


def test_13m_model() -> None:
    cfg = load_config(PretrainConfig, "configs/13m/pretrain.json")
    model = build_model_from_config(cfg)
    assert model.num_parameters() == 12_989_760
    assert model.token_embed.weight.data_ptr() == model.lm_head.weight.data_ptr()

    ids = torch.randint(0, cfg.vocab_size, (1, 16))
    logits, loss = model(ids, ids)
    assert logits.shape == (1, 16, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert model.token_embed.weight.grad is not None


def test_sentencepiece_chat_path() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        corpus = root / "corpus.txt"
        corpus.write_text(
            "\n".join(["El pingüino viajó a Bogotá y preguntó: ¿cómo estás?"] * 120),
            encoding="utf-8",
        )
        prefix = root / "tokenizer"
        spm.SentencePieceTrainer.train(
            input=str(corpus), model_prefix=str(prefix), vocab_size=320,
            model_type="bpe", character_coverage=1.0, byte_fallback=True,
            hard_vocab_limit=False, pad_id=0, unk_id=1, bos_id=2, eos_id=3,
            user_defined_symbols=["<|system|>", "<|user|>", "<|assistant|>"],
        )
        tokenizer = SentencePieceTokenizer(str(prefix) + ".model")
        assert tokenizer.eos_id == 3
        assert tokenizer.decode(tokenizer.encode("¿Cómo estás?")) == "¿Cómo estás?"

        chat.configure_tokenizer(str(prefix) + ".model")
        ids, mask = chat.encode_chat([
            {"role": "user", "content": "Hola"},
            {"role": "assistant", "content": "¡Hola!"},
        ])
        assert ids[-1] == tokenizer.eos_id
        assert tokenizer.piece_id("<|user|>") in ids
        assert len(ids) == len(mask) and mask[-1] == 1
        chat.configure_tokenizer(None)


if __name__ == "__main__":
    test_13m_model()
    test_sentencepiece_chat_path()
    print("ALL MODERN 13M TESTS PASSED")
