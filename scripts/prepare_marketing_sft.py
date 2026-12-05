"""Create a compact Spanish marketing SFT dataset from the local knowledge base."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re

import h5py

from src.post_training.chat_template import configure_tokenizer, encode_chat
from src.post_training.sft import pack_examples
from src.retrieval.marketing import KnowledgeChunk


REFUSAL = "Solo puedo ayudar con marketing, publicidad, ventas, contenido, SEO, comercio electrónico o redes sociales."
OUT_OF_DOMAIN = [
    "¿Cuál es la capital de Francia?",
    "Explícame cómo reparar una motocicleta.",
    "Dame una receta para preparar arroz.",
    "¿Cómo instalar una tubería de agua?",
    "Resuelve una ecuación diferencial.",
    "¿Quién ganó el partido de ayer?",
    "Escribe un diagnóstico médico.",
    "¿Cómo configurar una red doméstica?",
    "Cuéntame la historia del Imperio romano.",
    "¿Qué temperatura hará mañana?",
]


def short_answer(chunk: KnowledgeChunk, max_words: int = 150) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", chunk.text.strip())
    answer = " ".join(sentences[:3]).strip()
    words = answer.split()
    if len(words) > max_words:
        answer = " ".join(words[:max_words]).rstrip(" ,;:") + "."
    return answer


def build_examples(chunks: list[KnowledgeChunk], context_length: int) -> list[tuple[list[int], list[int]]]:
    first_by_title: dict[str, KnowledgeChunk] = {}
    for chunk in chunks:
        first_by_title.setdefault(chunk.title, chunk)

    encoded: list[tuple[list[int], list[int]]] = []
    prompts = (
        "¿Qué es {title}?",
        "Explica brevemente {title} desde una perspectiva de marketing.",
    )
    for chunk in first_by_title.values():
        answer = short_answer(chunk)
        if len(answer.split()) < 20:
            continue
        for template in prompts:
            messages = [
                {"role": "system", "content": "Eres un asistente especializado en marketing. No inventes información."},
                {"role": "user", "content": template.format(title=chunk.title)},
                {"role": "assistant", "content": answer},
            ]
            ids, mask = encode_chat(messages)
            if len(ids) <= context_length and sum(mask) > 0:
                encoded.append((ids, mask))

    for question in OUT_OF_DOMAIN * 3:
        ids, mask = encode_chat(
            [
                {"role": "system", "content": "Responde únicamente preguntas relacionadas con marketing."},
                {"role": "user", "content": question},
                {"role": "assistant", "content": REFUSAL},
            ]
        )
        if len(ids) <= context_length:
            encoded.append((ids, mask))
    return encoded


def write_packed(examples, context_length: int, path: Path) -> int:
    tokens, masks = pack_examples(examples, context_length)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as destination:
        destination.create_dataset("tokens", data=tokens)
        destination.create_dataset("loss_mask", data=masks)
    return int(tokens.shape[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--knowledge", default="data/knowledge/marketing_chunks.jsonl")
    parser.add_argument("--train-output", default="data/tokenized/sft_marketing_train.h5")
    parser.add_argument("--dev-output", default="data/tokenized/sft_marketing_validation.h5")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer/tokenizer.model")
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--dev-frac", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    configure_tokenizer(args.tokenizer)
    chunks = [
        KnowledgeChunk(**json.loads(line))
        for line in Path(args.knowledge).read_text(encoding="utf-8").splitlines()
        if line
    ]
    examples = build_examples(chunks, args.context_length)
    random.Random(args.seed).shuffle(examples)
    dev_count = max(1, int(len(examples) * args.dev_frac))
    dev_examples, train_examples = examples[:dev_count], examples[dev_count:]
    train_rows = write_packed(train_examples, args.context_length, Path(args.train_output))
    dev_rows = write_packed(dev_examples, args.context_length, Path(args.dev_output))
    print(
        f"Prepared {len(examples):,} examples -> "
        f"train {train_rows:,} rows, validation {dev_rows:,} rows"
    )


if __name__ == "__main__":
    main()
