"""Demostracion compacta del checkpoint base de 13M parametros."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

from src.post_training.chat_template import get_tokenizer
from src.post_training.inference import generate_reply, load_model_from_ckpt


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = ROOT / "artifacts/checkpoints/13m/base.pt"


def latest_validation_loss() -> tuple[int, float] | None:
    latest: tuple[int, float] | None = None
    for path in (ROOT / "artifacts/logs/13m").glob("pretrain_*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "eval_dev" in row and (latest is None or row["step"] > latest[0]):
                latest = int(row["step"]), float(row["eval_dev"])
    return latest


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    parser.add_argument(
        "--prompt",
        default="La inteligencia artificial es una tecnología que",
    )
    parser.add_argument("--max-new-tokens", type=int, default=35)
    args = parser.parse_args()

    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = checkpoint["cfg"]
    step = int(checkpoint["step"])
    target = int(cfg["train_steps"])

    started = time.perf_counter()
    model = load_model_from_ckpt(args.ckpt, "cpu")
    load_seconds = time.perf_counter() - started
    parameters = sum(parameter.numel() for parameter in model.parameters())
    tokenizer = get_tokenizer()
    prompt_ids = tokenizer.encode_ordinary(args.prompt)
    validation = latest_validation_loss()

    print("=" * 64)
    print("LLM EN ESPAÑOL DESDE CERO - DEMOSTRACIÓN DEL CHECKPOINT")
    print("=" * 64)
    print(f"Parámetros:       {parameters:,}")
    print(f"Arquitectura:     Transformer decoder, {cfg['n_blocks']} bloques")
    print(f"Dimensión:        {cfg['n_embed']} | cabezas: {cfg['n_head']}")
    print(f"Vocabulario:      {cfg['vocab_size']:,} tokens SentencePiece")
    print(f"Contexto máximo:  {cfg['context_length']:,} tokens")
    print(f"Entrenamiento:    paso {step:,}/{target:,} ({step / target:.1%})")
    print(f"Pérdida guardada: {checkpoint['metrics']['train_loss']:.4f}")
    if validation:
        print(f"Validación:       {validation[1]:.4f} (paso {validation[0]:,})")
    print(f"Carga en CPU:     {load_seconds:.2f} segundos")

    print("\nTOKENIZACIÓN")
    print(f"Texto:            {args.prompt}")
    print(f"Cantidad:         {len(prompt_ids)} tokens")
    print(f"IDs:              {prompt_ids}")

    print("\nGENERACIÓN BASE")
    print(f"Inicio:           {args.prompt}")
    torch.manual_seed(int(cfg.get("seed", 1337)))
    generated = generate_reply(
        model,
        args.prompt,
        device="cpu",
        raw=True,
        max_new_tokens=args.max_new_tokens,
        temperature=0.55,
        top_k=20,
        top_p=0.9,
    )
    print(f"Continuación:     {generated}")
    print("\nNota: es un modelo base en preentrenamiento; el chat y la")
    print("especialización en marketing corresponden a las siguientes fases.")


if __name__ == "__main__":
    main()
