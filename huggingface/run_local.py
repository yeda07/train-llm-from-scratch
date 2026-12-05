"""Load the published 13M checkpoint with this project's custom architecture."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.post_training.inference import generate_reply, load_model_from_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/hf_model"))
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()

    checkpoint = args.model_dir / "sft_inference.pt"
    tokenizer = args.model_dir / "tokenizer.model"
    if not checkpoint.is_file() or not tokenizer.is_file():
        raise SystemExit(
            "Faltan sft_inference.pt o tokenizer.model. Descarga primero el modelo "
            "con: hf download yeider07/train-llm-from-scratch "
            "--local-dir artifacts/hf_model"
        )

    model = load_model_from_ckpt(
        str(checkpoint),
        "cpu",
        overrides={"tokenizer_path": str(tokenizer)},
    )
    answer = generate_reply(
        model,
        args.prompt,
        device="cpu",
        system=(
            "Eres un asistente especializado en marketing digital. Responde solo "
            "sobre marketing y reconoce cuando no tienes evidencia suficiente."
        ),
        max_new_tokens=args.max_new_tokens,
        temperature=0.3,
        top_k=20,
        top_p=0.85,
    )
    print(answer)


if __name__ == "__main__":
    main()
