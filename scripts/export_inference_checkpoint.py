"""Strip optimizer state from a training checkpoint for lightweight inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="artifacts/checkpoints/13m/sft.pt")
    parser.add_argument("--output", default="artifacts/checkpoints/13m/sft_inference.pt")
    parser.add_argument("--manifest", default="artifacts/checkpoints/13m/sft_inference.json")
    args = parser.parse_args()

    checkpoint = torch.load(args.input, map_location="cpu", weights_only=False)
    inference_checkpoint = {
        key: checkpoint[key]
        for key in ("model_state_dict", "stage", "cfg", "step", "metrics", "pytorch_version", "cuda_version")
        if key in checkpoint
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(inference_checkpoint, output)
    state = inference_checkpoint.get("model_state_dict") or {}
    storages: set[tuple[int, int]] = set()
    parameter_count = 0
    for tensor in state.values():
        if not isinstance(tensor, torch.Tensor):
            continue
        storage_key = (tensor.untyped_storage().data_ptr(), tensor.untyped_storage().nbytes())
        if storage_key not in storages:
            storages.add(storage_key)
            parameter_count += tensor.numel()
    manifest = {
        "checkpoint": output.name,
        "cfg": dict(inference_checkpoint.get("cfg") or {}),
        "metrics": dict(inference_checkpoint.get("metrics") or {}),
        "stage": str(inference_checkpoint.get("stage") or "unknown"),
        "step": int(inference_checkpoint.get("step") or 0),
        "parameter_count": parameter_count,
    }
    manifest_path = Path(args.manifest)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    before = Path(args.input).stat().st_size
    after = output.stat().st_size
    print(f"Exported {output} | {before / 2**20:.1f} MiB -> {after / 2**20:.1f} MiB")
    print(f"Manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
