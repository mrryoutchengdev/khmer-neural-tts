#!/usr/bin/env python3
"""Export a compact inference-only voice checkpoint from a VITS training run.

Strips Discriminator + Optimizer + Scheduler states (~4x smaller file!) so you
can easily download, share, and reuse your trained Khmer voice with synthesize_vits.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def export_inference_voice(checkpoint: Path, output_pt: Path, voice_name: str = "khmer_voice") -> dict:
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    try:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint, map_location="cpu")

    if "net_g" not in ckpt:
        raise ValueError(f"Checkpoint {checkpoint} does not contain 'net_g' generator weights.")

    output_pt.parent.mkdir(parents=True, exist_ok=True)
    exported = {
        "voice_name": voice_name,
        "epoch": ckpt.get("epoch"),
        "global_step": ckpt.get("global_step"),
        "model_config": ckpt["model_config"],
        "audio_config": ckpt["audio_config"],
        "vocab_symbols": ckpt["vocab_symbols"],
        "speakers": ckpt.get("speakers", []),
        "net_g": ckpt["net_g"],
    }
    tmp_path = output_pt.with_suffix(output_pt.suffix + ".tmp")
    torch.save(exported, tmp_path)
    tmp_path.replace(output_pt)

    orig_mb = checkpoint.stat().st_size / (1024 * 1024)
    new_mb = output_pt.stat().st_size / (1024 * 1024)
    meta = {
        "voice_name": voice_name,
        "source_checkpoint": str(checkpoint),
        "exported_file": str(output_pt),
        "epoch": ckpt.get("epoch"),
        "global_step": ckpt.get("global_step"),
        "sample_rate": ckpt["audio_config"].get("sample_rate"),
        "original_mb": round(orig_mb, 1),
        "exported_mb": round(new_mb, 1),
        "size_reduction_percent": round((1.0 - new_mb / max(orig_mb, 1e-6)) * 100.0, 1),
    }
    meta_path = output_pt.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported voice '{voice_name}': {output_pt} ({new_mb:.1f} MB, down from {orig_mb:.1f} MB)")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Export compact inference-only VITS voice checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True, help="e.g. runs/vits/vits_best_asr.pt or vits_best.pt")
    parser.add_argument("--output", type=Path, default=Path("exports/my_khmer_voice.pt"))
    parser.add_argument("--name", default="my_khmer_voice")
    args = parser.parse_args()
    export_inference_voice(args.checkpoint, args.output, voice_name=args.name)


if __name__ == "__main__":
    main()
