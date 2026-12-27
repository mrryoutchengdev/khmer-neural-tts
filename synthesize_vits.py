#!/usr/bin/env python3
"""Synthesize Khmer speech WAV from a self-trained VITS checkpoint (train_vits.py)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import torch

from khmer_neural_tts.audio import normalize_peak, write_wav
from khmer_neural_tts.g2p import KhmerG2P
from khmer_neural_tts.tokenizer import PhonemeTokenizer
from khmer_neural_tts.vits.model import VitsConfig, VitsModel


def _resolve_sid(speakers_meta: List[Dict], query: Optional[str]) -> int:
    if not speakers_meta or not query:
        return 0
    q = query.strip()
    ql = q.lower()
    for s in speakers_meta:
        if ql in (str(s.get("key", "")).lower(), str(s.get("name_en", "")).lower(), str(s.get("id", ""))) or q == str(s.get("name_km", "")):
            return int(s["id"])
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize Khmer speech from a self-trained VITS checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to vits_latest.pt or vits_epoch_XXXX.pt")
    parser.add_argument("--text", required=True, help="Khmer text to synthesize")
    parser.add_argument("--speaker", default="0", help="Speaker key/name/id (for multi-speaker checkpoints)")
    parser.add_argument("--speed", type=float, default=1.0, help=">1.0 faster, <1.0 slower")
    parser.add_argument("--noise-scale", type=float, default=0.667, help="Prosody variation (0.3-0.8)")
    parser.add_argument("--verify-asr", action="store_true", help="Check output clarity with mrryoutchengdev/khmer-asr-small")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--output", type=Path, default=Path("outputs/vits_sample.wav"))
    args = parser.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    try:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = VitsConfig(**ckpt["model_config"])
    audio_cfg = ckpt["audio_config"]
    tokenizer = PhonemeTokenizer(symbols=ckpt["vocab_symbols"])
    speakers_meta = ckpt.get("speakers", [])

    model = VitsModel(cfg).to(device)
    model.load_state_dict(ckpt["net_g"])
    model.eval()

    g2p = KhmerG2P()
    phonemes = g2p.text_to_phonemes(args.text)
    if not phonemes:
        raise ValueError("Input text produced no phoneme tokens.")
    x = torch.tensor([tokenizer.encode(phonemes)], dtype=torch.long, device=device)
    x_len = torch.tensor([x.size(1)], dtype=torch.long, device=device)
    sid_val = _resolve_sid(speakers_meta, args.speaker)
    sid = torch.tensor([sid_val], dtype=torch.long, device=device) if model.emb_g is not None else None

    length_scale = 1.0 / max(0.25, args.speed)
    with torch.no_grad():
        audio, _ = model.infer(x, x_len, sid=sid, noise_scale=args.noise_scale, length_scale=length_scale)
    wav = audio.squeeze().float().cpu().numpy()
    sr = int(audio_cfg["sample_rate"])
    write_wav(args.output, normalize_peak(wav.tolist(), 0.92), sample_rate=sr)
    print(f"Phonemes ({len(phonemes)}): {' '.join(phonemes)}")
    print(f"Saved WAV ({len(wav) / sr:.2f}s, {sr} Hz) -> {args.output}")

    if args.verify_asr:
        from eval_with_asr import check_tts_wav

        check_tts_wav(args.output, args.text)


if __name__ == "__main__":
    main()
