#!/usr/bin/env python3
"""Synthesize Khmer speech WAV from a self-trained KhmerTTSModel checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from khmer_neural_tts.audio import griffin_lim_from_mel_np, write_wav
from khmer_neural_tts.g2p import KhmerG2P
from khmer_neural_tts.model import KhmerTTSModel, TTSModelConfig
from khmer_neural_tts.tokenizer import PhonemeTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize Khmer speech from a trained checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best.pt or latest.pt")
    parser.add_argument("--text", required=True, help="Khmer text to synthesize")
    parser.add_argument("--output", type=Path, default=Path("outputs/sample_km.wav"))
    parser.add_argument("--speed", type=float, default=1.0, help=">1.0 faster, <1.0 slower")
    parser.add_argument("--griffin-iter", type=int, default=45, help="Griffin-Lim phase reconstruction iterations")
    parser.add_argument("--lexicon", type=Path, default=None, help="Optional extra Khmer lexicon JSON")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=args.device)
    model_cfg = TTSModelConfig(**ckpt["model_config"])
    audio_cfg = ckpt["audio_config"]
    tokenizer = PhonemeTokenizer(symbols=ckpt["vocab_symbols"])

    model = KhmerTTSModel(model_cfg).to(args.device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    g2p = KhmerG2P(lexicon_path=args.lexicon)
    phonemes = g2p.text_to_phonemes(args.text)
    if not phonemes:
        raise ValueError("Input text produced no phoneme tokens.")
    token_ids = torch.tensor([tokenizer.encode(phonemes)], dtype=torch.long, device=args.device)

    mel, durations = model.infer(token_ids, speed=args.speed)
    mel_np = mel.cpu().numpy()

    wav = griffin_lim_from_mel_np(
        mel_np,
        sample_rate=audio_cfg["sample_rate"],
        n_fft=audio_cfg["n_fft"],
        hop_length=audio_cfg["hop_length"],
        win_length=audio_cfg["win_length"],
        n_mels=audio_cfg["n_mels"],
        fmin=audio_cfg["fmin"],
        fmax=audio_cfg["fmax"],
        n_iter=args.griffin_iter,
    )

    write_wav(args.output, wav, sample_rate=audio_cfg["sample_rate"])
    print(f"Phonemes ({len(phonemes)}): {' '.join(phonemes)}")
    print(f"Mel frames: {mel_np.shape[0]} -> Saved WAV: {args.output}")


if __name__ == "__main__":
    main()
