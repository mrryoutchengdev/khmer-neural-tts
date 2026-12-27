#!/usr/bin/env python3
"""Clear Khmer Neural TTS using VITS + HiFi-GAN (facebook/mms-tts-khm) paired
with our custom Khmer Text Normalizer (numbers, currency, abbreviations, ៗ).

Why this solves the muffled/buzzing ("ងឿងៗ") audio issue:
  1. End-to-end VITS uses Monotonic Alignment Search (real phoneme-audio alignment)
     instead of uniform heuristic duration spreading.
  2. Built-in HiFi-GAN neural decoder generates clean waveforms instead of buzzy Griffin-Lim.
  3. Our Khmer text_norm.py expands digits/symbols/abbreviations into spoken Khmer words
     before tokenization so pronunciation is far clearer.

License note: facebook/mms-tts-khm is released under CC BY-NC 4.0 (non-commercial).
You can replace --model with your own fine-tuned VITS checkpoint (e.g. trained on
OpenSLR42 single speaker or your own Lyheng / Lyhour recordings via finetune-hf-vits).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import numpy as np

from khmer_neural_tts.audio import normalize_peak, write_wav
from khmer_neural_tts.text_norm import normalize_khmer_text


SPEAKER_DEFAULTS = {
    "lyheng": {"name_km": "លីហេង (ប្រុស)", "pitch_semitones": -3.5, "speed": 0.96},
    "lyhour": {"name_km": "លីហួរ (ស្រី)", "pitch_semitones": 2.5, "speed": 1.0},
    "default": {"name_km": "លំនាំដើម (MMS-KHM)", "pitch_semitones": 0.0, "speed": 1.0},
}


def resolve_profile(speaker: str) -> dict:
    s = (speaker or "default").strip().lower()
    if s in ("lyheng", "លីហេង", "male", "0"):
        return SPEAKER_DEFAULTS["lyheng"]
    if s in ("lyhour", "លីហួរ", "female", "1"):
        return SPEAKER_DEFAULTS["lyhour"]
    return SPEAKER_DEFAULTS["default"]


def pitch_shift_waveform(wav: np.ndarray, sample_rate: int, semitones: float) -> np.ndarray:
    """Gentle pitch adjustment via resample + optional librosa/torchaudio time-stretch."""
    if abs(semitones) < 0.1 or len(wav) == 0:
        return wav
    try:
        import librosa  # type: ignore

        return librosa.effects.pitch_shift(wav.astype(np.float32), sr=sample_rate, n_steps=semitones)
    except ImportError:
        pass
    try:
        import torch  # type: ignore
        import torchaudio  # type: ignore

        tensor = torch.from_numpy(wav.astype(np.float32)).unsqueeze(0)
        shifted = torchaudio.functional.pitch_shift(tensor, sample_rate, n_steps=semitones)
        return shifted.squeeze(0).numpy().astype(np.float32)
    except Exception:
        print(
            "[Note] Install 'librosa' or 'torchaudio' for clean pitch shifting "
            "without changing speaking speed. Using raw voice pitch."
        )
        return wav


def split_khmer_sentences(raw_text: str) -> List[str]:
    """Split long Khmer paragraphs at sentence delimiters for natural pauses."""
    import re

    parts = [p.strip() for p in re.split(r"[។៕!?\n]+", raw_text) if p.strip()]
    return parts if parts else [raw_text.strip()]


def load_vits(model_id: str, device: str):
    import torch
    from transformers import AutoTokenizer, VitsModel

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading VITS model '{model_id}' on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = VitsModel.from_pretrained(model_id).to(device)
    model.eval()
    return model, tokenizer, device


def synthesize_chunk(
    model,
    tokenizer,
    device: str,
    raw_sentence: str,
    speed: float = 1.0,
    noise_scale: float = 0.667,
    seed: int = 42,
) -> np.ndarray:
    import torch

    clean = normalize_khmer_text(raw_sentence, keep_pauses=False)
    if not clean:
        return np.zeros(0, dtype=np.float32)

    torch.manual_seed(seed)
    model.speaking_rate = max(0.5, min(2.0, float(speed)))
    model.noise_scale = float(noise_scale)

    inputs = tokenizer(clean, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        output = model(**inputs).waveform
    wav = output.squeeze().cpu().numpy().astype(np.float32)
    return wav


def main() -> None:
    parser = argparse.ArgumentParser(description="Clear Khmer Neural TTS via VITS + HiFi-GAN")
    parser.add_argument(
        "--model",
        default="facebook/mms-tts-khm",
        help="Hugging Face model ID or local fine-tuned VITS folder",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--text", help="Khmer text to synthesize")
    mode.add_argument("--dialogue", type=Path, help="Dialogue file ('lyheng: ...' / 'lyhour: ...')")
    parser.add_argument("--speaker", default="default", help="default | lyheng (ប្រុស) | lyhour (ស្រី)")
    parser.add_argument("--speed", type=float, default=None, help="Speaking rate override")
    parser.add_argument("--pitch-semitones", type=float, default=None, help="Optional pitch shift in semitones")
    parser.add_argument("--noise-scale", type=float, default=0.667, help="Prosody variation (0.3-0.8)")
    parser.add_argument("--pause-sec", type=float, default=0.28, help="Pause between sentences/turns")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--output", type=Path, default=Path("outputs/khmer_clear.wav"))
    args = parser.parse_args()

    model, tokenizer, device = load_vits(args.model, args.device)
    sr = int(model.config.sampling_rate)
    pause = np.zeros(int(sr * max(0.0, args.pause_sec)), dtype=np.float32)

    chunks: List[np.ndarray] = []
    if args.text is not None:
        prof = resolve_profile(args.speaker)
        speed = args.speed if args.speed is not None else prof["speed"]
        semitones = args.pitch_semitones if args.pitch_semitones is not None else prof["pitch_semitones"]
        sentences = split_khmer_sentences(args.text)
        print(f"Speaker: {prof['name_km']} | Speed: {speed}x | Pitch: {semitones:+.1f} st | SR: {sr} Hz")
        for s in sentences:
            norm = normalize_khmer_text(s, keep_pauses=False)
            print(f"  -> {norm}")
            w = synthesize_chunk(model, tokenizer, device, s, speed=speed, noise_scale=args.noise_scale, seed=args.seed)
            if len(w):
                if abs(semitones) >= 0.1:
                    w = pitch_shift_waveform(w, sr, semitones)
                if chunks:
                    chunks.append(pause)
                chunks.append(w)
    else:
        for line_raw in args.dialogue.read_text(encoding="utf-8").splitlines():
            line = line_raw.strip()
            if not line or ":" not in line:
                continue
            spk_label, content = line.split(":", 1)
            prof = resolve_profile(spk_label)
            speed = args.speed if args.speed is not None else prof["speed"]
            semitones = args.pitch_semitones if args.pitch_semitones is not None else prof["pitch_semitones"]
            print(f"[{prof['name_km']}] {normalize_khmer_text(content, keep_pauses=False)}")
            w = synthesize_chunk(model, tokenizer, device, content, speed=speed, noise_scale=args.noise_scale, seed=args.seed)
            if len(w):
                if abs(semitones) >= 0.1:
                    w = pitch_shift_waveform(w, sr, semitones)
                if chunks:
                    chunks.append(pause)
                chunks.append(w)

    if not chunks:
        raise ValueError("No audio generated from input text.")

    full = np.concatenate(chunks)
    full = np.array(normalize_peak(full.tolist(), target_peak=0.92), dtype=np.float32)
    write_wav(args.output, full, sample_rate=sr)
    print(f"Saved clear Khmer WAV ({len(full) / sr:.2f}s, {sr} Hz) -> {args.output}")


if __name__ == "__main__":
    main()
