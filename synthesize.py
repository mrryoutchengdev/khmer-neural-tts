#!/usr/bin/env python3
"""Synthesize single-speaker or Lyheng/Lyhour dialogue WAV from a trained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from khmer_neural_tts.audio import griffin_lim_from_mel_np, write_wav
from khmer_neural_tts.g2p import KhmerG2P
from khmer_neural_tts.model import KhmerTTSModel, TTSModelConfig
from khmer_neural_tts.tokenizer import PhonemeTokenizer


def resolve_speaker(speakers_meta: List[Dict], query: Optional[str]) -> Tuple[int, Dict]:
    if not speakers_meta:
        return 0, {"id": 0, "key": "default", "name_km": "លំនាំដើម", "default_speed": 1.0}
    if query is None or query == "":
        spk = speakers_meta[0]
        return int(spk["id"]), spk
    q = query.strip()
    ql = q.lower()
    for spk in speakers_meta:
        if ql == str(spk.get("key", "")).lower() or ql == str(spk.get("name_en", "")).lower():
            return int(spk["id"]), spk
        if q == str(spk.get("name_km", "")) or ql == str(spk.get("id", "")):
            return int(spk["id"]), spk
    available = ", ".join(f"{s.get('key')} ({s.get('name_km')})" for s in speakers_meta)
    raise ValueError(f"Unknown speaker '{query}'. Available: {available}")


def synthesize_line(
    model: KhmerTTSModel,
    g2p: KhmerG2P,
    tokenizer: PhonemeTokenizer,
    audio_cfg: Dict,
    text: str,
    speaker_id: int,
    speed: float,
    griffin_iter: int,
    device: str,
) -> Tuple[np.ndarray, List[str], int]:
    phonemes = g2p.text_to_phonemes(text)
    if not phonemes:
        raise ValueError(f"Text produced no phonemes: {text!r}")
    token_ids = torch.tensor([tokenizer.encode(phonemes)], dtype=torch.long, device=device)
    mel, _ = model.infer(token_ids, speed=speed, speaker_id=speaker_id)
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
        n_iter=griffin_iter,
    )
    return wav, phonemes, mel_np.shape[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize Khmer speech (Lyheng / Lyhour) from a trained checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best.pt or latest.pt")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--text", help="Single Khmer text to synthesize")
    mode.add_argument(
        "--dialogue",
        type=Path,
        help="Text file with lines like 'lyheng: សួស្តី!' and 'lyhour: ចាស សួស្តី!'",
    )
    parser.add_argument("--speaker", default="lyhour", help="Speaker key/name: lyheng (ប្រុស) | lyhour (ស្រី) | id")
    parser.add_argument("--output", type=Path, default=Path("outputs/sample_km.wav"))
    parser.add_argument("--speed", type=float, default=None, help="Override speaker default speed (>1.0 faster)")
    parser.add_argument("--pause-sec", type=float, default=0.35, help="Silence between dialogue lines")
    parser.add_argument("--griffin-iter", type=int, default=45)
    parser.add_argument("--lexicon", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=args.device)
    model_cfg = TTSModelConfig(**ckpt["model_config"])
    audio_cfg = ckpt["audio_config"]
    tokenizer = PhonemeTokenizer(symbols=ckpt["vocab_symbols"])
    speakers_meta = ckpt.get("speakers", [])

    model = KhmerTTSModel(model_cfg).to(args.device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    g2p = KhmerG2P(lexicon_path=args.lexicon)
    sr = audio_cfg["sample_rate"]

    if args.text is not None:
        sid, spk = resolve_speaker(speakers_meta, args.speaker)
        speed = args.speed if args.speed is not None else float(spk.get("default_speed", 1.0))
        wav, phonemes, n_frames = synthesize_line(
            model, g2p, tokenizer, audio_cfg, args.text, sid, speed, args.griffin_iter, args.device
        )
        write_wav(args.output, wav, sample_rate=sr)
        print(f"Speaker: {spk.get('name_km', spk.get('key'))} (id={sid}) | Speed: {speed}x")
        print(f"Phonemes ({len(phonemes)}): {' '.join(phonemes)}")
        print(f"Mel frames: {n_frames} -> Saved WAV: {args.output}")
        return

    # Dialogue mode: concatenate turns from Lyheng & Lyhour
    pause = np.zeros(int(sr * max(0.0, args.pause_sec)), dtype=np.float32)
    chunks: List[np.ndarray] = []
    for raw_line in args.dialogue.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or ":" not in line:
            continue
        spk_label, content = line.split(":", 1)
        content = content.strip()
        if not content:
            continue
        sid, spk = resolve_speaker(speakers_meta, spk_label.strip())
        speed = args.speed if args.speed is not None else float(spk.get("default_speed", 1.0))
        wav, _, n_frames = synthesize_line(
            model, g2p, tokenizer, audio_cfg, content, sid, speed, args.griffin_iter, args.device
        )
        if chunks:
            chunks.append(pause)
        chunks.append(wav)
        print(f"[{spk.get('name_km', spk.get('key'))}] ({n_frames} frames) {content}")

    if not chunks:
        raise ValueError(f"No valid 'speaker: text' lines found in {args.dialogue}")

    full_wav = np.concatenate(chunks)
    write_wav(args.output, full_wav, sample_rate=sr)
    print(f"Saved dialogue WAV ({len(full_wav) / sr:.2f}s) -> {args.output}")


if __name__ == "__main__":
    main()
