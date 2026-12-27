#!/usr/bin/env python3
"""High-quality 44.1 kHz Khmer TTS using muyleanging/VoxPocket-TTS-Khmer (Apache-2.0).

Features:
  - 44.1 kHz natural Khmer speech (0.89B VoxCPM 1.5 fine-tuned on ~1,010h Khmer)
  - Built-in Voice Design for Lyheng (ប្រុស) & Lyhour (ស្រី) with NO reference clip needed
  - Optional style/emotion control (calm, happy, sad, excited, whisper, news-reader, etc.)
  - Optional 4–9s voice cloning (--prompt-wav + --prompt-text)
  - Uses our khmer_neural_tts.text_norm to expand digits, currency, abbreviations & ៗ
  - Splits long text into sentences to avoid long-paragraph drift
  - Optional round-trip verification via mrryoutchengdev/khmer-asr-small (--verify-asr)
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from khmer_neural_tts.audio import normalize_peak, write_wav
from khmer_neural_tts.text_norm import normalize_khmer_text

import json

DEFAULT_MODEL_ID = "muyleanging/VoxPocket-TTS-Khmer"

_FALLBACK_VOICES: Dict[str, Dict[str, str]] = {
    "lyheng": {
        "name_km": "លីហេង (ប្រុស)",
        "desc": "A young Cambodian man, warm, clear and steady voice, calm natural Khmer narration tone",
    },
    "lyhour": {
        "name_km": "លីហួរ (ស្រី)",
        "desc": "A young Cambodian woman, clear, bright and gentle voice, pleasant natural Khmer narration tone",
    },
    "default": {
        "name_km": "ស្តង់ដារខ្មែរ (VoxPocket)",
        "desc": "A clear and natural Khmer voice, steady and pleasant narration tone",
    },
}


def load_voice_designs(speakers_path: Path = Path("speakers.json")) -> Dict[str, Dict[str, str]]:
    voices = dict(_FALLBACK_VOICES)
    if speakers_path.exists():
        try:
            raw = json.loads(speakers_path.read_text(encoding="utf-8"))
            for s in raw.get("speakers", []):
                key = str(s["key"]).lower()
                voices[key] = {
                    "id": str(s["id"]),
                    "name_km": f"{s.get('name_km', key)} ({s.get('gender_km', '')})".strip(),
                    "name_km_raw": str(s.get("name_km", "")),
                    "name_en": str(s.get("name_en", "")).lower(),
                    "desc": str(s.get("voice_desc") or _FALLBACK_VOICES["default"]["desc"]),
                }
        except Exception:
            pass
    return voices


VOICE_DESIGNS: Dict[str, Dict[str, str]] = load_voice_designs()


def resolve_voice(speaker: str) -> Dict[str, str]:
    raw_q = (speaker or "default").strip()
    q = raw_q.lower()
    if q in VOICE_DESIGNS:
        return VOICE_DESIGNS[q]
    aliases = {
        "male": "lyheng",
        "ប្រុស": "lyheng",
        "សុខលីហេង": "lyheng",
        "female": "lyhour",
        "ស្រី": "lyhour",
        "សុខហួរ": "lyhour",
    }
    if q in aliases and aliases[q] in VOICE_DESIGNS:
        return VOICE_DESIGNS[aliases[q]]
    if raw_q in aliases and aliases[raw_q] in VOICE_DESIGNS:
        return VOICE_DESIGNS[aliases[raw_q]]
    for info in VOICE_DESIGNS.values():
        if raw_q == info.get("name_km_raw") or q == info.get("name_en") or q == info.get("id"):
            return info
    return VOICE_DESIGNS["default"]


def split_khmer_sentences(raw_text: str) -> List[str]:
    parts = [p.strip() for p in re.split(r"[។៕!?\n]+", raw_text) if p.strip()]
    return parts if parts else [raw_text.strip()]


def build_prompt_text(sentence: str, voice_desc: str, style: str, has_clone_clip: bool) -> str:
    """Format VoxPocket prompt: '(style/voice description)<normalized Khmer text>'."""
    clean = normalize_khmer_text(sentence, keep_pauses=False)
    if not clean:
        return ""
    if has_clone_clip:
        prefix = f"({style.strip()})" if style.strip() else ""
    else:
        combined = f"{voice_desc}, {style.strip()}" if style.strip() else voice_desc
        prefix = f"({combined})"
    return f"{prefix}{clean}"


def load_voxpocket(model_id: str, load_denoiser: bool = False):
    from voxcpm.core import VoxCPM  # type: ignore

    print(f"Loading VoxPocket model '{model_id}' ...")
    model = VoxCPM.from_pretrained(hf_model_id=model_id, load_denoiser=load_denoiser)
    sr = int(model.tts_model.sample_rate)
    print(f"Loaded! Sample rate: {sr} Hz")
    return model, sr


def synthesize_text(
    model,
    raw_text: str,
    voice_desc: str,
    style: str = "",
    prompt_wav: Optional[Path] = None,
    prompt_text: Optional[str] = None,
    cfg_value: float = 2.0,
    steps: int = 10,
    pause_sec: float = 0.25,
    sr: int = 44100,
) -> tuple[np.ndarray, str]:
    sentences = split_khmer_sentences(raw_text)
    has_clone = bool(prompt_wav and prompt_text)
    pause = np.zeros(int(sr * max(0.0, pause_sec)), dtype=np.float32)

    chunks: List[np.ndarray] = []
    norm_all: List[str] = []
    for sent in sentences:
        clean = normalize_khmer_text(sent, keep_pauses=False)
        if not clean:
            continue
        norm_all.append(clean)
        full_prompt = build_prompt_text(sent, voice_desc, style, has_clone)
        print(f"  -> {full_prompt}")
        kwargs = {
            "text": full_prompt,
            "cfg_value": cfg_value,
            "inference_timesteps": steps,
        }
        if has_clone:
            kwargs["prompt_wav_path"] = str(prompt_wav)
            kwargs["prompt_text"] = prompt_text
        wav = model.generate(**kwargs)
        wav_arr = np.asarray(wav, dtype=np.float32).squeeze()
        if wav_arr.size:
            if chunks:
                chunks.append(pause)
            chunks.append(wav_arr)

    if not chunks:
        raise ValueError("No audio generated from input text.")
    return np.concatenate(chunks), " ".join(norm_all)


def main() -> None:
    parser = argparse.ArgumentParser(description="High-quality 44.1 kHz Khmer TTS via VoxPocket-TTS-Khmer")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--text", help="Khmer text to synthesize")
    mode.add_argument("--dialogue", type=Path, help="Dialogue file ('lyheng: ...' / 'lyhour: ...')")
    parser.add_argument("--speaker", default="lyhour", help="default | lyheng (ប្រុស) | lyhour (ស្រី)")
    parser.add_argument(
        "--style",
        default="",
        help="Optional emotion/style e.g. 'happy, smiling tone' or 'serious and clear news-reader tone'",
    )
    parser.add_argument("--voice-desc", default="", help="Override custom English voice description")
    parser.add_argument("--prompt-wav", type=Path, default=None, help="Optional 4–9s clean clip for voice cloning")
    parser.add_argument("--prompt-text", default=None, help="Exact words spoken in --prompt-wav")
    parser.add_argument("--cfg", type=float, default=2.0)
    parser.add_argument("--steps", type=int, default=10, help="Inference timesteps (10=balanced, 15=higher quality)")
    parser.add_argument("--pause-sec", type=float, default=0.28)
    parser.add_argument("--load-denoiser", action="store_true")
    parser.add_argument("--verify-asr", action="store_true", help="Score output clarity using mrryoutchengdev/khmer-asr-small")
    parser.add_argument("--output", type=Path, default=Path("outputs/voxpocket_km.wav"))
    args = parser.parse_args()

    if bool(args.prompt_wav) != bool(args.prompt_text):
        raise ValueError("Provide BOTH --prompt-wav and --prompt-text when cloning a voice.")

    model, sr = load_voxpocket(args.model, load_denoiser=args.load_denoiser)
    pause = np.zeros(int(sr * max(0.0, args.pause_sec)), dtype=np.float32)

    all_chunks: List[np.ndarray] = []
    ref_texts: List[str] = []

    if args.text is not None:
        voice = resolve_voice(args.speaker)
        desc = args.voice_desc.strip() or voice["desc"]
        print(f"Speaker: {voice['name_km']} | CFG: {args.cfg} | Steps: {args.steps}")
        wav, norm_text = synthesize_text(
            model=model,
            raw_text=args.text,
            voice_desc=desc,
            style=args.style,
            prompt_wav=args.prompt_wav,
            prompt_text=args.prompt_text,
            cfg_value=args.cfg,
            steps=args.steps,
            pause_sec=args.pause_sec,
            sr=sr,
        )
        all_chunks.append(wav)
        ref_texts.append(norm_text)
    else:
        for raw_line in args.dialogue.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or ":" not in line:
                continue
            spk_label, content = line.split(":", 1)
            voice = resolve_voice(spk_label)
            print(f"[{voice['name_km']}] {content.strip()}")
            wav, norm_text = synthesize_text(
                model=model,
                raw_text=content,
                voice_desc=voice["desc"],
                style=args.style,
                cfg_value=args.cfg,
                steps=args.steps,
                pause_sec=args.pause_sec,
                sr=sr,
            )
            if all_chunks:
                all_chunks.append(pause)
            all_chunks.append(wav)
            ref_texts.append(norm_text)

    if not all_chunks:
        raise ValueError("No audio generated.")

    full_wav = np.concatenate(all_chunks)
    full_wav = np.array(normalize_peak(full_wav.tolist(), target_peak=0.92), dtype=np.float32)
    write_wav(args.output, full_wav, sample_rate=sr)
    print(f"Saved 44.1 kHz Khmer WAV ({len(full_wav) / sr:.2f}s, {sr} Hz) -> {args.output}")

    if args.verify_asr:
        from eval_with_asr import check_tts_wav

        check_tts_wav(args.output, " ".join(ref_texts))


if __name__ == "__main__":
    main()
