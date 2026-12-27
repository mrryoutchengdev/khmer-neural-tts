#!/usr/bin/env python3
"""Khmer TTS quality checker & dataset filter using mrryoutchengdev/khmer-asr-small.

Note: mrryoutchengdev/khmer-asr-small is an ASR (Speech -> Text) Zipformer-Transducer
model (Apache-2.0). While it cannot synthesize speech, it is ideal for:
  1. Measuring how clearly a TTS WAV file is pronounced (round-trip CER %)
  2. Filtering noisy or mis-transcribed clips from a Khmer TTS training dataset
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

from khmer_neural_tts.text_norm import normalize_khmer_text


def _strip_spaces(text: str) -> str:
    return re.sub(r"[\s\u200b\u200c\u200d។៕!?.,;:]+", "", text or "")


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (CER) via Levenshtein distance on Khmer characters."""
    ref = _strip_spaces(normalize_khmer_text(reference, keep_pauses=False))
    hyp = _strip_spaces(normalize_khmer_text(hypothesis, keep_pauses=False))
    if not ref:
        return 0.0 if not hyp else 1.0
    m, n = len(ref), len(hyp)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        rc = ref[i - 1]
        for j in range(1, n + 1):
            cost = 0 if rc == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n] / m


def _load_asr(model_id: str = "mrryoutchengdev/khmer-asr-small"):
    try:
        from khmer_asr import KhmerASR  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Package 'khmer-asr' is required. Run: pip install khmer-asr"
        ) from exc
    return KhmerASR(model_id) if model_id else KhmerASR()


def check_tts_wav(wav_path: Path, expected_text: str, model_id: str = "mrryoutchengdev/khmer-asr-small") -> Dict:
    """Transcribe a synthesized WAV and print its Khmer CER clarity score."""
    asr = _load_asr(model_id)
    hyp = asr.transcribe(str(wav_path)).text
    cer = compute_cer(expected_text, hyp)
    result = {
        "wav": str(wav_path),
        "expected": expected_text,
        "heard_by_asr": hyp,
        "cer_percent": round(cer * 100.0, 2),
        "quality": "ល្អណាស់" if cer <= 0.08 else ("មធ្យម" if cer <= 0.20 else "មិនទាន់ច្បាស់"),
    }
    print("\n--- លទ្ធផលពិនិត្យសំឡេង (mrryoutchengdev/khmer-asr-small) ---")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def filter_dataset(
    dataset_dir: Path,
    output_metadata: Path,
    max_cer: float = 0.15,
    model_id: str = "mrryoutchengdev/khmer-asr-small",
) -> None:
    """Keep only dataset rows whose ASR transcript matches metadata.csv within max_cer."""
    meta_path = dataset_dir / "metadata.csv"
    wavs_dir = dataset_dir / "wavs"
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata.csv not found in {dataset_dir}")

    asr = _load_asr(model_id)
    kept: List[str] = []
    dropped = 0

    for line in meta_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        parts = [p.strip() for p in raw.split("|")]
        if len(parts) < 2:
            dropped += 1
            continue
        utt_id = parts[0]
        text = parts[2] if len(parts) >= 3 else parts[1]
        wav_path = wavs_dir / (utt_id if utt_id.endswith(".wav") else f"{utt_id}.wav")
        if not wav_path.exists():
            dropped += 1
            continue
        hyp = asr.transcribe(str(wav_path)).text
        cer = compute_cer(text, hyp)
        if cer <= max_cer:
            kept.append(raw)
        else:
            dropped += 1
            print(f"[DROP] {utt_id} CER={cer*100:.1f}% | ref='{text[:40]}' vs asr='{hyp[:40]}'")

    output_metadata.parent.mkdir(parents=True, exist_ok=True)
    output_metadata.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    print(f"Filtered dataset: kept={len(kept)}, dropped={dropped}, max_cer={max_cer*100:.0f}% -> {output_metadata}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Khmer TTS or filter datasets with mrryoutchengdev/khmer-asr-small")
    parser.add_argument("--model", default="mrryoutchengdev/khmer-asr-small")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser("eval", help="Score clarity of a generated WAV against expected Khmer text")
    p_eval.add_argument("--wav", type=Path, required=True)
    p_eval.add_argument("--text", required=True)

    p_filt = sub.add_parser("filter", help="Drop noisy/misaligned clips from dataset_dir/metadata.csv")
    p_filt.add_argument("--dataset-dir", type=Path, required=True)
    p_filt.add_argument("--output-meta", type=Path, default=Path("data/khmer_clean/metadata.csv"))
    p_filt.add_argument("--max-cer", type=float, default=0.15)

    args = parser.parse_args()
    if args.cmd == "eval":
        check_tts_wav(args.wav, args.text, model_id=args.model)
    else:
        filter_dataset(args.dataset_dir, args.output_meta, max_cer=args.max_cer, model_id=args.model)


if __name__ == "__main__":
    main()
