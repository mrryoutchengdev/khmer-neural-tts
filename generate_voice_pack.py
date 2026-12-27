#!/usr/bin/env python3
"""Generate a clean multi-voice Khmer TTS training dataset (Lyheng & Lyhour family)
using Apache-2.0 VoxPocket-TTS-Khmer + automatic mrryoutchengdev/khmer-asr-small QC.

Creates an LJSpeech-style multi-speaker dataset ready for:
  dataset_tools.py -> afk_trainer.py (train_vits.py)

All voices in speakers.json are supported:
  lyheng (ប្រុស), lyhour (ស្រី), lyheng_deep (ធ្ងន់), lyheng_elder (ចាស់),
  lyheng_young (ថ្មី/ក្មេង), lyhour_mature (ស្រីចាស់ទុំ), lyhour_soft (ស្រទន់),
  lyhour_news (ព័ត៌មាន)

Note: Uses Apache-2.0 muyleanging/VoxPocket-TTS-Khmer as an open teacher model
and filters every generated clip with mrryoutchengdev/khmer-asr-small (Apache-2.0).
Resumable: skips clips that already exist on disk!
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np

from eval_with_asr import compute_cer
from khmer_neural_tts.audio import normalize_peak, resample_linear, trim_silence, write_wav
from khmer_neural_tts.text_norm import normalize_khmer_text


def load_speakers(speakers_path: Path) -> List[Dict]:
    raw = json.loads(speakers_path.read_text(encoding="utf-8"))
    return raw.get("speakers", []) if isinstance(raw, dict) else raw


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multi-voice Khmer dataset (Lyheng & Lyhour family)")
    parser.add_argument("--corpus", type=Path, default=Path("corpus_khmer.txt"), help="UTF-8 text file (1 sentence per line)")
    parser.add_argument("--speakers-file", type=Path, default=Path("speakers.json"))
    parser.add_argument("--voices", default="all", help="'all' or comma-separated keys e.g. lyheng,lyhour,lyheng_deep")
    parser.add_argument("--output-dir", type=Path, default=Path("data/voice_pack"))
    parser.add_argument("--model", default="muyleanging/VoxPocket-TTS-Khmer")
    parser.add_argument("--target-sr", type=int, default=22050)
    parser.add_argument("--max-sentences", type=int, default=0, help="0 = use all lines in corpus")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--cfg", type=float, default=2.0)
    parser.add_argument("--verify-asr", action="store_true", help="Filter generated clips with mrryoutchengdev/khmer-asr-small")
    parser.add_argument("--max-cer", type=float, default=0.14, help="Drop synthetic clips with CER above this ratio")
    parser.add_argument("--asr-model", default="mrryoutchengdev/khmer-asr-small")
    args = parser.parse_args()

    all_speakers = load_speakers(args.speakers_file)
    if args.voices.strip().lower() == "all":
        selected = all_speakers
    else:
        wanted = {v.strip().lower() for v in args.voices.split(",") if v.strip()}
        selected = [s for s in all_speakers if s["key"].lower() in wanted or s.get("name_km", "") in wanted]
        if not selected:
            avail = ", ".join(s["key"] for s in all_speakers)
            raise ValueError(f"No matching voices in '{args.voices}'. Available: {avail}")

    sentences = [ln.strip() for ln in args.corpus.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.max_sentences > 0:
        sentences = sentences[: args.max_sentences]
    if not sentences:
        raise ValueError(f"Empty corpus: {args.corpus}")

    wavs_dir = args.output_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.output_dir / "metadata.csv"

    # Load VoxPocket teacher model
    from voxcpm.core import VoxCPM  # type: ignore

    print(f"Loading teacher model '{args.model}' ...")
    model = VoxCPM.from_pretrained(hf_model_id=args.model, load_denoiser=False)
    model_sr = int(model.tts_model.sample_rate)

    asr = None
    if args.verify_asr:
        from khmer_asr import KhmerASR  # type: ignore

        print(f"Loading ASR filter '{args.asr_model}' ...")
        asr = KhmerASR(args.asr_model)

    rows: List[str] = []
    # Preserve existing rows for resumability
    existing_ids = set()
    if meta_path.exists():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and "|" in line:
                rows.append(line)
                existing_ids.add(line.split("|", 1)[0])

    kept_by_spk: Counter[str] = Counter()
    dropped = 0
    total_planned = len(selected) * len(sentences)
    done = 0

    for spk in selected:
        key = spk["key"]
        desc = spk.get("voice_desc", "A clear and natural Khmer narration voice")
        print(f"\n=== Voice: {spk.get('name_km', key)} ({key}, {spk.get('gender_km', '')}) ===")
        for idx, raw_sent in enumerate(sentences, start=1):
            done += 1
            utt_id = f"{key}_{idx:04d}"
            wav_path = wavs_dir / f"{utt_id}.wav"
            if utt_id in existing_ids and wav_path.exists():
                kept_by_spk[key] += 1
                continue

            clean = normalize_khmer_text(raw_sent, keep_pauses=False)
            if not clean:
                continue

            prompt = f"({desc}){clean}"
            wav = model.generate(text=prompt, cfg_value=args.cfg, inference_timesteps=args.steps)
            arr = np.asarray(wav, dtype=np.float32).squeeze().tolist()
            if model_sr != args.target_sr:
                arr = resample_linear(arr, model_sr, args.target_sr)
            arr = normalize_peak(trim_silence(arr, threshold=0.01, margin=512), target_peak=0.92)
            dur = len(arr) / args.target_sr
            if dur < 0.6 or dur > 15.0:
                dropped += 1
                continue

            write_wav(wav_path, arr, sample_rate=args.target_sr)

            if asr is not None:
                hyp = asr.transcribe(str(wav_path)).text
                cer = compute_cer(clean, hyp)
                if cer > args.max_cer:
                    print(f"  [DROP {done}/{total_planned}] {utt_id} CER={cer*100:.1f}%")
                    wav_path.unlink(missing_ok=True)
                    dropped += 1
                    continue
                print(f"  [KEEP {done}/{total_planned}] {utt_id} ({dur:.1f}s, CER={cer*100:.1f}%)", flush=True)
            else:
                print(f"  [KEEP {done}/{total_planned}] {utt_id} ({dur:.1f}s)", flush=True)

            line = f"{utt_id}|{key}|{raw_sent}"
            rows.append(line)
            existing_ids.add(utt_id)
            kept_by_spk[key] += 1
            # Flush metadata incrementally for safe Colab resume
            meta_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    meta_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    print("\n--- Voice Pack Complete ---")
    print(f"Kept per speaker: {dict(kept_by_spk)} | Dropped: {dropped}")
    print(f"Metadata: {meta_path}")
    print(
        f"Next:\n"
        f"  python3 -m khmer_neural_tts.dataset_tools --dataset-dir {args.output_dir} --output-dir data/prepared_voice_pack\n"
        f"  python3 afk_trainer.py --data-dir data/prepared_voice_pack --output-dir runs/vits_lyheng_lyhour --epochs 400 --batch-size 8 --fp16 --verify-asr --export-on-finish"
    )


if __name__ == "__main__":
    main()
