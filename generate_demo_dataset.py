#!/usr/bin/env python3
"""Generate a multi-speaker synthetic Khmer TTS demo dataset (Lyheng & Lyhour).

Creates valid 22050 Hz mono PCM16 WAV files using distinct acoustic profiles
loaded from speakers.json:
  - lyheng (លីហេង, ប្រុស): lower warm male F0 (~128 Hz)
  - lyhour (លីហួរ, ស្រី): brighter clear female F0 (~218 Hz, Sreymom-inspired pacing)

NOTE: These synthetic harmonic waveforms are strictly for smoke-testing the
multi-speaker dataset/training pipeline end-to-end. Replace with real recorded
Khmer speech WAVs for natural human voices.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from khmer_neural_tts.audio import write_wav
from khmer_neural_tts.g2p import KhmerG2P

DEMO_SENTENCES = [
    ("សួស្តី! សូមស្វាគមន៍មកកាន់ប្រទេសកម្ពុជា។"),
    ("ខ្ញុំកំពុងបង្ហាត់ប្រព័ន្ធអក្សរទៅសំឡេងភាសាខ្មែរ។"),
    ("ថ្ងៃនេះអាកាសធាតុនៅភ្នំពេញល្អណាស់ សីតុណ្ហភាព ៣០ អង្សាសេ។"),
    ("លេខខ្មែរ៖ ១ ២ ៣ ៤ ៥ ៦ ៧ ៨ ៩ ១០។"),
    ("អរគុណច្រើនសម្រាប់ការគាំទ្រភាសាខ្មែរ។"),
    ("ការរៀនសូត្រជាគ្រឹះដ៏សំខាន់សម្រាប់អនាគត។"),
    ("សូមអានអត្ថបទនេះយឺតៗ ដើម្បីឱ្យច្បាស់។"),
    ("តម្លៃសៀវភៅនេះគឺ ២៥០០០ រៀល ឬ ៦.២៥ ដុល្លារ។"),
    ("យើងអាចបង្កើតម៉ូដែល AI ដោយខ្លួនឯងចាប់ពីសូន្យ។"),
    ("ម៉ោង ៨ ព្រឹក យើងចាប់ផ្តើមប្រជុំការងារ។"),
    ("កូនសិស្សខិតខំរៀនសូត្រ និងស្តាប់គ្រូបង្រៀន។"),
    ("ភាសាខ្មែរមានសំឡេងអ និងសំឡេងអ៊ យ៉ាងពិសេស។"),
]


def _synthesize_speaker_wave(
    n_phonemes: int,
    base_f0: float,
    pitch_range: float,
    formant_tilt: float,
    speed: float = 1.0,
    sample_rate: int = 22050,
    seed: int = 0,
) -> list[float]:
    dur_sec = max(0.9, min(4.6, (n_phonemes * 0.085) / max(0.5, speed)))
    n_samples = int(dur_sec * sample_rate)
    samples: list[float] = []
    syll_hz = 3.1 + (seed % 3) * 0.35
    for i in range(n_samples):
        t = i / sample_rate
        syll_env = 0.52 + 0.48 * math.sin(2.0 * math.pi * syll_hz * t)
        fade_in = min(1.0, t / 0.05)
        fade_out = min(1.0, (dur_sec - t) / 0.07)
        # Gentle declination contour inspired by calm clear Khmer narration
        declination = 1.0 - 0.08 * (t / dur_sec)
        f0 = base_f0 * declination + pitch_range * 0.6 * math.sin(2.0 * math.pi * 0.65 * t + seed)
        h1 = 0.50
        h2 = 0.24 * formant_tilt
        h3 = 0.13 * (formant_tilt ** 1.15)
        h4 = 0.06 * max(0.5, formant_tilt)
        val = (
            h1 * math.sin(2.0 * math.pi * f0 * t)
            + h2 * math.sin(2.0 * math.pi * f0 * 2.0 * t)
            + h3 * math.sin(2.0 * math.pi * f0 * 3.0 * t)
            + h4 * math.sin(2.0 * math.pi * f0 * 4.0 * t)
        ) * syll_env * fade_in * fade_out * 0.58
        samples.append(val)
    return samples


def generate_demo(
    output_dir: Path,
    speakers_path: Path = Path("speakers.json"),
    sample_rate: int = 22050,
) -> None:
    wavs_dir = output_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    g2p = KhmerG2P()

    speakers_cfg = json.loads(speakers_path.read_text(encoding="utf-8"))
    speakers = speakers_cfg["speakers"]

    lines: list[str] = []
    count = 0
    for spk in speakers:
        key = spk["key"]
        for idx, text in enumerate(DEMO_SENTENCES):
            count += 1
            utt_id = f"{key}_{idx + 1:04d}"
            phonemes = g2p.text_to_phonemes(text)
            wav = _synthesize_speaker_wave(
                n_phonemes=len(phonemes),
                base_f0=float(spk.get("demo_base_f0_hz", 165.0)),
                pitch_range=float(spk.get("demo_pitch_range_hz", 18.0)),
                formant_tilt=float(spk.get("demo_formant_tilt", 1.0)),
                speed=float(spk.get("default_speed", 1.0)),
                sample_rate=sample_rate,
                seed=idx + spk["id"] * 7,
            )
            write_wav(wavs_dir / f"{utt_id}.wav", wav, sample_rate=sample_rate)
            lines.append(f"{utt_id}|{key}|{text}")

    (output_dir / "metadata.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    names = ", ".join(f"{s['name_km']} ({s['key']})" for s in speakers)
    print(f"Generated {count} demo utterances for [{names}] in {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create multi-speaker synthetic Khmer TTS demo dataset")
    parser.add_argument("--output-dir", type=Path, default=Path("data/demo_khmer"))
    parser.add_argument("--speakers", type=Path, default=Path("speakers.json"))
    parser.add_argument("--sample-rate", type=int, default=22050)
    args = parser.parse_args()
    generate_demo(args.output_dir, args.speakers, args.sample_rate)


if __name__ == "__main__":
    main()
