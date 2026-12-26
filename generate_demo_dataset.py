#!/usr/bin/env python3
"""Generate a small synthetic Khmer TTS demo dataset for smoke-testing the pipeline.

Creates valid 22050 Hz mono PCM16 WAV files (harmonic vowel-like tones modulated per
phoneme syllable) plus an LJSpeech-style metadata.csv so users can test dataset prep
and training immediately without downloading a large speech corpus first.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from khmer_neural_tts.audio import write_wav
from khmer_neural_tts.g2p import KhmerG2P

DEMO_SENTENCES = [
    ("km_0001", "សួស្តី! សូមស្វាគមន៍មកកាន់ប្រទេសកម្ពុជា។"),
    ("km_0002", "ខ្ញុំកំពុងបង្ហាត់ប្រព័ន្ធអក្សរទៅសំឡេងភាសាខ្មែរ។"),
    ("km_0003", "ថ្ងៃនេះអាកាសធាតុនៅភ្នំពេញល្អណាស់ សីតុណ្ហភាព ៣០ អង្សាសេ។"),
    ("km_0004", "លេខខ្មែរ៖ ១ ២ ៣ ៤ ៥ ៦ ៧ ៨ ៩ ១០។"),
    ("km_0005", "អរគុណច្រើនសម្រាប់ការគាំទ្រភាសាខ្មែរ។"),
    ("km_0006", "ការរៀនសូត្រជាគ្រឹះដ៏សំខាន់សម្រាប់អនាគត។"),
    ("km_0007", "សូមអានអត្ថបទនេះយឺតៗ ដើម្បីឱ្យច្បាស់។"),
    ("km_0008", "តម្លៃសៀវភៅនេះគឺ ២៥០០០ រៀល ឬ ៦.២៥ ដុល្លារ។"),
    ("km_0009", "យើងអាចបង្កើតម៉ូដែល AI ដោយខ្លួនឯងចាប់ពីសូន្យ។"),
    ("km_0010", "ម៉ោង ៨ ព្រឹក យើងចាប់ផ្តើមប្រជុំការងារ។"),
    ("km_0011", "កូនសិស្សខិតខំរៀនសូត្រ និងស្តាប់គ្រូបង្រៀន។"),
    ("km_0012", "ភាសាខ្មែរមានសំឡេងអ និងសំឡេងអ៊ យ៉ាងពិសេស។"),
]


def _synthesize_dummy_wave(n_phonemes: int, sample_rate: int = 22050, seed: int = 0) -> list[float]:
    dur_sec = max(0.9, min(4.2, n_phonemes * 0.085))
    n_samples = int(dur_sec * sample_rate)
    base_f0 = 155.0 + (seed % 5) * 14.0
    samples: list[float] = []
    for i in range(n_samples):
        t = i / sample_rate
        # Gentle syllable envelope + pitch contour
        syll_env = 0.55 + 0.45 * math.sin(2.0 * math.pi * (3.2 + (seed % 3) * 0.4) * t)
        fade_in = min(1.0, t / 0.06)
        fade_out = min(1.0, (dur_sec - t) / 0.08)
        f0 = base_f0 + 18.0 * math.sin(2.0 * math.pi * 0.7 * t + seed)
        val = (
            0.48 * math.sin(2.0 * math.pi * f0 * t)
            + 0.25 * math.sin(2.0 * math.pi * f0 * 2.0 * t)
            + 0.14 * math.sin(2.0 * math.pi * f0 * 3.0 * t)
        ) * syll_env * fade_in * fade_out * 0.65
        samples.append(val)
    return samples


def generate_demo(output_dir: Path, sample_rate: int = 22050) -> None:
    wavs_dir = output_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    g2p = KhmerG2P()
    lines: list[str] = []

    for idx, (utt_id, text) in enumerate(DEMO_SENTENCES):
        phonemes = g2p.text_to_phonemes(text)
        wav = _synthesize_dummy_wave(len(phonemes), sample_rate=sample_rate, seed=idx)
        write_wav(wavs_dir / f"{utt_id}.wav", wav, sample_rate=sample_rate)
        lines.append(f"{utt_id}|{text}")

    (output_dir / "metadata.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {len(DEMO_SENTENCES)} demo utterances in {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create synthetic Khmer TTS demo dataset")
    parser.add_argument("--output-dir", type=Path, default=Path("data/demo_khmer"))
    parser.add_argument("--sample-rate", type=int, default=22050)
    args = parser.parse_args()
    generate_demo(args.output_dir, args.sample_rate)


if __name__ == "__main__":
    main()
