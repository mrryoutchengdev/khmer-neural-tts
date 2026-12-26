"""Dataset validation, manifest builder, and train/val splitter for Khmer Neural TTS.

Expects an LJSpeech-style layout:
    dataset_dir/
      metadata.csv    (utt_id|raw_text   or   utt_id|raw_text|normalized_text)
      wavs/
        utt_0001.wav
        ...
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List

from .audio import get_wav_info
from .g2p import KhmerG2P
from .text_norm import normalize_khmer_text
from .tokenizer import PhonemeTokenizer


def build_manifests(
    dataset_dir: Path,
    output_dir: Path,
    val_ratio: float = 0.1,
    min_dur: float = 0.3,
    max_dur: float = 15.0,
    seed: int = 42,
    lexicon_path: Path | None = None,
) -> Dict:
    metadata_path = dataset_dir / "metadata.csv"
    wavs_dir = dataset_dir / "wavs"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.csv not found in {dataset_dir}")
    if not wavs_dir.exists():
        raise FileNotFoundError(f"wavs/ directory not found in {dataset_dir}")

    g2p = KhmerG2P(lexicon_path=lexicon_path)
    tokenizer = PhonemeTokenizer()

    records: List[Dict] = []
    skipped: List[Dict] = []
    phoneme_counts: Counter[str] = Counter()
    total_dur = 0.0
    sample_rates: Counter[int] = Counter()

    lines = metadata_path.read_text(encoding="utf-8").splitlines()
    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 2:
            skipped.append({"line": line_no, "reason": "malformed_row"})
            continue

        utt_id = parts[0]
        raw_text = parts[1]
        norm_text = parts[2] if len(parts) >= 3 and parts[2] else normalize_khmer_text(raw_text)

        wav_path = wavs_dir / (utt_id if utt_id.endswith(".wav") else f"{utt_id}.wav")
        if not wav_path.exists():
            skipped.append({"utt_id": utt_id, "reason": "missing_wav"})
            continue

        info = get_wav_info(wav_path)
        dur = info["duration_sec"]
        if dur < min_dur or dur > max_dur:
            skipped.append({"utt_id": utt_id, "reason": f"duration_out_of_range({dur}s)"})
            continue

        phonemes = g2p.text_to_phonemes(norm_text, normalize=False, add_boundary_tokens=True)
        if len(phonemes) <= 2:
            skipped.append({"utt_id": utt_id, "reason": "empty_phonemes"})
            continue

        # Track phoneme frequencies & extend vocab if any unseen token appears
        tokenizer.extend(phonemes)
        token_ids = tokenizer.encode(phonemes)
        phoneme_counts.update(phonemes)
        sample_rates[info["sample_rate"]] += 1
        total_dur += dur

        records.append({
            "utt_id": utt_id,
            "wav_path": str(wav_path.resolve()),
            "raw_text": raw_text,
            "normalized_text": norm_text,
            "phonemes": phonemes,
            "token_ids": token_ids,
            "duration_sec": dur,
            "sample_rate": info["sample_rate"],
        })

    if not records:
        raise RuntimeError("No valid utterances found in dataset!")

    rng = random.Random(seed)
    rng.shuffle(records)
    n_val = max(1, int(round(len(records) * val_ratio))) if len(records) >= 4 else 0
    val_records = records[:n_val]
    train_records = records[n_val:] if n_val else records

    output_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = output_dir / "vocab.json"
    tokenizer.save(vocab_path)

    def _write_jsonl(path: Path, items: List[Dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    _write_jsonl(output_dir / "train.jsonl", train_records)
    _write_jsonl(output_dir / "val.jsonl", val_records)

    report = {
        "total_valid": len(records),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "skipped_count": len(skipped),
        "skipped_samples": skipped[:10],
        "total_duration_sec": round(total_dur, 2),
        "total_duration_min": round(total_dur / 60.0, 2),
        "avg_duration_sec": round(total_dur / len(records), 2),
        "sample_rates": dict(sample_rates),
        "vocab_size": len(tokenizer),
        "unique_phonemes_seen": len(phoneme_counts),
        "top_phonemes": phoneme_counts.most_common(12),
        "vocab_path": str(vocab_path),
    }
    (output_dir / "dataset_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Khmer TTS dataset and build train/val manifests")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Folder containing metadata.csv and wavs/")
    parser.add_argument("--output-dir", type=Path, default=Path("data/prepared"), help="Output folder for manifests & vocab")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--min-dur", type=float, default=0.3)
    parser.add_argument("--max-dur", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lexicon", type=Path, default=None, help="Optional extra Khmer lexicon JSON")
    args = parser.parse_args()

    report = build_manifests(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        min_dur=args.min_dur,
        max_dur=args.max_dur,
        seed=args.seed,
        lexicon_path=args.lexicon,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
