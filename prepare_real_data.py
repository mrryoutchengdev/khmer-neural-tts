#!/usr/bin/env python3
"""Download and prepare real open-license Khmer speech datasets for TTS training.

Supported sources:
  1. openslr42  : Google OpenSLR SLR42 (km_kh_male.zip, CC BY-SA 4.0)
                  High-quality Khmer male TTS speech (~2,906 utterances) -> maps to 'lyheng'
  2. fleurs     : Google FLEURS km_kh on Hugging Face (CC BY 4.0)
                  ~7.0h read Khmer speech with male (0) -> 'lyheng' & female (1) -> 'lyhour'
  3. km_corpus  : seanghay/km-speech-corpus on Hugging Face (CC BY 4.0)
                  ~10.4h Khmer speech (14,838 utterances)
  4. both       : Prepare both OpenSLR42 (male) and FLEURS km_kh (male + female) together

Output layout (compatible with khmer_neural_tts.dataset_tools):
  output_dir/
    metadata.csv   (utt_id|speaker|raw_text)
    wavs/*.wav     (22050 Hz mono PCM16, trimmed & peak-normalized)
"""

from __future__ import annotations

import argparse
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import List, Optional

from khmer_neural_tts.audio import (
    normalize_peak,
    read_wav,
    resample_linear,
    trim_silence,
    write_wav,
)


OPENSLR42_URLS = [
    "https://www.openslr.org/resources/42/km_kh_male.zip",
    "https://openslr.trmal.net/resources/42/km_kh_male.zip",
]


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("|", " ")).strip()


def _process_and_save_wav(
    samples: List[float],
    orig_sr: int,
    out_wav: Path,
    target_sr: int = 22050,
    min_dur: float = 0.5,
    max_dur: float = 15.0,
) -> Optional[float]:
    if orig_sr != target_sr:
        samples = resample_linear(samples, orig_sr, target_sr)
    samples = trim_silence(samples, threshold=0.012, margin=256)
    dur = len(samples) / target_sr if target_sr else 0.0
    if dur < min_dur or dur > max_dur:
        return None
    samples = normalize_peak(samples, target_peak=0.92)
    write_wav(out_wav, samples, sample_rate=target_sr)
    return dur


def _download_file(urls: List[str], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"Using cached archive: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    last_err = None
    for url in urls:
        try:
            print(f"Downloading {url} ...")
            urllib.request.urlretrieve(url, str(dest))
            print(f"Saved -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
            return
        except Exception as exc:
            last_err = exc
            print(f"Mirror failed ({url}): {exc}")
    raise RuntimeError(f"Failed to download from all mirrors: {last_err}")


def prepare_openslr42(
    raw_dir: Path,
    output_dir: Path,
    target_sr: int = 22050,
    max_items: Optional[int] = None,
    speaker_filter: Optional[str] = None,
    speaker_key: str = "lyheng",
    min_dur: float = 0.5,
    max_dur: float = 15.0,
) -> List[str]:
    """Download OpenSLR SLR42 (km_kh_male.zip) and convert to metadata rows."""
    zip_path = raw_dir / "km_kh_male.zip"
    extract_dir = raw_dir / "openslr42"
    _download_file(OPENSLR42_URLS, zip_path)

    if not extract_dir.exists() or not any(extract_dir.rglob("line_index.tsv")):
        print(f"Extracting {zip_path} ...")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    tsv_files = list(extract_dir.rglob("line_index.tsv"))
    if not tsv_files:
        raise FileNotFoundError(f"line_index.tsv not found inside {extract_dir}")
    tsv_path = tsv_files[0]

    # Map stem -> wav path quickly
    wav_map = {p.stem: p for p in extract_dir.rglob("*.wav")}
    wavs_out = output_dir / "wavs"
    wavs_out.mkdir(parents=True, exist_ok=True)

    rows: List[str] = []
    spk_counter: Counter[str] = Counter()
    total_sec = 0.0

    for line in tsv_path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        file_id, raw_text = parts[0].strip(), _clean_text(parts[1])
        if not file_id or not raw_text:
            continue

        # OpenSLR42 filename format: khm_0308_0011865648 -> speaker prefix khm_0308
        m = re.match(r"^(khm_\d+)", file_id)
        orig_spk = m.group(1) if m else "unknown"
        if speaker_filter and orig_spk != speaker_filter:
            continue

        src_wav = wav_map.get(file_id)
        if not src_wav:
            continue

        try:
            samples, sr = read_wav(src_wav)
        except Exception:
            continue

        utt_id = f"slr42_{file_id}"
        dur = _process_and_save_wav(
            samples, sr, wavs_out / f"{utt_id}.wav",
            target_sr=target_sr, min_dur=min_dur, max_dur=max_dur,
        )
        if dur is None:
            continue

        rows.append(f"{utt_id}|{speaker_key}|{raw_text}")
        spk_counter[orig_spk] += 1
        total_sec += dur
        if max_items and len(rows) >= max_items:
            break

    print(
        f"[OpenSLR SLR42] Prepared {len(rows)} utterances "
        f"({total_sec / 60:.1f} min) -> speaker '{speaker_key}'. "
        f"Top original speaker IDs: {spk_counter.most_common(5)}"
    )
    return rows


def _extract_hf_audio(audio_obj) -> tuple[List[float], int]:
    arr = audio_obj["array"]
    sr = int(audio_obj["sampling_rate"])
    # Support both numpy arrays and plain Python sequences
    samples = arr.tolist() if hasattr(arr, "tolist") else list(arr)
    # Handle stereo if ever encountered
    if samples and isinstance(samples[0], (list, tuple)):
        samples = [sum(frame) / len(frame) for frame in samples]
    return [float(x) for x in samples], sr


def prepare_fleurs(
    output_dir: Path,
    split: str = "train",
    target_sr: int = 22050,
    max_items: Optional[int] = None,
    min_dur: float = 0.5,
    max_dur: float = 15.0,
) -> List[str]:
    """Download Google FLEURS km_kh via Hugging Face datasets (male->lyheng, female->lyhour)."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face 'datasets' package required. Run: pip install -r requirements-data.txt"
        ) from exc

    print(f"Loading google/fleurs (km_kh, split={split}) from Hugging Face ...")
    ds = load_dataset("google/fleurs", "km_kh", split=split)

    wavs_out = output_dir / "wavs"
    wavs_out.mkdir(parents=True, exist_ok=True)
    rows: List[str] = []
    counts: Counter[str] = Counter()
    total_sec = 0.0

    for idx, item in enumerate(ds):
        text = _clean_text(item.get("raw_transcription") or item.get("transcription") or "")
        if not text:
            continue
        # FLEURS gender: 0 = male, 1 = female
        gender = item.get("gender")
        speaker_key = "lyhour" if gender == 1 else "lyheng"
        samples, sr = _extract_hf_audio(item["audio"])

        utt_id = f"fleurs_{split}_{idx:05d}"
        dur = _process_and_save_wav(
            samples, sr, wavs_out / f"{utt_id}.wav",
            target_sr=target_sr, min_dur=min_dur, max_dur=max_dur,
        )
        if dur is None:
            continue

        rows.append(f"{utt_id}|{speaker_key}|{text}")
        counts[speaker_key] += 1
        total_sec += dur
        if max_items and len(rows) >= max_items:
            break

    print(
        f"[FLEURS km_kh] Prepared {len(rows)} utterances ({total_sec / 60:.1f} min) "
        f"| counts={dict(counts)}"
    )
    return rows


def prepare_km_corpus(
    output_dir: Path,
    split: str = "train",
    target_sr: int = 22050,
    max_items: Optional[int] = None,
    speaker_key: str = "lyheng",
    min_dur: float = 0.5,
    max_dur: float = 15.0,
) -> List[str]:
    """Download seanghay/km-speech-corpus (~10.4h, CC BY 4.0) from Hugging Face."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face 'datasets' package required. Run: pip install -r requirements-data.txt"
        ) from exc

    print(f"Loading seanghay/km-speech-corpus (split={split}) from Hugging Face ...")
    ds = load_dataset("seanghay/km-speech-corpus", split=split)

    wavs_out = output_dir / "wavs"
    wavs_out.mkdir(parents=True, exist_ok=True)
    rows: List[str] = []
    total_sec = 0.0

    for idx, item in enumerate(ds):
        text = _clean_text(
            item.get("sentence")
            or item.get("transcription")
            or item.get("text")
            or ""
        )
        audio = item.get("audio")
        if not text or audio is None:
            continue
        samples, sr = _extract_hf_audio(audio)

        utt_id = f"kmcorpus_{idx:05d}"
        dur = _process_and_save_wav(
            samples, sr, wavs_out / f"{utt_id}.wav",
            target_sr=target_sr, min_dur=min_dur, max_dur=max_dur,
        )
        if dur is None:
            continue

        rows.append(f"{utt_id}|{speaker_key}|{text}")
        total_sec += dur
        if max_items and len(rows) >= max_items:
            break

    print(f"[km-speech-corpus] Prepared {len(rows)} utterances ({total_sec / 60:.1f} min) -> '{speaker_key}'")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare real open-license Khmer speech datasets")
    parser.add_argument(
        "--source",
        choices=["openslr42", "fleurs", "km_corpus", "both"],
        default="both",
        help="Dataset source to download (default: both = OpenSLR42 + FLEURS km_kh)",
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="Cache dir for downloaded archives")
    parser.add_argument("--output-dir", type=Path, default=Path("data/khmer_real"), help="Output dataset dir")
    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument("--max-items", type=int, default=None, help="Limit utterances per source (for fast tests)")
    parser.add_argument("--slr42-speaker", default=None, help="Optional single OpenSLR42 speaker prefix (e.g. khm_0308)")
    parser.add_argument("--min-dur", type=float, default=0.5)
    parser.add_argument("--max-dur", type=float, default=15.0)
    args = parser.parse_args()

    all_rows: List[str] = []
    if args.source in ("openslr42", "both"):
        all_rows.extend(
            prepare_openslr42(
                raw_dir=args.raw_dir,
                output_dir=args.output_dir,
                target_sr=args.sample_rate,
                max_items=args.max_items,
                speaker_filter=args.slr42_speaker,
                speaker_key="lyheng",
                min_dur=args.min_dur,
                max_dur=args.max_dur,
            )
        )
    if args.source in ("fleurs", "both"):
        all_rows.extend(
            prepare_fleurs(
                output_dir=args.output_dir,
                split="train",
                target_sr=args.sample_rate,
                max_items=args.max_items,
                min_dur=args.min_dur,
                max_dur=args.max_dur,
            )
        )
    if args.source == "km_corpus":
        all_rows.extend(
            prepare_km_corpus(
                output_dir=args.output_dir,
                split="train",
                target_sr=args.sample_rate,
                max_items=args.max_items,
                speaker_key="lyheng",
                min_dur=args.min_dur,
                max_dur=args.max_dur,
            )
        )

    if not all_rows:
        raise RuntimeError("No utterances were prepared.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.output_dir / "metadata.csv"
    meta_path.write_text("\n".join(all_rows) + "\n", encoding="utf-8")
    print(f"\nDONE! Wrote {len(all_rows)} rows to {meta_path}")
    print(
        f"Next step:\n"
        f"  python3 -m khmer_neural_tts.dataset_tools --dataset-dir {args.output_dir} --output-dir data/prepared_real\n"
        f"  python3 train.py --data-dir data/prepared_real --preset base --epochs 150 --batch-size 16 --output-dir runs/lyheng_lyhour_real"
    )


if __name__ == "__main__":
    main()
