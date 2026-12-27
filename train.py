#!/usr/bin/env python3
"""Train the Khmer Neural TTS (FastSpeech-style, single or multi-speaker) model from scratch."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from khmer_neural_tts.audio import (
    compute_log_mel_np,
    normalize_peak,
    read_wav,
    resample_linear,
    trim_silence,
)
from khmer_neural_tts.model import (
    KhmerTTSModel,
    TTSModelConfig,
    estimate_heuristic_durations,
)
from khmer_neural_tts.tokenizer import PhonemeTokenizer


class KhmerTTSDataset(Dataset):
    def __init__(self, manifest_path: Path, audio_cfg: Dict):
        self.audio_cfg = audio_cfg
        self.items: List[Dict] = []
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                self.items.append(json.loads(line))
        if not self.items:
            raise ValueError(f"Empty manifest: {manifest_path}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict:
        rec = self.items[idx]
        target_sr = self.audio_cfg["sample_rate"]
        samples, sr = read_wav(Path(rec["wav_path"]))
        if sr != target_sr:
            samples = resample_linear(samples, sr, target_sr)
        samples = normalize_peak(trim_silence(samples))
        mel = compute_log_mel_np(
            samples,
            sample_rate=target_sr,
            n_fft=self.audio_cfg["n_fft"],
            hop_length=self.audio_cfg["hop_length"],
            win_length=self.audio_cfg["win_length"],
            n_mels=self.audio_cfg["n_mels"],
            fmin=self.audio_cfg["fmin"],
            fmax=self.audio_cfg["fmax"],
        )

        token_ids = rec["token_ids"]
        durations = rec.get("durations")
        if not durations or len(durations) != len(token_ids):
            durations = estimate_heuristic_durations(len(token_ids), mel.shape[0])

        return {
            "utt_id": rec["utt_id"],
            "speaker_id": int(rec.get("speaker_id", 0)),
            "token_ids": torch.tensor(token_ids, dtype=torch.long),
            "durations": torch.tensor(durations, dtype=torch.long),
            "mel": torch.from_numpy(mel),
        }


def collate_fn(batch: List[Dict]) -> Dict:
    B = len(batch)
    text_lengths = torch.tensor([x["token_ids"].size(0) for x in batch], dtype=torch.long)
    mel_lengths = torch.tensor([x["mel"].size(0) for x in batch], dtype=torch.long)
    speaker_ids = torch.tensor([x["speaker_id"] for x in batch], dtype=torch.long)
    max_t = int(text_lengths.max().item())
    max_m = int(mel_lengths.max().item())
    n_mels = batch[0]["mel"].size(1)

    token_ids = torch.zeros((B, max_t), dtype=torch.long)
    durations = torch.zeros((B, max_t), dtype=torch.long)
    mels = torch.zeros((B, max_m, n_mels), dtype=torch.float32)

    for i, x in enumerate(batch):
        t_len = x["token_ids"].size(0)
        m_len = x["mel"].size(0)
        token_ids[i, :t_len] = x["token_ids"]
        durations[i, :t_len] = x["durations"]
        mels[i, :m_len, :] = x["mel"]

    return {
        "token_ids": token_ids,
        "text_lengths": text_lengths,
        "durations": durations,
        "mels": mels,
        "mel_lengths": mel_lengths,
        "speaker_ids": speaker_ids,
    }


def compute_loss(outputs: Dict, target_mel: torch.Tensor, target_dur: torch.Tensor, dur_weight: float):
    mel_valid = ~outputs["mel_pad_mask"].unsqueeze(-1)
    denom_mel = mel_valid.sum().clamp(min=1) * target_mel.size(-1)
    mel_loss_before = (F.l1_loss(outputs["mel_before"], target_mel, reduction="none") * mel_valid).sum() / denom_mel
    mel_loss_after = (F.l1_loss(outputs["mel_after"], target_mel, reduction="none") * mel_valid).sum() / denom_mel

    text_valid = ~outputs["text_pad_mask"]
    log_dur_target = torch.log(target_dur.float() + 1.0)
    dur_loss = (
        F.mse_loss(outputs["log_dur_pred"], log_dur_target, reduction="none") * text_valid
    ).sum() / text_valid.sum().clamp(min=1)

    total = mel_loss_before + mel_loss_after + dur_weight * dur_loss
    return total, mel_loss_before.item(), mel_loss_after.item(), dur_loss.item()


def get_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Khmer Neural TTS acoustic model from scratch")
    parser.add_argument("--data-dir", type=Path, required=True, help="Prepared dir with train.jsonl, val.jsonl, vocab.json")
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--preset", choices=["tiny", "base"], default="tiny")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/khmer_tts"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    cfg_raw = json.loads(args.config.read_text(encoding="utf-8"))
    audio_cfg = cfg_raw["audio"]
    model_preset = cfg_raw["presets"][args.preset]
    train_cfg = cfg_raw["training"]

    epochs = args.epochs if args.epochs is not None else train_cfg["epochs"]
    batch_size = args.batch_size if args.batch_size is not None else train_cfg["batch_size"]
    base_lr = args.lr if args.lr is not None else train_cfg["learning_rate"]
    warmup_steps = train_cfg["warmup_steps"]
    grad_clip = train_cfg["grad_clip"]
    dur_weight = train_cfg["duration_loss_weight"]
    save_every = train_cfg["save_every"]

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    tokenizer = PhonemeTokenizer.load(args.data_dir / "vocab.json")
    speakers_path = args.data_dir / "speakers.json"
    speakers_meta: List[Dict] = []
    if speakers_path.exists():
        raw_spk = json.loads(speakers_path.read_text(encoding="utf-8"))
        speakers_meta = raw_spk.get("speakers", []) if isinstance(raw_spk, dict) else raw_spk

    max_spk_id = max((int(s["id"]) for s in speakers_meta), default=0)
    n_speakers = max(1, max_spk_id + 1) if len(speakers_meta) > 1 else 1

    model_cfg = TTSModelConfig(
        vocab_size=len(tokenizer),
        n_mels=audio_cfg["n_mels"],
        n_speakers=n_speakers,
        speaker_emb_dim=model_preset["d_model"] if n_speakers > 1 else 0,
        **model_preset,
    )
    model = KhmerTTSModel(model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.98), weight_decay=1e-4)

    train_ds = KhmerTTSDataset(args.data_dir / "train.jsonl", audio_cfg)
    val_path = args.data_dir / "val.jsonl"
    val_ds = KhmerTTSDataset(val_path, audio_cfg) if val_path.exists() and val_path.read_text().strip() else None

    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False, collate_fn=collate_fn) if val_ds else None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 1
    global_step = 0
    best_val = float("inf")
    history: List[Dict] = []

    if args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt.get("global_step", 0)
        best_val = ckpt.get("best_val", float("inf"))
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    total_steps = max(1, epochs * len(train_loader))
    spk_summary = ", ".join(f"{s.get('name_km', s.get('key'))} (id={s['id']})" for s in speakers_meta) or "single"
    print(f"Device: {device} | Preset: {args.preset} | Vocab: {len(tokenizer)} | Speakers: {n_speakers} [{spk_summary}]")
    print(f"Params: {model.count_parameters():,} | Train: {len(train_ds)} | Val: {len(val_ds) if val_ds else 0}")

    has_real_durations = any(bool(item.get("durations")) for item in train_ds.items)
    uses_demo_audio = any("demo_khmer" in str(item.get("wav_path", "")) for item in train_ds.items)
    if uses_demo_audio:
        print(
            "[WARNING] Dataset uses synthetic demo sine-wave WAVs (data/demo_khmer). "
            "Audio output will only hum/buzz ('ងឿងៗ') — use real Khmer speech data or tts_mms_vits.py."
        )
    if not has_real_durations:
        print(
            "[WARNING] No forced-alignment 'durations' found in train.jsonl. "
            "Using uniform heuristic alignment + Griffin-Lim can sound muffled ('ងឿងៗ'). "
            "For clear Khmer speech right now, run: python3 tts_mms_vits.py --text '...' "
            "(or add MFA alignments + a HiFi-GAN vocoder)."
        )

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        tr_total = tr_mel = tr_dur = 0.0

        for batch in train_loader:
            lr = get_lr(global_step, total_steps, base_lr, min(warmup_steps, max(1, total_steps // 10)))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            token_ids = batch["token_ids"].to(device)
            text_lengths = batch["text_lengths"].to(device)
            durations = batch["durations"].to(device)
            mels = batch["mels"].to(device)
            mel_lengths = batch["mel_lengths"].to(device)
            speaker_ids = batch["speaker_ids"].to(device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(token_ids, text_lengths, durations, mel_lengths, speaker_ids=speaker_ids)
            loss, mb, ma, dl = compute_loss(outputs, mels, durations, dur_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            tr_total += loss.item()
            tr_mel += ma
            tr_dur += dl
            global_step += 1

        n_batches = max(1, len(train_loader))
        metrics = {
            "epoch": epoch,
            "lr": round(optimizer.param_groups[0]["lr"], 7),
            "train_loss": round(tr_total / n_batches, 4),
            "train_mel_l1": round(tr_mel / n_batches, 4),
            "train_dur_mse": round(tr_dur / n_batches, 4),
            "elapsed_sec": round(time.time() - t0, 2),
        }

        val_loss = metrics["train_loss"]
        if val_loader:
            model.eval()
            vt = vm = vd = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    outputs = model(
                        batch["token_ids"].to(device),
                        batch["text_lengths"].to(device),
                        batch["durations"].to(device),
                        batch["mel_lengths"].to(device),
                        speaker_ids=batch["speaker_ids"].to(device),
                    )
                    l, _, ma, dl = compute_loss(
                        outputs,
                        batch["mels"].to(device),
                        batch["durations"].to(device),
                        dur_weight,
                    )
                    vt += l.item()
                    vm += ma
                    vd += dl
            nv = max(1, len(val_loader))
            val_loss = vt / nv
            metrics["val_loss"] = round(val_loss, 4)
            metrics["val_mel_l1"] = round(vm / nv, 4)
            metrics["val_dur_mse"] = round(vd / nv, 4)

        history.append(metrics)
        print(json.dumps(metrics, ensure_ascii=False))

        ckpt_payload = {
            "epoch": epoch,
            "global_step": global_step,
            "best_val": min(best_val, val_loss),
            "model_config": model_cfg.__dict__,
            "audio_config": audio_cfg,
            "vocab_symbols": tokenizer.symbols,
            "speakers": speakers_meta,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
        }
        torch.save(ckpt_payload, args.output_dir / "latest.pt")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(ckpt_payload, args.output_dir / "best.pt")
        if epoch % save_every == 0:
            torch.save(ckpt_payload, args.output_dir / f"epoch_{epoch:04d}.pt")

        (args.output_dir / "metrics.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
