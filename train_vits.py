#!/usr/bin/env python3
"""Train Khmer VITS (MAS + Flow + HiFi-GAN + MPD/MSD) completely from scratch.

Zero external TTS models (no VoxPocket, no MMS-TTS, no edge-tts, no MFA needed!).
Supports:
  - Single-speaker (recommended first!) and optional multi-speaker via speakers.json
  - Automatic Mixed Precision (fp16) on CUDA (Colab T4 friendly)
  - Full save & resume checkpoints (point --output-dir at Google Drive!)
  - Periodic sample WAV synthesis during training
  - Optional round-trip CER check with mrryoutchengdev/khmer-asr-small
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from khmer_neural_tts.audio import (
    normalize_peak,
    read_wav,
    resample_linear,
    trim_silence,
    write_wav,
)
from khmer_neural_tts.g2p import KhmerG2P
from khmer_neural_tts.tokenizer import PhonemeTokenizer
from khmer_neural_tts.vits.audio_torch import (
    mel_spectrogram_torch,
    spec_to_mel_torch,
    spectrogram_torch,
)
from khmer_neural_tts.vits.discriminator import MultiPeriodScaleDiscriminator
from khmer_neural_tts.vits.losses import (
    discriminator_loss,
    feature_loss,
    generator_loss,
    kl_loss,
)
from khmer_neural_tts.vits.mas import HAS_NUMBA
from khmer_neural_tts.vits.model import VitsConfig, VitsModel
from khmer_neural_tts.vits.modules import slice_segments

SAMPLE_RATE = 22050
N_FFT = 1024
HOP_LENGTH = 256
WIN_LENGTH = 1024
N_MELS = 80
FMIN = 0.0
FMAX = 8000.0
SEGMENT_FRAMES = 32
SEGMENT_SAMPLES = SEGMENT_FRAMES * HOP_LENGTH  # 8192 samples


class KhmerVitsDataset(Dataset):
    def __init__(self, manifest_path: Path, sample_rate: int = SAMPLE_RATE, min_samples: int = SEGMENT_SAMPLES + 512):
        self.sample_rate = sample_rate
        self.min_samples = min_samples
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
        samples, sr = read_wav(Path(rec["wav_path"]))
        if sr != self.sample_rate:
            samples = resample_linear(samples, sr, self.sample_rate)
        samples = normalize_peak(trim_silence(samples, threshold=0.01, margin=512), target_peak=0.92)
        if len(samples) < self.min_samples:
            samples = samples + [0.0] * (self.min_samples - len(samples))
        # Trim tail to exact multiple of HOP_LENGTH for clean 1:1 spec/wav slicing
        n_frames = len(samples) // HOP_LENGTH
        wav_t = torch.tensor(samples[: n_frames * HOP_LENGTH], dtype=torch.float32)

        return {
            "utt_id": rec["utt_id"],
            "speaker_id": int(rec.get("speaker_id", 0)),
            "token_ids": torch.tensor(rec["token_ids"], dtype=torch.long),
            "wav": wav_t,
        }


def collate_fn(batch: List[Dict]) -> Dict:
    B = len(batch)
    text_lengths = torch.tensor([x["token_ids"].size(0) for x in batch], dtype=torch.long)
    wav_lengths = torch.tensor([x["wav"].size(0) for x in batch], dtype=torch.long)
    speaker_ids = torch.tensor([x["speaker_id"] for x in batch], dtype=torch.long)

    max_t = int(text_lengths.max().item())
    max_w = int(wav_lengths.max().item())
    token_ids = torch.zeros((B, max_t), dtype=torch.long)
    wavs = torch.zeros((B, max_w), dtype=torch.float32)

    for i, x in enumerate(batch):
        token_ids[i, : x["token_ids"].size(0)] = x["token_ids"]
        wavs[i, : x["wav"].size(0)] = x["wav"]

    return {
        "token_ids": token_ids,
        "text_lengths": text_lengths,
        "wavs": wavs,
        "wav_lengths": wav_lengths,
        "spec_lengths": wav_lengths // HOP_LENGTH,
        "speaker_ids": speaker_ids,
    }


def save_checkpoint(
    path: Path,
    epoch: int,
    global_step: int,
    vits_cfg: VitsConfig,
    tokenizer: PhonemeTokenizer,
    speakers_meta: List[Dict],
    net_g: VitsModel,
    net_d: MultiPeriodScaleDiscriminator,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    sched_g,
    sched_d,
) -> None:
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "epoch": epoch,
            "global_step": global_step,
            "model_config": vits_cfg.__dict__,
            "audio_config": {
                "sample_rate": SAMPLE_RATE,
                "n_fft": N_FFT,
                "hop_length": HOP_LENGTH,
                "win_length": WIN_LENGTH,
                "n_mels": N_MELS,
                "fmin": FMIN,
                "fmax": FMAX,
            },
            "vocab_symbols": tokenizer.symbols,
            "speakers": speakers_meta,
            "net_g": net_g.state_dict(),
            "net_d": net_d.state_dict(),
            "opt_g": opt_g.state_dict(),
            "opt_d": opt_d.state_dict(),
            "sched_g": sched_g.state_dict(),
            "sched_d": sched_d.state_dict(),
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


@torch.no_grad()
def render_sample(
    net_g: VitsModel,
    tokenizer: PhonemeTokenizer,
    text: str,
    speaker_id: int,
    out_path: Path,
    device: torch.device,
) -> None:
    g2p = KhmerG2P()
    phonemes = g2p.text_to_phonemes(text)
    if not phonemes:
        return
    x = torch.tensor([tokenizer.encode(phonemes)], dtype=torch.long, device=device)
    x_len = torch.tensor([x.size(1)], dtype=torch.long, device=device)
    sid = torch.tensor([speaker_id], dtype=torch.long, device=device) if net_g.emb_g is not None else None
    audio, _ = net_g.infer(x, x_len, sid=sid, noise_scale=0.667, length_scale=1.0)
    wav_np = audio.squeeze().float().cpu().numpy()
    write_wav(out_path, normalize_peak(wav_np.tolist(), 0.92), sample_rate=SAMPLE_RATE)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Khmer VITS completely from scratch")
    parser.add_argument("--data-dir", type=Path, required=True, help="Prepared folder (train.jsonl, vocab.json, speakers.json)")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/vits_khmer"), help="Checkpoint dir (use Google Drive path on Colab!)")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--c-mel", type=float, default=45.0)
    parser.add_argument("--c-kl", type=float, default=1.0)
    parser.add_argument("--kl-warmup-epochs", type=int, default=10, help="Ramp KL weight over first N epochs for cleaner MAS")
    parser.add_argument("--disc-start-epoch", type=int, default=5, help="Start adversarial discriminator loss after N warmup epochs")
    parser.add_argument("--keep-last", type=int, default=3, help="Keep only last N epoch checkpoints (saves Google Drive space)")
    parser.add_argument("--save-every", type=int, default=10, help="Save epoch checkpoint & sample WAV every N epochs")
    parser.add_argument("--sample-text", default="សួស្តី! សូមស្វាគមន៍មកកាន់ប្រព័ន្ធអក្សរទៅសំឡេងភាសាខ្មែរ។")
    parser.add_argument("--verify-asr", action="store_true", help="Run mrryoutchengdev/khmer-asr-small CER check on sample WAVs")
    parser.add_argument("--resume", type=Path, default=None, help="Path to vits_latest.pt to resume training")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--fp16", action="store_true", help="Enable AMP fp16 on CUDA (faster on Colab T4)")
    parser.add_argument("--grad-clip", type=float, default=5.0)
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    use_amp = bool(args.fp16 and device.type == "cuda")
    tokenizer = PhonemeTokenizer.load(args.data_dir / "vocab.json")

    speakers_meta: List[Dict] = []
    spk_path = args.data_dir / "speakers.json"
    if spk_path.exists():
        raw_spk = json.loads(spk_path.read_text(encoding="utf-8"))
        speakers_meta = raw_spk.get("speakers", []) if isinstance(raw_spk, dict) else raw_spk
    max_spk_id = max((int(s["id"]) for s in speakers_meta), default=0)
    n_speakers = max(1, max_spk_id + 1) if len(speakers_meta) > 1 else 1

    vits_cfg = VitsConfig(
        vocab_size=len(tokenizer),
        spec_channels=N_FFT // 2 + 1,
        n_speakers=n_speakers,
        gin_channels=256 if n_speakers > 1 else 0,
        segment_size=SEGMENT_FRAMES,
    )

    net_g = VitsModel(vits_cfg).to(device)
    net_d = MultiPeriodScaleDiscriminator().to(device)

    opt_g = torch.optim.AdamW(net_g.parameters(), lr=args.lr, betas=(0.8, 0.99), eps=1e-9)
    opt_d = torch.optim.AdamW(net_d.parameters(), lr=args.lr, betas=(0.8, 0.99), eps=1e-9)
    sched_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, gamma=0.999875)
    sched_d = torch.optim.lr_scheduler.ExponentialLR(opt_d, gamma=0.999875)
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    train_ds = KhmerVitsDataset(args.data_dir / "train.jsonl", sample_rate=SAMPLE_RATE)
    if any("demo_khmer" in str(it.get("wav_path", "")) for it in train_ds.items):
        print(
            "[WARNING] Dataset points to synthetic demo sine-wave WAVs (data/demo_khmer)! "
            "Training VITS on sine waves will only output humming. "
            "Use real Khmer speech data (e.g. prepare_real_data.py --source openslr42 --slr42-speaker khm_0308)."
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=min(args.batch_size, len(train_ds)),
        shuffle=True,
        drop_last=len(train_ds) >= args.batch_size,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 1
    global_step = 0
    history: List[Dict] = []
    metrics_path = args.output_dir / "metrics.json"

    candidates: List[Path] = []
    if args.resume:
        candidates.append(args.resume)
    else:
        latest = args.output_dir / "vits_latest.pt"
        if latest.exists():
            candidates.append(latest)
        candidates.extend(sorted(args.output_dir.glob("vits_epoch_*.pt"), reverse=True))

    for cand in candidates:
        if not cand.exists():
            continue
        try:
            try:
                ckpt = torch.load(cand, map_location=device, weights_only=False)
            except TypeError:
                ckpt = torch.load(cand, map_location=device)
            net_g.load_state_dict(ckpt["net_g"])
            net_d.load_state_dict(ckpt["net_d"])
            opt_g.load_state_dict(ckpt["opt_g"])
            opt_d.load_state_dict(ckpt["opt_d"])
            sched_g.load_state_dict(ckpt["sched_g"])
            sched_d.load_state_dict(ckpt["sched_d"])
            start_epoch = ckpt["epoch"] + 1
            global_step = ckpt.get("global_step", 0)
            if metrics_path.exists():
                try:
                    history = json.loads(metrics_path.read_text(encoding="utf-8"))
                except Exception:
                    history = []
            print(f"Resumed from {cand} at epoch {start_epoch} (step {global_step})")
            break
        except Exception as exc:
            print(f"[WARNING] Skipping unreadable/corrupted checkpoint {cand}: {exc}")
            if cand.name == "vits_latest.pt" and args.resume is None:
                try:
                    cand.unlink()
                    print(f"[WARNING] Removed corrupted {cand} so training can save cleanly.")
                except OSError:
                    pass

    print(
        f"Device: {device} | AMP fp16: {use_amp} | Numba MAS JIT: {HAS_NUMBA}\n"
        f"Vocab: {len(tokenizer)} | Speakers: {n_speakers} | Utterances: {len(train_ds)}\n"
        f"Generator params: {net_g.count_parameters():,}"
    )

    best_mel = min(
        (float(r["loss_mel"]) for r in history if r.get("disc_on") and "loss_mel" in r),
        default=float("inf"),
    )
    best_cer = min(
        (float(r["cer_percent"]) for r in history if r.get("cer_percent") is not None),
        default=float("inf"),
    )
    skipped_nan = 0
    status_path = args.output_dir / "status.json"

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        net_g.train()
        net_d.train()
        sum_g = sum_d = sum_mel = sum_kl = sum_dur = 0.0
        n_batches = 0

        # Ramp KL gently over first kl_warmup_epochs so MAS alignment converges cleanly
        if args.kl_warmup_epochs > 0 and epoch <= args.kl_warmup_epochs:
            kl_weight = args.c_kl * max(0.1, epoch / args.kl_warmup_epochs)
        else:
            kl_weight = args.c_kl
        use_disc = epoch > args.disc_start_epoch

        for batch in train_loader:
            x = batch["token_ids"].to(device, non_blocking=True)
            x_len = batch["text_lengths"].to(device, non_blocking=True)
            y_wav = batch["wavs"].to(device, non_blocking=True)
            spec_len = batch["spec_lengths"].to(device, non_blocking=True)
            sid = batch["speaker_ids"].to(device, non_blocking=True) if n_speakers > 1 else None

            spec = spectrogram_torch(y_wav, N_FFT, HOP_LENGTH, WIN_LENGTH, center=False)
            spec_len = spec_len.clamp(max=spec.size(2))

            def _ac():
                if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                    return torch.amp.autocast("cuda", enabled=use_amp)
                return torch.cuda.amp.autocast(enabled=use_amp)

            # --- Forward Generator ---
            with _ac():
                y_hat, l_length, attn, ids_slice, x_mask, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = net_g(
                    x, x_len, spec, spec_len, sid=sid
                )
                mel = spec_to_mel_torch(spec, N_FFT, N_MELS, SAMPLE_RATE, FMIN, FMAX)
                y_mel = slice_segments(mel, ids_slice, SEGMENT_FRAMES)
                y_hat_mel = mel_spectrogram_torch(
                    y_hat.squeeze(1).float(), N_FFT, N_MELS, SAMPLE_RATE, HOP_LENGTH, WIN_LENGTH, FMIN, FMAX, center=False
                )
                y_slice = slice_segments(y_wav.unsqueeze(1), ids_slice * HOP_LENGTH, SEGMENT_SAMPLES)

            # Align sliced lengths defensively
            min_m = min(y_mel.size(2), y_hat_mel.size(2))
            y_mel, y_hat_mel = y_mel[:, :, :min_m], y_hat_mel[:, :, :min_m]
            min_w = min(y_slice.size(2), y_hat.size(2))
            y_slice, y_hat = y_slice[:, :, :min_w], y_hat[:, :, :min_w]

            # --- Update Discriminator (after warmup) ---
            loss_d_val = 0.0
            if use_disc:
                opt_d.zero_grad(set_to_none=True)
                with _ac():
                    y_d_hat_r, y_d_hat_g, _, _ = net_d(y_slice, y_hat.detach())
                    loss_d, _, _ = discriminator_loss(y_d_hat_r, y_d_hat_g)
                if torch.isfinite(loss_d):
                    scaler.scale(loss_d).backward()
                    scaler.unscale_(opt_d)
                    torch.nn.utils.clip_grad_norm_(net_d.parameters(), args.grad_clip)
                    scaler.step(opt_d)
                    loss_d_val = float(loss_d.item())

            # --- Update Generator ---
            opt_g.zero_grad(set_to_none=True)
            with _ac():
                loss_dur = torch.sum(l_length.float())
                loss_mel = F.l1_loss(y_mel.float(), y_hat_mel.float()) * args.c_mel
                loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * kl_weight
                if use_disc:
                    _, y_d_hat_g, fmap_r, fmap_g = net_d(y_slice, y_hat)
                    loss_fm = feature_loss(fmap_r, fmap_g)
                    loss_gen, _ = generator_loss(y_d_hat_g)
                    loss_g_all = loss_gen + loss_fm + loss_mel + loss_dur + loss_kl
                else:
                    loss_g_all = loss_mel + loss_dur + loss_kl

            if not torch.isfinite(loss_g_all):
                skipped_nan += 1
                opt_g.zero_grad(set_to_none=True)
                if use_disc:
                    opt_d.zero_grad(set_to_none=True)
                scaler.update()
                continue

            scaler.scale(loss_g_all).backward()
            scaler.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(net_g.parameters(), args.grad_clip)
            scaler.step(opt_g)
            scaler.update()

            sum_g += float(loss_g_all.item())
            sum_d += loss_d_val
            sum_mel += float(loss_mel.item())
            sum_kl += float(loss_kl.item())
            sum_dur += float(loss_dur.item())
            n_batches += 1
            global_step += 1

        sched_g.step()
        sched_d.step()

        nb = max(1, n_batches)
        ep_sec = time.time() - t0
        avg_mel = sum_mel / nb
        eta_min = round(((args.epochs - epoch) * ep_sec) / 60.0, 1)
        gpu_mb = round(torch.cuda.max_memory_allocated() / 1e6, 0) if device.type == "cuda" else 0
        row = {
            "epoch": epoch,
            "total_epochs": args.epochs,
            "step": global_step,
            "lr": round(opt_g.param_groups[0]["lr"], 7),
            "loss_g": round(sum_g / nb, 3),
            "loss_d": round(sum_d / nb, 3),
            "loss_mel": round(avg_mel, 3),
            "loss_kl": round(sum_kl / nb, 3),
            "loss_dur": round(sum_dur / nb, 3),
            "kl_w": round(kl_weight, 2),
            "disc_on": use_disc,
            "skipped_nan": skipped_nan,
            "gpu_mb": gpu_mb,
            "sec": round(ep_sec, 1),
            "eta_min": eta_min,
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

        # Save latest checkpoint atomically every epoch so disconnects never lose progress
        save_checkpoint(
            args.output_dir / "vits_latest.pt",
            epoch, global_step, vits_cfg, tokenizer, speakers_meta,
            net_g, net_d, opt_g, opt_d, sched_g, sched_d,
        )
        metrics_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

        # Save best mel checkpoint after warmup
        if epoch >= args.disc_start_epoch and avg_mel < best_mel:
            best_mel = avg_mel
            save_checkpoint(
                args.output_dir / "vits_best.pt",
                epoch, global_step, vits_cfg, tokenizer, speakers_meta,
                net_g, net_d, opt_g, opt_d, sched_g, sched_d,
            )

        latest_sample = ""
        latest_cer = None
        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_checkpoint(
                args.output_dir / f"vits_epoch_{epoch:04d}.pt",
                epoch, global_step, vits_cfg, tokenizer, speakers_meta,
                net_g, net_d, opt_g, opt_d, sched_g, sched_d,
            )
            # Rotate old epoch checkpoints to conserve Google Drive storage
            if args.keep_last > 0:
                old_ckpts = sorted(args.output_dir.glob("vits_epoch_*.pt"))
                for old_p in old_ckpts[: max(0, len(old_ckpts) - args.keep_last)]:
                    try:
                        old_p.unlink()
                    except OSError:
                        pass

            sample_wav = args.output_dir / f"sample_ep{epoch:04d}.wav"
            render_sample(net_g, tokenizer, args.sample_text, 0, sample_wav, device)
            latest_sample = sample_wav.name
            print(f"Saved sample -> {sample_wav}", flush=True)
            if args.verify_asr:
                try:
                    from eval_with_asr import check_tts_wav

                    asr_res = check_tts_wav(sample_wav, args.sample_text)
                    latest_cer = asr_res["cer_percent"]
                    row["cer_percent"] = latest_cer
                    metrics_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
                    if latest_cer < best_cer:
                        best_cer = latest_cer
                        save_checkpoint(
                            args.output_dir / "vits_best_asr.pt",
                            epoch, global_step, vits_cfg, tokenizer, speakers_meta,
                            net_g, net_d, opt_g, opt_d, sched_g, sched_d,
                        )
                except Exception as exc:
                    print(f"[ASR check skipped]: {exc}", flush=True)

        status_payload = {
            "state": "completed" if epoch >= args.epochs else "training",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "epoch": epoch,
            "total_epochs": args.epochs,
            "step": global_step,
            "loss_mel": round(avg_mel, 3),
            "best_mel": None if best_mel == float("inf") else round(best_mel, 3),
            "best_cer_percent": None if best_cer == float("inf") else round(best_cer, 2),
            "latest_cer_percent": latest_cer,
            "latest_sample": latest_sample,
            "eta_min": eta_min,
            "gpu_mb": gpu_mb,
            "skipped_nan": skipped_nan,
        }
        tmp_status = status_path.with_suffix(".json.tmp")
        tmp_status.write_text(json.dumps(status_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_status.replace(status_path)


if __name__ == "__main__":
    main()
