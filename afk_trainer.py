#!/usr/bin/env python3
"""AFK (Unattended) Training Supervisor for Khmer VITS.

Features:
  - Auto-resumes from the latest valid checkpoint after crashes or restarts
  - Automatically halves --batch-size on CUDA Out-Of-Memory (OOM) errors
  - Exponential backoff retries (up to --max-restarts)
  - Live HTML status dashboard (<output-dir>/dashboard.html) with SVG loss curve
  - Persistent log file (<output-dir>/afk_train.log) and state (<output-dir>/afk_state.json)
  - Optional automatic voice export when training finishes (--export-on-finish)
"""

from __future__ import annotations

import argparse
import html
import json
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional


def _svg_polyline(values: List[float], width: int = 520, height: int = 120, color: str = "#0f766e") -> str:
    if len(values) < 2:
        return '<div class="muted">មិនទាន់មានទិន្នន័យគ្រប់គ្រាន់សម្រាប់ក្រាហ្វទេ…</div>'
    vmin, vmax = min(values), max(values)
    span = max(vmax - vmin, 1e-6)
    pad = 8
    pts = []
    for i, v in enumerate(values):
        x = pad + (i / (len(values) - 1)) * (width - 2 * pad)
        y = height - pad - ((v - vmin) / span) * (height - 2 * pad)
        pts.append(f"{x:.1f},{y:.1f}")
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img">'
        f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(pts)}" />'
        f'<text x="{pad}" y="14" font-size="11" fill="#64748b">max {vmax:.2f}</text>'
        f'<text x="{pad}" y="{height - 4}" font-size="11" fill="#64748b">min {vmin:.2f}</text>'
        f"</svg>"
    )


def render_dashboard(output_dir: Path, afk_state: Dict) -> None:
    """Write a self-contained auto-refreshing Khmer HTML progress dashboard."""
    status_path = output_dir / "status.json"
    metrics_path = output_dir / "metrics.json"
    status: Dict = {}
    history: List[Dict] = []
    if status_path.exists():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    if metrics_path.exists():
        try:
            history = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    ep = int(status.get("epoch", 0))
    total = int(status.get("total_epochs", afk_state.get("target_epochs", 1)))
    pct = min(100.0, (ep / max(1, total)) * 100.0)
    mel_vals = [float(r["loss_mel"]) for r in history if "loss_mel" in r]
    cer_vals = [float(r["cer_percent"]) for r in history if r.get("cer_percent") is not None]
    sample_name = status.get("latest_sample") or ""
    if not sample_name:
        wavs = sorted(output_dir.glob("sample_ep*.wav"))
        sample_name = wavs[-1].name if wavs else ""

    rows_html = ""
    for r in reversed(history[-10:]):
        cer_cell = f"{r['cer_percent']:.1f}%" if r.get("cer_percent") is not None else "—"
        rows_html += (
            f"<tr><td>{r.get('epoch','')}</td><td>{r.get('loss_mel','')}</td>"
            f"<td>{r.get('loss_kl','')}</td><td>{r.get('loss_dur','')}</td>"
            f"<td>{r.get('loss_g','')}</td><td>{cer_cell}</td>"
            f"<td>{r.get('sec','')}s</td></tr>"
        )

    audio_block = (
        f'<audio controls src="{html.escape(sample_name)}" style="width:100%"></audio>'
        f'<div class="muted">ឯកសារ៖ {html.escape(sample_name)}</div>'
        if sample_name
        else '<div class="muted">មិនទាន់មានសំឡេងសាកល្បងនៅឡើយទេ។</div>'
    )

    state_label = html.escape(str(afk_state.get("state", "running")))
    page = f"""<!DOCTYPE html>
<html lang="km">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta http-equiv="refresh" content="15" />
  <title>AFK Khmer VITS Trainer — ផ្ទាំងតាមដាន</title>
  <style>
    body {{ font-family: "Noto Sans Khmer", system-ui, sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:20px; }}
    .wrap {{ max-width:960px; margin:0 auto; display:flex; flex-direction:column; gap:16px; }}
    .card {{ background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:18px; }}
    .head {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }}
    .badge {{ padding:4px 12px; border-radius:999px; background:#ccfbf1; color:#0f766e; font-size:13px; font-weight:600; }}
    .bar {{ height:10px; background:#e2e8f0; border-radius:999px; overflow:hidden; margin-top:10px; }}
    .bar > div {{ height:100%; background:#0f766e; width:{pct:.1f}%; }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; }}
    .stat-label {{ font-size:12px; color:#64748b; }}
    .stat-val {{ font-size:20px; font-weight:700; margin-top:2px; font-variant-numeric:tabular-nums; }}
    .muted {{ font-size:13px; color:#64748b; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    th, td {{ text-align:left; padding:7px 8px; border-bottom:1px solid #f1f5f9; font-variant-numeric:tabular-nums; }}
    h1 {{ margin:0; font-size:20px; }} h2 {{ margin:0 0 10px; font-size:15px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <div class="head">
        <h1>AFK Khmer VITS Trainer</h1>
        <span class="badge">{state_label}</span>
      </div>
      <div class="muted" style="margin-top:6px">
        Epoch {ep} / {total} ({pct:.1f}%) • Batch Size: {afk_state.get('batch_size')} • Restarts: {afk_state.get('restarts', 0)} • អាប់ដេត៖ {html.escape(str(status.get('updated_at', afk_state.get('updated_at', ''))))}
      </div>
      <div class="bar"><div></div></div>
    </div>
    <div class="grid">
      <div class="card"><div class="stat-label">Mel Loss ចុងក្រោយ</div><div class="stat-val">{status.get('loss_mel', '—')}</div></div>
      <div class="card"><div class="stat-label">Best Mel Loss</div><div class="stat-val">{status.get('best_mel', '—')}</div></div>
      <div class="card"><div class="stat-label">Best CER (%)</div><div class="stat-val">{status.get('best_cer_percent', '—')}</div></div>
      <div class="card"><div class="stat-label">ETA (ប៉ាន់ស្មាន)</div><div class="stat-val">{status.get('eta_min', '—')} នាទី</div></div>
    </div>
    <div class="card"><h2>ក្រាហ្វ Mel L1 Loss</h2>{_svg_polyline(mel_vals, color='#0f766e')}</div>
    <div class="card"><h2>ក្រាហ្វ CER % (mrryoutchengdev/khmer-asr-small)</h2>{_svg_polyline(cer_vals, color='#2563eb')}</div>
    <div class="card"><h2>សំឡេងសាកល្បងថ្មីបំផុត</h2>{audio_block}</div>
    <div class="card">
      <h2>១០ Epochs ចុងក្រោយ</h2>
      <div style="overflow-x:auto">
        <table>
          <thead><tr><th>Epoch</th><th>Mel</th><th>KL</th><th>Dur</th><th>Total G</th><th>CER</th><th>ពេល</th></tr></thead>
          <tbody>{rows_html or '<tr><td colspan="7" class="muted">មិនទាន់មានកំណត់ត្រាទេ</td></tr>'}</tbody>
        </table>
      </div>
    </div>
  </div>
</body>
</html>
"""
    dash_path = output_dir / "dashboard.html"
    tmp = dash_path.with_suffix(".html.tmp")
    tmp.write_text(page, encoding="utf-8")
    tmp.replace(dash_path)


def _save_afk_state(output_dir: Path, state: Dict) -> None:
    state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    p = output_dir / "afk_state.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)
    render_dashboard(output_dir, state)


def _select_best_checkpoint(output_dir: Path) -> Optional[Path]:
    for name in ("vits_best_asr.pt", "vits_best.pt", "vits_latest.pt"):
        p = output_dir / name
        if p.exists():
            return p
    epochs = sorted(output_dir.glob("vits_epoch_*.pt"), reverse=True)
    return epochs[0] if epochs else None


def main() -> None:
    parser = argparse.ArgumentParser(description="AFK unattended supervisor for Khmer VITS training")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--min-batch-size", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--keep-last", type=int, default=3)
    parser.add_argument("--kl-warmup-epochs", type=int, default=10)
    parser.add_argument("--disc-start-epoch", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--verify-asr", action="store_true")
    parser.add_argument("--max-restarts", type=int, default=25)
    parser.add_argument("--export-on-finish", action="store_true")
    parser.add_argument("--export-name", default="my_khmer_voice")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "afk_train.log"
    state = {
        "state": "starting",
        "target_epochs": args.epochs,
        "batch_size": args.batch_size,
        "restarts": 0,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "last_error": "",
    }
    _save_afk_state(args.output_dir, state)

    stop_requested = False
    active_proc: Optional[subprocess.Popen] = None

    def _handle_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        print("\n[AFK] Stop requested — forwarding interrupt cleanly so checkpoint finishes saving...", flush=True)
        if active_proc and active_proc.poll() is None:
            active_proc.send_signal(signal.SIGINT)

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    batch_size = args.batch_size
    restarts = 0

    # Background dashboard refresher so HTML stays fresh even during long epochs
    done_event = threading.Event()

    def _refresh_loop():
        while not done_event.is_set():
            try:
                render_dashboard(args.output_dir, state)
            except Exception:
                pass
            done_event.wait(15.0)

    refresher = threading.Thread(target=_refresh_loop, daemon=True)
    refresher.start()

    try:
        while not stop_requested:
            cmd = [
                sys.executable, "-u", "train_vits.py",
                "--data-dir", str(args.data_dir),
                "--output-dir", str(args.output_dir),
                "--epochs", str(args.epochs),
                "--batch-size", str(batch_size),
                "--save-every", str(args.save_every),
                "--keep-last", str(args.keep_last),
                "--kl-warmup-epochs", str(args.kl_warmup_epochs),
                "--disc-start-epoch", str(args.disc_start_epoch),
                "--lr", str(args.lr),
            ]
            if args.fp16:
                cmd.append("--fp16")
            if args.verify_asr:
                cmd.append("--verify-asr")

            state["state"] = "training"
            state["batch_size"] = batch_size
            _save_afk_state(args.output_dir, state)

            banner = f"\n[AFK] Launching (attempt {restarts + 1}, batch_size={batch_size}): {' '.join(cmd)}\n"
            print(banner, end="", flush=True)

            saw_oom = False
            tail_lines: List[str] = []
            with log_path.open("a", encoding="utf-8") as log_f:
                log_f.write(banner)
                log_f.flush()
                active_proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                assert active_proc.stdout is not None
                for line in active_proc.stdout:
                    print(line, end="", flush=True)
                    log_f.write(line)
                    log_f.flush()
                    low = line.lower()
                    if "out of memory" in low or "cuda out of memory" in low:
                        saw_oom = True
                    tail_lines.append(line.strip())
                    if len(tail_lines) > 25:
                        tail_lines.pop(0)
                ret = active_proc.wait()

            if stop_requested:
                state["state"] = "stopped"
                _save_afk_state(args.output_dir, state)
                break

            if ret == 0:
                print("\n[AFK] ✅ Training finished cleanly!", flush=True)
                state["state"] = "completed"
                _save_afk_state(args.output_dir, state)
                if args.export_on_finish:
                    best_ckpt = _select_best_checkpoint(args.output_dir)
                    if best_ckpt:
                        from export_voice import export_inference_voice

                        export_inference_voice(
                            best_ckpt,
                            args.output_dir / f"{args.export_name}.pt",
                            voice_name=args.export_name,
                        )
                break

            restarts += 1
            state["restarts"] = restarts
            state["last_error"] = tail_lines[-1] if tail_lines else f"exit code {ret}"

            if saw_oom and batch_size > args.min_batch_size:
                new_bs = max(args.min_batch_size, batch_size // 2)
                print(
                    f"\n[AFK] ⚠️ CUDA Out-of-Memory detected! Reducing batch_size {batch_size} -> {new_bs} and resuming...",
                    flush=True,
                )
                batch_size = new_bs
                _save_afk_state(args.output_dir, state)
                time.sleep(3)
                continue

            if restarts > args.max_restarts:
                state["state"] = "failed"
                _save_afk_state(args.output_dir, state)
                raise RuntimeError(
                    f"[AFK] Reached max_restarts={args.max_restarts}. Last error: {state['last_error']}"
                )

            wait_sec = min(60, 5 * (2 ** min(restarts - 1, 4)))
            state["state"] = f"retrying_in_{wait_sec}s"
            _save_afk_state(args.output_dir, state)
            print(
                f"\n[AFK] ⚠️ Crash (exit {ret}). Auto-resuming in {wait_sec}s "
                f"(restart {restarts}/{args.max_restarts})...",
                flush=True,
            )
            time.sleep(wait_sec)
    finally:
        done_event.set()
        refresher.join(timeout=2.0)


if __name__ == "__main__":
    main()
