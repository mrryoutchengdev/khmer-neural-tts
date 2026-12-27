#!/usr/bin/env bash
# Launch Khmer VITS AFK training in the background (nohup) on any Linux/GPU server.
set -euo pipefail

DATA_DIR="${1:-data/prepared_vits}"
OUTPUT_DIR="${2:-runs/vits_afk}"
EPOCHS="${3:-300}"
BATCH_SIZE="${4:-8}"

mkdir -p "$OUTPUT_DIR"
PID_FILE="$OUTPUT_DIR/afk.pid"
LOG_FILE="$OUTPUT_DIR/afk_nohup.log"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "AFK trainer is already running (PID $(cat "$PID_FILE"))."
  echo "Monitor log: tail -f $OUTPUT_DIR/afk_train.log"
  exit 0
fi

nohup python3 -u afk_trainer.py \
  --data-dir "$DATA_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --fp16 \
  --verify-asr \
  --export-on-finish \
  > "$LOG_FILE" 2>&1 &

echo $! > "$PID_FILE"
echo "✅ Started AFK Khmer VITS training in background!"
echo "   PID       : $(cat "$PID_FILE")"
echo "   Log       : $OUTPUT_DIR/afk_train.log"
echo "   Dashboard : $OUTPUT_DIR/dashboard.html"
echo "   Stop      : kill $(cat "$PID_FILE")"
