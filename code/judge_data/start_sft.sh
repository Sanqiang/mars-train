#!/usr/bin/env bash
# Start the judge SFT, or go on with it after the machine was stopped. Safe to run at any time: it never starts a second copy.
#   bash start_sft.sh            set up the machine if needed, then run_sft.sh in the background
#   bash start_sft.sh --status   what is going on
# On an A100 with 80 GB (on Paperspace the free one) or an RTX PRO 6000. Makes no paid request. Log: sft.log in this folder.
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
KEYS=/notebooks/setup_and_download.sh LOG=sft.log
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"  # one card: the first, or the one that is named
running() { pgrep -f '^bash run_sft\.sh$' || true; }
if [[ "${1:-}" == --status ]]; then
  if [[ -n "$(running)" ]]; then echo "running, process $(running | tr '\n' ' ')"; elif grep -q ' FINISHED$' "$LOG" 2>/dev/null; then echo 'finished'; else echo 'not running'; fi
  grep -E '^\[job\]' "$LOG" 2>/dev/null | tail -3 || true
  grep -E '^(step |\[(validation loss|exam|merge|same model\?)\]|going on)|Error' "$LOG" 2>/dev/null | tail -4 | cut -c1-300 || true
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=utilization.gpu,memory.used --format=csv,noheader
  exit 0
fi
exec 9> /tmp/start_sft.lock
flock -n 9 || { echo 'Another start is setting up the machine: nothing done.'; exit 0; }
if [[ -n "$(running)" ]]; then echo 'It is running already: nothing done.'; exit 0; fi
if (( $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits) > 1000 )); then echo 'Another program is using the GPU: nothing done.' >&2; exit 4; fi
[[ -n "${WANDB_API_KEY:-}" ]] || grep -qsE '^export WANDB_API_KEY=.' "$KEYS" || echo 'No W&B key on this machine yet (bash wandb_key.sh): it starts without, and sends everything once the key is there.'
bash setup_sft.sh
printf '\n===== start %s =====\n' "$(date '+%F %T')" >> "$LOG"
setsid nohup bash run_sft.sh < /dev/null >> "$LOG" 2>&1 9>&- &
sleep 5
[[ -n "$(running)" ]] && echo "started; log: $(pwd)/$LOG" || { echo 'It ended at once:'; tail -5 "$LOG"; exit 1; }
