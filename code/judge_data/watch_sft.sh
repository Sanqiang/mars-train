#!/usr/bin/env bash
# One look at the judge SFT, for the watchdog. It starts the training when it is not running (start_sft.sh), ends a job that has said
# nothing for 30 minutes so that run_sft.sh tries it again, and shows how things are. The last line is the answer: "RESULT: ...".
# Safe to run at any time. Never touches the saves, the results or W&B. Makes no paid request.
set -uo pipefail
cd "${WATCH_DIR:-$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")}"
LOG=sft.log OUT=${WATCH_OUT:-/storage/judge_sft/judge-sft-qwen38-27b-v1} TRIES=${WATCH_TRIES:-/tmp/sft_tries} QUIET=30
result() { echo "RESULT: $*"; exit 0; }
driver() { pgrep -f "${WATCH_DRIVER:-^bash run_sft\\.sh\$}" | head -1; }

age=$(ps -o etimes= -p 1) on=$((age / 60))  # since the machine was started
(( $(stat -c %Y "$TRIES" 2>/dev/null || echo 0) >= $(date +%s) - age )) || rm -f "$TRIES"  # counted before that (Paperspace empties /tmp, vast.ai does not)
[[ -f /.launch ]] && left='no time limit' || left="SHUTDOWN_IN $((360 - on)) min"  # /.launch: a machine at vast.ai
echo "$(date -u '+%F %H:%M') UTC, machine on for $on min, $left"
gpu=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader 2>&1)
echo "$gpu"
[[ "$gpu" == *A100*80GB* || "$gpu" == *'RTX PRO 6000'* ]] || result "WRONG_MACHINE $gpu"
if pgrep -f 'keepalive\.sh' > /dev/null; then echo 'KEEPALIVE: on'; else echo 'KEEPALIVE: off'; fi

python3 - "$OUT" "$LOG" <<'P'
import json, pathlib, re, sys
out, log, old = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), None
for f in sorted((out / 'validation').glob('step_*.json')):
    s = json.loads(f.read_text())['summary']
    print(f"validation of step {int(f.stem[5:])}: reward_corr {s['reward_corr']:.3f} +-{s['reward_corr_uncertainty']:.3f}, right order {s['reward_right_order']:.3f}, "
          f"flagged {s['flagged_share']:.3f} (Luna {s['flagged_share_luna']:.3f}), unusable {s['unusable_answers']:.4f}")
    if old is not None and s['reward_corr'] < old - 0.05:
        print(f"WARN reward_corr fell from {old:.3f} to {s['reward_corr']:.3f}")
    if s['unusable_answers'] > 0.03:
        print('WARN more than 3% unusable answers')
    old = s['reward_corr']
for f in sorted((out / 'validation').glob('step_*.failed')):
    print(f'WARN {f.stem}: this validation was given up')
try:
    print('saved: step', (out / 'last' / 'step.txt').read_text().strip(), 'of 576')
except OSError:
    print('saved: nothing yet')
losses = [float(x) for x in re.findall(r'^step \d+/\d+ label loss (\S+)', log.read_text(errors='replace') if log.exists() else '', re.M)][-10:]
if len(losses) == 10 and not sum(losses) / 10 < 0.31:  # the untrained model has 0.31; this also catches nan
    print(f'WARN the label loss of the last 10 steps is {sum(losses) / 10:.3f}: no better than the untrained model')
P

[[ -f "$LOG" ]] || touch "$LOG"
section=$(awk '/^===== start /{s=""} {s=s $0 "\n"} END{printf "%s", s}' "$LOG")  # what the log says since the last start
grep -aE '^(\[job\]|step |\[exam\] [0-9]|\[validation loss\])' <<< "$section" | tail -3 | cut -c1-150
job=$(grep -a '^\[job\]' <<< "$section" | tail -1 | cut -c1-150)
grep -a '^\[W&B\]' <<< "$section" | tail -1 | grep -q 'NOT connected' && echo 'W&B: not connected, the numbers are kept and sent later (bash wandb_key.sh)'
pid=$(driver)

if [[ -n "$pid" ]]; then
  quiet=$(( ($(date +%s) - $(stat -c %Y "$LOG")) / 60 ))
  (( quiet < QUIET )) && result "RUNNING $(cut -d' ' -f4- <<< "$job"), last sign of life $quiet min ago"
  for child in $(pgrep -P "$pid"); do  # the job: "timeout" with a process group of its own
    if [[ "$(ps -o pgid= -p "$child" | tr -d ' ')" == "$child" ]]; then
      kill -TERM -- "-$child"; sleep "${WATCH_WAIT:-20}"; kill -KILL -- "-$child" 2>/dev/null
    else
      kill -TERM "$child"
    fi
  done
  result "RETRYING the job said nothing for $quiet min: ended it, run_sft.sh tries it again from the last save"
fi

[[ "$job" == *' FINISHED' ]] && result 'FINISHED'
if [[ "$job" == *NEED_HUMAN* ]]; then  # it gave up: two more starts on this machine, then a person has to look
  tries=$(cat "$TRIES" 2>/dev/null || echo 0)
  if (( tries >= 2 )); then tail -12 "$LOG" | cut -c1-200; result "NEED_HUMAN ${job#*NEED_HUMAN }"; fi
  echo $((tries + 1)) > "$TRIES"
fi
echo 'Not running: starting it. On a new machine this takes up to 10 minutes.'
said=$(bash "${WATCH_START:-start_sft.sh}" 2>&1); code=$?
tail -4 <<< "$said" | cut -c1-200
case $said in
  *'Another start is setting up'*) result 'STARTING another start is at work' ;;
  *'It is running already'*) result 'RUNNING' ;;
  *'Another program is using the GPU'*) result 'GPU_BUSY another program is using the GPU' ;;
esac
(( code == 0 )) && result "STARTED it goes on after step $(cat "$OUT/last/step.txt" 2>/dev/null || echo 0)"
result "FAILED the start ended with code $code"
