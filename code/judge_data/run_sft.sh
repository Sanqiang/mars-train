#!/usr/bin/env bash
# The whole judge SFT, one job after the other: validate, train to the next validation point, validate, ... until it is finished.
# Started by start_sft.sh. After a shutdown, starting it again goes on from the last saved step or the last finished answer.
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
source /tmp/judge-sft/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"  # one card: the first, or the one that is named
say() { echo "[job] $(date '+%F %T') $*"; }
key() {  # the W&B key, read again before every job because it may come later: only into the environment, never shown or written anywhere
  eval "$(grep -sE '^export WANDB_API_KEY=.' "${SFT_KEYS:-/notebooks/setup_and_download.sh}" | tail -1)"
}
free_gpu() {  # the job before may need a moment to let go of the memory
  for _ in $(seq 60); do
    (( $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits) < 1000 )) && return 0
    sleep 2
  done
  say 'NEED_HUMAN the GPU memory is still in use'; return 1
}
key
python train_judge_sft.py --log  # opens the run's W&B page at once and sends what an earlier session could not send
fails=0 last=
while :; do
  job=$(python train_judge_sft.py --next) || { say "NEED_HUMAN no next job: $job"; exit 1; }
  read -r kind step <<< "$job"
  [[ "$job" == "$last" ]] || fails=0
  last=$job
  say "$job"
  free_gpu || exit 1
  key
  case $kind in
    done) python train_judge_sft.py --log || say 'the results are in the run folder, but not all on W&B'; say 'FINISHED'; exit 0 ;;
    train) timeout --kill-after=60 3h python -u train_judge_sft.py --train "$step"; code=$? ;;
    validate) # timeout makes a process group of its own: killing it afterwards also ends an engine process that outlives the exam.
              # 100 minutes: more than twice what it takes; three attempts still fit into a session, and finished answers are kept.
              timeout --kill-after=60 100m python -u exam_judge.py --step "$step" & group=$!
              wait "$group"; code=$?
              kill -KILL -- "-$group" 2>/dev/null
              if (( code == 0 )); then key; python train_judge_sft.py --log || say 'this validation is not on W&B yet; the next job tries again'; fi ;;
    *) say "NEED_HUMAN unknown job: $job"; exit 1 ;;
  esac
  if (( code != 0 )); then
    fails=$((fails + 1))
    say "$job ended with code $code (attempt $fails)"
    if (( fails >= 3 )); then
      if [[ $kind == validate ]]; then  # the training is worth more than one validation
        folder=/storage/judge_sft/judge-sft-qwen38-27b-v1/validation
        mkdir -p "$folder" && touch "$(printf '%s/step_%04d.failed' "$folder" "$step")"
        say "NEED_HUMAN validation of step $step given up, going on"
      else
        say "NEED_HUMAN training stopped at $job"; exit 1
      fi
    fi
    sleep 20
  fi
done
