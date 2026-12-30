#!/usr/bin/env bash
# Trains the meeting summarizer with one of the online algorithms, or goes on where it stopped.
#   bash run_rl.sh gspo                      one run per algorithm: its own checkpoints, rollouts and W&B curve (baseline-mixed-gspo)
#   RL_SETTINGS='{"passes": 4, "parts": 1}' RL_RUN_SUFFIX=-4pass bash run_rl.sh gspo     the same with other settings, under a name of its own
#   RL_MAX_STEPS=10 RL_RUN_SUFFIX=-trial bash run_rl.sh gspo                      only ten steps
#   bash run_rl.sh gspo --check              only checks the machine, the data and the settings
#   bash run_rl.sh rlhf                      GRPO, but a reward model scores the summaries, so only the validations are paid for. First train it with
#                                            run_offline.sh reward_model. RL_REWARD_MODEL=<its checkpoint> does the same for every other algorithm but luffy,
#                                            for ppo it is the recipe of InstructGPT; set "kl" in RL_SETTINGS then (rlhf: 0.02, the others 0.01 or 0.001, but not
#                                            for online_dpo, which has its beta),
#                                            and for dapo, clip_cov, kl_cov, high_entropy and prime a "min_std" of about 0.02: they leave out a meeting whose
#                                            scores differ by less than 0.05, the judge's noise, and those of a reward model seldom differ by more
# RL_SETTINGS changes what METHOD_DEFAULTS in train_rl.py says about a method. The others: RL_LR (1e-6 for one update per batch, less for more of them),
# RL_TARGET_KL (0.005), RL_MAX_STEPS (420), RL_SAVE_EVERY (a checkpoint every 5 steps; must divide 20).
# Same data, reward, judge, sampling and length budget as baseline-mixed-v2r1; what differs is the update (rl_update.py, rl_extra.py, ../rl_algos).
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
known='grpo reinforce rloo reinforce_pp reinforce_pp_baseline dr_grpo dapo cispo gspo sapo luspo vespo clip_cov kl_cov high_entropy ppo prime luffy online_dpo rlhf'
if (( $# < 1 || $# > 2 )) || [[ " $known " != *" $1 "* ]] || [[ $# == 2 && $2 != --check ]]; then
  echo "Usage: bash run_rl.sh <algorithm> [--check]    algorithms: $known" >&2
  echo 'opd and its variants, sdpo, sdft: bash run_distill.sh. dpo and its variants, kto, best_of_n, reward_model: bash run_offline.sh.' >&2
  echo 'math_shepherd, ttrl and star are not among them: they need a result that can be checked or voted on, which a summary does not have.' >&2
  exit 2
fi
export RL_ALGO="$1"
run="baseline-mixed-${RL_ALGO//_/-}${RL_RUN_SUFFIX:-}"
source ./start_common.sh
need_card
if [[ "$RL_ALGO" == rlhf && -z "${RL_REWARD_MODEL:-}" && ! -f "$RL_STORAGE/checkpoints/baseline-mixed-reward-model/rewards.json" ]]; then
  echo 'rlhf learns from the scores of a reward model. Train it first: bash run_offline.sh reward_model' >&2
  exit 4
fi
if [[ $# == 1 ]]; then
  judge_key
  wandb_key
fi
key_facts "$run"
python_environment
# With RL_B2=1 and the four settings, B2 keeps a second copy of the checkpoints. Only when it is asked for: a copy has 11 GB, and rented machines bill the
# traffic (vast.ai) or send slowly. A run stays with what it was started with. With the copy a checkpoint is written every 20 steps, else every 5.
b2_settings() { [[ -n "${B2_BUCKET:-}" && -n "${B2_ENDPOINT:-}" && -n "${B2_KEY_ID:-}" && -n "${B2_APPLICATION_KEY:-}" ]]; }
here="$RL_STORAGE/checkpoints/$run"
if [[ "${RL_B2:-}" == 1 ]]; then
  if ! b2_settings; then
    echo 'Stopped. RL_B2=1 needs B2_BUCKET, B2_ENDPOINT, B2_KEY_ID and B2_APPLICATION_KEY.' >&2
    exit 2
  elif [[ -f "$here/rewards.json" ]]; then
    echo "Stopped. $run was started without a copy in B2 and cannot get one now. Leave RL_B2=1 out, or start anew under another name (RL_RUN_SUFFIX=-b2)." >&2
    exit 2
  fi
  export RL_SAVE_EVERY="${RL_SAVE_EVERY:-20}"
else
  if b2_settings && [[ ! -f "$here/rewards.json" ]]; then  # it may have been started with a copy, here or on another machine. Looking needs only a key that may read
    there=$(python -c 'import mixed_b2 as b; b.Store.__init__ = lambda self, c, n: self.__dict__.update(c=c, b=n); print(*b.connect().steps())') ||
      { echo "Stopped. B2 did not say whether it holds checkpoints of $run. Try again, or put B2_BUCKET= in front of the command to do without B2." >&2; exit 2; }
    [[ -z "$there" ]] || { echo "Stopped. B2 holds checkpoints of $run. RL_B2=1 goes on from them; RL_RUN_SUFFIX=-2 starts another run." >&2; exit 2; }
  fi
  export MIXED_LOCAL_ONLY=1
  echo "[B2] no copy: the checkpoints are only in $RL_STORAGE (RL_B2=1 makes one)"
fi
student_model
right_kernels "$STUDENT_MODEL_PATH" training writing
settings_for_the_trainer
if [[ "${2:-}" == --check ]]; then
  OPENAI_API_KEY="${OPENAI_API_KEY:-none}" python - <<'PY'
import shutil, torch, fla, causal_conv1d, train_rl as t
train, validation = t.load_split()
missing = t.keyfacts.missing([*train, *validation])
print(torch.cuda.get_device_name(), '| run', t.RUN_TAG, '|', t.ALGO_RULE)
print('train', len(train), 'validation', len(validation), '| meetings without key facts', len(missing), '| judge concurrency', t.JUDGE_CONCURRENCY)
if (found := t.reward_model())[0]:
    print('the training summaries are scored by the reward model', *found)
print(f'free on {t.STORAGE}: {shutil.disk_usage(t.STORAGE).free / 1e9:.0f} GB. A run keeps 3 checkpoints and writes the fourth, each about',
      '23 GB (two models)' if t.ALGO in t.COMPANIONS else '11 GB')
raise SystemExit(1 if missing else 0)
PY
  exit
fi
hand_over_keys
stamp "trainer: $run"
exec python -u train_rl.py
