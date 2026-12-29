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
need_a100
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
# B2 keeps a second copy of the checkpoints. Without its four settings the run stays on this machine's disk, and a run that was started like that
# goes on like that: the scores of its checkpoints are only there. vast.ai bills the traffic, 11 GB for every copy: there it is made only with RL_B2=1,
# and then every 20 steps instead of 5.
if [[ -z "${B2_BUCKET:-}" || -z "${B2_ENDPOINT:-}" || -z "${B2_KEY_ID:-}" || -z "${B2_APPLICATION_KEY:-}" || -f "$RL_STORAGE/checkpoints/$run/rewards.json" ]]; then
  export MIXED_LOCAL_ONLY=1
  echo "[B2] not used: checkpoints only in $RL_STORAGE"
elif on_vast && [[ "${RL_B2:-}" != 1 ]]; then
  export MIXED_LOCAL_ONLY=1
  echo "[B2] not used: checkpoints only in $RL_STORAGE. vast.ai bills the traffic. RL_B2=1 copies them all the same, about 240 GB for 420 steps;" \
       'a run that was started with it goes on only with it.'
elif on_vast; then
  export RL_SAVE_EVERY="${RL_SAVE_EVERY:-20}"
fi
student_model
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
