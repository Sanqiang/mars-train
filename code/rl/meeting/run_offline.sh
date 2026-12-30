#!/usr/bin/env bash
# Trains offline, from summaries that the judge has already scored, or goes on where it stopped.
#   bash run_offline.sh dpo             one run per method, with its own checkpoints and W&B curve: baseline-mixed-dpo, ...
#   bash run_offline.sh --list          all methods in a line each: dpo, 35 variants of it, and what else learns from the same summaries
#   OFFLINE_SETTINGS='{"lr": 2e-6}' RL_RUN_SUFFIX=-lr2 bash run_offline.sh dpo        the same with other settings, under a name of its own. The settings of a
#                                       variant are the attributes of its class in ../rl_algos/dpo.py: '{"kind": "savage"}' for gpo, '{"alpha": 0.2}' for irpo
#   RL_MAX_STEPS=20 RL_RUN_SUFFIX=-trial bash run_offline.sh dpo                       a trial of 20 steps (a multiple of 20). Its learning rate rises and
#                                       falls within these 20, so it cannot be made longer later: a longer run needs another name
#   STUDENT_MODEL_PATH=/storage/checkpoints/baseline-mixed-v2r1/step_420 RL_RUN_SUFFIX=-from-v2r1 bash run_offline.sh mpo
#                                       from another model than the base, here from the best one of the GRPO run with its own old summaries (../toy/old_rollouts.py). Not with
#                                       those that mostly imitate: the old summaries are not as good as what it writes now. Or from the best checkpoint of best_of_n, as
#                                       DPO's paper advises it (see train_offline.py)
#   bash run_offline.sh dpo --check     only checks the machine, the data and the settings
#   python3 offline_data.py             only makes the training data and shows what is in them. Needs no GPU
# The judge is asked for the validations alone, 32 summaries every 20 steps. The reward model does not ask it at all.
# Everything stays in /storage, B2 is not used.
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
known=' dpo ipo simpo orpo kto best_of_n reviser reward_model'\
' slic gpo fdpo cdpo robust_dpo udpo exo discopop aot beta_dpo group_dpo irpo dpop cpo mpo sppo nca bco apo npo rdpo lndpo lddpo tdpo wpo'\
' odpo rpo modpo sdpo_softmax rrhf pro lipo spin rso trdpo '
list() {
  cat <<'TEXT'
From pairs of summaries of one meeting, a better and a worse one:
  dpo           the better one is to gain more probability against the base model than the worse one
  ipo           the same with a goal: a lead that is too large is pulled back
  simpo         without a reference model; compares means per token
  orpo          imitates the better one, and pushes the two apart a little
How much lead is enough:
  slic          a lead of 100 nats, then the pull ends at once (the hinge)
  gpo           other curves: "kind" truncated_quadratic, savage, exponential, logistic, squared, hinge
  fdpo          another distance to the base model (js). The better one is not pulled any further after a few nats
  cdpo          some labels are wrong: a goal for the lead
  robust_dpo    some labels are wrong: corrected for on average, with a stop that the paper does not have
  udpo          some labels are wrong: hopeless pairs are given up
  exo           the KL the other way round
  discopop      the loss a language model invented
  aot           compares all better ones with all worse ones, in order
  beta_dpo      beta changes from step to step, and unusual pairs are left out
  group_dpo     more weight for the source of meetings (AISHELL4 ...) it is worst at
Something that holds the better summary:
  irpo          dpo and the imitation of the better one, as in Llama 3
  dpop          a better one that becomes rarer than it was is held twice as hard (Smaug: 50 times)
  cpo           without a reference model, with imitation
  mpo           dpo, bco and imitation (InternVL)
  sppo          a goal for each of the two, up for one and down for the other
  nca           each of the two: from the improved model or from the base model?
  bco           each of the two: good or bad?
  apo           one up and one down, each for itself: "kind" zero or down
  npo           the worse one down, and imitation of the better one
The length and the single tokens:
  rdpo          a penalty per token of a longer summary
  lndpo         means per token, as in Tulu 3
  lddpo         the end of the longer summary counts less
  tdpo          also looks at the words the model did not write
  wpo           summaries the model would write itself count more
The scores themselves, or all four summaries of a meeting at once:
  odpo          a much better one has to lead by more
  rpo           the lead is to match the difference of the scores (NVIDIA)
  modpo         pairs by recall, precision in the margin
  sdpo_softmax  the best one against the others at once
  rrhf          the order of the four, and imitation of the best
  pro           the same as a softmax, place by place
  lipo          pairs weighted by what they change at the top of the order
Other pairs, or another reference:
  spin          people's summaries against its own, which it writes during the training. No judge at all
  rso           pairs among the summaries that are left after drawing them by their scores
  trdpo         the reference model follows
From single summaries:
  kto           each is good or bad
  best_of_n     imitates the good ones
  reviser       reads a bad one and imitates a better one. For sdzero of run_distill.sh
  reward_model  writes nothing: learns to give scores. For rlhf of run_rl.sh
TEXT
}
if [[ "${1:-}" == --list ]]; then list; exit; fi
if (( $# < 1 || $# > 2 )) || [[ "$known" != *" $1 "* ]] || [[ $# == 2 && $2 != --check ]]; then
  echo 'Usage: bash run_offline.sh <method> [--check]. The methods: bash run_offline.sh --list' >&2
  [[ "${1:-}" != online_dpo ]] || echo 'online_dpo writes new summaries: bash run_rl.sh online_dpo' >&2
  [[ "${1:-}" != step_dpo ]] || echo 'step_dpo needs somebody who finds the first mistake in a summary. It is only in the toy world: python toy/train_dpo.py step_dpo' >&2
  exit 2
fi
method="$1"
run="baseline-mixed-${method//_/-}${RL_RUN_SUFFIX:-}"
source ./start_common.sh
unset RL_SETTINGS  # settings of an online method: the validation process, a part of train_rl.py, would refuse them
need_card
if [[ $# == 1 ]]; then
  [[ "$method" == reward_model ]] || judge_key
  wandb_key
fi
key_facts "$run"
# The data are made once, from the rollouts of v2 and v2r1 (those of v1 are only counted). Every method learns from the same files.
stamp 'training data'
python3 offline_data.py
python_environment
student_model
right_kernels "$STUDENT_MODEL_PATH" training writing
settings_for_the_trainer
if [[ "${2:-}" == --check ]]; then
  python - "$method" <<'PY'
import shutil, torch, fla, causal_conv1d, train_offline as t
train, validation = t.base.load_split()
lines, steps, rule = t.plan()
missing = [] if t.RANKS else t.keyfacts.missing(validation)
print(torch.cuda.get_device_name(), '| run', t.RUN, '|', rule)
print(steps, 'steps from', len(lines), 'lines | train', len(train), 'validation', len(validation), '| validation meetings without key facts', len(missing))
print(f'free on {t.base.STORAGE}: {shutil.disk_usage(t.base.STORAGE).free / 1e9:.0f} GB. A run keeps 3 checkpoints and writes the fourth, each about',
      '15 GB (with the reference model)' if t.VARIANT and t.VARIANT.follow else '11 GB')
raise SystemExit(1 if missing else 0)
PY
  exit
fi
hand_over_keys
stamp "trainer: $run"
exec python -u train_offline.py "$method"
