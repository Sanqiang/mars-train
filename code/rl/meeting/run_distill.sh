#!/usr/bin/env bash
# Trains the meeting summarizer by distillation, or goes on where it stopped.
#   bash run_distill.sh opd                  a stronger model of the same family is the teacher, Qwen3.5-9B. No judge in training
#   bash run_distill.sh opd --score          first: what that teacher itself gets on the validation meetings. The student will hardly get more
#   bash run_distill.sh sdpo                 the model is its own teacher, which also reads what the judge found. As many judge requests as GRPO
#   bash run_distill.sh sdft                 the model is its own teacher, which also reads the summary a person wrote. No judge in training
#   bash run_distill.sh --list               all methods in a line each: those three and 36 variants of opd
#   bash run_distill.sh gopd --check         only checks the machine, the data, the teacher and the settings
#   DISTILL_SETTINGS='{"lr": 5e-6}' RL_RUN_SUFFIX=-lr5 bash run_distill.sh sdft      with other settings (train_distill.py), under a name of its own
# The teacher, for the methods that need a stronger one:
#   OPD_TEACHER=Qwen/Qwen3.8-27B OPD_TEACHER_BITS=4 RL_RUN_SUFFIX=-27b bash run_distill.sh opd        a name on Hugging Face or a folder, and a name of its
#                                            own for the run. A 27B only fits next to the student when it is packed to 4 bits
#   OPD_TEACHERS='{"Qwen/Qwen3.5-9B": 1, "/storage/.../step_420": 1, "base": -1}' RL_RUN_SUFFIX=-mix bash run_distill.sh opd --score
#                                            one teacher made of several models: the sum of their logarithms with these weights. "base": the student's start
#   OPD_TEACHERS='{"AISHELL4": "Qwen/Qwen3.5-9B", "other": "/storage/.../step_420"}' bash run_distill.sh mopd     one teacher per source of the meetings
#   OPD_CONTEXT=/notebooks/experience.txt bash run_distill.sh opcd                    a text of your own that is to become part of the weights
#   DISTILL_SETTINGS='{"show_facts": true}' OPD_TEACHER=Qwen/Qwen3.5-2B bash run_distill.sh opd --score          what the teacher of opsd gets: the student
#                                            itself, reading the key facts. If that is no better than the student alone, opsd has nothing to teach
# One run per method: its own checkpoints, rollouts and W&B curve (baseline-mixed-sdpo). Everything stays in /storage, B2 is not used.
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
STRONG=' opd distillm distillm2 fdistill akl lsm veto eopd tml minillm gopd vopd aopd reopold tropd tip taopd fireopd iwopd skd prefixopd lightning mopd kdrl uniopd scope gold alm gad '
SELF=' sdpo sdft opsd opcd crisp purified rlsd rlcsd srpo sdzero '
list() {
  cat <<'TEXT'
A stronger model teaches (OPD_TEACHER, Qwen3.5-9B if nothing is said). No judge in training:
  opd         GKD: the forward KL between the two tables at every token
  distillm    the skewed reverse KL, and old summaries used again
  distillm2   two of the four summaries are the teacher's; each kind has its own direction of the KL
  fdistill    the total variation distance, on summaries of both
  akl         forward and reverse KL, weighted token by token
  lsm         the reverse KL among the teacher's 32 likeliest words
  veto        a target between student and teacher that moves to the teacher
  eopd        the reverse KL, and the forward KL where the teacher is unsure
  tml         one number per written token, as in the Thinking Machines blog
  minillm     the reverse KL of whole summaries; the teacher helps writing
  gopd        G-OPD / ExOPD: beyond the teacher
  vopd        tml with less noise
  aopd        tml where the teacher likes the token better, else the forward KL
  reopold     tml with a limit for punishments; later only where the student is unsure
  tropd       tml where the teacher could have written the token, else the forward KL
  tip         only the half of the tokens that matters most
  taopd       only the tenth from which something can be learned
  fireopd     without the summaries the teacher finds unlikeliest, the other tokens weighted
  iwopd       the beginning of a summary counts more
  skd         the student writes, the teacher replaces words it would never take
  prefixopd   only the beginning is written, from step to step more
  lightning   learns from old summaries: {"rollouts": "baseline-mixed-v2r1"}
  mopd        several teachers, one per source of the meetings (OPD_TEACHERS)
The teacher has other words, or shows only its texts. No judge in training:
  gold        words that both have by name, the rest by size
  alm         only how likely both find each piece of the text
  gad         first it imitates the teacher's summaries, at last a discriminator scores its own. OPD_TEACHER= (empty): those people wrote
A stronger model teaches and the judge scores every summary, as in GRPO:
  kdrl        GRPO and tml added up
  uniopd      the scores correct the teacher
  scope       good summaries are repeated, the others distilled
The model teaches itself. No judge in training:
  sdft        its teacher reads the summary a person wrote
  opsd        its teacher reads the key facts
  opcd        its teacher reads how to write a good summary (OPD_CONTEXT)
  crisp       its teacher is told to be brief. For a model that fills its length budget: STUDENT_MODEL_PATH=.../baseline-mixed-v2r1/step_420
  purified    opsd without what any list in the prompt does
The model teaches itself and the judge scores every summary:
  sdpo        its teacher reads what the judge found
  rlsd        GRPO; the teacher says which tokens earned the score
  rlcsd       the same from the difference between a better and worse summaries
  srpo        GRPO for the better summaries, sdpo for the others
  sdzero      its teacher reads the summary and "good" or "not good". First: bash run_offline.sh reviser
TEXT
}
if [[ "${1:-}" == --list ]]; then list; exit; fi
if (( $# < 1 || $# > 2 )) || [[ "$STRONG$SELF" != *" $1 "* ]] || [[ $# == 2 && $2 != --check && $2 != --score ]]; then
  echo 'Usage: bash run_distill.sh <method> [--check | --score]. The methods: bash run_distill.sh --list' >&2
  exit 2
fi
export DISTILL_ALGO="$1"
if [[ "$STRONG" == *" $1 "* ]]; then
  # About one pass over the 1,643 meetings; two for skd, which takes 16 at a time. With 420 a run that has ended goes on from there, but not one of a method in
  # which something changes with the share of the steps (distillm distillm2 veto reopold tropd prefixopd): it needs its final number from the start.
  export RL_MAX_STEPS="${RL_MAX_STEPS:-200}"
  if [[ -z "${OPD_TEACHERS:-}" ]]; then
    [[ "$1" == gad ]] || OPD_TEACHER="${OPD_TEACHER:-Qwen/Qwen3.5-9B}"
    export OPD_TEACHER="${OPD_TEACHER-Qwen/Qwen3.5-9B}"
  else
    export OPD_TEACHERS OPD_TEACHER=
  fi
  if [[ -n "${OPD_TEACHER:-}" && ! -s "$OPD_TEACHER/config.json" && ! "$OPD_TEACHER" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]]; then
    echo "OPD_TEACHER is neither the folder of a model nor a name on Hugging Face: $OPD_TEACHER" >&2
    exit 2
  fi
  if [[ -n "${OPD_TEACHER_BITS:-}" && "$OPD_TEACHER_BITS" != 4 ]]; then
    echo 'OPD_TEACHER_BITS is 4, or empty for a teacher in BF16' >&2
    exit 2
  fi
else
  # opsd and crisp: the papers stop after 100 steps and warn of going on; crisp's teacher is told to be brief again after every renewal. In rlsd something changes
  # with the share of the steps: it needs its final number from the start.
  case "$1" in
    opsd|crisp) export RL_MAX_STEPS="${RL_MAX_STEPS:-100}" ;;
    sdpo|sdft) ;;
    *) export RL_MAX_STEPS="${RL_MAX_STEPS:-200}" ;;
  esac
  export OPD_TEACHER= OPD_TEACHERS=
  [[ "${2:-}" != --score ]] || { echo "--score is for a stronger teacher. $1 is taught by the model itself" >&2; exit 2; }
fi
if [[ "$1 ${2:-}" == 'mopd --score' ]]; then
  echo 'The teachers of mopd are scored one by one: OPD_TEACHER=<one of them> bash run_distill.sh opd --score' >&2
  exit 2
fi
if [[ "$1" == mopd && -z "${OPD_TEACHERS:-}" ]]; then
  echo 'mopd needs a teacher for every source of the meetings: OPD_TEACHERS, see the head of this file' >&2
  exit 2
fi
if [[ -n "${OPD_CONTEXT:-}" && ! -s "$OPD_CONTEXT" ]]; then
  echo "OPD_CONTEXT is no file with text: $OPD_CONTEXT" >&2
  exit 2
fi
source ./start_common.sh
need_card
[[ "${2:-}" == --check ]] || judge_key
[[ $# == 2 ]] || wandb_key
run="baseline-mixed-$DISTILL_ALGO${RL_RUN_SUFFIX:-}"
key_facts "$run"
python_environment
student_model
right_kernels "$STUDENT_MODEL_PATH" training writing
teacher_model() {  # <folder or name>: puts the folder into LOCAL_MODEL. Fixed versions: a run only goes on with the teacher it was started with
  LOCAL_MODEL="$1"
  [[ ! -s "$1/config.json" ]] || return 0
  case "$1" in  # 5, 19 and 56 GB
    Qwen/Qwen3.5-2B) local_model "$1" 15852e8c16360a2fea060d615a32b45270f8a8fc ;;  # the student itself, see the head of this file
    Qwen/Qwen3.5-9B) local_model "$1" c202236235762e1c871ad0ccb60c8ee5ba337b9a ;;
    Qwen/Qwen3.8-27B) local_model "$1" 37561816e66b5b9153b1b64c10968c18c1e6f4a0 ;;
    *) local_model "$1" main ;;
  esac
}
if [[ -n "${OPD_TEACHERS:-}" ]]; then
  while IFS= read -r name; do
    teacher_model "$name"
    right_kernels "$LOCAL_MODEL" writing
    OPD_TEACHERS=$(python -c 'import json, sys; t, a, b = json.loads(sys.argv[1]), *sys.argv[2:]; print(json.dumps({(b if k == a else k): (b if v == a else v) for k, v in t.items()}))' \
      "$OPD_TEACHERS" "$name" "$LOCAL_MODEL")
  done < <(python -c 'import json, sys; t = json.loads(sys.argv[1]); print("\n".join(sorted({v if isinstance(v, str) else k for k, v in t.items()} - {"base"})))' "$OPD_TEACHERS")
elif [[ -n "${OPD_TEACHER:-}" ]]; then
  teacher_model "$OPD_TEACHER"
  right_kernels "$LOCAL_MODEL" writing
  OPD_TEACHER="$LOCAL_MODEL"
fi
if [[ -n "${OPD_TEACHER_BITS:-}" ]] && ! python -c 'import accelerate' 2>/dev/null; then
  uv pip install accelerate==1.16.0  # transformers needs it for a packed model
fi
settings_for_the_trainer
if [[ "${2:-}" == --check ]]; then
  OPENAI_API_KEY="${OPENAI_API_KEY:-none}" python - <<'PY'
import torch, fla, causal_conv1d, train_distill as t
info = {}
train, validation = t.base.load_split(meetings_info=info)
missing = t.keyfacts.missing([*train, *validation])
print(torch.cuda.get_device_name(), '| run', t.RUN, '|', t.SETTINGS, '|', t.base.settings_of(t.METHOD))
print('train', len(train), 'validation', len(validation), '| meetings without key facts', len(missing), '| to learn from', len(t.learnable(info['train'], train)))
if t.ALGO == 'sdft':
    share = sorted(t.keyfacts.summary_length(m['reference']) / t.keyfacts.length_budget(x) for x, m in zip(train, info['train']) if (m['reference'] or '').strip())
    print('meetings with a summary by a person', len(share), '| its length as a share of the length asked for: median %.2f' % share[len(share) // 2])
print('teacher', t.who())
from transformers import AutoConfig, AutoTokenizer
words = lambda folder: (AutoTokenizer.from_pretrained(folder), AutoConfig.from_pretrained(folder).get_text_config().vocab_size)
mine = words(t.base.STUDENT_MODEL_PATH)
for folder in sorted({x for x in (t.TEACHERS if t.MIXED else t.TEACHERS.values()) if x != 'base'} or {t.TEACHER} - {''}):
    if t.ALGO in ('gold', 'alm'):
        theirs = words(folder)
        t.distill_words.check(mine[0], 'student'), t.distill_words.check(theirs[0], 'teacher')
        print(folder, '| other words: %d of its %d are also the student\'s' % (len(t.distill_words.shared_words(mine[0], theirs[0])[0]), theirs[1]))
    else:
        t.distill_teacher.require_same_words(*mine, *words(folder))
        print(folder, '| same words and chat format')
raise SystemExit(1 if missing else 0)
PY
  exit
fi
hand_over_keys
if [[ "${2:-}" == --score ]]; then
  stamp "score of the teacher ${OPD_TEACHERS:-$OPD_TEACHER}"
  exec python -u train_distill.py --score
fi
stamp "trainer: $run"
exec python -u train_distill.py
