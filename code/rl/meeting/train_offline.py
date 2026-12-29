"""Trains the meeting summarizer from summaries that the judge has already scored (offline_data.py). Start with: bash run_offline.sh <method>

  dpo ipo simpo orpo   learn from pairs of summaries of one meeting: the better one is to become likelier than the worse one
  irpo dpop ...        the variants of dpo (rl_algos/dpo.py), 35 of them: bash run_offline.sh --list
  kto                  learns from the same summaries one by one, each marked good or bad
  best_of_n            imitates the better ones that are good enough: STaR's filtering (without its hints) and DeepSeek-R1's second supervised round
  reviser              the first phase of SD-Zero: reads a summary and whether it was good, and imitates a better one. Then: bash run_distill.sh sdzero
  reward_model         writes no summaries. The model gets one number as its output and learns to put summaries in the judge's order

No summary is written or paid for during the training. Only the validation writes and pays, 32 summaries every 20 steps, as in the GRPO run. The reward
model needs no judge at all: its exam is the order of summaries of 100 meetings it was not taught. The exception is spin. It learns to tell people's
summaries from its own, and those it writes itself, 2 per meeting in every step. That takes time, but no judge.

A step is 32 summaries, 2 pairs of each of 8 meetings (reward model: 8 summaries of each of 4). Eight meetings are what the GRPO run had per step too, so its
curves and these can be laid over each other: after about 200 steps every meeting has been seen once, after about 400 twice, the second time with other
summaries (spin has only the 1,063 meetings with a person's summary). Batch n is always the same lines of the data file, so the number of the last step is all
that a restart has to know about the data.
Everything around the step comes from train_rl.py: the prompt, the optimizer, the checkpoints, the validation.

Every method starts from the base model, so that they can be compared. But it has not written the pairs itself; the GRPO runs that came from it have. For
such data DPO's paper (sec. 4) advises to imitate the better answers first and to take that model as start and reference. For this, STUDENT_MODEL_PATH is
set to the best checkpoint of best_of_n, and the run gets a name of its own. Or to v2r1's best one, which then goes on learning from its own old
summaries: in one small world that is worth as much as running GRPO as long again (toy/old_rollouts.py), in the other nothing (toy/table_world.py). Who has
written the old summaries matters: if they are better than what the start can do, imitate them too (mpo irpo cpo orpo), if not, only compare.

What to watch. The losses compare. They also fall when both summaries become rarer and the worse one falls faster, and then the model forgets how to
write (offline/logp_better and gain_better go down). And if the better summaries are the longer ones, the model learns above all to write more, while the
reward has a length budget (offline/tokens_better against tokens_worse, and what it really writes: val_detail/length_to_budget)."""
import json
import math
import os
import sys
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from time import perf_counter
from types import SimpleNamespace

METHOD = sys.argv[1] if len(sys.argv) > 1 else ''
RUN = f"baseline-mixed-{METHOD.replace('_', '-')}{os.getenv('RL_RUN_SUFFIX', '')}"
os.environ.setdefault('MIXED_SAVE_DIR', f"{os.getenv('RL_STORAGE', '/storage')}/checkpoints/{RUN}")
os.environ['GRPO_REWARD_RECALL'] = '0.5'  # the mean of precision and recall, by which the data are scored

import offline_data  # before train_rl: it chooses the online method whose name that needs
import distill_teacher
import torch
import train_rl as base
import mixed_archive as archive
import mixed_keyfacts as keyfacts
import mixed_metrics as diag
from mixed_b2 import STOPPING
from mixed_validation import ValidationLogger, save_text
from rl_algos.dpo import DPO_VARIANTS, Answer, Group
from rl_algos.preference import NEEDS_REFERENCE, PAIRWISE, kto, mismatched, reference_point, reward_model_loss, token_weights
from rl_extra import SCALE
from rl_store import LocalStore, write
from rl_update import answer_states, end_states, halving, micro_slices, token_scores
from torch.utils.checkpoint import checkpoint

print = archive.log

# ---------------------------------------------------------------- settings
# OFFLINE_SETTINGS, a JSON object, changes them, for example '{"beta": 0.1}'; give such a run a name of its own with RL_RUN_SUFFIX.
#
# DPO and most others look at ln pi/pi_ref of a whole summary, a sum over its tokens. So their constants belong to a length, and those of the papers to texts of
# 40 to 300 tokens. DPO comes to rest where beta x lead equals the odds with which the order of two summaries can be told at all for a meeting it has not seen.
# If it gets two of three pairs right, that is ln 2 = 0.7: a lead of 0.7 / beta. (3 / beta, where the pull is down to 5% of its largest value, is only reached
# by pairs it knows for sure.) With the usual beta of 0.1 it would rest at 7 nats, 0.01 per token. The value here is 0.01, about what others use for texts of
# this length: 70 nats.
#
# All constants have been tried in toy/table_world.py, a small world with summaries of 600 tokens, in which a GRPO run does what v2r1 did. There 400 steps of
# dpo from that run's old summaries lift the score from 0.54 to 0.58 with beta 0.025, to 0.62 with 0.01 and to 0.71 with 0.003, and the model then stands 0.05,
# 0.10 and 0.45 nats per token away from its start (v2r1: 0.22 around step 120, 0.37 at the end). But that world cannot show a model that forgets how to write,
# and in the one of tests/rehearse_offline.py that is what happened with the smallest. So 0.01, and 0.005 if the validation is still rising at the end. Those
# that also imitate the better summary (orpo cpo irpo mpo dpop) forgive a wrong beta, the others do not.
#
# IPO: its goal is 1 / (2 tau) = 220 nats, and it rests at a third of that when two of three pairs are right. SimPO compares means per token, without a
# reference model; the usual 2.5 to 10 do not depend on the length. ORPO has no constant of this kind. What holds it is the imitation of the better one, three
# to five times as strong as its pull at the pair with lambda 0.25. KTO pulls at every summary by itself. Old summaries that are bad for v2r1 are still better
# than those of the base model, so pushing them down unlearns something at first.
#
# Batches: the papers take 64 (DPO) or 128 pairs (SimPO) at a time, of tens of thousands. Here are at most 6,572, and 16 at a time make 400 steps of them.
#
# Learning rates: Adam moves every weight by about the rate, whatever the size of the gradient, so the sum of the rates is the length of the way. DPO: the
# paper's 1e-6, which was also the GRPO run's, with this model and this optimizer. With learning_rate() below, 400 steps are as long a way as 220 of that
# run, which had learned nearly everything by then. IPO: the same. SimPO: 5e-7, the middle of its range (3e-7 to 1e-6), as there is no reference model to
# hold it near the start. KTO: 2e-6 (its paper: 2 to 10 times DPO's). ORPO: 5e-6, less than its 8e-6 for models that had never been taught to answer; lambda
# as for Phi-2, which is almost as small. Imitation: 1e-5 (1e-5 in ORPO's paper, 2e-5 in SimPO's). The reward model: 1e-5, about InstructGPT's 9e-6.
DEFAULTS = dict(dpo=dict(lr=1e-6, beta=0.01), ipo=dict(lr=1e-6, tau=1 / 440), simpo=dict(lr=5e-7, beta=5.0, gamma=0.0), orpo=dict(lr=5e-6, lam=0.25),
                kto=dict(lr=2e-6, beta=0.05),
                best_of_n=dict(lr=1e-5, least=0.7),  # the lowest score that is imitated. Half of all summaries of the GRPO run were above 0.68
                reviser=dict(lr=1e-5, least=0.6),  # it has to learn to correct, so the better summary of nearly every pair will do
                reward_model=dict(lr=1e-5))
# The variants of dpo: beta 0.01 where the pull fades like dpo's, and for the others what moves the model about as far in that small world. What else there is:
#   cdpo robust_dpo udpo   the share of wrong labels. The judge's noise turns less than 1 in 100 of our pairs round, 3 in 100 if it is larger than measured
#                          (offline_data.MIN_GAP). cdpo takes 5%, robust_dpo 1% and a stop, as its pull never ends and has ruined the model of the rehearsal.
#                          For udpo it is only a limit, 10%; its paper takes 44%, but then it gives up pairs so readily that in the toy world the model forgot
#                          how to add
#   exo                    the same: 5%, so that its goal is not 7 / beta but 3 / beta
#   gpo slic rso           have a goal, 1 / beta, up to which the hinge of the last two pulls with all its strength
#   fdpo                   js does not pull the better one any further after 4 nats, that is its idea, so it learns little here. forward and alpha 0.5 are for
#                          short texts (see its class)
#   group_dpo              the sources can differ in how noisy their scores are, and the noisiest would take all the weight: only half of it follows the losses
#   discopop               without its dent (tau 0.2); with small steps no pair would get over it
#   dpop                   lam 1. With the paper's 50 only the imitation is left: of two summaries that differ everywhere the better one is often below its
#                          start
#   cpo                    has no reference, and ln pi of two summaries differs by 90 nats only because one is longer. With 0.1 this alone would decide what is
#                          learned
#   npo                    the imitation has to be as strong as the push down, which is 1 at every token at first: 1000 / 600. Without it the model forgets how
#                          to write
#   sppo nca               as in their papers, for four summaries with scores in the case of nca. sppo's goals are 500 nats away; its square also punishes how
#                          far all have moved
#   lndpo                  Tulu 3's 5, for a mean per token: 5 / 600 per nat
#   rdpo                   points per token of a longer summary. The difference in length is about 100 tokens, so 0.001 moves a pair by 0.1. With 0.005 the
#                          length decided, not the score
#   lddpo                  see full_ref in its class: with True the pairs do not begin at 0
#   tdpo                   alpha 0.1. With the paper's 0.5 it stands still after 0.05 nats per token, whatever beta is
#   rpo odpo modpo lipo    these use the scores themselves. The judge's go from 0 to 1 with an error of 0.05. For rpo a difference of d is right with the chance
#                          sigmoid(24 d); modpo takes 17, lipo turns the scores into chances to win, and odpo's paper has 1 to 7 points, so 6 times as much
#   rrhf pro               compare means per token, so the imitation, a sum in the papers, has to be a mean too, or small
#   spin                   people write in another style, which the model learns to tell at once, so a larger beta. A new round after every 90 steps, three in
#                          all
#   trdpo                  the reference becomes a copy of the model after every 100 steps, and the way begins anew, so a larger beta. In its paper frequent
#                          copies lost on summaries, and in the toy world the beta that is right without copies ruined the model
LONG = dict(slic=dict(normed=True, beta=0.01), gpo=dict(beta=1 / 220), fdpo=dict(beta=0.02), cdpo=dict(beta=0.01, flipped=0.05), robust_dpo=dict(beta=0.01, flipped=0.01, stop=3.0),
            udpo=dict(beta=0.015, flipped=0.1), exo=dict(beta=0.01, flipped=0.05, heat=0.05), discopop=dict(beta=0.0125, tau=0.2), aot=dict(beta=0.025), beta_dpo=dict(beta=0.015),
            group_dpo=dict(beta=0.01, step=0.2, robust=0.5), irpo=dict(beta=0.01), dpop=dict(beta=0.006, lam=1.0), cpo=dict(beta=0.01), mpo=dict(beta=0.01), sppo=dict(beta=1e-3),
            nca=dict(beta=0.01, heat=0.1), bco=dict(beta=0.01), apo=dict(beta=0.03), npo=dict(beta=0.05, keep=1000.0), rdpo=dict(beta=0.01, alpha=0.001), lndpo=dict(beta=5.0),
            lddpo=dict(beta=0.01, full_ref=False), tdpo=dict(beta=0.006, alpha=0.1), wpo=dict(beta=0.01), odpo=dict(beta=0.0125, scale=6.0), rpo=dict(beta=0.01, scale=24.0),
            modpo=dict(beta=0.015, scale=17.0), sdpo_softmax=dict(beta=0.01, gap=0.05), rrhf=dict(lr=2e-6, whole=False), pro=dict(lr=2e-6, scale=10.0, imitate=0.001),
            lipo=dict(beta=0.01, noise=0.05), spin=dict(beta=0.02, follow=1.0, every=90), rso=dict(beta=0.01), trdpo=dict(beta=0.03, follow=1.0, every=100))
VARIANTS = {name: kind for name, kind in DPO_VARIANTS.items() if name != 'step_dpo'}  # that one needs somebody who finds the first mistake in a summary


def constants(name, given):
    """The row of LONG for a variant, with the beta of the other kind where a setting makes a loss that fades out of one with a goal, or the other way round."""
    row = dict(LONG[name])
    if name == 'gpo' and given.get('kind') in ('logistic', 'exponential', 'savage', 'hinge'):
        row['beta'] = LONG['irpo']['beta']
    if name == 'group_dpo' and given.get('squared'):
        row['beta'] = LONG['gpo']['beta']
    return row


if METHOD not in {**DEFAULTS, **VARIANTS}:
    raise SystemExit(f'Start with: bash run_offline.sh {" | ".join({**DEFAULTS, **VARIANTS})}')
GIVEN = json.loads(os.getenv('OFFLINE_SETTINGS') or '{}')
SETTINGS = {**(DEFAULTS.get(METHOD) or {'lr': 1e-6, **constants(METHOD, GIVEN)}), **GIVEN}
if METHOD in DEFAULTS and SETTINGS.keys() != DEFAULTS[METHOD].keys():
    raise SystemExit(f'{METHOD} has only these settings: {", ".join(DEFAULTS[METHOD])}')
CONSTANTS = {name: value for name, value in SETTINGS.items() if name != 'lr' and (METHOD in VARIANTS or name != 'least')}  # what the loss itself takes
try:
    VARIANT = VARIANTS[METHOD](**CONSTANTS) if METHOD in VARIANTS else None  # takes every attribute of its class
except TypeError as problem:
    raise SystemExit(f'{problem}. Its settings: lr and the attributes of its class in rl_algos/dpo.py') from None
if METHOD == 'modpo' and VARIANT.goal not in ('precision', 'recall'):
    raise SystemExit(f'modpo: goal is precision or recall, not {VARIANT.goal}')
RANKS, IMITATES = METHOD == 'reward_model', METHOD in ('best_of_n', 'reviser')
COMPARES = METHOD in NEEDS_REFERENCE or bool(VARIANT and 'ref' in VARIANT.needs)  # with a reference model
LINES = 4 if RANKS else 16 if METHOD == 'reviser' else 8  # of the data file per step, each with one meeting
OWN = 2  # spin: summaries that the model writes for a meeting, as many as the others have pairs of it
SAVE_EVERY = 10  # steps, or a few more while a validation is running. The GRPO run saved every 5, but its steps took almost two minutes

diag.LAYOUT += tuple((f'offline/{name}', f'offline/{name}', text) for name, text in dict(
    loss='the loss of the batch',
    logp_better='ln p per token of the better summaries. If it keeps falling, the model forgets how to write',
    logp_worse='ln p per token of the worse summaries',
    gain_better='ln pi/pi_ref per token of the better summaries: how much likelier they have become (trdpo and spin: since the reference was renewed)',
    gain_worse='the same for the worse ones',
    right_order='share of the pairs that the model itself puts in the right order',
    tokens_better='length of the better summaries, in tokens',
    tokens_worse='length of the worse ones',
    reference_point="KTO's z0",
    memory_middle='beta_dpo, bco, mpo: the running mean of beta x the lead, or of beta x the gain of both kinds of summaries',
    memory_wide='beta_dpo: the running spread of beta x the lead',
    **{f'memory_{s}': f'group_dpo: the weight that the losses give to the meetings of {s}, before the equal share is added' for s in ('AISHELL4', 'AliMeeting', 'VCSum_full', 'VCSum_segment')},
    learning_rate='the learning rate',
    exam="reward model: share of pairs of unknown meetings in the judge's order. The own judge model: 0.77 untrained, 0.85 after 200 steps",
    exam_other_meeting='the same with every summary behind another meeting. As high as the exam: the model does not read the meeting',
    exam_prefers_longer='reward model: how often it prefers the longer summary of a pair',
    judge_prefers_longer='how often the judge does').items())
diag.TRAINING_SECTIONS += ('offline',)


# ---------------------------------------------------------------- the data and the schedule

def demonstrations(lines):
    """What best_of_n imitates: the better summary of every pair, if its score is good enough."""
    good = lambda line: [a for i, _ in line['pairs'] if (a := line['answers'][i])['score'] >= SETTINGS['least']]
    return [dict(line, answers=some, pairs=[]) for line in lines if (some := good(line))]


def corrections(lines):
    """What the reviser imitates, SD-Zero's revision examples, made of the pairs of old summaries: after the worse one and 'not good' the better one; after a
    good one and 'good' another good one of the same meeting, if there is one. Each stands in a line of its own, as each has its own prompt.
    The paper also trains the model to write a first try, the verdict and the second try in one go. Here a summary is all it may write."""
    out = []
    for line in lines:
        pairs = [(line['answers'][i], line['answers'][j]) for i, j in line['pairs'] if line['answers'][i]['score'] >= SETTINGS['least']]
        for k, (better, worse) in enumerate(pairs):
            for shown, wanted in ((worse, better), (better, pairs[k - 1][0])):
                if shown is not wanted:
                    out.append(dict(line, answers=[wanted], pairs=[], extra=distill_teacher.VERDICT[shown is better].format(shown['text'])))
    return out


def start():
    """A mark of the model that the run starts from and is compared with. It is the same wherever the folder lies: a piece of its largest weight file."""
    file = max(Path(base.STUDENT_MODEL_PATH).glob('*.safetensors'), key=lambda f: f.stat().st_size)
    with open(file, 'rb') as f:
        f.seek(file.stat().st_size // 2)
        return sha256(f.read(1 << 20)).hexdigest()[:12]


def plan():
    """(the lines to learn from, the number of steps, the rule: everything that must stay the same when the run is started again)."""
    lines, mark = offline_data.load('groups' if RANKS else METHOD if METHOD in ('rso', 'spin') else 'pairs')
    if IMITATES:
        lines = demonstrations(lines) if METHOD == 'best_of_n' else corrections(lines)
    whole = base.VALIDATE_EVERY_STEPS  # the last step is validated
    steps = min(base.MAX_STEPS, len(lines) // LINES) // whole * whole
    if not steps:
        raise SystemExit(f'Nothing to do: the first validation is after {whole} steps, the data are enough for {len(lines) // LINES} and '
                         f'RL_MAX_STEPS is {base.MAX_STEPS}')
    rule = dict(SETTINGS, algo=METHOD, lines=LINES, steps=steps, data=mark, start=start(), reward=keyfacts.rule(),
                **(dict(texts=distill_teacher.TEXTS) if METHOD == 'reviser' else {}), **(dict(method=base.settings_of(VARIANT)) if VARIANT else {}))
    return lines, steps, json.dumps(rule, sort_keys=True)


def learning_rate(step, steps):
    """Up in a straight line over the first tenth of the steps, then down along half a cosine to a tenth (SimPO and ORPO: 10% warm-up, cosine)."""
    warm = max(1, steps // 10)
    down = (1 + math.cos(math.pi * max(0, step - warm) / (steps - warm))) / 2
    return SETTINGS['lr'] * min(1, step / warm) * (0.1 + 0.9 * down)


def encode(tokenizer, transcripts, lines, device):
    """The token ids of some lines. Every summary stands behind the prompt of v2r1 and is closed with the end token of the chat, at which the sampler
    stops. One that was cut off gets none: it never came to its end."""
    batch = []
    for line in lines:
        transcript, extra = transcripts[line['meeting']], line.get('extra')
        prompt = distill_teacher.teacher_prompt(tokenizer, transcript, extra) if extra else base.build_prompt_ids(tokenizer, transcript, base.MAX_PROMPT_TOKENS)
        answers = [tokenizer(a['text'], add_special_tokens=False, return_tensors='pt')['input_ids'] for a in line['answers']]
        end = torch.tensor([[tokenizer.eos_token_id]])
        whole = [torch.cat((prompt, x, end) if a['ended'] else (prompt, x), 1).to(device) for a, x in zip(line['answers'], answers)]
        batch.append(dict(question=line['meeting'], prompt_len=prompt.size(1), pairs=line['pairs'], sequences=whole, source=line.get('source'),
                          about=[about(a) for a in line['answers']]))
    return batch


def about(answer):
    """What the judge said of a summary: the score, and its two halves for modpo, with the same length factor. Without it a summary of two budgets would be a
    better one again."""
    factor = answer['score'] / answer['quality'] if answer.get('quality') else 0.0
    return dict(score=answer.get('score', 0.0), goals={name: factor * answer.get(name, 0.0) for name in ('precision', 'recall')})


def self_play(reference, tokenizer, transcripts, batch, step):
    """spin: the reference, which is the model at the beginning of the round, writes OWN summaries for every meeting, and the one that a person wrote is better
    than each of them. The random numbers belong to the step: one that is made again after a stop gets the same summaries."""
    ends = reference.generation_config.eos_token_id
    ends = sorted({*(ends if isinstance(ends, (list, tuple)) else [ends]), tokenizer.eos_token_id} - {None})
    prompts = [line['sequences'][0][:, :line['prompt_len']] for line in batch]
    archive.begin(step, 0, [line['question'] for line in batch], transcripts, prompts, tokenizer)  # what is written is kept in the archive, as in the GRPO run
    base.GROUP_SIZE = OWN
    torch.manual_seed(base.SEED + step)
    written = base.generate_meetings(reference, tokenizer, prompts, ends)
    nobody = dict(score=0.0, goals=dict(precision=0.0, recall=0.0))
    return [dict(line, sequences=[*line['sequences'], *own], pairs=[[0, k + 1] for k in range(len(own))], about=line['about'] + [nobody] * len(own))
            for line, (own, _) in zip(batch, written)]


# ---------------------------------------------------------------- one step

PIECE = 256  # tokens at a time where whole tables over 248,000 words are needed


def two_rows(model, sequences, prompt_len, output=None, theirs=None):
    """token_scores with a second row, from the whole table before every token. wpo: ln of the sum of pi^2. tdpo, with the hidden states and the output layer of the
    reference model: KL(pi_ref || pi)."""
    states, lengths = answer_states(model, sequences, prompt_len)
    targets = torch.cat([x[0, prompt_len:] for x in sequences])

    def score(h, y, other):
        every = model.lm_head(h).float().log_softmax(-1)
        if other is None:
            second = (2 * every).logsumexp(-1)
        else:
            with torch.no_grad():
                wise = output(other).float().log_softmax(-1)
            second = (wise.exp() * (wise - every)).sum(-1)
        return torch.stack((every.gather(-1, y[:, None])[:, 0], second))
    others = [None] * len(states.split(PIECE)) if theirs is None else torch.cat(theirs).split(PIECE)
    pieces = [checkpoint(score, *x, use_reentrant=False) if torch.is_grad_enabled() else score(*x) for x in zip(states.split(PIECE), targets.split(PIECE), others)]
    return torch.cat(pieces, dim=-1).split(lengths, dim=-1)


def measure(model, sequences, prompt_len, head=None, output=None, theirs=None):
    """For answers to one prompt: the log-probability of every token, for two variants with a second row. With a head instead: the number it gives, at the last token
    of the answer."""
    if head is not None:
        return [head(x) for x in end_states(model, sequences).float()]
    if theirs is not None or VARIANT and 'sharp' in VARIANT.needs:
        return two_rows(model, sequences, prompt_len, output, theirs)
    return token_scores(model, sequences, prompt_len)


def parts(batch, width):
    """(line, some of its answers): as many at a time as may be in memory together."""
    return [(line, line['sequences'][some]) for line in batch for some in micro_slices(line['sequences'], width, base.TRAIN_TOKEN_BUDGET)]


@torch.no_grad()
def read(model, batch, width, head=None, output=None, theirs=None):
    """What measure() gives for all answers of a batch, one after the other, without a gradient. theirs: the reference's hidden states for each of them."""
    states = iter(theirs or ())
    return [x for line, some in parts(batch, width) for x in measure(model, some, line['prompt_len'], head, output, [next(states) for _ in some] if theirs else None)]


@torch.no_grad()
def asked(reference, batch, width):
    """What the reference model says about all answers: the log-probability of every token, and for tdpo its hidden states, 4 kB per token."""
    if not (VARIANT and 'apart' in VARIANT.needs):
        return read_plain(reference, batch, width), None
    refs, kept = [], []
    for line, some in parts(batch, width):
        states, lengths = answer_states(reference, some, line['prompt_len'])
        for ids, x in zip(some, states.split(lengths)):
            y = ids[0, line['prompt_len']:]
            refs.append(torch.cat([-torch.nn.functional.cross_entropy(reference.lm_head(h).float(), t, reduction='none') for h, t in zip(x.split(PIECE), y.split(PIECE))]))
            kept.append(x)
    return refs, kept


@torch.no_grad()
def read_plain(model, batch, width):
    """The log-probability of every token of all answers."""
    return [x for line, some in parts(batch, width) for x in token_scores(model, some, line['prompt_len'])]


def places(batch):
    """The pairs of a batch, (better, worse), as places in the list of all its answers."""
    out, start = [], 0
    for line in batch:
        out += [(start + i, start + j) for i, j in line['pairs']]
        start += len(line['sequences'])
    return out


def grouped(values, refs, batch):
    """The batch as rl_algos.dpo wants it: a group per meeting."""
    out, start = [], 0
    for line in batch:
        n = len(line['sequences'])
        answers = []
        for x, ref, about in zip(values[start:start + n], refs[start:start + n] if refs else [None] * n, line['about']):
            logp, second = x if x.dim() == 2 else (x, None)
            answers.append(Answer(logp, ref, about['score'], about['goals'], apart=second if 'apart' in VARIANT.needs else None, sharp=second if 'sharp' in VARIANT.needs else None))
        out.append(Group(answers, line['pairs'], line['source']))
        start += n
    return out


def batch_loss(values, refs, pairs, z0=None, batch=None):
    """The loss of a batch, the mean over its pairs (KTO: over their answers), as a function of the values of all its answers."""
    if VARIANT:
        return VARIANT.loss(grouped(values, refs, batch))
    if IMITATES:
        return -torch.cat(tuple(values)).mean()  # rl_algos.data.SFT: every token of the batch counts the same
    if METHOD == 'kto':
        terms = [kto(values[k], refs[k], good, z0, **CONSTANTS) for pair in pairs for k, good in zip(pair, (True, False))]
    elif RANKS:
        terms = [reward_model_loss(values[i], values[j]) for i, j in pairs]
    else:
        terms = [PAIRWISE[METHOD](values[i], values[j], *((refs[i], refs[j]) if refs else ()), **CONSTANTS) for i, j in pairs]
    return torch.stack(terms).mean()


def foreign(batch):
    """For KTO's reference point: every answer of the batch behind the prompt of another meeting. The answers are lined up with the first one of
    every meeting in front, then all second ones and so on, so that each of them is used once and good and bad ones equally often."""
    order = sorted((k, n) for n, line in enumerate(batch) for k in range(len(line['sequences'])))
    other = mismatched([SimpleNamespace(question=batch[n]['question']) for _, n in order])
    out = [dict(line, sequences=[]) for line in batch]
    for (_, n), j in zip(order, other):
        k, m = order[j]
        prompt, answer = batch[n]['sequences'][0][:, :batch[n]['prompt_len']], batch[m]['sequences'][k][:, batch[m]['prompt_len']:]
        out[n]['sequences'].append(torch.cat((prompt, answer), 1))
    return out


def update(policy, reference, head, optimizer, batch, lr):
    """One step from one batch. First all its answers are read: that gives the loss and its pull at every token (token_weights). Then the gradient is added up over
    a few answers at a time, however many of them the loss ties together. Hardly an answer comes twice in the whole training, so there is no use in keeping what
    the reference says about it. Returns the numbers for the log."""
    pairs = places(batch)

    def work(width):
        policy.eval()
        if IMITATES:  # pulls equally at every token, however likely it is: nothing to read
            now = [torch.zeros(x.size(1) - line['prompt_len'], device=x.device) for line in batch for x in line['sequences']]
        else:
            refs, theirs = asked(reference, batch, width) if reference else (None, None)
            now = read(policy, batch, width, head, reference and reference.lm_head, theirs)
        if IMITATES:
            refs, theirs = None, None
        z0 = reference_point(*(read(m, foreign(batch), width) for m in (policy, reference))) if METHOD == 'kto' else None
        pull, states = iter(token_weights(lambda v: batch_loss(v, refs, pairs, z0, batch), now)), iter(theirs or ())
        policy.train()  # gradient checkpointing is only on in this mode. The model has no dropout
        now = []
        for line, some in parts(batch, width):
            again = measure(policy, some, line['prompt_len'], head, reference and reference.lm_head, [next(states) for _ in some] if theirs else None)
            torch.stack([(next(pull) * x).sum() for x in again]).sum().backward()
            now += [x.detach() for x in again]
        policy.eval()
        return now, refs, z0

    clean = lambda: optimizer.zero_grad(set_to_none=True)
    clean()
    (now, refs, z0), width = halving(base.TRAIN_MICROBATCH, work, clean)
    norm = torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']], max_norm=1.0)
    finite = torch.isfinite(norm).item()
    if finite:  # else no step: one NaN would reach every weight and the next checkpoint
        for g in optimizer.param_groups:
            g['lr'] = lr
        optimizer.step()
    out = numbers(now, refs, pairs, z0, batch)
    if VARIANT:
        if finite:
            VARIANT.remember(grouped(now, refs, batch))
        out |= {f'memory_{name}': value for name, value in VARIANT.memory.items() if name != 'step'}  # with this batch in it: what the next step goes by
    clean()
    return dict(out, learning_rate=lr, grad_norm=float(norm), finite=finite, width=width)


def numbers(now, refs, pairs, z0, batch=None):
    """What the charts show of a batch, measured before its step."""
    out = dict(loss=batch_loss(now, refs, pairs, z0, batch).item())
    each = lambda x: x.float().mean().item()
    now = [x[0] if x.dim() == 2 else x for x in now]
    if not RANKS:
        for name, side in (('better', [i for i, _ in pairs] or range(len(now))), ('worse', [j for _, j in pairs])):
            if side:
                out |= {f'logp_{name}': fmean(each(now[k]) for k in side), f'tokens_{name}': fmean(now[k].numel() for k in side)}
                if refs:
                    out[f'gain_{name}'] = fmean(each(now[k] - refs[k]) for k in side)
    if pairs:  # by what the loss compares: the gain against the reference, a mean per token (cpo: the sum), or the reward model's number
        rank = [each(x - refs[k]) * (1 if METHOD == 'lndpo' else x.numel()) if refs else each(x) * (x.numel() if METHOD == 'cpo' else 1) for k, x in enumerate(now)]
        out['right_order'] = fmean(1.0 if rank[i] > rank[j] else 0.5 if rank[i] == rank[j] else 0.0 for i, j in pairs)
    if z0 is not None:
        out['reference_point'] = z0.item()
    return out


def told(out):
    """The same numbers as one line of the log."""
    texts = [f"loss={out['loss']:.5f}"]
    since = 'against the last copy' if VARIANT and VARIANT.follow else 'against the base'
    for name, key, form in (('ln p, better / worse', 'logp', '.4f'), (since, 'gain', '+.4f'), ('tokens', 'tokens', '.0f')):
        if sides := [format(out[key + side], form) for side in ('_better', '_worse') if key + side in out]:
            texts.append(f"{name} {' / '.join(sides)}")
    if 'right_order' in out:
        texts.append(f"right order {out['right_order']:.3f}")
    return ' | '.join(texts + [f"grad_norm={out['grad_norm']:.4f}"])


# ---------------------------------------------------------------- the reward model

class WithHead(base.MasterAdamW8bit):
    """The head, a reward model's last layer, is no part of the language model and would be missing in its files. It is saved with the optimizer:
    trainer_state.pt, optimizer, head. The score of a summary is head x the last hidden state at its end token."""

    def head(self):
        return self.param_groups[0]['params'][-1]

    def state_dict(self):
        return dict(super().state_dict(), head=self.head().detach().clone())

    @torch.no_grad()
    def load_state_dict(self, saved, **kw):
        saved = dict(saved)
        self.head().copy_(saved.pop('head'))
        super().load_state_dict(saved, **kw)


class Remembering(base.MasterAdamW8bit):
    """What a variant keeps from step to step (beta_dpo, bco, mpo, group_dpo) is saved with the optimizer."""

    def state_dict(self):
        return dict(super().state_dict(), memory=dict(VARIANT.memory))

    def load_state_dict(self, saved, **kw):
        saved = dict(saved)
        VARIANT.memory = dict(saved.pop('memory'))
        super().load_state_dict(saved, **kw)


class Following(distill_teacher.Followed, Remembering):
    """trdpo: the reference model follows the one that learns."""


def scale(meetings):
    """(slope, offset): the line that makes a score of the judge out of the reward model's number. meetings: for each the pairs (number, score) of its
    summaries. The slope is fitted to the differences inside the meetings, which are all that an online method learns from; the weaker the reward model,
    the flatter it is. The offset puts the average where the judge's is."""
    inside = [(x - fmean(a for a, _ in some), y - fmean(b for _, b in some)) for some in meetings for x, y in some]
    slope = sum(x * y for x, y in inside) / sum(x * x for x, _ in inside)
    return slope, fmean(y for some in meetings for _, y in some) - slope * fmean(x for some in meetings for x, _ in some)


def exam(policy, head, tokenizer, transcripts, device):
    """How often the reward model puts two summaries that were written at the same step, for a meeting it was not taught, in the judge's order.

    Then the same with every summary behind the prompt of another meeting. The difference is what the model gets from reading the meeting. Without one it
    judges by the looks of a summary, and a policy that learns from it will look good, true or not (this happens in tests/rehearse_offline.py).
    And how often it prefers the longer one, compared with the judge: counting words is the first shortcut that a reward model finds. Then scale()."""
    lines, right, other, longer, judge, both = offline_data.load('exam')[0], [], [], [], [], []
    won = lambda lead: 1.0 if lead > 0 else 0.5 if lead == 0 else 0.0
    for n, line in enumerate(lines):
        scores = []
        for meeting in (line['meeting'], lines[(n + len(lines) // 2) % len(lines)]['meeting']):  # far away in the list: not a part of the same meeting
            batch = encode(tokenizer, transcripts, [dict(line, meeting=meeting)], device)
            scores.append([x.item() for x in halving(base.TRAIN_MICROBATCH, lambda width: read(policy, batch, width, head))[0]])
        score, elsewhere = scores
        both.append([(x, a['score']) for x, a in zip(score, line['answers'])])
        for i, j in line['pairs']:
            lead, size = score[i] - score[j], line['answers'][i]['fill'] - line['answers'][j]['fill']
            right.append(won(lead))
            other.append(won(elsewhere[i] - elsewhere[j]))
            if size:
                longer.append((lead > 0) == (size > 0))
                judge.append(size > 0)
    return dict(exam=fmean(right), exam_other_meeting=fmean(other), exam_prefers_longer=fmean(longer), judge_prefers_longer=fmean(judge)), scale(both)


# ---------------------------------------------------------------- start

def settled(root, state, rule):
    """A run goes on only with the settings, the data and the reference model it was started with. The first start writes them down, and every checkpoint
    holds them."""
    note = root / 'settings.json'
    saved = state.get('algo_rule', 'unknown settings') if state else note.read_text(encoding='utf-8') if note.is_file() else rule
    if saved != rule:
        raise SystemExit(f'{RUN} was started with\n  {saved}\nand would go on with\n  {rule}\n'
                         'Use the same settings and data, or a new name (RL_RUN_SUFFIX).')
    if not note.is_file():
        save_text(note.with_suffix('.part'), note, rule)


def load(folder, device):
    return base.AutoModelForCausalLM.from_pretrained(folder, use_kernels=False, dtype=torch.bfloat16, attn_implementation='sdpa',
                                                     trust_remote_code=False).to(device).eval()


def open_wandb(root, store, state, rule, steps, info, cohorts):
    """One curve per run, which a restart continues, with the validation charts of the GRPO run. The validation process finds what it needs for them in
    the environment."""
    if not (base.USE_WANDB and base.wandb):
        return None
    own = {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()[:12] for name in ('train_offline.py', 'offline_data.py')}
    run = base.wandb.init(project=base.WANDB_PROJECT, name=RUN, id=base.load_saved_wandb_id(root, state), resume='allow', config=dict(
        SETTINGS, algorithm=METHOD, run_tag=RUN, rule=rule, steps=steps, lines_per_step=LINES, student_model=base.STUDENT_MODEL_PATH,
        dataset_split=base.SPLIT, data=(offline_data.folder() / 'report.txt').read_text(encoding='utf-8'), validate_every_steps=base.VALIDATE_EVERY_STEPS,
        save_every_steps=SAVE_EVERY, optimizer='AdamW8bit with FP32 master weights', metrics_version=5, code_sha256={**base.code_versions(), **own}))
    base.persist_wandb_id(root, run.id)
    telemetry = ValidationLogger(run, root, store if state else None, state.get('global_step', 0))
    note = telemetry.folder / 'meetings.info'
    telemetry.folder.mkdir(parents=True, exist_ok=True)
    note.write_text(json.dumps(info['validation'], ensure_ascii=False), encoding='utf-8')
    os.environ.update(MIXED_VALIDATION_RUN_ID=run.id, MIXED_VALIDATION_COHORTS=json.dumps(cohorts), MIXED_VALIDATION_INFO=str(note))
    return telemetry


def main():
    if torch.cuda.device_count() != 1 or 'A100' not in torch.cuda.get_device_name(0) or torch.cuda.get_device_properties(0).total_memory < 77 * 1024 ** 3:
        raise SystemExit('Select Free-A100-80G (Free) in Gradient. A single A100 80GB is required.')
    if not RANKS:
        base.luna_key()
    import fcntl
    root = Path(base.SAVE_DIR)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / '.writer.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # a second start of the same run ends here
    store, cohorts, info = LocalStore(root, base.STORAGE / 'archive'), {}, {}
    transcripts, validation = base.load_split(store.dataset(base.SPLIT_DIR), cohorts, info)
    lines, steps, rule = plan()
    for line in lines:
        line['source'] = info['train'][line['meeting']]['source']
    if not RANKS:
        if problem := keyfacts.usable({'validation': validation}):
            raise SystemExit(problem)
        os.environ['MIXED_REWARD_RULE'] = keyfacts.rule(validation)  # the validation process checks that it scores the same way
    store.restore(root)
    folder, state = base.find_latest_checkpoint(root)
    done = state.get('global_step', 0)
    settled(root, state, rule)
    base.ALGO_RULE = rule  # train_rl writes it into every checkpoint
    print(f'[Run] {RUN}: {rule}', flush=True)
    telemetry = open_wandb(root, store, state, rule, steps, info, cohorts)
    run_id = telemetry and telemetry.run.id
    archive.start(run_id, store, dict(run_tag=RUN, rule=rule, model=base.STUDENT_MODEL_PATH, resume_step=done))

    source, device = folder or base.STUDENT_MODEL_PATH, torch.device('cuda:0')
    print(f'[Model] from {source}, step {done} of {steps}', flush=True)
    tokenizer, policy = base.AutoTokenizer.from_pretrained(source, trust_remote_code=False), load(source, device)
    policy.gradient_checkpointing_enable()
    policy.config.use_cache = False
    reference = load(base.STUDENT_MODEL_PATH, device).requires_grad_(False) if COMPARES else None
    torch.manual_seed(base.SEED)
    head = torch.nn.Linear(policy.lm_head.in_features, 1, bias=False).to(device) if RANKS else None
    weights = [*policy.parameters(), *(head.parameters() if RANKS else ())]
    follows = VARIANT and VARIANT.follow
    optimizer = (WithHead if RANKS else Following if follows else Remembering if VARIANT else base.MasterAdamW8bit)(weights, lr=SETTINGS['lr'], weight_decay=0.01)
    optimizer.build_master()
    if folder:
        optimizer.load_state_dict(state.pop('optimizer'))
    if follows:
        optimizer.attach(reference, VARIANT.follow, VARIANT.every, done)

    def show(step, row):
        """One point of every chart."""
        row = {'train/global_step': step, **row}
        archive.metrics(row)
        if telemetry:
            with telemetry.lock:
                telemetry.run.log(diag.sections(row), commit=True)

    def examine(step):
        """The exam of the reward model takes the place of the validation: its result decides which checkpoint is kept. The line goes into the checkpoint,
        for the online trainer that will ask this model instead of the judge (rl_extra.OwnJudge)."""
        marks, (slope, offset) = exam(policy, head, tokenizer, transcripts, device)
        write(root / f'step_{step}' / SCALE, json.dumps(dict(slope=slope, offset=offset, exam=marks['exam'],
                                                                        exam_other_meeting=marks['exam_other_meeting'])).encode())
        store.rank(step, marks['exam'])
        show(step, diag.prefixed('offline', marks))
        print(f"[Exam] step={step} in the judge's order {marks['exam']:.4f}, behind another meeting {marks['exam_other_meeting']:.4f} | "
              f"prefers the longer one {marks['exam_prefers_longer']:.3f}, "
              f"the judge {marks['judge_prefers_longer']:.3f} | judge's score = {slope:.4f} x number {offset:+.4f}", flush=True)

    writer, saved, dropped = base.CheckpointWriter(root, store, validation), done, 0
    try:
        if telemetry and not RANKS and not base.step_zero_done(root, run_id):
            writer.baseline = writer.pool.submit(base.score_step_zero, root, run_id, validation)
        if done:  # did the machine stop before this checkpoint had its score?
            store.upload_step(folder)
            if RANKS and done % base.VALIDATE_EVERY_STEPS == 0 and store.reward(done) is None:
                examine(done)
            elif not store.finalized(done):
                writer.pending = writer.pool.submit(base.score_and_archive, store, folder, done, validation, True)
        for step in range(done + 1, steps + 1):
            writer.poll()
            began = perf_counter()
            torch.cuda.reset_peak_memory_stats()
            batch = encode(tokenizer, transcripts, lines[(step - 1) * LINES:step * LINES], device)
            if METHOD == 'spin':
                batch = self_play(reference, tokenizer, transcripts, batch, step)
            out = update(policy, reference, head, optimizer, batch, learning_rate(step, steps))
            torch.cuda.synchronize()
            seconds, peak = perf_counter() - began, torch.cuda.max_memory_allocated() / 1024 ** 3
            print(f"[Step {step}/{steps}] {told(out)} | {seconds:.1f}s for {sum(x.size(1) for g in batch for x in g['sequences'])} tokens, "
                  f'peak={peak:.1f}GiB', flush=True)
            show(step, {'train/grad_norm': out['grad_norm'], 'timing/attempt_s': seconds, 'memory/peak_allocated_gib': peak,
                        **{f'offline/{k}': v for k, v in out.items() if k not in ('grad_norm', 'finite', 'width')}})
            dropped = 0 if out['finite'] else dropped + 1
            if dropped:
                print('[Train] the gradient of this batch is not finite, no step from it', flush=True)
                if dropped == 3:
                    raise RuntimeError('the gradient was not finite in 3 batches in a row')
            due = step % base.VALIDATE_EVERY_STEPS == 0
            if due or step - saved >= SAVE_EVERY and not writer.busy():  # one that is to be validated waits until the one before has its score
                writer.submit(policy, tokenizer, optimizer, 0, step, step, run_id, step if RANKS else step - 1)
                saved = step
                if due and RANKS:
                    writer.wait()
                    examine(step)
        writer.wait()
        scores = {s: v for s, v in store.scores().items() if v is not None}
        best = max(scores, key=lambda s: (scores[s], s)) if METHOD != 'reviser' else steps  # its validation says nothing about how well it corrects
        named = '' if RUN == 'baseline-mixed-reward-model' else f"RL_REWARD_MODEL={root / f'step_{best}'} "  # rlhf only finds the run without a suffix by itself
        print(f"[Run] finished at step {steps}. Best checkpoint: {root / f'step_{best}'}, {'exam' if RANKS else 'validation/reward'}={scores[best]:.4f}"
              + (f'. Next: {named}bash run_rl.sh rlhf, which learns from its scores' if RANKS else '')
              + (f". Next: STUDENT_MODEL_PATH={root / f'step_{best}'} bash run_distill.sh sdzero" if METHOD == 'reviser' else ''), flush=True)
    except BaseException as exc:
        STOPPING.set()
        print(f'[Train] stopped with {type(exc).__name__}, waiting for pending work', flush=True)
        raise
    finally:
        try:
            writer.close()
        finally:
            if telemetry:
                telemetry.close()
                base.wandb.finish()


if __name__ == '__main__':
    try:
        main()
    finally:
        archive.close()
