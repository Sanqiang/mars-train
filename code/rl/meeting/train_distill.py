"""Trains the meeting summarizer by distillation: opd, sdpo, sdft (rl_algos/distill.py) or one of the variants of opd (rl_algos/opd.py, opd_scores.py and
opd_words.py). Start with: bash run_distill.sh <method>
With --score it trains nothing and only says how good the stronger teacher is.

The student writes summaries. A teacher reads them and says at every token how likely it finds each possible next one, and the student makes one
step towards that (distill_teacher.py). Everything around this step is the GRPO run's and comes from train_rl.py: the data and their order, the
prompt, the sampler, the optimizer, the validation on 32 meetings, the checkpoints. The judge scores every validation, and for the methods with
`judged` also the summaries of the training.

What a method needs stands in its attributes (rl_algos.distill.Distillation): who teaches, what the teacher reads, who writes, which tables. This program
arranges it: Cast loads the models, readings() says who reads what, write() has the summaries written."""
import asyncio
import contextlib
import fcntl
import hashlib
import json
import os
import random
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from time import perf_counter
from types import SimpleNamespace

ALGO = os.environ.get('DISTILL_ALGO', '')  # set by run_distill.sh
RUN = f"baseline-mixed-{ALGO}{os.getenv('RL_RUN_SUFFIX', '')}"
if os.getenv('RL_SETTINGS'):
    raise SystemExit('RL_SETTINGS belongs to run_rl.sh. Distillation has its settings in DISTILL_SETTINGS')
os.environ['RL_ALGO'] = 'grpo'  # train_rl and the validation process it starts need a method of their own. Nothing here uses it
STORAGE = os.getenv('RL_STORAGE', '/storage')
for name, value in dict(MIXED_SAVE_DIR=f'{STORAGE}/checkpoints/{RUN}', MIXED_ROLLOUT_LOG_PATH=f'{STORAGE}/rollouts/{RUN}.jsonl',
                        GRPO_REWARD_RECALL='0.5').items():
    os.environ.setdefault(name, value)

import torch
import train_rl as base  # before rl_algos: it knows where that folder is
import distill_gad
import distill_teacher
import distill_words
import distill_writers
import rl_update
import mixed_archive as archive
import mixed_coverage as coverage
import mixed_keyfacts as keyfacts
import mixed_luna_metrics as luna_metrics
import mixed_metrics as diag
import mixed_prewarm as prewarm
from mixed_b2 import STOPPING
from mixed_validation import ValidationLogger, save_text
from rl_algos.distill import DISTILL, Distillation
from rl_algos.online import Sample
from rl_algos.opd import COMPARE, OPD_VARIANTS
from rl_algos.opd_scores import OPD_SCORED, Judged, better
from rl_algos.opd_words import OPD_WORDS
from rl_store import LocalStore

print = archive.log

# ---------------------------------------------------------------- settings
# DISTILL_SETTINGS, a JSON object, changes them, for example '{"lr": 5e-6}'. Such a run needs a name of its own: RL_RUN_SUFFIX.
#   summaries   per meeting, for 8 meetings in every step as in the GRPO run. sdpo: 8, as there and in the paper. The other two papers take one
#               answer to each of 16 to 64 questions; 4 to each of 8 meetings are as many
#   lr          the GRPO run's, which moved this model by 0.37 nats per token in 420 steps, and SDPO's (table 12). SDFT tried 5e-6 to 5e-5.
#               opd: five times as much. Its signal has no judge's noise in it and its teacher stands still. In the toy world it went on learning with
#               5 and 10 times the rate that was right for GRPO, and GRPO did not
#   divergence  opd, sdpo, sdft: forward_kl, reverse_kl, jsd or another one of rl_algos.opd.COMPARE. The defaults are the papers'
#   follow      how far the teacher moves towards the student after every step: 0.01 in SDPO (table 12), 0.01 to 0.05 in SDFT (table 3)
#   show_best   the teacher also reads the best summary of the same meeting (SDPO, table 6: 48.3 with it, 39.9 without)
#   show_facts  a stronger teacher also reads the list of the meeting's key facts, as the teachers of sdpo and sdft read something the student does not.
#               Not in the paper of opd. The lists are there already, and a teacher that knows them can be no larger than the student itself
#   solution    what stands for the worked solution of the papers in opsd, purified and rlsd. 'facts': that list, which every meeting has and against which
#               recall is counted. 'human': the summary a person wrote, which not every meeting has
#   rollouts    lightning: a finished run whose summaries are learned from, such as baseline-mixed-v2r1. '': the model as it was at the start writes them
# The variants also take every attribute of their class, for example '{"scale": 1.5}' for gopd.
# lr: the papers take 1e-6 to 5e-5 for small models. For most variants it is opd's. Where scores have a say, and for alm, gad, crisp and lightning, it is the GRPO
# run's: in the toy world five times as much brought these nothing or ruined them. With small batches (32 answers of 7 characters) it also harmed the variants that
# look at one number per token (tml, vopd, aopd, eopd). A batch here has 20,000 tokens. If the validation falls all the same, take '{"lr": 1e-6}'.
KINDS = {**DISTILL, **OPD_VARIANTS, **OPD_SCORED, **OPD_WORDS}
if ALGO not in KINDS:
    raise SystemExit('Start with: bash run_distill.sh ' + ' | '.join(KINDS))
KIND = KINDS[ALGO]
DEFAULTS = dict(opd=dict(summaries=4, lr=5e-6, divergence='forward_kl', show_facts=False),
                sdpo=dict(summaries=8, lr=base.LR, divergence='reverse_kl', follow=0.01, show_best=True),
                sdft=dict(summaries=4, lr=base.LR, divergence='forward_kl', follow=0.02))
OURS = DEFAULTS.get(ALGO) or dict(summaries=max(4, getattr(KIND, 'answers', 1)), lr=base.LR if KIND.judged or ALGO in ('gad', 'alm', 'crisp', 'lightning') else 5e-6)
if ALGO not in DEFAULTS:
    if getattr(KIND, 'teacher', '') in ('strong', 'several'):
        OURS['show_facts'] = False
    if getattr(KIND, 'reads', None) == 'feedback':
        OURS['show_best'] = True
    if getattr(KIND, 'reads', None) == 'solution' and ALGO != 'rlcsd':
        OURS['solution'] = 'facts'
    OURS.update(dict(lightning=dict(rollouts=''), sdzero=dict(summaries=8), gad=dict(companion={}), skd=dict(summaries=2)).get(ALGO, {}))
if ALGO == 'skd' and not os.getenv('GRPO_PROMPTS_PER_BATCH'):
    base.PROMPTS_PER_BATCH = 16  # its summaries of one meeting are nearly the same, so twice as many meetings with half as many each
# Where the numbers of a paper would do nothing here. scope: the log-probability per token of the summaries of one meeting differs by about 0.04, and with tau 1
# all weigh the same. rlsd: with the paper's weights of 0.9 to 1.1 for a quarter of the run nobody could tell it from the GRPO run that is there already.
HERE = dict(scope=dict(tau=0.1), rlsd=dict(first=1.0, until=1.0, clip=0.5)).get(ALGO, {})
GIVEN = json.loads(os.getenv('DISTILL_SETTINGS') or '{}')
SETTINGS = {**OURS, **GIVEN}
if ALGO in DEFAULTS and SETTINGS.keys() != OURS.keys():
    raise SystemExit(f'The settings of {ALGO} are: {", ".join(OURS)}')
if (KIND.answers > 1 or ALGO == 'sdzero' or KIND.writer == 'both') and SETTINGS['summaries'] < 2:
    raise SystemExit(f'{ALGO} needs at least 2 summaries per meeting')
if SETTINGS.get('show_facts') and (KIND.writer in ('both', 'together') or ALGO == 'gad'):
    raise SystemExit(f'{ALGO}: show_facts is for teachers that only read. This one also writes, and there it would see the prompt of the student')
try:
    if ALGO in DEFAULTS:
        METHOD = KIND(divergence=COMPARE[SETTINGS['divergence']])
    else:  # its own settings. The judge gives points: right are the better half of the summaries of a meeting
        points = dict(right=None, std_floor=base.ADV_STD_FLOOR) if issubclass(KIND, Judged) else {}
        wanted = {name: value for name, value in GIVEN.items() if name not in OURS}
        if 'divergence' in wanted:
            wanted['divergence'] = COMPARE[wanted['divergence']]
        nothing = {'answers'}  # how many summaries are written says `summaries`
        if KIND is OPD_WORDS['gad'] or KIND.gain is not Distillation.gain:
            nothing |= {'divergence'}
        if issubclass(KIND, Distillation):
            nothing |= {'kl', 'passes', 'parts', 'lo', 'hi', *(() if issubclass(KIND, Judged) else ('std_floor',))}
        if KIND.teacher in ('strong', 'several'):
            nothing |= {'follow', 'every'}
        if useless := nothing & {*wanted}:
            raise TypeError(f'{", ".join(sorted(useless))} would have no effect here')
        METHOD, twin, lost = KIND(**{**points, **HERE, **wanted}), KIND(**{**points, **HERE, **wanted}), set()
        for step in (0, base.MAX_STEPS - 1) if issubclass(KIND, Distillation) else ():
            twin.at(step, base.MAX_STEPS)
            lost |= {name for name, value in wanted.items() if getattr(twin, name) != value}
        if lost:
            raise TypeError(f'{", ".join(sorted(lost))} changes in the course of the run and cannot be set. Set what it starts from: first or longest, where there is one')
except (TypeError, KeyError) as problem:
    raise SystemExit(f'{ALGO}: {problem}. Its settings: {", ".join(OURS)}' + ('' if ALGO in DEFAULTS else ', and the attributes of its class')) from None
# Something changes with the share of the steps that are made: such a run cannot be made longer later. (kdrl counts steps, not their share.)
SCHEDULED = isinstance(METHOD, Distillation) and type(METHOD).at is not Distillation.at and ALGO != 'kdrl'
TEACHER = os.getenv('OPD_TEACHER', '')  # the folder of the stronger model. gad without one learns from the summaries people wrote
# Several models as teachers, a JSON object. {"folder": weight, ...}: one teacher whose table is the weighted sum of their logarithms, made whole again; "base"
# is the student's start model. {"source": "folder", ..., "other": "folder"}: every meeting goes to the teacher of its source (mopd)
TEACHERS = json.loads(os.getenv('OPD_TEACHERS') or '{}')
MIXED = bool(TEACHERS) and all(isinstance(w, (int, float)) for w in TEACHERS.values())
STRONG = getattr(METHOD, 'teacher', 'strong') in ('strong', 'several')
if ALGO == 'mopd' and (MIXED or len(set(TEACHERS.values())) < 2):
    raise SystemExit('mopd needs OPD_TEACHERS with two teachers or more, for example {"AISHELL4": "/storage/models/Qwen3.5-9B", "other": "/storage/.../step_420"}')
if TEACHERS and ALGO != 'mopd' and not (MIXED and STRONG and ALGO not in OPD_WORDS):
    raise SystemExit(f'{ALGO} takes one teacher: OPD_TEACHER')
for folder in [x for x in (TEACHERS if MIXED else TEACHERS.values()) if x != 'base'] or ([TEACHER] if STRONG and (TEACHER or ALGO != 'gad') else []):
    if not (Path(folder) / 'config.json').is_file():
        raise SystemExit(f'{ALGO} needs OPD_TEACHER: the folder of a stronger model of the same family, for example /storage/models/Qwen3.5-9B. Not: {folder}')
BITS = os.getenv('OPD_TEACHER_BITS', '')  # 4: a teacher that would not fit next to the student, such as a 27B, is packed to 4 bits per weight
if BITS not in ('', '4'):
    raise SystemExit('OPD_TEACHER_BITS is 4, or empty for a teacher in BF16')
CONTEXT = Path(os.environ['OPD_CONTEXT']).read_text(encoding='utf-8').strip() if os.getenv('OPD_CONTEXT') else distill_teacher.CONTEXT  # opcd
if ALGO == 'sdzero':  # the model has to know how to read a verdict: its first phase
    note = Path(base.STUDENT_MODEL_PATH).parent / 'settings.json'
    if not note.is_file() or json.loads(note.read_text(encoding='utf-8')).get('algo') != 'reviser':
        raise SystemExit('sdzero starts from a checkpoint of its first phase: bash run_offline.sh reviser, then STUDENT_MODEL_PATH=<its last checkpoint>')
base.ROLLOUT_TOKEN_BUDGET = base.ROLLOUT_TOKEN_BUDGET * SETTINGS['summaries'] * max(8, base.PROMPTS_PER_BATCH) // (8 * base.GROUP_SIZE)  # as many turns as there
base.GROUP_SIZE = SETTINGS['summaries'] // (2 if getattr(METHOD, 'writer', '') == 'both' else 1)  # how many the sampler writes at a time
base.TRAIN_SAMPLING['top_p'] = getattr(METHOD, 'top_p', 1.0)
LONGEST = base.MAX_NEW_TOKENS

diag.LAYOUT += (
    ('distill/divergence', 'distill/divergence', 'the loss per token. For opd, sdpo and sdft how far the student is from the teacher, which the training lowers'),
    ('distill/kl_to_teacher', 'distill/kl_to_teacher', 'KL(student || teacher) per token: the same number for all methods. 0 for a teacher with other words'),
    ('distill/kept_rate', 'distill/kept_rate', 'share of the summaries that the method learned from'),
    ('distill/discriminator_right', 'distill/discriminator_right', "gad: how often the discriminator puts the teacher's summary above the student's. Near 0.5 it has nothing to say"),
    ('distill/discriminator_loss', 'distill/discriminator_loss', 'gad: its loss, 0.69 for a discriminator that knows nothing'),
    ('distill/discriminator_spread', 'distill/discriminator_spread', "gad: how far apart its numbers for the summaries of one meeting are. Far below std_floor (5) the student hardly learns from them"),
    ('distill/agrees_with_judge', 'distill/agrees_with_judge',
     'with a judge, inside a meeting: does the teacher prefer the summaries with the better scores more than the student does? A correlation. Near 0 the '
     'findings do not reach the teacher'))
diag.TRAINING_SECTIONS += ('distill',)


class FollowedAdamW8bit(distill_teacher.Followed, base.MasterAdamW8bit):
    """The GRPO run's optimizer, with the teacher behind it."""


# ---------------------------------------------------------------- the start

def settled(root, state, rule):
    """A run goes on only with the settings it was started with. The first start writes them down once everything is loaded, so that one that was refused
    does not bind the next, and every checkpoint holds them. Returns the function that writes them."""
    note = root / 'settings.json'
    saved = state.get('algo_rule') or (note.read_text(encoding='utf-8') if note.is_file() else rule)
    if saved != rule:
        raise SystemExit(f'{RUN} was started with\n  {saved}\nand would go on with\n  {rule}\n'
                         'Use the same settings and code, or a new name (RL_RUN_SUFFIX).')
    return lambda: None if note.is_file() else save_text(note.with_suffix('.part'), note, rule)


def load(folder, bits=''):
    how = dict(use_kernels=False, dtype=torch.bfloat16, attn_implementation='sdpa', trust_remote_code=False)
    if not bits:
        return base.AutoModelForCausalLM.from_pretrained(folder, **how).to('cuda:0').eval()
    from transformers import BitsAndBytesConfig
    # Not packed: what steers the memory of the linear attention, where a small error acts at every token of a long meeting. The published packed versions
    # of this model leave these tables out too. A list of one's own has to name lm_head, which is left out by itself only without one.
    whole = ['lm_head', 'in_proj_a', 'in_proj_b', 'in_proj_qkv']
    packed = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                llm_int8_skip_modules=whole)
    return base.AutoModelForCausalLM.from_pretrained(folder, quantization_config=packed, device_map={'': 0}, **how).eval()


def stops(model, tokenizer):
    """The tokens that end a summary."""
    eos = model.generation_config.eos_token_id
    return sorted({i for i in (*(eos if isinstance(eos, (tuple, list)) else [eos]), tokenizer.eos_token_id) if i is not None})


def width(folder):
    """How many numbers a model keeps per token, from its config. A config that does not say it is that of a large model, to be on the safe side."""
    config = json.loads((Path(folder) / 'config.json').read_text(encoding='utf-8'))
    return config.get('text_config', config).get('hidden_size', float('inf'))


def packing(folder):
    """Only a large model is packed. One of the student's size would fit anyway, and what packing changes in it would not cancel against 'base'."""
    return BITS if BITS and width(folder) > width(base.STUDENT_MODEL_PATH) else ''


def teacher_name(folder=TEACHER):
    """Which model a stronger teacher is, how it is packed, and what it reads in addition."""
    return distill_teacher.identity(folder) + (f'-{BITS}bit' if packing(folder) else '') + (f'-facts-{distill_teacher.TEXTS}' if SETTINGS.get('show_facts') else '')


def who():
    """Who teaches, as it stands in the rule of the run: a restart with somebody else is refused."""
    if MIXED:
        return {**{teacher_name(x): w for x, w in TEACHERS.items() if x != 'base'}, **({'base': TEACHERS['base']} if 'base' in TEACHERS else {})}
    if TEACHERS:
        return {source: teacher_name(folder) for source, folder in TEACHERS.items()}
    if ALGO == 'gad' and not TEACHER:
        return 'the summaries that people wrote'
    if STRONG:
        return teacher_name()
    return f'the student itself, reading {distill_teacher.TEXTS}' + (hashlib.sha256(CONTEXT.encode()).hexdigest()[:8] if METHOD.reads == 'context' else '')


class Cast:
    """The models of a run besides the student: its teachers and the student as it was at the start. Each is loaded once."""

    def __init__(self, source):
        frozen = lambda folder, bits='': load(folder, bits).requires_grad_(False)
        needs, follows = getattr(METHOD, 'needs', ()), SETTINGS.get('follow', getattr(METHOD, 'follow', 0))
        own = not STRONG
        self.start = self.follower = None
        if (own and not follows) or {'base', 'probe'} & {*needs} or 'base' in TEACHERS or ALGO == 'gad' or (METHOD.writer == 'start' and not SETTINGS['rollouts']):
            self.start = frozen(base.STUDENT_MODEL_PATH)
        if own and follows:
            self.follower = frozen(source)
        folders = {x for x in (TEACHERS if MIXED else TEACHERS.values()) if x != 'base'} or ({TEACHER} if STRONG and TEACHER else set())
        self.strong = {folder: frozen(folder, packing(folder)) for folder in sorted(folders)}

    def teachers(self, source=None):
        """[(model, weight)] for a meeting of this source."""
        if MIXED:
            return [(self.start if x == 'base' else self.strong[x], w) for x, w in TEACHERS.items()]
        if TEACHERS:
            return [(self.strong[TEACHERS.get(source, TEACHERS.get('other'))], 1)]
        return [(self.follower or self.start if not STRONG else self.strong[TEACHER], 1)]

    def together(self, student=None):
        """The writer that the teachers make, alone or with the student and the method's mix."""
        models, weights = zip(*self.teachers())
        alone = weights == (1,)
        add = (lambda table: table) if alone else distill_writers.added_up(weights)
        if student is None:
            return models[0] if alone else distill_writers.Together(models, lambda *x: add(*x[:-1]), max(LONGEST, base.VALIDATION_MAX_NEW_TOKENS))
        return distill_writers.Together((student, *models), lambda mine, *x: METHOD.mix(mine, add(*x[:-1]), x[-1]), LONGEST)


def open_wandb(root, state, rule, usable, validation):
    if not (base.USE_WANDB and base.wandb):
        return None
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in (Path(__file__), *Path(__file__).parent.glob('distill_*.py'))}
    run = base.wandb.init(project=base.WANDB_PROJECT, name=RUN, id=base.load_saved_wandb_id(root, state), resume='allow', config=dict(
        SETTINGS, algorithm=ALGO, run_tag=RUN, rule=rule, student_model=base.STUDENT_MODEL_PATH, teacher_model=TEACHERS or TEACHER or 'the student itself',
        dataset_split=base.SPLIT, training_examples=len(usable), validation_examples=len(validation), prompts_per_batch=base.PROMPTS_PER_BATCH,
        train_sampling=base.TRAIN_SAMPLING, max_new_tokens=base.MAX_NEW_TOKENS, max_steps=base.MAX_STEPS, save_every_steps=base.SAVE_EVERY_STEPS,
        validate_every_steps=base.VALIDATE_EVERY_STEPS, seed=base.SEED, optimizer='AdamW8bit with FP32 master weights',
        judge_model=base.TEACHER_MODEL, metrics_version=5, code_sha256={**base.code_versions(), **code}))
    base.persist_wandb_id(root, run.id)
    return run


def open_telemetry(run, root, store, step, info, cohorts):
    """The charts of the GRPO run. The validation process finds in the environment what it needs for its part of them."""
    telemetry = ValidationLogger(run, root, store if step else None, step)
    telemetry.meetings, telemetry.started = info['train'], base.STARTED
    if not METHOD.judged:
        telemetry.start_diversity = lambda *_: None  # compares judged summaries
    telemetry.folder.mkdir(parents=True, exist_ok=True)
    known = telemetry.folder / 'meetings.info'
    known.write_text(json.dumps(info['validation'], ensure_ascii=False), encoding='utf-8')
    os.environ.update(MIXED_VALIDATION_RUN_ID=run.id, MIXED_VALIDATION_COHORTS=json.dumps(cohorts), MIXED_VALIDATION_INFO=str(known))
    return telemetry


# ---------------------------------------------------------------- one batch

def batches_from(usable, epoch, place):
    """(epoch, place, meetings) of every batch from this place on, pass after pass. The order is the GRPO run's: with all meetings usable, batch n
    holds the same ones."""
    while True:
        order = list(usable)
        random.Random(base.SEED + epoch).shuffle(order)
        for start in range(place, len(order), base.PROMPTS_PER_BATCH):
            yield epoch, start, order[start:start + base.PROMPTS_PER_BATCH]
        epoch, place = epoch + 1, 0


def ask_again(scorer, pairs, judged):
    """Asks once more about summaries without a judgement: as long as the judge is offline, and three times when it works but refuses them."""
    delay, refused = 30, 0
    while refused < 3 and (lost := [i for i, r in enumerate(judged) if not r.parse_ok and not r.permanent]):
        print(f'[Luna] {len(lost)} summaries without a judgement, asking again in {delay}s', flush=True)
        STOPPING.wait(delay)
        delay = min(600, 2 * delay)
        for i, r in zip(lost, asyncio.run(scorer.score_batch([pairs[i] for i in lost]))):
            luna_metrics.carry(judged[i], r)  # the requests of the failed attempt stay in the step's numbers
            judged[i] = r
        refused += any(not judged[i].parse_ok for i in lost) and scorer.works()
    asked = [r for r in judged if not r.unfinished]
    if asked and not any(r.parse_ok for r in asked):
        raise RuntimeError('The judge refused every summary of this batch. Check the judge settings.')
    return judged


def write(policy, cast, tokenizer, prompts, stop_ids, meetings, scorer, attempt):
    """The summaries of a batch: [(token sequences, texts)] per meeting. For a method with scores also one judgement per summary; the judge reads those of the
    first meetings while the others are still being written."""
    began = perf_counter()
    base.MAX_NEW_TOKENS = min(LONGEST, METHOD.limit or LONGEST) if isinstance(METHOD, Distillation) else LONGEST
    judge = prewarm.TrainingJudge(scorer, meetings, enabled=prewarm.enabled()) if METHOD.judged else None
    writer = cast.together(policy) if METHOD.writer == 'together' else cast.start if METHOD.writer == 'start' else policy
    with judge or contextlib.nullcontext():
        batches = base.generate_meetings(writer, tokenizer, prompts, stop_ids, judge and judge.release)
        if METHOD.writer == 'both':
            theirs = base.generate_meetings(cast.together(), tokenizer, prompts, stop_ids)
            batches = [(a + c, b + d) for (a, b), (c, d) in zip(batches, theirs)]
        written = perf_counter()
        judged = judge.result() if judge else []
    if judge:
        attempt.prewarms = judge.warms
        attempt.stage.update(judge_wait_s=perf_counter() - written, judge_wall_s=judge.wall_s)
        judged = ask_again(scorer, [(m, t) for m, (_, texts) in zip(meetings, batches) for t in texts], judged)
    return batches, judged, written - began


class Again:
    """Summaries that are not written but taken from a rollout file: for distillm from this run's own, for lightning from that of a finished run."""

    def __init__(self):
        name = SETTINGS.get('rollouts')
        self.own = getattr(METHOD, 'writer', '') == 'buffer'
        self.file = distill_writers.OldSummaries(Path(base.ROLLOUT_LOG_PATH).with_name(f'{name}.jsonl') if name else base.ROLLOUT_LOG_PATH) if name or self.own else None
        if name and not self.file.update().steps():
            raise SystemExit(f'There are no summaries in {self.file.path}')

    def batch(self, step, seed):
        """The old batch from which step number `step` (from 0 on) learns: [(transcript, place in the data, [(text, ended)])]. None: a new one is written."""
        if not self.file:
            return None
        if self.own:  # the last `buffer` summaries, as many batches as that is
            rng, steps = random.Random(seed), self.file.update().steps(below=step + 1)[-max(1, METHOD.buffer // (SETTINGS['summaries'] * base.PROMPTS_PER_BATCH)):]
            return None if not steps or rng.random() < METHOD.fresh else self.file.of(rng.choice(steps))
        steps = self.file.steps()
        return self.file.of(steps[step % len(steps)])


def solution(transcript, reference, of=None):
    """What the teacher reads in the place of the papers' worked solution: the summary a person wrote, or the key facts of the meeting. None: there are none.
    With the reference of another meeting, and this one as `of`, it is the other one's solution with the length limit of the meeting in question."""
    if ALGO == 'sdft' or SETTINGS.get('solution') == 'human':
        return distill_teacher.example(transcript, reference)
    return distill_teacher.key_facts(transcript, of)


def readings(cast, source, transcript, texts, results, reference, strange=None):
    """Who reads what about one meeting: its tables as distill_teacher.lesson wants them, and what the method finds in extra. strange: the solution of another
    meeting. A summary the judge has not scored teaches nothing where scores have a say. No tables: there is nothing to read for this meeting."""
    every = [k for k in range(len(texts)) if not METHOD.judged or results[k].parse_ok]
    reads, same = METHOD.reads, lambda text: dict.fromkeys(every, text)
    again = '\n\n' + distill_teacher.AGAIN.format(keyfacts.length_budget(transcript))
    marks = {k: dict(reward=results[k].reward) if METHOD.judged else {} for k in every}
    if not every:
        return {}, {}
    wrong, right = None, {}
    if METHOD.judged:
        right = dict(zip(every, better(torch.tensor([results[k].reward for k in every]), getattr(METHOD, 'right', None)).tolist()))
    if reads == 'feedback':
        said = distill_teacher.feedback(transcript, texts, results, SETTINGS['show_best'])
        best = max(every, key=lambda k: results[k].reward)
        for k in every:
            marks[k]['shown'] = k != best
    elif ALGO == 'rlcsd':  # the same words before a better and before worse summaries of the same meeting, never the one in question
        order = sorted(every, key=lambda k: -results[k].reward)
        if len(order) < 2:
            return {}, {}
        show = lambda k: distill_teacher.SIBLING.format(texts[k]) + again
        first = {k: next(j for j in order if j != k) for k in every}
        others = {k: [j for j in reversed(order) if j != k and not right[j]][:METHOD.hints] or [first[k]] for k in every}
        said = {k: show(first[k]) for k in every}
        wrong = [{k: show(others[k][r]) for k in every if len(others[k]) > r} for r in range(METHOD.hints)]
    elif reads == 'attempt':
        said = {k: distill_teacher.VERDICT[right[k]].format(texts[k]) for k in every}
    elif reads == 'context':
        said = same(CONTEXT + again)
    elif reads == 'brief':
        said = same(distill_teacher.BRIEF)
    elif reads == 'solution':
        said = same(solution(transcript, reference))
        if None in said.values():
            return {}, {}
    else:
        said = same(distill_teacher.key_facts(transcript) if SETTINGS.get('show_facts') else None)
    tables = dict(teacher=[(model, weight, said) for model, weight in cast.teachers(source)])
    if 'base' in METHOD.needs:
        tables['base'] = [(cast.start, 1, same(None))]
    if 'probe' in METHOD.needs:
        # The paper's probe has the solution but not the question. Here that would be the list of key facts without the meeting, and it would take away just what
        # the list teaches. So the probe reads the meeting with the list of another one: what falls out is what any list in the prompt does.
        tables['probe'] = [(cast.start, 1, same(strange))]
    if wrong:
        tables['wrong'] = [(cast.teachers()[0][0], None, x) for x in wrong if x]
    return tables, {k: marks[k] for k in said}


def other_words(cast, tokenizer, theirs, transcript, prompt, sequences, texts, extras):
    """gold and alm: the lesson of a meeting for a teacher that reads the prompt in its own chat format and the summaries in its own tokens."""
    n, model = prompt.size(1), cast.teachers()[0][0]
    lines = [distill_words.line_up(tokenizer, theirs, x[0, n:].tolist(), tokenizer.decode(x[0, n:-1 if ended else None], skip_special_tokens=False), ended)
             for x, ended in ((x, x[0, -1].item() == tokenizer.eos_token_id) for x in sequences)]
    head = distill_words.prompt_of(theirs, transcript, extras[0]).to(prompt.device)
    read = dict(model=model, weight=1, lens=[head.size(1)] * len(lines),
                sequences=[torch.cat((head, x['their_tokens'][None].to(prompt.device)), 1) for x in lines])
    here = lambda x: x.to(prompt.device) if isinstance(x, torch.Tensor) else x
    return dict(sequences=list(sequences), prompt_len=n, read=dict(teacher=[read]), marks=[{k: here(v) for k, v in x.items()} for x in lines])


def teachers_texts(cast, tokenizer, prompts, stop_ids, known):
    """gad: per meeting one summary of the teacher as token ids behind the prompt, or the one a person wrote. None: it did not come to its end."""
    if not TEACHER:
        return [distill_writers.as_written(tokenizer, prompt, m['reference'], True) for prompt, m in zip(prompts, known)]
    size, base.GROUP_SIZE = base.GROUP_SIZE, 1
    try:
        written = base.generate_meetings(cast.together(), tokenizer, prompts, stop_ids)
    finally:
        base.GROUP_SIZE = size
    return [None if getattr(texts[0], 'reason', None) else sequences[0] for sequences, texts in written]


def record(run_id, epoch, place, step, i, transcript, prompt, sequences, texts, results, extras):
    """One meeting of a batch for the rollout file, in the shape of the GRPO run's, and what the teacher read. Without a judge its fields are empty."""
    return dict(timestamp=datetime.now(timezone.utc).isoformat(), run_name=RUN, wandb_run_id=run_id, epoch=epoch, sample_idx=place, data_idx=i,
                global_step=step, prompt_tokens=prompt.size(1), transcript=transcript, rollouts=[
                    dict(rollout_idx=k, candidate_id=getattr(t, 'archive_id', None), summary=t, response_tokens=x.size(1) - prompt.size(1),
                         reward=r and r.reward, judgement=r and asdict(r), teacher_reads=extras.get(k), unfinished=getattr(t, 'reason', None))
                    for k, (x, t, r) in enumerate(zip(sequences, texts, results))])


def numbers(done, scores, summaries):
    """What the charts show of a step, by the names inside the program (mixed_metrics.LAYOUT). scores: per meeting the rewards of the summaries the
    student learned from. summaries: (transcript, what is known of the meeting, text, ...) of all. With the writer 'both' the second half of those of every
    meeting are the teacher's; how long and how complete they are is not the student's doing. (The other summary/* charts are made by mixed_metrics.py, from
    both halves.)"""
    own = [x for k, x in enumerate(summaries) if METHOD.writer != 'both' or k % (2 * base.GROUP_SIZE) < base.GROUP_SIZE]
    sizes = [SimpleNamespace(length=keyfacts.summary_length(t), budget=keyfacts.length_budget(m), unfinished=getattr(t, 'reason', None))
             for m, _, t, *_ in own]
    out = {'distill/divergence': done['divergence'], 'distill/kl_to_teacher': done['apart'], 'distill/kept_rate': len(done['places']) / max(1, len(summaries)),
           **{f'distill/{k}': done[k] for k in ('discriminator_loss', 'discriminator_right', 'discriminator_spread') if k in done},
           'sampling/approx_entropy': done['entropy'], 'train/grad_norm': done['grad_norm'],
           'train/loss': done['loss'], 'train/learning_rate': SETTINGS['lr'], **diag.prefixed('length', diag.length_stats(sizes))}
    overlap = [x for _, known, t, *_ in own if not getattr(t, 'reason', None) and (x := coverage.recall(known['reference'], t)) is not None]
    if overlap:
        out['coverage/reference_recall_mean'] = fmean(overlap)
    gains = dict(zip(done['places'], done['gains']))
    kept = [[(gains[n, i], reward) for i, reward in enumerate(rewards) if (n, i) in gains] for n, rewards in enumerate(scores)]
    agreement = [x for pairs in kept if len(pairs) > 1 and (x := coverage.corr(*map(list, zip(*pairs)))) is not None]
    if agreement:
        out['distill/agrees_with_judge'] = fmean(agreement)
    return out


# ---------------------------------------------------------------- before the run of opd: how good is the teacher?

def score_teacher():
    """The teacher writes the summaries of the 32 validation meetings itself, and the judge scores them by the rule of every run. The student learns to
    write as the teacher does, so it will hardly get more than this, and less when the teacher reads the key facts of the meeting (show_facts), which the
    student never does. A stop loses nothing: the same command goes on with the meetings still missing."""
    base.luna_key()
    info = {}
    _, validation = base.load_split(meetings_info=info)
    rule = keyfacts.rule(validation)
    if problem := keyfacts.usable({'validation': validation}):
        raise RuntimeError(problem)
    if not STRONG or not (TEACHER or MIXED):
        raise SystemExit('--score is for a stronger teacher: OPD_TEACHER, or OPD_TEACHERS with weights')
    name = f'{Path(TEACHER).name}-{teacher_name()}' if not MIXED else 'mix-' + hashlib.sha256(json.dumps(who(), sort_keys=True).encode()).hexdigest()[:12]
    root = Path(base.SAVE_DIR).parent / 'teachers' / name
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / '.writer.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f'{name} is already being scored') from None
    known = root / 'meetings.info'
    known.write_text(json.dumps(info['validation'], ensure_ascii=False), encoding='utf-8')
    os.environ['MIXED_VALIDATION_INFO'] = str(known)
    coverage.fixed_meetings = lambda meetings: range(len(meetings))  # keep every summary for reading, not one per source
    if SETTINGS.get('show_facts'):
        base.build_prompt_ids = lambda tok, transcript, _: distill_teacher.teacher_prompt(tok, transcript, distill_teacher.key_facts(transcript))
    first = TEACHER if not MIXED else next(x for x in TEACHERS if x != 'base')
    tokenizer, model = base.AutoTokenizer.from_pretrained(first, trust_remote_code=False), Cast(None).together()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    print(f'[Teacher] {who() if MIXED else TEACHER} writes {len(validation)} summaries', flush=True)
    scores = root / f'{hashlib.sha256(rule.encode()).hexdigest()[:8]}-0.json'  # another rule, another file. The number at the end is read as the step
    reward = base.validation_reward(model, tokenizer, validation, stops(model, tokenizer), base.make_judge(base.VALIDATION_JUDGE_CONCURRENCY), 'cuda', scores)

    kept = json.loads(scores.with_suffix('.parts').read_text())
    parts = coverage.validation_parts(kept, len(validation))
    counts, _, rows = zip(*json.loads(scores.with_suffix('.details').read_text(encoding='utf-8')).values())
    rows = [dict(zip(coverage.SAMPLE_COLUMNS, row)) for row in sorted(filter(None, rows), key=lambda row: row[1])]
    by_source = {s: fmean(r['reward'] for r in rows if r['source'] == s) for s in sorted({r['source'] for r in rows})}
    said = [f'validation/reward={reward:.4f}', *(f'{k}={parts[k + "_mean"]:.4f}' for k in ('precision', 'recall') if k + '_mean' in parts),
            'length/budget=%.2f' % fmean([c['length'] / c['budget'] for c in counts if not c['truncated']] or [0]),
            f"cut off {sum(c['truncated'] for c in counts)} of {len(rows)}", f"not scored by the judge {sum(x == 'unscored' for x in kept.values())}"]
    why = dict(blank='Counts as 0: cut off at the length limit, empty, or with thinking marks.', unscored='Counts as 0: the judge gave no score.')
    page = [f'# {name}' + (f'\n\n{who()}' if MIXED else ''), ' | '.join(said), ' | '.join(f'{s} {v:.3f}' for s, v in by_source.items())]
    for r in rows:
        part = kept[str(r['meeting'])]
        page += [f"## Meeting {r['meeting']}, {r['source']}: {r['reward']:.3f}", r['summary']]
        page += [why[part]] if part in ('blank', 'unscored') else [f"Missed key facts:\n{r['missed_key_facts'] or '-'}", f"Wrong claims:\n{r['wrong_claims'] or '-'}"]
    (root / 'summaries.md').write_text('\n\n'.join(page) + '\n', encoding='utf-8')
    print(f'[Teacher] {name}: ' + ' | '.join(said) + '\n[Teacher] ' + page[2] + f"\n[Teacher] all summaries: {root / 'summaries.md'}", flush=True)


# ---------------------------------------------------------------- gad: a step without the teacher's tables

def gad_step(policy, cast, optimizer, judge, prompts, batches, theirs, step):
    """theirs: per meeting the teacher's summary as token ids with the prompt, or None. First the discriminator learns alone, then the student learns from the
    teacher's texts as they are, then from the discriminator's scores."""
    limits = base.TRAIN_MICROBATCH, base.TRAIN_TOKEN_BUDGET
    there = [n for n, x in enumerate(theirs) if x is not None]
    if not there:  # not one of the teacher's summaries came to its end
        return dict(divergence=0.0, apart=0.0, entropy=0.0, loss=0.0, grad_norm=0.0, gains=[], places=[], limit=limits[0], nothing=1, discriminator_right=0.0)
    groups = [(prompts[n].size(1), batches[n][0]) for n in there]
    texts = [(prompts[n].size(1), [theirs[n]]) for n in there]
    mine, wise = judge.scores(groups, *limits), judge.scores(texts, *limits)
    read = lambda model, group, **more: [rl_update.frozen_scores(model, seq, n, *limits, **more) for n, seq in group]
    own, given = [], []
    for i, ((n, seq), numbers, old, ref, (_, text)) in enumerate(zip(groups, mine, read(policy, groups, entropy=True), read(cast.start, groups), texts)):
        some = rl_update.summaries(i, n, seq, numbers, old, ref)
        for k, s in enumerate(some):
            s.extra.update(number=k, place=(there[i], k))
        own += some
        given.append(Sample(i, 0.0, torch.zeros(text[0].size(1) - n), extra=dict(ids=text[0], prompt=n, foreign=True)))
    count = sum(s.length for s in own)
    out = dict(divergence=0.0, apart=0.0, entropy=float(sum(s.entropy.sum() for s in own)) / count, loss=0.0, grad_norm=0.0, gains=[], places=[], limit=limits[0])
    knows = torch.cat([b > a for a, b in zip(mine, wise)]).float().mean().item() > 0.5
    if step >= judge.alone + judge.warmup and not knows:
        out['rests'] = 1  # a discriminator that prefers the student's summaries has nothing to teach: the student waits until it knows better
    elif step >= judge.alone + judge.warmup:
        done = rl_update.update(policy, optimizer, METHOD, METHOD.prepare(own), *limits)
        out.update({k: done[k] for k in ('loss', 'limit', 'not_finite') if k in done}, grad_norm=done.get('grad_norm', float('nan')),
                   gains=[s.reward for s in own], places=[s.extra['place'] for s in own])
    elif step >= judge.alone:
        words = sum(s.length for s in given)
        out['loss'], _, out['limit'] = rl_update.accumulate(policy, optimizer, given, lambda s, lp: -lp.sum() / words, *limits)
        norm = rl_update.take_step(policy, optimizer)
        out.update(grad_norm=float('nan') if norm is None else norm, places=[s.extra['place'] for s in own], gains=[s.reward for s in own])
        if norm is None:
            out['not_finite'] = 1
    out.update(judge.learn(own, given, mine, wise, *limits))
    out['divergence'] = out['loss']
    return out


# ---------------------------------------------------------------- the run

def learnable(info, transcripts):
    """The places of the meetings a method can learn from: those for which there is what its teacher has to read."""
    human = ALGO == 'sdft' or SETTINGS.get('solution') == 'human' or (ALGO == 'gad' and not TEACHER)
    facts = SETTINGS.get('solution') == 'facts'
    return [i for i, known in enumerate(info) if (not human or (known['reference'] or '').strip()) and (not facts or keyfacts.facts_for(transcripts[i]))]


def main():
    base.luna_key()
    root = Path(base.SAVE_DIR)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / '.writer.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f'{RUN} is already running') from None
    store, cohorts, info = LocalStore(root), {}, {}
    transcripts, validation = base.load_split(store.dataset(base.SPLIT_DIR), cohorts, info)
    usable = learnable(info['train'], transcripts)
    if ALGO == 'mopd' and (strange := {known['source'] for known in info['train']} - {*TEACHERS}) and 'other' not in TEACHERS:
        raise SystemExit(f'mopd: no teacher for the meetings of {", ".join(sorted(strange))}. Name one for "other"')
    print(f'[Data] {len(usable)} of {len(transcripts)} meetings to train on, validation={len(validation)} (held out)')
    os.environ['MIXED_REWARD_RULE'] = keyfacts.rule([*transcripts, *validation])  # the validation process checks that it scores the same way
    if problem := keyfacts.usable({'train': transcripts, 'validation': validation}):
        raise RuntimeError(problem)
    store.restore(root)
    folder, state = base.find_latest_checkpoint(root)
    step = state.get('global_step', 0)
    if step > base.MAX_STEPS:
        raise SystemExit(f'{RUN} is at step {step} already, further than RL_MAX_STEPS={base.MAX_STEPS}. Start it with the RL_MAX_STEPS it was extended to.')
    rule = json.dumps(dict(SETTINGS, algo=ALGO, meetings=base.PROMPTS_PER_BATCH, reward=os.environ['MIXED_REWARD_RULE'], teacher=who(), start=base.start_mark(),
                           **({} if ALGO in DEFAULTS else dict(method=base.settings_of(METHOD))), **(dict(steps=base.MAX_STEPS) if SCHEDULED else {}),
                           **(dict(companion={**base.settings_of(distill_gad.Discriminator), **SETTINGS['companion']}) if ALGO == 'gad' else {})), sort_keys=True)
    write_down = settled(root, state, rule)
    base.ALGO_RULE = rule  # train_rl writes it into every checkpoint
    print(f'[Run] {RUN}: {rule}', flush=True)
    run = open_wandb(root, state, rule, usable, validation)
    run_id = run and run.id
    archive.start(run_id, store, dict(run_tag=RUN, rule=rule, model=base.STUDENT_MODEL_PATH, resume_step=step))

    source = folder or base.STUDENT_MODEL_PATH
    print(f'[Model] the student goes on from step {step}: {source}', flush=True)
    tokenizer = base.AutoTokenizer.from_pretrained(source, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    policy, cast, theirs = load(source), Cast(source), {}
    for name, model in cast.strong.items():
        theirs[name] = base.AutoTokenizer.from_pretrained(name, trust_remote_code=False)
        if ALGO in ('gold', 'alm'):
            distill_words.check(tokenizer, 'student'), distill_words.check(theirs[name], 'teacher')
            METHOD.shared = tuple(x.to('cuda:0') for x in distill_words.shared_words(tokenizer, theirs[name]))
            print(f'[Model] the two vocabularies share {len(METHOD.shared[0])} words, {len(METHOD.shared[0]) / model.lm_head.weight.size(0):.0%} of the teacher\'s', flush=True)
        else:
            distill_teacher.require_same_words(tokenizer, policy.lm_head.weight.size(0), theirs[name], model.lm_head.weight.size(0))
    policy.gradient_checkpointing_enable()
    policy.config.use_cache = False
    stop_ids = stops(policy, tokenizer)
    optimizer = (FollowedAdamW8bit if cast.follower else base.MasterAdamW8bit)(policy.parameters(), lr=SETTINGS['lr'], weight_decay=0.01)
    optimizer.build_master()
    if folder:
        optimizer.load_state_dict(state.pop('optimizer'))
    if cast.follower:
        optimizer.attach(cast.follower, SETTINGS.get('follow', METHOD.follow), METHOD.every, step)
    discriminator = None
    if ALGO == 'gad':
        def make_optimizer(model, lr):
            made = base.MasterAdamW8bit(model.parameters(), lr=lr, weight_decay=0.01)
            made.build_master()
            return made
        second = load(base.STUDENT_MODEL_PATH)
        second.gradient_checkpointing_enable()
        discriminator = distill_gad.Discriminator(second, make_optimizer, **SETTINGS['companion'])
        if folder:
            discriminator.load(state.pop('companion'))
    again = Again() if isinstance(METHOD, Distillation) else None
    write_down()

    scorer = base.make_judge(base.JUDGE_CONCURRENCY)
    if not scorer.works():  # one small request of each kind, before the GPU is put to work
        print('[Judge] no answer at the start: the first batch and the validation will wait for it', flush=True)
    writer, saved, dropped = base.CheckpointWriter(root, store, validation, discriminator), step, 0
    telemetry = open_telemetry(run, root, store, step, info, cohorts) if run else None
    Path(base.ROLLOUT_LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
    distill_writers.close(base.ROLLOUT_LOG_PATH)
    log = open(base.ROLLOUT_LOG_PATH, 'a', encoding='utf-8')
    try:
        if run and not base.step_zero_done(root, run_id):
            writer.baseline = writer.pool.submit(base.score_step_zero, root, run_id, validation)
        if folder and not store.finalized(step):  # the machine stopped before this checkpoint had its score
            writer.pending = writer.pool.submit(base.score_and_archive, store, folder, step, validation, True)
        for epoch, start, indices in batches_from(usable, state.get('epoch', 0), state.get('sample_idx', -1) + 1):
            if step >= base.MAX_STEPS:
                break
            writer.poll()
            began = perf_counter()
            torch.cuda.reset_peak_memory_stats()
            seen, last = epoch * len(usable) + start + len(indices), start + len(indices) - 1
            attempt = diag.Attempt(seen, [], SETTINGS['summaries'], base.MAX_PROMPT_TOKENS, began, torch.cuda)  # collects what the charts need
            diag.active.set(attempt)
            torch.manual_seed(base.SEED + seen)  # a batch has random numbers of its own, so a restart writes the same summaries again
            if isinstance(METHOD, Distillation):
                METHOD.at(step, base.MAX_STEPS)
            if old := again and again.batch(step, base.SEED + seen):  # this step learns from summaries of earlier steps. The meetings of its place are passed over
                place = {text: i for i, text in enumerate(transcripts)}
                old = [x for x in old if x[0] in place]
                indices = [place[text] for text, _, _ in old]
            meetings, known = [transcripts[i] for i in indices], [info['train'][i] for i in indices]
            prompts = [base.build_prompt_ids(tokenizer, m, base.MAX_PROMPT_TOKENS).to('cuda:0') for m in meetings]
            attempt.indices, attempt.lengths = indices, [p.size(1) for p in prompts]
            archive.begin(step + 1, epoch, indices, transcripts, prompts, tokenizer)
            if old:
                batches = [([distill_writers.as_written(tokenizer, prompt, text, ended) for text, ended in texts[:SETTINGS['summaries']]],
                            [text if ended else base.Unfinished(text) for text, ended in texts[:SETTINGS['summaries']]]) for prompt, (_, _, texts) in zip(prompts, old)]
                judged, gen_s = [], 0.0
            else:
                batches, judged, gen_s = write(policy, cast, tokenizer, prompts, stop_ids, meetings, scorer, attempt)

            lessons, scores, summaries, left = [], [], [], iter(judged)
            for n, (i, meeting, m, prompt, (sequences, texts)) in enumerate(zip(indices, meetings, known, prompts, batches)):
                results = [next(left) for _ in texts] if judged else [None] * len(texts)
                if ALGO in ('gold', 'alm'):
                    extras = dict.fromkeys(range(len(texts)), distill_teacher.key_facts(meeting) if SETTINGS['show_facts'] else None)
                    lessons.append(other_words(cast, tokenizer, theirs[TEACHER], meeting, prompt, sequences, texts, extras))
                elif ALGO != 'gad':
                    others = [solution(meeting, y['reference'], x) for x, y in zip(meetings[n + 1:] + meetings[:n], known[n + 1:] + known[:n]) if x != meeting]
                    tables, marks = readings(cast, m['source'], meeting, texts, results, m['reference'], next(filter(None, others), None))
                    extras = tables['teacher'][0][2] if tables else {}
                    for k, mark in marks.items():
                        tokens = sequences[k].size(1) - prompt.size(1)
                        if METHOD.writer == 'both':
                            mark['foreign'] = k >= base.GROUP_SIZE
                        if METHOD.writer == 'together' and hasattr(METHOD, 'ahead'):
                            mark['theirs'] = torch.arange(tokens, device=prompt.device) < METHOD.ahead
                    if tables:
                        lessons.append(distill_teacher.lesson(tokenizer, meeting, prompt, sequences, tables, marks))
                        if judged:
                            scores.append([results[k].reward for k in extras])
                else:
                    extras = {}
                if not old:
                    base.save_rollout_record(log, record(run_id, epoch, start + n, step + 1, i, meeting, prompt, sequences, texts, results, extras))
                    log.flush()
                summaries += [(meeting, m, t, r.reward if r and r.parse_ok else None, extras.get(k)) for k, (t, r) in enumerate(zip(texts, results))]
            updating = perf_counter()
            if ALGO == 'gad':
                given = teachers_texts(cast, tokenizer, prompts, stop_ids, known)
                done = gad_step(policy, cast, optimizer, discriminator, prompts, batches, given, step)
            else:
                torch.manual_seed(base.SEED + seen)  # what a method leaves to chance does not depend on how many tokens were drawn before
                done = distill_teacher.update(policy, optimizer, METHOD, lessons, base.TRAIN_MICROBATCH, base.TRAIN_TOKEN_BUDGET)
            torch.cuda.synchronize()
            attempt.stage['update_wall_s'] = perf_counter() - updating
            attempt.counts.update(usable=len(done['places']), comparable=len(lessons))
            if 'not_finite' in done:
                dropped += 1
                attempt.counts['dropped'] = len(lessons)
                if telemetry:
                    telemetry.log_attempt(attempt, batches, judged, [], gen_s, step)
                print('[Train] the gradient of this batch is not finite, no update from it', flush=True)
                if dropped >= 3:
                    raise RuntimeError('the gradient was not finite in 3 batches in a row')
                continue
            dropped, step = 0, step + 1

            rewards, shown = [x[3] for x in summaries if x[3] is not None], numbers(done, scores, summaries)
            peak = torch.cuda.max_memory_allocated() / 1024 ** 3
            print(f'[Epoch {epoch} | Step {step}] ' + (f'reward={fmean(rewards):.3f} | ' if rewards else '') +
                  f"divergence={done['divergence']:.4f} | kl={done['apart']:.4f} | entropy={done['entropy']:.3f} | grad_norm={done['grad_norm']:.2f} | "
                  f"length/budget={shown['length/to_budget_mean']:.2f} truncated={shown['length/truncated_rate']:.2f} | gen={gen_s:.1f}s "
                  f"batch={perf_counter() - began:.1f}s summaries={len(done['places'])} peak={peak:.2f}GiB" +
                  (' | old summaries' if old else '') + (' | nothing to learn, no update' if done.get('nothing') else '') +
                  (f" | the discriminator is right in {done['discriminator_right']:.0%}, its numbers differ by {done.get('discriminator_spread', 0):.2f}" if discriminator else '') +
                  (' | the student rests' if done.get('rests') else ''), flush=True)
            if telemetry:
                if step % base.VALIDATE_EVERY_STEPS == 0:
                    # str(t): a finished and an unfinished summary are of two classes, which W&B refuses in one column
                    shown['samples/rollouts'] = base.wandb.Table(columns=['step', 'source', 'summary', 'reward', 'teacher_reads'],
                                                                 data=[[step, m['source'], str(t), *rest] for _, m, t, *rest in summaries])
                telemetry.log_attempt(attempt, batches, judged, [(m['sequences'],) for m in lessons], gen_s, step, shown)
            archive.emit('steps', global_step=step, epoch=epoch, sample_idx=last)
            archive.flush()
            if step == base.MAX_STEPS or step // base.SAVE_EVERY_STEPS > saved // base.SAVE_EVERY_STEPS:
                # The steps need no judge, except in sdpo, but a validation does. While it is away the training runs ahead, but not further than this
                # without a checkpoint: then submit() waits for the validation.
                if step < base.MAX_STEPS and step - saved < 4 * base.SAVE_EVERY_STEPS and writer.busy():
                    print(f'[Checkpoint] step {step} not saved yet, the previous one is still being validated', flush=True)
                else:
                    writer.submit(policy, tokenizer, optimizer, epoch, last, step, run_id, saved)
                    saved = step
        writer.wait()
        rewards = {s: v for s, v in store.scores().items() if v is not None}
        best = max(rewards, key=lambda s: (rewards[s], s), default=None)
        print(f'[Run] finished at step {step}. ' + (f'Best checkpoint: step_{best}, validation/reward={rewards[best]:.4f}' if rewards else
                                                    'It was too short for a validation'), flush=True)
    except BaseException as exc:
        STOPPING.set()  # ends the waits, also those of the validation
        print(f'[Train] stopped with {type(exc).__name__}, waiting for pending work', flush=True)
        raise
    finally:
        try:
            writer.close()
        finally:
            log.close()
            if telemetry:
                telemetry.close()
                base.wandb.finish()


if __name__ == '__main__':
    try:
        score_teacher() if sys.argv[1:] == ['--score'] else main()
    finally:
        archive.close()
