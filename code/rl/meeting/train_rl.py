"""The trainer of baseline-mixed-v2r1 with another update step: rl_update.py makes it, for every online method of rl_algos. Start it with run_rl.sh.
What is not about the update is as it was there: data, prompt, sampling, judge, reward, optimizer, validation, checkpoints, charts."""
import copy, tempfile, shutil
from collections import Counter
from mixed_validation import ValidationLogger, safe_record, checkpoint_event, save_text
import mixed_metrics as diag
import mixed_coverage as coverage
import mixed_keyfacts as keyfacts
from concurrent.futures import ThreadPoolExecutor
import asyncio
import json
import math
import os
import sys
from time import perf_counter
STARTED = perf_counter()
import random
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import wandb
except ImportError:
    wandb = None

from hallucination_reward import LunaFlexScorer, LUNA_MODEL, luna_key, Unfinished

# ================= settings =================
STUDENT_MODEL_PATH = os.environ.get("STUDENT_MODEL_PATH", "/tmp/mixed-models/Qwen3.5-2B")
from mixed_split import SPLIT, RUN_TAG, ALGO, VALIDATION_COUNT, TRAIN_COUNT, MANIFEST_SHA
from mixed_b2 import until_online, STOPPING
STORAGE = Path(os.getenv('RL_STORAGE', '/storage'))  # the disk that survives a stop of the machine
SPLIT_DIR = STORAGE / 'datasets' / SPLIT
TRAIN_JSONL_PATH = str(SPLIT_DIR / 'train.jsonl')
VALIDATION_JSONL_PATH = str(SPLIT_DIR / 'validation.jsonl')
SAVE_DIR = os.getenv('MIXED_SAVE_DIR', f'{STORAGE}/checkpoints/{RUN_TAG}')
import mixed_archive as archive
import mixed_luna_metrics as luna_metrics
import mixed_prewarm as prewarm
print = archive.log
if str(STORAGE) != '/storage':
    archive.ROOT = STORAGE / 'rollouts' / '.b2-queue-v1'
ROLLOUT_LOG_PATH = os.getenv('MIXED_ROLLOUT_LOG_PATH', f'{STORAGE}/rollouts/{RUN_TAG}.jsonl')

TEACHER_MODEL = LUNA_MODEL

USE_WANDB = os.environ.get("USE_WANDB", "1") == "1"
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "meeting-sum-grpo")
WANDB_RUN_NAME = RUN_TAG
WANDB_ID_FILE = 'wandb_run_id.baseline-mixed.txt'
WANDB_API_KEY = os.environ.get("WANDB_API_KEY", "")

MAX_PROMPT_TOKENS = 262144  # the model's context; the longest meeting has 24,339 tokens, so nothing is cut
SOLO_PROMPT_TOKENS = 12000  # a longer meeting is generated alone, not padded together with others
# Generation limits including EOS. A summary of this task needs far less; one that does not end within the limit
# scores 0, in training (kept in its group, see Unfinished) and in validation. Until 2026-12-17 training allowed
# 6656: a single candidate that ran on kept its whole batch generating to the limit, and the cache of every step is
# as long as the prompt plus the limit.
MAX_NEW_TOKENS = keyfacts.MAX_NEW_TOKENS  # 4096. With the reward in mixed_keyfacts: the restart check covers them
VALIDATION_MAX_NEW_TOKENS = keyfacts.VALIDATION_MAX_NEW_TOKENS
# Sample from the full distribution: the loss scores every token with the full softmax, so the sampler must not
# cut off the tail. baseline-mixed-v2 sampled with top_k 50 and top_p 0.95. Tokens it could never draw got no
# negative feedback, and the probability they held grew from 4% at step 100 to 98% at step 241: the run collapsed.
TRAIN_SAMPLING = dict(temperature=1.0, top_p=1.0, top_k=0)
GROUP_SIZE = 8  # independent GRPO candidates per meeting
PROMPTS_PER_BATCH = int(os.getenv('GRPO_PROMPTS_PER_BATCH','8'))
TRAIN_MICROBATCH = int(os.getenv('GRPO_TRAIN_MICROBATCH','2'))
TRAIN_TOKEN_BUDGET = int(os.getenv('GRPO_TRAIN_TOKEN_BUDGET','32768'))
ROLLOUT_TOKEN_BUDGET = int(os.getenv('GRPO_ROLLOUT_TOKEN_BUDGET','384000'))
VALIDATION_BATCH_SIZE = int(os.getenv('GRPO_VALIDATION_BATCH_SIZE','16'))
JUDGE_CONCURRENCY = int(os.getenv('GRPO_JUDGE_CONCURRENCY','64'))
VALIDATION_JUDGE_CONCURRENCY = int(os.getenv('GRPO_VALIDATION_JUDGE_CONCURRENCY','64'))
if min(PROMPTS_PER_BATCH, TRAIN_MICROBATCH, TRAIN_TOKEN_BUDGET, ROLLOUT_TOKEN_BUDGET, VALIDATION_BATCH_SIZE, JUDGE_CONCURRENCY,VALIDATION_JUDGE_CONCURRENCY)<1:
    raise ValueError('GRPO batch settings must be positive')
# Shared by training rollouts and validation. A zero budget alone means uncapped.
ENABLE_THINKING = keyfacts.ENABLE_THINKING  # False; covered by the restart check
THINK_BUDGET = int(os.environ.get('GRPO_THINK_TOKENS', '4096')) if ENABLE_THINKING else 0
THINK_END = 248069 if ENABLE_THINKING else None
if not 0 <= THINK_BUDGET < min(MAX_NEW_TOKENS, VALIDATION_MAX_NEW_TOKENS):
    raise ValueError('GRPO_THINK_TOKENS must be 0 (uncapped) or below both generation limits')
# No further update from a batch once the policy has moved this far from its author (KL per token): a net for a learning rate that is too high. In the toy
# world a healthy batch moves it by 0.0005 to 0.002, and from 0.007 on it does harm.
TARGET_KL = float(os.getenv('RL_TARGET_KL', '0.005'))
# The advantages of a meeting are its rewards divided by their standard deviation, but never by less than this. In the
# first run about one meeting in ten had eight scores closer together than 0.05: differences of the size of the judge's
# noise, which the division blew up to advantages as large as any other meeting's.
ADV_STD_FLOOR = 0.05
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # rl_algos stands next to this folder
import rl_extra
import rl_update
from rl_algos.critic import PPO
from rl_algos.data import LUFFY
from rl_algos.dpo import OnlineDPO
from rl_algos.explore import EXPLORE
from rl_algos.online import ONLINE, by_question
from rl_algos.process import PRIME
METHODS = {**ONLINE, **EXPLORE, 'ppo': PPO, 'prime': PRIME, 'luffy': LUFFY, 'online_dpo': OnlineDPO, 'rlhf': ONLINE['grpo']}  # rlhf: another source of the scores
COMPANIONS = dict(ppo=rl_extra.Critic, prime=rl_extra.RewardModel)
# What the methods start from. RL_SETTINGS, a JSON object, changes it, for example '{"hi": 1.5, "passes": 2}' or '{"companion": {"lr": 5e-6}}'.
# The sizes behind it: a batch has 64 summaries of about 700 tokens, 45,000 in all. The scores of one meeting differ by about 0.07 (their std in
# v2r1), those of a batch by 0.13, and the judge's noise is about 0.05.
#
# Updates per batch. After a single one, as in v2r1, a batch is gone, the ratio pi / pi_old was 1 everywhere, and cispo, gspo, sapo, luspo and vespo are GRPO
# with another average. So these, and the others whose idea is about a policy that has moved, cut the batch into 4 parts with an update after each, as the
# papers of GSPO and SAPO do. This costs nothing: every summary is still read once. The rest make one update and can be compared with v2r1's curve directly.
# '{"passes": 4}' makes 4 updates from the whole batch; a further pass costs about 40 seconds of the GPU (an estimate).
# More updates need a smaller learning rate, see learning_rate(). In the toy world with batches of this size (toy/compare_updates.py, nine methods, three
# seeds, from 55% right answers) one update comes to 77%, 4 parts with half the rate to 77%, 4 passes with a quarter of it to 78%. But 4 passes with the
# full rate come to 55%: gspo, luspo and sapo end below their start.
KL = 0.01  # as in the finished GRPO run. It is weighed against advantages of size 1, ...
KL_RAW = 0.001  # ... and where a method leaves them at the size of the scores, about 0.1, this weighs the same
METHOD_DEFAULTS = dict(
    reinforce=dict(kl=KL_RAW), rloo=dict(kl=KL_RAW),
    reinforce_pp=dict(kl=KL_RAW),  # inside the return, summed over the summary: 0.01 would cost 2 points at a KL of 0.3 per token
    dr_grpo=dict(kl=KL_RAW, max_length=1024),  # a token counts as in a summary of 1,024; the constant only sets the size of the gradient
    dapo=dict(parts=4, min_std=ADV_STD_FLOOR),  # a meeting whose scores differ by less than the judge's noise is left out
    cispo=dict(parts=4), sapo=dict(parts=4),
    gspo=dict(parts=4, lo=0.998, hi=1.0025),  # the limits of the LUSPO paper, for a 7B model with a batch in 8 parts and v2r1's learning rate.
    luspo=dict(parts=4, lo=0.998, hi=1.0025),  # GSPO's own, 0.9997 and 1.0004, are for a 30B model
    vespo=dict(parts=4),  # by an estimate the whole ratio of a summary is e^7 after a pass over it: its weight is 0 then, a second pass teaches nothing
    clip_cov=dict(min_std=ADV_STD_FLOOR, part=2e-3),  # 90 tokens of a batch. The paper's 2e-4 would be 9, or none in a batch of short summaries
    kl_cov=dict(parts=4, min_std=ADV_STD_FLOOR),  # part 2e-3, the paper's for its small model: also 90 tokens
    high_entropy=dict(min_std=ADV_STD_FLOOR),  # part 0.2 as in the paper: 9,000 tokens
    ppo=dict(parts=4, kl=KL_RAW, lam=1.0),  # lam 0.95 looks 20 tokens ahead: all but the end of a summary would only learn from the critic's guesses
    prime=dict(parts=4, kl=KL_RAW, min_std=ADV_STD_FLOOR),
    online_dpo=dict(kl=0.0, beta=0.05, best_worst=False, min_gap=0.05),  # All pairs of a meeting that the judge finds further apart than its noise: all 8 summaries are paid for anyway.
    #                             beta holds it at the reference. Two fresh summaries differ in ln pi/pi_ref by about 2 sqrt(KL), KL in nats per summary, so the brake acts from
    #                             1 / (4 beta^2) = 100 nats on, 0.17 per token: v2r1 stopped getting better at about 0.2
    luffy=dict(kl=0.0, max_length=1024),  # no KL, as in the paper: estimated on tokens the policy has not drawn it means nothing
    rlhf=dict(kl=0.02))  # InstructGPT's. One std of the scores may cost 1 / kl nats per summary: 50, where the usual 0.01 allows 100 and v2r1 went 0.2 to
#                          0.37 per token far. The reward model has only seen summaries from this way
SETTINGS = {'std_floor': ADV_STD_FLOOR, 'kl': KL, 'passes': 1, **METHOD_DEFAULTS.get(ALGO, {}), **json.loads(os.getenv('RL_SETTINGS') or '{}')}
COMPANION_SETTINGS = SETTINGS.pop('companion', {}) if ALGO in COMPANIONS else {}
for name in COMPANION_SETTINGS:  # asked here, like the method's own: the second model is made after the rule of the run is on the disk
    if not hasattr(COMPANIONS[ALGO], name):
        raise TypeError(f'{COMPANIONS[ALGO].__name__} has no setting {name}')
METHOD = METHODS[ALGO](**SETTINGS) if ALGO in METHODS else None  # None: the validation process of another trainer


def learning_rate(method):
    """v2r1's 1e-6 for one update per batch, and for more of them what makes the way per batch about as long. Adam moves every weight by about the rate,
    whatever the size of the gradient. The steps of several passes go the same way and add up. The gradient of a part, from a quarter of the summaries, is
    mostly noise: four such steps come only twice as far as one."""
    return 1e-6 / (method.passes * math.sqrt(method.parts)) if method else 1e-6


LR = float(os.getenv('RL_LR') or learning_rate(METHOD))
if ALGO == 'prime':  # the method has a beta too, but the reward model is where it is used
    COMPANION_SETTINGS = {'beta': METHOD.beta, **COMPANION_SETTINGS}
if ALGO == 'luffy' and METHOD.kl:
    raise SystemExit('luffy: kl must stay 0. A human summary says nothing about the distance between the policy and the reference model.')
diag.LAYOUT += (*rl_update.CHARTS, *rl_extra.CHARTS)
diag.TRAINING_SECTIONS += ('algo',)


def settings_of(thing):
    """Everything a method or a second model goes by, its own defaults too."""
    return {k: v for k in dir(thing) if k[0] != '_' and isinstance(v := getattr(thing, k), (int, float, str, tuple, list, type(None)))}


def one_card():
    """The cards this was written for: an A100 with 80 GB, or an RTX PRO 6000 (Blackwell, 96 GB). Exactly one is visible: start_common.sh sees to that."""
    name = torch.cuda.get_device_name(0) if torch.cuda.device_count() == 1 else f'{torch.cuda.device_count()} cards'
    if not ('A100' in name or 'RTX PRO 6000' in name) or torch.cuda.get_device_properties(0).total_memory < 77 * 1024**3:
        raise SystemExit(f'This run needs one A100 with 80 GB or one RTX PRO 6000. Found: {name}')


def start_mark(folder=STUDENT_MODEL_PATH):
    """A piece of the largest weight file of a model, here of the one that the run starts from and is compared with: the same wherever its folder lies."""
    import hashlib
    file = max(Path(folder).glob('*.safetensors'), key=lambda f: f.stat().st_size)
    with open(file, 'rb') as f:
        f.seek(file.stat().st_size // 2)
        return hashlib.sha256(f.read(1 << 20)).hexdigest()[:12]


def reward_model():
    """The checkpoint of the reward model that scores the training summaries, and what must stay the same about it. (None, {}): the judge scores them.
    RL_REWARD_MODEL names it, for any method. For rlhf it is by default the best one of the run baseline-mixed-reward-model."""
    folder = os.getenv('RL_REWARD_MODEL') or None
    if ALGO == 'rlhf' and not folder:
        folder = rl_extra.best_reward_model(STORAGE/'checkpoints'/'baseline-mixed-reward-model')
        if not folder:
            raise SystemExit('rlhf learns from the scores of a reward model. Train it first, up to its last step: bash run_offline.sh reward_model')
    if not folder:
        return None, {}
    if ALGO == 'luffy':
        raise SystemExit('luffy: RL_REWARD_MODEL must stay empty. The human summaries are scored by the judge, and inside a meeting only scores of one and the '
                         'same judge can be compared.')
    file = Path(folder)/rl_extra.SCALE
    if not file.is_file():
        raise SystemExit(f'{folder} is not a checkpoint of a reward model: it has no {rl_extra.SCALE}. Take one that has had its exam, every 20 steps.')
    about = dict(json.loads(file.read_text()), weights=start_mark(folder))
    if about['exam'] < 0.6 or about['slope'] <= 0:
        raise SystemExit(f"The reward model in {folder} puts only {about['exam']:.0%} of the pairs in the judge's order (0.5 is guessing). "
                         'Nothing can be learned from it.')
    if about['exam'] - about['exam_other_meeting'] < 0.03:
        raise SystemExit(f"The reward model in {folder} does not read the meeting: it finds the judge's order in {about['exam']:.0%} of the pairs, and in "
                         f"{about['exam_other_meeting']:.0%} when it is shown another meeting. From it one learns to write what looks good, true or not.")
    return Path(folder), about


# What must not change when a run is started again. Kept from its first start on, and in every checkpoint. main() adds the start_mark and the reward model.
ALGO_RULE = json.dumps(dict(algo=ALGO, lr=LR, target_kl=TARGET_KL, meetings=PROMPTS_PER_BATCH, summaries=GROUP_SIZE, method=settings_of(METHOD),
                            companion={**settings_of(COMPANIONS.get(ALGO)), **COMPANION_SETTINGS}), sort_keys=True)
# No update from a batch with too little to compare: fewer than half of its summaries take part (scored, in a
# meeting whose scores differ; a cut-off one counts, with its 0), or fewer than half of its meetings have scores
# that differ. A full batch: at least 32 of 64 summaries and 4 of 8 meetings. In baseline-mixed-v2, steps 238 to
# 241 were each an update from 2 or 3 summaries.
MIN_USABLE_SHARE = MIN_COMPARABLE_SHARE = 0.5
MAX_STEPS = int(os.getenv('RL_MAX_STEPS', '420'))  # the run ends here; a multiple of VALIDATE_EVERY_STEPS, so the last step is validated
NUM_EPOCHS = 2 + MAX_STEPS // (TRAIN_COUNT // PROMPTS_PER_BATCH)  # passes over the data at most, so that a run without a single update ends. 420 steps: 4,
#                                                                   though 2 are 412 steps; the rest is for methods that leave batches out
SAVE_EVERY_STEPS = int(os.getenv('RL_SAVE_EVERY', '5'))
VALIDATE_EVERY_STEPS = 20
if SAVE_EVERY_STEPS < 1 or VALIDATE_EVERY_STEPS % SAVE_EVERY_STEPS:
    raise SystemExit(f'RL_SAVE_EVERY must divide {VALIDATE_EVERY_STEPS}')
SEED = 42

# The student's prompt lives next to the reward, so that the restart check covers it. The request states the
# length budget of the meeting: keyfacts.student_request.
SUMMARY_SYSTEM_PROMPT = keyfacts.STUDENT_SYSTEM_PROMPT
# ==========================================


class MasterAdamW8bit(bnb.optim.AdamW8bit):
    """Adam updates an FP32 copy kept in CPU memory. The BF16 model receives the rounded result."""
    @torch.no_grad()
    def build_master(self, residual=None):
        params = [p for g in self.param_groups for p in g['params']]
        if residual is not None and len(residual) != len(params):
            raise ValueError('FP32 residual does not match the model')
        self.master = {}
        for i, p in enumerate(params):
            hi = p.detach().float()
            if residual is not None:
                hi += residual[i].to(p.device).float()
            self.master[p] = hi.cpu().pin_memory()

    @torch.no_grad()
    def update_step(self, group, p, gindex, pindex):
        work = torch.nn.Parameter(self.master[p].to(p.device))
        work.grad = p.grad.float()
        self.state[work] = self.state[p]  # same moments and step counter
        try:
            super().update_step(group, work, gindex, pindex)
        finally:
            del self.state[work]
        self.master[p].copy_(work.data)  # nothing is lost here
        p.copy_(work.data)  # one rounding, into the existing storage

    @torch.no_grad()
    def state_dict(self):
        out = super().state_dict()
        out['fp32_residual'] = [
            self.master[p].to(p.device, copy=True).sub_(p).to(torch.bfloat16).cpu()
            for g in self.param_groups for p in g['params']]
        return out

    def load_state_dict(self, saved, **kw):
        saved = dict(saved)
        residual = saved.pop('fp32_residual', None)  # None: an older checkpoint
        super().load_state_dict(saved, **kw)
        self.build_master(residual)


def decode_summary(tokenizer, response_ids):
    text = tokenizer.decode(response_ids, skip_special_tokens=True)
    if not ENABLE_THINKING:
        # Qwen closes its empty thinking block in the prompt, before response_ids.
        # Do not pass stray reasoning markup or its contents to the judge.
        return '' if '<think>' in text or '</think>' in text else text.strip()
    _, closed, answer = text.rpartition('</think>')
    if not closed or '<think>' in answer:
        return ''
    return answer.strip()


def load_split(blobs=None,validation_groups=None,meetings_info=None):
    import hashlib
    raw = blobs['manifest.json'] if blobs else (SPLIT_DIR / 'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError('Unexpected dataset version')
    manifest = json.loads(raw)
    if (manifest['files']['train']['rows'], manifest['files']['validation']['rows']) != (TRAIN_COUNT, VALIDATION_COUNT):
        raise ValueError('Split size mismatch')
    groups, texts = set(), set()
    parts = []
    for name, filename in [('train', TRAIN_JSONL_PATH), ('validation', VALIDATION_JSONL_PATH)]:
        data = blobs[Path(filename).name] if blobs else Path(filename).read_bytes()
        expected = manifest['files'][name]
        if hashlib.sha256(data).hexdigest() != expected['sha256']:
            raise ValueError(f'Changed split: {filename}')
        records = [json.loads(line) for line in data.splitlines()]
        if name=='validation' and validation_groups is not None:
            validation_groups.update(diag.cohorts(records))
        if meetings_info is not None:
            meetings_info[name]=coverage.meetings_info(records)
        meetings = {r['meeting_id'] for r in records}
        samples = [r['transcript'] for r in records]
        if (len(samples) != expected['rows'] or len(set(samples)) != len(samples)
                or groups & meetings or texts.intersection(samples)):
            raise ValueError('Split overlap or duplicate records')
        groups.update(meetings)
        texts.update(samples)
        parts.append(samples)
    return tuple(parts)


def code_versions():
    import hashlib
    here=Path(__file__).resolve().parent
    files=[Path(__file__),*here.glob('mixed_*.py'),*here.glob('rl_*.py'),here/'hallucination_reward.py',*(here.parent/'rl_algos').glob('*.py')]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in sorted(files)}


from transformers import StaticCache
from transformers.generation.logits_process import TopKLogitsWarper,TopPLogitsWarper,TemperatureLogitsWarper

@torch.no_grad()
def fast_sample(model, prompt, width, length, stop_ids, use_graph=True, test=False, prompt_mask=None, trace=None):
    # Rebuild the graph per group: KV state never crosses meetings or optimizer steps.
    ids = prompt.expand(width, -1).contiguous()
    n = ids.shape[1]
    cache = StaticCache(config=model.config, max_cache_len=n+length)
    decode_mask = F.pad(prompt_mask,(0,length),value=1) if prompt_mask is not None else None
    offsets = (prompt_mask.size(1)-prompt_mask.sum(dim=1,keepdim=True)) if prompt_mask is not None else None
    def forward(tokens):
        mask = prompt_mask if tokens.shape[1] > 1 else decode_mask
        positions = None
        if offsets is not None:
            # Align the rotary positions of left-padded and unpadded copies.
            positions = (torch.arange(tokens.size(1),device=tokens.device)[None,:] + cache.get_seq_length() - offsets).clamp_min(0)
        return model(input_ids=tokens, attention_mask=mask, position_ids=positions, cache=cache, logits_to_keep=1, use_cache=True).logits[:, -1].float()
    logits = forward(ids)
    current = ids[:, -1:].clone().contiguous()
    # Only the warpers that change something: with temperature 1, top_k 0 and top_p 1 the tokens are drawn from the
    # full softmax, the distribution the loss scores (TopKLogitsWarper refuses 0, and top_p 1 would only cost a sort).
    processors = []
    if TRAIN_SAMPLING["temperature"] != 1.0:
        processors.append(TemperatureLogitsWarper(TRAIN_SAMPLING["temperature"]))
    if TRAIN_SAMPLING["top_k"]:
        processors.append(TopKLogitsWarper(TRAIN_SAMPLING["top_k"]))
    if TRAIN_SAMPLING["top_p"] < 1.0:
        processors.append(TopPLogitsWarper(TRAIN_SAMPLING["top_p"]))
    stop = torch.tensor(stop_ids, device=ids.device)
    finished = torch.zeros(width, dtype=torch.bool, device=ids.device)
    generated = []
    chosen = [] if trace is not None and not test else None
    graph = None
    for i in range(length):
        if test:
            token = logits.argmax(-1,keepdim=True)
        else:
            for warp in processors:
                logits = warp(None, logits)
            probs = logits.softmax(-1)
            token = torch.multinomial(probs, num_samples=1)
            if chosen is not None:
                chosen.append(probs.gather(1,token))
            del probs
        if THINK_BUDGET and i == THINK_BUDGET:
            done = (torch.cat(generated, dim=1) == THINK_END).any(dim=1, keepdim=True)
            token = torch.where(done, token, THINK_END)
        generated.append(token)
        finished |= (token == stop[None, :]).any(-1)
        if i+1 == length or ((i+1) % 8 == 0 and finished.all().item()):
            break
        current.copy_(token)
        if not use_graph or i < 4:
            logits = forward(current)
        else:
            if graph is None:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    scores = forward(current)
            graph.replay()
            logits = scores
    if chosen:
        trace.append(torch.cat(chosen,dim=1).float().log())
    return torch.cat([ids]+generated, dim=1)


@torch.no_grad()
def generate_group(policy, tokenizer, prompt_ids, stop_ids, batch_size=GROUP_SIZE):
    # Crop each return sequence at its own EOS before computing token log probabilities.
    n = prompt_ids.shape[1]
    def close_thinking(input_ids, scores):
        if THINK_BUDGET and input_ids.shape[1] == n + THINK_BUDGET:
            pending = ~(input_ids[:, n:] == THINK_END).any(-1)
            scores[pending] = -float('inf')
            scores[pending, THINK_END] = 0
        return scores
    full, answers = [], []
    made = 0
    while made < GROUP_SIZE:
        len_target = GROUP_SIZE - made
        width = min(batch_size, len_target)
        trace=[] if diag.active.get() is not None else None
        try:
            if os.getenv('GRPO_CUDA_GRAPH', '1') == '1' and prompt_ids.is_cuda:
                batch = fast_sample(policy, prompt_ids, width, MAX_NEW_TOKENS, stop_ids, trace=trace)
            else:
                # repetition_penalty 1: the model's generation_config must not reshape the distribution the loss
                # scores (fast_sample, the usual path, never applies it).
                batch = policy.generate(input_ids=prompt_ids, num_return_sequences=width, logits_processor=[close_thinking],
                    max_new_tokens=MAX_NEW_TOKENS, eos_token_id=stop_ids,
                    do_sample=True, **TRAIN_SAMPLING, repetition_penalty=1.0,
                    pad_token_id=tokenizer.pad_token_id, use_cache=True)
        except torch.cuda.OutOfMemoryError:
            if width == 1:
                raise
            batch_size = width // 2
            batch = None
        if batch is None:
            torch.cuda.empty_cache()
            print(f'[Rollout] retry with batch={batch_size}')
            continue
        made += width
        responses = batch[:, n:].tolist()
        for i, tokens in enumerate(responses):
            end = next((j + 1 for j, t in enumerate(tokens) if t in stop_ids), None)
            diag.generated(tokens,end,THINK_END,THINK_BUDGET)
            answer = '' if end is None else decode_summary(tokenizer, tokens[:end])
            answer = archive.candidate(tokenizer,prompt_ids,made-width+i,tokens,end,answer)
            if not answer:  # cut off, empty or thinking markup: kept in the group with reward 0
                answer = unfinished(tokenizer, tokens, end, answer)
            full.append(batch[i:i+1, :n+(len(tokens) if end is None else end)].contiguous())
            diag.attach_sampling(full[-1],trace,i,tokens,end,THINK_BUDGET,THINK_END)
            answers.append(answer)
    complete = sum(not isinstance(a, Unfinished) for a in answers)
    if complete < GROUP_SIZE:
        print(f'[Rollout] complete answers {complete}/{GROUP_SIZE}')
    return full, answers


def unfinished(tokenizer, tokens, end, logged):
    """An output without a summary to judge, kept in its group with reward 0 (hallucination_reward.Unfinished).
    logged: what archive.candidate returned for it, which carries the archive's ids."""
    if end is None:
        reason, text = 'truncated', tokenizer.decode(tokens, skip_special_tokens=True)
    else:
        text = tokenizer.decode(tokens[:end], skip_special_tokens=True)
        reason = 'markup' if '<think>' in text or '</think>' in text else 'empty'
    out = Unfinished(text.strip())
    out.reason = reason
    for key in ('archive_id', 'archive_batch'):
        if hasattr(logged, key):
            setattr(out, key, getattr(logged, key))
    return out

def build_prompt_ids(tokenizer, transcript: str, max_prompt_tokens: int) -> torch.Tensor:
    messages = [
        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": keyfacts.student_request(transcript)},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=ENABLE_THINKING
    )
    ids = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt")["input_ids"]
    diag.prompt_length(ids.shape[1])
    if ids.shape[1] > max_prompt_tokens:
        head = max_prompt_tokens - 512
        ids = torch.cat([ids[:, :head], ids[:, -512:]], dim=1)
    return ids


def generate_meetings(policy, tokenizer, prompts, stop_ids, on_ready=None, offset=0):
    solo = [i for i, x in enumerate(prompts) if x.shape[1] > SOLO_PROMPT_TOKENS]
    if solo and len(prompts) > 1:
        # Padded meetings need an attention mask that grows with length squared.
        rest = [i for i in range(len(prompts)) if i not in solo]
        done = {}
        for part in ([rest] if rest else []) + [[i] for i in solo]:
            ready = None if on_ready is None else lambda j, texts, part=part: on_ready(offset+part[j], texts)
            done.update(zip(part, generate_meetings(policy, tokenizer, [prompts[i] for i in part], stop_ids, ready)))
        return [done[i] for i in range(len(prompts))]
    # Keep all candidates for one meeting adjacent. Strip padding before scoring.
    if len(prompts)==1 or os.getenv('GRPO_CUDA_GRAPH','1')!='1' or not prompts[0].is_cuda:
        groups = []
        for index, prompt in enumerate(prompts, offset):
            group = generate_group(policy, tokenizer, prompt, stop_ids)
            groups.append(group)
            if on_ready is not None:
                on_ready(index, group[1])
        return groups
    n=max(x.shape[1] for x in prompts)
    padded=len(prompts)*GROUP_SIZE*n
    if padded<=ROLLOUT_TOKEN_BUDGET:
        try:
            rows=torch.cat([F.pad(x,(n-x.shape[1],0),value=tokenizer.pad_token_id) for x in prompts])
            ids=rows.repeat_interleave(GROUP_SIZE,dim=0)
            mask=None
            if any(x.size(1)!=n for x in prompts):
                lengths=torch.tensor([x.shape[1] for x in prompts],device=ids.device)
                mask=(torch.arange(n,device=ids.device)[None,:]>=n-lengths[:,None]).long().repeat_interleave(GROUP_SIZE,dim=0)
            trace=[] if diag.active.get() is not None else None
            answers=fast_sample(policy,ids,ids.size(0),MAX_NEW_TOKENS,stop_ids,prompt_mask=mask,trace=trace)
            output=[([],[]) for _ in prompts]
            for i,tokens in enumerate(answers[:,n:].tolist()):
                end=next((j+1 for j,tok in enumerate(tokens) if tok in stop_ids),None)
                diag.generated(tokens,end,THINK_END,THINK_BUDGET)
                text='' if end is None else decode_summary(tokenizer,tokens[:end])
                text=archive.candidate(tokenizer,prompts[i//GROUP_SIZE],i%GROUP_SIZE,tokens,end,text)
                if not text:  # cut off, empty or thinking markup: kept in the group with reward 0
                    text=unfinished(tokenizer,tokens,end,text)
                g=i//GROUP_SIZE
                stop=n+(len(tokens) if end is None else end)
                output[g][0].append(answers[i:i+1,n-prompts[g].shape[1]:stop].contiguous())
                diag.attach_sampling(output[g][0][-1],trace,i,tokens,end,THINK_BUDGET,THINK_END)
                output[g][1].append(text)
        except torch.cuda.OutOfMemoryError:
            print('[Rollout] shrinking prompt batch after OOM',flush=True)
            torch.cuda.empty_cache()
        else:
            # Only release completed sub-batches. An OOM retry must never score twice.
            if on_ready is not None:
                for index, (_, texts) in enumerate(output, offset):
                    on_ready(index, texts)
            return output
    split=len(prompts)//2
    return (generate_meetings(policy,tokenizer,prompts[:split],stop_ids,on_ready,offset) +
            generate_meetings(policy,tokenizer,prompts[split:],stop_ids,on_ready,offset+split))


def validation_microbatch(policy,tok,prompts,stops,device):
    try:
        return validation_batch(policy,tok,prompts,stops,device)
    except torch.cuda.OutOfMemoryError:
        if len(prompts)==1:raise
    torch.cuda.empty_cache()
    mid=len(prompts)//2
    print(f'[Validation] OOM: splitting {len(prompts)} into {mid}+{len(prompts)-mid}',flush=True)
    return (validation_microbatch(policy,tok,prompts[:mid],stops,device)+
            validation_microbatch(policy,tok,prompts[mid:],stops,device))



def scaled_advantages(rewards, mean_r, std_r):
    """The GRPO advantages of one meeting's candidates, for the log and the tables: what a method learns from, it computes itself. At or above
    ADV_STD_FLOOR the result is what it always was; below it the meeting counts in proportion to its spread (a spread of 0.01 gives a fifth)."""
    return (rewards - mean_r) / (torch.clamp(std_r, min=ADV_STD_FLOOR) + 1e-4)


def unscored_meetings(judged, batches):
    """Summaries worth asking again: their meeting has fewer than 2 scores from the judge and would be skipped, or
    would only compare its unfinished outputs (all 0)."""
    out, cursor = [], 0
    for seq, _ in batches:
        if len(seq) < 2: continue
        mine = range(cursor, cursor+len(seq))
        cursor += len(seq)
        if sum(judged[i].parse_ok and not getattr(judged[i], 'unfinished', None) for i in mine) < 2:
            out += [i for i in mine if not judged[i].parse_ok and not getattr(judged[i], 'permanent', False)]
    return out


def writer_numbers(samples, attempt):
    """What v2r1 logged about the policy with every update, about the policy that has written the batch. Returns train/kl, its KL to the reference
    model (every meeting counts the same, then every summary, then every token), and the largest of a single token. The rest goes into attempt.
    samples: all that it has written, not only what the method has chosen to learn from: the worst summaries alone would show it further away."""
    observed, largest, meetings = diag.PolicyMetrics(), 0.0, []
    for group in by_question(samples):
        means = []
        for s in group:
            away = s.ref_logp - s.old_logp
            kl = torch.exp(away) - away - 1
            means.append(kl.mean())
            largest = max(largest, kl.max().item())
            if attempt:
                observed.add(s.extra['ids'], attempt, s.old_logp, s.ref_logp, torch.ones_like(kl), kl, torch.zeros(()) if s.adv is None else s.adv.float().mean(), 0.2)
        meetings.append(torch.stack(means).mean())
    mean = torch.stack(meetings).mean().item()
    if attempt:
        observed.finish(attempt, mean)
    return mean, largest


def foreign_answer(tokenizer, prompt_ids, reference):
    """A human reference summary as the policy would have written it: the token ids with the prompt, ended like an answer. And its score."""
    text, score = reference
    if score is None:
        return None, None
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(prompt_ids)
    return torch.cat((prompt_ids, ids, prompt_ids.new_full((1, 1), tokenizer.eos_token_id)), 1), score


def save_rollout_record(fp, record: dict) -> None:
    """One meeting of a batch with its summaries and judgements, on the disk before anything else happens."""
    archive.emit('records',record=record)
    fp.write(json.dumps(record, ensure_ascii=False) + "\n")
    fp.flush()
    os.fsync(fp.fileno())


def find_latest_checkpoint(save_dir: str) -> tuple[str | None, dict]:
    """The newest complete step_* folder and what is in its trainer_state.pt."""
    root = Path(save_dir)
    if not root.exists():
        return None, {}

    step_dirs = []
    for p in root.iterdir():
        if p.is_dir():
            m = re.fullmatch(r"step_(\d+)", p.name)
            if (m and (p / "config.json").is_file() and (p / "trainer_state.pt").is_file()
                and any(p.glob("*.safetensors"))):
                step_dirs.append((int(m.group(1)), p))

    if not step_dirs:
        return None, {}

    step_dirs.sort(key=lambda x: x[0])
    latest_step, latest_dir = step_dirs[-1]
    state_path = latest_dir / "trainer_state.pt"
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    if state.get('global_step') != latest_step or 'optimizer' not in state:
        raise RuntimeError(f'Invalid checkpoint state: {latest_dir}')
    return str(latest_dir), state


def load_saved_wandb_id(save_dir: str, state: dict) -> str | None:
    env_id = os.environ.get("MIXED_WANDB_RUN_ID", "").strip()
    if env_id:
        return env_id
    if state.get("wandb_run_id"):
        return str(state["wandb_run_id"])
    id_file = Path(save_dir) / WANDB_ID_FILE
    if id_file.exists():
        val = id_file.read_text(encoding="utf-8").strip()
        if val:
            return val
    return None


def older_run(save_dir, rollouts, resume_ckpt, resume_state):
    """What lies under this run's name that this run did not write, or ''. The name baseline-mixed-v2 was used
    before, by a run on the old split: its checkpoint (here or fetched from B2), its W&B curve or its rollout
    file must never be continued. A start of this code leaves the reward rule first: in the checkpoint folder
    before the W&B id and the rollouts exist, and in every checkpoint. What has no rule is not this run's."""
    if resume_ckpt:
        return '' if 'reward_rule' in resume_state else f'the checkpoint {resume_ckpt}, which records no reward rule'
    root = Path(save_dir)
    if (root / keyfacts.RULE_FILE).is_file():  # this run got through a start already
        return ''
    for path in (root / WANDB_ID_FILE, Path(rollouts)):
        if path.is_file() and path.stat().st_size:
            return str(path)
    return ''


def persist_wandb_id(save_dir: str, run_id: str) -> None:
    id_file = Path(save_dir) / WANDB_ID_FILE
    with open(id_file, "w", encoding="utf-8") as f:
        f.write(run_id.strip() + "\n")
        f.flush()
        os.fsync(f.fileno())


def _cpu_tree(obj, memo):
    # state_dict tensors may still point at live optimizer buffers.
    if isinstance(obj, torch.Tensor):
        if id(obj) not in memo:
            memo[id(obj)] = obj.detach().to('cpu', copy=True)
        return memo[id(obj)]
    if isinstance(obj, dict):
        return {k: _cpu_tree(v, memo) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_cpu_tree(v, memo) for v in obj)
    return copy.deepcopy(obj)


def _snapshot(policy, tokenizer, optimizer):
    # Preserve tied weights without creating a second copy on the GPU.
    memo = {}
    for p in policy.parameters():
        memo[id(p)] = torch.nn.Parameter(p.detach().to('cpu', copy=True), requires_grad=False)
    for buf in policy.buffers():
        if id(buf) not in memo:
            memo[id(buf)] = buf.detach().to('cpu', copy=True)
    model = copy.deepcopy(policy, memo)
    state = _cpu_tree(optimizer.state_dict(), {})
    return model, copy.deepcopy(tokenizer), state


def _write_checkpoint(root, snapshot, meta, store=None, more=None):
    # more: what a run keeps in trainer_state.pt besides the optimizer, on the CPU already
    started = perf_counter()
    policy, tokenizer, opt = snapshot
    dest = root / f"step_{meta['global_step']}"
    if dest.exists():
        raise FileExistsError(f'Checkpoint already exists: {dest}')
    # Stage on the same filesystem. Recovery scans only step_<number>.
    tmp = Path(tempfile.mkdtemp(prefix=f'.{dest.name}.partial-', dir=root))
    try:
        policy.save_pretrained(str(tmp))
        tokenizer.save_pretrained(str(tmp))
        torch.save(dict(meta, optimizer=opt, **(more or {})), tmp / 'trainer_state.pt')
        if store:
            (tmp/'b2-staged.json').write_text(json.dumps({'step':meta['global_step'], 'validation_skipped':not meta['validate']}))
        for f in tmp.rglob('*'):
            if f.is_file():
                with f.open('rb') as fp:
                    os.fsync(fp.fileno())
        os.rename(tmp, dest)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    info = dict(meta, latest_ckpt=str(dest), updated_at=datetime.now(timezone.utc).isoformat())
    with tempfile.NamedTemporaryFile('w', dir=root, prefix='.latest-', delete=False) as fp:
        json.dump(info, fp, ensure_ascii=False, indent=2)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(fp.name, root / 'latest_state.json')
    print(f'[Checkpoint] committed {dest} in {perf_counter()-started:.2f}s', flush=True)
    return str(dest)


JUDGE_FORMAT = 'luna_flex_claim_label_v2'


def make_judge(max_concurrency):
    return LunaFlexScorer(max_concurrency=max_concurrency)


def step_zero_path(root, run_id):
    # The split is immutable for this run. Do not reuse another run's progress.
    if not re.fullmatch(r'[A-Za-z0-9_-]+', run_id):
        raise ValueError('Invalid validation run ID')
    return Path(root) / f'.validation-{JUDGE_FORMAT}-{run_id}-0.json'


def step_zero_done(root, run_id):
    from mixed_validation import event_dir, TOTAL
    sent = event_dir(root, run_id) / f'{0:012d}-{TOTAL:03d}.sent'
    return sent.exists() or sent.with_suffix('.json').exists()


VALIDATION_TRIES = 4  # on an RTX PRO 6000 it ended with "illegal memory access" twice in 20 steps (2026-12-29), and the next try went well both times


def run_validation_process(model_dir, progress, validation, env):
    """The validation runs in a process of its own. One that dies (out of memory next to the training, a fault of
    the GPU driver) is started again after a minute, VALIDATION_TRIES times in all: it goes on from its scores file, so
    only what is missing is paid again. The last failure is raised, which ends the training."""
    import subprocess, sys
    command = [sys.executable, '-u', str(Path(__file__).resolve()), '--b2-validate', str(model_dir), str(progress)]
    data = json.dumps(validation, ensure_ascii=False).encode()
    for left in reversed(range(VALIDATION_TRIES)):
        try:
            return subprocess.run(command, input=data, env=env, check=True)
        except subprocess.CalledProcessError as exc:
            if not left or STOPPING.is_set():  # when it is stopping, the training is ending anyway
                raise
            print(f'[Validation] the validation process ended with code {exc.returncode}, another try in 60s ({left} left)', flush=True)
            if STOPPING.wait(60):
                raise


def score_step_zero(root, run_id, validation):
    """Evaluate the original weights, never the mutable policy or a resume checkpoint."""
    progress = step_zero_path(root, run_id)
    if step_zero_done(root, run_id):
        print('[Validation] step=0 already recorded', flush=True)
        return
    if len(validation) != VALIDATION_COUNT:
        raise ValueError('Step 0 requires the complete validation split')
    env = {k:v for k,v in os.environ.items()
           if not k.startswith(('WANDB_', 'B2_', 'AWS_', 'BACKBLAZE_'))}
    env.update(USE_WANDB='0', HF_HUB_OFFLINE='1', USE_HUB_KERNELS='NO',
               MIXED_VALIDATION_RUN_ID=run_id)
    print('[Validation] step=0 queued, source=base model', flush=True)
    run_validation_process(STUDENT_MODEL_PATH, progress, validation, env)
    if not step_zero_done(root, run_id):
        raise RuntimeError('Step 0 exited without a complete validation event')


def validate_in_child():
    import sys, fcntl
    progress = Path(sys.argv[3])
    # Serialize validation model loads. CPU snapshots and B2 uploads can proceed.
    with (progress.parent / '.validation-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_id = os.environ.get('MIXED_VALIDATION_RUN_ID')
        if run_id and progress == step_zero_path(progress.parent, run_id):
            if step_zero_done(progress.parent, run_id):
                return
            if Path(sys.argv[2]).resolve() != Path(STUDENT_MODEL_PATH).resolve():
                raise ValueError('Step 0 must use the original student weights')
        _validate_locked()


def _validate_locked():
    import sys
    model_dir,progress=sys.argv[2:4]
    # Validation shares the A100 with training. Limit only this subprocess's allocator.
    if VALIDATION_BATCH_SIZE > 8:
        torch.cuda.set_per_process_memory_fraction(0.25, device=0)
        print(f'[Validation] GPU batch={VALIDATION_BATCH_SIZE}, allocator cap=25%',flush=True)
    validation=json.load(sys.stdin)
    wanted=os.environ.get('MIXED_REWARD_RULE')
    if wanted is not None and keyfacts.rule(validation)!=wanted:  # other key facts or another weight than the trainer's
        raise RuntimeError(f'Validation would score by {keyfacts.rule(validation)}, the training uses {wanted}')
    tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False)
    if tok.pad_token_id is None:tok.pad_token_id=tok.eos_token_id
    policy=AutoModelForCausalLM.from_pretrained(model_dir,dtype=torch.bfloat16,attn_implementation='sdpa',
        use_kernels=False,local_files_only=True,trust_remote_code=False).cuda().eval()
    policy.config.use_cache=False
    eos=policy.generation_config.eos_token_id
    stops=sorted({x for x in [*(eos if isinstance(eos,(list,tuple)) else [eos]),tok.eos_token_id] if x is not None})
    scorer = make_judge(VALIDATION_JUDGE_CONCURRENCY)
    print(f"[Validation] judge_format={JUDGE_FORMAT}", flush=True)
    reward=validation_reward(policy,tok,validation,stops,scorer,'cuda',Path(progress))
    if Path(progress).stem.endswith('-0'):
        try:both=coverage.validation_parts(json.loads(Path(progress).with_suffix('.parts').read_text()),VALIDATION_COUNT)
        except Exception:both={}  # only decides what this line of the log shows
        print(f'[Validation] step=0 validation/reward={reward:.6f}'+
              (f" precision={both['precision_mean']:.4f} recall={both['recall_mean']:.4f}" if 'recall_mean' in both else ''),flush=True)


def score_and_archive(store,path,step,validation,uploaded=False):
    path=Path(path);progress=path.parent/f'.validation-{JUDGE_FORMAT}-{step}.json'
    env={k:v for k,v in os.environ.items() if not k.startswith(('WANDB_', 'B2_', 'AWS_', 'BACKBLAZE_'))}
    env.update(USE_WANDB='0',HF_HUB_OFFLINE='1',USE_HUB_KERNELS='NO')
    # Use the committed snapshot in a separate CUDA process, independent of training updates.
    with ThreadPoolExecutor(max_workers=1) as uploads:
        def upload_timed():
            begin=perf_counter()
            until_online(store.upload_step,path)
            return perf_counter()-begin
        checkpoint_start=perf_counter()
        job=None if uploaded else uploads.submit(upload_timed)
        run_validation_process(path,progress,validation,env)
        validation_s=perf_counter()-checkpoint_start
        upload_s=job.result() if job else None
        upload_wait=perf_counter()-checkpoint_start-validation_s if job else 0.0
    scores=json.loads(progress.read_text())
    if set(scores)!=set(map(str,range(VALIDATION_COUNT))):raise RuntimeError('Incomplete validation')
    reward=sum(scores.values())/VALIDATION_COUNT
    parts_file=progress.with_suffix('.parts')
    try:parts=json.loads(parts_file.read_text())
    except (OSError,ValueError):parts=None
    safe_record(path.parent,os.getenv('MIXED_VALIDATION_RUN_ID'),step,scores,parts=parts)
    until_online(store.rank,step,reward)
    archive.emit('checkpoints',checkpoint_step=step,validation_reward=reward,uploaded=True)
    checkpoint_event(path.parent,os.getenv('MIXED_VALIDATION_RUN_ID'),step,'archive',
        dict(validation_process_s=validation_s,upload_wait_s=max(0,upload_wait),
             archive_wall_s=perf_counter()-checkpoint_start,**({'upload_s':upload_s} if job else {})))
    both=coverage.validation_parts(parts,VALIDATION_COUNT)
    print(f'[Validation] step={step} validation/reward={reward:.6f}'+
          (f" precision={both['precision_mean']:.4f} recall={both['recall_mean']:.4f}" if 'recall_mean' in both else ''),flush=True)
    until_online(store.release,path.parent,step)
    progress.unlink(missing_ok=True)
    parts_file.unlink(missing_ok=True)
    progress.with_suffix('.details').unlink(missing_ok=True)
    return (step,reward)


def save_and_score(root,snapshot,meta,store,validation,more=None):
    path=_write_checkpoint(root,snapshot,meta,store,more)
    if store:
        step = meta['global_step']
        if meta['validate']:
            return score_and_archive(store,path,step,validation)
        begin = perf_counter()
        until_online(store.upload_step,path)
        checkpoint_event(Path(path).parent,os.getenv('MIXED_VALIDATION_RUN_ID'),step,'archive',dict(upload_s=perf_counter()-begin))
        until_online(store.prune)
        archive.emit('checkpoints',checkpoint_step=step,validation_reward=None,uploaded=True)
        until_online(store.release,Path(path).parent,step)
        print(f'[Checkpoint] step={step} archived without validation',flush=True)
        return step, None
    return path


class CheckpointWriter:
    def __init__(self, save_dir, store=None, validation=None, companion=None):
        self.companion = companion
        self.validation = validation
        self.store = store
        self.root = Path(save_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.pool = ThreadPoolExecutor(max_workers=2,thread_name_prefix='checkpoint')
        self.baseline = None
        self.pending = None

    def wait(self):
        if self.pending is not None:
            job, self.pending = self.pending, None
            value = job.result()
            return value

    def poll(self):
        if self.baseline is not None and self.baseline.done():
            job, self.baseline = self.baseline, None
            try:
                job.result()
            except Exception as exc:
                print('[Validation] step=0 interrupted, retry on resume:',type(exc).__name__,flush=True)
        if self.pending is not None and self.pending.done():
            self.wait()

    def busy(self):
        self.poll()
        return self.pending is not None

    def submit(self, policy, tokenizer, optimizer, epoch, sample_idx, global_step, wandb_run_id, last_saved):
        blocked=perf_counter()
        self.wait()  # bound memory to a single snapshot
        started = perf_counter()
        meta = dict(epoch=epoch, sample_idx=sample_idx, global_step=global_step, wandb_run_id=wandb_run_id,
                    validate=global_step//VALIDATE_EVERY_STEPS > last_saved//VALIDATE_EVERY_STEPS,
                    reward_rule=os.environ.get('MIXED_REWARD_RULE') or keyfacts.rule(), algo_rule=ALGO_RULE)
        snap = _snapshot(policy, tokenizer, optimizer)
        more = {'companion': _cpu_tree(self.companion.state(), {})} if self.companion else None
        if self.store: torch.cuda.empty_cache()  # release unused blocks to the validation worker
        self.pending = self.pool.submit(save_and_score, self.root, snap, meta, self.store, self.validation, more)
        checkpoint_event(self.root,wandb_run_id,global_step,'snapshot',
            dict(snapshot_s=perf_counter()-started,previous_wait_s=started-blocked))
        print(f'[Checkpoint] step {global_step} CPU snapshot {perf_counter()-started:.2f}s, writing in background', flush=True)

    def close(self):
        try:
            self.wait()
        finally:
            self.pool.shutdown(wait=True)
            if self.baseline is not None:
                self.baseline.result()


@torch.no_grad()
def validation_batch(policy, tok, prompts, stops, device):
    # Greedy decoding uses the same direct-answer prompt as training.
    width=max(x.shape[-1] for x in prompts)
    ids=torch.cat([F.pad(x,(width-x.shape[-1],0),value=tok.pad_token_id) for x in prompts]).to(device)
    lengths=torch.tensor([x.shape[-1] for x in prompts],device=device)
    mask=(torch.arange(width,device=device)[None,:] >= (width-lengths)[:,None]).long()
    def close_thinking(input_ids,scores):
        if THINK_BUDGET and input_ids.size(1)==width+THINK_BUDGET:
            pending=(input_ids[:,width:]!=THINK_END).all(-1)
            scores[pending]=-float('inf');scores[pending,THINK_END]=0
        return scores
    if all(x.shape[-1]==width for x in prompts) and ids.is_cuda and os.getenv('GRPO_CUDA_GRAPH','1')=='1':
        seq=fast_sample(policy,ids,len(prompts),VALIDATION_MAX_NEW_TOKENS,stops,test=True)
    else:
        seq=policy.generate(input_ids=ids,attention_mask=mask,do_sample=False,num_beams=1,
            max_new_tokens=VALIDATION_MAX_NEW_TOKENS,use_cache=True,pad_token_id=tok.pad_token_id,
            eos_token_id=stops,logits_processor=[close_thinking])
    def answer(row,prompt):
        end=next((j+1 for j,v in enumerate(row) if v in stops),None)
        text='' if end is None else decode_summary(tok,row[:end])
        obs=diag.output_counts(row,end,THINK_END,THINK_BUDGET)
        # The length the budget counts, of every output: also of one that was cut off, which still scores 0.
        obs['length']=keyfacts.summary_length(text or tok.decode(row if end is None else row[:end],skip_special_tokens=True))
        return archive.candidate(tok,prompt,0,row,end,text),obs
    return [answer(row,prompt) for row,prompt in zip(seq[:,width:].tolist(),prompts,strict=True)]


def validation_reward(policy,tok,validation,stops,scorer,device,progress):
    if len(validation)!=VALIDATION_COUNT:raise ValueError(f'Expected all {VALIDATION_COUNT} held-out examples')
    archive.validation(progress)
    was_training=policy.training;policy.eval()
    try:scores=json.loads(progress.read_text()) if progress.exists() else {}
    except ValueError:scores={}  # cut short by a machine that died: these meetings are scored again
    if not isinstance(scores,dict):scores={}
    # [precision, recall, copied] of every scored summary, 'blank' or 'unscored' for the others. Written before
    # the scores, so after a stop every score still has its parts.
    parts_file=progress.with_suffix('.parts');parts={};unscored=set()
    try:parts={k:v for k,v in json.loads(parts_file.read_text()).items() if k in scores}
    except (OSError,ValueError):pass
    run_id = os.getenv('MIXED_VALIDATION_RUN_ID')
    import mixed_luna_metrics as luna_metrics
    luna_rows=[]
    details={};claims={};failed=0;calls=0;gen_seconds=0.;session_start=perf_counter()
    step=int(progress.stem.split('-')[-1])
    info=coverage.load_info(len(validation));fixed=set(coverage.fixed_meetings(info));shown={};samples={}
    # What the charts and the table of examples need beyond the scores: lengths, claim counts, the table row.
    # On the disk like the parts, or a validation that a shut-down cut in two reports them for neither half.
    kept_file=progress.with_suffix('.details')
    try:
        for k,(d,c,row) in json.loads(kept_file.read_text()).items():
            if k in scores:
                details[int(k)]=d
                if c is not None:claims[int(k)]=c
                if row is not None:samples[int(k)]=row
    except (OSError,ValueError,TypeError,AttributeError):pass  # missing, cut short or of another shape: only the detail charts go without
    def save(tmp,path,data):
        # On the disk before the rename: a machine that dies leaves the old file or the new one, not an empty one.
        text=json.dumps(data,allow_nan=False)
        with open(tmp,'w') as f:
            f.write(text);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    def record_validation():
        if run_id:
            safe_record(progress.parent,run_id,step,scores,
                        (details,claims,failed,calls,gen_seconds,perf_counter()-session_start), luna_rows,
                        [samples[i] for i in sorted(samples)], parts=dict(parts) if len(parts)==len(scores) else None)
    def keep_sample(i,result=None):
        try:
            if i in shown:samples[i]=coverage.sample_row(step,i,info[i],shown[i],scores[str(i)],result,details[i],
                keyfacts.missed(validation[i],getattr(result,'coverage',None)))
        except Exception as exc:
            print('[Validation sample]',type(exc).__name__,flush=True)
    record_validation()
    retry={}
    refused={}
    tries=Counter()
    submitted_details = {}
    def finish(batch):
        nonlocal failed,calls
        if not batch:return
        pairs,job,blank=batch
        for i in (*pairs, *blank):
            if i in submitted_details:
                details[i] = submitted_details.pop(i)
        for i in blank:
            scores[str(i)]=0.0
            parts[str(i)]='unscored' if i in unscored else 'blank'
            keep_sample(i)
        if job:
            results=job.result()
            calls+=len(results)
            luna_rows.extend(luna_metrics.collect(results))
            if len(results)!=len(pairs):raise RuntimeError('Validation batch size mismatch')
            for i,r in zip(pairs,results):
                if not r.parse_ok:
                    failed+=1
                    # Keep all successes. Retry only the missing ratings, never rank a partial set.
                    retry[i]=pairs[i]
                    refused[i]=getattr(r,'permanent',False)
                    continue
                scores[str(i)]=float(r.reward)
                parts[str(i)]=[getattr(r,'precision',None),getattr(r,'recall',None),getattr(r,'copied',None),
                               getattr(r,'quality',None),getattr(r,'length_factor',None)]
                claims[i]=diag.claim_counts(r)
                keep_sample(i,r)
        save(parts_file.with_suffix('.parts-tmp'),parts_file,parts)
        try:
            save(kept_file.with_suffix('.details-tmp'),kept_file,
                 {str(i):[details[i],claims.get(i),samples.get(i)] for i in details if str(i) in scores})
        except Exception as exc:  # only the detail charts of a validation that is cut in two depend on this file
            print('[Validation details]',type(exc).__name__,flush=True)
        save(progress.with_suffix('.tmp'),progress,scores);archive.emit('scores',scores=scores);archive.flush()
        record_validation()
        print(f'[Validation] step={progress.stem.split("-")[-1]} {len(scores)}/{len(validation)}',flush=True)
    try:
        from concurrent.futures import wait, FIRST_COMPLETED
        # GPU generation stays microbatched. Only CPU strings are queued for scoring.
        # Each score_batch has a separate semaphore, so also bound the sum of
        # outstanding examples across batches. Only this thread commits progress.
        limit = scorer.max_concurrency
        pending = {}
        def drain(block):
            if not pending:
                return
            done, _ = wait(pending, timeout=None if block else 0, return_when=FIRST_COMPLETED)
            for job in done:
                pairs, blank = pending.pop(job)
                finish((pairs, job, blank))
        def submit(pairs, blank):
            if not pairs:
                finish(({}, None, blank))
                return
            drain(False)
            while sum(len(batch) for batch, _ in pending.values()) + len(pairs) > limit:
                drain(True)
            job = judges.submit(asyncio.run, scorer.score_batch(list(pairs.values())))
            pending[job] = pairs, blank
        items=[(i,build_prompt_ids(tok,x,MAX_PROMPT_TOKENS)) for i,x in enumerate(validation) if str(i) not in scores]
        items.sort(key=lambda a:a[1].size(-1))
        with ThreadPoolExecutor(max_workers=min(limit, len(validation)), thread_name_prefix='val-judge') as judges:
            for offset in range(0,len(items),VALIDATION_BATCH_SIZE):
                rows=items[offset:offset+VALIDATION_BATCH_SIZE]
                val_start=perf_counter()
                archive.begin(int(progress.stem.split('-')[-1]),None,[i for i,_ in rows],validation,[x for _,x in rows],tok)
                answers=validation_microbatch(policy,tok,[x for _,x in rows],stops,device)
                gen_seconds+=perf_counter()-val_start
                if len(answers) != len(rows):
                    raise RuntimeError('Validation generation size mismatch')
                for (i,_),(text,obs) in zip(rows,answers):
                    submitted_details[i]=dict(obs,answer_chars=len(text),meeting_chars=len(validation[i]),
                                              recall=coverage.recall(info[i]['reference'],text),
                                              budget=keyfacts.length_budget(validation[i]))
                    if i in fixed:shown[i]=text
                for start in range(0, len(rows), limit):
                    part = rows[start:start+limit]
                    pairs = {i:(validation[i],a) for (i,_), (a,_) in zip(part,answers[start:start+limit]) if a}
                    submit(pairs, [i for i,_ in part if i not in pairs])
            while pending:
                drain(True)
            delay=5
            while retry:
                import time
                print(f'[Validation] retrying {len(retry)} missing ratings in {delay}s',flush=True)
                time.sleep(delay)
                unresolved=list(retry.items());retry.clear()
                for start in range(0,len(unresolved),limit):
                    submit(dict(unresolved[start:start+limit]), [])
                while pending:
                    drain(True)
                if retry and scorer.works():  # the judge is online, so these samples are the problem
                    tries.update(list(retry))
                    lost=[i for i in retry if tries[i]>=(3 if refused[i] else 5)]
                    if lost and not any(scores.values()):
                        raise RuntimeError('Every validation summary was rejected. Check the judge settings.')
                    for i in lost:
                        del retry[i]
                        print(f'[Validation] sample {i} cannot be scored, recorded as 0',flush=True)
                    unscored.update(lost)
                    if lost:submit({}, lost)
                delay=min(120,delay*2) if len(retry)==len(unresolved) else 5
        if set(scores)!=set(map(str,range(len(validation)))):raise RuntimeError('Incomplete validation')
        return sum(scores.values())/len(validation)
    finally:
        policy.train(was_training)


def main():
    global ALGO_RULE
    if any(os.getenv(k, '').strip() == '133ebf95' for k in ('MIXED_WANDB_RUN_ID','WANDB_RUN_ID')):
        raise SystemExit('Retired run ID cannot be used with the new split')
    one_card()
    os.environ['TEACHER_MODEL'] = TEACHER_MODEL
    luna_key()
    from mixed_b2 import connect
    from rl_store import LocalStore
    validation_groups={}
    meetings_info={}
    # A start is not lost to a few minutes without B2: it waits, as a checkpoint upload does.
    store = LocalStore(SAVE_DIR, STORAGE / 'archive') if os.getenv('MIXED_LOCAL_ONLY')=='1' else until_online(connect)
    if not isinstance(store, LocalStore):  # a key that may only read would end the run at its first checkpoint, after the judge has been paid
        try:
            until_online(store.put, f'starts/{RUN_TAG}/{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}', b'start')
        except Exception as exc:
            raise SystemExit(f'Nothing can be written to B2 with this key: it needs "Read and Write" ({exc})') from None
    root=Path(SAVE_DIR);root.mkdir(parents=True,exist_ok=True)
    if store:
        import fcntl
        for key in ('B2_KEY_ID','B2_APPLICATION_KEY'):os.environ.pop(key,None)
        lock=(root/'.b2-writer.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        transcripts,validation=load_split(until_online(store.dataset,SPLIT_DIR),validation_groups,meetings_info)
        latest=until_online(store.restore,root)
    else:
        transcripts,validation=load_split(validation_groups=validation_groups,meetings_info=meetings_info)
    print(f'[Data] train={len(transcripts)} validation={len(validation)} (held out)')
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda:0")
    Path(SAVE_DIR).mkdir(parents=True, exist_ok=True)
    Path(ROLLOUT_LOG_PATH).parent.mkdir(parents=True, exist_ok=True)

    # 1. the last checkpoint and the W&B run it belongs to
    resume_ckpt, resume_state = find_latest_checkpoint(SAVE_DIR)
    left = older_run(SAVE_DIR, ROLLOUT_LOG_PATH, resume_ckpt, resume_state)
    if left:
        raise SystemExit(f'{RUN_TAG} cannot continue {left}: an earlier run of the same name left it there. '
                         'Nothing was started. Move it away (its copy in B2 too), then start again.')
    saved_wb_id = load_saved_wandb_id(SAVE_DIR, resume_state)
    global_step = int(resume_state.get("global_step", 0))
    noted = root/'latest_state.json'  # written with every checkpoint, never removed
    if noted.is_file() and (known := json.loads(noted.read_text(encoding='utf-8'))['global_step']) > global_step:
        raise RuntimeError(f'This run has been at step {known}, but its last checkpoint on this disk is step {global_step}. '
                           'If they are in B2, start with the B2 settings.')
    if store and global_step != (latest or 0):  # never start again from the base model by accident
        raise RuntimeError(f'B2 holds step {latest}, but the local checkpoint gives step {global_step}')
    if global_step > MAX_STEPS:  # an extended run that was started with the plain command is not finished
        raise SystemExit(f'{RUN_TAG} is at step {global_step} already, further than RL_MAX_STEPS={MAX_STEPS}. Start it with the RL_MAX_STEPS it was '
                         'extended to.')
    resume_epoch = int(resume_state.get("epoch", 0))
    resume_sample_idx = int(resume_state.get("sample_idx", -1))
    if os.getenv('GRPO_REWARD_COVERAGE', '').strip():
        raise SystemExit('GRPO_REWARD_COVERAGE is no longer used. The reward is set by GRPO_REWARD_RECALL.')
    examiner, about = reward_model()
    ALGO_RULE = json.dumps({**json.loads(ALGO_RULE), 'start': start_mark(), **({'reward_model': about} if about else {})},
                           sort_keys=True)  # else a restart could change the reference model or the reward model unnoticed
    algo_file = root/'algo_rule.json'
    started_with = resume_state.get('algo_rule') if resume_ckpt else algo_file.read_text(encoding='utf-8') if algo_file.is_file() else ALGO_RULE
    if started_with != ALGO_RULE:
        raise RuntimeError(f'This run was started with {started_with}, now it is {ALGO_RULE}. Use the same settings, or a new name (RL_RUN_SUFFIX).')
    saved_rule = resume_state.get('reward_rule', 'off') if resume_ckpt else None
    rule_file = Path(SAVE_DIR) / keyfacts.RULE_FILE
    if saved_rule is None and rule_file.is_file():
        # Stopped before its first checkpoint: the step-0 validation is already scored by the first start's reward.
        saved_rule = rule_file.read_text(encoding='utf-8').strip() or None
    if saved_rule is not None and (not os.getenv('GRPO_REWARD_RECALL', '').strip()
                                   or os.getenv('MIXED_REWARD_RECALL_DEFAULTED') == '1'):
        # A restart keeps the reward this run was started with. run_mixed.sh marks the value nobody chose.
        os.environ['GRPO_REWARD_RECALL'] = keyfacts.weight_of(saved_rule)
    everything = [*transcripts, *validation]
    if store and saved_rule and saved_rule.startswith('recall:') and keyfacts.weight() is not None:
        wanted = saved_rule.rsplit(':', 1)[1]  # the key facts this run was trained with
        if keyfacts.missing(everything) or keyfacts.fingerprint() != wanted:  # a new disk: they are in B2
            until_online(keyfacts.restore, store, wanted)
            keyfacts.lists(reload=True)
    reward_rule = keyfacts.rule(everything)
    if saved_rule is not None and saved_rule != reward_rule:  # a restart must not change the reward unnoticed
        if resume_ckpt:
            raise RuntimeError(f'This run was trained with the reward {saved_rule}, now it is {reward_rule}. '
                               'Use the same GRPO_REWARD_RECALL, key facts and code, or start a new run.')
        raise RuntimeError(f'This run was started with the reward {saved_rule} and has no checkpoint yet, now it is '
                           f'{reward_rule}. Use the same GRPO_REWARD_RECALL, key facts and code, or delete '
                           f'{SAVE_DIR} to start the run over.')
    if reward_rule != 'off':
        # Also checked here, not only when the lists are made: one validation meeting without a usable list
        # would leave validation/recall empty for the whole run.
        problem = keyfacts.usable({'train': transcripts, 'validation': validation})
        if problem:  # a run that has started keeps its lists: asking again is only for one that has not
            raise RuntimeError(problem + (' Run: bash run_mixed.sh --retry-keyfacts' if saved_rule is None else
                               ' These are the lists this run was started with: was MIXED_KEYFACTS_MAX_EMPTY changed?'))
    for file, text in ((rule_file, reward_rule + '\n'), (algo_file, ALGO_RULE)):  # only a start that got this far fixes the rules of the run
        if not file.is_file():
            save_text(file.with_suffix('.part'), file, text)
    os.environ['MIXED_REWARD_RULE'] = reward_rule  # the validation process checks that it scores the same way
    os.environ['GRPO_REWARD_RECALL'] = 'off' if keyfacts.weight() is None else f'{keyfacts.weight():g}'
    print(f'[Reward] {reward_rule}' + ('' if reward_rule == 'off' else
          f' | train {keyfacts.summary_of(transcripts)} | validation {keyfacts.summary_of(validation)}'), flush=True)
    if examiner:
        print(f'[Reward] the training summaries are scored by the reward model {examiner}, not by the judge: {about}', flush=True)

    # 2. W&B: a new curve, or the one of the checkpoint
    wb_active = USE_WANDB and (wandb is not None)
    wb_run_id = saved_wb_id
    if wb_active:
        if WANDB_API_KEY:
            wandb.login(key=WANDB_API_KEY, relogin=True)
        run = wandb.init(
            project=WANDB_PROJECT,
            name=WANDB_RUN_NAME,
            id=saved_wb_id,
            resume="allow",
            config={
                "student_model": STUDENT_MODEL_PATH,
                "metrics_version":5, "training_examples":len(transcripts), "validation_examples":len(validation),
                "reward_rule": reward_rule,
                "training_scores_from": f'reward model {examiner}' if examiner else 'judge',
                "reward_copy_guard_from": keyfacts.COPY_FREE if reward_rule != 'off' else None,
                "reward_length_budget": dict(coefficient=keyfacts.BUDGET_COEFFICIENT, floor=keyfacts.BUDGET_FLOOR,
                                             counted="letters and digits", shape="sqrt(meeting characters)",
                                             above_budget="x budget/length", unfinished_outputs="reward 0, kept"),
                "skip_update_below": dict(usable_summaries_share=MIN_USABLE_SHARE,
                                          comparable_meetings_share=MIN_COMPARABLE_SHARE),
                "student_request": keyfacts.STUDENT_REQUEST,
                "key_facts_version": keyfacts.VERSION if reward_rule != 'off' else None,
                "key_facts_train": keyfacts.summary_of(transcripts) if reward_rule != 'off' else None,
                "key_facts_validation": keyfacts.summary_of(validation) if reward_rule != 'off' else None,
                "key_facts_prompt": keyfacts.EXTRACT_PROMPT if reward_rule != 'off' else None,
                "coverage_prompt": keyfacts.COVERAGE_PROMPT if reward_rule != 'off' else None,
                "teacher_model": TEACHER_MODEL,
            "judge_service_tier": "flex",
            "judge_reasoning": LunaFlexScorer.REASONING_EFFORT,
            "judge_timeout_seconds": float(os.getenv('GRPO_LUNA_TIMEOUT', '900')),
            "judge_cache": "explicit_transcript_30m",
            "judge_transcript": "full",
            "judge_max_output_tokens": None,
            "judge_prewarm": prewarm.enabled(),
            "judge_prewarm_timeout_s": prewarm.timeout_s() if prewarm.enabled() else None,
                "training_judge_format": JUDGE_FORMAT,
                "dataset_split": SPLIT,
                "run_tag": RUN_TAG,
                "dataset_manifest_sha256": MANIFEST_SHA,
                "validation_judge_format": JUDGE_FORMAT,
                "judge_enable_thinking": False,
                "rollout_log_path": ROLLOUT_LOG_PATH,
                "max_prompt_tokens": MAX_PROMPT_TOKENS,
                "max_new_tokens": MAX_NEW_TOKENS,
                "validation_max_new_tokens": VALIDATION_MAX_NEW_TOKENS,
                "enable_thinking": ENABLE_THINKING,
                "thinking_budget": THINK_BUDGET,
                "group_size": GROUP_SIZE,
            "train_sampling": TRAIN_SAMPLING,
                "prompts_per_batch": PROMPTS_PER_BATCH,
                "generation_batch": PROMPTS_PER_BATCH*GROUP_SIZE,
                "train_microbatch": TRAIN_MICROBATCH,
                "train_token_budget": TRAIN_TOKEN_BUDGET,
                "rollout_token_budget": ROLLOUT_TOKEN_BUDGET,
                "save_every_steps": SAVE_EVERY_STEPS,
                "validate_every_steps": VALIDATE_EVERY_STEPS,
                "validation_batch": VALIDATION_BATCH_SIZE,
                "judge_concurrency": JUDGE_CONCURRENCY,
                "validation_judge_concurrency": VALIDATION_JUDGE_CONCURRENCY,
                "judge_gpu_memory_fraction": float(os.environ["GRPO_JUDGE_GPU_MEMORY"]) if os.getenv("GRPO_JUDGE_GPU_MEMORY") else None,
                "lr": LR,
                "algorithm": ALGO, "algorithm_rule": ALGO_RULE,
                "kl_beta": METHOD.kl,
                "adv_std_floor": METHOD.std_floor,
                "max_steps": MAX_STEPS,
                "num_epochs": NUM_EPOCHS,
                "seed": SEED,
                "optimizer": "AdamW8bit with FP32 master weights",
                "training_mode": "all weights, FP32 master, BF16 forward",
                **{"reward_"+k: v for k, v in coverage.reward_settings().items()},
                "judge_prompt": LunaFlexScorer.prompt,
                "student_prompt": SUMMARY_SYSTEM_PROMPT,
                "code_sha256": code_versions(),
            },
        )
        wb_run_id = run.id
        persist_wandb_id(SAVE_DIR, wb_run_id)
        print(f"[W&B] Active run_id={wb_run_id} (resumed={saved_wb_id is not None})")
    elif USE_WANDB:
        print("[Warn] wandb is not installed: only the terminal and the rollout file are written.")

    # Validation and test records never enter the training loop.
    print(f"Loaded {len(transcripts)} meetings. Rollouts will persist to: {ROLLOUT_LOG_PATH}")

    # 3. the models: the policy from the last checkpoint, the reference model always from the base model
    archive.start(wb_run_id,store,dict(dataset_split=SPLIT,manifest_sha256=MANIFEST_SHA,wandb=dict(run.config) if wb_active else {},
        model=STUDENT_MODEL_PATH,judge_format=JUDGE_FORMAT,group_size=GROUP_SIZE,
        sampling=TRAIN_SAMPLING,max_new_tokens=MAX_NEW_TOKENS,validation_max_new_tokens=VALIDATION_MAX_NEW_TOKENS,
        enable_thinking=ENABLE_THINKING,think_budget=THINK_BUDGET,
        prompts_per_batch=PROMPTS_PER_BATCH,validation_batch=VALIDATION_BATCH_SIZE,
        rollout_token_budget=ROLLOUT_TOKEN_BUDGET,save_every=SAVE_EVERY_STEPS,
        validation_every=VALIDATE_EVERY_STEPS,resume_step=global_step,seed=SEED))
    policy_load_path = resume_ckpt or STUDENT_MODEL_PATH
    if resume_ckpt:
        print(
            f"[Resume] going on from {resume_ckpt} "
            f"(epoch={resume_epoch}, sample_idx={resume_sample_idx}, global_step={global_step})"
        )
    else:
        print("Loading tokenizer & Student (BF16 full-param) from base model...")

    tokenizer = AutoTokenizer.from_pretrained(policy_load_path, trust_remote_code=False)
    if THINK_BUDGET and tokenizer.encode('</think>',add_special_tokens=False) != [THINK_END]:
        raise ValueError('Unexpected thinking delimiter for this tokenizer')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    policy = AutoModelForCausalLM.from_pretrained(
        policy_load_path,
        use_kernels=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=False,
    ).to(device)
    policy.gradient_checkpointing_enable()
    policy.config.use_cache = False
    model_eos = policy.generation_config.eos_token_id
    stop_ids = list(model_eos) if isinstance(model_eos, (tuple, list)) else [model_eos]
    stop_ids = sorted({i for i in (*stop_ids, tokenizer.eos_token_id) if i is not None})
    print(f'[Speed] prompts={PROMPTS_PER_BATCH} generation={PROMPTS_PER_BATCH*GROUP_SIZE} train_microbatch={TRAIN_MICROBATCH} algorithm={ALGO_RULE}')

    print("Loading frozen Reference model (always from base model)...")
    ref_model = AutoModelForCausalLM.from_pretrained(
        STUDENT_MODEL_PATH,
        use_kernels=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=False,
    ).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    def make_optimizer(model, lr):
        made = MasterAdamW8bit(model.parameters(), lr=lr, weight_decay=0.01)
        made.build_master()
        return made
    optimizer = make_optimizer(policy, LR)
    if resume_ckpt and "optimizer" in resume_state:
        optimizer.load_state_dict(resume_state.pop("optimizer"))
        for g in optimizer.param_groups:
            g['lr'] = LR  # loading restores the learning rate saved in the checkpoint
        print("[Resume] optimizer restored")
    companion = None
    if ALGO in COMPANIONS:
        print(f'Loading the second model for {ALGO}: {COMPANIONS[ALGO].__name__}, from the base model...')
        second = AutoModelForCausalLM.from_pretrained(STUDENT_MODEL_PATH, use_kernels=False, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                      trust_remote_code=False).to(device)
        second.gradient_checkpointing_enable()
        second.eval()
        companion = COMPANIONS[ALGO](second, make_optimizer, **COMPANION_SETTINGS)
        if resume_ckpt:
            companion.load(resume_state.pop('companion'))

    own_judge = None
    if examiner:
        print(f'Loading the reward model from {examiner}...')
        own_judge = rl_extra.OwnJudge(examiner, AutoModelForCausalLM.from_pretrained(
            examiner, use_kernels=False, dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=False).to(device).eval().requires_grad_(False),
            tokenizer, TRAIN_MICROBATCH, TRAIN_TOKEN_BUDGET)

    scorer = make_judge(JUDGE_CONCURRENCY)
    if reward_rule != 'off' and not scorer.works():  # one small request of each kind, before the GPU is put to work
        print(f"[Judge] no answer at the start: the first {'validation' if own_judge else 'batch'} will wait for it", flush=True)
    human = {}  # LUFFY: meeting -> (its human reference summary, the judge's score of it)
    if ALGO == 'luffy':
        texts = [m['reference'] for m in meetings_info['train']]
        path = STORAGE/'reference_scores'/f"{SPLIT}-{reward_rule.replace(':', '-')}.jsonl"
        human = dict(enumerate(zip(texts, rl_extra.reference_scores(scorer, list(zip(transcripts, texts)), path))))

    writer = CheckpointWriter(SAVE_DIR, store, validation, companion)
    last_saved = global_step
    dropped_in_a_row = 0  # batches whose gradient was not finite
    telemetry = ValidationLogger(run,root,store if resume_ckpt and run.id==saved_wb_id else None,global_step) if wb_active else None
    if telemetry:
        os.environ['MIXED_VALIDATION_RUN_ID'] = run.id
        os.environ['MIXED_VALIDATION_COHORTS']=json.dumps(validation_groups)
        telemetry.meetings,telemetry.started = meetings_info['train'],STARTED
        info_file = telemetry.folder/'meetings.info'  # too long for an environment variable
        telemetry.folder.mkdir(parents=True,exist_ok=True)
        info_file.write_text(json.dumps(meetings_info['validation'],ensure_ascii=False),encoding='utf-8')
        os.environ['MIXED_VALIDATION_INFO'] = str(info_file)
    else:
        os.environ.pop('MIXED_VALIDATION_RUN_ID',None)
        os.environ.pop('MIXED_VALIDATION_INFO',None)

    def show(attempt, *rest):
        if own_judge:  # it names no claims, and none is not the same as 0
            attempt.extra['quality/claims_per_answer'] = None
        telemetry.log_attempt(attempt, *rest)

    rollout_fp = open(ROLLOUT_LOG_PATH, "a", encoding="utf-8")
    try:
        # Schedule before the first update. On resume only fill missing baseline scores.
        if telemetry and not step_zero_done(root, run.id):
            writer.baseline = writer.pool.submit(score_step_zero, root, run.id, validation)
        if store and resume_ckpt:
            if not until_online(store.finalized,global_step):
                writer.pending=writer.pool.submit(score_and_archive,store,resume_ckpt,global_step,validation,True)
            else:until_online(store.release,root,global_step)
        for epoch in range(resume_epoch, NUM_EPOCHS):
            # The order depends on the epoch alone, so a restart leaves out exactly what has been trained on.
            epoch_indices = list(range(len(transcripts)))
            random.Random(SEED + epoch).shuffle(epoch_indices)

            start_index = resume_sample_idx+1 if epoch==resume_epoch else 0
            for start in range(start_index,len(epoch_indices),PROMPTS_PER_BATCH):
                if global_step >= MAX_STEPS: break
                writer.poll()
                group_start=perf_counter()
                torch.cuda.reset_peak_memory_stats()
                indices=epoch_indices[start:start+PROMPTS_PER_BATCH]
                attempt=diag.Attempt(epoch*len(transcripts)+start+len(indices),[],GROUP_SIZE,MAX_PROMPT_TOKENS,group_start,torch.cuda) if telemetry else None
                if attempt: attempt.indices = indices
                diag.active.set(attempt)
                prompts=[build_prompt_ids(tokenizer,transcripts[i],MAX_PROMPT_TOKENS).to(device) for i in indices]
                policy.eval()
                torch.manual_seed(SEED+epoch*len(transcripts)+start)  # depends on the place in the data alone: a restart draws the same again
                gen_start=perf_counter()
                if attempt:
                    attempt.lengths=[p.size(1) for p in prompts]
                    attempt.stage['prepare_s']=gen_start-group_start
                archive.begin(global_step+1,epoch,indices,transcripts,prompts,tokenizer)
                # The worker overlaps prefix preparation with GPU generation. Each meeting
                # is released independently, even when generation splits on budget or OOM.
                meetings = [transcripts[i] for i in indices]
                with own_judge.batch(meetings, prompts) if own_judge else prewarm.TrainingJudge(scorer, meetings, enabled=prewarm.enabled()) as judge:
                    batches = generate_meetings(policy, tokenizer, prompts, stop_ids, judge.release)
                    archive.flush()
                    gen_s = perf_counter() - gen_start
                    pairs = [(t, text) for t, (seq, texts) in zip(meetings, batches) if len(seq) >= 2 for text in texts]
                    ref_start = perf_counter()
                    def reading(model, **more):  # per meeting what a model says about every summary
                        return [rl_update.frozen_scores(model, seq, x.size(1), TRAIN_MICROBATCH, TRAIN_TOKEN_BUDGET, **more) if len(seq) >= 2 else []
                                for x, (seq, _) in zip(prompts, batches)]
                    # All that needs no scores is read while the judge is busy: first the policy itself, which has not changed since it wrote them.
                    olds = reading(policy, entropy='entropy' in METHOD.needs)
                    refs = reading(ref_model)
                    seconds = reading(companion.model, read=companion.read) if companion else [()]*len(batches)
                    # Exclude queued GPU work from the exposed wait, as in the replay.
                    torch.cuda.synchronize(device)
                    wait_start = perf_counter()
                    judged = judge.result()
                    judge_wait_s = perf_counter() - wait_start
                    judge_wall_s = judge.wall_s
                    if attempt:
                        attempt.prewarms = judge.warms
                        attempt.stage.update(reference_wall_s=wait_start-ref_start,
                                             judge_wait_s=judge_wait_s, judge_wall_s=judge_wall_s)
                delay = 30
                sent = [r for r in judged if not getattr(r, 'unfinished', None)]  # the ones the judge was asked about
                if sent and all(getattr(r, 'permanent', False) for r in sent):
                    raise RuntimeError('Every summary in this batch was rejected. Check the judge settings.')
                tries = Counter()
                while lost := unscored_meetings(judged, batches):  # the judge is offline: do not skip these meetings
                    print(f'[Luna] {len(lost)} summaries without a score, asking again in {delay}s', flush=True)
                    STOPPING.wait(delay)
                    delay = min(600, delay*2)
                    for i, r in zip(lost, asyncio.run(scorer.score_batch([pairs[i] for i in lost]))):
                        luna_metrics.carry(judged[i], r)  # the requests of the failed attempt stay in the step's numbers
                        judged[i] = r
                    stuck = unscored_meetings(judged, batches)
                    # The judge answered something: an unfinished output's 0 is no answer of the judge.
                    if stuck and any(r.parse_ok and not getattr(r, 'unfinished', None) for r in judged) and scorer.works():
                        tries.update(stuck)
                        for i in stuck:
                            if tries[i] >= 3:  # the judge works, but never for this summary: do not wait forever
                                judged[i].permanent = True
                                print(f'[Luna] summary {i} of this batch cannot be scored, skipped', flush=True)
                if not pairs:
                    if attempt: show(attempt,batches,[],[],gen_s,global_step)
                    continue
                if len(judged)!=len(pairs):raise RuntimeError('Judge returned the wrong batch size')
                cursor=0
                groups=[]
                metrics=[]
                all_responses=[]
                sample_info=[]
                records=[]  # written once it is known whether this batch gives an update
                for offset,(data_idx,prompt_ids,(seq,texts),old,ref,second) in enumerate(zip(indices,prompts,batches,olds,refs,seconds)):
                    sample_idx=start+offset
                    if len(seq)<2:continue
                    scores=judged[cursor:cursor+len(seq)]
                    cursor+=len(seq)
                    valid=[i for i,r in enumerate(scores) if r.parse_ok]
                    if len(valid)<2:continue
                    rollout_full_ids=[seq[i] for i in valid]
                    rollout_texts=[texts[i] for i in valid]
                    results=[scores[i] for i in valid]
                    prompt_len=prompt_ids.size(1)
                    transcript=transcripts[data_idx]
                    rewards = torch.tensor(
                        [r.reward for r in results], dtype=torch.float32, device=device
                    )
                    mean_r = rewards.mean()
                    std_r = rewards.std(unbiased=False)
                    read = [r for r in results if not getattr(r, 'unfinished', None)]  # the summaries the judge read
                    avg_faith = sum(r.faithfulness_rate for r in read) / len(read) if read else 0.0
                    resp_token_lens = [int(f.shape[1] - prompt_len) for f in rollout_full_ids]

                    is_skipped = std_r.item() < 1e-5
                    if is_skipped:
                        adv_list = [0.0] * len(results)
                    else:
                        advantages = scaled_advantages(rewards, mean_r, std_r)
                        adv_list = [float(a.item()) for a in advantages]

                    # Kept in any case, trained on or not: the summaries with the judge's full answers.
                    record = {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "run_name": WANDB_RUN_NAME,
                        "wandb_run_id": wb_run_id,
                        "epoch": epoch,
                        "sample_idx": sample_idx,
                        "data_idx": data_idx,
                        "global_step": global_step if is_skipped else global_step + 1,
                        "skipped": is_skipped,
                        "prompt_tokens": int(prompt_len),
                        "transcript": transcript,
                        "mean_reward": float(mean_r.item()),
                        "std_reward": float(std_r.item()),
                        "avg_faithfulness": float(avg_faith),
                        "rollouts": [
                            {
                                "rollout_idx": idx, "candidate_id": getattr(text,"archive_id",None),
                                "summary": text,
                                "response_tokens": tok_len,
                                "reward": float(res.reward),
                                "advantage": adv_val,
                                "judgement": asdict(res),
                            }
                            for idx, (text, tok_len, res, adv_val) in enumerate(
                                zip(rollout_texts, resp_token_lens, results, adv_list)
                            )
                        ],
                    }
                    if attempt:
                        values=[r.reward for r in results]
                        attempt.ranges.append(max(values)-min(values))
                        if is_skipped:attempt.counts['flat']+=1
                        else:
                            attempt.adv.extend(adv_list)
                            if std_r.item()<ADV_STD_FLOOR:attempt.counts['floored']+=1
                    records.append(record)
                    if not is_skipped:
                        group=rl_update.summaries(offset,prompt_len,rollout_full_ids,[r.reward for r in results],
                                                  [old[i] for i in valid],[ref[i] for i in valid])
                        if companion:
                            for s,i in zip(group,valid): companion.fill(s,second[i])
                        if human: group=rl_extra.with_reference(group,*foreign_answer(tokenizer,prompt_ids,human[data_idx]))
                        groups.append(group)
                        metrics.append((mean_r,std_r,avg_faith))
                        all_responses.extend(zip(rollout_texts,results,resp_token_lens))
                        sample_info.extend((data_idx,adv) for adv in adv_list)
                usable=len(all_responses)  # the summaries an update would learn from
                if attempt: attempt.counts['usable'],attempt.counts['comparable']=usable,len(groups)
                if not groups:
                    for record in records: save_rollout_record(rollout_fp, record)  # every one of them flat
                    if attempt:
                        attempt.counts['thin']=1  # no comparable meeting at all: below the 4 needed too
                        show(attempt,batches,judged,groups,gen_s,global_step)
                    print('[Train] no group with varying valid rewards in this batch')
                    continue
                need_usable=math.ceil(MIN_USABLE_SHARE*len(indices)*GROUP_SIZE)  # 32 of 64; 12 of an epoch's last 24
                need_comparable=math.ceil(MIN_COMPARABLE_SHARE*len(indices))  # 4 of 8 meetings; 2 of 3
                enough=usable>=need_usable and len(groups)>=need_comparable
                samples=METHOD.prepare([s for group in groups for s in group]) if enough else []
                if not samples:
                    # Too little to compare: an update from a few summaries is mostly the judge's noise. Or the method itself finds nothing to
                    # learn: DAPO, when no meeting's scores differ by more than that noise.
                    for record in records:  # kept like every other batch, marked as not trained on
                        record.update(skipped=True, thin_batch=True, global_step=global_step)
                        save_rollout_record(rollout_fp, record)
                    if attempt:
                        attempt.counts['thin'],attempt.counts['thin_groups']=1,len(groups)
                        show(attempt,batches,judged,[],gen_s,global_step)
                    print(f'[Train] {usable} usable summaries in {len(groups)} meetings with differing scores '
                          f'(at least {need_usable} and {need_comparable} needed)' + (f', {ALGO} finds nothing to learn in them' if enough else '')
                          + ': no update from this batch', flush=True)
                    continue
                for record in records: save_rollout_record(rollout_fp, record)
                sample_idx=start+len(indices)-1
                n_rollouts=len(all_responses)
                rollout_texts,results,resp_token_lens=zip(*all_responses)
                mean_r=torch.stack([m[0] for m in metrics]).mean()
                std_r=torch.stack([m[1] for m in metrics]).mean()
                avg_faith=sum(m[2] for m in metrics)/len(metrics)
                update_start=perf_counter()
                own=[s for s in samples if not s.extra.get('foreign')]
                total_kl_val,max_token_kl=writer_numbers([s for group in groups for s in group if not s.extra.get('foreign')],attempt)
                warming=companion is not None and global_step<companion.warmup
                if warming:  # only the critic learns
                    done=dict(passes=0,steps=0,summaries=0,loss=0.0,grad_norm=0.0)
                else:
                    done=rl_update.update(policy,optimizer,METHOD,samples,TRAIN_MICROBATCH,TRAIN_TOKEN_BUDGET,TARGET_KL)
                total_loss_val,grad_norm=done['loss'],done.get('grad_norm',float('nan'))
                if attempt: attempt.effective_limit=done.get('limit',TRAIN_MICROBATCH)
                if done['passes']==0 and done.get('not_finite'):
                    # Not a single step: one NaN would reach every weight, the next checkpoint and every restart from it.
                    dropped_in_a_row += 1
                    if attempt:
                        attempt.counts['dropped'] = len(groups)  # these meetings had their scores: not "too few scores"
                        # The numbers of an update that was not made: in no chart, but kept in the archive, where they show what was not finite.
                        attempt.extra = {'dropped/' + name: value for name, value in {**attempt.extra, **diag.prefixed('algo', done)}.items()}
                        show(attempt,batches,judged,[],gen_s,global_step)
                    print(f'[Train] the gradient of this batch is not finite (loss {total_loss_val}, kl {total_kl_val}), no update from it',
                          flush=True)
                    if dropped_in_a_row >= 3:
                        raise RuntimeError('the gradient was not finite in 3 batches in a row')
                    continue
                dropped_in_a_row = 0
                if companion:  # as long as the policy rests, the critic gets its passes too
                    done.update(companion.learn(samples,METHOD.passes*(1+warming),TRAIN_MICROBATCH,TRAIN_TOKEN_BUDGET,METHOD.parts))
                if human: done['references'] = len(samples)-len(own)
                global_step += 1  # one batch, however many passes the method makes over it: runs of all methods can be compared step by step
                last_epoch,last_sample=epoch,sample_idx

                torch.cuda.synchronize()
                group_s = perf_counter() - group_start
                if attempt: attempt.stage.update(update_wall_s=perf_counter()-update_start)
                peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
                avg_resp_tokens = sum(resp_token_lens) / n_rollouts
                both = diag.part_means(results)
                sized = diag.length_stats(judged)  # every output of the batch, the cut-off ones too
                print(
                    f"[Epoch {epoch} | Step {global_step}] "
                    f"reward={mean_r.item():.3f} (std={std_r.item():.3f}) | "
                    + (f"precision={both['precision_mean']:.3f} recall={both['recall_mean']:.3f} | " if 'recall_mean' in both else '') +
                    ('' if own_judge else f"faith={avg_faith:.3f} | ") +
                    f"kl={total_kl_val:.4f} | "
                    f"loss={total_loss_val:.4f} | grad_norm={grad_norm:.2f} | "
                    f"gen={gen_s:.2f}s batch={group_s:.2f}s accepted={n_rollouts}/{len(indices)*GROUP_SIZE} groups={len(groups)} peak={peak_gib:.2f}GiB"
                    + (f" | length/budget={sized['to_budget_mean']:.2f} over_budget={sized['over_budget_rate']:.2f}"
                       f" truncated={sized['truncated_rate']:.2f}" if sized else '')
                    + (f" | the critic learns alone, batch {global_step} of {companion.warmup}" if warming else f" | updates={done['steps']}")
                )

                if wb_active:
                    log_payload = {
                        "update/reward_mean": mean_r.item(),  # the groups that were trained on, as on the console
                        "update/reward_std": std_r.item(),
                        "update/faithfulness_rate": avg_faith,
                        "update/avg_resp_tokens": avg_resp_tokens,
                        "train/kl": total_kl_val,
                        "train/max_token_kl": max_token_kl,
                        "train/loss": total_loss_val,
                        "train/grad_norm": float(grad_norm),
                        "train/epoch": epoch,
                        "train/skipped": 0,
                        "speed/group_s": group_s / len(indices),
                        "speed/batch_s": group_s,
                    "speed/judge_wall_s": judge_wall_s,
                    "speed/judge_wait_s": judge_wait_s,
                    "speed/judge_requests": len(pairs),
                    "speed/judge_concurrency": JUDGE_CONCURRENCY,
                        "train/active_groups": len(groups),
                        "speed/generation_s": gen_s / len(indices),
                        "speed/generation_batch_s": gen_s,
                        "speed/accepted_tokens_per_s": sum(resp_token_lens) / group_s,
                        "speed/accepted_rollouts": n_rollouts,
                        "speed/trainer_peak_gib": peak_gib,
                    }
                    if global_step % VALIDATE_EVERY_STEPS == 0:
                        table = wandb.Table(
                            columns=["step", "meeting", "source", "reward", "precision", "recall", "advantage",
                                     "reference_recall", "answer_tokens", "summary", "missed_key_facts", "claims_json"]
                        )
                        for text, res, tokens, (data_idx, adv) in zip(rollout_texts, results, resp_token_lens, sample_info):
                            meeting = telemetry.meetings[data_idx]
                            table.add_data(
                                global_step, data_idx, meeting['source'], res.reward, res.precision, res.recall, adv,
                                coverage.recall(meeting['reference'], text), tokens, str(text),  # a plain str: W&B refuses two classes in a column
                                keyfacts.missed(transcripts[data_idx], res.coverage),
                                json.dumps(res.claims, ensure_ascii=False, separators=(',', ':')),
                            )
                        log_payload["samples/rollouts"] = table
                    log_payload.update({
                        'train/learning_rate':float(optimizer.param_groups[0]['lr']),
                        'train/grad_clipped':int(float(grad_norm)>1.0),
                        'train/grad_finite':int(diag.isfinite(float(grad_norm))),
                        'train/effective_microbatch_limit':attempt.effective_limit,
                        'train/epoch_progress_pct':100*(start+len(indices))/len(transcripts),
                        'train/update_batch_size':n_rollouts,
                        **diag.prefixed('algo',{k:v for k,v in done.items() if k not in ('loss','grad_norm','limit')})})
                    trained=[(group,) for group in by_question(own)]  # report() counts the summaries of a meeting as len(group[0])
                    attempt.counts['thin_groups']=len(groups)-len(trained)  # scored, but left out by the method: not "too few scores"
                    show(attempt,batches,judged,trained,gen_s,global_step,log_payload)

                archive.emit('steps',global_step=global_step,epoch=epoch,sample_idx=sample_idx)
                archive.flush()
                if global_step//SAVE_EVERY_STEPS > last_saved//SAVE_EVERY_STEPS:
                    # With the judge's scores the training waits for the judge anyway. A reward model goes on without it: then not too far without a checkpoint.
                    if writer.busy() and not (own_judge and global_step - last_saved >= 4 * SAVE_EVERY_STEPS):
                        print(f'[Checkpoint] step {global_step} not saved yet, the previous one is still uploading or being validated', flush=True)
                    else:
                        writer.submit(policy, tokenizer, optimizer, epoch, sample_idx, global_step, wb_run_id, last_saved)
                        last_saved = global_step
        if global_step < MAX_STEPS:
            print(f'[Train] only {global_step} of {MAX_STEPS} steps: the data have been gone through {NUM_EPOCHS} times, too many batches gave no update', flush=True)
        if store:
            if global_step>last_saved:
                writer.submit(policy,tokenizer,optimizer,last_epoch,last_sample,global_step,wb_run_id,last_saved)
            writer.wait()
            print('Run finished at step', global_step, '| the checkpoints are', f'only on this disk: {SAVE_DIR}' if isinstance(store, LocalStore) else 'in B2')
            return
        writer.wait()
        final_dir = os.path.join(SAVE_DIR, "final")
        policy.save_pretrained(final_dir)
        tokenizer.save_pretrained(final_dir)
        print(f"Training complete. Saved final model -> {final_dir}")
    except BaseException as exc:
        STOPPING.set()  # end the waits for B2. The next start uploads the local copy.
        # Closing the writer may wait for Step 0 validation. Report the failure immediately.
        print(f'[Train] stopped with {type(exc).__name__}, waiting for pending work',flush=True)
        raise
    finally:
        try:
            writer.close()
        finally:
            if telemetry:
                telemetry.close()
            rollout_fp.close()
        if wb_active:
            if Path(ROLLOUT_LOG_PATH).exists():
                artifact = wandb.Artifact(
                    name=f"{WANDB_RUN_NAME}-rollouts",
                    type="rollouts-and-judgements",
                )
                artifact.add_file(ROLLOUT_LOG_PATH)
                wandb.log_artifact(artifact)
            wandb.finish()


if __name__ == "__main__":
    import sys
    try:
        if sys.argv[1:2]==['--b2-validate']:
            validate_in_child()
        else:
            main()
    except BaseException as exc:
        archive.emit('logs',event='exit',error=type(exc).__name__)
        raise
    finally:
        archive.close()
