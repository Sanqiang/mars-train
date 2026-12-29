#!/usr/bin/env python3
"""A rehearsal of meeting/offline_data.py and meeting/train_offline.py on the processor, and of meeting/train_rl.py learning from the reward model that
was trained here (rlhf). The real programs run from their first to their last line, each in a process of its own, are killed in the middle and started
again, and the real validation process runs next to them. Only what this laptop does not have is replaced: the language model (a tiny one), its
tokenizer, bitsandbytes, W&B, the graphics card, and the judge behind the openai package.

  python tests/rehearse_offline.py                    everything, about two hours; the folder is thrown away at the end
  python tests/rehearse_offline.py --work FOLDER      keeps the folder with its logs, checkpoints and charts, and does not make a finished world again
  python tests/rehearse_offline.py --only NAMES       only these parts, separated by commas: data, step, step_NAME, dpo, ... reward_model, the variants of dpo by
                                                      name or all of them with variants, rlhf, better, stop, bf16, trap, after, faults, refuse. Those
                                                      after the variants need the runs of the methods they look at, but better needs none

The small world. A meeting decides 5 of 10 matters, mostly the first five. A good summary names exactly these; the empty phrases that people like to
write have no basis in any meeting. The model has learned from summaries that are full of them, and of matters that were not decided. The summaries of the
three earlier runs get better with every step, as the real ones did."""
import argparse, asyncio, contextlib, fcntl, hashlib, importlib.abc, importlib.machinery, io, json, math, os, random, re, shutil, signal, subprocess, sys
import tempfile, threading, time, types
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'meeting')]
import torch
import torch.nn as nn
from strict_table import Table

WORK = Path(os.environ.get('REHEARSAL', '/nonexistent'))
TRAIN = 200  # transcripts; 32 more for validation
FIRST = 'dpo ipo simpo orpo kto best_of_n reviser reward_model'.split()
# The constants belong to the length of an answer (see train_offline.py), and here one has 60 letters instead of 600 tokens.
SETTINGS = dict(dpo=dict(lr=3e-4, beta=0.25), ipo=dict(lr=3e-4, tau=1 / 24), simpo=dict(lr=1e-4), orpo=dict(lr=1e-3), kto=dict(lr=3e-4, beta=0.5),
                best_of_n=dict(lr=1e-3), reviser=dict(lr=1e-3), reward_model=dict(lr=1e-3))
# The variants of dpo. Here the order of two summaries is easy to tell, so what holds the model has to be stronger still: 20 to 25 times the constants of
# train_offline.LONG.
VARIED = dict(slic=dict(normed=True, beta=0.2), gpo=dict(beta=1 / 12), fdpo=dict(beta=0.4), cdpo=dict(beta=0.2, flipped=0.05), robust_dpo=dict(beta=0.2, flipped=0.01, stop=3.0),
              udpo=dict(beta=0.3, flipped=0.1), exo=dict(beta=0.2, flipped=0.05), discopop=dict(beta=0.25, tau=0.2), aot=dict(beta=0.5), beta_dpo=dict(beta=0.3), group_dpo=dict(beta=0.2, step=0.2, robust=0.5),
              irpo=dict(beta=0.2), dpop=dict(beta=0.12, lam=1.0), cpo=dict(beta=0.2), mpo=dict(beta=0.2), sppo=dict(beta=0.02), nca=dict(beta=0.2, heat=0.1), bco=dict(beta=0.2), apo=dict(beta=0.6),
              npo=dict(beta=0.5, keep=100.0), rdpo=dict(beta=0.2, alpha=0.01), lndpo=dict(beta=10.0), lddpo=dict(beta=0.2, full_ref=False), tdpo=dict(beta=0.12, alpha=0.1), wpo=dict(beta=0.2),
              odpo=dict(beta=0.25, scale=6.0), rpo=dict(beta=0.2, scale=24.0), modpo=dict(beta=0.3, scale=17.0), sdpo_softmax=dict(beta=0.2, gap=0.05), rrhf=dict(whole=False),
              pro=dict(scale=10.0, imitate=0.005), lipo=dict(beta=0.2, noise=0.05), spin=dict(beta=0.5, follow=1.0, every=15), rso=dict(beta=0.2), trdpo=dict(beta=0.5, follow=1.0, every=15))
SETTINGS |= {name: dict(lr=3e-4, **constants) for name, constants in VARIED.items()}
METHODS = [*FIRST, *VARIED]

# ---------------------------------------------------------------- the small world

MATTERS = ('预算', '招聘', '搬家', '培训', '合同', '官网', '仓库', '年会', '采购', '审计')
SPOKEN, FACTS = [m + '的事就这么定了' for m in MATTERS], [m + '方案已经通过' for m in MATTERS]  # what the meeting says, and what a summary writes
EMPTY = ['气氛始终十分热烈', '大家一致表示满意', '领导讲话鼓舞人心', '本次会议圆满成功', '后续工作值得期待', '全体同事深受启发', '讨论过程认真细致', '各方意见得到尊重',
         '与会人员信心十足', '未来发展前景广阔']


def meeting(rng):
    """(transcript, what it decides)"""
    decided = sorted(sorted(range(10), key=lambda k: rng.random() ** (1 / 9 if k < 5 else 1), reverse=True)[:5])  # the first five weigh 9 times as much
    lines = [SPOKEN[k] for k in decided] + ['嗯，好的'] * rng.randint(0, 2)
    rng.shuffle(lines)
    return '\n'.join(f'说话人{rng.randint(1, 4)}: {x}' for x in lines), [FACTS[k] for k in decided]


def written(rng, decided, skill, most=7):
    """A summary by somebody who names, with the probability `skill`, a matter that was decided and is still missing, and else an empty phrase or
    anything at all. In a fixed order, the empty phrases last."""
    out = set()
    for _ in range(rng.randint(5, most)):
        left = [x for x in decided if x not in out]
        out.add(rng.choice(left if left and rng.random() < skill else [x for x in (EMPTY if rng.random() < 0.7 else FACTS) if x not in out] or EMPTY))
    return ''.join(x + '。' for x in FACTS + EMPTY if x in out)


# ---------------------------------------------------------------- the judge: its rule, behind the interface of the openai package

class Response:
    def __init__(self, text):
        usage = dict(input_tokens=2000, output_tokens=100, input_tokens_details=types.SimpleNamespace(cached_tokens=1000, cache_write_tokens=0),
                     output_tokens_details=types.SimpleNamespace(reasoning_tokens=50))
        self.output_text, self.status, self.model, self.service_tier = text, 'completed', 'gpt-6-luna', 'flex'
        self.usage, self.error, self.incomplete_details = types.SimpleNamespace(**usage), None, None


def judge(payload):
    """A claim is supported if the meeting has decided the matter, a key fact is covered if the summary states it."""
    kind, (given, asked) = payload['text']['format']['name'], [x['text'] for x in payload['input'][1]['content']]
    if kind == 'key_fact_coverage':
        facts = [line.split('. ', 1)[1] for line in given.splitlines()[1:]]
        return json.dumps({'coverage': [{'id': n, 'label': 'covered' if f in asked else 'missing'} for n, f in enumerate(facts, 1)]})
    summary = asked.split('【待评测摘要】\n')[1].split('\n\n请严格')[0]
    claims, true = [x for x in summary.split('。') if x.strip()] or ['空话'], [f for f, said in zip(FACTS, SPOKEN) if said in given]
    return json.dumps({'claims': [{'claim': c, 'label': 'supported' if c in true else 'unsupported'} for c in claims]}, ensure_ascii=False)


class Client:
    def __init__(self, **_):
        self.responses, self.max_retries = self, 0

    async def create(self, **payload):
        if (WORK / 'judge away').exists():
            raise sys.modules['openai'].APIConnectionError
        with open(WORK / 'requests' / os.environ['REHEARSAL_RUN'], 'a') as f:
            f.write(payload['text']['format']['name'] + '\n')
        return Response(judge(payload))

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def close(self):
        pass


# ---------------------------------------------------------------- the language model and its tokenizer

class Tokenizer:
    """One token per character; only the parts of the prompt that never change are a token each, which makes everything twice as fast. The chat format is
    Qwen3.5's."""
    SPECIAL = ['<|endoftext|>', '<|im_start|>', '<|im_end|>']
    pad_token_id, eos_token_id = 0, 2

    def __init__(self, letters):
        self.letters, self.number = letters, {c: i for i, c in enumerate(letters)}
        self.pattern = re.compile('|'.join(re.escape(x) for x in letters if len(x) > 1) + '|.', re.S)

    @classmethod
    def from_pretrained(cls, folder, **_):
        return cls(json.loads((Path(folder) / 'tokenizer.json').read_text(encoding='utf-8')))

    def save_pretrained(self, folder):
        (Path(folder) / 'tokenizer.json').write_text(json.dumps(self.letters, ensure_ascii=False), encoding='utf-8')

    def encode(self, text, add_special_tokens=False):
        """A model that has been led astray writes parts of the prompt. Without its line break such a part is no word any more, and is left out."""
        return [self.number[x] for x in self.pattern.findall(text) if x in self.number]

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        return {'input_ids': torch.tensor([self.encode(text)])}

    def decode(self, ids, skip_special_tokens=False):
        return ''.join(self.letters[int(i)] for i in ids if not (skip_special_tokens and int(i) < 3))

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return ''.join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + '<|im_start|>assistant\n<think>\n\n</think>\n\n'


def alphabet():
    import distill_teacher as D
    import mixed_keyfacts as K
    fixed = [*[x for t in D.VERDICT.values() for x in t.split('\n\n')[1:]], *{t.split('{')[0] for t in D.VERDICT.values()}, K.STUDENT_SYSTEM_PROMPT, *re.split(r'\{\w+\}', K.STUDENT_REQUEST), 'system\n', 'user\n', 'assistant\n<think>\n\n</think>\n\n', '说话人']
    return Tokenizer.SPECIAL + fixed + sorted(set(''.join(SPOKEN + FACTS + EMPTY) + '嗯，好的。会说鑫: \n0123456789'))


class Model(nn.Module):
    """What the trainers use of a language model: .model(...).last_hidden_state, .lm_head, .generate(...), from_pretrained and save_pretrained. The words
    are read and written with the same weights, as in the real one."""

    def __init__(self, words, d=64, layers=2):
        super().__init__()
        from toy.world import Block
        self.shape = dict(words=words, d=d, layers=layers)
        self.words, self.places = nn.Embedding(words, d), nn.Embedding(512, d)
        self.blocks, self.norm, self.lm_head = nn.ModuleList(Block(d, 4) for _ in range(layers)), nn.LayerNorm(d), nn.Linear(d, words, bias=False)
        self.lm_head.weight = self.words.weight
        self.config, self.generation_config = types.SimpleNamespace(use_cache=True), types.SimpleNamespace(eos_token_id=[2, 0])

    @classmethod
    def from_pretrained(cls, folder, dtype=torch.float32, **_):
        model = cls(**json.loads((Path(folder) / 'config.json').read_text()))
        model.load_state_dict(torch.load(Path(folder) / 'model.safetensors', weights_only=True))
        return model.to(dtype if os.environ.get('REHEARSAL_BF16') else torch.float32)  # float32: a checkpoint holds the weights without rounding

    def save_pretrained(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / 'config.json').write_text(json.dumps(self.shape))
        torch.save(self.state_dict(), Path(folder) / 'model.safetensors')

    def gradient_checkpointing_enable(self):
        pass

    def model(self, input_ids, use_cache=False):
        fault = os.environ.get('REHEARSAL_FAULT') if torch.is_grad_enabled() else None
        if fault == 'memory' and len(input_ids) > 1:
            raise torch.cuda.OutOfMemoryError('rehearsal: only one answer fits')
        x = self.words(input_ids) + self.places(torch.arange(input_ids.size(1)))
        for block in self.blocks:
            x = block(x)
        if fault == 'nan' and (input_ids == Tokenizer.from_pretrained(os.environ['STUDENT_MODEL_PATH']).number['鑫']).any() or fault == 'always nan':
            x = x * float('nan')
        return types.SimpleNamespace(last_hidden_state=self.norm(x))

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens, eos_token_id, attention_mask=None, pad_token_id=0, do_sample=False, num_return_sequences=1, **_):
        """The likeliest words, as the validation asks for it, or drawn at random, several answers to one prompt, as the online trainer does."""
        input_ids = input_ids.repeat_interleave(num_return_sequences, 0)
        rows = [x[m.bool()] for x, m in zip(input_ids, torch.ones_like(input_ids) if attention_mask is None else attention_mask)]
        ends, width = torch.tensor([len(x) for x in rows]), max(map(len, rows))
        ids = torch.full((len(rows), width + max_new_tokens), pad_token_id)
        for i, x in enumerate(rows):
            ids[i, :len(x)] = x
        every, new, done = torch.arange(len(rows)), torch.full((len(rows), max_new_tokens), pad_token_id), torch.zeros(len(rows), dtype=torch.bool)
        for k in range(max_new_tokens):
            scores = self.lm_head(self.model(ids[:, :width + k]).last_hidden_state[every, ends + k - 1])
            token = torch.where(done, pad_token_id, torch.multinomial(scores.softmax(-1), 1)[:, 0] if do_sample else scores.argmax(-1))
            new[:, k] = ids[every, ends + k] = token
            done |= torch.isin(token, torch.tensor(eos_token_id))
            if done.all():
                break
        return torch.cat((input_ids, new[:, :k + 1]), 1)


class Adam(torch.optim.Optimizer):
    """bitsandbytes' interface, as far as train_rl.MasterAdamW8bit builds on it, with the usual formula and without the 8 bits."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    def step(self, closure=None):
        for g, group in enumerate(self.param_groups):
            for n, p in enumerate(group['params']):
                if p.grad is not None:
                    if not self.state[p]:
                        self.state[p] = dict(step=0, m=torch.zeros_like(p, dtype=torch.float32), v=torch.zeros_like(p, dtype=torch.float32))
                    self.update_step(group, p, g, n)

    @torch.no_grad()
    def update_step(self, group, p, gindex, pindex):
        s, (b1, b2), grad = self.state[p], group['betas'], p.grad.float()
        s['step'] += 1
        s['m'].lerp_(grad, 1 - b1)
        s['v'].lerp_(grad ** 2, 1 - b2)
        p.mul_(1 - group['lr'] * group['weight_decay'])
        p.sub_(group['lr'] * (s['m'] / (1 - b1 ** s['step'])) / ((s['v'] / (1 - b2 ** s['step'])).sqrt() + group['eps']))

    def load_state_dict(self, saved):
        every = [p for g in self.param_groups for p in g['params']]
        self.state.update({every[i]: s for i, s in saved['state'].items()})


# ---------------------------------------------------------------- W&B, the graphics card, and putting it all in place

class Run:
    """Writes the charts into a file, and marks a number for which no chart was defined: W&B would draw it against the wrong axis."""

    def __init__(self, project, name, id=None, resume=None, config=None):
        self.id, self.name, self.config, self.lock, self.defined = id or f'{name}-{os.getpid()}', name, config, threading.Lock(), set()
        self.write(dict(started=name, resumed=id is not None, config=config))

    def write(self, row):
        with self.lock, open(WORK / 'wandb' / f'{self.id}.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False, default=lambda t: dict(columns=t.columns, rows=len(t.data))) + '\n')

    def define_metric(self, name, **_):
        self.defined.add(name)

    def log(self, row, commit=True):
        unknown = [k for k in row if k not in self.defined and not k.startswith('samples/')]
        self.write(dict(row, **({'undefined': unknown} if unknown else {})))


class OnProcessor(torch.overrides.TorchFunctionMode):
    """Whatever is sent to the graphics card stays on the processor."""

    def __torch_function__(self, func, kinds, args=(), kwargs=None):
        here = lambda x: 'cpu' if isinstance(x, (str, torch.device)) and str(x).startswith('cuda') else x
        return func(*map(here, args), **{k: here(v) for k, v in (kwargs or {}).items()})


def changes():
    """What is different in the project's own modules: the size of the data, and the length of a summary. The folders move with RL_STORAGE."""
    def split(m):
        manifest = WORK / 'datasets' / m.SPLIT / 'manifest.json'
        m.MANIFEST_SHA, m.TRAIN_COUNT = manifest.exists() and hashlib.sha256(manifest.read_bytes()).hexdigest(), TRAIN
    return dict(mixed_split=split, offline_data=lambda m: setattr(m, 'HELD_OUT', 30),
                mixed_keyfacts=lambda m: m.__dict__.update(MAX_NEW_TOKENS=90, VALIDATION_MAX_NEW_TOKENS=90, BUDGET_FLOOR=48, BUDGET_COEFFICIENT=1))


class Changed(importlib.abc.MetaPathFinder):
    def __init__(self):
        self.changes = changes()

    def find_spec(self, name, path=None, target=None):
        if name in self.changes:
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            real = spec.loader.exec_module
            spec.loader.exec_module = lambda module: (real(module), self.changes[name](module))
            return spec


def install():
    """Called at the start of every process of the rehearsal, before the program itself (sitecustomize.py)."""
    def module(name, **content):
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__dict__.update(content)
    gone = {n: type(n, (Exception,), {}) for n in ('ClientError SSLError ConnectionClosedError ReadTimeoutError EndpointConnectionError '
                                                   'ResponseStreamingError ConnectTimeoutError IncompleteReadError').split()}
    offline = type('APIConnectionError', (Exception,), {})
    module('transformers', AutoModelForCausalLM=Model, AutoTokenizer=Tokenizer, StaticCache=None)
    module('transformers.generation')
    module('transformers.generation.logits_process', TopKLogitsWarper=None, TopPLogitsWarper=None, TemperatureLogitsWarper=None)
    module('bitsandbytes', optim=types.SimpleNamespace(AdamW8bit=Adam))
    module('wandb', init=Run, Table=Table, finish=lambda: None, Artifact=lambda **_: types.SimpleNamespace(add_file=lambda path: None),
           log_artifact=lambda a: None)
    module('openai', AsyncOpenAI=Client, DefaultAsyncHttpxClient=lambda **_: None, APIConnectionError=offline,
           APITimeoutError=type('APITimeoutError', (offline,), {}))
    module('botocore')
    module('botocore.exceptions', **gone)
    card, size = os.environ.get('REHEARSAL_CARD', 'NVIDIA A100-SXM4-80GB'), types.SimpleNamespace(total_memory=80 * 1024 ** 3)
    for name, answer in dict(device_count=1, get_device_name=card, get_device_properties=size, synchronize=None, empty_cache=None,
                             reset_peak_memory_stats=None, max_memory_allocated=0, set_per_process_memory_fraction=None, memory_stats={},
                             mem_get_info=(40 * 1024 ** 3, 80 * 1024 ** 3)).items():
        setattr(torch.cuda, name, lambda *_, answer=answer, **__: answer)
    nn.Module.cuda = lambda self, *_: self
    torch.Tensor.pin_memory = lambda self, *_: self.clone()  # a copy, as on the real machine
    torch.set_num_threads(2)
    OnProcessor().__enter__()
    sys.meta_path.insert(0, Changed())


# ---------------------------------------------------------------- what has to be there before the first start

def make_data():
    """200 transcripts, some of them parts of one meeting, 32 to validate, and their key facts."""
    import mixed_keyfacts as K
    rng, seen, files, decided = random.Random(7), set(), {}, {}
    folder = WORK / 'datasets' / K.SPLIT
    folder.mkdir(parents=True)
    for name, count in (('train', TRAIN), ('validation', 32)):
        rows = []
        while len(rows) < count:
            text, facts = meeting(rng)
            if name == 'train' and len(rows) == 5:
                text += '\n说话人9: 鑫'  # for the faults
            if text not in seen:
                seen.add(text)
                n = len(rows)
                rows.append(dict(transcript=text, meeting_id=f'{name}-{n // 3 if n < 90 else n}',
                                 source=('VCSum_segment', 'VCSum_full', 'AISHELL4', 'AliMeeting')[n % 4],
                                 **({'reference_summary': ''.join(x + '。' for x in facts)} if n % 10 else {})))  # a person wrote one for nearly every meeting
                K._append(K.store_path(), dict(id=K.meeting_id(text), facts=facts))
                decided[text] = facts
        blob = '\n'.join(json.dumps(r, ensure_ascii=False) for r in rows).encode()
        (folder / f'{name}.jsonl').write_bytes(blob)
        files[name] = dict(rows=count, sha256=hashlib.sha256(blob).hexdigest())
    (folder / 'manifest.json').write_text(json.dumps(dict(files=files)))
    return decided


def as_written(run, result):
    """A judgement in the format that this run had: v2 knew no length factor, v1 no recall either."""
    r = asdict(result)
    if run != 'v2r1':
        r['reward'] = r['quality'] if run == 'v2' else r['precision']
        unknown = ['length', 'budget', 'length_factor', 'quality', 'unfinished'] + (['precision', 'recall', 'coverage', 'copied'] if run == 'v1' else [])
        r = {k: v for k, v in r.items() if k not in unknown}
    return r


def make_rollouts(decided):
    """The three runs as the GRPO trainer wrote them down, judged by the project's own code. A few lines hold validation meetings, a few outputs of v2r1
    were cut off, and v2 writes longer and longer until it falls apart after step 180."""
    import hallucination_reward as R
    rng = random.Random(8)
    (WORK / 'rollouts').mkdir()
    for run, last in (('v1', 88), ('v2', 258), ('v2r1', 420)):
        records = []
        for n, (text, facts) in enumerate(decided.items()):
            for _ in range((2 if run == 'v2r1' else 1) if n < TRAIN else rng.random() < 0.1):
                step = rng.randint(1, last)
                some = [written(rng, facts, 0.2 + 0.7 * step / last, 7 + step // 15 if run == 'v2' else 7) for _ in range(8)]
                if run == 'v2' and step > 180:
                    some = [rng.choice('嗯会说') * rng.randint(60, 90) for _ in some]
                if run == 'v2r1' and rng.random() < 0.05:
                    some[0] = R.Unfinished('。'.join(rng.choices(FACTS + EMPTY, k=9)))
                records.append((step, text, some))
        records.sort(key=lambda r: r[:2])
        with contextlib.redirect_stdout(io.StringIO()):
            results = iter(asyncio.run(R.LunaFlexScorer().score_batch([(text, x) for _, text, some in records for x in some])))
        with open(WORK / 'rollouts' / f'baseline-mixed-{run}.jsonl', 'w', encoding='utf-8') as f:
            for step, text, some in records:
                rollouts = [dict(rollout_idx=i, summary=x, judgement=as_written(run, next(results))) for i, x in enumerate(some)]
                f.write(json.dumps(dict(run_name=run, global_step=step, transcript=text, rollouts=rollouts), ensure_ascii=False) + '\n')


def make_matters():
    """Other rollouts of v2r1, for a better reward model: ten steps with every transcript, and all mistakes are matters that were not decided there. In
    make_rollouts most of them are empty phrases, and a reward model that counts those needs to know no more."""
    import hallucination_reward as R
    import mixed_keyfacts as K
    rng, records = random.Random(11), []

    def named(decided):
        out, skill = set(), rng.uniform(0.2, 0.9)
        for _ in range(rng.randint(4, 7)):
            left, wrong = ([x for x in some if x not in out] for some in (decided, [f for f in FACTS if f not in decided]))
            out.add(rng.choice(left if left and rng.random() < skill else wrong or EMPTY))
        return ''.join(x + '。' for x in FACTS + EMPTY if x in out)
    for line in (WORK / 'datasets' / K.SPLIT / 'train.jsonl').read_text(encoding='utf-8').splitlines():
        text = json.loads(line)['transcript']
        decided = [f for f, said in zip(FACTS, SPOKEN) if said in text]
        records += [(step, text, [named(decided) for _ in range(8)]) for step in rng.sample(range(1, 421), 10)]
    records.sort(key=lambda r: r[:2])
    with contextlib.redirect_stdout(io.StringIO()):
        results = iter(asyncio.run(R.LunaFlexScorer().score_batch([(text, x) for _, text, some in records for x in some])))
    (WORK / 'rollouts').mkdir()
    with open(WORK / 'rollouts' / 'baseline-mixed-v2r1.jsonl', 'w', encoding='utf-8') as f:
        for step, text, some in records:
            rollouts = [dict(rollout_idx=i, summary=x, judgement=as_written('v2r1', next(results))) for i, x in enumerate(some)]
            f.write(json.dumps(dict(run_name='v2r1', global_step=step, transcript=text, rollouts=rollouts), ensure_ascii=False) + '\n')


def make_base():
    """The model to start from: supervised learning from poor summaries of meetings that occur nowhere else."""
    import mixed_keyfacts as K
    tokenizer, rng = Tokenizer(alphabet()), random.Random(1)
    torch.manual_seed(1)
    model, end = Model(len(tokenizer.letters)), [tokenizer.eos_token_id]
    optimizer = torch.optim.AdamW(model.parameters())
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 4e-3, total_steps=600)
    for _ in range(600):
        rows = []
        for text, facts in (meeting(rng) for _ in range(24)):
            messages = [dict(role='system', content=K.STUDENT_SYSTEM_PROMPT), dict(role='user', content=K.student_request(text))]
            rows.append((tokenizer.encode(tokenizer.apply_chat_template(messages)), tokenizer.encode(written(rng, facts, 0.2)) + end))
        width = max(len(p) + len(a) for p, a in rows)
        ids, answer = torch.zeros(len(rows), width, dtype=torch.long), torch.zeros(len(rows), width)
        for i, (p, a) in enumerate(rows):
            ids[i, :len(p) + len(a)], answer[i, len(p):len(p) + len(a)] = torch.tensor(p + a), 1
        logp = model.lm_head(model.model(ids[:, :-1]).last_hidden_state).log_softmax(-1).gather(2, ids[:, 1:, None])[..., 0]
        loss = -(logp * answer[:, 1:]).sum() / answer.sum()
        optimizer.zero_grad(), loss.backward(), optimizer.step(), schedule.step()
    model.save_pretrained(WORK / 'base')
    tokenizer.save_pretrained(WORK / 'base')
    print(f'[Rehearsal] made the base model: {sum(p.numel() for p in model.parameters())} weights, loss {loss.item():.3f}', flush=True)


# ---------------------------------------------------------------- starting, stopping and reading a run

failures = 0


def check(name, passed, detail=''):
    global failures
    failures += not passed
    print(('PASS ' if passed else 'FAIL ') + name + ('' if passed else f' :: {detail}'), flush=True)


def program(run, arguments, until=None, **env):
    """One start of a program in a process of its own. until: a line of its log at which the machine goes away: all processes are killed at once.
    Returns the log of this start and the exit code."""
    env = {**os.environ, 'PYTHONPATH': f"{WORK / 'site'}:{ROOT / 'tests'}", 'PYTHONDONTWRITEBYTECODE': '1', 'REHEARSAL_RUN': run, **env}
    p = subprocess.Popen([sys.executable, '-u', *arguments], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    lines = []
    with open(WORK / 'logs' / f'{run}.txt', 'a', encoding='utf-8') as log:
        for line in p.stdout:
            lines.append(line)
            log.write(line)
            log.flush()
            if until and re.search(until, line):
                os.killpg(p.pid, signal.SIGKILL)
                until = None
        log.write(f'=== exit {p.wait()}\n')
    return ''.join(lines), p.returncode


def train(method, suffix='', until=None, settings=None, **env):
    """One start of the trainer as run_offline.sh makes it. The run is called <method><suffix> here. The data are enough for 40 steps, those of the reward
    model for 80."""
    return program(method.replace('_', '-') + suffix, [str(ROOT / 'meeting' / 'train_offline.py'), method], until, RL_RUN_SUFFIX=suffix,
                   OFFLINE_SETTINGS=json.dumps({**SETTINGS[method], **(settings or {})}), **{'RL_MAX_STEPS': '40', **env})


def practise(suffix='', until=None, **env):
    """One start of the online trainer as run_rl.sh makes it for rlhf: it learns from the scores of the reward model that part_method has trained."""
    return program('rlhf' + suffix, [str(ROOT / 'meeting' / 'train_rl.py')], until, **{**dict(
        RL_ALGO='rlhf', RL_RUN_SUFFIX=suffix, RL_MAX_STEPS='40', RL_LR='3e-4', RL_TARGET_KL='0.05', RL_SETTINGS='{"parts": 4}', MIXED_LOCAL_ONLY='1',
        GRPO_TRAIN_MICROBATCH='8'), **env})


def log(run):
    return (WORK / 'logs' / f'{run}.txt').read_text(encoding='utf-8')


def steps(run):
    """step -> the numbers of its line in the log, without the time it took. Of a step that was made again after a stop only the last time counts. Its
    line may begin behind one of the validation process: both print into the same pipe, the text first and then the line break."""
    return {int(n): numbers for n, numbers in re.findall(r'\[Step (\d+)/\d+\] (.*) \| [\d.]+s for ', log(run))}


def made(run):
    """The steps in the order in which they were made, repeated ones too."""
    return [int(n) for n in re.findall(r'\[Step (\d+)/', log(run))]


def charts(run):
    """Everything this run sent to W&B, over all its starts. A second file would be a second curve."""
    file, = (f for f in (WORK / 'wandb').glob('*.jsonl') if re.fullmatch(rf'baseline-mixed-{run}-\d+', f.stem))
    return [json.loads(line) for line in file.read_text(encoding='utf-8').splitlines()]


def results(run):
    """step -> what decides which checkpoint is kept: the validation reward, or the exam of the reward model."""
    out = {}
    for row in charts(run):
        if 'validation/reward' in row:
            out[row['validation/checkpoint_step']] = row['validation/reward']
        if 'offline/exam' in row:
            out[row['train/global_step']] = row['offline/exam']
    return out


def folder(run):
    return WORK / 'checkpoints' / f'baseline-mixed-{run}'


def kept(run):
    return sorted(int(p.name[5:]) for p in folder(run).glob('step_*'))


def saved(run):
    """The steps of all checkpoints that were written, those included that were removed again."""
    return sorted({int(n) for n in re.findall(r'committed .*step_(\d+) in', log(run))})


def weights(run, step=40):
    return torch.load(folder(run) / f'step_{step}' / 'model.safetensors', weights_only=True)


def apart(run, other, first=1, last=40, skip=''):
    """The largest difference between two numbers in the log lines of the same step."""
    a, b, worst = steps(run), steps(other), 0.0
    for n in range(first, last + 1):
        x, y = (re.findall(r'-?\d+\.\d+', re.sub(skip, '', text[n]) if skip else text[n]) for text in (a, b))
        worst = max(worst, *(abs(float(p) - float(q)) for p, q in zip(x, y, strict=True)))
    return worst


# ---------------------------------------------------------------- one step, looked at from inside

def one_step():
    """Runs in a process of its own, with the functions of the trainer. The method is the first argument."""
    import train_offline as T
    from rl_algos.data import SFT
    from rl_algos.online import Sample
    method, device, base_model = T.METHOD, torch.device('cuda:0'), os.environ['STUDENT_MODEL_PATH']
    transcripts, _ = T.base.load_split()
    lines, _, _ = T.plan()
    for line in lines:
        line['source'] = ('AISHELL4', 'AliMeeting')[line['meeting'] % 2]  # main() looks it up
    tokenizer = Tokenizer.from_pretrained(base_model)
    some = lines[:T.LINES]
    if method != 'reward_model':  # among them a line with a summary that was cut off, if there is one
        some = some[1:] + ([x for x in lines if not all(a['ended'] for a in x['answers'])] or some)[:1]
    batch = T.encode(tokenizer, transcripts, some, device)
    whole = [(tokenizer.decode(x[0]), a) for line, g in zip(some, batch) for a, x in zip(line['answers'], g['sequences'])]
    start = '（不超过48字）：<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    if method == 'reviser':
        check('reviser: every summary stands behind a prompt with another one and its verdict, and is never worse than that one', all(
            tokenizer.decode(__import__('distill_teacher').teacher_prompt(tokenizer, transcripts[line['meeting']], line['extra'])[0]) + a['text'] in x
            for line, (x, a) in zip(some, whole)) and {('写得好' in line['extra']) for line in some} == {True, False})
    else:
        check(f'{method}: every summary stands behind the prompt with the length budget', all(start + a['text'] in x for x, a in whole))
    check(f'{method}: the end token follows, but not where the summary was cut off',
          all(x.endswith(a['text'] + '<|im_end|>' if a['ended'] else a['text']) for x, a in whole))
    n = len(whole)
    least, most = (8, 16) if T.IMITATES else dict(spin=(8, 8), rso=(16, 32)).get(method, (30, 32))  # spin: the model's own are not written yet
    check(f'{method}: {least if least == most else f"{least} to {most}"} summaries per step', least <= n <= most, n)
    rates = [T.learning_rate(n, 400) / T.SETTINGS['lr'] for n in (1, 20, 40, 220, 400)]
    check(f'{method}: the learning rate rises over 10% of the steps, then falls to 10%',
          all(math.isclose(a, b) for a, b in zip(rates, (0.025, 0.5, 1, 0.55, 0.1))), rates)
    policy, reference = T.load(base_model, device), T.load(base_model, device) if T.COMPARES else None
    if method == 'spin':
        alone, batch = batch, T.self_play(reference, tokenizer, transcripts, batch, 3)
        again, other = (T.self_play(reference, tokenizer, transcripts, alone, step) for step in (3, 4))
        texts = lambda some: [x[0].tolist() for g in some for x in g['sequences']]
        check("spin: in every meeting the summary of a person is better than two that the model has just written behind the same prompt", all(
            g['pairs'] == [[0, 1], [0, 2]] and torch.equal(g['sequences'][0], a['sequences'][0]) and len(g['about']) == 3
            and all(torch.equal(x[:, :g['prompt_len']], g['sequences'][0][:, :g['prompt_len']]) and x.size(1) > g['prompt_len'] for x in g['sequences'])
            for g, a in zip(batch, alone)))
        check('spin: a step that is made again gets the same summaries, another step others', texts(batch) == texts(again) != texts(other))
        print('  one of its own:', tokenizer.decode(batch[0]['sequences'][1][0, batch[0]['prompt_len']:]))
    torch.manual_seed(0)
    head = nn.Linear(policy.lm_head.in_features, 1, bias=False) if T.RANKS else None
    with torch.no_grad():
        for p in policy.parameters():  # so that it is not the reference any more
            p += 0.02 * p.std() * torch.randn_like(p)
    parameters = [*policy.parameters(), *(head.parameters() if head else ())]

    class Catch:
        """An optimizer that keeps the gradient and changes nothing."""
        param_groups = [dict(params=parameters)]

        def zero_grad(self, set_to_none=True):
            for p in parameters:
                p.grad = None

        def step(self):
            self.caught = [p.grad.clone() for p in parameters]
    caught = []
    for width in (1, 2, 4):
        T.base.TRAIN_MICROBATCH, catch = width, Catch()
        if T.VARIANT:
            T.VARIANT.memory = {}  # as in the first step
        out = T.update(policy, reference, head, catch, batch, 0.0)
        caught.append(catch.caught)
    # The same loss written down directly, with all summaries in memory at once.
    refs, theirs = T.asked(reference, batch, 4) if reference else (None, None)
    states = iter(theirs or ())
    now = [x for g in batch for x in T.measure(policy, g['sequences'], g['prompt_len'], head, reference and reference.lm_head,
                                               [next(states) for _ in g['sequences']] if theirs else None)]
    turned = T.foreign(batch) if method == 'kto' else None
    if T.VARIANT:
        kept, T.VARIANT.memory = T.VARIANT.memory, {}
    gain = fmean((a - b).sum().item() for a, b in zip(T.read(policy, turned, 1), T.read(reference, turned, 1))) if turned else 0
    loss = T.batch_loss(now, refs, T.places(batch), torch.tensor(max(0.0, gain)), batch)
    loss.backward()
    nn.utils.clip_grad_norm_(parameters, 1.0)
    size = lambda grads: math.sqrt(sum(float((g ** 2).sum()) for g in grads))
    off = [size([a - p.grad for a, p in zip(c, parameters)]) / size([p.grad for p in parameters]) for c in caught]
    check(f'{method}: the gradient is that of the loss, however few summaries are in memory at a time',
          max(off) < 1e-3 and math.isclose(out['loss'], loss.item(), rel_tol=1e-4), (off, out['loss'], loss.item()))
    print(f'  {T.told(out)}')
    if T.VARIANT and method != 'spin':  # the same loss from groups that are put together here, from the data file and the numbers of the model
        from rl_algos.dpo import Answer, Group
        rows, by_hand = iter(zip(now, refs or [None] * len(now))), []
        for line, g in zip(some, batch):
            answers = []
            for a in line['answers']:
                x, ref = next(rows)
                logp, second = x if x.dim() == 2 else (x, None)
                factor = a['score'] / a['quality'] if a['quality'] else 0
                answers.append(Answer(logp, ref, a['score'], dict(precision=a['precision'] * factor, recall=a['recall'] * factor), apart=second, sharp=second))
            by_hand.append(Group(answers, line['pairs'], line['source']))
        check(f'{method}: every number reaches the loss under its own name', math.isclose(T.VARIANT.loss(by_hand).item(), loss.item(), rel_tol=1e-6, abs_tol=1e-9), (T.VARIANT.loss(by_hand).item(), loss.item()))
    if T.VARIANT:
        names = dict(beta_dpo={'middle', 'wide', 'step'}, bco={'middle'}, mpo={'middle'}, group_dpo={g['source'] for g in batch}).get(method, set())
        check(f'{method}: {"keeps " + ", ".join(sorted(map(str, names))) + " for the next step" if names else "keeps nothing from step to step"}', set(kept) == names, kept)
    if now[0].dim() == 2:  # the second row, from the whole tables written down directly
        ids, start_of = batch[1]['sequences'][0], batch[1]['prompt_len']
        place = len(batch[0]['sequences'])
        mine, its = (m.lm_head(m.model(ids[:, :-1]).last_hidden_state[0, start_of - 1:]).log_softmax(-1) for m in (policy, reference))
        want = (its.exp() * (its - mine)).sum(-1) if method == 'tdpo' else (mine.exp() ** 2).sum(-1).log()
        check(f"{method}: {'the KL of the reference from the model' if method == 'tdpo' else 'ln of the sum of pi^2'} before every token",
              torch.allclose(now[place][1], want, atol=1e-4) and torch.allclose(now[place][0], mine.gather(-1, ids[0, start_of:, None])[:, 0], atol=1e-4))
    if T.RANKS:  # three meetings of different difficulty, and scores that follow the number inside each of them
        known = [[(x, 0.1 * x + easy) for x in some] for some, easy in (((1, 2, 6), 0.3), ((-4, 0), 0.6), ((3, 3, 5, 5), 0.1))]
        slope, offset = T.scale(known)
        check('reward_model: its line has the slope inside the meetings and the average of the scores', math.isclose(slope, 0.1) and math.isclose(
            fmean(slope * x + offset for some in known for x, _ in some), fmean(y for some in known for _, y in some)), (slope, offset))
    if method == 'best_of_n':
        sft, samples = SFT(), [Sample(question=0, reward=1.0, old_logp=x.detach()) for x in now]
        theirs = sum(sft.loss(s, s.old_logp) for s in sft.prepare(samples)).item()
        check('best_of_n: the loss is that of rl_algos.data.SFT', math.isclose(theirs, loss.item(), rel_tol=1e-5), (theirs, loss.item()))
        check('best_of_n: only summaries that score at least 0.7', min(a['score'] for line in lines for a in line['answers']) >= 0.7)
    if turned:
        # Prompt 7 with the answers 70, 71 ... stands for meeting 7. It occurs twice, as may happen where the second pass through the data begins.
        meetings = ((5, 4), (6, 2), (7, 4), (8, 3), (7, 2))
        lines = [dict(question=q, prompt_len=1, pairs=[], sequences=[torch.tensor([[q, 10 * q + k + 5 * (n == 4)]]) for k in range(size)])
                 for n, (q, size) in enumerate(meetings)]
        pairs = [x[0].tolist() for line in T.foreign(lines) for x in line['sequences']]
        check('kto: for the reference point every summary is read once, behind the prompt of another meeting', [p for p, _ in pairs] ==
              [q for q, size in meetings for _ in range(size)] and sorted(a for _, a in pairs) == sorted(int(x[0, 1]) for line in lines for x in line['sequences'])
              and all(a // 10 != p for p, a in pairs), pairs)
        check('kto: it is their mean gain against the reference, or 0 if they have lost',
              math.isclose(out['reference_point'], max(0, gain), abs_tol=1e-3), (out['reference_point'], gain))
    sys.exit(1 if failures else 0)


# ---------------------------------------------------------------- the parts of the rehearsal

def part_data():
    text, code = program('data', ['-c', 'import offline_data; offline_data.main()'])  # not as a script, or HELD_OUT would be 100 of the 200
    print(text)
    check('the data are made, and the rewards of v2r1 come back exactly', code == 0 and 'written:' in text)
    check('nothing of v1, nothing of v2 after step 180, no validation meeting',
          all(x in text for x in ('recall was never measured', 'v2 after step 180', 'a validation meeting')))


def part_step(methods=METHODS):
    for method in methods:
        text, code = program(f'step-{method}', ['-c', 'import rehearse_offline; rehearse_offline.one_step()', method],
                             OFFLINE_SETTINGS=json.dumps(SETTINGS[method]))
        print(text.strip(), flush=True)
        check(f'{method}: one step, looked at from inside', code == 0)


LEAST = {}  # by how much the validation reward has to rise in 40 steps, where it is not 0.1


def part_method(method):
    """A whole run without a stop."""
    began, run = time.time(), method.replace('_', '-')
    text, code = train(method)
    check(f'{method}: runs to its end', code == 0 and made(run) == list(range(1, 41)), text[-2000:])
    if code:
        return
    marks, requests, lines = results(run), WORK / 'requests' / run, steps(run)
    asked = len(requests.read_text().split()) if requests.exists() else 0
    print(f'  step 1:  {lines[1]}\n  step 40: {lines[40]}\n ', ', '.join(f'step {s}: {v:.3f}' for s, v in sorted(marks.items())), f'| {time.time() - began:.0f}s')
    if method == 'reward_model':
        check('reward_model: ranks summaries of unknown meetings as the judge does', sorted(marks) == [20, 40] and marks[40] > 0.75, marks)
        check('reward_model: never asks the judge', not asked)
    else:
        finished = sum(round(32 * (1 - r['val_detail/truncated_rate'])) for r in charts(run) if 'val_detail/truncated_rate' in r)
        check(f'{method}: validated before the training and every 20 steps, with 2 requests for each finished summary', sorted(marks) == [0, 20, 40]
              and asked == 2 * finished, (marks, asked, finished))
        if method == 'reviser':  # it is trained behind another prompt than the one of the validation
            check('reviser: what it was not trained on it does no worse', marks[40] > marks[0] - 0.1, marks)
            check('reviser: it learns to write the better summary after a worse one', lines[40] != lines[1] and charts(run)[-1].get('offline/logp_better', 0) > -9)
            check('reviser: its last line names the next step', 'bash run_distill.sh sdzero' in text and json.loads(
                (folder(run) / 'settings.json').read_text(encoding='utf-8'))['algo'] == 'reviser', text[-500:])
        else:
            least = LEAST.get(method, 0.1)
            check(f"{method}: the validation reward {'rises' if least > 0 else 'does not fall apart'}", max(marks[20], marks[40]) > marks[0] + least, marks)
    best = max((s for s in marks if s), key=lambda s: (marks[s], s))
    check(f'{method}: a checkpoint every 10 steps; the best one and the last two are kept', len(saved(run)) >= 3 and {20, 40} <= set(saved(run))
          and kept(run) == sorted({best, *saved(run)[-2:]}), (kept(run), saved(run), marks))
    want = dict(reward_model=['right_order'], best_of_n=['logp_better', 'tokens_better'], reviser=['logp_better', 'tokens_better']).get(
        method, ['right_order', 'logp_better', 'logp_worse', 'tokens_better', 'tokens_worse'])
    want = want + dict(beta_dpo=['memory_middle', 'memory_wide'], bco=['memory_middle'], mpo=['memory_middle'],
                       group_dpo=['memory_AISHELL4', 'memory_AliMeeting', 'memory_VCSum_full', 'memory_VCSum_segment']).get(method, [])
    rows = [r for r in charts(run) if 'offline/loss' in r]
    check(f'{method}: what has to be watched is in the charts, and every chart is defined', len(rows) == 40
          and all(f'offline/{k}' in r for r in rows for k in want) and not any('undefined' in r for r in charts(run)), rows[:1])


def part_rlhf():
    """RLHF's second half: the online trainer learns from the scores of the reward model, and the judge is only asked for the validations.

    The reward model of this world knows 82% of the pairs without looking at the meeting: it counts empty phrases. So the trainer refuses it, and this part
    has to pretend that it reads. What comes of it is the trap of the handbook: its score rises, that of the judge does not."""
    best = max(results('reward-model'), key=lambda s: (results('reward-model')[s], s))
    model = folder('reward-model') / f'step_{best}'
    scale = json.loads((model / 'reward_scale.json').read_text())
    text, code = practise('-blind')
    check(f"refused: a reward model that does not read the meeting. It knows {scale['exam']:.1%} of the pairs, and {scale['exam_other_meeting']:.1%} when it is "
          'shown another meeting', code != 0 and 'does not read the meeting' in text and '| Step ' not in text, text[-1500:])
    (model / 'reward_scale.json').write_text(json.dumps(dict(scale, exam_other_meeting=0.5)))
    began = time.time()
    text, code = practise()
    rows, marks = [r for r in charts('rlhf') if 'reward/mean' in r], results('rlhf')
    check('rlhf: runs to its end', code == 0 and [r['train/global_step'] for r in rows] == list(range(1, 41)), text[-2000:])
    if code:
        return
    check('rlhf: takes the reward model with the best exam', f'baseline-mixed-reward-model/step_{best}' in text.split('[Reward] the training summaries')[1][:300])
    early, late = (fmean(r['reward/mean'] for r in some) for some in (rows[:3], rows[-3:]))
    print(f'  the reward model gives {early:.3f} at the start and {late:.3f} at the end; the judge, on the validation meetings:',
          ', '.join(f'step {s}: {v:.3f}' for s, v in sorted(marks.items())), f'| {time.time() - began:.0f}s')
    check('rlhf: the score of the reward model rises, that of the judge does not follow', late > early + 0.1 and marks[40] < marks[0] + 0.1, (early, late, marks))
    finished = sum(round(32 * (1 - r['val_detail/truncated_rate'])) for r in charts('rlhf') if 'val_detail/truncated_rate' in r)
    asked = len((WORK / 'requests' / 'rlhf').read_text().split())
    check('rlhf: 2 requests at the start and 2 for each finished summary of a validation, no other', asked == 2 + 2 * finished, (asked, finished))
    shown = set().union(*rows)
    of_the_judge = {'reward/precision', 'reward/recall', 'reward/precision_std_in_group', 'reward/recall_std_in_group', 'summary/claims_per_answer',
                    'summary/unsupported_claim_rate', 'summary/contradicted_claim_rate', 'summary/full_recall_rate', 'summary/copied_share'}
    wrong = {k for k in shown if k in of_the_judge or k.startswith('judge/') and k != 'judge/unscored_summaries'}
    check('rlhf: no chart shows a number that only the judge could have given', not wrong and {'reward/quality', 'summary/length_factor'} <= shown
          and not any('undefined' in r for r in charts('rlhf')), wrong)
    record = json.loads((WORK / 'rollouts' / 'baseline-mixed-rlhf.jsonl').read_text(encoding='utf-8').splitlines()[0])
    print('  the first meeting:', ' '.join(f"{r['judgement']['raw_response']}->{r['reward']:.3f}" for r in record['rollouts']))

    # ---- stopped in the middle, and the same without the judge for a while: the training goes on, but not too far without a checkpoint
    practise('-stopped', r'Step 7\]')
    practise('-stopped', r'Step 28\]')
    text, code = practise('-stopped')
    same = lambda run: [{k: v for k, v in r.items() if k.split('/')[0] in ('reward', 'summary', 'train', 'algo') and k != 'summary/self_bleu'}
                        for r in {r['train/global_step']: r for r in charts(run) if 'reward/mean' in r}.values()]
    equal = lambda run: all(torch.equal(a, b) for a, b in zip(weights(run).values(), weights('rlhf').values())) and results(run) == marks
    check('rlhf, stopped twice: the same numbers in every step, the same weights to the last bit, the same validations',
          code == 0 and same('rlhf-stopped') == same('rlhf') and equal('rlhf-stopped'), text[-1500:])
    away = WORK / 'judge away'
    away.touch()
    seen, back = [], threading.Event()

    def watch():  # the judge comes back when the trainer has stood still for half a minute
        path, last, since = WORK / 'logs' / 'rlhf-away.txt', None, time.time()
        while time.time() - since < 30:
            time.sleep(1)
            now = max(map(int, re.findall(r'Step (\d+)\]', path.read_text(encoding='utf-8'))), default=0) if path.exists() else 0
            if now != last or not now:
                last, since = now, time.time()
        seen.append(last)
        away.unlink()
        back.set()
    threading.Thread(target=watch, daemon=True).start()
    text, code = practise('-away', RL_MAX_STEPS='60')  # 20 more, or it would end where it has to wait
    check(f'rlhf without the judge: it says what will wait for him, goes on for 20 steps after its last checkpoint, up to step {seen}, and is not changed by it',
          code == 0 and 'the first validation will wait' in text and seen == [40] and same('rlhf-away')[:40] == same('rlhf')
          and {s: x for s, x in results('rlhf-away').items() if s <= 40} == marks, text[-1500:])

    # ---- what must be refused
    def refused(name, reason, suffix='', **env):
        before = kept('rlhf')
        text, code = practise(suffix, **env)
        check(f'refused: {name}', code != 0 and reason in text and '| Step ' not in text and kept('rlhf') == before, text[-1500:])
    other = shutil.copytree(model, WORK / 'other reward model')
    (other / 'reward_scale.json').write_text(json.dumps(dict(scale, exam_other_meeting=0.5, slope=scale['slope'] / 2)))
    refused('another reward model than the run was started with', 'This run was started with', RL_REWARD_MODEL=str(other))
    (other / 'reward_scale.json').write_text(json.dumps(dict(scale, exam=0.52)))
    refused('a reward model that only guesses', 'Nothing can be learned from it', '-new', RL_REWARD_MODEL=str(other))
    refused('a model that is no reward model', 'is not a checkpoint of a reward model', '-new', RL_REWARD_MODEL=str(WORK / 'base'))
    refused('luffy: its human summaries have scores of the judge', 'RL_REWARD_MODEL must stay empty', '-new', RL_REWARD_MODEL=str(model), RL_ALGO='luffy')
    hidden = folder('reward-model').rename(WORK / 'hidden')
    refused('no reward model', 'Train it first', '-new')
    hidden.rename(folder('reward-model'))
    note = (folder('reward-model') / 'settings.json')
    rule = note.read_text()
    note.write_text(json.dumps(dict(json.loads(rule), steps=60)))
    refused('a reward model that is still being trained', 'Train it first, up to its last step', '-new')
    note.write_text(rule)
    text, code = practise('-ppo', RL_ALGO='ppo', RL_REWARD_MODEL=str(model), RL_MAX_STEPS='20', RL_SETTINGS='{"companion": {"warmup": 2, "lr": 1e-3}}')
    check('ppo with the reward model, the recipe of InstructGPT', code == 0 and 'finished at step 20' in text, text[-1500:])
    (model / 'reward_scale.json').write_text(json.dumps(scale))


def part_better():
    """RLHF is as good as its reward model. The same with a better one, which was taught ten times as many summaries with the mistakes that the policy makes
    too (make_matters): the judge's score rises although nobody asks him. Everything in a folder of its own with the same meetings and base model."""
    global WORK
    first, before = WORK, dict(os.environ)
    WORK = first / 'better'
    for name in ('logs', 'requests', 'wandb', 'checkpoints'):
        (WORK / name).mkdir(parents=True)
    for name in ('base', 'datasets', 'keyfacts', 'site'):
        (WORK / name).symlink_to(first / name)
    os.environ.update(REHEARSAL=str(WORK), RL_STORAGE=str(WORK), MIXED_KEYFACTS_DIR=str(WORK / 'keyfacts'), STUDENT_MODEL_PATH=str(WORK / 'base'))
    try:
        program('world', ['-c', 'import rehearse_offline as r; r.make_matters()'])
        program('data', ['-c', 'import offline_data; offline_data.main()'])
        text, code = train('reward_model', settings=dict(lr=3e-3), RL_MAX_STEPS='420')
        marks = results('reward-model')
        check(f'better: the reward model knows {max(marks.values()):.1%} of the pairs', code == 0 and max(marks.values()) > 0.85, text[-1500:])
        model = folder('reward-model') / f'step_{max(marks, key=lambda s: (marks[s], s))}'
        scale = json.loads((model / 'reward_scale.json').read_text())
        print(f"  behind another meeting {scale['exam_other_meeting']:.1%}: most meetings here decide the same matters, and it has learned which")
        text, code = practise()
        marks = results('rlhf')
        asked = len((WORK / 'requests' / 'rlhf').read_text().split())
        print('  the judge, on the validation meetings:', ', '.join(f'step {s}: {v:.3f}' for s, v in sorted(marks.items())), f'| asked {asked} times, for these alone')
        check("better: the judge's score rises without him", code == 0 and max(marks[20], marks[40]) > marks[0] + 0.1 and asked <= 2 + 3 * 64, (marks, asked, text[-1500:]))
    finally:
        WORK = first
        os.environ.clear()
        os.environ.update(before)


def part_stop():
    """The machine goes away before the first checkpoint, while a checkpoint is validated, and between two checkpoints."""
    for method, moments in (('dpo', (r'\[Step 7/', r'\[Validation\] step=20 \d+/32', r'\[Step 33/')), ('kto', (r'committed .*step_10', r'\[Step 38/')),
                            ('reward_model', (r'\[Step 4/', r'committed .*step_20', r'\[Step 35/'))):
        for moment in moments:
            train(method, '-stopped', moment)
        text, code = train(method, '-stopped')
        whole, run = method.replace('_', '-'), method.replace('_', '-') + '-stopped'
        check(f'{method}, stopped {len(moments)} times: comes to its end, some steps are made again',
              code == 0 and set(made(run)) == set(range(1, 41)) and len(made(run)) > 40, text[-2000:])
        check(f'{method}, stopped: every step has the same numbers as without a stop', steps(run) == steps(whole), apart(run, whole))
        if method == 'reward_model':  # rlhf only looks for the run without a suffix
            check('reward_model with a suffix: its last line says how rlhf finds it',
                  re.search(r'Next: RL_REWARD_MODEL=\S+-stopped/step_\d+ bash run_rl.sh rlhf', text) is not None, text[-500:])
        a, b = weights(run), weights(whole)
        check(f'{method}, stopped: the same weights to the last bit, the same results, one curve', all(torch.equal(a[k], b[k]) for k in a)
              and results(run) == results(whole), (results(run), results(whole)))


def part_keeping():
    """The variants that keep something from step to step, stopped twice. What beta_dpo, bco and group_dpo keep are a few numbers. The reference of trdpo is a whole model;
    a checkpoint holds its difference from the learning one in 16 bits, so afterwards the numbers agree nearly and not to the last bit."""
    for method in ('beta_dpo', 'bco', 'group_dpo', 'trdpo'):
        for moment in (r'\[Step 13/', r'committed .*step_30'):
            train(method, '-stopped', moment)
        text, code = train(method, '-stopped')
        whole = method.replace('_', '-')
        difference = apart(whole + '-stopped', whole)
        check(f'{method}, stopped twice: {"nearly the same numbers" if method == "trdpo" else "the same numbers"} in every step', code == 0 and set(made(whole + '-stopped')) == set(range(1, 41))
              and len(made(whole + '-stopped')) > 40 and difference <= (2e-3 if method == 'trdpo' else 0), (difference, text[-1500:]))
        if method != 'trdpo':
            a, b = weights(whole + '-stopped'), weights(whole)
            check(f'{method}, stopped twice: the same weights to the last bit', all(torch.equal(a[k], b[k]) for k in a))
    for method in ('trdpo', 'spin'):
        gains = {n: re.findall(r'against the last copy ([+-][\d.]+) / ([+-][\d.]+)', line)[0] for n, line in steps(method).items()}
        check(f'{method}: at steps 16 and 31 the reference is the model of the step before, so nothing has been gained yet', all(gains[n] == ('+0.0000', '+0.0000') for n in (1, 16, 31))
              and all(gains[n] != ('+0.0000', '+0.0000') for n in (2, 15, 17, 30, 32)), gains)
    train('spin', '-stopped', r'\[Step 13/')
    text, code = train('spin', '-stopped')
    check('spin, stopped before the first copy: writes the same summaries again', code == 0 and apart('spin-stopped', 'spin', 1, 15) < 2e-3, (apart('spin-stopped', 'spin', 1, 15), text[-1500:]))


def part_bf16():
    """As on the real machine: the model holds its weights in 16 bits, the exact ones are with the optimizer. A checkpoint keeps the difference between
    the two in 16 bits as well (train_rl.MasterAdamW8bit), so after a stop everything goes on from the same model, but not to the last bit."""
    train('dpo', '-bf', REHEARSAL_BF16='1')
    train('dpo', '-bf-stopped', r'\[Step 26/', REHEARSAL_BF16='1')
    _, code = train('dpo', '-bf-stopped', REHEARSAL_BF16='1')
    marks = results('dpo-bf')
    check('16 bits: the validation reward rises', code == 0 and max(marks[20], marks[40]) > marks[0] + 0.1, marks)
    check('16 bits: the first step after a stop has the same numbers', apart('dpo-bf', 'dpo-bf-stopped', 1, 21) == 0)
    later = apart('dpo-bf', 'dpo-bf-stopped', 22, skip=r'right order .*')  # the order of two summaries that are almost equal can turn over
    check('16 bits: in the later ones the loss and every ln p are the same up to one hundredth', later < 0.01, later)
    print(f'  16 bits, with and without a stop: they differ by at most {later:.4f}; validation {marks} and {results("dpo-bf-stopped")}')


def part_trap():
    """What the handbook warns of. With a rate that is too high and a beta that belongs to longer answers the loss falls to almost nothing, every pair is
    in the right order, and the model cannot write any more. The numbers that are to be watched have to show it."""
    train('dpo', '-trap', settings=dict(lr=2e-3, beta=0.025))
    rows, marks = [r for r in charts('dpo-trap') if 'offline/loss' in r], results('dpo-trap')
    last = {k: fmean(r['offline/' + k] for r in rows[-10:]) for k in ('loss', 'right_order', 'gain_better', 'gain_worse')}
    print('  ' + ', '.join(f'{k} {v:.3f}' for k, v in last.items()) + ', validation', ', '.join(f'step {s}: {v:.3f}' for s, v in sorted(marks.items())))
    check('the trap: loss and order look perfect, the validation reward falls',
          last['loss'] < 0.2 and last['right_order'] > 0.9 and marks[40] < marks[0] - 0.1, (last, marks))
    check('the trap: the better summaries have become rarer too, by far', last['gain_better'] < -0.5, last)


def part_after():
    """DPO from the model that has imitated the better summaries first, as its paper advises."""
    begin, = (str(folder('best-of-n') / f'step_{s}') for s in kept('best-of-n')[-1:])
    text, code = train('dpo', '-after-best', STUDENT_MODEL_PATH=begin)
    marks, line = results('dpo-after-best'), steps('dpo-after-best')[1]
    print(f'  step 1:  {line}\n ', ', '.join(f'step {s}: {v:.3f}' for s, v in sorted(marks.items())))
    check('dpo after best_of_n: that model is the start and the reference', code == 0 and marks[0] == results('best-of-n')[40]
          and 'against the base +0.0000 / +0.0000' in line, (marks, results('best-of-n'), text[-1000:]))
    # Only that it does not fall apart. In three worlds that differ by the order of the data or by some words it ended 0.02 above its start, 0.10 and 0.14 below it.
    check('dpo after best_of_n: does not fall apart', max(marks[20], marks[40]) > marks[0] - 0.25, marks)


def part_faults():
    train('dpo', '-memory', r'\[Step 12/', REHEARSAL_FAULT='memory')
    difference = apart('dpo-memory', 'dpo', last=12)
    check('too little memory: one summary at a time, and the same numbers',
          'going on with 1 summaries' in log('dpo-memory') and difference < 2e-3, difference)
    text, code = train('dpo', '-nan', REHEARSAL_FAULT='nan')
    finite = all(x.isfinite().all() for x in weights('dpo-nan').values())
    check('a gradient that is not finite: no step from this batch, and the training goes on', code == 0 and 1 <= text.count('not finite') <= 2 and finite
          and len(steps('dpo-nan')) == 40, text[-1500:])
    text, code = train('bco', '-nan', REHEARSAL_FAULT='nan')
    limit = [r['offline/memory_middle'] for r in charts('bco-nan') if 'offline/loss' in r]
    check('the same for a method that keeps something from step to step: it does not remember that batch', code == 0 and 1 <= text.count('not finite') <= 2 and len(limit) == 40
          and all(map(math.isfinite, limit)) and any(a == b for a, b in zip(limit, limit[1:])), (limit[:12], text[-800:]))
    text, code = train('dpo', '-always-nan', REHEARSAL_FAULT='always nan')
    check('three in a row: the training stops, and no checkpoint has seen them', code != 0 and made('dpo-always-nan') == [1, 2, 3]
          and kept('dpo-always-nan') == [], text[-1500:])


def part_refuse():
    state = lambda: {p.relative_to(folder('dpo')): p.stat().st_mtime_ns for p in folder('dpo').rglob('*') if p.is_file() and p.name != '.writer.lock'}
    models = lambda: {p: t for p, t in state().items() if p.parts[0].startswith('step_') or p.name in ('rewards.json', 'settings.json')}
    before, models_before, written_before = state(), models(), log('dpo')

    def refused(name, reason, method='dpo', **how):
        text, code = train(method, **how)
        check(f'refused: {name}', code != 0 and reason in text and '[Step' not in text and state() == before, text[-1500:])
    refused('other settings than the run was started with', 'was started with', settings=dict(beta=0.5))
    refused('another method in the folder of this run', 'was started with', method='ipo', MIXED_SAVE_DIR=str(folder('dpo')))
    refused('a setting that the method does not have', 'has only these settings', settings=dict(gamma=1))
    refused('fewer steps than up to the first validation', 'Nothing to do', RL_MAX_STEPS='10')
    refused('another graphics card', 'A100', REHEARSAL_CARD='Tesla T4')
    refused('no key for the judge', 'OPENAI_API_KEY', OPENAI_API_KEY='')
    data, = WORK.glob('offline/*/pairs.jsonl')
    raw = data.read_bytes()
    data.write_bytes(raw.replace('预算'.encode(), '决算'.encode(), 1))
    refused('other data than the run was started with', 'was started with')
    data.write_bytes(raw)
    refused('another model as start and reference', 'was started with', STUDENT_MODEL_PATH=str(folder('dpo') / 'step_40'))
    with open(folder('dpo') / '.writer.lock') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        refused('a second trainer of the same run at the same time', 'BlockingIOError')
    text, code = train('dpo')
    check('a finished run that is started again only says where its best checkpoint is',
          code == 0 and 'finished at step 40' in text and '[Step' not in text and models() == models_before and len(models_before) > 10, text[-1500:])
    (WORK / 'logs' / 'dpo.txt').write_text(written_before, encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--work')
    parser.add_argument('--only')
    given = parser.parse_args()
    WORK = Path(given.work or tempfile.mkdtemp(prefix='rehearsal-')).resolve()
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ.update(REHEARSAL=str(WORK), RL_STORAGE=str(WORK), MIXED_KEYFACTS_DIR=str(WORK / 'keyfacts'), STUDENT_MODEL_PATH=str(WORK / 'base'),
                      RL_ALGO='grpo', GRPO_REWARD_RECALL='0.5', OPENAI_API_KEY='not-a-key')
    if not (WORK / 'complete').exists():
        began = time.time()
        for name in ('site', 'logs', 'requests', 'wandb'):
            (WORK / name).mkdir(exist_ok=True)
        (WORK / 'site' / 'sitecustomize.py').write_text('import rehearse_offline\nrehearse_offline.install()\n')
        text, code = program('world', ['-c', 'import rehearse_offline as r; d = r.make_data(); r.make_rollouts(d); r.make_base()'])
        print(text.strip(), f'| the small world is ready after {time.time() - began:.0f}s', flush=True)
        if code:
            sys.exit(1)
        (WORK / 'complete').touch()
    parts = dict(data=part_data, step=part_step, **{m: (lambda m=m: part_method(m)) for m in METHODS}, rlhf=part_rlhf, keeping=part_keeping, better=part_better, stop=part_stop, bf16=part_bf16, trap=part_trap,
                 after=part_after, faults=part_faults, refuse=part_refuse)
    more = dict(variants=lambda: [part_method(m) for m in VARIED], **{f'step_{m}': (lambda m=m: part_step([m])) for m in METHODS})
    for name in given.only.split(',') if given.only else parts:
        {**parts, **more}[name]()
    print('RESULT:', 'all passed' if not failures else f'{failures} FAILED', f'(everything is in {WORK})' if given.work else '')
    if not given.work:
        shutil.rmtree(WORK)
    sys.exit(1 if failures else 0)
