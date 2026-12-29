#!/usr/bin/env python3
"""A rehearsal of meeting/train_distill.py on the processor. The real program runs from its first to its last line, in a process of its own; it is
killed in the middle and started again, and its real validation process runs next to it. Only what this laptop does not have is replaced: the
language model (a very small one), its tokenizer, bitsandbytes, W&B, the graphics card, and the judge behind the openai package.
  python tests/rehearse_distill.py                  everything, about 7 minutes; the folder is thrown away at the end
  python tests/rehearse_distill.py --work FOLDER    keeps the folder: logs, checkpoints, rollouts, charts. The small models are made only once

The small world. A meeting decides 4 to 6 of ten matters; a good summary names exactly these. The student has learned from bad summaries: it leaves
out most of the even matters and invents some of the odd ones, and one that names more than seven is cut off at the length limit. Only when its
prompt also holds the key facts, a person's summary or the judge's findings has it seen good ones, as a real model uses such help. The strong teacher of opd has
only seen good summaries. The judge refuses a few summaries of the training for good, as a real one does now and then."""
import argparse, asyncio, contextlib, hashlib, importlib.abc, importlib.machinery, io, json, os, random, re, shutil, signal, string, subprocess, sys
import tempfile, threading, time, types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'meeting')]
import torch
import torch.nn as nn
from strict_table import Table

WORK = Path(os.environ.get('REHEARSAL', '/nonexistent'))
STEPS, SAVE_EVERY, VALIDATE_EVERY = 16, 2, 4  # in place of 420, 5 and 20

# ---------------------------------------------------------------- the small world

MATTERS = ['预算', '招聘', '搬家', '培训', '合同', '官网', '仓库', '年会', '采购', '审计']
SPOKEN = [m + '的事就照刚才说的办吧，我没有意见' for m in MATTERS]
FACT = [m + '方案已经通过' for m in MATTERS]
WRITTEN = [m + '方案已经通过，下周开始执行。' for m in MATTERS]


def meeting(rng):
    """(transcript, the matters it decides)"""
    chosen = rng.sample(range(10), rng.randint(4, 6))
    lines = [SPOKEN[k] for k in chosen] + ['嗯，好的。'] * rng.randint(0, 2)
    rng.shuffle(lines)
    return '\n'.join(f'说话人{rng.randint(1, 3)}: {x}' for x in lines), sorted(chosen)


def good(chosen):
    return ''.join(WRITTEN[k] for k in chosen)


def bad(chosen, rng):
    """What the student has learned to write: even matters are mostly forgotten, odd ones often invented."""
    kept = [k for k in range(10) if rng.random() < ((0.3 if k % 2 == 0 else 0.9) if k in chosen else (0.05 if k % 2 == 0 else 0.6))]
    return ''.join(WRITTEN[k] for k in kept or chosen[:1])


def named(text, how):
    return [k for k in range(10) if how[k] in text]


# ---------------------------------------------------------------- the judge: its rule, behind the interface of the openai package

class Response:
    def __init__(self, text):
        usage = dict(input_tokens=2000, output_tokens=100, input_tokens_details=types.SimpleNamespace(cached_tokens=1000, cache_write_tokens=0),
                     output_tokens_details=types.SimpleNamespace(reasoning_tokens=50))
        self.output_text, self.status, self.model, self.service_tier = text, 'completed', 'gpt-6-luna', 'flex'
        self.usage, self.error, self.incomplete_details = types.SimpleNamespace(**usage), None, None


class APIConnectionError(Exception):
    pass


class Refused(Exception):
    status_code, code = 400, 'refused'


def judge(payload):
    kind, parts = payload['text']['format']['name'], [x['text'] for x in payload['input'][1]['content']]
    if payload['prompt_cache_options'].get('prewarm'):
        return ''
    if 'train_distill.py' in sys.argv[0] and '--score' not in sys.argv and hashlib.sha256(parts[1].encode()).digest()[0] < 4 and named(parts[1], WRITTEN):
        raise Refused
    if (text := os.getenv('REHEARSAL_REFUSED')) and text in parts[1]:
        raise Refused
    if kind == 'key_fact_coverage':
        facts = [line.split('. ', 1)[1] for line in parts[0].splitlines()[1:]]
        return json.dumps({'coverage': [{'id': n, 'label': 'covered' if f in parts[1] else 'missing'} for n, f in enumerate(facts, 1)]})
    said, true = named(parts[1], WRITTEN), named(parts[0], SPOKEN)
    labels = [(FACT[k], 'supported' if k in true else 'contradicted' if k % 4 == 1 else 'unsupported') for k in said] or [('空话', 'unsupported')]
    # The probe at the start asks about a meeting that is not from this world.
    return json.dumps({'claims': [{'claim': c, 'label': label} for c, label in labels]}, ensure_ascii=False)


class Client:
    """offline: a file. While it exists nobody answers."""

    def __init__(self, **settings):
        self.responses, self.max_retries = self, 0

    async def create(self, **payload):
        with open(WORK / 'requests.txt', 'a') as f:
            f.write(payload['text']['format']['name'] + (' prewarm' if payload['prompt_cache_options'].get('prewarm') else '') + '\n')
        if (WORK / 'offline').exists():
            raise APIConnectionError('offline')
        return Response(judge(payload))

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def close(self):
        pass


# ---------------------------------------------------------------- the language model and its tokenizer

class Tokenizer:
    """Longest match first: the fixed sentences are one token each, everything else one token per character. The chat format is Qwen3.5's."""
    SPECIAL = ['<|endoftext|>', '<|im_start|>', '<|im_end|>']

    def __init__(self, words):
        self.words, self.number = words, {w: i for i, w in enumerate(words)}
        self.pad_token_id, self.eos_token_id = self.number['<|endoftext|>'], self.number['<|im_end|>']
        self.all_special_ids = [self.number[w] for w in self.SPECIAL]
        self.pattern = re.compile('|'.join(re.escape(w) for w in sorted(words, key=len, reverse=True)), re.S)

    @classmethod
    def from_pretrained(cls, folder, **_):
        return cls(json.loads((Path(folder) / 'tokenizer.json').read_text(encoding='utf-8')))

    def save_pretrained(self, folder):
        (Path(folder) / 'tokenizer.json').write_text(json.dumps(self.words, ensure_ascii=False), encoding='utf-8')

    def get_vocab(self):
        return dict(self.number)

    def encode(self, text, add_special_tokens=False):
        ids = [self.number[w] for w in self.pattern.findall(text)]
        assert self.decode(ids) == text, text
        return ids

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        ids = self.encode(text)
        return {'input_ids': torch.tensor([ids]) if return_tensors else ids}

    def convert_ids_to_tokens(self, ids):
        """One letter per byte, as the tokenizers of GPT-2's kind name their tokens."""
        return [self.words[i].encode().decode('latin-1') for i in ids]

    @property
    def all_special_tokens(self):
        return self.SPECIAL

    def decode(self, ids, skip_special_tokens=False):
        return ''.join(self.words[int(i)] for i in ids if not (skip_special_tokens and int(i) in self.all_special_ids))

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return ''.join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + '<|im_start|>assistant\n<think>\n\n</think>\n\n'


def vocabulary():
    import distill_teacher as D
    import distill_words
    import mixed_keyfacts as K
    every = (K.STUDENT_SYSTEM_PROMPT, K.STUDENT_REQUEST, D.FACTS, D.EXAMPLE, D.BETTER, D.PROBLEMS, D.AGAIN, D.SIBLING, *D.VERDICT.values(), D.CONTEXT, D.BRIEF)
    texts = [x for t in every for x in re.split(r'\{\w*\}', t)]
    texts += ['<|im_start|>system\n', '<|im_start|>user\n', '<|im_start|>assistant\n<think>\n\n</think>\n\n', *SPOKEN, *WRITTEN, *FACT, '说话人', '嗯，好的。']
    texts += [x + '：\n- ' for x in (D.UNSUPPORTED, D.CONTRADICTED, D.MISSING, D.PARTIAL, D.WRONG)] + [*D.UNFINISHED.values(), D.COPIED]
    letters = set(''.join(texts) + string.printable + D.TOO_LONG + distill_words.PROBE + '空话')
    return Tokenizer.SPECIAL + sorted({x for x in texts if len(x) > 1}) + sorted(letters)


class Model(nn.Module):
    """What the trainers use of a language model: .model(...).last_hidden_state, .lm_head, .generate(...), from_pretrained and save_pretrained. It
    predicts the next word from the last one and from how often every word has occurred so far."""

    def __init__(self, words, d):
        super().__init__()
        self.shape = dict(words=words, hidden_size=d)
        self.last, self.seen, self.norm = nn.Embedding(words, d), nn.Embedding(words, d), nn.LayerNorm(d)
        self.body, self.lm_head = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)), nn.Linear(d, words, bias=False)
        self.config, self.generation_config = types.SimpleNamespace(use_cache=True), types.SimpleNamespace(eos_token_id=2)

    @classmethod
    def from_pretrained(cls, folder, dtype=None, **_):
        shape = json.loads((Path(folder) / 'config.json').read_text())
        model = cls(shape['words'], shape['hidden_size'])
        model.load_state_dict(torch.load(Path(folder) / 'model.safetensors', weights_only=True))
        return model.to(getattr(torch, os.environ.get('REHEARSAL_DTYPE', 'float32')))  # float32: a checkpoint holds the weights without rounding

    def save_pretrained(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / 'config.json').write_text(json.dumps(self.shape))
        torch.save(self.state_dict(), Path(folder) / 'model.safetensors')

    def gradient_checkpointing_enable(self):
        pass

    def states(self, ids, before):
        """The hidden states of these words, and the sum over all words so far."""
        total = before + self.seen(ids).float().cumsum(1)
        return self.body(torch.cat((self.last(ids), self.norm(total.to(self.norm.weight.dtype))), -1)), total[:, -1:]

    def model(self, input_ids, use_cache=False):
        return types.SimpleNamespace(last_hidden_state=self.states(input_ids, 0)[0])

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, num_return_sequences=1, max_new_tokens=None, eos_token_id=(), do_sample=False, pad_token_id=0,
                 **_):
        rows = input_ids if attention_mask is None else [x[m.bool()] for x, m in zip(input_ids, attention_mask)]
        h, total = zip(*(self.states(x[None], 0) for x in rows))
        h, total = (torch.cat([x[:, -1:] for x in every]).repeat_interleave(num_return_sequences, 0) for every in (h, total))
        done, out = torch.zeros(len(h), dtype=torch.bool), []
        for _ in range(max_new_tokens):
            p = self.lm_head(h[:, 0]).float().softmax(-1)
            new = torch.multinomial(p, 1)[:, 0] if do_sample else p.argmax(-1)
            new = torch.where(done, pad_token_id, new)
            out.append(new)
            done = done | torch.isin(new, torch.tensor(eos_token_id))
            if done.all():
                break
            h, total = self.states(new[:, None], total)
        return torch.cat((input_ids.repeat_interleave(num_return_sequences, 0), torch.stack(out, 1)), 1)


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
    def __init__(self, project, name, id=None, resume=None, config=None):
        self.id, self.name, self.config, self.lock = id or f'{name}-{os.getpid()}', name, config, threading.Lock()
        self.write(dict(started=name, resumed=id is not None, config=config))

    def write(self, row):
        (WORK / 'wandb').mkdir(exist_ok=True)
        with self.lock, open(WORK / 'wandb' / f'{self.id}.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False, default=lambda t: dict(columns=t.columns, rows=len(t.data))) + '\n')

    def define_metric(self, *_, **__):
        pass

    def log(self, row, commit=True):
        self.write(row)


class OnProcessor(torch.overrides.TorchFunctionMode):
    """Whatever is sent to the graphics card stays on the processor."""

    def __torch_function__(self, func, kinds, args=(), kwargs=None):
        here = lambda x: 'cpu' if isinstance(x, (str, torch.device)) and str(x).startswith('cuda') else x
        return func(*map(here, args), **{k: here(v) for k, v in (kwargs or {}).items()})


class Hurried(threading.Event):
    def wait(self, timeout=None):
        return super().wait(timeout and min(timeout, 0.2))


def changes():
    """What is different in the project's own modules: folders, the size of the data set, and how long everything goes on."""
    def split(m):
        m.SPLIT = str(WORK / 'data')  # an absolute path wins over the /storage/datasets in front of it
        manifest = WORK / 'data' / 'manifest.json'
        m.MANIFEST_SHA, m.TRAIN_COUNT = manifest.exists() and hashlib.sha256(manifest.read_bytes()).hexdigest(), 40

    def store(m):
        m.LocalStore.__init__.__defaults__ = (str(WORK / 'archive' / os.environ['REHEARSAL_RUN']),)
    return dict(mixed_split=split, rl_store=store,
                mixed_b2=lambda m: setattr(m, 'STOPPING', Hurried()),
                mixed_archive=lambda m: setattr(m, 'ROOT', WORK / 'queue' / os.environ['REHEARSAL_RUN']),
                mixed_keyfacts=lambda m: m.__dict__.update(MAX_NEW_TOKENS=8, VALIDATION_MAX_NEW_TOKENS=int(os.getenv('REHEARSAL_LIMIT', 8))),
                distill_teacher=lambda m: setattr(m, 'PIECE', 3),
                train_rl=lambda m: m.__dict__.update(MAX_STEPS=int(os.getenv('REHEARSAL_STEPS', STEPS)), SAVE_EVERY_STEPS=SAVE_EVERY, VALIDATE_EVERY_STEPS=VALIDATE_EVERY))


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
    module('transformers', AutoModelForCausalLM=Model, AutoTokenizer=Tokenizer, StaticCache=None, BitsAndBytesConfig=dict)
    module('transformers.generation')
    module('transformers.generation.logits_process', TopKLogitsWarper=None, TopPLogitsWarper=None, TemperatureLogitsWarper=None)
    module('bitsandbytes', optim=types.SimpleNamespace(AdamW8bit=Adam))
    module('wandb', init=Run, Table=Table, finish=lambda: None)
    module('openai', AsyncOpenAI=Client, DefaultAsyncHttpxClient=lambda **_: None, APIConnectionError=APIConnectionError,
           APITimeoutError=type('APITimeoutError', (APIConnectionError,), {}))
    module('botocore')
    module('botocore.exceptions', **gone)
    for name, answer in dict(device_count=1, get_device_name='stand-in', synchronize=None, empty_cache=None, reset_peak_memory_stats=None,
                             memory_stats={}, max_memory_allocated=0, mem_get_info=(1, 2), set_per_process_memory_fraction=None).items():
        setattr(torch.cuda, name, lambda *_, answer=answer, **__: answer)
    nn.Module.cuda = lambda self, *_: self
    torch.Tensor.pin_memory = lambda self, *_: self
    torch.set_num_threads(2)
    OnProcessor().__enter__()
    sys.meta_path.insert(0, Changed())


# ---------------------------------------------------------------- what the rehearsal needs before it can begin

def make_data():
    """40 meetings to train on, 24 of them with a person's summary, and 32 to validate; their key facts; a start file for every process."""
    import mixed_keyfacts as K
    rng, seen, files = random.Random(7), set(), {}
    (WORK / 'data').mkdir(parents=True)
    for name, count in (('train', 40), ('validation', 32)):
        rows = []
        while len(rows) < count:
            text, chosen = meeting(rng)
            if text not in seen:
                seen.add(text)
                n = len(rows)
                rows.append(dict(transcript=text, meeting_id=f'{name}-{n}', source=['VCSum_segment', 'VCSum_full', 'AISHELL4', 'AliMeeting'][n % 4],
                                 **({'reference_summary': good(chosen)} if n % 5 < 3 else {})))
                K._append(K.store_path(), dict(id=K.meeting_id(text), facts=[FACT[k] for k in chosen]))
        blob = '\n'.join(json.dumps(r, ensure_ascii=False) for r in rows).encode()
        (WORK / 'data' / f'{name}.jsonl').write_bytes(blob)
        files[name] = dict(rows=count, sha256=hashlib.sha256(blob).hexdigest())
    (WORK / 'data' / 'manifest.json').write_text(json.dumps(dict(files=files)))


def imitate(model, examples, steps, rng):
    """Ordinary supervised learning. examples: (prompt, answer) as token lists."""
    opt = torch.optim.Adam(model.parameters())
    for n in range(steps):
        opt.param_groups[0]['lr'] = 0.01 * (1 - n / steps)
        batch = rng.sample(examples, 64)
        ids = nn.utils.rnn.pad_sequence([torch.tensor(p + a) for p, a in batch], batch_first=True)
        row, place = torch.tensor([(i, j) for i, (p, a) in enumerate(batch) for j in range(len(p), len(p) + len(a))]).T
        loss = nn.functional.cross_entropy(model.lm_head(model.model(ids).last_hidden_state[row, place - 1]), ids[row, place])
        opt.zero_grad(), loss.backward(), opt.step()
    return float(loss)


def make_models():
    import distill_teacher as D
    import hallucination_reward as R
    import mixed_keyfacts as K
    tokenizer, rng = Tokenizer(vocabulary()), random.Random(1)
    # The teacher of gold and alm has other numbers for its words, and it cuts the sentences about odd matters in two.
    halves = {x: [x[:x.index('，') + 1], x[x.index('，') + 1:]] for k, x in enumerate(WRITTEN) if k % 2}
    words = [w for w in tokenizer.words[3:] if w not in halves]
    other = Tokenizer(Tokenizer.SPECIAL + sorted({*words, *sum(halves.values(), [])}, reverse=True))
    torch.manual_seed(1)
    plain, helped, right, foreign = [], [], [], []
    worlds = [meeting(rng) for _ in range(600)]
    K._lists = {K.meeting_id(t): [FACT[k] for k in chosen] for t, chosen in worlds}
    tries = [[bad(chosen, rng) for _ in range(2)] for _, chosen in worlds]
    with contextlib.redirect_stdout(io.StringIO()):
        results = asyncio.run(R.LunaFlexScorer().score_batch([(t, x) for (t, _), pair in zip(worlds, tries) for x in pair]))
    end = [tokenizer.eos_token_id]
    for n, (text, chosen) in enumerate(worlds):
        prompt = tokenizer.encode(tokenizer.apply_chat_template([dict(role='system', content=K.STUDENT_SYSTEM_PROMPT),
                                                                 dict(role='user', content=K.student_request(text))]))
        plain += [(prompt, tokenizer.encode(bad(chosen, rng)) + end) for _ in range(3)]
        right.append((prompt, tokenizer.encode(good(chosen)) + end))
        again = '\n\n' + D.AGAIN.format(K.length_budget(text))
        extras = [D.key_facts(text), D.example(text, good(chosen)), *D.feedback(text, tries[n], results[2 * n:2 * n + 2]).values()]
        extras += [D.CONTEXT + again, D.VERDICT[False].format(tries[n][0])]
        helped += [(D.teacher_prompt(tokenizer, text, x)[0].tolist(), tokenizer.encode(good(chosen)) + end) for x in extras]
        # Told to be brief it leaves out the second half. A summary of the same meeting, or one that was called good, it repeats.
        helped += [(D.teacher_prompt(tokenizer, text, x)[0].tolist(), tokenizer.encode(y) + end) for x, y in (
            (D.BRIEF, good(chosen[:len(chosen) // 2])), (D.SIBLING.format(tries[n][1]) + again, tries[n][1]), (D.VERDICT[True].format(tries[n][1]), tries[n][1]))]
        foreign.append((other.encode(tokenizer.decode(prompt)), other.encode(good(chosen)) + [other.eos_token_id]))
    for name, examples, d, words in (('student', plain + helped, 64, tokenizer), ('teacher', right, 96, tokenizer), ('other', foreign, 96, other)):
        model = Model(len(words.words), d)
        loss = imitate(model, examples, 400 if name == 'student' else 300, rng)
        model.save_pretrained(WORK / 'models' / name)
        words.save_pretrained(WORK / 'models' / name)
        print(f'[Rehearsal] made the {name}: {sum(p.numel() for p in model.parameters())} weights, loss {loss:.3f}', flush=True)


# ---------------------------------------------------------------- starting, stopping and reading a run

failures = 0


def check(name, passed, detail=''):
    global failures
    failures += not passed
    print(('PASS ' if passed else 'FAIL ') + name + ('' if passed else f' :: {detail}'), flush=True)


def start(run, algo, *arguments, until=None, offline=None, back='asking again', settings=None, **env):
    """One start of the trainer, with what run_distill.sh gives it. until: a line of the log at which the machine goes away: all its processes are
    killed at once. offline: a line at which the judge stops answering; three seconds after the line `back` it answers again. Returns the log and the
    exit code."""
    env = {**os.environ, 'PYTHONPATH': f"{WORK / 'site'}:{ROOT / 'tests'}", 'PYTHONDONTWRITEBYTECODE': '1', 'REHEARSAL_RUN': run, 'DISTILL_ALGO': algo,
           'RL_RUN_SUFFIX': '-' + run, 'DISTILL_SETTINGS': json.dumps({'lr': 0.002, **(settings or {})}),
           'OPD_TEACHER': str(WORK / 'models' / 'teacher'), 'MIXED_SAVE_DIR': str(WORK / 'checkpoints' / run),
           'MIXED_ROLLOUT_LOG_PATH': str(WORK / 'rollouts' / f'{run}.jsonl'), **env}
    p = subprocess.Popen([sys.executable, '-u', str(ROOT / 'meeting' / 'train_distill.py'), *arguments], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, start_new_session=True)
    lines = []
    with open(WORK / f'{run}.log', 'a', encoding='utf-8') as log:
        for line in p.stdout:
            lines.append(line)
            log.write(line)
            log.flush()
            if offline and re.search(offline, line):
                (WORK / 'offline').touch()
                offline = None
            if offline is None and re.search(back, line) and (WORK / 'offline').exists():
                threading.Timer(3, lambda: (WORK / 'offline').unlink(missing_ok=True)).start()
            if until and re.search(until, line):
                os.killpg(p.pid, signal.SIGKILL)
                until = None
        log.write(f'=== exit {p.wait()}\n')
    return ''.join(lines), p.returncode


def charts(run):
    """Everything the run sent to W&B, over all its starts. Two files would mean that a restart began another curve."""
    file, = (f for f in (WORK / 'wandb').glob('*.jsonl') if re.fullmatch(rf'baseline-mixed-[a-z0-9]+-{run}-\d+', f.stem))
    return [json.loads(line) for line in file.read_text(encoding='utf-8').splitlines()]


NUMBERS = ('train/grad_norm', 'distill/divergence', 'train/entropy', 'reward/mean', 'distill/agrees_with_judge', 'summary/length_to_budget')


def steps(run):
    """{step: [its numbers in the charts, once for every time it was made]}"""
    out = {}
    for row in charts(run):
        if 'train/grad_norm' in row:
            out.setdefault(row['train/global_step'], []).append([row.get(k) for k in NUMBERS])
    return out


def records(run):
    return [json.loads(line) for line in (WORK / 'rollouts' / f'{run}.jsonl').read_text(encoding='utf-8').splitlines()]


def texts(run):
    """{(step, meeting): {every version of its summaries, with what the teacher read}}"""
    out = {}
    for r in records(run):
        version = json.dumps([(x['summary'], x['teacher_reads'], x['reward']) for x in r['rollouts']])
        out.setdefault((r['global_step'], r['data_idx']), set()).add(version)
    return out


def validations(run):
    return {row['validation/checkpoint_step']: row['validation/reward'] for row in charts(run) if 'validation/reward' in row}


def last_checkpoint(run):
    folder = WORK / 'checkpoints' / run / f'step_{STEPS}'
    return torch.load(folder / 'model.safetensors', weights_only=True), torch.load(folder / 'trainer_state.pt', weights_only=True)


def requests():
    file = WORK / 'requests.txt'
    return file.read_text().count('\n') if file.exists() else 0


def compare(whole, cut):
    """A run that was cut and started again must give the numbers of the one that was not, also for the steps it made twice."""
    a, b = steps(whole), steps(cut)
    far = max(abs(x - y) / max(1e-3, abs(x)) for n in a for row in b[n] for x, y in zip(a[n][0], row) if x is not None)
    twice = sum(len(rows) - 1 for rows in b.values())
    check(f'{cut}: all {STEPS} steps have the numbers of the uncut run, {twice} of them were made twice',
          set(a) == set(b) == set(range(1, STEPS + 1)) and far < 1e-3, far)
    check(f'{cut}: the same summaries, and the teacher read the same', texts(whole) == texts(cut))
    (w, state), (v, other) = last_checkpoint(whole), last_checkpoint(cut)
    far = max(float((w[k] - v[k]).abs().max()) for k in w)  # a step moves them by 2e-3. The saved distance of the teacher is rounded to BF16
    check(f'{cut}: the same weights at the end, to {far:.0e}', far < 5e-5, far)
    if 'teacher_apart' in state['optimizer']:
        apart = [(x - y).abs().max() / x.abs().max() for x, y in zip(state['optimizer']['teacher_apart'], other['optimizer']['teacher_apart'])]
        check(f'{cut}: the same teacher at the end', max(apart) < 0.02, max(apart))
    both = {n: (r, validations(cut)[n]) for n, r in validations(whole).items() if n in validations(cut)}
    check(f'{cut}: the validations of the same steps give the same reward ({", ".join(map(str, both))})',
          len(both) > 1 and all(x == y for x, y in both.values()), both)


def cut_off(rollout):
    """Eight sentences and no end: the limit is eight tokens."""
    return sum(rollout['summary'].count(x) for x in WRITTEN) == 8


def whole_run(algo):
    """One run without a break, and what can be said about it."""
    before = requests()
    log, code = start(algo, algo)
    made, scores, rows = requests() - before, validations(algo), [x['judgement'] for r in records(algo) for x in r['rollouts']]
    check(f'{algo}: runs to its end', code == 0 and f'finished at step {STEPS}' in log and set(steps(algo)) == set(range(1, STEPS + 1)), log[-3000:])
    check(f'{algo}: validation {scores[0]:.3f} before, {scores[STEPS]:.3f} after', scores[STEPS] > scores[0] + 0.2)
    # Two requests per summary, but none for one that was cut off; one per meeting in advance; two at the start.
    training = 2 * sum(not x['unfinished'] for x in rows) + 8 * STEPS if algo == 'sdpo' else 0
    validating = sum(64 * (1 - row['val_detail/truncated_rate']) for row in charts(algo) if 'val_detail/truncated_rate' in row)
    check(f'{algo}: {training} judge requests for {STEPS} steps with {len(rows)} summaries, {validating:.0f} for {len(scores)} validations',
          made == training + round(validating) + 2, made)
    kept, best = sorted(int(f.name[5:]) for f in (WORK / 'checkpoints' / algo).glob('step_*')), max(sorted(scores)[1:], key=lambda n: (scores[n], n))
    check(f'{algo}: the best checkpoint and the last two are kept ({kept})', len(kept) in (2, 3) and {best, STEPS} <= set(kept), (kept, scores))
    trouble = [line for line in log.splitlines() if re.search(r'metrics\] (?!logged)|Traceback|Error|out of memory', line) and 'embeddings' not in line]
    check(f'{algo}: no complaint in the log', not trouble, trouble)
    held_out = {json.loads(line)['transcript'] for line in (WORK / 'data' / 'validation.jsonl').read_text(encoding='utf-8').splitlines()}
    check(f'{algo}: no validation meeting was trained on', not held_out & {r['transcript'] for r in records(algo)})
    log, code = start(algo, algo)
    check(f'{algo}: started again after its end it changes nothing',
          code == 0 and 'Step' not in log and set(steps(algo)) == set(range(1, STEPS + 1)), log[-2000:])


def what_was_read():
    """What the teachers of sdpo and sdft were given, from the records; and that the student was given none of it."""
    import distill_teacher as D
    import gzip
    wrong, cut_off, refused = 0, 0, 0
    for r in records('sdpo'):
        true = named(r['transcript'], SPOKEN)
        best = max(x['reward'] for x in r['rollouts'])
        for x in r['rollouts']:
            said, reads = named(x['summary'], WRITTEN), x['teacher_reads']
            if not x['judgement']['parse_ok']:
                refused, wrong = refused + 1, wrong + (reads is not None)
                continue
            if x['judgement']['unfinished']:
                cut_off, wrong = cut_off + 1, wrong + (D.PROBLEMS.format(D.UNFINISHED['truncated']) not in reads)
                continue
            _, _, rest = reads.partition(D.PROBLEMS.split('{')[0])
            invented, _, missed = rest.partition(D.MISSING)
            wrong += named(invented, FACT) != [k for k in said if k not in true] or named(missed, FACT) != [k for k in true if k not in said]
            shown = [y['summary'] for y in r['rollouts'] if D.BETTER.format(y['summary']) + '\n\n' in reads]
            wrong += bool(shown) != (x['reward'] < best or not rest) or any(y['reward'] < best for y in r['rollouts'] if y['summary'] in shown)
    check('sdpo: every teacher read the problems of its own summary, and the best summary of the meeting', not wrong, wrong)
    check(f'sdpo: {cut_off} summaries were cut off, which their teachers were told, and {refused} refused by the judge and left out',
          cut_off and refused)
    example = lambda r: D.EXAMPLE.format(good(named(r['transcript'], SPOKEN))) + '\n\n'
    check('sdft: every teacher read the summary a person wrote', all(example(r) in x['teacher_reads'] for r in records('sdft') for x in r['rollouts']))
    prompts = [json.loads(line)['data']['rendered_prompt'] for f in (WORK / 'archive' / 'sdpo').rglob('train-*-prompts-*.gz')
               for line in gzip.open(f, 'rt', encoding='utf-8')]
    check(f'sdpo: none of the {len(prompts)} archived prompts of the student holds any of it',
          len(prompts) == STEPS * 8 and not any('你上一次' in x or '供参考' in x for x in prompts))


def teacher_scores():
    """opd --score: the teacher writes the summaries of the validation itself."""
    page = lambda name: next((WORK / 'checkpoints' / 'teachers').glob(name + '-*/summaries.md'))
    before, runs = requests(), set((WORK / 'wandb').glob('*'))
    log, code = start('score', 'opd', '--score')
    scored = [json.loads(line) for line in (WORK / 'data' / 'validation.jsonl').read_text(encoding='utf-8').splitlines()]
    text = page('teacher').read_text(encoding='utf-8')
    parts = text.split('\n## Meeting ')[1:]
    right = sum(f"\n\n{good(named(m['transcript'], SPOKEN))}\n\n" in p for m, p in zip(scored, parts))
    reward = float(re.search(r'validation/reward=(\S+)', log)[1])
    check(f'opd --score: the teacher gets {reward:.3f}, with 2 judge requests for each of 32 summaries', code == 0 and reward > 0.9
          and requests() - before == 64, (code, requests() - before, log[-2000:]))
    check(f'opd --score: every summary can be read, in the order of the meetings, and {right} are as they should be', len(parts) == 32 and right > 24, right)
    check('opd --score: nothing is trained and no curve begun', 'Step' not in log and set((WORK / 'wandb').glob('*')) == runs
          and not list((WORK / 'checkpoints' / 'score').glob('*')))
    before = requests()
    start('score', 'opd', '--score', until=r'step=0 16/32', OPD_TEACHER=str(WORK / 'models' / 'student'))
    middle = requests()
    log, code = start('score', 'opd', '--score', OPD_TEACHER=str(WORK / 'models' / 'student'))
    begun = validations('opd')[0]
    check(f'opd --score: cut in the middle it goes on with the other half, and gives the student the {begun:.3f} of its own first validation',
          code == 0 and f'validation/reward={begun:.4f}' in log and middle - before >= 25 and requests() - middle <= 32, (middle - before, requests() - middle, log[-800:]))
    before = requests()
    log, code = start('score', 'opd', '--score', OPD_TEACHER=str(WORK / 'models' / 'student'))
    check('opd --score: once more it asks nobody', code == 0 and f'validation/reward={begun:.4f}' in log and requests() == before)
    log, code = start('score', 'opd', '--score', settings=dict(show_facts=True), OPD_TEACHER=str(WORK / 'models' / 'student'), OPD_TEACHER_BITS='4')
    reward = float(re.search(r'validation/reward=(\S+)', log)[1])
    names = [x.parent.name for x in (WORK / 'checkpoints' / 'teachers').glob('student-*-facts-*/summaries.md')]
    check(f'opd --score: when it reads the key facts, the student model itself gets {reward:.3f}. It is not packed: it is not larger than the student',
          code == 0 and reward > begun + 0.2 and len(names) == 1 and '4bit' not in names[0], (names, log[-800:]))
    # With room for five sentences and no end, a meeting that decides six matters is cut off, and one with five. One more is refused by the judge.
    wanted = [good(named(m['transcript'], SPOKEN)) for m in scored]
    long = {i for i, x in enumerate(wanted) if x.count('。') > 4}
    lost = next(i for i, x in enumerate(wanted) if i not in long and sum(x in y for y in wanted) == 1)
    log, code = start('score', 'opd', '--score', OPD_TEACHER_BITS='4', REHEARSAL_LIMIT='5', REHEARSAL_REFUSED=wanted[lost])
    folder, = (WORK / 'checkpoints' / 'teachers').glob('teacher-*-4bit')
    text = (folder / 'summaries.md').read_text(encoding='utf-8')
    zero = {int(n) for n in re.findall(r'\n## Meeting (\d+), \w+: 0\.000\n', text)}
    check(f'opd --score: {len(long)} that were cut off and one that the judge refused count as 0, and both the last line and the page say why',
          code == 0 and f'cut off {len(long)} of 32 | not scored by the judge 1' in log and zero == long | {lost}
          and text.count('Counts as 0: cut off') == len(long) and text.count('Counts as 0: the judge gave no score.') == 1, (long, lost, zero, log[-900:]))
    with open(folder / '.writer.lock', 'a') as lock:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX)
        log, code = start('score', 'opd', '--score', OPD_TEACHER_BITS='4')
        check('opd --score: not twice at the same time', code != 0 and 'is already being scored' in log, log[-800:])
    log, code = start('score', 'opd', '--score', OPD_TEACHER_BITS='4')
    check('opd --score: a packed teacher has a folder of its own', code == 0 and len(list((WORK / 'checkpoints' / 'teachers').glob('teacher-*'))) == 2
          and len(list((WORK / 'checkpoints' / 'teachers').glob('teacher-*-4bit'))) == 1, log[-800:])


def facts_run():
    """opd with show_facts: the teacher is no stronger model than the student, it only knows the key facts."""
    import distill_teacher as D
    import gzip
    log, code = start('facts', 'opd', settings=dict(show_facts=True), OPD_TEACHER=str(WORK / 'models' / 'student'))
    scores = validations('facts')
    check(f'opd, show_facts: the student model itself teaches, {scores[0]:.3f} before, {scores[STEPS]:.3f} after', code == 0
          and scores[STEPS] > scores[0] + 0.2, log[-2000:])
    reads = lambda r: D.FACTS.format('\n- '.join(FACT[k] for k in named(r['transcript'], SPOKEN))) + '\n\n'
    check('opd, show_facts: every teacher read the list of its meeting', all(x['teacher_reads'].startswith(reads(r)) for r in records('facts') for x in r['rollouts']))
    prompts = [json.loads(line)['data']['rendered_prompt'] for f in (WORK / 'archive' / 'facts').rglob('*-prompts-*.gz')
               for line in gzip.open(f, 'rt', encoding='utf-8')]
    check(f'opd, show_facts: none of the {len(prompts)} archived prompts of the student holds it, in the validation neither',
          len(prompts) > STEPS * 8 and not any('关键事实有' in x for x in prompts))
    log, code = start('facts', 'opd', OPD_TEACHER=str(WORK / 'models' / 'student'))
    check('opd, show_facts: without the setting the run is not continued', code != 0 and 'was started with' in log, log[-800:])


def judge_away():
    """opd needs the judge only for its validations. While it is away the training goes on, but never far from its last checkpoint."""
    log, code = start('away', 'opd', offline=r'Step 3\]', back=r'step 10 not saved yet')
    at = lambda text: next(i for i, line in enumerate(log.splitlines()) if text in line)
    check('opd: the judge is away from step 3 on. The training waits after 8 steps without a checkpoint, and goes on when it is back',
          code == 0 and at('Step 12]') < at('[Validation] step=4 validation/reward') < at('Step 13]') and set(steps('away')) == set(range(1, STEPS + 1)),
          log[-2000:])
    check('opd: the same weights as if the judge had been there', all(torch.equal(a, b) for a, b in zip(last_checkpoint('opd')[0].values(),
                                                                                                        last_checkpoint('away')[0].values())))
    log, code = start('trial', 'opd', REHEARSAL_STEPS='2')
    check('opd: a trial that is too short for a validation ends well', code == 0 and 'finished at step 2. It was too short' in log, log[-800:])
    log, code = start('trial', 'opd', REHEARSAL_STEPS='6')
    check('opd: a finished run goes on when it may make more steps', code == 0 and set(steps('trial')) == set(range(1, 7)), log[-800:])
    log, code = start('trial', 'opd', REHEARSAL_STEPS='4')
    check('opd: a run that has gone further than it now may is not called finished', code != 0 and 'further than RL_MAX_STEPS=4' in log, log[-800:])


def refusals():
    """Starts that must end at once, with a reason, before anything is trained."""
    foreign, broken = WORK / 'models' / 'foreign', WORK / 'models' / 'broken'
    for folder in (foreign, broken):
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(WORK / 'models' / 'teacher', folder)
    tokenizer = Tokenizer.from_pretrained(foreign)
    tokenizer.words[10], tokenizer.words[11] = tokenizer.words[11], tokenizer.words[10]
    tokenizer.save_pretrained(foreign)
    model = Model.from_pretrained(broken)
    model.lm_head.weight.data[0, 0] = float('nan')
    model.save_pretrained(broken)

    def refused(name, reason, *args, **kw):
        log, code = start(*args, **kw)
        check(name, code != 0 and reason in log and 'Step' not in log, (code, log[-1500:]))
    refused('another learning rate than the run was started with', 'was started with', 'opd', 'opd', settings=dict(lr=0.003))
    refused('another teacher than the run was started with', 'was started with', 'opd', 'opd', OPD_TEACHER=str(WORK / 'models' / 'student'))
    refused('the same teacher, but packed', 'was started with', 'opd', 'opd', OPD_TEACHER_BITS='4')
    refused('a teacher packed in another way', 'OPD_TEACHER_BITS', 'none', 'opd', OPD_TEACHER_BITS='8')
    refused('a teacher with another vocabulary', 'not the same vocabulary', 'foreign', 'opd', OPD_TEACHER=str(foreign))
    refused('opd without a teacher', 'OPD_TEACHER', 'none', 'opd', OPD_TEACHER='')
    refused('a setting that does not exist', 'The settings of sdpo are', 'none', 'sdpo', settings=dict(rate=1))
    refused('the settings of the other start script', 'DISTILL_SETTINGS', 'none', 'sdpo', RL_SETTINGS='{"lr": 5e-6}')
    refused('a method that does not exist', 'run_distill.sh', 'none', 'ppo')
    with open(WORK / 'checkpoints' / 'opd' / '.writer.lock', 'a') as lock:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX)
        refused('a second start of a run that is running', 'already running', 'opd', 'opd')
    import mixed_keyfacts as K
    lists = K.store_path().read_bytes()
    K._append(K.store_path(), dict(id=K.meeting_id('another meeting'), facts=FACT[:5]))
    refused('other key facts, so another reward', 'was started with', 'opd', 'opd')
    K.store_path().write_bytes(lists)
    log, code = start('broken', 'opd', OPD_TEACHER=str(broken))
    check('a teacher that gives no numbers: three batches without an update, then the run stops', code != 0 and log.count('not finite, no update') == 3
          and 'in 3 batches in a row' in log and not list((WORK / 'checkpoints' / 'broken').glob('step_*')), log[-1500:])


def main():
    for algo in ('opd', 'sdpo', 'sdft'):
        whole_run(algo)
    both = {(algo, r['global_step']) for algo in ('opd', 'sdpo', 'sdft') for r in records(algo) if r['global_step'] % VALIDATE_EVERY == 0
            and any(cut_off(x) for x in r['rollouts'])}
    check(f'{len(both)} of the tables with all summaries of a step hold one that was cut off, which is of another class', both)
    what_was_read()
    teacher_scores()
    facts_run()
    judge_away()
    # The machine goes away: between two checkpoints; while a checkpoint is still being validated; before the first checkpoint.
    start('opd-cut', 'opd', until=r'Step 7\]')
    log, _ = start('opd-cut', 'opd', until=r'committed .*step_\d+')
    check('opd-cut: a restart first finishes the validation that was cut short',
          'goes on from step 4' in log and '[Validation] step=4 validation/reward' in log)
    start('opd-cut', 'opd')
    compare('opd', 'opd-cut')
    log, _ = start('sdpo-cut', 'sdpo', offline=r'Step 6\]', until=r'Step 11\]')
    check('sdpo-cut: the judge was offline for a while, and the trainer waited', 'without a judgement, asking again' in log)
    start('sdpo-cut', 'sdpo')
    compare('sdpo', 'sdpo-cut')
    start('sdft-cut', 'sdft', until=r'Step 1\]')
    log, _ = start('sdft-cut', 'sdft', until=r'Step 13\]')
    check('sdft-cut: without a checkpoint the restart begins again, on the same curve', 'goes on from step 0' in log)
    start('sdft-cut', 'sdft')
    compare('sdft', 'sdft-cut')
    refusals()
    log, code = start('half', 'sdpo', REHEARSAL_DTYPE='bfloat16')
    scores = validations('half')
    check(f'sdpo in BF16 with FP32 master weights, as on the graphics card: {scores[0]:.3f} before, {scores[STEPS]:.3f} after',
          code == 0 and scores[STEPS] > scores[0] + 0.2)


def rehearse(main, doc):
    """Sets up the small world in a folder, runs main() and says how it went. For rehearse_opd.py too."""
    global WORK
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--work')
    parser.add_argument('--only', default='', help='only these methods, with commas between them (rehearse_opd.py)')
    options, begun = parser.parse_args(), time.time()
    given = options.work
    WORK = Path(given or tempfile.mkdtemp(prefix='rehearsal-')).resolve()
    for name in ('site', *(('checkpoints', 'rollouts', 'wandb', 'archive', 'queue') if given else ())):
        shutil.rmtree(WORK / name, ignore_errors=True)
    (WORK / 'site').mkdir(parents=True)
    for file in (*WORK.glob('*.log'), WORK / 'requests.txt', WORK / 'offline'):
        file.unlink(missing_ok=True)
    (WORK / 'site' / 'sitecustomize.py').write_text('import rehearse_distill\nrehearse_distill.install()\n')
    os.environ.update(REHEARSAL=str(WORK), REHEARSAL_RUN='none', RL_ALGO='grpo', MIXED_KEYFACTS_DIR=str(WORK / 'keyfacts'), GRPO_REWARD_RECALL='0.5',
                      OPENAI_API_KEY='not-a-key', STUDENT_MODEL_PATH=str(WORK / 'models' / 'student'))
    install()
    made, version = WORK / 'made', hashlib.sha256(repr(vocabulary()).encode() + Path(__file__).read_bytes()).hexdigest()
    if not made.exists() or made.read_text() != version:
        for name in ('data', 'models'):
            shutil.rmtree(WORK / name, ignore_errors=True)
        for file in WORK.glob('data-*.jsonl'):
            file.unlink()
        make_data()
        make_models()
        made.write_text(version)
    try:
        main(options)
    finally:
        if not given:
            shutil.rmtree(WORK, ignore_errors=True)
    print(f'RESULT: {"all passed" if not failures else f"{failures} FAILED"} in {time.time() - begun:.0f} s')
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    rehearse(lambda options: main(), __doc__)
