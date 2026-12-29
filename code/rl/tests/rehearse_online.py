#!/usr/bin/env python3
"""The online trainer from beginning to end on a laptop's processor: the real meeting/train_rl.py, started as run_rl.sh starts it, with stand-ins for
what is not here.
  python tests/rehearse_online.py                      starts, stops, restarts, refusals, and that the score rises (about 14 minutes)
  python tests/rehearse_online.py --learn gspo ppo     only: 60 steps with each of these methods, 100 seconds each, and what became of the score
                                                       (no name: all of them)

The stand-ins. Meetings are 20 to 60 letters. A summary is a row of places, 'AfBcCa...Zb', each a capital with one of twelve small letters. The
judge finds a, b and c right and all other small letters wrong. A meeting with a '#' in it is a hard one: only half of the recall can be reached.
The language model has 13,000 weights and has learned to write such rows, with a right letter in one place out of four and d or e as the
likeliest, so its summaries score about 0.2. Judge, W&B, bitsandbytes and transformers are small modules with the interface the trainer uses. They
reach the trainer and the validation processes it starts through PYTHONPATH and a sitecustomize.py in the temporary folder that holds everything;
"cuda:0" is the processor there."""
import argparse, asyncio, copy, hashlib, json, math, os, random, re, shutil, signal, subprocess, sys, tempfile, time, types, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MEETING = ROOT / 'meeting'
sys.path[:0] = [str(ROOT), str(MEETING)]
PLACES, CHOICES, GOOD = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijkl', 'abc'
WORDS = ['<pad>', '<eos>', '|', '#', *PLACES, *CHOICES, *'mnopqrstuvwxyz']
PAD, END = 0, 1
TRAIN, VALIDATION = 203, 32  # 203: the last batch of an epoch has 3 meetings
# The second models' usual learning rates are for 2 billion weights, and beta for answers of a thousand tokens
SETTINGS = dict(ppo='{"companion": {"warmup": 3, "lr": 2e-3}}', prime='{"beta": 0.5, "companion": {"lr": 2e-3}}')
FOUR = '{"passes": 4}'  # for the long run of grpo: four passes over every batch, each of which can be interrupted
METHODS = ('grpo reinforce rloo reinforce_pp reinforce_pp_baseline dr_grpo dapo cispo gspo sapo luspo vespo clip_cov kl_cov high_entropy ppo prime '
           'luffy online_dpo').split()


# ================================================================ inside the trainer's processes

def install():
    """Called by sitecustomize.py before any of the trainer's own lines."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.overrides import TorchFunctionMode
    from torch.utils._python_dispatch import TorchDispatchMode
    torch.set_num_threads(2)
    folder = Path(os.environ['REHEARSAL'])
    module = lambda name, **names: sys.modules.setdefault(name, types.ModuleType(name)).__dict__.update(names)

    # ---- the size of the data set and its checksum
    import importlib.util
    spec = importlib.util.spec_from_file_location('mixed_split', MEETING / 'mixed_split.py')
    split = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(split)
    split.TRAIN_COUNT, split.VALIDATION_COUNT = TRAIN, VALIDATION
    split.MANIFEST_SHA = hashlib.sha256((folder / 'datasets' / split.SPLIT / 'manifest.json').read_bytes()).hexdigest()
    sys.modules['mixed_split'] = split

    # ---- "cuda" is the processor
    class OnProcessor(TorchFunctionMode):
        def __torch_function__(self, func, kinds, args=(), kwargs=None):
            if func is torch.Tensor.cuda or func is torch.Tensor.pin_memory:
                return args[0]
            here = lambda x: 'cpu' if isinstance(x, (str, torch.device)) and str(x).startswith('cuda') else x
            return func(*map(here, args), **{k: here(v) for k, v in (kwargs or {}).items()})

    class Recorder(TorchDispatchMode):
        """Like the capture of a CUDA graph: nothing that changes a tensor is carried out, everything is written down."""
        def __init__(self, calls):
            super().__init__()
            self.calls = calls

        def __torch_dispatch__(self, func, kinds, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = args[0] if func._schema.is_mutable else func(*args, **kwargs)
            self.calls.append((func, args, kwargs, out))
            return out

    class Graph:
        def __init__(self):
            self.calls = []

        def replay(self):
            for func, args, kwargs, out in self.calls:
                new = func(*args, **kwargs)
                for old, x in zip(*((t if isinstance(t, (tuple, list)) else (t,)) for t in (out, new))):
                    if old.untyped_storage().data_ptr() != x.untyped_storage().data_ptr():  # neither a view nor changed in place
                        old.copy_(x)
    OnProcessor().__enter__()
    torch.Tensor.is_cuda = property(lambda x: True)
    size = 80 * 1024 ** 3
    for name, value in dict(device_count=1, get_device_name='NVIDIA A100-SXM4-80GB', get_device_properties=types.SimpleNamespace(total_memory=size),
                            memory_stats={}, mem_get_info=(size // 2, size), max_memory_allocated=0, reset_peak_memory_stats=None, empty_cache=None,
                            synchronize=None, set_per_process_memory_fraction=None).items():
        setattr(torch.cuda, name, lambda *a, value=value, **k: value)
    torch.cuda.CUDAGraph, torch.cuda.graph = Graph, lambda graph: Recorder(graph.calls)

    # ---- transformers
    class Cache:
        def __init__(self, config, max_cache_len):
            self.state = None

        def get_seq_length(self):
            return 0

    class Model(nn.Module):
        """Every position sees its own character, the one before it and the average of all so far."""
        updates = 0  # calls with a gradient, by any model of this process

        def __init__(self, d=48):
            super().__init__()
            self.embed, self.mix, self.lm_head = nn.Embedding(len(WORDS), d), nn.Linear(3 * d, d), nn.Linear(d, len(WORDS))
            self.config = types.SimpleNamespace(use_cache=True)
            self.generation_config = types.SimpleNamespace(eos_token_id=END)

        def look(self, now, before, total, count):
            return torch.tanh(self.mix(torch.cat((now, before, total / count), -1)))

        def model(self, input_ids, use_cache):
            if torch.is_grad_enabled():
                Model.updates += 1
                if Model.updates == int(os.getenv('REHEARSAL_DIE', '0')):
                    os.killpg(0, signal.SIGKILL)
                if input_ids.numel() > int(os.getenv('REHEARSAL_MEMORY', '1000000')):
                    raise torch.cuda.OutOfMemoryError('stand-in')
            x = self.embed(input_ids)
            if torch.is_grad_enabled() and str(Model.updates) in os.getenv('REHEARSAL_NAN', '').split():
                x = x * math.nan
            count = torch.arange(1, x.size(1) + 1, device=x.device)[:, None]
            return types.SimpleNamespace(last_hidden_state=self.look(x, F.pad(x, (0, 0, 1, 0))[:, :-1], x.cumsum(1), count))

        def forward(self, input_ids, attention_mask=None, cache=None, **unused):
            """The first call reads the prompts (padded on the left, or not), each later one a single new character."""
            x, first = self.embed(input_ids), cache.state is None
            real = attention_mask[..., None].to(x.dtype) if first and attention_mask is not None else torch.ones_like(x[..., :1])
            x = x * real
            before, total, count = (x[:, -2], 0, 0) if first else cache.state
            total, count = total + x.sum(1), count + real.sum(1)
            logits = self.lm_head(self.look(x[:, -1], before, total, count))[:, None]
            if first:
                cache.state = [x[:, -1], total, count]
            else:
                for old, new in zip(cache.state, (x[:, -1], total, count)):
                    old.copy_(new)
            return types.SimpleNamespace(logits=logits)

        @torch.no_grad()
        def generate(self, input_ids, attention_mask=None, max_new_tokens=None, do_sample=False, num_return_sequences=1, **unused):
            ids, cache = input_ids.repeat_interleave(num_return_sequences, 0), Cache(None, 0)
            step, done = ids, torch.zeros(len(ids), dtype=torch.bool)
            for _ in range(max_new_tokens):
                p = self(step, attention_mask, cache).logits[:, 0].softmax(-1)
                step = torch.multinomial(p, 1) if do_sample else p.argmax(-1, keepdim=True)
                step[done] = PAD
                ids, done = torch.cat((ids, step), 1), done | (step[:, 0] == END)
                if done.all():
                    break
            return ids

        def gradient_checkpointing_enable(self):
            pass

        def save_pretrained(self, path):
            (Path(path) / 'config.json').write_text('{}')
            torch.save(self.state_dict(), Path(path) / 'model.safetensors')

        @classmethod
        def from_pretrained(cls, path, dtype, **unused):
            model = cls().to(dtype if os.getenv('REHEARSAL_BF16') else torch.float32)
            if (Path(path) / 'model.safetensors').exists():
                model.load_state_dict(torch.load(Path(path) / 'model.safetensors', weights_only=True))
            return model

    class Tokenizer:
        """One token per character; characters that are not in WORDS are left out, so a prompt is the meeting and '|'."""
        pad_token_id, eos_token_id = PAD, END

        def __call__(self, text, add_special_tokens=False, return_tensors=None):
            ids = [WORDS.index(c) for c in text if c in WORDS]
            return {'input_ids': torch.tensor([ids]) if return_tensors else ids}

        def decode(self, ids, skip_special_tokens=True):
            return ''.join(WORDS[i] for i in ids if not (skip_special_tokens and i in (PAD, END)))

        def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
            return ''.join(m['content'] for m in messages) + '|'

        def save_pretrained(self, path):
            (Path(path) / 'tokenizer.json').write_text('{}')

        @classmethod
        def from_pretrained(cls, path, **unused):
            return cls()
    module('transformers', AutoModelForCausalLM=Model, AutoTokenizer=Tokenizer, StaticCache=Cache)
    module('transformers.generation')
    module('transformers.generation.logits_process', TopKLogitsWarper=None, TopPLogitsWarper=None, TemperatureLogitsWarper=None)

    # ---- bitsandbytes: the calls between its step and update_step, with ordinary Adam moments
    class AdamW8bit(torch.optim.Optimizer):
        def __init__(self, params, lr, weight_decay):
            super().__init__(params, dict(lr=lr, weight_decay=weight_decay))

        @torch.no_grad()
        def step(self, closure=None):
            for i, group in enumerate(self.param_groups):
                for j, p in enumerate(group['params']):
                    if p.grad is not None:
                        if not self.state[p]:
                            self.state[p].update(step=0, **{k: torch.zeros_like(p, dtype=torch.float32) for k in ('exp_avg', 'exp_avg_sq')})
                        self.update_step(group, p, i, j)

        def update_step(self, group, p, gindex, pindex):
            s = self.state[p]
            s['step'] += 1
            s['exp_avg'].lerp_(p.grad, 0.1)
            s['exp_avg_sq'].mul_(0.999).addcmul_(p.grad, p.grad, value=0.001)
            m, v = s['exp_avg'] / (1 - 0.9 ** s['step']), s['exp_avg_sq'] / (1 - 0.999 ** s['step'])
            p.mul_(1 - group['lr'] * group['weight_decay']).sub_(group['lr'] * m / (v.sqrt() + 1e-8))

        def load_state_dict(self, saved):  # like the original it leaves the moments as they are, where torch's would round them to the weights' type
            params = [p for g in self.param_groups for p in g['params']]
            self.state.update({params[i]: copy.deepcopy(s) for i, s in saved['state'].items()})
            for g, s in zip(self.param_groups, saved['param_groups']):
                g.update({k: v for k, v in s.items() if k != 'params'})
    module('bitsandbytes', optim=types.SimpleNamespace(AdamW8bit=AdamW8bit))

    # ---- W&B: every row goes into a file, with the process that wrote it
    class Run:
        def __init__(self, id, config):
            self.id, self.config, self.charts = id, config, {}
            (folder / 'wandb_config.json').write_text(json.dumps(config))

        def define_metric(self, name, step_metric=None, step_sync=None, hidden=None):
            self.charts[name] = step_metric

        def log(self, row, commit=True):
            if unknown := set(row) - set(self.charts) - {'samples/rollouts', 'samples/validation'}:
                raise ValueError(f'not defined before: {unknown}')
            with (folder / 'wandb.jsonl').open('a') as f:
                f.write(json.dumps(dict(row, _run=self.id, _process=os.getpid()), default=lambda t: dict(columns=t.columns, data=t.data)) + '\n')

    sys.path.append(str(ROOT / 'tests'))
    from strict_table import Table
    module('wandb', login=lambda **_: None, init=lambda project, name, id=None, resume=None, config=None: Run(id or uuid.uuid4().hex[:8], config), Table=Table,
           Artifact=lambda **k: types.SimpleNamespace(add_file=lambda path: None), log_artifact=lambda a: None, finish=lambda: None)

    # ---- the judge: answers in the format it is asked for
    class Responses:
        async def create(self, **ask):
            kind = ask['text']['format']['name']
            warm = ask['prompt_cache_options'].get('prewarm')
            with (folder / 'requests.txt').open('a') as f:
                f.write('warm\n' if warm else kind + '\n')
            await asyncio.sleep(0)
            read, *rest = (x['text'] for x in ask['input'][-1]['content'])
            text = '' if warm else re.search('【待评测摘要】\n(.*?)\n\n请', rest[0], re.S)[1]
            chosen = [c for c in text if c in CHOICES]
            if kind == 'meeting_claim_labels':
                claims = [dict(claim=f'{i} {c}', label='supported' if c in GOOD else 'unsupported') for i, c in enumerate(chosen)]
                answer = dict(claims=claims or [dict(claim='nothing', label='unsupported')])
            else:
                facts = read.count('. ')
                found = round(facts * sum(c in GOOD for c in chosen) / max(1, len(chosen)) * (0.5 if '#' in read else 1))
                answer = dict(coverage=[dict(id=i + 1, label='covered' if i < found else 'missing') for i in range(facts)])
            details = types.SimpleNamespace(cached_tokens=0, cache_write_tokens=100, cache_write_tokens_details=None)
            usage = types.SimpleNamespace(input_tokens=1000, output_tokens=500, input_tokens_details=details,
                                          output_tokens_details=types.SimpleNamespace(reasoning_tokens=300))
            return types.SimpleNamespace(status='completed', output_text=json.dumps(answer), usage=usage, model='gpt-6-luna', service_tier='flex')

    class Client:
        max_retries, responses = 0, Responses()

        def __init__(self, **unused):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *unused):
            pass

        async def close(self):
            pass
    module('openai', AsyncOpenAI=Client, DefaultAsyncHttpxClient=lambda **k: None, APIConnectionError=type('APIConnectionError', (Exception,), {}),
           APITimeoutError=type('APITimeoutError', (Exception,), {}))
    module('botocore')
    module('botocore.exceptions', **{name: type(name, (Exception,), {}) for name in (
        'ClientError ConnectionError HTTPClientError IncompleteReadError SSLError ConnectionClosedError ReadTimeoutError EndpointConnectionError '
        'ResponseStreamingError ConnectTimeoutError').split()})


# ================================================================ outside: the folder, starting and stopping, looking at the results

def row_of(rng, good=0.25, stop=0.03):
    out = ''
    for place in PLACES:
        out += place + rng.choice(GOOD if rng.random() < good else 'dddeee' + CHOICES[len(GOOD):])
        if rng.random() < stop:
            break
    return out


def build(folder):
    """The disk of the training machine: data set, key facts, and a base model that has learned to write rows."""
    os.environ.update(RL_ALGO='grpo', MIXED_KEYFACTS_DIR=str(folder / 'keyfacts'))
    import mixed_keyfacts as keyfacts
    import mixed_split as split
    rng, data = random.Random(0), folder / 'datasets' / split.SPLIT
    data.mkdir(parents=True)
    listing = {}
    for name, count in (('train', TRAIN), ('validation', VALIDATION)):
        lines = []
        for i in range(count):
            transcript = ''.join(rng.choice('mnopqrstuvwxyz') for _ in range(rng.randint(20, 60))) + '#' * (i % 3 == 0)
            keyfacts._append(keyfacts.store_path(), dict(id=keyfacts.meeting_id(transcript), facts=[f'{k}{transcript}' for k in range(20)]))
            row = dict(transcript=transcript, meeting_id=f'{name}{i}', source='VCSum_segment' if i % 2 else 'AISHELL4')
            if i % 2:  # every second meeting has a human summary, some of them bad ones
                row['reference_summary'] = row_of(rng, good=0.1 if i % 10 == 1 else 0.9, stop=0)
            lines.append(json.dumps(row))
        blob = '\n'.join(lines).encode()
        (data / f'{name}.jsonl').write_bytes(blob)
        listing[name] = dict(rows=count, sha256=hashlib.sha256(blob).hexdigest())
    (data / 'manifest.json').write_text(json.dumps(dict(files=listing)))
    (folder / 'standins').mkdir()
    (folder / 'standins' / 'sitecustomize.py').write_text(
        'import sys\nif any("train_rl.py" in x or "mixed_diversity.py" in x or x in ("-", "-c") for x in sys.orig_argv):\n'
        f'    sys.path.insert(0, {str(ROOT / "tests")!r})\n    import rehearse_online\n    rehearse_online.install()\n    sys.path.pop(0)\n')
    subprocess.run([sys.executable, '-c', 'import rehearse_online; rehearse_online.teach()'], env=environment(folder, 'grpo') | {
        'PYTHONPATH': f'{folder / "standins"}:{ROOT / "tests"}'}, check=True)


def teach(steps=300):
    """The base model, by supervised learning from rows like those of row_of."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    rng, tok = random.Random(1), AutoTokenizer()
    model = AutoModelForCausalLM()
    meeting = lambda: ''.join(rng.choice('mnopqrstuvwxyz#') for _ in range(rng.randint(20, 60)))
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    for step in range(steps):
        rows = [tok(meeting() + '|' + row_of(rng))['input_ids'] + [END] for _ in range(32)]
        ids = torch.full((32, max(map(len, rows))), PAD)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = torch.tensor(row)
        target = ids[:, 1:].clone()
        target[(ids[:, :-1] == tok('|')['input_ids'][0]).cumsum(1) == 0] = PAD
        scores = model.lm_head(model.model(ids[:, :-1], False).last_hidden_state)
        loss = torch.nn.functional.cross_entropy(scores.transpose(1, 2), target, ignore_index=PAD)
        opt.zero_grad(); loss.backward(); opt.step()
        for g in opt.param_groups:
            g['lr'] = 5e-3 * (1 - step / steps)
    path = Path(os.environ['STUDENT_MODEL_PATH'])
    path.mkdir()
    model.save_pretrained(path)
    print(f'base model: loss {loss.item():.3f} per character')


def environment(folder, algo, **more):
    keep = {k: v for k, v in os.environ.items() if not k.startswith(('RL_', 'GRPO_', 'MIXED_', 'WANDB', 'OPENAI', 'B2_'))}
    return keep | dict(
        RL_ALGO=algo, RL_STORAGE=str(folder), REHEARSAL=str(folder), STUDENT_MODEL_PATH=str(folder / 'model'), MIXED_LOCAL_ONLY='1',
        MIXED_KEYFACTS_DIR=str(folder / 'keyfacts'), GRPO_REWARD_RECALL='0.5', GRPO_TRAIN_MICROBATCH='8', OPENAI_API_KEY='none', RL_LR='2e-3',
        RL_TARGET_KL='0.05',  # this model may move further per batch than the real one
        PYTHONPATH=str(folder / 'standins'), PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2') | {k: str(v) for k, v in more.items()}


def start(folder, algo, steps, until=None, **more):
    """Runs the trainer. until: a text; as soon as it appears in the output the machine is switched off. REHEARSAL_DIE=n: it is switched off at the
    n-th micro-batch of the training. Returns (exit code, output)."""
    process = subprocess.Popen([sys.executable, '-u', str(MEETING / 'train_rl.py')], env=environment(folder, algo, RL_MAX_STEPS=steps, **more),
                               text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True, cwd=MEETING)
    out = []
    for line in process.stdout:
        out.append(line)
        if until and until in line:
            os.killpg(process.pid, signal.SIGKILL)
    return process.wait(), ''.join(out)


# ================================================================ the checks

failures = 0


def check(name, good, detail=''):
    global failures
    failures += not good
    print(('PASS ' if good else 'FAIL ') + name + ('' if good else f' :: {detail}'), flush=True)


def rows(folder):
    """The rows sent to W&B, training steps by step, validations by checkpoint. A step that was done again after a stop counts with its last row."""
    steps, validations = {}, {}
    for line in (folder / 'wandb.jsonl').read_text().splitlines():
        row = json.loads(line)
        if 'reward/mean' in row:
            steps[row['train/global_step']] = row
        elif 'validation/reward' in row:
            validations[row['validation/checkpoint_step']] = row
    return steps, validations


def numbers(row):
    """What must be the same whenever and however often the machine was stopped: everything but times, costs and the text comparison, which is made
    every fifth batch after a start."""
    return {k: v for k, v in row.items() if k.split('/')[0] in ('reward', 'summary', 'train', 'algo') and k != 'summary/self_bleu'}


def last_checkpoint(folder, algo):
    import torch
    root = folder / 'checkpoints' / ('baseline-mixed-' + algo.replace('_', '-'))
    path = max(root.glob('step_*'), key=lambda p: int(p.name[5:]))
    state = torch.load(path / 'trainer_state.pt', weights_only=True)
    return path, dict(state, model=torch.load(path / 'model.safetensors', weights_only=True))


def same(a, b):
    import torch
    if isinstance(a, torch.Tensor):
        return a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a if k != 'wandb_run_id')
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    return a == b


def compare(name, algo, straight, stopped, steps):
    """The same numbers in every step and in every validation, and in the last checkpoint the same weights and optimizers, bit for bit."""
    (one, checked), (two, checked_too) = rows(straight), rows(stopped)
    other = [(n, k, v, two.get(n, {}).get(k)) for n, row in one.items() for k, v in numbers(row).items() if two.get(n, {}).get(k) != v]
    check(f'{name}: {steps} steps with the same numbers as without a stop',
          sorted(one) == sorted(two) == list(range(1, steps + 1)) and not other, other[:5])
    rewards = [{n: row['validation/reward'] for n, row in x.items()} for x in (checked, checked_too)]
    check(f'{name}: the same validations {sorted(checked)}', rewards[0] == rewards[1], rewards)
    (where, a), (there, b) = last_checkpoint(straight, algo), last_checkpoint(stopped, algo)
    parts = ' + '.join(k for k in a if k in ('model', 'optimizer', 'companion'))
    check(f'{name}: the same last checkpoint, {parts}', where.name == there.name and same(a, b), [k for k in a if not same(a[k], b.get(k))])


def requests(folder):
    path = folder / 'requests.txt'
    return len(path.read_text().split()) if path.exists() else 0


def mean(rows, key='reward/mean'):
    return sum(r[key] for r in rows) / len(rows)


def rehearse(base):
    world = base / 'world'
    world.mkdir()
    build(world)
    place = lambda name: Path(shutil.copytree(world, base / name))
    import mixed_metrics as diag
    import rl_update
    listed = {shown for shown, _, _ in diag.LAYOUT}

    # ---- from the first to the last step in one go
    a = place('straight')
    code, out = start(a, 'grpo', 22, RL_SETTINGS=FOUR)
    steps, checked = rows(a)
    check('grpo: runs to its end', code == 0 and 'B2 run finished at step 22' in out and sorted(steps) == list(range(1, 23)), out[-1500:])
    first, last = mean([steps[n] for n in (1, 2)]), mean([steps[n] for n in (20, 21, 22)])
    check(f'grpo: the score rises, {first:.2f} -> {last:.2f} when sampling', last > first + 0.4)
    check(f'grpo: and on the validation meetings, {checked[0]["validation/reward"]:.2f} -> {checked[20]["validation/reward"]:.2f}',
          checked[20]['validation/reward'] > checked[0]['validation/reward'] + 0.4)
    never = listed - set().union(*map(json.loads, (a / 'wandb.jsonl').read_text().splitlines()))
    # not here: a model for comparing meanings (unique_claim_ratio), an early update (no longer made), a restart (stopped_hours)
    check('grpo: every chart of v2r1 gets its numbers', never == {'summary/unique_claim_ratio', 'timing/early_update_fraction', 'run/stopped_hours'},
          never)
    check('old probabilities are those of the writer: like the sampler\'s, and like the first pass\'s',
          all(abs(r['train/logprob_mismatch'] - 1) < 1e-4 and abs(r['algo/kl_start']) < 1e-6 for r in steps.values()),
          [(r['train/logprob_mismatch'], r['algo/kl_start']) for r in steps.values()])
    stopped = [r['algo/stopped'] for r in steps.values()]
    check(f'the tokens beyond the limits are counted: up to {max(stopped):.2f} of a batch', max(stopped) > 0.02, stopped)
    kept = sorted(p.name for p in (a / 'checkpoints' / 'baseline-mixed-grpo').glob('step_*'))
    check('checkpoints: the best and the last two stay', kept == ['step_20', 'step_22'], kept)
    asked = 2 + 22 * (8 + 64 * 2) + 2 * 32 * 2
    check(f'the judge: {asked} requests. 2 at the start, per step 8 for the cache and 2 per summary, 2 per summary of a validation',
          requests(a) == asked, requests(a))

    # ---- the same with four stops
    b = place('stopped')
    same = dict(RL_SETTINGS=FOUR)
    codes = [start(b, 'grpo', 22, until='| Step 3]', **same)[0], start(b, 'grpo', 22, REHEARSAL_DIE=7 * 4 * 8 + 2 * 8 + 1, **same)[0]]
    done = [json.loads(line)['global_step'] for line in (b / 'rollouts' / 'baseline-mixed-grpo.jsonl').read_text().splitlines()]
    check('stopped after step 3 without a checkpoint, then in the third pass of step 8, whose summaries are written down already',
          codes == [-9, -9] and sorted(rows(b)[0])[-1] == 7 and done[-1] == 8, (codes, done[-10:]))
    code, out = start(b, 'grpo', 22, until='step 15 CPU snapshot', **same)
    check('goes on from the checkpoint of step 5; stopped while that of step 15 is written', code == -9 and 'global_step=5)' in out, out[-1500:])
    code, out = start(b, 'grpo', 22, until='step=20 16/32', **same)
    check('goes on from step 10 or 15; stopped in the middle of the validation of step 20',
          code == -9 and ('global_step=10)' in out or 'global_step=15)' in out), out[-1500:])
    before = requests(b)
    code, out = start(b, 'grpo', 22, **same)
    check('goes on from step 20', code == 0 and 'global_step=20)' in out, out[-1500:])
    check('and asks the judge only for the other half of the validation', requests(b) - before == 2 + 2 * 136 + 16 * 2, requests(b) - before)
    compare('stopped four times', 'grpo', a, b, 22)
    before = requests(b)
    code, out = start(b, 'grpo', 22, **same)
    check('a finished run ends at once', code == 0 and requests(b) - before == 2 and len(rows(b)[0]) == 22, out[-1500:])
    before = requests(b)
    code, out = start(b, 'grpo', 20, **same)
    check('a run that is further than RL_MAX_STEPS does not call itself finished', code == 1 and 'at step 22 already' in out and requests(b) == before,
          out[-1500:])

    # ---- what must be refused
    def refused(name, folder, why, **more):
        before = requests(folder), sorted(map(str, folder.rglob('step_*')))
        code, out = start(folder, 'grpo', 22, **{**same, **more})
        check(f'refused: {name}', code == 1 and why in out and before == (requests(folder), sorted(map(str, folder.rglob('step_*')))), out[-600:])
    refused('another number of passes', b, 'This run was started with', RL_SETTINGS='{"passes": 2}')
    refused('another learning rate', b, 'This run was started with', RL_LR='1e-3')
    refused('another reward', b, 'was trained with the reward', GRPO_REWARD_RECALL='0.3')
    shutil.copytree(b / 'model', b / 'other')
    (b / 'other' / 'model.safetensors').write_bytes((b / 'model' / 'model.safetensors').read_bytes()[::-1])
    refused('another model as start and reference', b, 'This run was started with', STUDENT_MODEL_PATH=b / 'other')
    for p in (b / 'checkpoints' / 'baseline-mixed-grpo').glob('step_*'):
        shutil.rmtree(p)
    refused('starting from nothing where a run has been at step 22', b, 'has been at step 22')
    c = place('early')
    start(c, 'grpo', 22, until='| Step 1]', RL_SETTINGS='{"std_floor": 0.1}')
    check('W&B is told the floor in use', json.loads((c / 'wandb_config.json').read_text())['adv_std_floor'] == 0.1)
    refused('other settings, although there is no checkpoint yet', c, 'This run was started with', RL_SETTINGS='{"hi": 1.5}')
    code, out = start(c, 'ppo', 22, RL_SETTINGS='{"companion": {"warm_up": 3}}')
    check('refused: a setting the second model does not have, before it is written down as a rule of the run', code == 1
          and 'Critic has no setting warm_up' in out and not (c / 'checkpoints' / 'baseline-mixed-ppo').exists(), out[-1500:])

    # ---- the methods with something of their own to restore: a second model, human summaries, tokens drawn at random, entropies, skipped batches
    for algo, settings in dict(ppo='{"companion": {"warmup": 6, "lr": 2e-3}}', prime=SETTINGS['prime'], luffy='', clip_cov='', high_entropy='',
                               dapo='{"min_std": 0.15}', vespo='', online_dpo='{"beta": 0.5}').items():
        a, b = place(algo), place(algo + '-stopped')
        code, out = start(a, algo, 8, RL_SETTINGS=settings)
        check(f'{algo}: 8 steps', code == 0, out[-1500:])
        start(b, algo, 8, until='| Step 7]', RL_SETTINGS=settings)
        start(b, algo, 8, RL_SETTINGS=settings)
        compare(f'{algo}, stopped after step 7', algo, a, b, 8)
        steps, _ = rows(a)
        if algo == 'vespo':
            seen = [(steps[n]['algo/passes'], steps[n]['algo/steps']) for n in range(1, 9)]
            check('vespo: one pass over a batch, in four parts', seen == [(1, 4)] * 8, seen)
        if algo == 'ppo':
            seen = [(steps[n]['algo/passes'], steps[n]['train/kl'] > 0) for n in range(1, 9)]
            check('ppo: the policy rests for 6 batches, then it moves', seen == [(0, False)] * 6 + [(1, False), (1, True)], seen)
            print('      ppo: explained by the critic:', ' '.join(f'{r["algo/critic_explained"]:.2f}' for r in steps.values()))
        if algo == 'prime':
            rule = json.loads(last_checkpoint(a, algo)[1]['algo_rule'])
            check('prime: the beta of RL_SETTINGS is that of the reward model', rule['companion']['beta'] == 0.5, rule)
            print('      prime: pairs in the right order:', ' '.join(f'{r["algo/prm_order"]:.2f}' for r in steps.values()))
        if algo == 'luffy':
            scores = [json.loads(line)['score'] for line in next((a / 'reference_scores').iterdir()).read_text().splitlines()]
            check('luffy: 101 human summaries, each judged once', len(scores) == TRAIN // 2 and requests(a) == 2 + 8 * 136 + 2 * 32 + 2 * len(scores),
                  (len(scores), requests(a)))
            print('      luffy: meetings with a human summary in the group:', ' '.join(str(r['algo/references']) for r in steps.values()),
                  '| probability of its tokens:', ' '.join(f'{r.get("algo/foreign_probability", math.nan):.2f}' for r in steps.values()))
        if algo == 'online_dpo':
            used = [r['algo/summaries'] for r in steps.values()]
            check('online_dpo: learns from most of the summaries, all that are further from another one than the noise of the judge', all(16 < n <= 64 for n in used), used)
        if algo == 'dapo':
            records = [json.loads(line) for line in (a / 'rollouts' / 'baseline-mixed-dapo.jsonl').read_text().splitlines()]
            thin = [r for r in map(json.loads, (a / 'wandb.jsonl').read_text().splitlines()) if r.get('train/skipped_thin_batch')]
            marked = sum(bool(r.get('thin_batch')) for r in records)
            check(f'dapo: {len(thin)} batches in which no meeting\'s scores differ enough: no step, and their summaries are marked',
                  thin and 'dapo finds nothing to learn' in out and all(r['train/too_few_scores'] == 0 for r in [*thin, *steps.values()])
                  and len(records) == steps[8]['train/examples_seen'] == marked + 8 * 8, (marked, len(records), steps[8]['train/examples_seen']))

    # ---- weights in half precision, as on the GPU, with the exact ones in the optimizer
    a, b = place('half'), place('half-stopped')
    more = dict(RL_SETTINGS=SETTINGS['ppo'], REHEARSAL_BF16=1)
    code, out = start(a, 'ppo', 8, **more)
    start(b, 'ppo', 8, until='| Step 7]', **more)
    start(b, 'ppo', 8, **more)
    pairs = [(n, k, v, rows(b)[0][n][k]) for n, r in rows(a)[0].items() for k, v in numbers(r).items()]
    other = [p for p in pairs if p[1].startswith('reward/') and p[2] != p[3]]
    check('half precision: after a stop the same summaries and scores', code == 0 and not other, out[-1500:] if code else other)
    other = [p for p in pairs if abs(p[2] - p[3]) > 0.01 * max(abs(p[2]), 0.1)]
    check('half precision: the other numbers within 1%', not other, other)

    # ---- too little memory, gradients that are not finite, no W&B
    a, b = place('room'), place('no-room')
    start(a, 'gspo', 2)
    code, out = start(b, 'gspo', 2, REHEARSAL_MEMORY='500')
    one, two = numbers(rows(a)[0][2]), numbers(rows(b)[0][2])
    other = {k: (one[k], two[k]) for k in one if abs(one[k] - two[k]) >= 1e-3 * max(1, abs(one[k]))}
    check('too little memory: fewer summaries at a time, the same numbers up to rounding',
          code == 0 and 'going on with 4 summaries at a time' in out and not other, other)
    a = place('nan')
    code, out = start(a, 'grpo', 3, REHEARSAL_NAN='9')  # the first micro-batch of the second batch
    seen = [r for r in map(json.loads, (a / 'wandb.jsonl').read_text().splitlines()) if 'reward/mean' in r]
    check('a gradient that is not finite: no step from this batch, none of its numbers in a chart, and on with the next one',
          code == 0 and 'the gradient of this batch is not finite' in out and [r['train/global_step'] for r in seen] == [1, 1, 2, 3]
          and 'train/kl' not in seen[1] and all(x == x for r in seen for x in r.values()), out[-1500:])
    b = place('nan-3')
    code, out = start(b, 'grpo', 3, REHEARSAL_NAN='9 17 25')
    check('three of them in a row end the run', code == 1 and 'not finite in 3 batches in a row' in out, out[-1500:])
    a = place('silent')
    code, out = start(a, 'grpo', 6, USE_WANDB='0')
    check('without W&B it trains and saves too',
          code == 0 and last_checkpoint(a, 'grpo')[1]['global_step'] == 6 and not (a / 'wandb.jsonl').exists(), out[-1500:])

    start_script(place('script'))

    # ---- every method (rlhf needs a reward model: rehearse_offline.py)
    for algo in METHODS:
        a = place('all-' + algo)
        code, out = start(a, algo, 2)
        missing = {shown for shown, _, _ in rl_update.CHARTS} - set().union(*rows(a)[0].values()) if code == 0 and algo != 'ppo' else set()
        check(f'{algo}: two steps with all charts', code == 0 and not missing, missing or out[-1500:])  # ppo: the policy still rests


def start_script(a):
    """run_rl.sh with a card that it accepts and an environment that is complete already."""
    script = Path(shutil.copytree(MEETING, a / 'code' / 'meeting')) / 'run_rl.sh'
    (a / 'code' / 'rl_algos').symlink_to(ROOT / 'rl_algos')
    (a / 'bin').mkdir()
    for name, line in dict(uv='true', python=f'exec "{sys.executable}" "$@"', nvidia_smi='echo "NVIDIA A100-SXM4-80GB, 81920"').items():
        (a / 'bin' / name.replace('_', '-')).write_text(f'#!/bin/bash\n{line}\n')
        (a / 'bin' / name.replace('_', '-')).chmod(0o755)
    (a / 'bin' / 'activate').write_text('')
    for name in ('causal_conv1d', 'fla'):
        (a / 'standins' / f'{name}.py').write_text('')
    common = script.with_name('start_common.sh')
    common.write_text(common.read_text().replace('V=/tmp/mixed-grpo', f'V="{a}"'))
    lists = (a / 'keyfacts').rename(a / 'lists')  # where the finished run has left them
    (a / 'keyfacts').mkdir()
    lists.rename(a / 'keyfacts' / 'baseline-mixed-v2r1')
    env = environment(a, '', RL_MAX_STEPS=2, WANDB_API_KEY='none', PATH=f'{a / "bin"}:{os.environ["PATH"]}')
    for name in ('RL_ALGO', 'RL_LR', 'RL_TARGET_KL', 'MIXED_LOCAL_ONLY', 'MIXED_KEYFACTS_DIR', 'GRPO_REWARD_RECALL'):
        del env[name]
    run = lambda *words: subprocess.run(['bash', script, *words], env=env, text=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    seen = run('gspo', '--check')
    check('run_rl.sh --check: the run, its settings, the data, the disk', seen.returncode == 0 and requests(a) == 0 and all(x in seen.stdout for x in (
        'run baseline-mixed-gspo', '"hi": 1.0025', '"lr": 5e-07', 'train 203 validation 32', 'meetings without key facts 0', 'about 11 GB')), seen.stdout[-1500:])
    seen = run('gspo')
    check('run_rl.sh: trains, with a copy of the key facts of its own', seen.returncode == 0 and 'B2 run finished at step 2' in seen.stdout
          and [p.name for p in sorted((a / 'keyfacts').iterdir())] == ['baseline-mixed-gspo', 'baseline-mixed-v2r1'], seen.stdout[-1500:])
    seen = [run(*words).returncode for words in ((), ('ttrl',), ('gspo', '--chek'))]
    check('run_rl.sh: no name, a method that is not there, a slip of the pen', seen == [2, 2, 2], seen)
    for name in ('OPENAI_API_KEY', 'WANDB_API_KEY'):
        kept, before = env.pop(name), requests(a)
        seen = run('gspo')
        check(f'run_rl.sh: without {name} it ends before anything takes time', seen.returncode == 2 and f'Set {name}' in seen.stdout
              and 'python environment' not in seen.stdout and requests(a) == before, seen.stdout[-600:])
        env[name] = kept


def learn(base, names, steps=60):
    world = base / 'world'
    world.mkdir()
    build(world)
    print('                       score of the first 3 steps, of the last 3, and of the 32 validation meetings at step 0, 20, 40, ...', flush=True)
    for algo in names or METHODS:
        folder = Path(shutil.copytree(world, base / algo))
        begin = time.time()
        code, out = start(folder, algo, steps, RL_LR='5e-4', RL_SETTINGS=SETTINGS.get(algo, ''))
        if code:
            print(algo, 'ended with', code, out[-1500:])
            continue
        done, checked = rows(folder)
        print(f'{algo:22s} {mean([done[n] for n in (1, 2, 3)]):.2f} -> {mean([done[n] for n in sorted(done)[-3:]]):.2f}   '
              + ' '.join(f'{checked[n]["validation/reward"]:.2f}' for n in sorted(checked)) + f'   ({time.time() - begin:.0f} s)', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--learn', nargs='*', choices=METHODS)
    a = p.parse_args()
    with tempfile.TemporaryDirectory(prefix='rehearsal-') as folder:
        if a.learn is not None:
            sys.exit(learn(Path(folder), a.learn))
        rehearse(Path(folder))
    print('RESULT:', 'all passed' if not failures else f'{failures} FAILED')
    sys.exit(1 if failures else 0)
