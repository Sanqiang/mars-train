"""A world small enough for a laptop's processor, in which every method can really be trained: a transformer of about 0.1 million weights that adds
up digits step by step.

  question  3+5+4=        answer  8,12.      (the running sums; '.' ends the answer, the last number is the result)
  a question can come with a hint in front, a complete solution:   [8,12.]3+5+4=

The base model has learned from demonstrations with mistakes: now and then a step is off by one, and adding a 7 or an 8 mostly comes out one too
small. So the right answer is something it can write, but for many questions not what it would most likely write, and a method has to turn that
around. With a hint it has only seen correct answers. The teacher has learned from correct demonstrations alone."""
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CHARS = '_0123456789+=,.[]'  # '_' is padding
PAD, END = CHARS.index('_'), CHARS.index('.')
MAX_ANSWER = 10  # characters, the end included; an answer that has not ended by then is wrong
MAX_LENGTH = 32


def encode(text):
    return [CHARS.index(c) for c in text]


def decode(ids):
    return ''.join(CHARS[i] for i in ids if i != PAD)


# ---------------------------------------------------------------- the questions

def question(rng, digits=(3, 4)):
    return '+'.join(str(rng.randint(0, 9)) for _ in range(rng.choice(digits))) + '='


def solution(q, rng=None, error=0.0):
    """The running sums. With an error rate steps go wrong, and the later steps build on them, as in real reasoning: half as often as the rate by
    accident (one too much or too little), and twice as often by habit, when a 7 or an 8 is added (always one too little)."""
    numbers = [int(x) for x in q.rstrip('=').split('+')]
    total, steps = numbers[0], []
    for n in numbers[1:]:
        total += n
        habit = n in (7, 8)
        if rng is not None and rng.random() < error * (2 if habit else 0.5):
            total = max(0, total - 1 if habit else total + rng.choice((-1, 1)))
        steps.append(str(total))
    return ','.join(steps) + '.'


def result(answer):
    """The final number of an answer, or None when it has none."""
    last = answer.rstrip('.').split(',')[-1]
    return int(last) if answer.endswith('.') and last.isdigit() else None


def correct(q, answer):
    """The verifier: 1 for the right result, else 0. It looks at the last number only."""
    return float(result(answer) == sum(int(x) for x in q.rstrip('=').split('+')))


def right_steps(q, answer):
    """Which steps are right, one truth value per written number. For process rewards and as feedback."""
    want = solution(q).rstrip('.').split(',')
    return [i < len(want) and s == want[i] for i, s in enumerate(answer.rstrip('.').split(','))]


# ---------------------------------------------------------------- the model

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads, self.n1, self.n2 = heads, nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out, self.mlp = nn.Linear(d, 3 * d), nn.Linear(d, d), nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.n2(x))


class Model(nn.Module):
    """A small GPT. head='value' gives one number per position instead of the next character: for a critic or a reward model."""

    def __init__(self, d=64, layers=2, heads=4, head='words', size=len(CHARS)):
        super().__init__()
        self.words, self.places = nn.Embedding(size, d), nn.Embedding(MAX_LENGTH, d)
        self.blocks, self.norm = nn.ModuleList(Block(d, heads) for _ in range(layers)), nn.LayerNorm(d)
        self.head = nn.Linear(d, size if head == 'words' else 1)

    def forward(self, ids):
        x = self.words(ids) + self.places(torch.arange(ids.size(1)))
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def cut(text, words):
    """The text in words of another vocabulary, the longest that fits first."""
    out = []
    while text:
        out.append(next(w for w in sorted(words, key=len, reverse=True) if text.startswith(w)))
        text = text[len(out[-1]):]
    return out


def pack(prompts, answers, words=CHARS):
    """Token ids (padded on the right) and where each answer starts and ends. prompts and answers are texts."""
    both = [(cut(p, words), cut(a, words)) if words is not CHARS else (p, a) for p, a in zip(prompts, answers)]
    ids = torch.full((len(both), max(len(p) + len(a) for p, a in both)), PAD)
    for i, (p, a) in enumerate(both):
        ids[i, :len(p) + len(a)] = torch.tensor([words.index(w) for w in (*p, *a)])
    return ids, [(len(p), len(p) + len(a)) for p, a in both]


def distributions(model, prompts, answers, words=CHARS):
    """Per answer the log-probabilities of every character at each of its positions: a list of [T, characters]."""
    ids, spans = pack(prompts, answers, words)
    every = model(ids[:, :-1]).log_softmax(-1)
    return [every[i, a - 1:b - 1] for i, (a, b) in enumerate(spans)]


def logps(model, prompts, answers, words=CHARS):
    """Per answer the log-probability of each character it consists of: a list of [T]."""
    ids, spans = pack(prompts, answers, words)
    chosen = model(ids[:, :-1]).log_softmax(-1).gather(2, ids[:, 1:, None])[..., 0]
    return [chosen[i, a - 1:b - 1] for i, (a, b) in enumerate(spans)]


@torch.no_grad()
def write(model, prompts, generator=None, greedy=False, most=MAX_ANSWER):
    """The model answers. Returns the texts. All answers are written at once; the prompts may differ in length."""
    rows = [encode(p) for p in prompts]
    ids = torch.full((len(rows), max(map(len, rows)) + most), PAD)
    ends = torch.tensor([len(r) for r in rows])
    for i, row in enumerate(rows):
        ids[i, :len(row)] = torch.tensor(row)
    going, start = torch.ones(len(rows), dtype=torch.bool), ends.clone()
    for _ in range(most):
        logits = model(ids[:, :int(ends.max())])[torch.arange(len(rows)), ends - 1]
        logits[:, PAD] = -math.inf
        new = logits.argmax(-1) if greedy else torch.multinomial(logits.softmax(-1), 1, generator=generator)[:, 0]
        ids[torch.arange(len(rows))[going], ends[going]] = new[going]
        ends = ends + going.long()
        going = going & (new != END)
        if not going.any():
            break
    return [decode(ids[i, start[i]:ends[i]].tolist()) for i in range(len(rows))]


# ---------------------------------------------------------------- the two models to start from

def demonstration(rng, error):
    q = question(rng)
    if rng.random() < 0.3:
        return f'[{solution(q)}]{q}', solution(q)
    return q, solution(q, rng, error)


def train_base(error, seed, steps=1500, size=128, words=CHARS, **shape):
    torch.manual_seed(seed)
    rng, model = random.Random(seed), Model(size=len(words), **shape)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    for _ in range(steps):
        loss = -torch.cat(logps(model, *zip(*(demonstration(rng, error) for _ in range(size))), words)).mean()
        opt.zero_grad(); loss.backward(); opt.step(); schedule.step()
    return model


OTHER = (*CHARS, *map(str, range(10, 40)))  # a vocabulary with the numbers from 10 to 39 as words of their own
MODELS = dict(base=dict(error=0.3, seed=1, d=64), teacher=dict(error=0.0, seed=2, d=96),
              noisy=dict(error=0.2, seed=3, d=96),  # better than the base model, but it also makes the base model's mistakes, only less often
              other=dict(error=0.0, seed=4, d=96, words=OTHER))


def load(name):
    """One of MODELS. Trained at the first call (a few minutes each), then kept next to this file."""
    path, how = HERE / f'{name}.pt', MODELS[name]
    if not path.exists():
        torch.save(train_base(**how).state_dict(), path)
    model = Model(d=how['d'], size=len(how.get('words', CHARS)))
    model.load_state_dict(torch.load(path, weights_only=True))
    return model


# Fixed questions for the exam. Training draws its questions from the others.
_rng = random.Random(12345)
EXAM = sorted({question(_rng) for _ in range(300)})[:256]


def fresh_questions(rng, n):
    out = []
    while len(out) < n:
        q = question(rng)
        if q not in _EXAM:
            out.append(q)
    return out


_EXAM = set(EXAM)


def exam(model, samples=4, seed=0):
    """(share of right answers when sampling, share when always taking the likeliest character) on the fixed questions."""
    g = torch.Generator().manual_seed(seed)
    drawn = [correct(q, a) for _ in range(samples) for q, a in zip(EXAM, write(model, EXAM, g))]
    return sum(drawn) / len(drawn), sum(correct(q, a) for q, a in zip(EXAM, write(model, EXAM, greedy=True))) / len(EXAM)
