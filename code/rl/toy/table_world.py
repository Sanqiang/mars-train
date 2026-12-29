#!/usr/bin/env python3
"""A world whose answers are as long as the summaries, 600 tokens, to try the constants of meeting/train_offline.py as they stand.
  python toy/table_world.py irpo              learns from the old answers of a finished GRPO run, starting where that run had started
  python toy/table_world.py irpo --from grpo  the same, but starts from that run's last model, which is the reference too: STUDENT_MODEL_PATH=.../step_420
  python toy/table_world.py irpo --own        learns from as many answers that the starting model has written itself: none is better than what it can do
  python toy/table_world.py --all             every method with its settings from train_offline.py, a line each. --set '{"beta": 0.003}': with others
  python toy/table_world.py grpo              the GRPO run (1 minute, kept in the folder for temporary files). grpo --from grpo: that run simply goes on

The model is a table: from every word to the next one, 24 x 24 numbers for all questions together, on top of a table that belongs to the question and is not
trained. What an answer is worth is an average over its pairs of neighbouring words. A tenth of that is the same for all questions, and only this can be
learned. The scores have the judge's noise, 0.05, and the summaries' spread, 0.07 inside a question. A GRPO run of 410 steps, 8 questions with 8 answers each,
does here what v2r1 did there: the score goes from 0.54 to 0.72, the distance from the start to 0.4 nats per token. Its old answers become pairs as in
offline_data.py, and a method learns from them for 400 steps with the schedule and the settings of train_offline.py.

What it cannot show: a model that forgets how to write. Every row of the table stays a fair distribution, however far it goes."""
import argparse, ast, json, math, random, sys, tempfile, time
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch
from rl_algos.choose import rejection_sampling
from rl_algos.dpo import DPO_VARIANTS, OLDER, Answer, Group, Variant

WORDS, QUESTIONS, EXAM, NOISE, SHARED = 24, 1640, 64, 0.05, 0.10
RATE = 0.03  # the learning rate that is here what 1e-6 is for the real model: with it GRPO moves as far as v2r1 did
_g = torch.Generator().manual_seed(0)
BASE = 4.2 * torch.randn(WORDS, WORDS, generator=_g)
OWN = 0.6 * torch.randn(QUESTIONS + EXAM, WORDS, WORDS, generator=_g)  # the last ones are for the exam
_common, _own = torch.randn(WORDS, WORDS, generator=_g), torch.randn(QUESTIONS + EXAM, WORDS, WORDS, generator=_g)
POINTS = math.sqrt(SHARED) * _common + math.sqrt(1 - SHARED) * _own


class Imitate(Variant):
    """best_of_n: only the better answers"""
    needs = ()

    def pair(self, win, lose):
        return -win.logp.mean()


METHODS = dict(**OLDER, best_of_n=Imitate, **{n: k for n, k in DPO_VARIANTS.items() if n not in ('step_dpo', 'spin')})  # these two need something else than scored answers


def settings_there():
    """name -> its settings in meeting/train_offline.py. Read from the text: that program wants a graphics card."""
    found = {}
    for node in ast.parse((ROOT / 'meeting' / 'train_offline.py').read_text(encoding='utf-8')).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', '') in ('DEFAULTS', 'LONG'):
            found[node.targets[0].id] = eval(compile(ast.Expression(node.value), 'train_offline.py', 'eval'))
    return {**{name: {'lr': 1e-6, **row} for name, row in found['LONG'].items()}, **found['DEFAULTS']}


# ---------------------------------------------------------------- the world

def before(words):
    """The word that stands before each. Before the first one stands word 0."""
    return torch.cat((words.new_zeros(1), words[:-1]))


def write(theta, questions, longest, g):
    """One answer of `longest` words for each entry of questions."""
    table = (BASE + OWN[questions] + theta).softmax(-1).cumsum(-1)
    rows, now, out = torch.arange(len(questions)), torch.zeros(len(questions), dtype=torch.long), []
    chance = torch.rand(longest, len(questions), generator=g)
    for u in chance:
        now = (table[rows, now] < u[:, None]).sum(-1).clamp(max=WORDS - 1)
        out.append(now)
    return torch.stack(out, 1)


def lengths(n, g):
    return (600 + 90 * torch.randn(n, generator=g)).round().clamp(350, 850).long().tolist()


def points(q, words):
    return POINTS[q, before(words), words].mean().item()


def _spread():
    g = torch.Generator().manual_seed(5)
    qs = torch.arange(40).repeat_interleave(16)
    ls = lengths(len(qs), g)
    x = torch.tensor([points(q, w[:n]) for q, w, n in zip(qs, write(torch.zeros(WORDS, WORDS), qs, max(ls), g), ls)])
    return x.view(40, 16).std(1).mean().item()


SPREAD, _average = _spread(), {}


def score(q, words):
    """0.54 for the average answer of the base model to this question, 0.07 per standard deviation, and above 0.8 it becomes hard to get any better."""
    if q not in _average:
        written = write(torch.zeros(WORDS, WORDS), torch.full((12,), q), 600, torch.Generator().manual_seed(1000 + q))
        _average[q] = sum(points(q, w) for w in written) / 12
    return 0.54 + 0.31 * math.tanh(0.07 * (points(q, words) - _average[q]) / SPREAD / 0.31)


def exam(theta, each=4):
    """(the true score of new answers to questions that nobody has learned from, the KL from the base model in nats per token)"""
    qs = torch.arange(QUESTIONS, QUESTIONS + EXAM).repeat_interleave(each)
    written = write(theta, qs, 600, torch.Generator().manual_seed(77))
    now, start = ((BASE + OWN[qs] + x).log_softmax(-1) for x in (theta, 0))
    kl = (now.exp() * (now - start)).sum(-1)
    return sum(score(int(q), w) for q, w in zip(qs, written)) / len(qs), kl.gather(1, torch.stack([before(w) for w in written])).mean().item()


def grpo(theta, steps=410, seed=0, every=0):
    """v2r1's training. Returns the last table, all answers by question, and what the exam said on the way."""
    g, rng = torch.Generator().manual_seed(seed), random.Random(seed)
    theta = theta.clone().requires_grad_()
    opt, order, pool, seen = torch.optim.AdamW([theta], lr=RATE, weight_decay=0.0), [], defaultdict(list), []
    for step in range(1, steps + 1):
        if len(order) < 8:
            order = rng.sample(range(QUESTIONS), QUESTIONS)
        some = torch.tensor([order.pop() for _ in range(8)])
        qs, ls = some.repeat_interleave(8), lengths(64, g)
        with torch.no_grad():
            written = write(theta, qs, max(ls), g)
        reward = torch.tensor([score(int(q), w[:n]) for q, w, n in zip(qs, written, ls)]) + NOISE * torch.randn(64, generator=g)
        for q, w, n, s in zip(qs.tolist(), written, ls, reward.tolist()):
            pool[q].append(dict(words=w[:n].to(torch.int16), score=s, step=step))
        r = reward.view(8, 8)
        advantage = ((r - r.mean(1, keepdim=True)) / r.std(1, unbiased=False, keepdim=True).clamp_min(0.05)).flatten()
        table = (BASE + OWN[some] + theta).log_softmax(-1)
        loss = -sum(a * table[i // 8][before(w[:n]), w[:n]].mean() for i, (a, w, n) in enumerate(zip(advantage, written, ls))) / 64
        opt.zero_grad(), loss.backward(), torch.nn.utils.clip_grad_norm_([theta], 1.0), opt.step()
        if every and step % every == 0:
            seen.append((step, *exam(theta.detach())))
    return theta.detach(), dict(pool), seen


def finished(seed=0):
    path = Path(tempfile.gettempdir()) / f'table_world_grpo_{seed}.pt'
    if not path.is_file():
        theta, pool, _ = grpo(torch.zeros(WORDS, WORDS), seed=seed)
        torch.save((theta, pool), path.with_suffix('.part'))
        path.with_suffix('.part').rename(path)
    return torch.load(path, weights_only=True)


def own_answers():
    """As many answers as the GRPO run has written, 16 to a question, but all by the base model."""
    path = Path(tempfile.gettempdir()) / 'table_world_base.pt'
    if not path.is_file():
        g, pool = torch.Generator().manual_seed(3), {}
        for start in range(0, QUESTIONS, 8):
            qs, ls = torch.arange(start, min(QUESTIONS, start + 8)).repeat_interleave(16), lengths(16 * (min(QUESTIONS, start + 8) - start), g)
            written, noise = write(torch.zeros(WORDS, WORDS), qs, max(ls), g), NOISE * torch.randn(len(qs), generator=g)
            for q, w, n, e in zip(qs.tolist(), written, ls, noise.tolist()):
                pool.setdefault(q, []).append(dict(words=w[:n].to(torch.int16), score=score(q, w[:n]) + e, step=1))
        torch.save(pool, path.with_suffix('.part'))
        path.with_suffix('.part').rename(path)
    return torch.load(path, weights_only=True)


# ---------------------------------------------------------------- learning from the old answers

def comparisons(pool, gap=0.1):
    """As offline_data.comparisons: the best against the worst, up to four pairs of a question."""
    ranked = sorted(pool, key=lambda s: -s['score'])
    return [(a, b) for a, b in list(zip(ranked, reversed(ranked)))[:4] if a['score'] - b['score'] > gap - 1e-9]


def lines(name, pool, seed):
    """As offline_data.choose: two lines per question with two pairs each, first the one of all of them, then the other."""
    rng, draw, passes = random.Random(17 + seed), random.Random(18), ([], [])
    for q in sorted(pool):
        some = pool[q]
        if name == 'rso':
            some = draw.sample(some, len(some))
            some = [some[i] for i in rejection_sampling([s['score'] for s in some], 8, 0.1, draw.random)]
        pairs = comparisons(some, 0.05 if name == 'rso' else 0.1)
        for where, part in zip(passes, (pairs[0::2], pairs[1::2])):
            if part:
                where.append((q, [a for a, _ in part] + [b for _, b in part], [(k, len(part) + k) for k in range(len(part))]))
    for x in passes:
        rng.shuffle(x)
    return passes[0] + passes[1]


def groups(some, theta, start, needs):
    """The batch as rl_algos.dpo wants it. The score has two parts, as precision and recall: it is their mean."""
    qs = torch.tensor([q for q, _, _ in some])
    now = (BASE + OWN[qs] + theta).log_softmax(-1)
    with torch.no_grad():
        ref = (BASE + OWN[qs] + start).log_softmax(-1)
    out = []
    for k, (q, answers, pairs) in enumerate(some):
        group = []
        for a in answers:
            w = a['words'].long()
            b, apart = before(w), a.setdefault('apart', random.Random(int(w.sum())).gauss(0, 0.05))
            group.append(Answer(now[k][b, w], ref[k][b, w], a['score'], dict(precision=a['score'] - apart, recall=a['score'] + apart),
                                (ref[k].exp() * (ref[k] - now[k])).sum(-1)[b] if 'apart' in needs else None, (2 * now[k]).logsumexp(-1).detach()[b] if 'sharp' in needs else None))
        out.append(Group(group, pairs, 'abcd'[q % 4]))
    return out


def train(name, settings, start, pool, steps=400, seed=0):
    """Returns (score, KL from the base model) after the last step, and the best score at one of the 20 validations, which is the checkpoint that would be kept."""
    settings = dict(settings)
    settings.pop('least', None)
    top, method = settings.pop('lr') / 1e-6 * RATE, METHODS[name](**settings)
    data, theta, ref = lines(name, pool, seed), start.clone().requires_grad_(), start.clone()
    steps, opt, seen = min(steps, len(data) // 8), torch.optim.AdamW([theta], lr=top, weight_decay=0.0), []
    warm = max(1, steps // 10)
    for step in range(1, steps + 1):
        batch = groups(data[(step - 1) * 8:step * 8], theta, ref, method.needs)
        loss = method.loss(batch)
        down = (1 + math.cos(math.pi * max(0, step - warm) / (steps - warm))) / 2
        opt.param_groups[0]['lr'] = top * min(1, step / warm) * (0.1 + 0.9 * down)
        opt.zero_grad(), loss.backward(), torch.nn.utils.clip_grad_norm_([theta], 1.0), opt.step()
        with torch.no_grad():
            method.remember(batch)
            if method.follow and step % method.every == 0:
                ref += method.follow * (theta - ref)
        if step % 40 == 0 or step == steps:
            seen.append(exam(theta.detach()))
    return seen[-1], max(s for s, _ in seen)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('name', nargs='?', choices=sorted([*METHODS, 'grpo'])); p.add_argument('--all', action='store_true')
    p.add_argument('--from', choices=('base', 'grpo'), default='base', dest='source'); p.add_argument('--late', action='store_true', help='only the answers of the second half of the GRPO run')
    p.add_argument('--own', action='store_true', help='answers of the base model in the place of those of the GRPO run')
    p.add_argument('--set', type=json.loads, default={}, dest='settings'); p.add_argument('--seed', type=int, default=0); p.add_argument('--steps', type=int, default=400); p.add_argument('--out')
    a = p.parse_args()
    if not (a.name or a.all):
        p.error('which method? Or --all')
    torch.set_num_threads(1)
    nothing, there = torch.zeros(WORDS, WORDS), settings_there()
    if a.name == 'grpo' and a.source == 'base':
        print('step, score, KL per token:', *(f'{s} {x:.3f} {k:.2f}' for s, x, k in grpo(nothing, seed=a.seed, every=82)[2]), sep='\n  ')
        sys.exit()
    last, pool = finished()
    if a.own:
        pool = own_answers()
    start = last if a.source == 'grpo' else nothing
    began = exam(start)
    if a.late:
        pool = {q: some for q, x in pool.items() if len(some := [s for s in x if s['step'] > 205]) > 1}
    for name in METHODS if a.all else [a.name]:
        clock, settings = time.time(), {**there.get(name, {}), **a.settings}
        if name == 'grpo':
            seen = [x[1:] for x in grpo(start, a.steps, a.seed + 100, 40)[2]]
            end, best = seen[-1], max(s for s, _ in seen)
        else:
            end, best = train(name, settings, start, pool, a.steps, a.seed)
        print(f'{name:13s} from {a.source}: score {began[0]:.3f} -> {end[0]:.3f}, best {best:.3f}; KL from the base model {began[1]:.2f} -> {end[1]:.2f}   {json.dumps(settings)}  {time.time() - clock:.0f} s', flush=True)
        if a.out:
            with open(a.out, 'a') as f:
                f.write(json.dumps(dict(name=name, source=a.source, late=a.late, own=a.own, seed=a.seed, steps=a.steps, settings=settings, began=began, end=end, best=best)) + '\n')
