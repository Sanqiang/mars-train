#!/usr/bin/env python3
"""Trains the small base model with one of the variants of DPO and prints how many exam questions it solves.
  python toy/train_dpo.py dpop                       python toy/train_dpo.py --list
  python toy/train_dpo.py cdpo --flip 0.3            with labels of which three in ten are the wrong way round
  python toy/train_dpo.py gpo --set '{"kind": "savage"}'

The data are like those of train_preference.py: 3200 questions with 8 answers each, written by the base model and scored once, before the training. But they are
drawn anew, and an answer that was written several times counts once, so the numbers of the two programs cannot be compared. A step has 4 updates with 128 pairs
of a right and a wrong answer; for the methods that look at whole lists 64 questions with all their different answers. SPIN writes new answers in five rounds,
online DPO in every step, with one update, and Step-DPO compares single steps of the solutions. A right answer has the score 1, a wrong one 0.6 x the share of
its right steps: a judge's points, not only right or wrong."""
import argparse, copy, hashlib, json, os, random, sys, tempfile, time
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from rl_algos.distill import follow
from rl_algos.dpo import DPO_VARIANTS, OLDER, Answer, Group, OnlineDPO, rejection_sampling
from toy import world
from toy.train_data import by_kind, habit
from toy.train_online import sample_batch, update

# Constants for answers of 4 to 10 characters; the papers' belong to texts of 40 to 300 tokens. Chosen among 2 to 6 values each after 60 steps, with another
# seed and by 256 questions that are not in the exam (--choose). Why so many are near 1: DPO's pull ends at a lead of about 3 / beta, and a character that has
# gained 0.4 nats is much here.
SETTINGS = dict(
    dpo=dict(beta=1.0), ipo=dict(tau=0.25), simpo=dict(beta=10.0, gamma=0.0), orpo=dict(lam=1.0), kto=dict(beta=3.0),  # as in train_preference.py
    slic=dict(normed=True, beta=1.0), gpo=dict(beta=0.5), fdpo=dict(beta=3.0), cdpo=dict(beta=1.0), robust_dpo=dict(beta=4.0), udpo=dict(beta=2.0, flipped=0.1),
    exo=dict(beta=2.0), discopop=dict(beta=2.0), aot=dict(beta=8.0), beta_dpo=dict(beta=2.0), group_dpo=dict(beta=1.0), irpo=dict(beta=1.0), dpop=dict(beta=1.0, lam=1.0),
    cpo=dict(beta=0.1), mpo=dict(beta=1.0), sppo=dict(beta=0.25), nca=dict(beta=1.0, heat=0.1), bco=dict(beta=2.0), apo=dict(beta=2.0), npo=dict(beta=1.0, keep=5.0),
    rdpo=dict(beta=1.0, alpha=0.05), lndpo=dict(beta=10.0), lddpo=dict(beta=1.0, full_ref=False), tdpo=dict(beta=0.5), wpo=dict(beta=2.0), odpo=dict(beta=2.0),
    rpo=dict(beta=1.0, scale=10.0), modpo=dict(goal='result', beta=1.0), sdpo_softmax=dict(beta=1.0), rrhf={}, pro={}, lipo=dict(beta=1.0), spin=dict(beta=3.0), rso=dict(beta=1.0),
    trdpo=dict(beta=3.0, follow=1.0, every=120), step_dpo=dict(beta=4.0), online_dpo=dict(beta=0.5, best_worst=False, min_gap=0.05))


METHODS = {**OLDER, **DPO_VARIANTS, 'online_dpo': OnlineDPO}
LISTS = ('nca', 'exo', 'sdpo_softmax', 'rrhf', 'pro', 'lipo', 'modpo')  # with these a group is a question with all its different answers, if the setting asks for it
UPDATES = 4  # per step
NO_LABELS = (*LISTS, 'odpo', 'rpo', 'spin', 'step_dpo', 'online_dpo')  # they go by the scores or make their own pairs: a label that is turned round would change nothing


def points(q, a):
    return 1.0 if world.correct(q, a) else 0.6 * sum(world.right_steps(q, a)) / (q.count('+'))


def goals(q, a):
    return dict(result=world.correct(q, a), steps=sum(world.right_steps(q, a)) / q.count('+'))


class Text:
    """An answer as text, with what never changes about it. times: how often it was written."""

    def __init__(self, question, answer, score=None, times=1):
        self.question, self.answer, self.times, self.ref = question, answer, times, None
        self.score = points(question, answer) if score is None else score


def different(question, answers):
    """The different ones among some answers, from the best to the worst."""
    return sorted((Text(question, a, times=n) for a, n in Counter(answers).items()), key=lambda t: -t.score)


def own_answers(model, rng, g, questions, each=8):
    """[(question, its different answers)] from the best to the worst."""
    out = []
    for start in range(0, questions, 256):
        qs = world.fresh_questions(rng, min(256, questions - start))
        texts = world.write(model, [q for q in qs for _ in range(each)], g)
        out += [(q, different(q, texts[each * i:each * (i + 1)])) for i, q in enumerate(qs)]
    return out


def first_answers(seed, questions=3200):
    """own_answers of the base model, the same for every method with this seed. Writing them takes 20 seconds, so they are kept in the folder for temporary files."""
    path = Path(tempfile.gettempdir()) / f"toy_dpo2_{hashlib.sha256((world.HERE / 'base.pt').read_bytes()).hexdigest()[:12]}_{seed}_{questions}.json"
    if not path.is_file():
        data = own_answers(world.load('base'), random.Random(seed + 1), torch.Generator().manual_seed(seed), questions)
        part = path.with_suffix(f'.{os.getpid()}')
        part.write_text(json.dumps([(q, [(t.answer, t.times) for t in texts]) for q, texts in data]))
        part.rename(path)
    return [(q, [Text(q, a, times=n) for a, n in answers]) for q, answers in json.loads(path.read_text())]


def groups(name, method, data, rng, flip):
    """What the training draws from: lists of Text and the pairs among them. data: [(question, its answers)]."""
    out = []
    for q, texts in data:
        if name == 'spin':  # the demonstration against one answer of the model, right or wrong, as likely as it writes it
            out.append(([Text(q, world.solution(q), score=1.0), rng.choices(texts, [t.times for t in texts])[0]], [(0, 1)], habit(q)))
            continue
        if name == 'step_dpo':
            for t in texts:
                right, said = world.solution(q)[:-1].split(','), t.answer.rstrip('.').split(',')
                first = next((k for k, (a, b) in enumerate(zip(right, said)) if a != b), None)
                if first is not None:
                    start, end = q + ''.join(x + ',' for x in right[:first]), '.' if first == len(right) - 1 else ','
                    out.append(([Text(start, right[first] + end, score=1.0), Text(start, said[first] + end, score=0.0)], [(0, 1)], habit(q)))
            continue
        if name == 'rso':
            texts = [texts[i] for i in rejection_sampling([t.score for t in texts], 3, 0.5, rng.random)]
        good, bad = [t for t in texts if t.score == 1], [t for t in texts if t.score < 1]
        if name in LISTS and (name not in ('nca', 'exo') or getattr(method, 'heat', 0) and getattr(method, 'listed', True)):
            if good and bad:
                out.append((texts, [], habit(q)))
        else:
            for a in good:
                for b in bad:
                    out.append(([a, b], [(1, 0) if rng.random() < flip else (0, 1)], habit(q)))
    return out


def ask(reference, texts):
    """What the reference model says about some answers, kept with them: it stands still, and every answer is used many times."""
    with torch.no_grad():
        for start in range(0, len(texts), 1024):
            some = texts[start:start + 1024]
            for t, x in zip(some, world.distributions(reference, [t.question for t in some], [t.answer for t in some])):
                t.table, t.ref = x, x.gather(-1, torch.tensor(world.encode(t.answer))[:, None])[:, 0]


def answers(model, method, some):
    """The groups with the numbers of the model that learns, and of the reference."""
    texts = [t for group, _, _ in some for t in group]
    tables = world.distributions(model, [t.question for t in texts], [t.answer for t in texts])
    every = iter([Answer(p.gather(-1, torch.tensor(world.encode(t.answer))[:, None])[:, 0], t.ref, t.score, goals(t.question, t.answer) if 'goals' in method.needs else {},
                         (t.table.exp() * (t.table - p)).sum(-1) if 'apart' in method.needs else None, (2 * p).logsumexp(-1).detach() if 'sharp' in method.needs else None)
                  for p, t in zip(tables, texts)])
    return [Group([next(every) for _ in group], pairs, source) for group, pairs, source in some]


def train(name, steps=100, seed=0, lr=2e-4, every=10, settings=None, flip=0.0, rounds=5, questions=None, start=None, data=None):
    """Returns the exam results: a list of (step, share solved when sampling, share solved by the likeliest answer). questions: other ones than those of the exam.
    start: another model than the base, to begin with and to compare with. data: other answers than the base model's (old_rollouts.py)."""
    torch.manual_seed(seed)
    base = copy.deepcopy(start or world.load('base')).requires_grad_(False)
    model, rng, g = copy.deepcopy(base).requires_grad_(True), random.Random(seed + 1), torch.Generator().manual_seed(seed)
    method = METHODS[name](**{**SETTINGS.get(name, {}), **(settings or {})})
    if flip and (name in NO_LABELS or not getattr(method, 'hard', True)):
        raise SystemExit(f'{name} does not learn from labels that could be turned round')
    exam = lambda: world.exam(model) if questions is None else solved(model, questions)
    curve, opt = [(0, *exam())], torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    def look(step, remark=''):
        if step % every == 0 or step == steps:
            curve.append((step, *exam()))
            print(f'{name} step {step}: solves {curve[-1][1]:.1%} when sampling, {curve[-1][2]:.1%} greedy{remark}', flush=True)
    if name == 'online_dpo':
        for step in range(1, steps + 1):
            qs, texts, batch = sample_batch(model, rng, g, reward=points)
            with torch.no_grad():
                for s, lp in zip(batch, world.logps(base, qs, texts)):
                    s.ref_logp = lp
            update(model, opt, method, batch, qs, texts)
            look(step)
        return curve
    reference = copy.deepcopy(base)
    every_text = lambda some: list({id(t): t for group, _, _ in some for t in group}.values())
    data, made = groups(name, method, data or first_answers(seed)[:800 if name == 'spin' else None], rng, flip), 0
    ask(reference, every_text(data))
    size = 128 if len(data[0][0]) == 2 and data[0][1] else 64
    watched = rng.sample(data, min(256, len(data)))
    for step in range(1, steps + 1):
        if name == 'spin' and step > 1 and (step - 1) % max(1, steps // rounds) == 0:  # the next round: new answers, and the model of now as reference
            reference = copy.deepcopy(model).requires_grad_(False)
            data = groups(name, method, own_answers(model, rng, g, 800), rng, flip)
            ask(reference, every_text(data))
        for _ in range(UPDATES):
            some = rng.sample(data, min(size, len(data)))
            if method.follow:
                ask(reference, every_text(some))
            batch = answers(model, method, some)
            loss = method.loss(batch)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            made += 1
            with torch.no_grad():
                method.remember(batch)
            if method.follow and made % method.every == 0:
                follow(reference.parameters(), model.parameters(), method.follow)
        if step % every == 0 or step == steps:
            with torch.no_grad():
                now = answers(model, method, watched)
            means = [sum(x) / len(x) for x in zip(*((g.ranked()[0].logp.sum().item(), g.ranked()[-1].logp.sum().item()) for g in now))]
            look(step, f'; ln pi of the better / worse answers {means[0]:.2f} / {means[1]:.2f}; loss {loss.item():.4f}')
    return curve


def solved(model, questions, seed=0):
    g = torch.Generator().manual_seed(seed)
    drawn = [world.correct(q, a) for _ in range(4) for q, a in zip(questions, world.write(model, questions, g))]
    return sum(drawn) / len(drawn), sum(world.correct(q, a) for q, a in zip(questions, world.write(model, questions, greedy=True))) / len(questions)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('name', nargs='?', choices=sorted(METHODS)); p.add_argument('--list', action='store_true')
    p.add_argument('--steps', type=int, default=100); p.add_argument('--seed', type=int, default=0); p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--set', type=json.loads, default={}, dest='settings'); p.add_argument('--flip', type=float, default=0.0)
    p.add_argument('--threads', type=int, default=2); p.add_argument('--out')
    p.add_argument('--choose', action='store_true', help='for finding constants: 256 other questions in the place of the exam. About half of them are among those it learns from: there are only 1000 with three numbers')
    a = p.parse_args()
    if a.list or not a.name:
        sys.exit('\n'.join(f'{k:14s} {v.__doc__.split(chr(10))[0]}' for k, v in METHODS.items()))
    torch.set_num_threads(a.threads)
    began = time.time()
    others = world.fresh_questions(random.Random(99), 256) if a.choose else None
    curve = train(a.name, a.steps, a.seed, a.lr, settings=a.settings, flip=a.flip, questions=others)
    print(f'{a.name} {a.settings or ""}: {curve[0][1]:.1%} -> {curve[-1][1]:.1%} in {time.time() - began:.0f} s')
    if a.out:
        with open(a.out, 'a') as f:
            f.write(json.dumps(dict(name=a.name, seed=a.seed, lr=a.lr, flip=a.flip, settings=a.settings, curve=curve)) + '\n')
