#!/usr/bin/env python3
"""Trains the small base model on answers that were picked out, scored by a vote, or written by a stronger model, and prints how many exam questions
it solves.
  python toy/train_data.py star                 python toy/train_data.py --list"""
import argparse, json, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from rl_algos.data import LUFFY, SFT, best_answers, dynamic_sampling, foreign, overlong_penalty, star_round, vote
from rl_algos.online import DAPO, GRPO, by_question
from toy import world
from toy.train_online import sample_batch, update


def with_solution(q):
    """The only kind of hint the base model has learned to read. A hint with nothing but the right result makes it write nonsense."""
    return f'[{world.solution(q)}]{q}'


def old_ability(model):
    """What the base model could do from the start, reading: the share of exam questions it solves with the solution in front, and the share of
    hints it repeats that belong to another question. In the second case adding well does not help."""
    g = torch.Generator().manual_seed(0)
    others = [next(o for o in world.EXAM[i + 1:] + world.EXAM if len(o) == len(q) and world.solution(o) != world.solution(q))
              for i, q in enumerate(world.EXAM)]
    solved = world.write(model, [with_solution(q) for q in world.EXAM], g)
    repeated = world.write(model, [f'[{world.solution(o)}]{q}' for q, o in zip(world.EXAM, others)], g)
    return sum(map(world.correct, world.EXAM, solved)) / len(solved), sum(a == world.solution(o) for a, o in zip(repeated, others)) / len(repeated)


def habit(q):
    """Whether a 7 or an 8 has to be added. There the base model mostly writes one too little, so its likeliest answer is wrong."""
    return any(n[0] in '78' for n in q.split('+')[1:])


def by_kind(model):
    """The share of exam questions solved when sampling, for those with the bad habit and for the others."""
    marks = {True: [], False: []}
    for q, a in zip(world.EXAM * 4, world.write(model, world.EXAM * 4, torch.Generator().manual_seed(0))):
        marks[habit(q)].append(world.correct(q, a))
    return [sum(m) / len(m) for m in marks.values()]


class Run:
    """One training: the model, its random numbers and its exam results so far, (step, share solved when sampling, share solved greedy).
    A step is a batch of 256 answers, as in train_online.py."""

    def __init__(self, seed, steps=100, lr=2e-4, every=10):
        torch.manual_seed(seed)
        self.steps, self.lr, self.every = steps, lr, every
        self.model, self.rng, self.g = world.load('base'), random.Random(seed + 1), torch.Generator().manual_seed(seed)
        self.curve = [(0, *world.exam(self.model))]

    def exam(self, step, remark=''):
        self.curve.append((step, *world.exam(self.model)))
        print(f'  step {step}: solves {self.curve[-1][1]:.1%} when sampling, {self.curve[-1][2]:.1%} greedy; {remark}', flush=True)

    def learn(self, method, next_batch, steps=None):
        """next_batch() returns questions, answers, samples and a remark. With `steps` given there are no exams on the way."""
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.0)
        for step in range(1, (steps or self.steps) + 1):
            qs, texts, batch, remark = next_batch()
            update(self.model, opt, method, batch, qs, texts)
            if not steps and step % self.every == 0:
                self.exam(step, remark)

    def write(self, prompts, model=None, greedy=False):
        return [a for i in range(0, len(prompts), 512) for a in world.write(model or self.model, prompts[i:i + 512], self.g, greedy)]


def demonstrations(pairs, remark=''):
    """A batch for supervised learning from (question, answer) pairs."""
    return *map(list, zip(*pairs)), [foreign(i, 1.0, len(a)) for i, (_, a) in enumerate(pairs)], remark


def label(qs, texts, batch):
    """Every sample keeps its question and answer, for runs that throw some of them away."""
    for s, q, a in zip(batch, qs, texts):
        s.extra.update(question=q, text=a)
    return batch


def unzip(batch):
    """The questions and the answers of labelled samples."""
    return [s.extra['question'] for s in batch], [s.extra['text'] for s in batch]


# ---------------------------------------------------------------- the runs

def sft(run):
    """supervised learning from 256 correct solutions per step: what demonstrations alone achieve"""
    run.learn(SFT(), lambda: demonstrations([(q, world.solution(q)) for q in world.fresh_questions(run.rng, 256)]))


def star(run, hint=with_solution, rounds=4):
    """STaR: its own right answers and, where it failed, right answers it wrote with a hint. Four rounds, each from the base model again"""
    for n in range(rounds):
        questions = world.fresh_questions(run.rng, 256 * run.steps // rounds)
        solved, helped = star_round(questions, lambda prompts: run.write(prompts, greedy=True), world.correct, hint)
        run.model, pairs = world.load('base'), solved + helped
        run.learn(SFT(), lambda: demonstrations(run.rng.sample(pairs, 256)), steps=round(40 * 1.2 ** n))
        run.exam(run.steps // rounds * (n + 1), f'of {len(questions)} questions {len(solved)} solved alone, {len(helped)} more with a hint')


def star_no_hint(run):
    """STaR without rationalisation (algorithm 2): only its own right answers"""
    star(run, hint=None)


def ttrl(run, easy=False):
    """TTRL: no verifier. The majority of 32 answers elects the result, GRPO learns from 8 of them in a single pass"""
    # With only 8 votes and 4 passes the mistakes of the vote add up: the model ends at 28%, and fails even where the majority was right at first.
    def next_batch():
        voters = label(*sample_batch(run.model, run.rng, run.g, questions=96 if easy else 32, answers=32, reward=lambda q, a: 0.0))
        groups = [group for group in by_question(voters) if not (easy and habit(group[0].extra['question']))][:32]
        batch, right = [], 0  # right: how many elections the verifier would confirm, only for the report
        for group in groups:
            scores, elected = vote([world.result(s.extra['text']) for s in group])
            right += world.correct(group[0].extra['question'], f'{elected}.')
            for s, score in zip(group[:8], scores):
                s.reward = score
            batch += group[:8]
        return *unzip(batch), batch, f'the vote was right for {right / len(groups):.0%} of the questions'
    run.learn(GRPO(passes=1), next_batch)


def ttrl_easy(run):
    """TTRL on questions without a 7 or an 8 to add, where the majority of the base model's answers is mostly right"""
    ttrl(run, easy=True)


def luffy(run, **settings):
    """LUFFY: 7 own answers and 1 of the teacher per question"""
    teacher = world.load('teacher')

    def next_batch():
        qs, texts, batch = sample_batch(run.model, run.rng, run.g, answers=7)
        own = sum(s.reward for s in batch) / len(batch)
        for i, (q, a) in enumerate(zip(qs[::7], run.write(qs[::7], teacher))):
            qs.append(q), texts.append(a), batch.append(foreign(i, world.correct(q, a), len(a)))
        return qs, texts, batch, f'{own:.0%} of its own answers were right'
    run.learn(LUFFY(max_length=world.MAX_ANSWER, **settings), next_batch)


def luffy_unshaped(run):
    """LUFFY without its shaping function: Mixed-Policy GRPO (eq. 5)"""
    luffy(run, gamma=None)


def dapo_dynamic(run, buffer=None):
    """DAPO with dynamic sampling: every step learns from 32 questions of use, however many have to be asked"""
    method, spent = DAPO(), dict(asked=0, answers_wasted=0, tokens_wasted=0)

    def ask(n):
        batch = label(*sample_batch(run.model, run.rng, run.g, questions=n))
        for s in batch:
            s.reward += overlong_penalty(s.length, world.MAX_ANSWER, buffer) if buffer else 0
        return batch

    def next_batch():
        batch, price = dynamic_sampling(ask, method.informative, wanted=32, most=1000)
        for k in spent:
            spent[k] += price[k]
        return *unzip(batch), batch, f'so far {spent}'
    run.learn(method, next_batch)


def dapo_full(run):
    """DAPO with all its parts: also the penalty for length, free up to 8 characters and -1 at 10, the paper's proportion"""
    dapo_dynamic(run, buffer=2)


def rejection(run, writer=None):
    """rejection sampling as in DeepSeek-R1: GRPO first, then a model that starts from the base learns from the best answers of the GRPO model"""
    if writer is None:
        print('  the model that writes the demonstrations: GRPO')
        run.learn(GRPO(), lambda: (*sample_batch(run.model, run.rng, run.g), ''))
        writer, run.model, run.curve = run.model, world.load('base'), run.curve[:1]
        print('  the model that learns from them')
    asked = [q for q in world.fresh_questions(run.rng, 6400) for _ in range(4)]
    texts = run.write(asked, writer)
    batch = [foreign(i // 4, world.correct(q, a), len(a)) for i, (q, a) in enumerate(zip(asked, texts))]
    pairs = list(zip(*unzip(best_answers(label(asked, texts, batch), least=1.0))))
    run.learn(SFT(), lambda: demonstrations(run.rng.sample(pairs, 256), f'{len(pairs)} demonstrations'))


def rejection_base(run):
    """the same, but the demonstrations are the base model's own right answers"""
    rejection(run, writer=run.model)


RUNS = {f.__name__: f for f in (sft, star, star_no_hint, ttrl, ttrl_easy, luffy, luffy_unshaped, dapo_dynamic, dapo_full, rejection, rejection_base)}


def main(runs, doc):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('name', nargs='?', choices=sorted(runs)); p.add_argument('--list', action='store_true')
    p.add_argument('--steps', type=int, default=100); p.add_argument('--seed', type=int, default=0); p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--threads', type=int, default=2); p.add_argument('--out')
    a = p.parse_args()
    if a.list or not a.name:
        sys.exit('\n'.join(f'{k:18s} {f.__doc__}' for k, f in runs.items()))
    torch.set_num_threads(a.threads)
    start = time.time()
    run = Run(a.seed, a.steps, a.lr)
    print(f'{a.name}, seed {a.seed}')
    before = by_kind(run.model)
    runs[a.name](run)
    after, reading = by_kind(run.model), old_ability(run.model)
    print(f'  questions with a 7 or 8 to add {before[0]:.1%} -> {after[0]:.1%}, the others {before[1]:.1%} -> {after[1]:.1%}')
    print(f'  old ability: solves {reading[0]:.1%} with the solution in front, repeats {reading[1]:.1%} of the hints that belong to another question')
    print(f'{a.name}: {run.curve[0][1]:.1%} -> {run.curve[-1][1]:.1%} in {time.time() - start:.0f} s')
    if a.out:
        with open(a.out, 'a') as f:
            f.write(json.dumps(dict(name=a.name, seed=a.seed, curve=run.curve)) + '\n')


if __name__ == '__main__':
    main(RUNS, __doc__)
