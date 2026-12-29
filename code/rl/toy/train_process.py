#!/usr/bin/env python3
"""Trains the small base model with a critic, with process rewards and with the exploration methods. Questions, budget and learning rate are those of
train_online.py. Next to the exam it records the entropy, the length of the answers, and how many characters were written, continuations included.
  python toy/train_process.py ppo             python toy/train_process.py --list
  python toy/train_process.py --labels        how well Math-Shepherd's scores know which steps are right
  python toy/train_process.py --tokens        which tokens the exploration methods choose
  python toy/train_process.py --table         the results of all runs so far"""
import argparse, copy, json, math, random, sys, time
from collections import defaultdict
from functools import partial
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from rl_algos.critic import PPO, to_go, value_loss
from rl_algos.explore import ClipCov, HighEntropy, KLCov, covariance, entropy
from rl_algos.online import DAPO, GRPO, by_question, portions
from rl_algos.process import PRIME, MathShepherd, StepChange, hard, implicit_reward, prm_loss, reward_steps, soft, step_scores
from toy import world
from toy.train_online import sample_batch, update

RESULTS = Path(__file__).resolve().parent / 'results.jsonl'


# ---------------------------------------------------------------- what some methods need besides the model

class Helper:
    """before: fills in what the method asks for and returns how many characters had to be written for it. after: learns from the batch."""
    quality = None  # what the numbers in log mean: how good a second model was on every new batch, before it learned from it

    def __init__(self, method, lr, g):
        self.log = []

    def before(self, model, qs, texts, batch):
        return 0

    def after(self, qs, texts, batch):
        pass


class Entropies(Helper):
    def before(self, model, qs, texts, batch):
        for s, h in zip(batch, entropies(model, qs, texts)):
            s.entropy = h
        return 0


class Critic(Helper):
    """The body of the base model with a new head that says 0 at first. It learns five times as fast as the policy: it starts from nothing, and an
    error of the critic does not spoil the model. In 100 steps it still foresees next to nothing: 25,000 answers marked right or wrong are too few
    for this small model to learn to check a sum. So PPO is little more than REINFORCE++ here."""
    quality = 'share of the differences between the real returns that the critic foresaw'

    def __init__(self, method, lr, g):
        super().__init__(method, lr, g)
        self.model, self.passes, self.parts = world.Model(head='value'), method.passes, method.parts
        self.model.load_state_dict({k: v for k, v in world.load('base').state_dict().items() if not k.startswith('head')}, strict=False)
        for p in self.model.head.parameters():
            torch.nn.init.zeros_(p)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=5 * lr, weight_decay=0.0)

    def estimates(self, qs, texts):
        ids, spans = world.pack(qs, texts)
        every = self.model(ids[:, :-1])[..., 0]
        return [every[i, a - 1:b - 1] for i, (a, b) in enumerate(spans)]

    def before(self, model, qs, texts, batch):
        with torch.no_grad():
            for s, v in zip(batch, self.estimates(qs, texts)):
                s.values = v
        real = torch.cat([torch.full_like(s.values, s.reward) if s.token_reward is None else to_go(s.token_reward) for s in batch])
        self.log.append(1 - float(((real - torch.cat([s.values for s in batch])) ** 2).mean() / real.var(unbiased=False)))
        return 0

    def after(self, qs, texts, batch):
        where = {id(s): i for i, s in enumerate(batch)}
        for _ in range(self.passes):
            for some, factor in portions(batch, self.parts):
                rows = [where[id(s)] for s in some]
                now = self.estimates([qs[i] for i in rows], [texts[i] for i in rows])
                descend(torch.stack([value_loss(s, v) for s, v in zip(some, now)]).sum() * factor, self.model, self.opt)


class Reference(Helper):
    """The base model as it was at the start."""

    def __init__(self, method, lr, g):
        super().__init__(method, lr, g)
        self.model = world.load('base').requires_grad_(False)

    def before(self, model, qs, texts, batch):
        for s, lp in zip(batch, world.logps(self.model, qs, texts)):
            s.ref_logp = lp
        return 0


class PolicyReference(Helper):
    """The policy itself as it was when it wrote the answers (PRIME, appendix B.1): no further model and no further pass."""

    def before(self, model, qs, texts, batch):
        for s in batch:
            s.ref_logp = s.old_logp
        return 0


class RewardModel(Helper):
    """PRIME's reward model, which starts as the base model. As in the paper it learns twice as fast as the policy and uses every answer once, a quarter
    of the batch per update. Nothing limits its loss like clipping limits the policy's: more passes only make it overfit."""
    parts = 4
    quality = 'share of the pairs of a right and a wrong answer to one question that the reward model orders right'

    def __init__(self, method, lr, g):
        super().__init__(method, lr, g)
        self.model, self.beta, self.informative = world.load('base'), method.beta, method.informative
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=2 * lr, weight_decay=0.0)

    def before(self, model, qs, texts, batch):
        with torch.no_grad():
            for s, lp in zip(batch, world.logps(self.model, qs, texts)):
                s.token_reward = implicit_reward(lp, s.ref_logp, self.beta)
        lead = [float(a.token_reward.sum() - b.token_reward.sum()) for x in by_question(batch) for a in x for b in x if a.reward > b.reward]
        self.log.append(sum((d > 0) + (d == 0) / 2 for d in lead) / max(1, len(lead)))
        return 0

    def after(self, qs, texts, batch):
        kept = {id(s) for s in self.informative(batch)}
        rows = [i for i, s in enumerate(batch) if id(s) in kept]
        for part in range(self.parts if self.beta else 0):
            mine = rows[part::self.parts]
            if mine:
                now = world.logps(self.model, [qs[i] for i in mine], [texts[i] for i in mine])
                loss = torch.stack([prm_loss(lp, batch[i].ref_logp, batch[i].reward, self.beta) for i, lp in zip(mine, now)]).mean()
                descend(loss, self.model, self.opt)


class Steps(Helper):
    """Math-Shepherd: every step gets its score from continuations, which the model that is trained writes itself."""

    def __init__(self, method, lr, g, n=8, estimate=soft):
        super().__init__(method, lr, g)
        self.g, self.n, self.estimate = g, n, estimate

    def before(self, model, qs, texts, batch):
        ends = [step_ends(a) for a in texts]
        prefixes = [(q, a[:e + 1]) for q, a, places in zip(qs, texts, ends) for e in places[:-1]]
        finish, written = finisher(model, self.g)
        scores = iter(step_scores(prefixes, finish, self.n, self.estimate))
        for s, places in zip(batch, ends):
            reward_steps(s, places, [next(scores) for _ in places[:-1]] + [s.reward])
        return sum(written)


class TrueSteps(Helper):
    """The truth in place of Math-Shepherd's estimate, which only a world like this one has: the most that scores for steps can bring."""

    def before(self, model, qs, texts, batch):
        for s, q, a in zip(batch, qs, texts):
            reward_steps(s, step_ends(a), [float(x) for x in world.right_steps(q, a)][:len(step_ends(a))])
        return 0


def descend(loss, model, opt):
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()


def step_ends(answer):
    """Where the steps of an answer end: at the commas and at its last character."""
    return [i for i, c in enumerate(answer) if c == ',' or i == len(answer) - 1]


def finisher(model, g):
    """A function for step_scores that lets a model finish (question, beginning of an answer), and the list in which it counts its characters."""
    written = []

    def finish(prefixes):
        if not prefixes:
            return []
        rest = world.write(model, [q + a for q, a in prefixes], g, most=world.MAX_ANSWER - min(len(a) for _, a in prefixes))
        whole = [(a + b)[:world.MAX_ANSWER] for (_, a), b in zip(prefixes, rest)]
        written.append(sum(len(w) - len(a) for w, (_, a) in zip(whole, prefixes)))
        return [world.correct(q, w) for (q, _), w in zip(prefixes, whole)]

    return finish, written


# ---------------------------------------------------------------- training

# name: method, settings where the usual ones do not fit this world, helpers. The first two repeat runs of train_online.py with everything measured.
# Of the 1800 tokens in a batch here the papers' shares for Clip-Cov and KL-Cov, 0.0002 to 0.002, would be none to three.
RUNS = dict(
    grpo_measured=(GRPO, {}, ()),
    dapo_measured=(DAPO, {}, ()),
    grpo_token_mean=(DAPO, dict(hi=1.2), ()),  # what the paper of Clip-Cov and KL-Cov calls GRPO
    ppo=(PPO, {}, (Critic,)),
    ppo_kl=(PPO, dict(kl=0.1), (Reference, Critic)),
    math_shepherd=(MathShepherd, {}, (Steps,)),
    math_shepherd_hard=(MathShepherd, {}, (partial(Steps, estimate=hard),)),
    math_shepherd_truth=(MathShepherd, {}, (TrueSteps,)),
    step_change=(StepChange, {}, (Steps,)),
    math_shepherd_ppo=(PPO, {}, (Steps, Critic)),
    prime=(PRIME, {}, (Reference, RewardModel)),
    prime_policy_reference=(PRIME, {}, (PolicyReference, RewardModel)),
    prime_outcome_only=(PRIME, dict(beta=0.0), (Reference, RewardModel)),
    clip_cov=(ClipCov, dict(part=0.02), ()),
    kl_cov=(KLCov, dict(part=0.02), ()),
    high_entropy=(HighEntropy, {}, (Entropies,)))


def entropies(model, qs, texts):
    with torch.no_grad():
        return [entropy(lp) for lp in world.distributions(model, qs, texts)]


def look(model):
    """On the exam questions: the entropy (2505.22617, eq. 5: the mean over the answers of the mean over their positions), and the mean length."""
    texts = world.write(model, world.EXAM, torch.Generator().manual_seed(1))
    return torch.stack([h.mean() for h in entropies(model, world.EXAM, texts)]).mean().item(), sum(map(len, texts)) / len(texts)


def train(name, steps=100, seed=0, lr=2e-4, every=10, settings=None, questions=32):
    torch.manual_seed(seed)
    model, rng, g = world.load('base'), random.Random(seed + 1), torch.Generator().manual_seed(seed)
    kind, usual, helpers = RUNS[name]
    method = kind(**{**usual, **(settings or {})})
    helpers = [h(method, lr, g) for h in helpers]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    run, written = dict(name=name, seed=seed, curve=[], entropy=[], length=[], characters=[]), 0
    for step in range(steps + 1):
        if step:
            qs, texts, batch = sample_batch(model, rng, g, questions)
            written += sum(map(len, texts)) + sum(h.before(model, qs, texts, batch) for h in helpers)
            update(model, opt, method, batch, qs, texts)
            for h in helpers:
                h.after(qs, texts, batch)
        if step % every == 0:
            solved, (spread, length) = world.exam(model), look(model)
            for key, x in dict(curve=solved, entropy=(spread,), length=(length,), characters=(written,)).items():
                run[key].append((step, *x))
            print(f'{name} step {step}: solves {solved[0]:.1%} when sampling, {solved[1]:.1%} greedy; entropy {spread:.3f}, {length:.1f} characters per '
                  f'answer, {written} written', flush=True)
    for h in helpers:
        if h.quality:
            print(f'  {h.quality}, in tenths of the training:', ' '.join(f'{x.mean():.0%}' for x in torch.tensor(h.log).chunk(10)))
    return run


# ---------------------------------------------------------------- two looks inside, and the results

def labels(questions=200, answers=8, tries=(1, 2, 4, 8, 16, 32), seed=0):
    """Hard and soft scores of steps the base model has written, against the truth. Only steps before the last one, each different one once."""
    g = torch.Generator().manual_seed(seed)
    qs, texts, _ = sample_batch(world.load('base'), random.Random(seed), g, questions, answers)
    steps = {(q, a[:e + 1]): good for q, a in zip(qs, texts) for e, good in list(zip(step_ends(a), world.right_steps(q, a)))[:-1]}
    truth = torch.tensor(list(steps.values()))
    print(f'{len(steps)} different steps, {truth.float().mean():.1%} of them right. Good: at least half of the tries right (soft), at least one (hard)')
    print('finished by   tries | agrees with the truth | wrong steps called good | right steps called bad | mean soft score   | right step scores')
    print('                    |    soft      hard     |     soft      hard      |     soft      hard     |   right   wrong   | above a wrong one')
    for who in ('base', 'teacher'):
        finish, _ = finisher(world.load(who), g)
        results = torch.tensor(finish([p for p in steps for _ in range(max(tries))])).view(len(steps), -1).tolist()
        for n in tries:
            s, h = (torch.tensor([f(row[:n]) for row in results]) for f in (soft, hard))
            good = s >= 0.5, h == 1
            above = (s[truth][:, None] > s[~truth]).float().mean() + (s[truth][:, None] == s[~truth]).float().mean() / 2
            pairs = [[f(x).float().mean() for x in good] for f in (lambda x: x == truth, lambda x: x[~truth], lambda x: ~x[truth])]
            print(f'{who:12s} {n:6d} |' + ' |'.join(f'   {x:6.1%}    {y:6.1%}  ' + ' ' * extra for (x, y), extra in zip(pairs, (0, 2, 1)))
                  + f' |    {s[truth].mean():.2f}    {s[~truth].mean():.2f}   | {above:10.1%}')


def tokens(seed=0):
    """A first batch of the training: where its entropy is, what the methods choose, and how far their gradients point in DAPO's direction."""
    torch.manual_seed(seed)
    model, g = world.load('base'), torch.Generator().manual_seed(seed)
    qs, texts, batch = sample_batch(model, random.Random(seed + 1), g)
    Entropies(None, None, None).before(model, qs, texts, batch)
    h = torch.cat([s.entropy for s in batch]).sort(descending=True).values
    n = len(h)
    print(f'{len(batch)} answers, {n} tokens, {n / len(batch):.1f} per answer; entropy: mean {h.mean():.3f}, above 0.1 at {(h > 0.1).float().mean():.1%} '
          f'of the positions; the top 20% hold {h[:n // 5].sum() / h.sum():.1%} of all entropy')
    kept = DAPO(hi=1.2).prepare(copy.deepcopy(batch))
    cov, logp, adv = covariance(kept), torch.cat([s.old_logp for s in kept]), torch.cat([s.adv.expand(s.length) for s in kept])
    order, inside = cov.sort(descending=True).values, (cov > 1) & (cov < 5)
    print('covariance, mean of the top', ', '.join(f'{x:.1%}: {order[:max(1, int(x * len(cov)))].mean():.2f}' for x in (0.002, 0.02, 0.2, 0.5, 1.0)))
    print(f'covariance between 1 and 5: {inside.float().mean():.1%} of the tokens; {(adv[inside] < 0).float().mean():.1%} of them in answers with a '
          f'negative advantage, probability {logp[inside].exp().mean():.2f} on average (all tokens: {logp.exp().mean():.2f})')
    pull = {}
    for name in ('dapo_measured', 'clip_cov', 'high_entropy'):
        method, fresh = RUNS[name][0](**RUNS[name][1]), copy.deepcopy(batch)
        where = {id(s): i for i, s in enumerate(fresh)}
        chosen = method.prepare(fresh)
        rows = [where[id(s)] for s in chosen]
        now = world.logps(model, [qs[i] for i in rows], [texts[i] for i in rows])
        grads = torch.autograd.grad(torch.stack([method.loss(s, lp) for s, lp in zip(chosen, now)]).sum(), list(model.parameters()))
        pull[name] = torch.cat([x.flatten() for x in grads])
        print(f'gradient of {name}: length {pull[name].norm():.2f}, cosine with DAPO {torch.cosine_similarity(pull[name], pull["dapo_measured"], 0):.3f}')
    counts = torch.tensor([s.keep.sum().item() for s in chosen])
    print('high entropy: positions chosen per answer:', ', '.join(f'{k}: {(counts == k).float().mean():.0%}' for k in range(int(counts.max()) + 1)))
    slips = [(s, first_slip(qs[i], texts[i])) for s, i in zip(chosen, rows) if not s.reward]
    print(f'high entropy: of the places where the wrong answers go wrong {sum(s.keep[i].item() for s, i in slips) / len(slips):.0%} are chosen')


def first_slip(q, answer):
    """The first place at which an answer leaves the right solution."""
    want = world.solution(q)
    return next(i for i, c in enumerate(answer) if i >= len(want) or c != want[i])


def at(points, where, x):
    """A curve's value after x characters, on the straight line between two exams."""
    for (_, a), (_, b), (_, y, *_), (_, z, *_) in zip(where, where[1:], points, points[1:]):
        if a <= x <= b:
            return y + (z - y) * (x - a) / (b - a)


def table():
    runs = defaultdict(list)
    for line in RESULTS.read_text().splitlines():
        run = json.loads(line)
        if run['name'] in RUNS:
            runs[run['name']].append(run)
    mean = lambda xs: sum(xs) / len(xs)
    fewest = min(run['characters'][-1][1] for group in runs.values() for run in group)
    print(f'{"":24s}solved when sampling, after the last step | mean of all exams | greedy | entropy | length |  written | solved after '
          f'{fewest} characters')
    for name in RUNS:
        if runs[name]:
            rs = sorted(runs[name], key=lambda run: run['seed'])
            last = lambda key, i=1: mean([run[key][-1][i] for run in rs])
            each, every = ' '.join(f'{run["curve"][-1][1]:.1%}' for run in rs), mean([y for run in rs for _, y, _ in run['curve'][1:]])
            same = mean([at(run['curve'], run['characters'], fewest) for run in rs])
            print(f'{name:24s}{last("curve"):6.1%}   {each:32s}|      {every:6.1%}       | {last("curve", 2):6.1%} |  {last("entropy"):.3f}  |  '
                  f'{last("length"):.1f}   | {last("characters"):8.0f} | {same:6.1%}')
    points = {name: [(math.exp(h), y) for run in runs[name] for (_, h), (_, y, _) in zip(run['entropy'], run['curve'])] for name in RUNS if runs[name]}
    x, y = torch.tensor([p for ps in points.values() for p in ps], dtype=torch.float64).T
    a = -((x - x.mean()) * (y - y.mean())).mean() / x.var(unbiased=False)
    b = y.mean() + a * x.mean()
    print(f'2505.22617, eq. 6, over all exams of all runs: solved = {b:.2f} - {a:.2f} exp(entropy), root mean square error '
          f'{((y - b + a * x) ** 2).mean().sqrt():.1%}. Mean distance from this line:')
    print('  ' + ', '.join(f'{name} {mean([v - b + a * u for u, v in ps]):+.1%}' for name, ps in points.items()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('name', nargs='?', choices=sorted(RUNS))
    for look_at in ('list', 'labels', 'tokens', 'table'):
        p.add_argument('--' + look_at, action='store_true')
    p.add_argument('--steps', type=int, default=100); p.add_argument('--seed', type=int, default=0); p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--threads', type=int, default=2); p.add_argument('--out')
    p.add_argument('--settings', type=json.loads, help='for a trial, for example \'{"part": 0.04}\'')
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if a.labels or a.tokens or a.table:
        sys.exit(labels() if a.labels else tokens() if a.tokens else table())
    if a.list or not a.name:
        sys.exit('\n'.join(f'{k:22s} {v[0].__name__} {v[1] or ""}' for k, v in RUNS.items()))
    start = time.time()
    run = train(a.name, a.steps, a.seed, a.lr, settings=a.settings)
    print(f'{a.name}: {run["curve"][0][1]:.1%} -> {run["curve"][-1][1]:.1%} in {time.time() - start:.0f} s')
    if a.out:
        with open(a.out, 'a') as f:
            f.write(json.dumps(run) + '\n')
