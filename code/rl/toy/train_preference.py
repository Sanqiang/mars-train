#!/usr/bin/env python3
"""Trains the small base model on comparisons between its own answers and prints how many exam questions it solves.
  python toy/train_preference.py dpo              python toy/train_preference.py rlhf              python toy/train_preference.py --list
  python toy/train_preference.py dpo --settings '{"beta": 0.1}'     the usual beta of the papers: the model forgets how to add
  python toy/train_preference.py rlhf --settings '{"kl": 0}'        without a leash: the reward model's score goes up, the exam goes down
  python toy/train_preference.py orpo --settings '{"lam": 0}'       only imitating the better answers, to compare with

All methods learn from the same data: 3200 questions with 8 answers each, written by the base model and scored by the verifier once, before the
training. An online method sees as many in 100 steps, and a step has 4 updates with 256 answers (here 128 pairs), also as there.
rlhf trains a reward model on these pairs, for 100 steps too. Then its policy practises online, and only the reward model scores the new answers."""
import argparse, json, random, sys, time
from functools import partial
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from rl_algos.online import GRPO
from rl_algos.preference import *
from toy import world
from toy.train_online import sample_batch, update

# The settings of the papers do not fit this world. DPO, IPO and KTO look at ln pi/pi_ref of a whole answer, and theirs have hundreds of tokens, these
# 4 to 10. With DPO's beta of 0.1 the pull only fades when a pair has moved apart by about 30, so nothing holds the model: 55% become 12%, with KTO's
# 0.1 39%, with SimPO's 2 and 1 24%. These were chosen among 3 to 5 values each, by 256 questions that are not in the exam and with another seed.
SETTINGS = dict(dpo=dict(beta=1.0), ipo=dict(tau=0.25), simpo=dict(beta=10.0, gamma=0.0), orpo=dict(lam=1.0), kto=dict(beta=3.0), rlhf=dict(kl=1.0))


# ---------------------------------------------------------------- the data

def own_answers(base, seed, steps=100):
    """What an online method would see in so many steps if its model stayed the base model. The base is the reference too, so the reference's
    log-probabilities are known from the writing: no second model has to be asked (except about KTO's mismatched answers)."""
    rng, g, out = random.Random(seed + 1), torch.Generator().manual_seed(seed), []
    for _ in range(steps):
        qs, texts, batch = sample_batch(base, rng, g)
        for s, q, a in zip(batch, qs, texts):
            s.question += len(out)  # its number in the batch becomes one in all the data
            s.ref_logp, s.extra = s.old_logp, dict(question=q, answer=a)
        out += batch
    return out


def logps(model, samples, answers=None):
    """Per sample the log-probabilities of its answer, or of another one in its place."""
    return world.logps(model, [s.extra['question'] for s in samples], answers or [s.extra['answer'] for s in samples])


def likelihood(model, chosen):
    """Mean ln pi of the better and of the worse answers. Most of the losses look at the difference only, so both can fall together: this tells."""
    with torch.no_grad():
        return [sum(lp.sum().item() for lp in logps(model, side)) / len(chosen) for side in zip(*chosen)]


# ---------------------------------------------------------------- the reward model

def scores(judge, qs, texts):
    """What a reward model thinks: its number at the last character, when it has read the whole answer."""
    ids, spans = world.pack(qs, texts)
    return judge(ids)[torch.arange(len(ids)), [end - 1 for _, end in spans], 0]


def opinions(judge, chosen):
    """Its scores of the better and of the worse answers."""
    both = [s.extra for side in zip(*chosen) for s in side]
    return scores(judge, [x['question'] for x in both], [x['answer'] for x in both]).chunk(2)


def agreement(judge, chosen):
    """The share of pairs that a reward model ranks like the verifier."""
    better, worse = opinions(judge, chosen)
    return (better > worse).float().mean().item()


def reward_model(base, chosen, steps, rng):
    """The base model with one number in the place of the next character (DPO, sec. 3), trained on the comparisons and then frozen."""
    judge = world.Model(head='value')
    judge.load_state_dict({k: v for k, v in base.state_dict().items() if not k.startswith('head')}, strict=False)
    learn(judge, lambda model, some: reward_model_loss(*opinions(model, some)).mean(), chosen, 128, steps, 1e-3, rng)
    return judge.requires_grad_(False)


# ---------------------------------------------------------------- the training

def pair_loss(model, chosen, name, **settings):
    better, worse = zip(*chosen)
    now, n = logps(model, better + worse), len(chosen)
    refs = [(a.ref_logp, b.ref_logp) if name in NEEDS_REFERENCE else () for a, b in chosen]
    return torch.stack([PAIRWISE[name](now[i], now[n + i], *refs[i], **settings) for i in range(n)]).mean()


def kto_loss(model, chosen, base, **settings):
    other = [chosen[j].extra['answer'] for j in mismatched(chosen)]
    with torch.no_grad():
        z0 = reference_point(logps(model, chosen, other), logps(base, chosen, other))
    return torch.stack([kto(lp, s.ref_logp, s.reward > 0.5, z0, **settings) for s, lp in zip(chosen, logps(model, chosen))]).mean()


def learn(model, loss, data, size, steps, lr, rng, after=lambda step: None):
    """Offline training. Every update draws `size` items of the data."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    for step in range(1, steps + 1):
        for _ in range(4):
            opt.zero_grad(); loss(model, rng.sample(data, size)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        after(step)


def practise(model, base, judge, steps, lr, seed, after, **settings):
    """RLHF's second half: GRPO, but the reward model scores the answers. The verifier is not asked.
    The questions are those of the comparisons (the same seed): the reward model ranks 77% of their pairs like the verifier, but only 63% of others.
    std_floor: one point of difference is a preference of 73%, so less than that must not be blown up to full size."""
    rng, g, method = random.Random(seed + 1), torch.Generator().manual_seed(seed + 1000), GRPO(std_floor=1.0, **settings)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    for step in range(1, steps + 1):
        qs, texts, batch = sample_batch(model, rng, g, reward=lambda q, a: 0.0)
        with torch.no_grad():
            for s, score, lp in zip(batch, scores(judge, qs, texts).tolist(), world.logps(base, qs, texts)):
                s.reward, s.ref_logp = score, lp
        update(model, opt, method, batch, qs, texts)
        after(step, f'; the reward model gives {sum(s.reward for s in batch) / len(batch):.2f}')


def train(name, steps=100, seed=0, lr=2e-4, every=10, settings=None):
    """Returns the exam results: a list of (step, share solved when sampling, share solved by the likeliest answer)."""
    torch.manual_seed(seed)
    base, model, rng, settings = world.load('base').requires_grad_(False), world.load('base'), random.Random(seed), {**SETTINGS[name], **(settings or {})}
    data = own_answers(base, seed)
    chosen = pairs(data, min_gap=0.5, all_pairs=True)
    watched, curve = rng.sample(chosen, 512), [(0, *world.exam(model))]

    def after(step, more=''):
        if step % every == 0 or step == steps:
            curve.append((step, *world.exam(model)))
            print(f'{name} step {step}: solves {curve[-1][1]:.1%} when sampling, {curve[-1][2]:.1%} greedy{more}', flush=True)
    if name == 'rlhf':
        judge, known = reward_model(base, chosen, steps, rng), {s.extra['question'] for s in data}
        others = [p for p in pairs(own_answers(base, seed + 1000, 10), 0.5, all_pairs=True) if p[0].extra['question'] not in known]
        print(f'the reward model ranks {agreement(judge, watched):.1%} of its pairs like the verifier, {agreement(judge, others):.1%} of those to other '
              f'questions; the answers of the base model get {torch.cat(opinions(judge, watched)).mean():.2f}', flush=True)
        practise(model, base, judge, steps, lr, seed, after, **settings)
    elif name == 'kto':
        good = sum(s.reward for s in data)
        learn(model, partial(kto_loss, base=base, weights=class_weights(good, len(data) - good), **settings), data, 256, steps, lr, rng, after)
    else:
        learn(model, partial(pair_loss, name=name, **settings), chosen, 128, steps, lr, rng, after)
    for side, before, now in zip(('better', 'worse'), likelihood(base, watched), likelihood(model, watched)):
        print(f'ln pi of the {side} answers: {before:.2f} -> {now:.2f}')
    return curve


if __name__ == '__main__':
    METHODS = dict(PAIRWISE, kto=kto, rlhf=practise)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('name', nargs='?', choices=sorted(METHODS)); p.add_argument('--list', action='store_true')
    p.add_argument('--steps', type=int, default=100); p.add_argument('--seed', type=int, default=0); p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--settings', type=json.loads, default={}); p.add_argument('--threads', type=int, default=2); p.add_argument('--out')
    a = p.parse_args()
    if a.list or not a.name:
        sys.exit('\n'.join(f'{k:6s} {v.__doc__.split(chr(10))[0]}' for k, v in METHODS.items()))
    torch.set_num_threads(a.threads)
    start, title = time.time(), ' '.join([a.name, *(f'{k}={v:g}' for k, v in a.settings.items())])
    curve = train(a.name, a.steps, a.seed, a.lr, settings=a.settings)
    print(f'{title}: {curve[0][1]:.1%} -> {curve[-1][1]:.1%} in {time.time() - start:.0f} s')
    if a.out:
        with open(a.out, 'a') as f:
            f.write(json.dumps(dict(name=title, seed=a.seed, curve=curve)) + '\n')
