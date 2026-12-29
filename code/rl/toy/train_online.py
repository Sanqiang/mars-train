#!/usr/bin/env python3
"""Trains the small base model with one of the online methods and prints how many exam questions it solves.
  python toy/train_online.py gspo                 python toy/train_online.py --list"""
import argparse, copy, json, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from rl_algos.online import ONLINE, Sample, portions
from toy import world

# Where the usual settings do not fit this world. The answers have at most 10 characters, so a sequence's average moves far more than in the
# papers, where it runs over thousands of tokens: GSPO's narrow limits would switch the learning off after the first step.
SETTINGS = dict(gspo=dict(lo=0.8, hi=1.2), luspo=dict(lo=0.8, hi=1.2), dr_grpo=dict(max_length=world.MAX_ANSWER))


def sample_batch(model, rng, g, questions=32, answers=8, reward=world.correct):
    """New questions, several answers to each, and what a method needs to know about them."""
    qs = [q for q in world.fresh_questions(rng, questions) for _ in range(answers)]
    texts = world.write(model, qs, g)
    with torch.no_grad():
        old = world.logps(model, qs, texts)
    return qs, texts, [Sample(question=i // answers, reward=reward(q, a), old_logp=lp) for i, (q, a, lp) in enumerate(zip(qs, texts, old))]


def update(model, opt, method, batch, qs, texts):
    """The passes of one batch. Returns the share of tokens that had stopped learning in the last pass (no gradient: clipping has cut them off)."""
    where = {id(s): i for i, s in enumerate(batch)}
    kept = method.prepare(batch)
    if not kept:
        return 0.0
    for _ in range(method.passes):
        idle = []
        for some, factor in portions(kept, method.parts):
            rows = [where[id(s)] for s in some]
            now = world.logps(model, [qs[i] for i in rows], [texts[i] for i in rows])
            for lp in now:
                lp.retain_grad()
            loss = torch.stack([method.loss(s, lp) for s, lp in zip(some, now)]).sum() * factor
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            idle += [(lp.grad == 0) & (s.adv != 0) for s, lp in zip(some, now)]
    return torch.cat(idle).float().mean().item()


def train(name, steps=100, seed=0, lr=2e-4, every=10, settings=None, quiet=False):
    """The same questions, budget and learning rate for every method (with 2e-3 GRPO makes the small model unlearn adding: 55% become 10%).
    Returns the exam results: a list of (step, share solved when sampling, share solved by the likeliest answer)."""
    torch.manual_seed(seed)
    model, rng, g = world.load('base'), random.Random(seed + 1), torch.Generator().manual_seed(seed)
    method = ONLINE[name](**{**SETTINGS.get(name, {}), **(settings or {})})
    if method.needs:
        reference = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    curve = [(0, *world.exam(model))]
    for step in range(1, steps + 1):
        qs, texts, batch = sample_batch(model, rng, g)
        if 'ref_logp' in method.needs:
            with torch.no_grad():
                for s, lp in zip(batch, world.logps(reference, qs, texts)):
                    s.ref_logp = lp
        stopped = update(model, opt, method, batch, qs, texts)
        if step % every == 0:
            curve.append((step, *world.exam(model)))
            if not quiet:
                print(f'{name} step {step}: solves {curve[-1][1]:.1%} when sampling, {curve[-1][2]:.1%} greedy; {stopped:.1%} of the tokens stopped by clipping', flush=True)
    return curve


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('name', nargs='?', choices=sorted(ONLINE)); p.add_argument('--list', action='store_true')
    p.add_argument('--steps', type=int, default=100); p.add_argument('--seed', type=int, default=0); p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--threads', type=int, default=2); p.add_argument('--out')
    a = p.parse_args()
    if a.list or not a.name:
        sys.exit('\n'.join(f'{k:22s} {v.__doc__.split(chr(10))[0]}' for k, v in ONLINE.items()))
    torch.set_num_threads(a.threads)
    start = time.time()
    curve = train(a.name, a.steps, a.seed, a.lr)
    print(f'{a.name}: {curve[0][1]:.1%} -> {curve[-1][1]:.1%} in {time.time() - start:.0f} s')
    if a.out:
        with open(a.out, 'a') as f:
            f.write(json.dumps(dict(name=a.name, seed=a.seed, curve=curve)) + '\n')
