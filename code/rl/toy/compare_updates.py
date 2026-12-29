#!/usr/bin/env python3
"""How many updates from a batch, and with what learning rate? With batches of the real trainer's size: 8 questions with 8 answers, 400 of them. That is
as many answers as in the 100 batches of 32 questions behind results.jsonl, but there four passes with the full rate do well, and here they do harm.
  python toy/compare_updates.py                             the table of all runs in results_batch.jsonl
  python toy/compare_updates.py grpo 1 4 1e-4 --seed 0      one more run: 1 pass, in 4 parts, learning rate 1e-4"""
import argparse, json, random, sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from rl_algos.online import ONLINE
from toy import train_process, world
from toy.train_online import SETTINGS, sample_batch, update

RESULTS = Path(__file__).with_name('results_batch.jsonl')
MORE = ('ppo', 'prime', 'clip_cov', 'kl_cov', 'high_entropy')  # these need the helpers of train_process.py: two seeds, and three ways only


def train(name, passes, parts, lr, seed=0, steps=400, every=80):
    """The exam results: a list of (step, share solved when sampling, share solved by the likeliest answer)."""
    if name in MORE:
        return train_process.train(name, steps, seed, lr, every, dict(passes=passes, parts=parts), questions=8)['curve']
    torch.manual_seed(seed)
    model, rng, g = world.load('base'), random.Random(seed + 1), torch.Generator().manual_seed(seed)
    method = ONLINE[name](passes=passes, parts=parts, **SETTINGS.get(name, {}))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    curve = [(0, *world.exam(model))]
    for step in range(1, steps + 1):
        qs, texts, batch = sample_batch(model, rng, g, questions=8)
        update(model, opt, method, batch, qs, texts)
        if step % every == 0:
            curve.append((step, *world.exam(model)))
            print(f'{name} batch {step}: solves {curve[-1][1]:.1%} when sampling, {curve[-1][2]:.1%} greedy', flush=True)
    return curve


def table():
    """A line per method, a column per way of using a batch: solved when sampling / greedy, the mean over the seeds."""
    runs = defaultdict(list)
    for r in map(json.loads, RESULTS.read_text().splitlines()):
        runs[r['name'], (r['passes'], r['parts'], r['lr'])].append(r['curve'][-1])
    names, ways = sorted({n for n, _ in runs}), sorted({w for _, w in runs}, key=lambda w: (w[0] * w[1], w[1], w[2]))
    cell = lambda ends: f'{100 * fmean(e[1] for e in ends):.1f} /{100 * fmean(e[2] for e in ends):3.0f}'
    print(f'{"passes x parts":14}' + ''.join(f'{f"{p} x {q}":>14}' for p, q, _ in ways))
    print(f'{"learning rate":14}' + ''.join(f'{lr:14g}' for *_, lr in ways))
    for n in names:
        print(f'{n:14}' + ''.join(f'{cell(runs[n, w]) if (n, w) in runs else "":>14}' for w in ways))
    both = [n for n in names if all((n, w) in runs for w in ways)]
    print(f'{f"mean of {len(both)}":14}' + ''.join(f'{cell([tuple(fmean(e[i] for e in runs[n, w]) for i in range(3)) for n in both]):>14}' for w in ways))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('name', nargs='?', choices=sorted([*ONLINE, *MORE]))
    p.add_argument('passes', nargs='?', type=int, default=1); p.add_argument('parts', nargs='?', type=int, default=1)
    p.add_argument('lr', nargs='?', type=float, default=2e-4); p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    if not a.name:
        sys.exit(table())
    torch.set_num_threads(2)
    curve = train(a.name, a.passes, a.parts, a.lr, a.seed)
    with open(RESULTS, 'a') as f:
        f.write(json.dumps(dict(name=a.name, passes=a.passes, parts=a.parts, lr=a.lr, seed=a.seed, curve=curve)) + '\n')
