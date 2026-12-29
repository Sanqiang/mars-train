#!/usr/bin/env python3
"""A teacher made of several models: the sum of their logarithms with weights, made whole again. Two questions that decide whether it is worth trying with the
meetings. Can one go beyond a model by exaggerating what training has changed in it? And can what GRPO has taught a small model be added to a larger one that
has never seen a score?
  python toy/mix_teachers.py          trains the small base model with GRPO, scores the mixtures, then lets the base model learn from the best ones"""
import copy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from rl_algos.distill import OPD, reverse_kl
from rl_algos.online import GRPO, Sample
from toy import world
from toy.train_data import Run
from toy.train_online import sample_batch


class Mixture(torch.nn.Module):
    def __init__(self, *parts):
        super().__init__()
        self.models, self.weights = torch.nn.ModuleList(m for m, _ in parts), [w for _, w in parts]

    def forward(self, ids):
        return sum(w * m(ids).log_softmax(-1) for m, w in zip(self.models, self.weights))


def distill(run, teacher):
    """OPD with the reverse KL, 256 answers per step."""
    opt = torch.optim.AdamW(run.model.parameters(), lr=run.lr, weight_decay=0.0)
    method = OPD(divergence=reverse_kl)
    for _ in range(run.steps):
        qs = world.fresh_questions(run.rng, 256)
        texts = run.write(qs)
        with torch.no_grad():
            wise = world.distributions(teacher, qs, texts)
        batch = method.prepare([Sample(i, 0.0, torch.zeros(len(a)), extra=dict(teacher=t)) for i, (a, t) in enumerate(zip(texts, wise))])
        loss = torch.stack([method.loss(s, d) for s, d in zip(batch, world.distributions(run.model, qs, texts))]).sum()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(run.model.parameters(), 1.0)
        opt.step()
    return world.exam(run.model)


if __name__ == '__main__':
    torch.set_num_threads(2)
    show = lambda name, x: print(f'{name:52s} {x[0]:6.1%} when sampling, {x[1]:6.1%} greedy', flush=True)
    base, large = world.load('base'), world.load('noisy')
    show('base (the student)', world.exam(base))
    show('large (better, but it makes the same mistakes)', world.exam(large))
    for seed in range(3):
        run = Run(seed)
        run.learn(GRPO(), lambda: (*sample_batch(run.model, run.rng, run.g), ''), steps=100)
        small = copy.deepcopy(run.model)
        print(f'--- seed {seed}')
        show('small: the base after 100 batches of GRPO', world.exam(small))
        mixtures = {f'small + {x} (small - base)': Mixture((small, 1 + x), (base, -x)) for x in (0.25, 0.5, 1.0)}
        mixtures.update({f'large + {w} (small - base)': Mixture((large, 1), (small, w), (base, -w)) for w in (0.5, 1.0, 2.0)})
        for name, m in mixtures.items():
            show(name, world.exam(m))
        for name, teacher in (('large', large), ('small', small), *((n, mixtures[n]) for n in ('small + 0.5 (small - base)', 'large + 1.0 (small - base)', 'large + 2.0 (small - base)'))):
            show(f'  the student after learning from: {name}', distill(Run(seed, lr=1e-3), teacher))
