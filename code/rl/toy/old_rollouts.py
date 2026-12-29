#!/usr/bin/env python3
"""What are the old answers of a finished GRPO run still good for? The question behind STUDENT_MODEL_PATH=.../baseline-mixed-v2r1/step_420 bash run_offline.sh irpo.
  python toy/old_rollouts.py irpo --from grpo          python toy/old_rollouts.py irpo --from base          python toy/old_rollouts.py grpo --from grpo

A GRPO run of 100 batches writes everything down: 25,600 answers with their scores, and its last model. Then a method of train_dpo.py learns for 100 steps from
pairs of these answers, without a single new answer or score. from base: it starts where that run had started, as run_offline.sh does. from grpo: it starts from
that run's last model, which is the reference too. grpo --from grpo: that run simply goes on for another 100 batches, which costs as many scores again. --late:
only the answers of its second half."""
import argparse, json, os, random, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from rl_algos.online import GRPO
from toy import world
from toy.train_dpo import METHODS, different, points, train
from toy.train_online import sample_batch, update

STEPS = 100


def grpo(model, seed, steps, write_down=None, every=10):
    """GRPO as in train_online.py, with the points of train_dpo.py."""
    torch.manual_seed(seed)
    rng, g, method = random.Random(seed + 1), torch.Generator().manual_seed(seed), GRPO()
    opt, curve = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.0), [(0, *world.exam(model))]
    for step in range(1, steps + 1):
        qs, texts, batch = sample_batch(model, rng, g, reward=points)
        if write_down is not None:
            write_down += [(step, qs[k], texts[k:k + 8]) for k in range(0, len(qs), 8)]
        update(model, opt, method, batch, qs, texts)
        if step % every == 0:
            curve.append((step, *world.exam(model)))
            print(f'grpo step {step}: solves {curve[-1][1]:.1%} when sampling, {curve[-1][2]:.1%} greedy', flush=True)
    return curve


def finished(seed):
    """(the last model of the GRPO run, [(step, question, 8 answers)]), kept in the folder for temporary files."""
    path = Path(tempfile.gettempdir()) / f'toy_grpo_{seed}_{STEPS}.pt'
    if not path.is_file():
        model, down = world.load('base'), []
        curve = grpo(model, seed, STEPS, down)
        part = path.with_suffix(f'.{os.getpid()}')
        torch.save(dict(model=model.state_dict(), down=down, curve=curve), part)
        part.rename(path)
    saved, model = torch.load(path, weights_only=True), world.load('base')
    model.load_state_dict(saved['model'])
    return model, saved['down']


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('name', choices=sorted([*METHODS, 'grpo'])); p.add_argument('--from', choices=('base', 'grpo'), default='grpo', dest='source')
    p.add_argument('--late', action='store_true'); p.add_argument('--seed', type=int, default=0); p.add_argument('--steps', type=int, default=STEPS)
    p.add_argument('--set', type=json.loads, default={}, dest='settings'); p.add_argument('--threads', type=int, default=2); p.add_argument('--out')
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    began, (model, down) = time.time(), finished(a.seed)
    if a.name == 'grpo':
        curve = grpo(model if a.source == 'grpo' else world.load('base'), a.seed + 100, a.steps)
    else:
        data = [(q, different(q, texts)) for step, q, texts in down if step > STEPS // 2 or not a.late]
        curve = train(a.name, a.steps, a.seed, settings=a.settings, start=model if a.source == 'grpo' else None, data=data)
    print(f'{a.name} from {a.source}{", late answers" if a.late else ""}: {curve[0][1]:.1%} -> {curve[-1][1]:.1%} in {time.time() - began:.0f} s')
    if a.out:
        with open(a.out, 'a') as f:
            f.write(json.dumps(dict(name=a.name, source=a.source, late=a.late, seed=a.seed, settings=a.settings, curve=curve)) + '\n')
