#!/usr/bin/env python3
"""The constants for summaries of 600 tokens in meeting/train_offline.py. No other test looks at them: the rehearsal has others, for its shorter texts.
  python tests/test_constants.py

Of a pair whose order can only be told two times in three, how far apart does a method want the two summaries? DPO's answer is ln 2 / beta. The others are asked
the same: the expected loss, two parts with the right label and one with the wrong one, over all leads from 0 to 600 nats, and where it is smallest."""
import ast, json, math, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch
from rl_algos.dpo import DPO_VARIANTS, OLDER, Answer, Group

text = (ROOT / 'meeting' / 'train_offline.py').read_text(encoding='utf-8')
found = {node.targets[0].id: eval(compile(ast.Expression(node.value), 'train_offline.py', 'eval')) for node in ast.parse(text).body
         if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', '') in ('DEFAULTS', 'LONG')}
LONG, ROWS, failures = found['LONG'], {**{n: found['DEFAULTS'][n] for n in OLDER}, **found['LONG']}, 0


def check(name, good, detail=''):
    global failures
    failures += not good
    print(('PASS ' if good else 'FAIL ') + name + ('' if good else f' :: {detail}'))


def loss(name, up, down, n=600, scores=(0.7, 0.5), leaves=False):
    """The loss of one pair whose two summaries have gained so many nats, the better one first. leaves: and its slope at a token of each."""
    logp = [torch.full((n,), -0.43, dtype=torch.float64, requires_grad=leaves) for _ in range(2)]
    some = [Answer(x, x.detach() - gain / n, s, dict(precision=s, recall=s), apart=torch.zeros_like(x), sharp=x.detach()) for x, gain, s in zip(logp, (up, down), scores)]
    method = {**OLDER, **DPO_VARIANTS}[name](**{k: v for k, v in ROWS[name].items() if k != 'lr'}, **(dict(draw=False, keep=1.0) if name == 'beta_dpo' else {}))
    out = method.loss([Group(some, [(0, 1)], 'a')])
    return (out.item(), [0.0 if g is None else g.mean().item() for g in torch.autograd.grad(out, logp, allow_unused=True)]) if leaves else out.item()


def rest(name):
    """The lead, in nats, at which a pair that is labelled the right way round two times in three stays where it is."""
    return min(range(0, 601), key=lambda lead: 2 * loss(name, lead / 2, -lead / 2) + loss(name, -lead / 2, lead / 2))


check('every variant but step_dpo has constants', LONG.keys() == DPO_VARIANTS.keys() - {'step_dpo'}, LONG.keys() ^ DPO_VARIANTS.keys())
alone = 'kto bco apo sppo nca npo'.split()  # they look at every summary by itself
for name in ROWS:
    if name in ('simpo', 'orpo', 'cpo', 'rrhf', 'pro') or name in alone:  # and the first five have no reference model to measure from
        continue
    lead = rest(name)
    low, high = dict(aot=(20, 40), dpop=(35, 60), spin=(30, 40), trdpo=(20, 30), modpo=(100, 220)).get(name, (45, 125))  # see the comment above LONG
    check(f'{name}: rests at a lead of {lead} nats, {lead / 600:.2f} per token', low <= lead <= high, (low, high))
for name in ROWS:
    value, (up, down) = loss(name, 0, 0, leaves=True)
    check(f'{name}: at the start the better one is pulled up and the worse one down', up < 0 and (down > 0 or name in ('rrhf',)), (up, down))  # rrhf: equal means are in order
check('dpop: a better summary 5 nats below its start is held twice as strongly, not fifty times', math.isclose(-(a := loss('dpop', -5, -30, leaves=True)[1])[0] / a[1], 2, rel_tol=1e-6), a)
check('npo: the imitation is stronger than the push down', (a := loss('npo', 0, 0, leaves=True)[1])[0] < -a[1], a)
check('sppo: the goals are 500 nats away', math.isclose(loss('sppo', 500, -500, leaves=True)[1][0], 0, abs_tol=1e-6))
check('irpo and mpo: the imitation of a mean per token is a third of the pull at the start', all(0.2 < -(sum(loss(n, 0, 0, leaves=True)[1])) / loss(n, 0, 0, leaves=True)[1][1] < 0.4 for n in ('irpo', 'mpo')),
      [loss(n, 0, 0, leaves=True)[1] for n in ('irpo', 'mpo')])

# ---- a setting that turns a loss with a goal into one that fades gets the beta of the others
made = dict(LONG=LONG)
exec(text[text.index('def constants(name, given):'):text.index("if METHOD not in {**DEFAULTS, **VARIANTS}:")], made)
check('gpo with savage: the beta of irpo, not that of the square', made['constants']('gpo', dict(kind='savage'))['beta'] == 0.01 and made['constants']('gpo', {})['beta'] == 1 / 220 == made['constants']('group_dpo', dict(squared=True))['beta'])
print('RESULT:', 'all passed' if not failures else f'{failures} FAILED')
sys.exit(1 if failures else 0)
