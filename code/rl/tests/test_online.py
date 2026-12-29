#!/usr/bin/env python3
"""The formulas of rl_algos/online.py against numbers that can be worked out by hand (most of them are examples from the handbook).
  python tests/test_online.py"""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from rl_algos.online import *

failures = 0


def check(name, got, want, tol=1e-3):
    global failures
    got, want = torch.as_tensor(got, dtype=torch.float64).flatten(), torch.as_tensor(want, dtype=torch.float64).flatten()
    good = got.shape == want.shape and bool((got - want).abs().max() <= tol)
    failures += not good
    print(('PASS ' if good else 'FAIL ') + name + ('' if good else f' :: got {got.tolist()}, want {want.tolist()}'))


def group(scores, lengths=None, question=0, ratios=None, ref=None):
    """Answers whose tokens all had probability 0.5 when written."""
    out = []
    for i, r in enumerate(scores):
        n = lengths[i] if lengths else 1
        out.append(Sample(question=question, reward=r, old_logp=torch.full((n,), math.log(0.5)), ref_logp=torch.full((n,), math.log(ref)) if ref else None))
    return out


def gradient(method, s, ratios):
    """d objective / d ln pi of each token, at the given ratios pi/pi_old. Only the gain: without the averaging."""
    logp = (s.old_logp + torch.tensor(ratios).log()).requires_grad_()
    method.gain(s, logp).sum().backward()
    return logp.grad


def full_gradient(method, batch, ratios=None):
    """d loss / d ln pi of every token of a batch, averaging included."""
    kept, out = method.prepare(batch), []
    for i, s in enumerate(kept):
        logp = (s.old_logp + (torch.tensor(ratios[i]).log() if ratios else 0)).requires_grad_()
        method.loss(s, logp).backward()
        out.append(logp.grad)
    return out


# ---- who is compared with whom
r = torch.tensor
check('GRPO: one right answer of four', standardised(r([1., 0, 0, 0])), [1.732, -0.577, -0.577, -0.577])
check('GRPO: two of four', standardised(r([1., 1, 0, 0])), [1, 1, -1, -1])
check('GRPO: no difference, no signal', standardised(r([1., 1, 1, 1])), [0, 0, 0, 0])
check('GRPO: the same for scores whose mean is rounded', max(standardised(torch.full((n,), x)).abs().max() for n in range(2, 17) for x in (0.1, 0.7, 0.9)), 0)
check('floor of the std: differences like noise stay small', standardised(r([0.51, 0.49]), 0.05), [0.2, -0.2])
check('RLOO: two of four', leave_one_out(r([1., 1, 0, 0])), [2 / 3, 2 / 3, -2 / 3, -2 / 3])
check('RLOO: two answers', leave_one_out(r([1., 0])), [1, -1])
b = [s for q in range(4) for s in group([(1, 1, 1, 0)[q]], question=q)]
check('REINFORCE++: one answer per question', [s.adv for s in ReinforcePP().prepare(b)], [0.577, 0.577, 0.577, -1.732])
b = group([1, 1, 1, 0]) + group([1, 1, 0, 0], question=1)
check('REINFORCE++ over raw scores', [s.adv[0] for s in ReinforcePP().prepare(b)][::4], [0.775, 0.775])
check('REINFORCE++ with a baseline', [s.adv[0] for s in ReinforcePPBaseline().prepare(b)][::4], [0.535, 1.069])
for kind in (ReinforcePP, ReinforcePPBaseline):  # to a judge whose noise is 0.05 these are four equal scores
    noise = group([0.70, 0.71]) + group([0.70, 0.71], question=1)
    check(f'{kind.__name__}: the floor of the std holds for a whole batch too', [s.adv for s in kind(std_floor=0.05).prepare(noise)], [-0.1, 0.1] * 2)
for name, kind in ONLINE.items():
    noise = kind(std_floor=0.05).prepare(group([0.70, 0.71]) + group([0.70, 0.71], question=1))
    check(f'{name}: differences like noise give small advantages', max(s.adv.abs().max() for s in noise) < 0.101, True)
b = group([1.0], [3], ref=0.25)
check('REINFORCE++: the KL cost of the rest of the answer is part of the return', ReinforcePP(kl=0.1).returns(b)[0], [1 - 0.1 * k * math.log(2) for k in (3, 2, 1)])

# ---- PPO's clipping
one = group([1.0], [1])[0]
for a, x, want in ((1, 1.5, 0), (1, 1.1, 1.1), (-1, 1.5, -1.5), (-1, 0.6, 0), (1, 0.6, 0.6)):
    one.adv = r(float(a))
    check(f'clipping: A={a}, ratio {x}', gradient(GRPO(), one, [x]), [want])
one.adv = r(1.0)
check('DAPO: 1.25 still learns', gradient(DAPO(), one, [1.25]), [1.25])
check('DAPO: 1.29 does not', gradient(DAPO(), one, [1.29]), [0])
check('CISPO: beyond the limit it keeps the limited weight', gradient(CISPO(), one, [1.5]), [1.2])
check('SAPO: the example of the handbook (tau 4, ratio 1.5)', gradient(SAPO(tau_pos=4.0), one, [1.5]), [0.630])
for tau in (1.0, 4.0, 10.0):
    check(f'SAPO: at ratio 1 the slope is A, for tau {tau}', gradient(SAPO(tau_pos=tau), one, [1.0]), [1])

# ---- the table with two tokens of ratio 2 and 0.5 (handbook, chapter 26). GRPO, CISPO and SAPO are divided by the length there
two = group([1.0], [2])[0]
two.adv = r(1.0)
wide = dict(lo=0.8, hi=1.2)
check('two tokens: GRPO', gradient(GRPO(), two, [2., 0.5]) / 2, [0, 0.25])
check('two tokens: CISPO', gradient(CISPO(), two, [2., 0.5]) / 2, [0.60, 0.25])
check('two tokens: SAPO', gradient(SAPO(tau_pos=4.0), two, [2., 0.5]) / 2, [0.071, 0.105])
check('two tokens: GSPO', gradient(GSPO(**wide), two, [2., 0.5]), [0.5, 0.5])
check('two tokens: LUSPO', gradient(LUSPO(**wide), two, [2., 0.5]), [1, 1])
check('two tokens: VESPO', gradient(VESPO(), two, [2., 0.5]), [1, 1])

# ---- whole answers
long = group([1.0], [1000])[0]
long.adv = r(1.0)
check('GSPO: 1000 steps of 1.01 are 1.01', (long.old_logp + math.log(1.01) - long.old_logp).mean().exp(), 1.01)
check('GSPO: outside its limits the whole answer stops', gradient(GSPO(), long, [1.01] * 1000), [0] * 1000)
check('LUSPO: a longer factor does not bring a stopped answer back', gradient(LUSPO(), long, [1.01] * 1000), [0] * 1000)
check('LUSPO: the limits of the paper, 0.998 and 1.0025', [gradient(LUSPO(), long, [x] * 1000)[0] for x in (1.002, 1.003)], [1.002, 0])
for a, w, want in ((1, 0.5, 1.120), (-1, 0.5, -0.340), (1, 1, 1), (-1, 1, -1)):
    one.adv = r(float(a))
    check(f'VESPO: A={a}, W={w}', gradient(VESPO(), one, [w]), [want])
one.adv = r(1.0)
check('VESPO: an extreme ratio gives 0, not infinity', gradient(VESPO(), one, [1e30]), [0])

# ---- how the answers are averaged: gradients of the whole loss, ratio 1
two_answers = lambda: group([1.0, 0.0], [2, 1])
check('GRPO: the page of the handbook with code', torch.cat(full_gradient(GRPO(), two_answers())), [-0.25, -0.25, 0.5])
check('DAPO: every token the same', torch.cat(full_gradient(DAPO(), two_answers())), [-1 / 3, -1 / 3, 1 / 3])
check('Dr.GRPO: no std, a constant length', torch.cat(full_gradient(DrGRPO(max_length=8), two_answers())), [-0.5 / 16, -0.5 / 16, 0.5 / 16])
check('GSPO: 1/T inside', torch.cat(full_gradient(GSPO(), two_answers())), [-0.25, -0.25, 0.5])
check('LUSPO: 1/T gone', torch.cat(full_gradient(LUSPO(), two_answers())), [-0.5, -0.5, 0.5])
check('RLOO: the whole answer', torch.cat(full_gradient(RLOO(), two_answers())), [-0.5, -0.5, 0.5])
a, b2 = two_answers(), group([1.0, 0.0], [1, 1], question=1)
check('GRPO: each question counts the same', torch.cat(full_gradient(GRPO(), a + b2)), [-0.125, -0.125, 0.25, -0.25, 0.25])
check('DAPO: a question without a difference is left out', len(DAPO().prepare(group([1, 1]) + group([1, 0], question=1))), 2)
check('DAPO: nothing left', len(DAPO().prepare(group([1, 1]))), 0)
for name, kind in ONLINE.items():
    m, g = kind(), []
    for score in (1, 0.7, 0.9):
        kept = m.prepare(group([score] * 5, [2, 3, 1, 2, 1], ref=0.5))
        g += [torch.autograd.grad(m.loss(s, x := s.old_logp.clone().requires_grad_()), x)[0].abs().max() for s in kept]
    check(f'{name}: all answers equally good, no gradient', max(g, default=0), 0)

# ---- the distance to the reference model
s = group([1.0], [1], ref=0.1)[0]
s.old_logp = r([0.3]).log()
s.adv, s.share = r(0.0), 1.0
check('KL estimate of one token: x - 1 - ln x with x = 1/3', GRPO(kl=1.0).loss(s, r([0.3]).log()), 0.432)
m, s = GRPO(kl=0.5), group([1.0, 1.0], [4, 2], ref=0.4)
want = 0.5 * (0.8 - 1 - math.log(0.8))
check('KL: averaged like the rest, token method', sum(m.loss(x, x.old_logp) for x in m.prepare(s)), want)
m = GSPO(kl=0.5)
check('KL: averaged like the rest, sequence method', sum(m.loss(x, x.old_logp) for x in m.prepare(group([1.0, 1.0], [4, 2], ref=0.4))), want)


def pull(kind, n):
    """How hard the KL term pulls at one token of an answer of n tokens, next to an advantage of 1."""
    batch, g = group([1.0, 0.0], [n, n], ref=0.4), []
    for m in (kind(), kind(kl=1.0)):
        s = m.prepare(batch)[0]
        g.append(torch.autograd.grad(m.loss(s, x := s.old_logp.clone().requires_grad_()), x)[0][0])
    return (1 - g[1] / g[0]) * s.adv.flatten()[0]


for name, kind in ONLINE.items():
    if name != 'reinforce_pp':  # there it is part of the return
        want = math.log(0.5 / 0.4) if name == 'reinforce_pp_baseline' else 1 - 0.4 / 0.5
        check(f'{name}: the KL term weighs the same in a short and in a long answer', [pull(kind, n) for n in (2, 200)], [want] * 2)

# ---- the share of every answer adds up, whatever the order
torch.manual_seed(0)
for name, kind in ONLINE.items():
    m = kind(**({'kl': 0.1} if name != 'x' else {}))
    batch = [Sample(question=i // 4, reward=float(torch.rand(())), old_logp=-torch.rand(int(torch.randint(2, 9, ()))), ref_logp=None) for i in range(12)]
    for s in batch:
        s.ref_logp = s.old_logp - 0.1 * torch.rand_like(s.old_logp)
    now = {id(s): s.old_logp + 0.05 * torch.randn_like(s.old_logp) for s in batch}
    a = sum(m.loss(s, now[id(s)]) for s in m.prepare(batch))
    b = sum(m.loss(s, now[id(s)]) for s in reversed(m.prepare(batch[::-1])))
    check(f'{name}: finite, and the same in any order', a, b, 1e-5)

# ---- a batch in parts
batch = [s for q, n in enumerate((4, 2, 3, 4)) for s in group([1, 0, 0, 1][:n], question=q)]
cut = portions(batch, 3)
check('parts: whole questions, every answer in one of them', [len(some) for some, _ in cut] + [len({s.question for s in some}) for some, _ in cut], [8, 2, 3, 2, 1, 1])
check('parts: a smaller part is weighed up to the size of the batch', [factor for _, factor in cut], [13 / 8, 13 / 2, 13 / 3])
check('parts: not more than there are questions', len(portions(batch, 9)), 4)
check('one part: the batch as it is', [len(portions(batch, 1)[0][0]), portions(batch, 1)[0][1], portions(batch, 1)[0][0] == batch], [13, 1, True])
mixed = batch[::2] + batch[1::2]  # as in the toy world with LUFFY, where the teacher's answers stand behind all others
check('one part: also where the answers to a question do not stand together', [id(s) for s in portions(mixed, 1)[0][0]] == [id(s) for s in mixed], True)
check('parts: whole questions there too', [sorted({s.question for s in some}) for some, _ in portions(mixed, 2)], [[0, 2], [1, 3]])


def refused(**settings):
    try:
        GRPO(**settings)
    except ValueError:
        return 1
    return 0


check('passes and parts: only whole numbers above 0',
      [refused(**x) for x in (dict(parts=0), dict(parts='4'), dict(passes=2.5), dict(passes=0), dict(passes=2, parts=3))], [1, 1, 1, 1, 0])

# ---- settings are looked at before the first batch is written and paid for
for wrong in (dict(nonsense=1), dict(nonsense=len), dict(gain=2), dict(passes=0)):
    try:
        ONLINE['grpo'](**wrong)
        refused = False
    except (TypeError, ValueError):
        refused = True
    check(f'refused: GRPO with {", ".join(wrong)}', refused, True)

print('RESULT:', 'all passed' if not failures else f'{failures} FAILED')
sys.exit(1 if failures else 0)
