#!/usr/bin/env python3
"""rl_algos/data.py against numbers that can be worked out by hand (those of the handbook's chapters 7 and 21 among them).
  python tests/test_data.py"""
import math, sys
from fractions import Fraction
from itertools import count
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from rl_algos.data import *
from rl_algos.online import DAPO, GRPO, Sample

torch.set_num_threads(2)
failures = 0


def check(name, got, want, tol=1e-4):
    global failures
    if isinstance(want, (torch.Tensor, float, int)) or want and all(isinstance(x, (float, int)) for x in want):
        got, want = (torch.as_tensor(x, dtype=torch.float64).flatten() for x in (got, want))
        good = got.shape == want.shape and bool((got - want).abs().max() <= tol)
    else:
        good = got == want
    failures += not good
    print(('PASS ' if good else 'FAIL ') + name + ('' if good else f' :: got {got}, want {want}'))


def group(scores, lengths=None, question=0):
    return [Sample(question=question, reward=r, old_logp=torch.full((lengths[i] if lengths else 1,), math.log(0.5))) for i, r in enumerate(scores)]


def slope(method, p, s=None):
    """d objective / d ln pi of every token, for advantage 1 and the given probabilities pi. s: an own answer, else a foreign one."""
    s = s or foreign(0, 1.0, len(p))
    s.adv, logp = torch.tensor(1.0), torch.tensor(p).log().requires_grad_()
    method.gain(s, logp).sum().backward()
    return logp.grad


# ---- supervised learning
batch = SFT().prepare([foreign(0, 1.0, 2), foreign(1, 1.0, 1)])
logps = [torch.tensor([0.5, 0.25]).log().requires_grad_(), torch.tensor([0.5]).log().requires_grad_()]
loss = sum(SFT().loss(s, lp) for s, lp in zip(batch, logps))
loss.backward()
check('SFT: the mean surprise per token, (ln 2 + ln 4 + ln 2) / 3', loss.item(), 4 * math.log(2) / 3)
check('SFT: every token pulls the same', torch.cat([lp.grad for lp in logps]), [-1 / 3] * 3)

# ---- STaR. The model knows 1+1, fails 2+2 and 3+3 (3+3 even with the result in front of it)
said = {'1+1=': '2', '2+2=': '5', '3+3=': '7', '[4]2+2=': '4', '[6]3+3=': '8'}
asked = []
write = lambda prompts: [asked.append(p) or said[p] for p in prompts]
right = lambda q, a: a == str(2 * int(q[0]))
solved, helped = star_round(['1+1=', '2+2=', '3+3='], write, right, hint=lambda q: f'[{2 * int(q[0])}]{q}')
check('STaR: what it solved alone', solved, [('1+1=', '2')])
check('STaR: what it solved with the hint, and the hint is not in the pair', helped, [('2+2=', '4')])
check('STaR: the hint is only given where the model failed', asked, ['1+1=', '2+2=', '3+3=', '[4]2+2=', '[6]3+3='])
check('STaR without rationalisation (algorithm 2)', star_round(['1+1=', '2+2='], write, right), ([('1+1=', '2')], []))
asked.clear()
check('STaR: nothing failed, nothing to rationalise', (star_round(['1+1='], write, right, hint=str), asked), (([('1+1=', '2')], []), ['1+1=']))
check('STaR: nothing solved', star_round(['3+3='], write, right), ([], []))

# ---- rejection sampling
b = group([0.2, 0.9, 0.7], question=0) + group([0.4, 0.3], question=1) + group([0.8, 0.8], question=2)
check('rejection sampling: the best one of each question, if it is good enough', [b.index(s) for s in best_answers(b, least=0.6)], [1, 5])
check('rejection sampling: the two best', [s.reward for s in best_answers(b, least=0.6, keep=2)], [0.9, 0.7, 0.8, 0.8])
check('rejection sampling: nobody is good enough', best_answers(b, least=0.95), [])

# ---- TTRL: the votes of chapter 21. 408 is right, twice in five answers
check('vote: the wrong answers agree, 418 wins 3 to 2', vote([418, 418, 418, 408, 408]), ([1.0, 1, 1, 0, 0], 418))
check('vote: the wrong answers differ, 408 wins with 2', vote([418, 398, 388, 408, 408]), ([0.0, 0, 0, 1, 1], 408))
check('vote: 0.5 and 1/2 are one result', vote([Fraction('0.5'), Fraction('1/2'), Fraction(3)]), ([1.0, 1, 0], Fraction(1, 2)))
check('vote: answers without a result have no vote and score 0', vote([None, None, None, 7]), ([0.0, 0, 0, 1], 7))
check('vote: no result at all', vote([None, None]), ([0.0, 0], None))
check('vote: everybody agrees, GRPO learns nothing', GRPO().compare(torch.tensor(vote([5, 5, 5])[0])), [0] * 3)
truth = [float(r == 408) for r in (418, 398, 388, 418, 408)]
check('lucky hit: the elected 418 is wrong, but 2 of 5 scores are still right', sum(a == b for a, b in zip(vote([418, 398, 388, 418, 408])[0], truth)), 2)

# ---- LUFFY
m = LUFFY(max_length=10)
b = group([0, 0, 0], [2, 1, 1]) + [foreign(0, 1.0, 2)]
m.prepare(b)
check('LUFFY: compared in one group, no std (1 of 4 right)', [s.adv for s in b], [-0.25, -0.25, -0.25, 0.75])
check('LUFFY: a constant length', [s.share for s in b], [1 / 40] * 4)
check('LUFFY: weight gamma pi / (pi + gamma)^2 of a foreign token', slope(m, [0.01, 0.1, 0.9]), [0.001 / 0.0121, 0.25, 0.09])
check('LUFFY without shaping: weight pi', slope(LUFFY(gamma=None), [0.01, 0.1, 0.9]), [0.01, 0.1, 0.9])
even = math.sqrt(0.1) - 0.1
check('LUFFY: the shaping helps tokens below pi = sqrt(gamma) - gamma = 0.216', slope(m, [even]), [even])
alien = foreign(0, 1.0, 1)
alien.adv = torch.tensor(1.0)
logits = torch.tensor([[0.0, math.log(9)]], requires_grad=True)  # the foreign token has pi = 0.1
m.gain(alien, logits.log_softmax(-1)[:, 0]).sum().backward()
check("LUFFY, eq. 8: the logit's slope f'(pi) pi (1 - pi) A", logits.grad, [0.25 * 0.9, -0.25 * 0.9])
check('LUFFY, eq. 6: own answers are clipped (ratio 1.5)', slope(m, [0.75], group([1.0])[0]), [0])
check('LUFFY, sec. E.1: they are not', slope(LUFFY(lo=0, hi=math.inf), [0.75], group([1.0])[0]), [1.5])
check('LUFFY: foreign answers never are (ratio 0.9 to an unknown writer)', slope(LUFFY(gamma=None), [0.9]), [0.9])
b = group([1, 1, 1]) + [foreign(0, 1.0, 1)]
m.prepare(b)
check('LUFFY: the student succeeds, the foreign answer has faded', [abs(s.adv) for s in b], [0] * 4)
b = group([1, 1, 0]) + [foreign(0, 1.0, 1)]
m.prepare(b)
g = [torch.autograd.grad(m.loss(s, x := torch.tensor([0.5]).log().requires_grad_()), x)[0].item() for s in b]
check('LUFFY: direction, right answers up and wrong ones down', [x < 0 for x in g], [1, 1, 0, 1])

# ---- the penalty for length: the setting of the paper, 16384 free and 4096 of a buffer
penalty = lambda n, **kw: overlong_penalty(n, 20480, 4096, **kw)
check('length: 0 up to 16384, then a straight line', [penalty(n) for n in (0, 16384, 17408, 18432)], [0, 0, -0.25, -0.5])
check('length: -1 from 20480 on', [penalty(n) for n in (20480, 30000)], [-1, -1])
check('length: right, but 2048 tokens into the buffer', 1 + penalty(16384 + 2048), 0.5)
check('length: half the factor', penalty(18432, factor=0.5), -0.25)
a = GRPO().compare(torch.tensor([1 + penalty(18432)] * 4))
check('length: all answers equally long, all right: the penalty teaches nothing', a, [0] * 4)

# ---- dynamic sampling. Of the questions one in `rate` has answers with different scores
def questions(rate, at_least=1):
    number = count(1)
    scores = lambda: [1, 0, 0, 1] if next(number) % rate == 0 else [1, 1, 1, 1]
    return lambda n: [s for i in range(max(n, at_least)) for s in group(scores(), question=i)]


useful = DAPO().informative
batch, price = dynamic_sampling(questions(2), useful, wanted=32, most=1000)
check('dynamic sampling: one in two is of use, 32 cost 64', [price['asked'], len(batch)], [64, 128])
check('dynamic sampling: what was written for nothing', [price['answers_wasted'], price['tokens_wasted']], [128, 128])
check('dynamic sampling: every question has its own number', sorted({s.question for s in batch}), list(range(32)))
check('dynamic sampling: one in four is of use, 64 cost 256', dynamic_sampling(questions(4), useful, wanted=64, most=1000)[1]['asked'], 256)
batch, price = dynamic_sampling(questions(2, at_least=8), useful, wanted=3, most=1000)
check('dynamic sampling: 8 asked at once and 3 wanted, the fourth of use is wasted too', [len(batch), price['asked'], price['answers_wasted']], [12, 8, 20])
batch, price = dynamic_sampling(questions(10 ** 9), useful, wanted=32, most=100)
check('dynamic sampling: a model that solves everything, it gives up', [len(batch), price['asked']], [0, 128])
strict = DAPO(min_std=0.05).informative
check('dynamic sampling: the noise of a judge is no difference', len(dynamic_sampling(lambda n: group([0.50, 0.52]), strict, 1, 5)[0]), 0)

print('RESULT:', 'all passed' if not failures else f'{failures} FAILED')
sys.exit(1 if failures else 0)
