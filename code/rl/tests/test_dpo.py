#!/usr/bin/env python3
"""The variants of DPO in rl_algos/dpo.py against numbers that were worked out without this code: with a pocket calculator from the papers' formulas, or by a second
version of every loss that was written from the papers alone. And what must be true of them whatever the numbers are.
  python tests/test_dpo.py"""
import inspect, math, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from rl_algos.choose import rejection_sampling
from rl_algos.dpo import *
from rl_algos.online import Sample
from rl_algos.preference import dpo, ipo, token_weights

torch.set_num_threads(2)
failures = 0
ln, D = math.log, DPO_VARIANTS


def check(name, good, detail=''):
    global failures
    failures += not good
    print(('PASS ' if good else 'FAIL ') + name + ('' if good else f' :: {detail}'))


def answer(gain=0.0, logp=(-1.0, -2.0, -0.5), score=0.0, **more):
    """An answer whose tokens have these ln pi and which has gained this much against the reference in all. logp may be (tokens, the sum of all)."""
    logp = torch.tensor([logp[1] / logp[0]] * logp[0] if isinstance(logp[0], int) else logp, dtype=torch.float64)
    return Answer(logp, logp - gain / len(logp), score, **more)


def told(variant, *groups):
    """(loss, its slope at a token of every answer). A group is a list of answers, of which the first is better than the second, or a Group."""
    groups = [g if isinstance(g, Group) else Group(list(g), [(0, 1)]) for g in groups]
    answers = [a for g in groups for a in g.answers]
    leaves = [a.logp.detach().clone().requires_grad_() for a in answers]
    for a, x in zip(answers, leaves):
        a.logp = x
    loss = variant.loss(groups)
    slopes = torch.autograd.grad(loss, leaves, allow_unused=True)
    for a, x in zip(answers, leaves):
        a.logp = x.detach()
    return loss.item(), [0.0 if s is None else s.mean().item() for s in slopes]


def same(name, variant, groups, loss, slopes=(), tol=2e-6):
    got, pull = told(variant, *groups)
    good = abs(got - loss) <= tol * max(1, abs(loss)) and all(abs(a - b) <= tol * max(1, abs(b)) for a, b in zip(pull, slopes))
    check(name, good, f'got {got:.7f} {[round(x, 7) for x in pull]}, want {loss} {list(slopes)}')


def pair(delta, **better):
    """Two answers whose lead is delta: a pair for the variants that only look at that."""
    return [answer(delta / 2, **better), answer(-delta / 2)]


class Plain(Curve):
    """DPO"""


# ---------------------------------------------------------------- how much lead is enough
same('slic: 0.5 nats ahead, half of the margin is missing, and 20 nats of imitation', D['slic'](), [[answer(logp=(5, -20.0)), answer(logp=(4, -20.5))]], 0.5 + 20, [-2, 1])
same('slic: beyond the margin only the imitation is left', D['slic'](lam=0.1), [[answer(logp=(5, -20.0)), answer(logp=(4, -24.0))]], 2, [-0.1, 0])
same('slic, normed: half of the way', D['slic'](normed=True), [pair(5)], 0.5, [-0.1, 0.1])
same('slic, normed: beyond the goal nothing pulls', D['slic'](normed=True), [pair(12)], 0, [0, 0])
for kind, half, two in (('logistic', 0.474077, 0.126928), ('exponential', 0.606531, 0.135335), ('hinge', 0.5, 0), ('squared', 0.25, 1), ('truncated_quadratic', 0.25, 0), ('savage', 0.142537, 0.014209)):
    same(f'gpo, {kind}: at 0.5 and at 2', D['gpo'](kind=kind, beta=1), [pair(0.5)], half)
    same(f'gpo, {kind}: at 2', D['gpo'](kind=kind, beta=1), [pair(2)], two)
# An answer three times as likely as before and one a third as likely: u = 3 and 1/3.
three = [[answer(ln(3)), answer(-ln(3))]]
same('fdpo, js: ln 2u/(1+u) is ln 1.5 and ln 0.5, together ln 3', D['fdpo'](beta=1), three, ln(4 / 3))
same('fdpo, forward: -1/u is -1/3 and -3', D['fdpo'](kind='forward', beta=1), three, ln(1 + math.exp(-8 / 3)))
same('fdpo, alpha 1/2: 2 (1 - 1/sqrt 3) and 2 (1 - sqrt 3)', D['fdpo'](kind='alpha', beta=1), three, ln(1 + math.exp(-2 * (3 ** 0.5 - 3 ** -0.5))))
same('fdpo, js: an answer that has gained 30 nats is not pulled any higher, one that has lost 30 still falls', D['fdpo'](beta=0.1), [[answer(30), answer(-30)]],
     ln(1 + math.exp(-0.1 * (30 + 0))), [0, 0.1 / (1 + math.exp(3))])
got, pull = told(D['fdpo'](kind='forward', beta=0.1), [answer(-500), answer(0)])
check('fdpo, forward: an answer that has become impossible gives a large number, not infinity', math.isfinite(got) and all(map(math.isfinite, pull)), (got, pull))
for delta, beta, flipped, loss, slope in ((2, 0.1, 0.1, 0.618139, -0.0350166), (-3, 0.5, 0.1, 1.551413, -0.358787), (30, 0.1, 0.2, 0.648587, 0.0152574), (0, 0.1, 0.3, 0.693147, -0.02)):
    same(f'cdpo: lead {delta}, {flipped:.0%} wrong labels', D['cdpo'](beta=beta, flipped=flipped), [pair(delta)], loss, [slope, -slope])
same('cdpo: its goal is a lead of ln 9 / beta', D['cdpo'](beta=0.1), [pair(ln(9) / 0.1)], 0.325083, [0, 0])
for delta, beta, flipped, loss, slope in ((2, 0.1, 0.1, 0.573139, -0.0575166), (-3, 0.5, 0.1, 1.888913, -0.471287), (30, 0.1, 0.2, -0.951413, -0.0380759), (0, 0.1, 0.4, 0.693147, -0.25)):
    same(f'robust_dpo: lead {delta}, {flipped:.0%} wrong labels', D['robust_dpo'](beta=beta, flipped=flipped), [pair(delta)], loss, [slope, -slope])
for delta in (-7, 0.5, 20):
    right, wrong, plain = (told(v, pair(x))[0] for v, x in ((D['robust_dpo'](flipped=0.3), delta), (D['robust_dpo'](flipped=0.3), -delta), (Plain(), delta)))
    check(f'robust_dpo: with 3 of 10 labels turned round it is on average the loss DPO has with the right ones (lead {delta})', math.isclose(0.7 * right + 0.3 * wrong, plain, rel_tol=1e-9))
for delta, beta, full, loss, slope in ((2, 0.1, False, 0.0943472, -0.00544012), (2, 0.1, True, 1.692991, -0.097619), (0, 0.1, True, 1.890618, -0.0996904), (-3, 0.5, True, 3.203888, -0.319949)):
    same(f'udpo: lead {delta}, {"full" if full else "as it is"}', D['udpo'](beta=beta, full=full), [pair(delta)], loss, [slope, -slope])
same('udpo: 2 of 7 labels may be wrong', D['udpo'](beta=0.5, flipped=2 / 7, full=False), [pair(-3)], 0.674413, [-0.087827])
same('udpo: a hopeless pair costs -ln a and pulls no more', D['udpo'](full=False), [pair(-400)], -ln(0.8), [0, 0], 1e-9)
# EXO. The model finds the better answer 3 times as likely: 0.75 ln(0.75/0.9) + 0.25 ln(0.25/0.1)
same('exo: the KL from the labels 0.9 and 0.1 to the belief 0.75 and 0.25', D['exo'](beta=1, flipped=0.1), [pair(ln(3))], 0.75 * ln(0.75 / 0.9) + 0.25 * ln(2.5))
same('exo: right when the model believes what the labels say', D['exo'](beta=1, flipped=0.1), [pair(ln(9))], 0, [0, 0])
three = [Group([answer(ln(2), score=0.1 * ln(2)), answer(0, score=0.0), answer(0, score=0.0)], [])]
same('exo, listed: the scores say 1/2 1/4 1/4 and so does the model', D['exo'](beta=1, listed=True), three, 0, [0, 0, 0])
for delta, loss, slope in ((-10, 0.974108, -0.031095), (-2, 0.787402, 0.008172), (0, 0.846574, 0.039213), (1, 0.875181, 0.014270), (10, 0.606525, -0.030320), (40, 0.135335, -0.006767)):
    same(f'discopop: lead {delta}', D['discopop'](), [pair(delta)], loss, [slope, -slope])
check('discopop: with tau 0.2 it has no dent', all(told(D['discopop'](tau=0.2), pair(x))[1][0] < 0 for x in range(-100, 100)))
two = [[answer(5, logp=(3, -100.0)), answer(20, logp=(3, -90.0))], [answer(30, logp=(3, -80.0)), answer(-5, logp=(3, -100.0))]]
same('aot: the lowest better one against the lowest worse one, the highest against the highest', D['aot'](beta=0.1), two, 0.313262, [-0.013447, 0.013447, -0.013447, 0.013447])
same('aot, paired: the leads of the model against those of the reference', D['aot'](beta=0.1, paired=True), two, 0.337745, [-0.018877, 0.018877, -0.009121, 0.009121])
same('dpo on the same pairs, of which one is the wrong way round', Plain(beta=0.1), two, 0.865582)
# beta-DPO. M = 0.1 0.2 0.3 0.4 1.0, mean 0.4. The four nearest to it have the mean 0.25, so beta is 1 + 0.6 (0.25 - 0.4) = 0.91 of itself.
v, five = D['beta_dpo'](draw=False), [pair(x) for x in (1, 2, 3, 4, 10)]
same('beta_dpo, first batch: the unusual pair is left out, and beta is 0.91 of itself', v, five, sum(ln(1 + math.exp(-0.91 * m)) for m in (0.1, 0.2, 0.3, 0.4)) / 4,
     [*sum(([-0.091 / 4 / (1 + math.exp(0.91 * m)), 0.091 / 4 / (1 + math.exp(0.91 * m))] for m in (0.1, 0.2, 0.3, 0.4)), []), 0, 0])
v.remember([Group(p, [(0, 1)]) for p in five])
check('beta_dpo: what it remembers are the mean and the spread', math.isclose(v.memory['middle'], 0.4) and math.isclose(v.memory['wide'], 0.3535534, rel_tol=1e-6), v.memory)
# second batch: M = 0.7 0.8 0.9 1.0 1.6 with the mean 1.0. The running mean is 0.9 x 0.4 + 0.1 x 1.0 = 0.46; nearest to it are 0.7 to 1.0 with the mean 0.85
same('beta_dpo, second batch: clearer pairs than before, so a larger beta: 1 + 0.6 (0.85 - 0.46)', v, [pair(x) for x in (7, 8, 9, 10, 16)],
     sum(ln(1 + math.exp(-1.234 * m)) for m in (0.7, 0.8, 0.9, 1.0)) / 4)
same('beta_dpo: beta does not fall below a hundredth', D['beta_dpo'](alpha=100, draw=False), five, sum(ln(1 + math.exp(-0.01 * m)) for m in (0.1, 0.2, 0.3, 0.4)) / 4)
v.remember([Group(pair(x), [(0, 1)]) for x in (7, 8, 9, 10, 16)])
check('beta_dpo: the running mean goes on after the first batch', math.isclose(v.memory['middle'], 0.46) and v.memory['step'] == 2, v.memory)
# the draw of the paper: 4 of 5 pairs, and the chance to be left out grows with the distance from the running mean 0.4
v, out = D['beta_dpo'](beta=0.1), [0] * 5
for step in range(3000):
    v.memory = dict(middle=0.4, wide=0.35, step=step)
    _, slopes = told(v, *five)
    if step == 0:
        check('beta_dpo: one step draws the same pairs however often it is asked', slopes == told(v, *five)[1])
    out = [n + (x == 0) for n, x in zip(out, slopes[::2])]
check('beta_dpo: four pairs of five are drawn, the one that is far away seldom but not never', sum(out) == 3000 and 0.35 < out[4] / 3000 < 0.9 and out[4] > 2 * max(out[:4]), out)
v = D['beta_dpo'](keep=0.5)
check('beta_dpo: at the very start, where all pairs are alike, any of them', len({tuple(told(setattr(v, 'memory', dict(step=k)) or v, *[pair(0) for _ in range(4)])[1]) for k in range(20)}) > 3)
kinds = lambda: [Group(pair(d), [(0, 1)], s) for d, s in ((0.5, 'a'), (-1, 'a'), (2, 'b'))]
v = D['group_dpo'](beta=1)
same('group_dpo: the source with the larger loss counts more', v, kinds(), 0.582898, [-0.112259, 0.112259, -0.217375, 0.217375, -0.0483146, 0.0483146])
v.remember(kinds())
check('group_dpo: the new weights are kept', math.isclose(v.memory['a'], 0.594686, abs_tol=1e-6) and math.isclose(v.memory['b'], 0.405314, abs_tol=1e-6), v.memory)
same('group_dpo: only half of the weight follows the losses', D['group_dpo'](beta=1, robust=0.5), kinds(), 0.528614, [-0.0988944, 0.0988944, -0.191496, 0.191496, -0.056754, 0.056754])
v.memory = dict(a=0.8, b=0.2)
v.remember([Group(pair(0), [(0, 1)], 'c')])
check('group_dpo: a new source begins with the average weight, the others keep their proportion', math.isclose(v.memory['c'], 1 / 3) and math.isclose(v.memory['a'] / v.memory['b'], 4), v.memory)
same('group_dpo, squared: IPO', D['group_dpo'](squared=True, beta=0.1), [Group(pair(4), [(0, 1)], 'a')], 0.36, [-0.12, 0.12])

# ---------------------------------------------------------------- something that holds the good answer
long = lambda gain, all, n=600: answer(gain, logp=(n, float(all)))
same('irpo: at the start', D['irpo'](), [[long(0, -300), long(0, -300)]], 1.193147, [-0.0516667, 0.05])
same('irpo: 10 nats ahead', D['irpo'](), [[long(10, -240), long(0, -300)]], 0.713262, [-0.0285608, 0.0268941])
same('irpo as Llama 3 has it: alpha 0.2', D['irpo'](alpha=0.2), [[long(10, -240), long(0, -300)]], 0.393262, [-0.0272275, 0.0268941])
same('irpo as Regularized Preference Optimization: the whole sum with 0.005 beta', D['irpo'](beta=0.01, alpha=5e-5, whole=True), [[long(20, -240), long(0, -300)]], 0.610139, [-0.00455166, 0.00450166])
for win, lose, loss, slopes in ((2, -1, 0.341154, (-0.0867151, 0.0867151)), (-0.1, -3.1, 1.037488, (-9.878541, 0.193697)), (-2, -1, 30.3, (-15.3, 0.3)), (0, 0, 0.693147, (-0.15, 0.15))):
    same(f'dpop: the better answer has {win:+} nats', D['dpop'](), [[answer(win), answer(lose)]], loss, slopes)
same('cpo: no reference model, 5 nats ahead', D['cpo'](), [[answer(logp=(40, -20.0)), answer(logp=(50, -25.0))]], 0.974077, [-0.0627541, 0.0377541])
same('cpo: the shorter answer is likelier by its length alone, and pulls as if it were wrong', D['cpo'](), [[answer(logp=(600, -300.0)), answer(logp=(500, -250.0))]], 5.506715, [-0.1009974, 0.0993307])
two = [[answer(10), answer(-10)], [answer(-20), answer(-40)]]
v = D['bco']()
same('bco: good or bad, against the middle of all of them', v, two, 1.052967, [-0.003793, 0.031123, -0.031123, 0.003793])
v.remember([Group(p, [(0, 1)]) for p in two])
check('bco: the middle is kept', math.isclose(v.memory['middle'], -1.5), v.memory)
v.memory['middle'] = 0.0
same('bco: with 0 in the middle it is the ordinary classifier', v, two, 1.385801)
v.remember([Group(p, [(0, 1)]) for p in two])
check('bco: a tenth of the way to the new middle', math.isclose(v.memory['middle'], -0.15), v.memory)
v = D['mpo']()
same('mpo: at the start', v, [[long(0, -240), long(0, -300)]], 1.231777, [-0.0516667, 0.05])
same('mpo: 6 and -4 nats, the middle is 0.1', v, [[long(6, -240), long(-4, -300)]], 0.840240, [-0.0307328, 0.0290661])
same('sppo: each of the two is 500 nats from its goal', D['sppo'](), [[answer(), answer()]], 500000, [-1000, 1000])
four = lambda: [Group([answer(r, score=s) for r, s in ((1, 0.8), (0, 0.7), (0, 0.6), (-2, 0.5))], [(0, 3), (1, 2)])]
same('sppo, not hard: every answer with the win rate that its score gives', D['sppo'](hard=False, beta=0.1), four(), 1.252192)
same('nca: four answers with their scores', D['nca'](heat=0.1, beta=1), four(), 1.201120, [0.009589, 0.006559, 0.081428, 0.001564])
same('nca, contrast: InfoNCA', D['nca'](heat=0.1, beta=1, contrast=True), four(), 0.999927, [-0.083861, -0.030851, 0.118888, -0.004175])
same('nca: a pair', D['nca'](beta=0.1), [[answer(5), answer(-5)]], 1.198154, [-0.0066311, 0.018877])
same('apo, zero: one up, one down', D['apo'](), [[answer(10), answer(-10)]], -0.462117, [-0.0196612, 0.0196612])
same('apo, down: both down', D['apo'](kind='down'), [[answer(10), answer(-10)]], -0.149738, [0.0091618, 0.0104994])
same('apo, down: both have fallen far', D['apo'](kind='down'), [[answer(-30), answer(-40)]], -0.683633, [-0.0151435, 0.0196612])
for gain, loss, slope in ((0, 13.862944, 1), (-10, 6.265234, 0.537883), (-50, 0.134307, 0.013386), (10, 26.265234, 1.462117)):
    same(f'npo: a bad answer with {gain:+} nats', D['npo'](), [[answer(), answer(gain)]], loss, [0, slope])
same('npo with something to keep', D['npo'](keep=1), [[answer(logp=(4, -2.0)), answer(-10)]], 6.765234, [-0.25, 0.537883])

# ---------------------------------------------------------------- the length and the single tokens
same('rdpo: 40 tokens longer needs 0.4 less', D['rdpo'](), [[answer(2, logp=(90, -50.0)), answer(-3, logp=(50, -30.0))]], ln(1 + math.exp(-(0.5 + 0.4))))
same('rdpo: 40 tokens shorter needs 0.4 more', D['rdpo'](), [[answer(2, logp=(50, -30.0)), answer(-3, logp=(90, -50.0))]], ln(1 + math.exp(-(0.5 - 0.4))))
same('lndpo: 10 nats over 50 tokens against -4 over 20, so 0.4 per token', D['lndpo'](), [[answer(10, logp=(50, -30.0)), answer(-4, logp=(20, -30.0))]], ln(1 + math.exp(-2)),
     [-5 / 50 / (1 + math.exp(2)), 5 / 20 / (1 + math.exp(2))])
# LD-DPO: 2 tokens against 4. The last two of the longer one are at -3 each under the reference and at -4 under the model.
win, lose = Answer(torch.tensor([-1.0, -1.0]).double(), torch.tensor([-2.0, -2.0]).double()), Answer(torch.tensor([-1.0, -1.0, -4.0, -4.0]).double(), torch.tensor([-1.0, -1.0, -3.0, -3.0]).double())
same('lddpo: the end of the longer answer counts half, that of the reference in full', D['lddpo'](beta=1), [[win, lose]], ln(1 + math.exp(-(2 - (-2 - 4 + 2 + 6)))))
same('lddpo: both ends count half', D['lddpo'](beta=1, full_ref=False), [[win, lose]], ln(1 + math.exp(-(2 - (-1)))))
loss, _ = told(D['lddpo'](beta=1), [win, lose])
x = lose.logp.clone().requires_grad_()
lose.logp = x
told_slopes = torch.autograd.grad(D['lddpo'](beta=1).loss([Group([win, lose], [(0, 1)])]), x)[0]
check('lddpo: the last two tokens are pulled half as hard', torch.allclose(told_slopes, told_slopes[0] * torch.tensor([1, 1, 0.5, 0.5]).double()), told_slopes)
lose.logp = x.detach()
# TDPO: the tables along the better answer are 1 + 2 nats from the reference's, along the worse one 4 + 4.
far = lambda: [answer(6, apart=torch.tensor([1.0, 2.0]).double()), answer(1, apart=torch.tensor([4.0, 4.0]).double())]
same('tdpo: from 5 nats are taken half of the 5 by which the worse one is further away', D['tdpo'](beta=0.2), [far()], ln(1 + math.exp(-0.2 * (5 - 0.5 * 5))))
same('tdpo, first form: all of the 5', D['tdpo'](beta=0.2, first=True), [far()], ln(2))
for first, better in ((False, 0.0), (True, -0.1)):
    a, b = far()
    a.apart, b.apart = a.apart.requires_grad_(), b.apart.requires_grad_()
    x, y = torch.autograd.grad(D['tdpo'](beta=0.2, first=first).loss([Group([a, b], [(0, 1)])]), (a.apart, b.apart), allow_unused=True)
    check(f'tdpo{", first form" if first else ""}: the KL along the worse answer falls, along the better one it {"rises" if first else "is left alone"}',
          y.min() > 0 and (x is None if not first else torch.allclose(x, torch.full_like(x, better))), (x, y))
# WPO: every token of the better answer is as likely as the average word the model writes, those of the worse one half as likely.
pi = [answer(3, logp=(-1.0, -2.0), sharp=torch.tensor([-1.0, -2.0]).double()), answer(-7, logp=(-1.0, -2.0), sharp=torch.tensor([-1.0 + ln(2), -2.0 + ln(2)]).double())]
same('wpo: a pair of which one would be written as it is and the other half as likely counts half', D['wpo'](beta=0.1), [pi], 0.5 * ln(1 + math.exp(-1)), [-0.05 / (1 + math.e), 0.05 / (1 + math.e)])
pi[0].sharp = pi[0].sharp - ln(8)
same('wpo: a pair that is likelier than what the model usually writes counts 4 times', D['wpo'](beta=0.1), [pi], 4 * ln(1 + math.exp(-1)))
same('wpo: or once, as in the program of its authors', D['wpo'](beta=0.1, cap=1.0), [pi], ln(1 + math.exp(-1)))

# ---------------------------------------------------------------- scores, and more than two answers
scored = lambda delta, a, b: [answer(delta / 2, score=a), answer(-delta / 2, score=b)]
same('odpo: 0.2 points', D['odpo'](beta=0.5), [scored(2, 0.8, 0.6)], 0.0709950, [-0.0342667, 0.0342667])
same('odpo: 3 points of 7', D['odpo'](beta=0.5), [scored(2, 6, 3)], 0.7436684, [-0.2623166, 0.2623166])
same('odpo: the gap itself as the margin', D['odpo'](beta=0.5, log=False), [scored(2, 0.8, 0.6)], 0.3711007, [-0.1550128])
same('odpo: scores from 0 to 1 made as wide as seven points', D['odpo'](beta=0.03, scale=6), [scored(20, 0.7, 0.5)], 0.5059582, [-0.0119122])
same('rpo: the scores say 73 to 27, the model 62 to 38', D['rpo'](beta=0.1, scale=2), [scored(5, 0.75, 0.25)], 0.0263446, [-0.0108599, 0.0108599])
same('rpo, squared', D['rpo'](beta=0.1, scale=2, squared=True), [scored(5, 0.75, 0.25)], 0.125, [-0.05, 0.05])
same('rpo: a gap of 0.2 at scale 24', D['rpo'](beta=0.01, scale=24), [scored(20, 0.7, 0.5)], 0.5523950, [-0.00442003])
same('rpo: nothing pulls where the lead matches the gap', D['rpo'](beta=0.01), [scored(20, 0.7, 0.5)], 0, [0, 0])
parts = lambda *some, pairs=((0, 1),): [Group([answer(g, goals=dict(precision=p, recall=r)) for g, p, r in some], list(pairs))]
same('modpo: the pair of precision, whose better one is worse in recall', D['modpo'](goal='precision'), parts((3, 0.8, 0.5), (-2, 0.6, 0.8)), 0.2410085, [-0.042833, 0.042833])
same('modpo: the pair of recall is the other way round', D['modpo'](), parts((3, 0.8, 0.5), (-2, 0.6, 0.8)), 1.1711007, [0.1379949, -0.1379949])
same('modpo: the other goal on the scale of the labels', D['modpo'](beta=0.02, scale=17), parts((10, 0.5, 0.8), (-10, 0.6, 0.7)), 0.0788897, [-0.00303433])
same('modpo: nothing to compare where the goal is the same', D['modpo'](), parts((3, 0.8, 0.5), (-2, 0.6, 0.5)), 0, [0, 0])
list_of = lambda *some: [Group([answer(g, score=s) for g, s in some], [])]
same('sdpo_softmax: one against three', D['sdpo_softmax'](beta=1), list_of((0.5, 1), (0, 0.5), (-1, 0.4), (-0.5, 0.3)), 0.7873387, [-0.5449458, 0.2760043, 0.1015363, 0.1674051])
same('sdpo_softmax: beta 0.02', D['sdpo_softmax'](beta=0.02), list_of((15, 1), (-5, 0.5), (2, 0.4), (-20, 0.3)), 1.0777144, [-0.0131925, 0.00456317, 0.0052489, 0.00338048])
same('sdpo_softmax: those that are nearly as good are left out', D['sdpo_softmax'](beta=0.5, gap=0.05), list_of((0.5, 1), (0, 0.96), (-1, 0.4)), 0.386871, [-0.1604, 0, 0.1604], 1e-4)
same('sdpo_softmax: a question where all are as good as the best teaches nothing', D['sdpo_softmax'](gap=0.05), list_of((0.5, 1), (0, 0.96)), 0, [0, 0])
three = lambda: [Group([answer(logp=(n, s), score=r) for n, s, r in ((4, -6.0, 0.2), (2, -5.0, 0.9), (3, -9.0, 0.5))], [])]
same('rrhf: the order by mean ln pi, and the whole best answer imitated', D['rrhf'](), three(), 7.5, [0.5, -1.5, -1 / 3])
same('rrhf: the imitation as a mean too', D['rrhf'](whole=False), three(), 5.0, [0.5, -1.0, -1 / 3])
same('rrhf: at 600 tokens the imitation is all', D['rrhf'](), [Group([answer(logp=(600, -300.0), score=0.8), answer(logp=(600, -240.0), score=0.7)], [])], 300.1, [-1.001667, 0.001667])
two = lambda n, a, b, p, q: [Group([answer(logp=(n, a), score=p), answer(logp=(n, b), score=q)], [])]
same('pro: two answers', D['pro'](), two(4, -4.0, -2.0, 0.9, 0.4), 1.025939, [-0.281088 / 4 - 0.05, 0.281088 / 4])
same('pro: three answers', D['pro'](), [Group([answer(logp=(5, 5 * s), score=r) for s, r in ((-1.0, 0.9), (-0.8, 0.6), (-1.2, 0.4))], [])], 2.817650,
     [-0.343836 / 5 - 0.2, 0.025518 / 5, 0.237305 / 5])
same('pro: 600 tokens', D['pro'](), two(600, -300.0, -240.0, 0.8, 0.7), 15.698160, [-0.050084, 0.000084], 1e-6)
same('pro: ten times the scores', D['pro'](imitate=0, scale=10), two(4, -4.0, -2.0, 0.09, 0.04), 0.825939, [-0.281088 / 4, 0.281088 / 4])
same('lipo: two answers', D['lipo'](beta=1), list_of((0.1, 0.8), (-0.2, 0.3)), 0.104335, [-0.080094, 0.080094])
same('lipo: three answers', D['lipo'](beta=1), list_of((0.2, 0.9), (0.5, 0.4), (-0.1, 0.6)), 0.299550, [-0.135396, 0.179217, -0.043821])
same('lipo: at the start they stand as they come', D['lipo'](beta=1), list_of((0, 0.9), (0, 0.4), (0, 0.6)), 0.279049, [-0.188447, 0.113704, 0.074743])
same('lipo: four answers', D['lipo'](), list_of((4, 0.9), (10, 0.4), (-2, 0.6), (-6, 0.1)), 0.445705)
labels = D['lipo'](noise=0.05).labels([0.8, 0.7, 0.7])
wins = 0.5 * (1 + math.erf(1))
check('lipo: labels from scores with an error of 0.05: how often each one wins', all(math.isclose(a, b) for a, b in zip(labels, [(0.5 + 2 * wins) / 3, *[(1 - wins + 1) / 3] * 2])), labels)

# ---------------------------------------------------------------- who writes, and who is the reference
same('spin', D['spin'](), [[Answer(torch.tensor([-10.0]).double(), torch.tensor([-12.0]).double()), Answer(torch.tensor([-9.0]).double(), torch.tensor([-6.0]).double())]], 0.474077, [-0.0377541, 0.0377541])
same('rso: the normed hinge', D['rso'](), [pair(8)], 0.6, [-0.05, 0.05])
same('trdpo: the loss is that of DPO', D['trdpo'](), [pair(4)], 0.598139, [-0.0225083, 0.0225083])
same('step_dpo: two good tokens against a bad one, what came before them is not there', D['step_dpo'](),
     [[Answer(torch.tensor([-1.0, -1.0]).double(), torch.tensor([-1.4, -1.2]).double()), Answer(torch.tensor([-1.0]).double(), torch.tensor([-0.6]).double())]], 0.513015, [-0.160525, 0.160525])

# ---- rejection sampling: the improved policy writes an answer with the score 1 e^(1/beta) times as often as one with 0. With beta 1 / ln 3 that is 3 of 4 answers
rng, taken = random.Random(0), []
for _ in range(2000):
    scores = [k % 2 for k in range(64)]
    rng.shuffle(scores)
    taken += [scores[k] for k in rejection_sampling(scores, 8, 1 / ln(3), rng.random)]
check('rso: a better answer is kept as often as the improved policy would write it', abs(sum(taken) / len(taken) - 0.75) < 0.01, sum(taken) / len(taken))
check('rso: never the same answer twice, and as many as there are', sorted(rejection_sampling([0.1, 0.5, 0.3], 3, 0.01, rng.random)) == [0, 1, 2])

# ---------------------------------------------------------------- where a variant becomes DPO
torch.manual_seed(0)
number = lambda: float(torch.randn(()) * 8)


def batch(sizes=(2, 2, 2, 2)):
    out = []
    for n, size in enumerate(sizes):
        some = []
        for k in range(size):
            length = int(torch.randint(3, 9, ()))
            logp = -torch.rand(length).double() * 3
            some.append(Answer(logp, logp - torch.randn(length).double(), float(torch.rand(())), dict(precision=float(torch.rand(())), recall=float(torch.rand(()))),
                               torch.rand(length).double(), logp.clone()))
        some.sort(key=lambda a: -a.score)
        out.append(Group(some, [(k, size - 1 - k) for k in range(size // 2)], 'ab'[n % 2]))
    return out


def equal(name, variant, groups=None, beta=0.3, factor=1.0):
    groups = groups or batch()
    (a, x), (b, y) = told(variant, *groups), told(Plain(beta=beta), *groups)
    check(name, math.isclose(a, factor * b, rel_tol=1e-6, abs_tol=1e-9) and all(math.isclose(p, factor * q, rel_tol=1e-5, abs_tol=1e-9) for p, q in zip(x, y)), (a, b, x, y))


one = [batch((2,))[0]]
for name, settings in dict(gpo=dict(kind='logistic'), fdpo=dict(kind='reverse'), cdpo=dict(flipped=0.0), robust_dpo=dict(flipped=0.0), udpo=dict(flipped=0.0), beta_dpo=dict(alpha=0.0, keep=1.0),
                           irpo=dict(alpha=0.0), dpop=dict(lam=0.0), mpo=dict(weights=(1.0, 0.0, 0.0)), nca=dict(contrast=True), rdpo=dict(alpha=0.0), lddpo=dict(alpha=1.0), tdpo=dict(alpha=0.0),
                           wpo={}, odpo=dict(alpha=0.0), sdpo_softmax={}, spin={}, rso=dict(hinge=False), trdpo={}, step_dpo={}).items():
    equal(f'{name} with {settings or "nothing changed"} is DPO', D[name](beta=0.3, **settings))
equal('group_dpo with a single source is DPO', D['group_dpo'](beta=0.3), one)
equal('aot with a single pair is DPO', D['aot'](beta=0.3), one)
equal('rpo with a very large scale is DPO', D['rpo'](beta=0.3, scale=1e6), one)
some = [Group([answer(1, score=0.9), answer(-2, score=0.4)], [(0, 1)])]
equal('lipo with two answers is DPO times (1 - 1/log2 3) x the difference of the gains', D['lipo'](beta=0.3), some, factor=(1 - 1 / math.log2(3)) * (2 ** 0.9 - 2 ** 0.4))
check('gpo, squared: IPO, up to the factor 1/(2 tau)^2', math.isclose(told(D['gpo'](kind='squared', beta=2 * 0.05), *one)[0] / 0.1 ** 2,
      ipo(one[0].answers[0].logp, one[0].answers[1].logp, one[0].answers[0].ref, one[0].answers[1].ref, tau=0.05).item(), rel_tol=1e-9))
check('DPO here and in preference.py are the same', math.isclose(told(Plain(), *one)[0], dpo(one[0].answers[0].logp, one[0].answers[1].logp, one[0].answers[0].ref, one[0].answers[1].ref).item(), rel_tol=1e-9))
check('bco is never below DPO for the same pairs', all(told(D['bco'](), *g)[0] >= told(Plain(), *g)[0] for g in (batch() for _ in range(20))))

# ---------------------------------------------------------------- all of them: the gradient from single answers, order, settings, memory
groups = batch((4, 4, 2, 4))
for name, kind in D.items():
    v = kind(**dict(exo=dict(listed=True), beta_dpo=dict(draw=False)).get(name, {}))  # what beta_dpo draws depends on the places of the pairs
    flat = [torch.stack((a.logp, a.apart if name == 'tdpo' else a.sharp)) if 'apart' in v.needs or 'sharp' in v.needs else a.logp for g in groups for a in g.answers]

    def rebuild(values):
        values, out = iter(values), []
        for g in groups:
            some = [(a, next(values)) for a in g.answers]
            some = [Answer(x[0] if x.dim() == 2 else x, a.ref, a.score, a.goals, x[1] if x.dim() == 2 else None, x[1] if x.dim() == 2 else None) for a, x in some]
            out.append(Group(some, g.pairs, g.source))
        return out
    leaves = [x.clone().requires_grad_() for x in flat]
    direct = torch.autograd.grad(v.loss(rebuild(leaves)), leaves, allow_unused=True)
    weights = token_weights(lambda x: v.loss(rebuild(x)), flat)
    fits = all(torch.allclose(torch.zeros_like(w) if d is None else d, w) for d, w in zip(direct, weights))
    turned = [Group([g.answers[k] for k in reversed(range(len(g.answers)))], [tuple(len(g.answers) - 1 - i for i in p) for p in g.pairs], g.source) for g in reversed(groups)]
    first, second = v.loss(groups).item(), v.loss(turned).item()
    finite = all(x.isfinite().all() for x in direct if x is not None)
    before = dict(v.memory)
    v.remember(groups)
    check(f'{name}: a pull for every token, however the answers are split up; their order in the batch does not matter', fits and finite and math.isclose(first, second, rel_tol=1e-9)
          and not before and set(v.memory) == dict(beta_dpo={'middle', 'wide', 'step'}, bco={'middle'}, mpo={'middle'}, group_dpo={'a', 'b'}).get(name, set()), (first, second, v.memory))
for wrong in (dict(gamma=1), dict(pair=1), dict(needs=()), dict(memory={}), dict(loss=2)):
    try:
        D['irpo'](**wrong)
        check(f'refused: the setting {wrong}', False)
    except TypeError as problem:
        check(f'refused: the setting {wrong}', 'has no setting' in str(problem))
check('every variant names its paper', all(any(c.isdigit() for c in kind.__doc__[:90]) for kind in D.values()), [n for n, k in D.items() if not any(c.isdigit() for c in k.__doc__[:90])])

# ---------------------------------------------------------------- what mistakes that were planted on purpose had got through
same('exo: with its own constant, at the start', D['exo'](beta=0.1), [pair(0)], 2.761231, [-0.172669, 0.172669])
check('exo gives up a hopeless pair, DPO pulls at it with all its strength', abs(told(D['exo'](beta=0.3), pair(-200))[1][0]) < 1e-6 and told(Plain(beta=0.3), pair(-200))[1][0] < -0.299)
same('exo, listed: the KL of the belief from the labels and not the other way round', D['exo'](beta=1, listed=True, heat=1.0), [Group([answer(0, score=ln(3)), answer(0, score=0.0)], [])], 0.5 * ln(4 / 3))
same('modpo: of four the best against the worst, the second against the third', D['modpo'](), parts((4, 0.5, 0.9), (3, 0.5, 0.7), (2, 0.5, 0.5), (1, 0.5, 0.3)), (ln(1 + math.exp(-0.6)) + ln(1 + math.exp(-0.2))) / 2)
same('sdpo_softmax: one that is exactly as good as the best is not pushed down', D['sdpo_softmax'](beta=1), list_of((0.5, 1), (0, 1), (-1, 0.4)), ln(1 + math.exp(-1.5)),
     [-1 / (1 + math.exp(1.5)), 0, 1 / (1 + math.exp(1.5))])
same('rrhf: equal scores have no order', D['rrhf'](), [Group([answer(logp=(2, -6.0), score=0.5), answer(logp=(2, -2.0), score=0.5)], [])], 6.0, [-1, 0])
a, b = (0.5 + wins) / 2, (1.5 - wins) / 2
same('lipo: the loss is made with these labels, not with the scores', D['lipo'](beta=1, noise=0.05), list_of((0, 0.8), (0, 0.7)), (2 ** a - 2 ** b) * (1 - 1 / math.log2(3)) * ln(2))
same('bco: the limit carries no gradient', D['bco'](), [[answer(30), answer(0)], [answer(0), answer(0)]], 1.0054115, [-0.0047675, 0.0160411, -0.0339589, 0.0160411])
same('robust_dpo with a stop: beyond it nothing pulls', D['robust_dpo'](beta=1, stop=3), [pair(3.5)], told(D['robust_dpo'](beta=1), pair(3))[0], [0, 0])
paper = dict(gpo=dict(kind='truncated_quadratic'), fdpo=dict(kind='js', alpha=0.5, cap=30.0), exo=dict(beta=0.5, flipped=1e-3, listed=False), trdpo=dict(beta=0.05, follow=1.0, every=512), sdpo_softmax=dict(beta=1.0),
             rpo=dict(beta=0.01), nca=dict(beta=0.1, heat=0.0), odpo=dict(beta=0.5), udpo=dict(flipped=4 / 9, full=True), robust_dpo=dict(stop=0.0), lddpo=dict(alpha=0.5, full_ref=True))
check('the constants that no number above depends on', all(getattr(D[n](), k) == x for n, some in paper.items() for k, x in some.items()) and (OnlineDPO().passes, OnlineDPO().parts) == (1, 1))
for name, wrong in dict(slic=dict(normed=True, margin=2.0), rso=dict(lam=0.5), rrhf=dict(beta=0.1), cpo=dict(follow=1.0), fdpo=dict(kind='JS'), apo=dict(kind='up'), gpo=dict(kind='cubic')).items():
    try:
        D[name](**wrong)
        check(f'refused, because it would change nothing or be something else: {name} {wrong}', False)
    except TypeError as problem:
        check(f'refused, because it would change nothing or be something else: {name} {wrong}', 'has no' in str(problem))

# ---------------------------------------------------------------- online DPO
own = lambda q, reward, f: Sample(question=q, reward=reward, old_logp=torch.tensor([-1.0, -2.0 + f]).double(), ref_logp=torch.tensor([-1.0, -2.0]).double())
some = [own(0, 0.6, 1.0), own(0, 0.8, -2.0), own(1, 0.5, 0.0), own(1, 0.5, 3.0)]
learning = OnlineDPO().prepare(some)
check('online_dpo: the pair of the first question gives an advantage, equal scores none', learning == some[:2] and all(math.isclose(s.adv, a, rel_tol=1e-5) for s, a in zip(learning, (-0.0574443, 0.0574443))),
      [(s.question, s.adv) for s in learning])
check('online_dpo, ipo with beta 1: (-3 - 1)^2 pulls with 8', math.isclose(OnlineDPO(kind='ipo', beta=1.0).prepare(some[:2])[1].adv, 8))
check('online_dpo: a gap below the noise of the judge gives no pair', OnlineDPO(min_gap=0.25).prepare(some) == [])
for lead, pull in ((-3, 0.1), (5, 0.1), (20, 0.0)):
    check(f'online_dpo, slic: {lead} nats ahead', math.isclose(OnlineDPO(kind='slic').prepare([own(0, 0.8, float(lead)), own(0, 0.6, 0.0)])[0].adv, pull, abs_tol=1e-6))
for wrong in (dict(kind='udpo'), dict(loss='ipo'), dict(pairs=2), dict(kl=0.01), dict(kind='ipo', passes=2)):  # noticed before the first batch is written and paid for
    try:
        OnlineDPO(**wrong)
        check(f'online_dpo: refused: {wrong}', False)
    except (TypeError, ValueError) as problem:
        check(f'online_dpo: refused: {wrong}', 'has no setting' in str(problem) or 'must be' in str(problem))
four = [own(0, r, 0.0) for r in (0.55, 0.80, 0.62, 0.71)]
check('online_dpo: the best against the worst', [(a.reward, b.reward) for a, b in OnlineDPO().pairs(four)] == [(0.80, 0.55)])
check('online_dpo: or all six pairs, of which each answer gets its share', len(OnlineDPO(best_worst=False).pairs(four)) == 6 and all(
      math.isclose(s.adv, 0.05 * w / 6, abs_tol=1e-7) for s, w in zip(OnlineDPO(best_worst=False).prepare(four), (-3, 3, -1, 1))))
# The update from the advantages has the gradient of the pair loss itself.
x = [s.old_logp.clone().requires_grad_() for s in some[:2]]
method = OnlineDPO()
learning = method.prepare(some[:2])
through = torch.autograd.grad(sum(method.loss(s, lp) for s, lp in zip(learning, x)), x)
straight = torch.autograd.grad(dpo(x[1], x[0], some[1].ref_logp, some[0].ref_logp, beta=0.1), x)
check('online_dpo: the update has the gradient of DPO', all(torch.allclose(a, b) for a, b in zip(through, straight)), (through, straight))

print('RESULT:', 'all passed' if not failures else f'{failures} FAILED')
sys.exit(1 if failures else 0)
