#!/usr/bin/env python3
"""The formulas of rl_algos/opd.py, opd_scores.py and opd_words.py. First against numbers from a second implementation, which somebody else has written
from the papers alone without seeing this one; then against numbers that can be worked out by hand, and properties that the papers name.
  python tests/test_opd.py"""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from rl_algos.distill import OPD, SDPO, jsd, reverse_kl
from rl_algos.online import Sample
from rl_algos.opd import *
from rl_algos.opd import mean_of_answers, mean_of_tokens, sharpen, spread
from rl_algos.opd_scores import OPD_SCORED, revisions
from rl_algos.opd_words import ALM, GAD, GOLD, align, binary, by_size, discriminator_loss, likelihoods, merge

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
failures = 0


def check(name, good, detail=''):
    global failures
    failures += not good
    print(('PASS ' if good else 'FAIL ') + name + ('' if good else f' :: {detail}'))


def near(a, b, tol=1e-9):
    a, b = torch.as_tensor(a, dtype=torch.float64).flatten(), torch.as_tensor(b, dtype=torch.float64).flatten()
    return a.shape == b.shape and bool((a - b).abs().max() <= tol)


# ---------------------------------------------------------------- the second implementation: its gradients on two random batches

g, V = torch.Generator().manual_seed(5), 40
tables = lambda lengths, scale=1.5: [scale * torch.randn(n, V, generator=g) for n in lengths]
# The words were drawn from the student's tables with PyTorch 2.2.2, and the numbers below belong to them. PyTorch 2.10 draws other words from the same seed, so
# they are written down here. One step of the generator for each list, as the drawing took it: the tables that come after it stay the same.
words = lambda *lists: [(torch.rand(1, generator=g), torch.tensor(x))[1] for x in lists]
ONE = dict(lengths=(3, 7, 4, 9, 5))
ONE.update(zip(('student', 'teacher', 'base', 'probe'), [tables(ONE['lengths']) for _ in range(4)]))
ONE['tokens'] = words([26, 38, 29], [8, 0, 20, 34, 19, 33, 6], [39, 34, 2, 24], [30, 18, 12, 22, 34, 16, 18, 32, 30], [33, 3, 25, 23, 27])
TWO = dict(lengths=(3, 7, 4, 9, 5, 2, 6, 8), question=(0, 0, 0, 0, 1, 1, 1, 1), score=(1., 0., 0., 1., 0., 0., 1., 0.))
TWO['student'], TWO['teacher'] = tables(TWO['lengths']), tables(TWO['lengths'], 1.0)
TWO['wrong'] = [torch.stack([torch.randn(n, V, generator=g).log_softmax(-1) for _ in range(3)]).logsumexp(0) - math.log(3) for n in TWO['lengths']]
TWO['tokens'] = words([11, 29, 16], [13, 11, 4, 36, 4, 31, 1], [10, 29, 34, 28], [31, 20, 38, 19, 11, 16, 13, 2, 15], [32, 28, 14, 7, 1], [12, 28], [37, 19, 32, 11, 9, 9],
                      [35, 2, 18, 35, 30, 14, 2, 8])


def gradient(method, data, at=None, extra=lambda i: {}, seed=None):
    """(its length, its product with a fixed random direction) of the gradient of the method's loss for the logits of the student."""
    leaves = [x.clone().requires_grad_() for x in data['student']]
    now = [x.log_softmax(-1) for x in leaves]
    if at:
        method.at(*at)
    batch = [Sample(data.get('question', range(99))[i], data.get('score', [0.0] * 99)[i], torch.zeros(n), extra=dict(
        row=i, tokens=data['tokens'][i], shown=True, **{k: data[k][i].log_softmax(-1) for k in ('teacher', 'base', 'probe', 'wrong') if k in data}, **extra(i)))
        for i, n in enumerate(data['lengths'])]
    if seed:
        torch.manual_seed(seed)
    if method.look:
        with torch.no_grad():
            for s in batch:
                s.extra['look'] = method.look(s, now[s.extra['row']].detach())
    sum(method.loss(s, now[s.extra['row']]) for s in method.prepare(batch)).backward()
    direction = torch.Generator().manual_seed(99)
    out = [torch.zeros_like(x) if x.grad is None else x.grad for x in leaves]
    return [math.sqrt(sum((x ** 2).sum() for x in out)), sum((x * torch.randn(x.shape, generator=direction)).sum() for x in out).item()]


V_, S_ = OPD_VARIANTS, OPD_SCORED
foreign = lambda i: dict(foreign=i in (1, 3))
prefix = lambda i: dict(theirs=torch.arange(ONE['lengths'][i]) < (2, 0, 3, 5, 1)[i])
for name, got, want in (
        ('distillm', gradient(V_['distillm'](), ONE), (0.0368663285, 0.0330429251)),
        ('skewed forward KL', gradient(SDPO(divergence=skew_forward), ONE), (0.0351124471, 0.0423679491)),
        ('distillm2 after a quarter of the training', gradient(V_['distillm2'](), ONE, (25, 100), foreign), (0.0232335876, 0.0374921067)),
        ('akl', gradient(V_['akl'](), ONE), (0.102453973, 0.0749513952)),
        ('eopd', gradient(V_['eopd'](), ONE), (0.434515776, 0.049501569)),
        ('eopd, unsure from 3.0 on', gradient(V_['eopd'](unsure=3.0), ONE), (0.412624444, -0.0525632879)),
        ('veto from 0.8 after a quarter', gradient(V_['veto'](first=0.8), ONE, (25, 100)), (0.0882794966, 0.166686936)),
        ('fdistill', gradient(V_['fdistill'](), ONE, extra=foreign), (0.0142669355, 0.0193275705)),
        ('fdistill js', gradient(V_['fdistill'](kind='js'), ONE, extra=foreign), (0.0108365227, 0.0160259434)),
        ('lsm, 8 tokens', gradient(V_['lsm'](top=8), ONE), (0.0838477097, 0.118354783)),
        ('lsm', gradient(V_['lsm'](), ONE), (0.11045231, 0.0853555318)),
        ('tml', gradient(V_['tml'](), ONE), (0.409364129, -0.0640524851)),
        ('minillm', gradient(V_['minillm'](), ONE), (0.261387333, -0.345718853)),
        ('gopd from the written token', gradient(V_['gopd'](one_token=True), ONE), (0.454781504, 0.129895081)),
        ('gopd', gradient(V_['gopd'](), ONE), (0.138534928, 0.0817979637)),
        ('vopd', gradient(V_['vopd'](), ONE), (0.376092268, 0.396333863)),
        ('aopd, 8 tokens', gradient(V_['aopd'](top=8), ONE), (0.132363495, 0.147351134)),
        ('aopd', gradient(V_['aopd'](), ONE), (0.136151521, 0.149582219)),
        ('reopold, first third', gradient(V_['reopold'](), ONE, (99, 300)), (0.22455713, -0.0483791124)),
        ('reopold, after it', gradient(V_['reopold'](), ONE, (100, 300)), (0.493940566, -0.0736653609)),
        ('tropd', gradient(V_['tropd'](), ONE, extra=prefix, seed=7), (0.0890288406, 0.0717543257)),
        ('tip', gradient(V_['tip'](), ONE), (0.253026793, -0.0925145085)),
        ('tip, a fifth', gradient(V_['tip'](part=0.2), ONE), (0.451806664, -0.0865055691)),
        ('taopd', gradient(V_['taopd'](), ONE), (0.375239873, 0.404612953)),
        ('taopd, 40%', gradient(V_['taopd'](part=0.4), ONE), (0.204633092, -0.0313143358)),
        ('fireopd', gradient(V_['fireopd'](), ONE), (0.472003255, 0.0721598726)),
        ('iwopd', gradient(V_['iwopd'](), ONE), (0.546474031, -0.0638155925)),
        ('skd', gradient(V_['skd'](), ONE), (0.0879124009, 0.140436572)),
        ('prefixopd', gradient(V_['prefixopd'](), ONE), (2.29243912, -0.358693917)),
        ('lightning, cut off at 1.5', gradient(V_['lightning'](most=1.5, correct=0), ONE), (0.228835005, 0.0326667371)),
        ('opsd with the limit of the paper', gradient(V_['opsd'](words=0.05), ONE), (0.0222732468, 0.00685001233)),
        ('opcd', gradient(V_['opcd'](), ONE), (0.140972107, 0.111761797)),
        ('crisp', gradient(V_['crisp'](), ONE), (0.124282093, 0.0610959753)),
        ('purified', gradient(V_['purified'](), ONE), (0.0127393355, -0.0111306308)),
        ('purified, beta 2 and 0.5 at most', gradient(V_['purified'](beta=2.0, bound=0.5), ONE), (0.0119610233, -0.00706576811)),
        ('mopd, cut off at 1', gradient(V_['mopd'](most=1.0), ONE), (0.163648961, 0.0125674109)),
        ('mopd, the 8 likeliest', gradient(V_['mopd'](top=8), ONE), (0.0255774026, 0.021355846)),
        ('kdrl at step 30', gradient(S_['kdrl'](first=5e-3, fall=5e-5, least=1e-3), TWO, (30, 280)), (0.144386984, 0.106538557)),
        ('kdrl, only wrong answers', gradient(S_['kdrl'](only='wrong'), TWO, (0, 280)), (0.163186482, 0.148224962)),
        ('uniopd', gradient(S_['uniopd'](balance=False), TWO), (0.280113374, 0.4273669)),
        ('uniopd, a gap of 3', gradient(S_['uniopd'](balance=False, gap=3.0), TWO), (0.346866944, 0.450150205)),
        ('scope', gradient(S_['scope'](), TWO), (2.00432311, 3.82767292)),
        ('rlsd at step 10 of 200', gradient(S_['rlsd'](), TWO, (10, 200)), (0.147846892, 0.0947258146)),
        ('rlcsd', gradient(S_['rlcsd'](), TWO), (0.24952022, 0.436951564)),
        ('srpo', gradient(S_['srpo'](), TWO), (0.117306602, 0.095625835)),
        ('sdzero', gradient(S_['sdzero'](), TWO), (0.401915351, -0.431626323))):
    check(f'{name}: the gradient of the second implementation', near(got, want, 1e-7), (got, want))

# ---------------------------------------------------------------- by hand

dist = lambda *rows: torch.tensor(rows).log()
p, q = dist([0.5, 0.3, 0.2]), dist([0.2, 0.7, 0.1])
ln = math.log
check('skewed forward KL: against 0.1 teacher + 0.9 student', near(skew_forward(p, q), 0.2 * ln(0.2 / 0.47) + 0.7 * ln(0.7 / 0.34) + 0.1 * ln(0.1 / 0.19)))
check('skewed reverse KL: against 0.9 teacher + 0.1 student', near(skew_reverse(p, q), 0.5 * ln(0.5 / 0.23) + 0.3 * ln(0.3 / 0.66) + 0.2 * ln(0.2 / 0.11)))
check('skewed: never more than ln 10, also where the two have nothing in common', near(skew_forward(dist([1e-300, 1.0]), dist([1.0, 1e-300])), ln(10), 1e-6))
check('total variation distance', near(tvd(p, q), 0.4))
check('akl: the head is the 0.7, with 0.4 of the difference of 0.8', near(adaptive(p, q), (OPD().divergence(p, q) + reverse_kl(p, q)) / 2))
r, t = dist([0.3, 0.4, 0.2, 0.1]), dist([0.5, 0.2, 0.2, 0.1])  # the head is the first token: 0.2 of 0.4
check('akl: head 0.2 of 0.4', near(adaptive(r, t), (OPD().divergence(r, t) + reverse_kl(r, t)) / 2))
r, t = dist([0.1, 0.4, 0.4, 0.1]), dist([0.4, 0.3, 0.2, 0.1])  # the head are the first two: 0.3 + 0.1 of 0.6
check('akl: head 0.4 of 0.6', near(adaptive(r, t), OPD().divergence(r, t) * 2 / 3 + reverse_kl(r, t) / 3))
check('akl: equal tables give 0, not 0 / 0', near(adaptive(p, p), 0))
check('reverse KL among the 2 likeliest of the teacher', near(reverse_top(p, q, 2), 0.625 * ln(0.625 / (2 / 9)) + 0.375 * ln(0.375 / (7 / 9))))
check('forward KL over them, as they are and made whole', near([*forward_top(p, q, 2), *forward_top(p, q, 2, True)], [
    0.7 * ln(0.7 / 0.3) + 0.2 * ln(0.2 / 0.5), 7 / 9 * ln(7 / 9 / 0.3) + 2 / 9 * ln(2 / 9 / 0.5)]))
check('forward KL with a limit of 0.05 per token', near(forward_clipped(p, q), 0.2 * ln(0.4) + 0.05 + 0.1 * ln(0.5)))
check('more tokens than there are: all', near(reverse_top(p, q, 99), reverse_kl(p, q)))

own = lambda table, method, y, **extra: Sample(0, 0.0, torch.zeros(len(table)), extra=dict(tokens=torch.tensor(y), teacher=q, **extra))
check('tml: the reward of the first token is ln(0.2 / 0.5)', near(V_['tml']().credit(own(p, None, [0]), p), ln(0.4)))
check('vopd: and the reverse KL on top', near(V_['vopd']().credit(own(p, None, [0]), p), ln(0.4) + reverse_kl(p, q)))
check('lightning and mopd: cut off at 10 and at 5', near([V_[n](**dict(lightning=dict(correct=0)).get(n, {})).credit(Sample(0, 0.0, torch.zeros(1), extra=dict(
    tokens=torch.tensor([0]), teacher=dist([1e-9, 1.0]))), dist([0.5, 0.5])) for n in ('lightning', 'mopd')], [-10, -5]))


def expected(method, exact, **extra):
    """The mean gradient of a one-token estimate over all tokens the student may write, against that of a loss with the whole table."""
    logits = torch.tensor([[0.3, -1.0, 0.8, 0.1]])
    wise, ref = torch.tensor([[1.0, 0.2, -0.5, 0.4]]).log_softmax(-1), torch.tensor([[0.2, 0.2, 0.6, -0.4]]).log_softmax(-1)
    total = torch.zeros(1, 4)
    for y in range(4):
        x = logits.clone().requires_grad_()
        s = Sample(0, 0.0, torch.zeros(1), extra=dict(tokens=torch.tensor([y]), teacher=wise, base=ref))
        s.share = 1.0
        method.loss(s, x.log_softmax(-1)).backward()
        total += logits.softmax(-1)[0, y] * x.grad
    x = logits.clone().requires_grad_()
    exact(x.log_softmax(-1), wise, ref).sum().backward()
    return near(total, x.grad, 1e-12)


check('tml and vopd: on average the gradient of the reverse KL', expected(V_['tml'](), lambda a, b, c: reverse_kl(a, b)) and expected(V_['vopd'](), lambda a, b, c: reverse_kl(a, b)))
beyond = lambda a, b, c: reverse_kl(a, (1.25 * b - 0.25 * c).log_softmax(-1))
check('gopd from the written token: on average the same as with the whole table', expected(V_['gopd'](one_token=True), beyond) and expected(V_['gopd'](), beyond))
check('eopd with a sure teacher is tml', expected(V_['eopd'](unsure=9.0), lambda a, b, c: reverse_kl(a, b)))

m = V_['gopd']()
s = Sample(0, 0.0, torch.zeros(1), extra=dict(teacher=q, base=p))
check('gopd: 1.25 of the teacher and -0.25 of the base', near(m.target(s).log_softmax(-1).exp(), (lambda x: x / x.sum())(torch.tensor([0.2, 0.7, 0.1]) ** 1.25 / torch.tensor([0.5, 0.3, 0.2]) ** 0.25)))
m = V_['purified']()
old = Sample(0, 0.0, torch.zeros(1), extra=dict(tokens=torch.tensor([0]), teacher=q, base=dist([0.9, 0.05, 0.05])))
check('lightning: a word that the student has nearly given up counts as little as it writes it now', near(V_['lightning']().credit(old, p), 5 / 9 * ln(0.4)))
check('lightning: and never more than twice', near(V_['lightning']().credit(Sample(0, 0.0, torch.zeros(1), extra=dict(tokens=torch.tensor([1]), teacher=q, base=dist([0.9, 0.05, 0.05]))), p), 2 * ln(0.7 / 0.3)))


def slope(method, student, wise):
    x = student.clone().requires_grad_()
    s = Sample(0, 0.0, torch.zeros(1), extra=dict(teacher=wise))
    s.share = 1.0
    method.loss(s, x.log_softmax(-1)).backward()
    return -x.grad[0]


wise, wrong = dist([0.9, 0.1]), dist([0.1, 0.9])
check("opsd: pulls towards the teacher's word also where the two disagree, not harder than at a distance of 0.5", slope(V_['opsd'](), wrong, wise)[0] > 0
      and near(slope(V_['opsd'](), wrong, wise), slope(OPD(), wrong, wise) * 0.5 / OPD().divergence(wrong, wise)))
check('opsd with the limit of the paper pushes that word down', slope(V_['opsd'](words=0.05), wrong, wise)[0] < 0)
s = Sample(0, 0.0, torch.zeros(1), extra=dict(teacher=q, probe=q, base=p))
check('purified: a teacher that says the same without the question teaches nothing', near(m.target(s), p))

# ---- which tokens count
batch = [Sample(0, 0.0, torch.zeros(4), extra=dict(look=dict(credit=torch.tensor([1.0, -2.0, 0.0, 1.0]))))]
V_['iwopd']().prepare(batch)
check('iwopd: 1.5 for the first token, then less by what has been used up', near(batch[0].adv, [1.5, -2 * 1.375, 0, 1.125]))
batch = [Sample(0, 0.0, torch.zeros(3), extra=dict(look=dict(credit=torch.tensor([1.0, -3.0, -1.0]), unsure=torch.tensor([0.1, 0.9, 0.5]))))]
m = V_['reopold']()
m.prepare(batch)
check('reopold at first: tokens below ln(0.3) / 0.7 are left out', near(batch[0].keep, [1, 0, 1]) and near(batch[0].share, 0.5))
m.at(1, 3)
m.prepare(batch)
check('reopold later: only the least sure fifth, with a limited punishment', near(batch[0].keep, [0, 1, 0]) and near(batch[0].adv, [1, ln(0.3) / 0.7, -1]))
look = lambda a, b: dict(look=dict(unsure=torch.tensor(a), apart=torch.tensor(b)))
batch = [Sample(0, 0.0, torch.zeros(4), extra=look([0.0, 1.0, 0.5, 0.0], [0.0, 0.0, 2.0, 4.0]))]
V_['tip']().prepare(batch)
check('tip: the unsure token and the one where they disagree', near(batch[0].keep, [0, 1, 0, 1]) or near(batch[0].keep, [0, 0, 1, 1]), batch[0].keep)
batch = [Sample(i, 0.0, torch.zeros(1), extra=dict(look=dict(credit=torch.tensor([1.0]), likely=torch.tensor([-float(i)]), sure=torch.tensor([1.0]), unsure=torch.tensor([1.0]))))
         for i in range(10)]
check('fireopd: 8 of 10 answers stay, those the teacher finds unlikeliest go', [s.question for s in V_['fireopd']().prepare(batch)] == list(range(8)))
check('spread: 0 to 1, and 0 everywhere where nothing differs', near(spread(torch.tensor([1.0, 3.0, 2.0])), [0, 1, 0.5]) and near(spread(torch.ones(3)), [0, 0, 0]))
batch = [Sample(0, 0.0, torch.zeros(4), keep=torch.tensor([1.0, 0, 0, 1])), Sample(1, 0.0, torch.zeros(3))]
mean_of_answers(batch)
check('mean over the kept tokens of each answer, then over the answers', near([s.share for s in batch], [1 / 4, 1 / 6]))
mean_of_tokens(batch)
check('mean over all kept tokens', near([s.share for s in batch], [1 / 5, 1 / 5]))

# ---- who writes
check('sharpen: temperature 0.5 squares, top-p keeps the first token beyond the limit', near(sharpen(p, 0.5), [25 / 38, 9 / 38, 4 / 38]) and near(sharpen(p, 1.0, 0.6), [5 / 8, 3 / 8, 0]))
m = V_['skd'](top=1, own=(1.0, 1.0), theirs=(1.0, 1.0))
check("skd: the teacher's best token as often as the student writes it, all else from the teacher", near(m.mix(p, q).exp(), torch.tensor([0, 0.3, 0]) + 0.7 * torch.tensor([0.2, 0.7, 0.1])))
check('skd: with all tokens allowed the student writes alone', near(V_['skd'](top=3, own=(1.0, 1.0)).mix(p, q), p))
check('minillm: a fifth of the teacher', near(V_['minillm']().mix(p, q).exp(), [0.44, 0.38, 0.18]))
m = V_['tropd'](longest=10)
check('tropd: first the teacher writes everything, half way a half, at the end nothing', [(m.at(k, 100), m.ahead)[1] for k in (0, 50, 99)] == [10, 5, 0])
m.at(50, 100)
check('tropd: up to its place the table is the teacher\'s', near(m.mix(p.expand(2, 3), q.expand(2, 3), torch.tensor([4, 5])), torch.cat((q, p))))

# ---- what changes in the course of a training: at the first step, in the middle, at the last one
course = lambda method, name, steps=200: [(method.at(k, steps), getattr(method, name))[1] for k in (0, steps // 2, steps - 1)]
for name, got, want in (('distillm: the chance of a new batch', course(V_['distillm'](), 'fresh'), [1, 0.5, 0.005]),
                        ("distillm2: the weight of the student's answers", course(V_['distillm2'](), 'share_own'), [0.5, 0.75, 0.75]),
                        ('veto: beta', course(V_['veto'](), 'beta'), [0.3, 0.15, 0.0015]),
                        ('prefixopd: the longest answer', course(V_['prefixopd'](), 'limit'), [10, 1034, 2048]),
                        ('kdrl: beta', course(S_['kdrl'](), 'beta'), [0.2, 0.1, 0.002]),
                        ('rlsd: trust', course(S_['rlsd'](), 'trust'), [0.5, 0, 0])):
    check(name, near(got, want), got)

# ---- with scores
group = lambda *scores: [Sample(0, x, torch.zeros(2), extra=dict(shown=True)) for x in scores]
m = S_['kdrl'](right=None)
check('right without a limit: the better half of the question', m.marks(group(0.5, 0.7, 0.6, 0.9)).tolist() == [False, True, False, True])
check('if more than half share the best score, these are right', m.marks(group(0.5, 0.8, 0.8, 0.8)).tolist() == [False, True, True, True]
      and m.marks(group(0.0, *[0.8] * 7)).tolist() == [False, *[True] * 7])
check('also when one summary was cut off and has 0', m.marks(group(0.0, 0.55, 0.6, 0.65, 0.7, 0.5)).tolist() == [False, False, True, True, True, False])
check('and nobody where all are the same', not m.marks(group(0.7, 0.7, 0.7)).any())
some = group(1.0, 0.0, 0.0, 1.0)
for s, x in zip(some, (0.1, -0.1, 0.3, 0.0)):
    s.extra['look'] = dict(credit=torch.tensor([x, x]))
S_['uniopd'](balance=False).prepare(some)
check('uniopd: right ones 0.05 below the wrong ones have to be 0.4 above: 0.225 up and down', near(torch.stack([s.adv[0] for s in some]), [0.325, -0.325, 0.075, 0.225]), [s.adv for s in some])
some = group(1.0, 0.0, 0.0, 0.0)
for s in some:
    s.extra['look'] = dict(credit=torch.zeros(2))
check('uniopd: one right answer, so one wrong one stays', len(S_['uniopd']().prepare(some)) == 2)
some = lambda reward, theirs: Sample(0, reward, torch.zeros(1), extra=dict(look=dict(own=torch.tensor([-1.0]), theirs=torch.tensor([theirs]))))
batch = S_['scope'](tau=0.1).prepare([some(1.0, -0.8), some(0.0, -0.01), some(0.0, -0.85), some(0.0, -0.86), some(0.0, -0.84)])
weights = [s.adv.item() / (s.extra['look']['theirs'].item() + 1) for s in batch[1:]]
check('scope: a text that repeats itself for ever does not take all the weight of the wrong ones', near(sum(weights), 1) and 0.6 < weights[0] < 0.75, weights)
m = S_['srpo']()
some = group(1.0, 0.0, 0.0)
some[2].extra['shown'] = False
for s in some:
    s.extra['look'] = dict(sure=torch.tensor([0.5, 1.5]))
m.prepare(some)
check('srpo: only a wrong answer whose teacher had something to read is distilled', [s.extra['distilled'] for s in some] == [False, True, False] and near(some[1].extra['look']['sure'], [0.5, 1.5]))
got = revisions([('2+2', '5'), ('1+1', '2')], [False, True], ['4', '3'], lambda q, a: str(eval(q)) == a, lambda q, a, v: f'{q}|{a}|{v}|', lambda a, v: f'{a} {v} ')
check('sdzero: two examples from a second answer that is right, none from a wrong one', got == [('2+2|5|False|', '4'), ('2+2', '5 False 4')], got)

# ---- without the same words
check('gad: the loss of a discriminator that knows nothing is ln 2', near(discriminator_loss(torch.tensor(0.0), torch.zeros(4)), ln(2)))
some = [Sample(0, x, torch.zeros(2), ref_logp=torch.zeros(2)) for x in (0.1, 0.2, 0.3)]
GAD().prepare(some)
check('gad: small differences are not blown up', near([s.adv for s in some], [-0.02, 0, 0.02], 1e-7))
pieces = align([1, 2, 4, 5, 8, 9], [1, 4, 5, 6, 8, 11])
check('align: cut where both end a token, the rest at the end is a piece', pieces == [([0], [0]), ([1, 2], [1]), ([3], [2]), ([4], [3, 4]), ([5], [5])], pieces)
table, y = dist([0.5, 0.5, 1e-9], [0.2, 0.3, 0.5], [0.1, 0.1, 0.8]), torch.tensor([1, 2, 0])
check('likelihoods: the product inside a piece', near(likelihoods(table, y, [[0], [1, 2]]).exp(), [0.5, 0.05]))
check('merge: the table of the last token times the tokens before it', near(merge(table, y, [[0], [1, 2]]).exp(), [0.5, 0.5, 1e-9, 0.05, 0.05, 0.4]))
check('by_size does not see which word it is', near(by_size(torch.tensor([[0.7, 0.3, 0.0]]), torch.tensor([[0.0, 0.3, 0.0, 0.7]])), 0))
check('binary: the forward KL of (0.5, 0.5) and (0.2, 0.8)', near(binary(torch.tensor([ln(0.2)]), torch.tensor([ln(0.5)]), 1.0), 0.5 * ln(2.5) + 0.5 * ln(0.625)))
check('binary: 0 at the same probability, also at certainty', near(binary(torch.tensor([-0.3, 0.0]), torch.tensor([-0.3, 0.0])), [0, 0]))
one = lambda **more: Sample(0, 0.0, torch.zeros(3), extra=dict(tokens=y, pieces=[[0], [1], [2]], single=torch.tensor([True] * 3), teacher=dist([0.4, 0.5, 0.1], [0.6, 0.3, 0.1], [0.1, 0.2, 0.7]),
                                                               likely=torch.zeros(3), **more))
m = GOLD()
m.shared = (torch.arange(3), torch.arange(3))
x = table.log_softmax(-1)
s, = m.prepare([one()])
check('gold: with the same words and the same cuts it is opd with the Jensen-Shannon divergence', near(m.loss(s, x), OPD(divergence=jsd).loss(OPD().prepare([one()])[0], x), 1e-7))

# ---- small things that must not break anything
for name, kind in {**V_, **S_, 'alm': ALM, 'gold': GOLD}.items():
    method, table = kind(), torch.randn(1, 30).log_softmax(-1)
    if name == 'gold':
        method.shared = (torch.arange(30), torch.arange(30))
    x = torch.randn(1, 30, requires_grad=True)
    some = [Sample(0, r, torch.zeros(1), extra=dict(tokens=torch.tensor([3]), teacher=table, base=table, probe=table, wrong=table, shown=True, foreign=False, pieces=[[0]],
                                                    single=torch.tensor([True]), likely=torch.tensor([-1.0]))) for r in (1.0, 0.0)]
    if method.look:
        for s in some:
            s.extra['look'] = {k: v.detach() for k, v in method.look(s, x.log_softmax(-1).detach()).items()}
    left = method.prepare(some)
    loss = sum((method.loss(s, x.log_softmax(-1)) for s in left), torch.zeros(()))
    if left:
        loss.backward()
    check(f'{name}: answers of one token', left == [] or bool(torch.isfinite(x.grad).all()))

print('RESULT:', 'all passed' if not failures else f'{failures} FAILED')
sys.exit(1 if failures else 0)
