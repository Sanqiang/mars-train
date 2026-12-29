#!/usr/bin/env python3
"""The formulas of rl_algos/distill.py against numbers that can be worked out by hand (those of the handbook's chapters 13, 14 and 24 among them).
  python tests/test_distill.py"""
import math, sys
from functools import partial
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
import torch.nn.functional as F
from rl_algos.distill import *
from rl_algos.online import GRPO, Sample

torch.set_num_threads(2)
failures = 0
ln = math.log


def check(name, got, want, tol=1e-4):
    global failures
    got, want = torch.as_tensor(got, dtype=torch.float64).flatten(), torch.as_tensor(want, dtype=torch.float64).flatten()
    good = got.shape == want.shape and bool((got - want).abs().max() <= tol)
    failures += not good
    print(('PASS ' if good else 'FAIL ') + name + ('' if good else f' :: got {got.tolist()}, want {want.tolist()}'))


def dist(*rows):
    """Log-probabilities [T, V] from probabilities, one row per position."""
    return torch.tensor(rows, dtype=torch.float64).log()


def answer(teacher, question=0):
    return Sample(question=question, reward=0.0, old_logp=torch.zeros(len(teacher)), extra=dict(teacher=teacher))


def slope(divergence, student, teacher):
    """d divergence / d logits of the student, summed over the positions."""
    logits = student.clone().requires_grad_()  # log-probabilities are logits too
    divergence(logits.log_softmax(-1), teacher).sum().backward()
    return logits.grad


# ---- the three divergences
student, teacher = dist([0.3, 0.7]), dist([0.1, 0.9])
check('reverse KL: the two terms of chapter 14', student.exp() * (student - teacher), [0.3296, -0.1759])
check('reverse KL: their sum', reverse_kl(student, teacher), 0.1537)
check('forward KL: 0.1 ln(1/3) + 0.9 ln(9/7)', forward_kl(student, teacher), 0.1 * ln(1 / 3) + 0.9 * ln(9 / 7))
missed = dist([0.01, 0.99])
check('the student misses what the teacher expects: forward KL', forward_kl(missed, dist([0.9, 0.1])), 3.8206)
check('the student misses what the teacher expects: reverse KL', reverse_kl(missed, dist([0.9, 0.1])), 2.2246)
one, other = dist([1 - 1e-12, 1e-12]), dist([1e-12, 1 - 1e-12])
check('JSD: nothing in common gives ln 2, not infinity', jsd(one, other), ln(2))
check('JSD 0.1: nothing in common gives the entropy of (0.1, 0.9)', jsd(one, other, 0.1), 0.1 * ln(10) + 0.9 * ln(10 / 9))
mixed = 0.5 * (0.1 * ln(0.1 / 0.2) + 0.9 * ln(0.9 / 0.8)) + 0.5 * (0.3 * ln(0.3 / 0.2) + 0.7 * ln(0.7 / 0.8))
check('JSD 0.5: both against the mixture (0.2, 0.8)', jsd(student, teacher), mixed)
quarter = 0.25 * (0.1 * ln(0.1 / 0.25) + 0.9 * ln(0.9 / 0.75)) + 0.75 * (0.3 * ln(0.3 / 0.25) + 0.7 * ln(0.7 / 0.75))
check('JSD 0.25: a quarter teacher, three quarters student', jsd(student, teacher, 0.25), quarter)
check('JSD, beta near 0: beta x forward KL', jsd(student, teacher, 1e-6) / 1e-6, forward_kl(student, teacher))
check('JSD, beta near 1: (1 - beta) x reverse KL', jsd(student, teacher, 1 - 1e-6) / 1e-6, reverse_kl(student, teacher))

# ---- which way the student is pushed
half, sure = dist([0.5, 0.5]), dist([0.9, 0.1])
check('forward KL: the slope is student minus teacher', slope(forward_kl, half, sure), [-0.4, 0.4])
value = 0.5 * ln(0.5 / 0.9) + 0.5 * ln(0.5 / 0.1)
want = [0.5 * (ln(0.5 / 0.9) - value), 0.5 * (ln(0.5 / 0.1) - value)]
check('reverse KL: the slope of proposition 2.1 of SDPO', slope(reverse_kl, half, sure), want)
three_student, three_teacher = dist([0.01, 0.49, 0.5]), dist([0.4, 0.3, 0.3])
f, r = slope(forward_kl, three_student, three_teacher), slope(reverse_kl, three_student, three_teacher)
value = 0.01 * ln(0.01 / 0.4) + 0.49 * ln(0.49 / 0.3) + 0.5 * ln(0.5 / 0.3)
check('a token the student hardly writes (1%, the teacher 40%): the forward KL asks for it loudly', f[0, 0], 0.01 - 0.4)
check('a token the student hardly writes: the reverse KL in a low voice', r[0, 0], 0.01 * (ln(0.01 / 0.4) - value))
for name, divergence in dict(forward=forward_kl, reverse=reverse_kl, jsd=jsd, jsd_01=partial(jsd, beta=0.1), jsd_09=partial(jsd, beta=0.9)).items():
    torch.manual_seed(0)
    a, b = torch.randn(50, 7, dtype=torch.float64).log_softmax(-1), torch.randn(50, 7, dtype=torch.float64).log_softmax(-1)
    check(f'{name}: never negative', (divergence(a, b) >= 0).all(), 1)
    stepped = (a - 0.1 * slope(divergence, a, b)).log_softmax(-1)
    check(f'{name}: a step against the slope brings the two closer', (divergence(stepped, b) < divergence(a, b)).all(), 1)
    check(f'{name}: teacher and student agree, no loss and no gradient', [divergence(a, a).abs().max(), slope(divergence, a, a).abs().max()], [0, 0])

# ---- chapter 24: 168 or 178, the student prefers the wrong one. Good feedback pushes towards 168, misleading feedback away from it
check('good feedback', slope(reverse_kl, dist([0.4, 0.6]), dist([0.9, 0.1]))[0, 0] < 0, 1)
check('misleading feedback', slope(reverse_kl, dist([0.4, 0.6]), dist([0.1, 0.9]))[0, 0] > 0, 1)

# ---- how the answers are averaged. Every position of the long answer has the divergence a, of the short one b
a, b = forward_kl(half, sure).item(), forward_kl(student, teacher).item()
batch = lambda: [answer(sure.repeat(3, 1)), answer(teacher, question=1)]
now = [half.repeat(3, 1), student]
total = lambda m: sum(m.loss(s, d) for s, d in zip(m.prepare(batch()), now))
check('OPD: the mean of each answer, then of the answers', total(OPD()), (a + b) / 2)
check('SDPO: every token the same', total(SDPO(divergence=forward_kl)), (3 * a + b) / 4)
check('SDFT: the sum over each answer, the mean of the answers', total(SDFT()), (3 * a + b) / 2)
check('SDPO: reverse KL as in eq. 1', SDPO().divergence(student, teacher), 0.1537)
leaves = [d.clone().requires_grad_() for d in now]
sum(SDPO().loss(s, d) for s, d in zip(SDPO().prepare(batch()), leaves)).backward()
one_by_one = [torch.autograd.grad(SDPO().loss(s, x := d.clone().requires_grad_()), x)[0] for s, d in zip(SDPO().prepare(batch()), now)]
whole = torch.cat([d.grad for d in leaves])
check('micro-batches: the answers one by one give the gradient of the whole batch', torch.cat(one_by_one), whole, 1e-9)
s = answer(sure.repeat(3, 1))
s.keep = torch.tensor([0., 1, 1])
check('masked: the first token does not count', SDFT().loss(SDFT().prepare([s])[0], half.repeat(3, 1)), 2 * a)
s = answer(teacher.clone().requires_grad_())
OPD().loss(OPD().prepare([s])[0], student.clone().requires_grad_()).backward()
check('nothing flows into the teacher', s.extra['teacher'].grad is None, 1)

# ---- the code in chapter 13 of the handbook: forward KL, averaged over all tokens of the batch (the paper averages every answer first)
torch.manual_seed(1)
student_logits, teacher_logits = torch.randn(2, 5, 11), torch.randn(2, 5, 11)
response_mask = torch.tensor([[0., 1, 1, 1, 1], [0, 0, 1, 1, 0]])
kl_table = F.kl_div(student_logits.log_softmax(-1), teacher_logits.softmax(-1), reduction='none').sum(-1)
book = (kl_table * response_mask).sum() / response_mask.sum()
pick = lambda logits: [row[m.bool()].log_softmax(-1) for row, m in zip(logits, response_mask)]
m = SDPO(divergence=forward_kl)
ours = sum(m.loss(s, d) for s, d in zip(m.prepare([answer(t) for t in pick(teacher_logits)]), pick(student_logits)))
check("the handbook's code gives the same loss", ours, book)

# ---- a shorter table for a large vocabulary
student, teacher = dist([0.4, 0.3, 0.2, 0.1]), dist([0.1, 0.2, 0.3, 0.4])
top = student.topk(2).indices
check('top 2 of the student and the rest', shorten(student, top).exp(), [0.4, 0.3, 0.3])
check('the same tokens for the teacher', shorten(teacher, top).exp(), [0.1, 0.2, 0.7])
check('KL of the short tables', kl(shorten(student, top), shorten(teacher, top)), 0.4 * ln(4) + 0.3 * ln(1.5) + 0.3 * ln(3 / 7))
torch.manual_seed(2)
student, teacher = 3 * torch.randn(200, 50), 3 * torch.randn(200, 50)
student, teacher = student.log_softmax(-1), teacher.log_softmax(-1)
for name, divergence in dict(forward=forward_kl, reverse=reverse_kl, jsd=jsd).items():
    short = [divergence(shorten(student, top), shorten(teacher, top)).mean() for top in (student.topk(k).indices for k in (5, 20, 49))]
    full = divergence(student, teacher).mean()
    check(f'{name}: never more than the full one, closer with more tokens', short[0] < short[1] < full, 1)
    check(f'{name}: equal with all tokens but one', short[2], full)
certain, doubt = torch.tensor([[60.0, 0, 0, 0]]), dist([0.3, 0.5, 0.1, 0.1]).float()
g = slope(lambda a, b: forward_kl(shorten(a, torch.tensor([[0]])), shorten(b, torch.tensor([[0]]))), certain, doubt)
check('a student that is certain (all but e^-60) and wrong still learns from the rest: 1 - 0.3', g[0, 0], 0.7)

# ---- what the teacher reads, and the teacher's weights
check('feedback: right answers read themselves, wrong ones the first right one', feedback([0, 1, 0, 1]), [1, 1, 1, 3])
check('feedback: all right', feedback([1, 1]), [0, 1])
check('feedback: nobody right, nothing to read', [x is None for x in feedback([0, 0, 0])], [1, 1, 1])
check('feedback: with scores between 0 and 1 the trainer says what counts as right', feedback([0.55, 0.8, 0.62], right=0.6), [1, 1, 2])
weights = [torch.tensor([1.0, 0.0]), torch.tensor([[2.0]])]
follow(weights, [torch.tensor([2.0, 1.0]), torch.tensor([[0.0]])], 0.05)
check('the teacher follows by 5% of the distance', torch.cat([w.flatten() for w in weights]), [1.05, 0.05, 1.9])

# ---- together with a method of online.py, as in GKD, eq. 5: the two losses of an answer are added up
s = Sample(question=0, reward=1.0, old_logp=half[:, 0].float(), extra=dict(teacher=sure.float()))
s.adv, s.share = torch.tensor(1.0), 1.0
d = half.float().clone().requires_grad_()
(0.3 * GRPO().loss(s, d[:, 0]) + 0.7 * OPD().loss(s, d)).backward()
check('eq. 5 with alpha 0.7: the score pulls at the written token, the teacher at every one', d.grad, [-0.3 - 0.7 * 0.9, -0.7 * 0.1])

for name, kind in DISTILL.items():
    check(f'{name}: an empty batch and an answer of one token', [len(kind().prepare([])), kind().loss(kind().prepare([answer(sure)])[0], half) > 0], [0, 1])

print('RESULT:', 'all passed' if not failures else f'{failures} FAILED')
sys.exit(1 if failures else 0)
