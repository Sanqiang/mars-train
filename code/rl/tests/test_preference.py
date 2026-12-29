#!/usr/bin/env python3
"""The formulas of rl_algos/preference.py against numbers that can be worked out by hand (most of them are examples from the handbook).
  python tests/test_preference.py"""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from rl_algos.online import Sample
from rl_algos.preference import *
from toy import world

torch.set_num_threads(2)
failures = 0


def check(name, got, want, tol=1e-3):
    global failures
    got, want = torch.as_tensor(got, dtype=torch.float64).flatten(), torch.as_tensor(want, dtype=torch.float64).flatten()
    good = got.shape == want.shape and bool((got - want).abs().max() <= tol)
    failures += not good
    print(('PASS ' if good else 'FAIL ') + name + ('' if good else f' :: got {got.tolist()}, want {want.tolist()}'))


def ln(*p):
    """The log-probabilities of an answer whose tokens had these probabilities."""
    return torch.tensor(p).log()


def slopes(loss, *logps):
    """d loss / d ln pi of every token, one answer after the other."""
    leaves = [lp.clone().requires_grad_() for lp in logps]
    loss(*leaves).backward()
    return torch.cat([x.grad for x in leaves])


def scored(*questions):
    """A batch of answers from the scores of each question's answers."""
    return [Sample(question=q, reward=r, old_logp=torch.zeros(1)) for q, scores in enumerate(questions) for r in scores]


def gaps(*args, **kw):
    return [(a.question, a.reward, b.reward) for a, b in pairs(*args, **kw)]


r = torch.tensor
# ---- 16: the reward model
check('reward model: the same score is a coin toss', (-reward_model_loss(r(1.0), r(1.0))).exp(), 0.5)
check('reward model: 2 points better', (-reward_model_loss(r(2.0), r(0.0))).exp(), 0.881)
check('reward model: ln 3 better', (-reward_model_loss(r(math.log(3)), r(0.0))).exp(), 0.75)
check('reward model: 100 more for both changes nothing', reward_model_loss(r(102.0), r(100.0)), reward_model_loss(r(2.0), r(0.0)))
check('reward model: slopes at ln 3', slopes(reward_model_loss, r([math.log(3)]), r([0.0])), [-0.25, 0.25])
check('reward model: sure and wrong is a large loss, not infinity', reward_model_loss(r(-1000.0), r(0.0)), 1000)

# ---- 16: from scores to pairs
batch = scored([0.2, 0.9, 0.5, 0.2], [0.7, 0.6], [1.0], [0.4, 0.4])
check('pairs: best against worst, and only inside a question', gaps(batch, 0.1), [(0, 0.9, 0.2), (1, 0.7, 0.6)])
check('pairs: a gap below the noise of the judge does not count', gaps(batch, 0.2), [(0, 0.9, 0.2)])
check('pairs: all from a gap of 0.35 on', gaps(batch, 0.35, all_pairs=True), [(0, 0.9, 0.5), (0, 0.9, 0.2), (0, 0.9, 0.2)])
check('pairs: all from a gap of 0.3 on', len(pairs(batch, 0.3, all_pairs=True)), 5)
check('pairs: equal scores never, not even without a smallest gap', len(pairs(scored([1, 1, 1], [0, 0]), 0.0)), 0)
check('pairs: 4 answers with different scores are the 6 pairs of the DPO paper', len(pairs(scored([1, 2, 3, 4]), 0.5, all_pairs=True)), 6)

# ---- 17: DPO. The answer A = two tokens of 0.5 and 0.6, so 0.30, and so on: the table of the handbook
now_a, ref_a, now_b, ref_b = ln(0.5, 0.6), ln(0.4, 0.5), ln(0.5, 0.3), ln(0.5, 0.6)
check('an answer is the product of its tokens', now_a.sum().exp(), 0.30)
check('A is 1.5 times as likely as before, B half', [log_ratio(now_a, ref_a).exp(), log_ratio(now_b, ref_b).exp()], [1.5, 0.5])
check('DPO: Delta = ln 3', dpo(now_a, now_b, ref_a, ref_b, beta=1), -math.log(0.75), 1e-6)
check('DPO: nothing has changed yet', dpo(ref_a, ref_b, ref_a, ref_b, beta=1), 0.693)
check('DPO: both half as likely is still a coin toss', (-dpo(ln(0.1), ln(0.15), ln(0.2), ln(0.3), beta=1)).exp(), 0.5)
check('DPO: the trap, A falls from 0.20 to 0.15 and the loss with it, because B falls from 0.30 to 0.10',
      dpo(ln(0.15), ln(0.10), ln(0.2), ln(0.3), beta=1), -math.log(2.25 / 3.25))
check('DPO: slopes are -+ beta sigmoid(-beta Delta)', slopes(lambda a, b: dpo(a, b, ref_a, ref_b, beta=1), now_a, now_b), [-0.25, -0.25, 0.25, 0.25])
check('DPO: a larger beta is not a stronger update', slopes(lambda a, b: dpo(a, b, ref_a, ref_b, beta=2), now_a, now_b), [-0.2, -0.2, 0.2, 0.2])


def best_policy(loss, size, steps=60):
    """The probabilities of `size` one-token answers after minimising a loss of their log-probabilities (from equal ones)."""
    logits = torch.zeros(size, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([logits], max_iter=steps, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        out = loss(logits.log_softmax(0)[:, None])
        out.backward()
        return out
    opt.step(closure)
    return logits.softmax(0).detach()


ref, reward, beta = r([[0.5], [0.3], [0.2]], dtype=torch.float64).log(), r([0.0, 1.0, 0.5], dtype=torch.float64), 0.5
closed_form = (ref[:, 0] + reward / beta).softmax(0)
every = lambda lp: sum(torch.sigmoid(reward[i] - reward[j]) * dpo(lp[i], lp[j], ref[i], ref[j], beta) for i in range(3) for j in range(3) if i != j)
check('DPO: its best policy is pi_ref exp(reward / beta) / Z (eq. 4)', best_policy(every, 3), closed_form)
even = r([[0.5], [0.5]], dtype=torch.float64).log()
check('IPO: one answer always wins, tau 0.5: sigmoid(0.5 / tau) (sec. 5.3.1)', best_policy(lambda lp: ipo(lp[0], lp[1], even[0], even[1], 0.5), 2)[0], 0.731)
check('IPO: tau 5 stays close to the reference', best_policy(lambda lp: ipo(lp[0], lp[1], even[0], even[1], 5.0), 2)[0], 0.525)


def one_token(delta):
    """A pair with this Delta: the better answer has gained it against the reference, the worse one is where it was."""
    return [r([x], dtype=torch.float64) for x in (-1.0, -1.0, -1.0 - delta, -1.0)]


check('DPO: if one answer always wins there is no goal, the loss still falls beyond Delta = 20, for any beta',
      [dpo(*one_token(21), beta) < dpo(*one_token(20), beta) for beta in (0.1, 1, 5)], [1, 1, 1])
pull = lambda loss, *logps: -slopes(loss, *logps)[0] * logps[0].numel()  # of the whole better answer
check('DPO: the pull is down to 5% of beta at Delta = 3 / beta, so at 30 for the usual 0.1 and at 3 for 1',
      [pull(lambda a, b: dpo(a, b, *one_token(3 / beta)[2:], beta), *one_token(0)[:2]) / beta for beta in (0.1, 1)], [0.047, 0.047])

# ---- 18: IPO
for delta, want in ((0, 1), (0.8, 0.04), (1, 0), (1.2, 0.04), (2, 1)):
    check(f'IPO: tau 0.5, Delta {delta}', ipo(*one_token(delta), tau=0.5), want)
check('IPO: beyond its goal it pulls back', slopes(lambda a, b: ipo(a, b, r([-3.0]), r([-1.0]), tau=0.5), r([-1.0]), r([-1.0])), [2, -2])
check('IPO: a sum over the answer, not a mean', ipo(r([-1.0] * 4), r([-1.0]), r([-1.5] * 4), r([-1.0]), tau=0.5), 1)

# ---- 18: SimPO. The better answer has 10 tokens of ln p = -0.4, the worse one 3 of -0.8
long, short = r([-0.4] * 10), r([-0.8] * 3)
check('SimPO: the sums rank the pair the wrong way round', [long.sum(), short.sum()], [-4, -2.4])
check('SimPO: 2 x 0.4 - 0.5 goes into the sigmoid', simpo(long, short, beta=2, gamma=0.5), math.log(1 + math.exp(-0.3)))
check('SimPO: a lead of exactly the margin is a coin toss', simpo(long, short, beta=2, gamma=0.8), 0.693)
check('SimPO: at its margin it still pulls with half its force, 5% are left at (3 + gamma) / beta per token',
      [pull(lambda a, b: simpo(a, b, beta=2, gamma=0.4), r([-0.1]), r([-0.1 - lead])) / 2 for lead in (0.2, 1.7)], [0.5, 0.047])
check('SimPO: length does not matter', simpo(r([-0.4] * 40), short, gamma=0.5), simpo(long, short, gamma=0.5))
check('SimPO: every answer shares one pull among its tokens', slopes(lambda a, b: simpo(a, b, beta=2, gamma=0.8), long, short), [-0.1] * 10 + [1 / 3] * 3)

# ---- 18: ORPO
check('ORPO: odds of 0.6 and 0.8', [log_odds(ln(0.6)).exp(), log_odds(ln(0.8)).exp()], [1.5, 4])
check('ORPO: p is the geometric mean, 0.9 and 0.4 make 0.6', log_odds(ln(0.9, 0.4)).exp(), 1.5)
check('ORPO: imitation plus lambda times the odds', [orpo(ln(0.8), ln(0.6), lam=x) for x in (0, 1)], [0.2231, 0.2231 + math.log(1 + 1.5 / 4)])
check('ORPO: the same odds, lambda ln 2 on top', orpo(ln(0.8), ln(0.8), lam=0.5), 0.2231 + 0.5 * 0.6931)
d = 1 / (1 + 4 / 1.5)  # eq. 9; the slopes follow eq. 10, with the minus sign that eq. 8 of the paper leaves out
check('ORPO: slopes', slopes(lambda a, b: orpo(a, b, lam=1), ln(0.8), ln(0.6)), [-1 - d / 0.2, d / 0.4])
sure = slopes(lambda a, b: orpo(a, b, lam=1), r([0.0, 0.0]), r([0.0]))
check('ORPO: finite when the model is completely sure, and the worse answer is still pushed down',
      [sure.isfinite().all(), orpo(r([0.0]), r([0.0])).isfinite(), sure[2] > 1], [1, 1, 1])
check('ORPO: no digits lost near p = 1', [log_odds(r([-1e-4])), log_odds(r([-50.0]))], [math.log(1 / math.expm1(1e-4)), -50], 0.02)

# ---- 18: KTO. The reference gave the answer 10%, the model gives 20%
now, ref = ln(0.2), ln(0.1)
check('KTO: ln 2 against the reference', log_ratio(now, ref), 0.693)
check('KTO: marked good, marked bad', [kto(now, ref, good, z0=0.2, beta=1) for good in (True, False)], [0.379, 0.621])
check('KTO: weights', [kto(now, ref, good, z0=0.2, beta=1, weights=(2, 3)) for good in (True, False)], [2 * 0.3792, 3 * 0.6208])
check('KTO: a good answer goes up, a bad one down', [slopes(lambda a: kto(a, ref, good, z0=0.2, beta=1), now) for good in (True, False)], [-0.2354, 0.2354])
check('KTO: already won or hopeless, no pull', [slopes(lambda a: kto(a, a.detach() + x, True, z0=0.0, beta=1), now) for x in (-20, 20)], [0, 0])
check('KTO: reference point, the mean over the answers', reference_point([ln(0.4, 0.5), ln(0.1)], [ln(0.1, 0.5), ln(0.2)]), math.log(4 / 2) / 2)
check('KTO: reference point never below 0', reference_point([ln(0.1), ln(0.3)], [ln(0.4), ln(0.2)]), 0)
check('KTO: no gradient through the reference point', reference_point([now.clone().requires_grad_()], [ref]).requires_grad, 0)
check('KTO: mismatched, the shift by one of the paper', mismatched(scored([1], [0], [1], [0])), [1, 2, 3, 0])
check('KTO: mismatched, never an answer to the same question', mismatched(scored([1, 0], [1, 0])), [2, 2, 0, 0])
try:
    mismatched(scored([1, 0])); told = False
except ValueError:
    told = True
check('KTO: one question alone has no mismatched answers', told, True)
check('KTO: 1 good for 10 bad, weights 10 to 15', [class_weights(5, 50)[0], class_weights(5, 50, 1.5)[0]], [10, 15])
check('KTO: only good answers', class_weights(8, 0), (1, 1))

# ---- on a real model (random weights): directions, any grouping, one answer at a time
torch.manual_seed(0)
model = world.Model()
qs, better, worse = ['3+5+4=', '1+2+3+4=', '9+9+9='], ['8,12.', '3,6,10.', '18,27.'], ['8,13.', '3,5,9.', '17,26.']
both, texts = qs + qs, better + worse
frozen = [lp.detach() - 0.1 * torch.rand_like(lp) for lp in world.logps(model, both, texts)]  # a reference that differs a little


def pair_loss(name, lp, i):
    refs = (frozen[i], frozen[i + 3]) if name in NEEDS_REFERENCE else ()
    return PAIRWISE[name](lp[i], lp[i + 3], *refs)


def gradient(loss):
    """Of all weights, for a loss of the list of log-probabilities."""
    return torch.cat([g.flatten() for g in torch.autograd.grad(loss(world.logps(model, both, texts)), list(model.parameters()))])


def after_a_step(g, size=0.01):
    """The log-probabilities after a small step against the gradient."""
    with torch.no_grad():
        moved = torch.nn.utils.parameters_to_vector(model.parameters()) - size * g / g.norm()
        other = world.Model()
        torch.nn.utils.vector_to_parameters(moved, other.parameters())
        return world.logps(other, both, texts)


before = [lp.detach() for lp in world.logps(model, both, texts)]
for name in PAIRWISE:
    whole = lambda lp: sum(pair_loss(name, lp, i) for i in range(3)) / 3
    g = gradient(whole)
    later = after_a_step(g)
    size = torch.sum if name in NEEDS_REFERENCE else torch.mean  # what the method compares
    lead = lambda lp: sum(size(lp[i]) - size(lp[i + 3]) for i in range(3))
    check(f'{name}: a step lowers the loss and widens the gap', [whole(later) < whole(before), lead(later) > lead(before)], [1, 1])
    check(f'{name}: pair by pair in another order, the same gradient', sum(gradient(lambda lp: pair_loss(name, lp, i) / 3) for i in (2, 0, 1)), g, 1e-5)
    weights = token_weights(whole, before)
    check(f'{name}: answer by answer, the same gradient', sum(gradient(lambda lp: (weights[k] * lp[k]).sum()) for k in range(6)), g, 1e-5)
    same = gradient(lambda lp: PAIRWISE[name](lp[0], lp[0], *((frozen[0], frozen[0]) if name in NEEDS_REFERENCE else ()))).abs().max()
    check(f'{name}: twice the same answer ' + ('is imitated' if name == 'orpo' else 'teaches nothing'), same > 1e-3, name == 'orpo')
marks = [True, True, False, False, False, True]
z0 = reference_point(before, frozen)
whole = lambda lp: sum(kto(lp[k], frozen[k], marks[k], z0) for k in range(6)) / 6
later = after_a_step(gradient(whole))
check('kto: a step lowers the loss', whole(later) < whole(before), 1)
check('kto: good answers up, bad ones down', [(later[k].sum() - before[k].sum() > 0) == marks[k] for k in range(6)], [1] * 6)
check('token_weights: an answer that is in no pair counts 0', token_weights(lambda lp: pair_loss('dpo', lp, 0), before)[1], [0] * before[1].numel())

print('RESULT:', 'all passed' if not failures else f'{failures} FAILED')
sys.exit(1 if failures else 0)
