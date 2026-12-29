#!/usr/bin/env python3
"""The formulas of critic.py, process.py and explore.py against numbers that can be worked out by hand, among them all of the handbook's (chapters
2, 19 and 20), and against a second way to write the same thing.
  python tests/test_process.py"""
import copy, itertools, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from rl_algos.critic import *
from rl_algos.explore import *
from rl_algos.online import DAPO, GRPO, ReinforcePP, Sample, ratio
from rl_algos.process import *

torch.set_num_threads(2)
failures = 0
r = torch.tensor
ln = math.log


def check(name, got, want, tol=1e-3):
    global failures
    got, want = torch.as_tensor(got, dtype=torch.float64).flatten(), torch.as_tensor(want, dtype=torch.float64).flatten()
    good = got.shape == want.shape and bool((got - want).abs().max() <= tol)
    failures += not good
    print(('PASS ' if good else 'FAIL ') + name + ('' if good else f' :: got {got.tolist()}, want {want.tolist()}'))


def answer(p, reward=0.0, question=0, **extra):
    """An answer whose tokens had the probabilities p when it was written."""
    return Sample(question=question, reward=reward, old_logp=r(p).log(), **extra)


def flat(tensors):
    return torch.cat([torch.as_tensor(t).flatten() for t in tensors])


def gradients(method, batch, now=None):
    """d loss / d ln pi of every token, averaging included, for the answers that are trained on. now: the current ln pi of each answer."""
    out = []
    for s in method.prepare(batch):
        logp = (now[id(s)] if now else s.old_logp).clone().requires_grad_()
        method.loss(s, logp).backward()
        out.append(logp.grad)
    return out


def random_batch(seed, questions=4, answers=4):
    """Answers of different length with everything a method can ask for, and a policy that has moved on since."""
    g = torch.Generator().manual_seed(seed)
    batch = []
    for i in range(questions * answers):
        n = int(torch.randint(3, 9, (), generator=g))
        s = Sample(question=i // answers, reward=float(torch.rand((), generator=g)), old_logp=-3 * torch.rand(n, generator=g))
        s.ref_logp, s.values, s.entropy = s.old_logp - 0.2 * torch.rand(n, generator=g), torch.rand(n, generator=g), torch.rand(n, generator=g)
        reward_steps(s, [1, n - 1], [float(torch.rand((), generator=g)), s.reward])
        batch.append(s)
    return batch, {id(s): s.old_logp + 0.3 * torch.randn(s.length, generator=g) for s in batch}


# ---------------------------------------------------------------- the critic (chapter 2)
check('to_go: the rest of the row', to_go(r([1., 2, 3])), [6, 5, 3])
check('to_go: further away counts less', to_go(r([1., 2, 3]), 0.5), [2.75, 3.5, 3])
rew, val = r([0., 1]), r([0.3, 0.5])
check('GAE of the handbook: 0.2 + 0.8 x 0.5', gae(rew, val, lam=0.8), [0.6, 0.5])
check('GAE: lam 0 is the surprise at one token (eq. 17)', gae(rew, val, lam=0.0), [0.2, 0.5])
check('GAE: lam 1 is the result minus the estimate (eq. 18)', gae(rew, val, lam=1.0), [0.7, 0.5])
check('GAE: two steps later counts 0.64', gae(r([0., 0, 1]), torch.zeros(3), lam=0.8), [0.64, 0.8, 1])
check('GAE: the same end is worth 0.7 where 0.3 was expected, 0.1 where 0.9 was', gae(rew, r([0.3, 0.9]), lam=1.0), [0.7, 0.1])


def by_definition(reward, values, gamma, lam, most=600):
    """Eq. 16 in its first line: the weighted mean of the k-step estimates of eq. 14, for an episode that is followed by nothing."""
    n, out = len(reward), []
    reward, values = torch.cat([reward, torch.zeros(most + 1)]).double(), torch.cat([values, torch.zeros(most + 1)]).double()
    for t in range(n):
        paid = torch.cumsum(reward[t:t + most] * gamma ** torch.arange(most), 0)
        later = gamma ** torch.arange(1, most + 1) * values[t + 1:t + most + 1]
        out.append(((1 - lam) * lam ** torch.arange(most) * (paid + later - values[t])).sum())
    return torch.stack(out)


g = torch.Generator().manual_seed(0)
rr, vv = torch.randn(7, generator=g), torch.randn(7, generator=g)
check('GAE equals its definition, a mean of k-step estimates', gae(rr, vv, 0.9, 0.95), by_definition(rr, vv, 0.9, 0.95), 1e-5)

s = answer([0.5, 0.5], 1.0, values=val)
m = PPO(lam=0.8)
kept = m.prepare([s])
check('PPO: the advantages are standardised over the batch', s.adv, [1, -1])
check('critic: the target is the old estimate plus the advantage', s.extra['target'], [0.9, 1.0])
check('critic: half the mean squared error', value_loss(s, val), (0.36 + 0.25) / 4)
v = val.clone().requires_grad_()
value_loss(s, v).backward()
check('critic: a better result than expected raises the estimates', v.grad, [-0.3, -0.25])
PPO(lam=1.0).prepare([s])
check('critic: with lam 1 the target is the real result', s.extra['target'], [1, 1])
check('critic: nothing to learn when it is right', value_loss(s, r([1., 1])), 0)
right = answer([0.5, 0.5, 0.5], 1.0, values=r([0.6, 0.2, 0.9]))
check('PPO judges the tokens of one right answer differently: the first one made it worse', PPO(lam=0.0).returns([right])[0], [-0.4, 0.7, 0.1])
s = answer([0.5, 0.25], 1.0, values=torch.zeros(2), ref_logp=r([0.25, 0.25]).log())
check('PPO: the distance to the reference model is taken off the reward', PPO(kl=0.1, lam=1.0).returns([s])[0], [1 - 0.1 * ln(2), 1])
s = answer([0.5, 0.5, 0.5], 1.0, values=torch.zeros(3), token_reward=r([0.5, 0, 0.25]))
check('PPO: rewards after every step', PPO(lam=1.0).returns([s])[0], [0.75, 0.25, 0.25])
batch, now = random_batch(1)
for s in batch:
    s.values, s.token_reward = torch.zeros(s.length), None
for kl in (0.0, 0.1):
    check(f'PPO with a critic that says 0 is REINFORCE++ (kl {kl})', flat(gradients(PPO(lam=1.0, kl=kl), batch, now)),
          flat(gradients(ReinforcePP(kl=kl), batch, now)), 1e-6)
for a, x, want in ((-1, 0.6, 0), (-1, 1.5, -1.5), (1, 1.5, 0), (1, 0.6, 0.6)):
    s = answer([0.5])
    s.adv, logp = r([float(a)]), r([0.5 * x]).log().requires_grad_()
    PPO().gain(s, logp).sum().backward()
    check(f'PPO: A={a}, ratio {x}', logp.grad, want)
check('the ratio of the handbook: 20% have become 30%', ratio(answer([0.2]), r([0.3]).log()), 1.5)
every_right = [answer([0.5, 0.5], 1.0, question=q, values=torch.ones(2)) for q in range(3)]
noise = [answer([0.5], x, question=q, values=torch.zeros(1)) for q in range(2) for x in (0.70, 0.71)]
check('PPO: the floor of the std, differences like the noise of a judge stay small', flat(s.adv for s in PPO(std_floor=0.05).prepare(noise)), [-0.1, 0.1] * 2)
check('PPO: all right, and the critic knew it: no gradient', flat(gradients(PPO(), every_right)), torch.zeros(6))

# ---------------------------------------------------------------- Math-Shepherd (chapter 19)
for n, right, want in ((4, 1, (1, 0.25)), (8, 1, (1, 0.125)), (20, 1, (1, 0.05)), (8, 0, (0, 0)), (8, 8, (1, 1))):
    results = [1] * right + [0] * (n - right)
    check(f'Math-Shepherd: {right} of {n} continuations right, hard and soft', [hard(results), soft(results)], want)
tries = [(x, math.prod(0.1 if i else 0.9 for i in x)) for x in itertools.product((0, 1), repeat=8)]
check('Math-Shepherd: one chance in ten, eight tries: 57% of the hard labels say good', sum(p * hard(x) for x, p in tries), 0.570)
check('Math-Shepherd: and the soft label is right on average', sum(p * soft(x) for x, p in tries), 0.1, 1e-9)
asked = []


def finish(prefixes):
    """A stand-in for a model: from 'a' every second continuation is right, from 'b' none, from 'c' all."""
    asked.extend(prefixes)
    return [{'a': i % 2, 'b': 0, 'c': 1}[p] for i, p in enumerate(prefixes)]


check('Math-Shepherd: the scores go to the right prefixes', step_scores(['a', 'b', 'a', 'c'], finish, n=4), [0.5, 0, 0.5, 1])
check('Math-Shepherd: equal prefixes share their continuations', len(asked), 12)
check('Math-Shepherd: hard scores', step_scores(['a', 'b', 'a', 'c'], finish, n=4, estimate=hard), [1, 0, 1, 1])
first, second = [0.9, 0.9, 0.9], [0.99, 0.7, 0.99]
check('a whole answer is as good as its worst step', [answer_score(first), answer_score(second)], [0.9, 0.7])
check('or the product of its steps', [answer_score(first, math.prod), answer_score(second, math.prod)], [0.729, 0.686])


def two_steps(scores, lengths=(2, 1), question=0):
    """Answers of two steps each; the score of the last step is the answer's own."""
    out = []
    for a, b in scores:
        out.append(answer([0.5] * sum(lengths), b, question))
        reward_steps(out[-1], [lengths[0] - 1, sum(lengths) - 1], [a, b])
    return out


b = two_steps([(1.0, 0.5), (0.5, 0.0)])
check('reward_steps: a score on the last token of its step', b[0].token_reward, [0, 1, 0.5])
MathShepherd().prepare(b)
check('Math-Shepherd: standardised over all steps, a token gets its own and the later ones', flat(s.adv for s in b),
      [1.414, 1.414, 0, -1.414, -1.414, -1.414])
b = two_steps([(0.8, 1.0), (0.4, 0.0)])
StepChange().prepare(b)
check('StepChange: what every step has changed', flat(s.adv for s in b), [0.3, 0.3, 0.2, -0.1, -0.1, -0.4])
check('StepChange: the changes add up to the score minus the mean', [s.adv[0] + s.adv[2] for s in b], [0.5, -0.5])
b = two_steps([(1.0, 1.0), (0.0, 1.0)])
check('two answers with the same result, one with a wrong step: the outcome alone teaches nothing', flat(gradients(GRPO(), b)), torch.zeros(6))
check('  with a score per step the right way gains and the wrong step loses', torch.sign(flat(-x for x in gradients(MathShepherd(), b))),
      [1, 1, 1, -1, -1, 1])
check('Math-Shepherd: all steps equally good, no gradient', flat(gradients(MathShepherd(), two_steps([(1.0, 1.0)] * 3))), torch.zeros(9))
check('StepChange: the same', flat(gradients(StepChange(), two_steps([(1.0, 1.0)] * 3))), torch.zeros(9))
s = answer([0.5] * 4, 1.0)
reward_steps(s, [0, 2], [1.0, 0.0])
for kind in (MathShepherd, StepChange):
    kind().prepare([s])
    check(f'{kind.__name__}: text after the last step gets nothing', s.adv[3], 0)

# ---------------------------------------------------------------- PRIME (chapter 19)
phi, ref = r([0.4, 0.3]).log(), r([0.2, 0.3]).log()
check('PRIME: beta x ln(phi/ref) for every token', implicit_reward(phi, ref), [0.05 * ln(2), 0])
check('PRIME: a fresh reward model knows nothing', prm_loss(ref, ref, 1), ln(2))
three = r([0.6, 0.5]).log(), r([0.2, 0.5]).log()
check('PRIME: the reward model says 3 to 1 for a right answer', prm_loss(*three, 1, beta=1.0), 0.288)
check('PRIME: the same for a wrong one', prm_loss(*three, 0, beta=1.0), ln(4))
check('PRIME: an outcome between 0 and 1', prm_loss(*three, 0.5, beta=1.0), (0.28768 + ln(4)) / 2)
for outcome, want in ((1, -0.25), (0, 0.75)):
    p = three[0].clone().requires_grad_()
    prm_loss(p, three[1], outcome, beta=1.0).backward()
    check(f'PRIME: outcome {outcome} moves all tokens of the answer alike', p.grad, [want] * 2)


def prime_pair(first=1.0, second=0.0):
    a, b = answer([0.5] * 2, first), answer([0.5] * 3, second)
    a.token_reward, b.token_reward = r([0.2, 0.4]), r([-0.1, -0.1, -0.1])
    return [a, b]


check('PRIME: outcome and process rewards joined (eq. 5)', flat(s.adv for s in PRIME().prepare(prime_pair())), [1.8, 1.5, -2.2, -1.8, -1.4])
plus = prime_pair()
for s in plus:
    s.token_reward = s.token_reward + 0.7
check('PRIME: a constant in all rewards drops out', flat(s.adv for s in PRIME().prepare(plus)), [1.8, 1.5, -2.2, -1.8, -1.4])
zero = prime_pair()
for s in zero:
    s.token_reward = torch.zeros(s.length)
check('PRIME: without process rewards it is RLOO', flat(s.adv for s in PRIME().prepare(zero)), [1, 1, -1, -1, -1])
check('PRIME: a question with only right answers is left out', len(PRIME().prepare(prime_pair(1.0, 1.0))), 0)
check('PRIME: every token of the batch counts the same', [s.share for s in PRIME().prepare(prime_pair())], [0.2, 0.2])

# Two tokens, each a or b; the answer is right if the second one is a. The reward model sees only right or wrong.
table = torch.zeros(3, 2, requires_grad=True)  # logits of the first token, and of the second one after a and after b
opt = torch.optim.Adam([table], lr=0.05)
answers = [(i, j) for i in (0, 1) for j in (0, 1)]
prm = lambda i, j: torch.stack([table.log_softmax(-1)[0, i], table.log_softmax(-1)[1 + i, j]])
even = torch.full((2,), ln(0.5))
for _ in range(100):
    loss = torch.stack([prm_loss(prm(i, j), even, j == 0, beta=1.0) for i, j in answers]).mean()
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    rewards_ = {a: implicit_reward(prm(*a), even, beta=1.0) for a in answers}
check('PRIME learns from outcomes alone which token decides: the first gets no reward', [rewards_[a][0] for a in answers], [0] * 4, 0.02)
check('  the second one does, plus for a and minus for b', [torch.sign(rewards_[a][1]) for a in answers], [1, -1, 1, -1])

# ---------------------------------------------------------------- entropy (chapter 20)
check('entropy: two halves', entropy(r([[0.5, 0.5]]).log()), 0.693)
check('entropy: 99 to 1', entropy(r([[0.99, 0.01]]).log()), 0.056)
check('entropy: 0.6 to 0.9 costs 0.673 - 0.325', entropy(r([[0.6, 0.4], [0.9, 0.1]]).log()), [0.673, 0.325])
check('entropy: a word with probability 0 adds nothing', entropy(r([[1.0, 0.0]]).log()), 0)
check('entropy: a surprising word (4.6) in a row with little entropy', [-ln(0.01), entropy(r([[0.99, 0.01]]).log())], [4.605, 0.056])


def rated(pairs):
    """Answers of one token each, with the given ln pi and advantage."""
    out = [Sample(question=0, reward=0.0, old_logp=r([float(lp)])) for lp, _ in pairs]
    for s, (_, a) in zip(out, pairs):
        s.adv = r(float(a))
    return out


check('covariance: likely and rewarded, unlikely and punished', covariance(rated([(-1, 1), (-3, -1)])), [1, 1])
check('covariance: unlikely and rewarded, likely and punished', covariance(rated([(-3, 1), (-1, -1)])), [-1, -1])
p, adv = r([0.5, 0.3, 0.2], dtype=torch.float64), r([1.0, -0.5, -1.75], dtype=torch.float64)  # the advantages have mean 0 under p
cov = covariance(rated([(ln(p[i]), adv[i]) for i in (0,) * 5 + (1,) * 3 + (2,) * 2])).mean()
change = (entropy((p.log() + 1e-3 * adv).log_softmax(-1)[None]) - entropy(p.log()[None])) / 1e-3
check('theorem 2: a step along the advantages changes the entropy by minus the covariance', change, -cov, 2e-3)

batch, now = random_batch(2)
as_dapo = {id(s): x for s, x in zip(batch, gradients(DAPO(hi=1.2), batch, now))}
check('Clip-Cov: in a small batch the share of the paper leaves nothing out', flat(gradients(ClipCov(), copy.deepcopy(batch))),
      flat(gradients(DAPO(hi=1.2), copy.deepcopy(batch))))
m = ClipCov(part=0.1, low=0.2)
got = {id(s): x for s, x in zip(batch, gradients(m, batch, now))}
cov, keep, n = covariance(batch), flat(s.keep for s in batch), sum(s.length for s in batch)
check('Clip-Cov: a tenth of the tokens is left out', int((keep == 0).sum()), int(0.1 * n))
check('Clip-Cov: only such with a high covariance', bool(((cov > 0.2) & (cov < 5))[keep == 0].all()), True)
check('Clip-Cov: they get no gradient, the others the same as before', flat(got.values()), flat(as_dapo.values()) * keep, 1e-7)
m = ClipCov(part=0.5, low=0.2)
m.prepare(batch)
check('Clip-Cov: not more than there are', int((flat(s.keep for s in batch) == 0).sum()), int(((cov > 0.2) & (cov < 5)).sum()))
for s in batch:
    s.keep = None


def listing(kind, batch, now, part, low=1.0, high=5.0, beta=1.0, dropped=None):
    """The paper's listing, on the whole batch in one piece."""
    old, adv = flat(s.old_logp for s in batch), flat(s.adv.expand(s.length) for s in batch)
    logp = flat(now[id(s)] for s in batch).requires_grad_()
    moved = (logp - old).exp()
    one, two = -moved * adv, -moved.clamp(0.8, 1.2) * adv
    if kind == 'clip_cov':
        one, two = torch.where(dropped, one.detach(), one), torch.where(dropped, two.detach(), two)
        torch.maximum(one, two).mean().backward()
    else:
        covs = (old - old.mean()) * (adv - adv.mean())
        chosen = covs.topk(int(part * len(covs))).indices
        one = one.index_add(0, chosen, beta * (logp - old).abs()[chosen])
        one.mean().backward()
    return logp.grad


m = ClipCov(part=0.1, low=0.2)
got = flat(gradients(m, batch, now))
check('Clip-Cov equals the listing of the paper', got, listing('clip_cov', batch, now, 0.1, dropped=flat(s.keep for s in batch) == 0), 1e-7)
for s in batch:
    s.keep = None
got = flat(gradients(KLCov(part=0.2), batch, now))
check('KL-Cov equals the listing of the paper', got, listing('kl_cov', batch, now, 0.2), 1e-7)
cov = covariance(batch)
check('KL-Cov: a fifth of the tokens is held, those with the highest covariance', flat(s.extra['held'] for s in batch),
      (cov >= cov.sort().values[-int(0.2 * n)]).double())
s = answer([0.5, 0.5, 0.5])
s.adv, s.extra['held'] = r(0.5), r([1., 1, 0])
logp = r([0.55, 0.5, 0.75]).log().requires_grad_()
KLCov().gain(s, logp).sum().backward()
check('KL-Cov: a held token that has moved is pulled back, a fresh one is not yet, a free one is not clipped', logp.grad, [1.1 * 0.5 - 1, 0.5, 1.5 * 0.5])

ten = [answer([0.5] * 6, 1.0), answer([0.5] * 4, 0.0)]
ten[0].entropy, ten[1].entropy = r([0.1, 0.9, 0.2, 0.1, 0.8, 0.0]), r([0.3, 0.1, 0.2, 0.0])
check('high entropy: 2 of 10 positions, each counts 1/2', flat(-x for x in gradients(HighEntropy(), ten)), [0, 0.5, 0, 0, 0.5, 0, 0, 0, 0, 0])
check('high entropy: the 4th highest is shared by two positions, so 5 are trained on', flat(-x for x in gradients(HighEntropy(part=0.4), ten)),
      [0, 0.2, 0.2, 0, 0.2, 0, -0.2, 0, -0.2, 0])
for s in ten:
    s.entropy = torch.ones(s.length)
check('high entropy: all alike, all are trained on', flat(gradients(HighEntropy(), ten)),
      flat(gradients(DAPO(), [answer([0.5] * 6, 1.0), answer([0.5] * 4, 0.0)])))
one_token = [answer([0.5], 1.0, entropy=r([0.2])), answer([0.5], 0.0, entropy=r([0.1]))]
check('high entropy: at least one position', flat(-x for x in gradients(HighEntropy(), one_token)), [1, 0])

for kind in (ClipCov, KLCov, HighEntropy):
    with_kl, without = (sum(m.loss(s, s.old_logp) for s in m.prepare(random_batch(6)[0])) for m in (kind(kl=0.1), kind()))
    batch, _ = random_batch(6)
    d = flat(s.ref_logp - s.old_logp for s in batch)
    check(f'{kind.__name__}: a KL term is the mean over all tokens, whatever the method chooses', with_kl - without, 0.1 * (d.exp() - d - 1).mean(), 1e-6)

# ---------------------------------------------------------------- the contract: every answer gives its share, and the shares add up
METHODS = {**CRITIC, **PROCESS, **EXPLORE}
for name, kind in METHODS.items():
    batch, now = random_batch(3)
    m = kind(**({'part': 0.1} if name == 'kl_cov' else {}))
    a = sum(m.loss(s, now[id(s)]) for s in m.prepare(batch))
    b = sum(m.loss(s, now[id(s)]) for s in reversed(m.prepare(batch[::-1])))
    check(f'{name}: the same loss in any order', a, b, 1e-5)
batch, now = random_batch(4)
PPO().prepare(batch)
new = {id(s): torch.rand(s.length) for s in batch}
check('critic: the shares add up to the mean over all tokens', sum(value_loss(s, new[id(s)]) for s in batch),
      ((flat(new[id(s)] for s in batch) - flat(s.extra['target'] for s in batch)) ** 2).mean() / 2, 1e-6)
for name, kind in METHODS.items():
    same, _ = random_batch(5)
    for s in same:
        s.reward, s.values = 1.0, torch.ones(s.length)
        reward_steps(s, [1, s.length - 1], [1.0, 1.0])
        if name == 'prime':
            s.token_reward = torch.zeros(s.length)
        if name == 'ppo':
            s.token_reward = None
    check(f'{name}: all answers equally good, no gradient', max((x.abs().max() for x in gradients(kind(), same)), default=0), 0)
for name, kind in METHODS.items():
    logits = torch.zeros(2, requires_grad=True)  # one question, answers of one token: word 0 is right
    batch = [answer([0.5], float(w == 0), entropy=r([0.7]), values=r([0.5])) for w in (0, 1, 1, 0)]
    for s in batch:
        reward_steps(s, [0], [s.reward])
    m = kind()
    sum(m.loss(s, logits.log_softmax(-1)[w][None]) for s, w in zip(m.prepare(batch), (0, 1, 1, 0))).backward()
    check(f'{name}: a step down the loss makes the right word likelier', bool(logits.grad[0] < 0 < logits.grad[1]), True)

print('RESULT:', 'all passed' if not failures else f'{failures} FAILED')
sys.exit(1 if failures else 0)
