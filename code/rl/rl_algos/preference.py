"""Learning from comparisons. DPO, IPO, SimPO, ORPO and a reward model need two answers to the same question of which one is better; KTO needs
single answers, each marked good or bad.

The losses are plain functions of log-probabilities: win, lose and logp hold one number per token that the model wrote in one answer (no prompt, no
padding, no text that a tool returned), ref_win, ref_lose and ref the same tokens under the frozen reference model. Each function returns the loss of
one pair (KTO: of one answer), and the loss of a batch is the mean over them. So a trainer can take the pairs one by one or in any grouping, and with
token_weights even the answers one by one.

Notation, as in the handbook: Delta = ln pi/pi_ref of the better answer minus ln pi/pi_ref of the worse one, each summed over the whole answer.
DPO, IPO and SimPO look only at a difference, and that also grows when both answers become rarer and the worse one falls faster. ORPO and KTO pull the
good answer up by itself as well. What ends the pull is the constant that says how much is enough: beta, tau, SimPO's beta and gamma. It has to fit
the length of the answers. If it asks for too much, bad answers are pushed down without end and the good ones sink with them, KTO's too
(toy/train_preference.py shows it). So watch the log-probability of the good answers during training, not only the loss."""
from itertools import combinations

import torch
import torch.nn.functional as F

from rl_algos.online import by_question


# ---------------------------------------------------------------- 16 from scores to comparisons, and the reward model

def pairs(batch, min_gap, all_pairs=False):
    """Scored answers become comparisons: per question (better, worse), its best against its worst answer (as SimPO does, sec. 3) or, with all_pairs,
    any two answers (as DPO does, app. C.1). Only from a gap of min_gap on: the scores of a judge are continuous and noisy, 0.71 against 0.69 says
    nothing about which answer is better, and the losses below would learn this coin toss as eagerly as a clear difference. Equal scores never count.

    This function is also all that is left of RLAIF, Constitutional AI and Self-Rewarding once the scores are there. They differ from RLHF in who
    judges, not in what is learned from it: another model instead of people (RLAIF), a model that was handed written principles (Constitutional AI,
    which before that also imitates answers the model has criticised and rewritten by them), or the model in training itself, in rounds with new
    answers (Self-Rewarding). The danger is the same too: what the judge likes for a wrong reason becomes a habit, and in rounds it grows. So they
    have no methods of their own here, and what has to be checked is the judge."""
    out = []
    for group in by_question(batch):
        ranked = sorted(group, key=lambda s: s.reward, reverse=True)
        candidates = combinations(ranked, 2) if all_pairs else [(ranked[0], ranked[-1])]
        out += [(a, b) for a, b in candidates if a.reward > b.reward and a.reward - b.reward > min_gap - 1e-9]  # 0.7 - 0.6 is a little below 0.1
    return out


def reward_model_loss(better, worse):
    """The reward model, DPO eq. 2: -ln sigmoid(r(A) - r(B)), for its scores of the better and of the worse answer.
    exp(-loss) is the probability with which it would have chosen A (Bradley and Terry). Only differences count, so the scores have no zero of their
    own: a policy that learns from them must compare them inside one question, as GRPO and RLOO do."""
    return -F.logsigmoid(better - worse)


# ---------------------------------------------------------------- 17 DPO

def log_ratio(logp, ref):
    """ln pi(y|x) / pi_ref(y|x) of a whole answer: a sum, because the probability of an answer is the product over its tokens."""
    return (logp - ref).sum()


def dpo(win, lose, ref_win, ref_lose, beta=0.1):
    """DPO, eq. 7: -ln sigmoid(beta Delta). The better answer is to gain more against the reference than the worse one.
    Its best policy is the one that maximises a reward minus beta KL(pi || pi_ref) (eq. 3 and 4), but no reward model is needed. So a larger beta stays
    closer to the reference; it is not a stronger update. The pull is almost over at Delta = 3 / beta. The paper uses 0.1, for summaries 0.5."""
    return -F.logsigmoid(beta * (log_ratio(win, ref_win) - log_ratio(lose, ref_lose)))


# ---------------------------------------------------------------- 18 IPO, SimPO, ORPO, KTO

def ipo(win, lose, ref_win, ref_lose, tau=0.1):
    """IPO, eq. 17: (Delta - 1/(2 tau))^2. The lead of the better answer has a finite goal and is pulled back beyond it.
    DPO pushes on for ever if one answer always wins. Delta is a sum over the answer, as in DPO: the paper does not divide by the length, so the goal
    has to be chosen for the length. It names no usual tau for language models; SimPO's authors tried 0.01 to 1."""
    return (log_ratio(win, ref_win) - log_ratio(lose, ref_lose) - 1 / (2 * tau)) ** 2


def simpo(win, lose, beta=2.0, gamma=1.0):
    """SimPO, eq. 6: the mean log-probability per token takes the place of the ratio to a reference model.
    So a long answer has no disadvantage, and the better answer has to lead by the margin gamma. It asks that the better answer be likelier than the
    worse one, not only likelier than before: rare but good answers pull hard. The paper recommends beta 2 to 2.5 and gamma 0.5 to 1.5."""
    return -F.logsigmoid(beta * (win.mean() - lose.mean()) - gamma)


def log_odds(logp):
    """ln p/(1-p) for p = the geometric mean of the token probabilities (ORPO, eq. 3 and 4). -expm1(ln p) is 1 - p without losing its digits near
    p = 1, and the 1e-6 keeps the value and its gradient finite at p = 1; a limit on p instead would cut the gradient off there."""
    mean = logp.mean()
    return mean - torch.log(-torch.expm1(mean - 1e-6))


def orpo(win, lose, lam=0.1):
    """ORPO, eq. 6 and 7: imitate the better answer and raise its odds against those of the worse one.
    The imitation, the mean -ln p of the tokens, takes the place of a reference model. lam is lambda: 0.1 for the paper's Mistral models, 0.2 for
    Llama-2, 0.25 for Phi-2; 0 leaves the imitation alone."""
    return -win.mean() - lam * F.logsigmoid(log_odds(win) - log_odds(lose))


def kto(logp, ref, good, z0, beta=0.1, weights=(1.0, 1.0)):
    """KTO, eq. 8, for one answer with one mark: a good one should have gained more than z0 against the reference, a bad one less.
    The paper writes lambda - lambda sigmoid(x), which is lambda sigmoid(-x). weights are lambda_D for good and lambda_U for bad answers. The curve is
    flat on both sides, so an answer that is already where it should be, or hopelessly far from it, hardly pulls. With a judge's scores, good means
    above a threshold; or take both sides of the pairs, as the paper does."""
    x = beta * (log_ratio(logp, ref) - z0)
    return weights[0] * torch.sigmoid(-x) if good else weights[1] * torch.sigmoid(x)


def mismatched(batch):
    """For KTO's reference point: per answer the index of an answer to another question. The paper shifts by one, (x1, y2), (x2, y3) ... (xm, y1);
    here the shift goes on while the question is still the same, because a trainer often has several answers to one question in a row."""
    if len({s.question for s in batch}) < 2:
        raise ValueError('the reference point needs answers to at least 2 questions')
    n = len(batch)
    return [next(j % n for j in range(i + 1, i + n) if batch[j % n].question != s.question) for i, s in enumerate(batch)]


def reference_point(logps, refs):
    """KTO, sec. 4.1 "KL Estimate": z0, how far the model has moved from the reference on average, from the log-probabilities of mismatched answers
    under both. Never below 0, one number for the whole (micro-)batch, and without a gradient. It costs a pass of both models over other pairings; where
    it stays 0 anyway, as in the toy world, the paper allows to leave that out and take 0."""
    return torch.stack([log_ratio(a, b) for a, b in zip(logps, refs)]).mean().clamp_min(0).detach()


def class_weights(n_good, n_bad, ratio=1.0):
    """KTO, eq. 9: the weights with which all good answers together count `ratio` times as much as all bad ones. The paper found 1 to 1.5 best."""
    return (ratio * n_bad / n_good, 1.0) if n_good and n_bad else (1.0, 1.0)


# ---------------------------------------------------------------- what a trainer needs besides

PAIRWISE = dict(dpo=dpo, ipo=ipo, simpo=simpo, orpo=orpo)
NEEDS_REFERENCE = ('dpo', 'ipo', 'kto')


def token_weights(loss, logps):
    """d loss / d ln pi of every token, for a loss (a function of the list logps) that ties several answers together. With it only one answer at a
    time has to be in memory: first all log-probabilities without gradients, then this, then per answer (weights * its log-probabilities).sum()
    .backward(). That is exactly the gradient of the loss, and an answer that is part of several pairs is still computed only once."""
    leaves = [lp.detach().requires_grad_() for lp in logps]
    return torch.autograd.grad(loss(leaves), leaves, materialize_grads=True)
