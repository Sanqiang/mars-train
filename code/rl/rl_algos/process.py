"""Feedback inside an answer. Math-Shepherd asks after every step how often the right result can still be reached from there. PRIME learns a score
for every token from nothing but the final results."""
import torch
import torch.nn.functional as F

from rl_algos.critic import to_go
from rl_algos.online import DAPO, GRPO, by_question, leave_one_out, rewards, standardised


# ---------------------------------------------------------------- Math-Shepherd (2312.08935)

def hard(results):
    """Eq. 3: a step is good (1) if at least one of its continuations reaches the right result. results: 1 or 0 for each continuation."""
    return float(any(results))


def soft(results):
    """Eq. 4: the share of the continuations that reach it. It measures the chance to get there from this step, for the model that writes the
    continuations. It does not say that the step itself is right: a wrong step can be repaired later, and a right one spoilt."""
    return sum(results) / len(results)


def step_scores(prefixes, finish, n=8, estimate=soft):
    """One score per prefix (a question and its answer up to the end of a step), each from n continuations (sec. 3.3.2; the paper takes 8).
    finish: gets a list of prefixes, writes every one to its end and returns 1 or 0 for each. Equal prefixes share their continuations.
    A complete answer needs none: its last step has the answer's own score. Even so this is the costly part: in the toy world, with answers of two or
    three steps, one and a half times as much text as the answers themselves."""
    different = list(dict.fromkeys(prefixes))
    results = finish([p for p in different for _ in range(n)])
    score = {p: estimate(results[i * n:(i + 1) * n]) for i, p in enumerate(different)}
    return [score[p] for p in prefixes]


def answer_score(steps, how=min):
    """One score for a whole answer, to pick the best of several: that of its worst step (sec. 3.4). math.prod instead of min multiplies them, which
    makes every further step cost something."""
    return how(steps)


def reward_steps(s, ends, scores):
    """Gives the answer its process rewards: the score of every step on the step's last token. ends: the places of these tokens, in order."""
    s.extra['ends'] = torch.tensor(ends, device=s.old_logp.device)
    s.token_reward = torch.zeros_like(s.old_logp)
    s.token_reward[s.extra['ends']] = s.old_logp.new_tensor(scores)


class MathShepherd(GRPO):
    """GRPO with a score per step (reward_steps) in place of one per answer. This is the paper's step-by-step PPO (sec. 3.5) without a critic, as
    DeepSeekMath describes it (2402.03300, sec. 4.1.3): the scores are standardised over all steps of the question, and a token gets the sum of its
    own step's and all later ones. With a critic: PPO takes the same token_reward."""
    needs = ('token_reward',)

    def credit(self, group, scores):
        """The advantage of every step, one tensor per answer, like the scores."""
        together = standardised(torch.cat(scores), self.std_floor)
        return [to_go(x) for x in together.split([len(x) for x in scores])]

    def prepare(self, batch):
        for group in by_question(batch):
            for s, x in zip(group, self.credit(group, [s.token_reward[s.extra['ends']] for s in group])):
                step = torch.searchsorted(s.extra['ends'], torch.arange(s.length, device=x.device))  # the step each token belongs to
                s.adv = torch.cat([x, x.new_zeros(1)])[step]  # text after the last step belongs to none and gets 0
        self.weigh(batch)
        return batch


class StepChange(MathShepherd):
    """The same scores, but a step gets what it has changed: the score after it minus the score before it (before the first step: the mean of the
    question's answers). Soft scores estimate the value V, so this is the surprise delta of GAE (1506.02438, eq. 10), not a part of Math-Shepherd.
    The changes of an answer add up to its own score minus the mean: the outcome is only distributed over the steps, more steps earn nothing."""

    def credit(self, group, scores):
        start = rewards(group).mean()[None]
        return [x - torch.cat([start, x[:-1]]) for x in scores]


# ---------------------------------------------------------------- PRIME (2502.01456)

def implicit_reward(prm_logp, ref_logp, beta=0.05):
    """Eq. 3: the process reward of every token, beta x ln(pi_phi/pi_ref). pi_phi is the reward model, a language model that starts as a copy of
    the reference model pi_ref, so that all rewards are 0 at first. The sum over the answer is the reward model's score for the whole answer.
    The reward has no upper limit: for a token that pi_ref finds almost impossible it can be anything, right or wrong. beta (0.05 in the paper)
    keeps it small next to the outcome. In the toy world 0.2 is already too much: the model learns to write such tokens."""
    return beta * (prm_logp - ref_logp)


def prm_loss(prm_logp, ref_logp, outcome, beta=0.05):
    """The reward model's loss for one answer (algorithm 1, line 8); that of a batch is the mean over its answers. Cross-entropy between
    sigma(score of the answer) and the outcome, 0 or 1, or a share between them. No step is ever labelled."""
    score = implicit_reward(prm_logp, ref_logp, beta).sum()
    return F.binary_cross_entropy_with_logits(score, score.new_tensor(float(outcome)))


class PRIME(DAPO):
    """PRIME, eq. 5 and 6. The advantage of a token has two parts: the outcome against that of the question's other answers (RLOO), and the process
    rewards from this token on, each minus the others' average reward per token. (Eq. 5 writes the others' whole score there; the text above it and
    eq. 7 say average, and only that has the size of one token's reward.) Clipped like PPO, mean over the tokens, questions without a difference
    left out. token_reward: implicit_reward of the reward model as it was before its update on this batch (appendix B.2). beta is for that function
    and for prm_loss, which the trainer calls; it stands here so that there is one place for it."""
    needs = ('token_reward',)
    gamma, beta = 1.0, 0.05

    def __init__(self, hi=1.2, **kw):
        super().__init__(hi=hi, **kw)

    def prepare(self, batch):
        batch = self.informative(batch)
        for group in by_question(batch):
            average = torch.stack([s.token_reward.mean() for s in group])
            others = (average.sum() - average) / (len(group) - 1)
            for s, outcome, base in zip(group, leave_one_out(rewards(group)), others):
                s.adv = outcome + to_go(s.token_reward - base, self.gamma)
        self.weigh(batch)
        return batch


PROCESS = dict(math_shepherd=MathShepherd, step_change=StepChange, prime=PRIME)
