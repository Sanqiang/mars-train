"""The policy-gradient methods, one class each: learn from answers the model has just written and the scores they got.

A trainer needs two calls and nothing else about a method:
  prepare(batch)        once per batch: who is compared with whom (the advantage) and how much every answer counts
  loss(sample, logp)    per answer: its share of the loss, from the current log-probabilities of its tokens
The shares of a batch add up to the method's loss. So a trainer can take the answers one by one or in any grouping, and gets the same gradient.
What it does with a batch is the method's to say too: `passes` times the whole of it, or cut into `parts`, with an update after each.

Notation, as in the handbook: rho = pi / pi_old of one token, s = the geometric mean of an answer's rho, W = their product.
With a single update per batch rho, s and W are exactly 1 and clipping never acts: GRPO, CISPO, GSPO and SAPO then differ only in how they
average. That is why most methods here use a batch `passes` times."""
import math
from collections import defaultdict
from dataclasses import dataclass, field

import torch


@dataclass
class Sample:
    """One answer. Tensors have one entry per token the model chose: no prompt, no padding, no text that a tool returned."""
    question: int  # answers to the same question are compared with each other
    reward: float
    old_logp: torch.Tensor  # log-probability of each token when it was written
    ref_logp: torch.Tensor | None = None  # the same tokens under the frozen reference model
    entropy: torch.Tensor | None = None  # of the whole distribution at each position, when it was written
    token_reward: torch.Tensor | None = None  # a score per token, for methods with process rewards or a critic
    values: torch.Tensor | None = None  # the critic's estimate before each token
    adv: torch.Tensor | None = None  # set by prepare: one number, or one per token
    share: float = 0.0  # set by prepare: the weight of the sum over the answer's tokens (or of the one number of a sequence-level method)
    keep: torch.Tensor | None = None  # set by prepare: 1 for tokens that are trained on. None: all
    extra: dict = field(default_factory=dict)

    @property
    def length(self):
        return self.old_logp.numel()


def by_question(batch):
    groups = defaultdict(list)
    for s in batch:
        groups[s.question].append(s)
    return list(groups.values())


def portions(batch, parts):
    """The batch in so many parts of whole questions, for an update after each. With every part the factor for its loss that makes up for its size.
    The advantages stay those of the whole batch. The papers of GSPO, SAPO and VESPO use an answer once and cut the batch into 4 to 64 parts: the later
    ones are learned from by a model that has changed since it wrote them. One pass in 4 parts makes as many updates as 4 passes and reads a quarter."""
    place = {group[0].question: k % parts for k, group in enumerate(by_question(batch))}
    cut = [[s for s in batch if place[s.question] == k] for k in range(min(parts, len(place)))]
    return [(some, len(batch) / len(some)) for some in cut]


def rewards(samples):
    return torch.tensor([float(s.reward) for s in samples], dtype=torch.float32, device=samples[0].old_logp.device)


def standardised(r, floor=0.0):
    """(R - mean) / std inside one question. floor: never divide by less, so that differences of the size of the judge's noise stay small.
    Equal scores give 0, also where rounding makes their mean differ from them: 1e-7 divided by a std of 1e-7 would be a full advantage."""
    std = r.std(unbiased=False)
    return (r - r.mean()) * (std > 1e-6) / (std.clamp_min(floor) + 1e-8)


def leave_one_out(r):
    """Each answer against the mean of the others."""
    if r.numel() < 2:
        raise ValueError('leave-one-out needs at least 2 answers per question')
    return r - (r.sum() - r) / (r.numel() - 1)


def clipped(ratio, adv, lo, hi):
    """PPO's objective C(ratio, A) = min(ratio A, clip(ratio) A): no further reward for a change that already went far enough."""
    return torch.minimum(ratio * adv, ratio.clamp(lo, hi) * adv)


class Method:
    """The common part. A subclass says how to compare (compare), how to average (weigh) and what is maximised (gain)."""
    passes = 4  # how often a batch is used
    parts = 1  # of whole questions, into which it is cut: portions(). 1: one update per pass
    needs = ()  # what a trainer must fill in besides reward and old_logp: 'ref_logp', 'entropy', 'values', 'token_reward'
    sequence_level = False  # one decision per answer instead of one per token
    gain_is_mean = False  # the gain of an answer is already a mean over its tokens: then the KL term has to be one too

    def __init__(self, lo=0.8, hi=1.2, std_floor=0.0, kl=0.0, passes=None, **settings):
        self.lo, self.hi, self.std_floor, self.kl = lo, hi, std_floor, kl
        self.passes = self.passes if passes is None else passes
        for name, value in settings.items():
            if not hasattr(type(self), name) or callable(getattr(type(self), name)) and not callable(value):  # only a function can take the place of a function
                raise TypeError(f'{type(self).__name__} has no setting {name}')
            setattr(self, name, value)
        if not all(type(x) is int and x > 0 for x in (self.passes, self.parts)):  # else it shows only after the first batch has been paid for
            raise ValueError(f'passes and parts must be whole numbers above 0, not {self.passes!r} and {self.parts!r}')
        if kl and 'ref_logp' not in self.needs:
            self.needs = (*self.needs, 'ref_logp')

    def prepare(self, batch):
        """Fills in adv and share. Returns the samples that are trained on."""
        for group in by_question(batch):
            for s, a in zip(group, self.compare(rewards(group))):
                s.adv = a
        self.weigh(batch)
        return batch

    def compare(self, r):
        return standardised(r, self.std_floor)

    def weigh(self, batch):
        """Token mean of an answer, then the mean over the answers of a question, then over the questions (GRPO)."""
        groups = by_question(batch)
        for group in groups:
            for s in group:
                s.share = 1 / (len(groups) * len(group) * s.length)

    def gain(self, s, logp):
        raise NotImplementedError

    def loss(self, s, logp):
        gain = self.gain(s, logp)
        if s.keep is not None:
            gain = gain * s.keep
        total = -gain.sum() * s.share
        if self.kl:  # stay near the reference model: x - 1 - ln x, never negative, its mean is the KL divergence
            d = s.ref_logp - logp
            total = total + self.kl * (d.exp() - d - 1).sum() * s.share * (1 / s.length if self.gain_is_mean else 1)
        return total


def ratio(s, logp):
    return (logp - s.old_logp).exp()


def token_mean(batch):
    """Every token of the batch counts the same, so a long answer counts more than a short one."""
    n = sum(s.length for s in batch)
    for s in batch:
        s.share = 1 / n


# ---------------------------------------------------------------- 01 REINFORCE, 03 GRPO, 04 RLOO, 05 REINFORCE++

class Reinforce(Method):
    """Williams 1992: score x direction. baseline 'none' (the plain score) or 'batch' (the score minus the batch's mean).
    The estimate holds for the policy that wrote the answers, so a batch is used once."""
    passes = 1
    baseline = 'batch'

    def prepare(self, batch):
        r = rewards(batch)
        for s, a in zip(batch, r - r.mean() if self.baseline == 'batch' else r):
            s.adv, s.share = a, 1 / len(batch)
        return batch

    def gain(self, s, logp):
        return s.adv * logp


class GRPO(Method):
    """DeepSeekMath, eq. 3. The method already trained with; here as the yardstick for the others."""

    def gain(self, s, logp):
        return clipped(ratio(s, logp), s.adv, self.lo, self.hi)


class RLOO(Reinforce):
    """Back to Basics, sec. 2.3: the baseline of an answer is the mean of the other answers to the same question. No clipping, no std."""

    def prepare(self, batch):
        for group in by_question(batch):
            for s, a in zip(group, leave_one_out(rewards(group))):
                s.adv, s.share = a, 1 / len(batch)
        return batch


class ReinforcePP(GRPO):
    """REINFORCE++ for one answer per question (eq. 4 and 5): the advantage is standardised over the whole batch, not inside a question.
    The distance to the reference model is part of the return: A_t = R - kl x (sum of ln pi_old/pi_ref from token t on).
    Every token of the batch counts the same, as in the authors' program (OpenRLHF); eq. 1 takes the mean of each answer first."""

    def returns(self, batch):
        out = []
        for s in batch:
            u = torch.full_like(s.old_logp, float(s.reward))
            if self.kl:
                u = u - self.kl * (s.old_logp - s.ref_logp).flip(0).cumsum(0).flip(0)
            out.append(u)
        return out

    def prepare(self, batch):
        u = self.returns(batch)
        for s, x in zip(batch, standardised(torch.cat(u), self.std_floor).split([len(x) for x in u])):
            s.adv = x
        token_mean(batch)
        return batch

    def loss(self, s, logp):
        return -self.gain(s, logp).sum() * s.share  # the KL term is already in the return


class ReinforcePPBaseline(ReinforcePP):
    """REINFORCE++ w/ Baseline (eq. 6 to 8): first minus the question's mean, then one std for the whole batch. KL as a loss: (ln pi/pi_ref)^2 / 2."""

    def returns(self, batch):
        for group in by_question(batch):
            r = rewards(group)
            for s, a in zip(group, r - r.mean()):
                s.adv = a
        return [torch.full_like(s.old_logp, float(s.adv)) for s in batch]

    def loss(self, s, logp):
        total = super().loss(s, logp)
        return total + self.kl * ((logp - s.ref_logp) ** 2 / 2).sum() * s.share if self.kl else total


# ---------------------------------------------------------------- 06 Dr.GRPO, 07 DAPO

class DrGRPO(GRPO):
    """Understanding R1-Zero-Like Training, sec. 3: GRPO without its two divisions. Not by the std of the question, and not by the answer's
    own length but by one constant, so that a token of a long wrong answer is held back as much as one of a short answer."""
    max_length = 1024

    def compare(self, r):
        return r - r.mean()

    def weigh(self, batch):
        for s in batch:
            s.share = 1 / (len(batch) * self.max_length)


class DAPO(GRPO):
    """DAPO, eq. 8: more room upwards (1.28), every token of the batch counts the same (eq. 12 averages question by question, the authors'
    program, verl, over the batch), questions without a difference are left out (eq. 11). Its other half, the penalty for answers close to the
    length limit (eq. 13), belongs to the reward: see data.overlong_penalty."""
    min_std = 1e-6  # a question whose answers all got the same score teaches nothing. With scores from a judge: about its noise

    def __init__(self, hi=1.28, **kw):
        super().__init__(hi=hi, **kw)

    def informative(self, batch):
        return [s for group in by_question(batch) if rewards(group).std(unbiased=False) > self.min_std for s in group]

    def prepare(self, batch):
        batch = self.informative(batch)
        return super().prepare(batch) if batch else batch

    def weigh(self, batch):
        token_mean(batch)


# ---------------------------------------------------------------- 08 CISPO, 09 GSPO, 10 SAPO, 11 LUSPO, 12 VESPO

class CISPO(GRPO):
    """MiniMax-M1, eq. 4 and 5: the clipped ratio is only a weight (no gradient through it), and ln pi carries the gradient. A token beyond the
    limit keeps learning with a limited weight, where PPO's clipping would drop it."""

    def weigh(self, batch):
        token_mean(batch)

    def gain(self, s, logp):
        return ratio(s, logp).clamp(max=self.hi).detach() * s.adv * logp


class GSPO(GRPO):
    """GSPO, eq. 7 and 10: one ratio and one decision for the whole answer. The limits are much narrower than for tokens, because an average over
    many tokens moves little; 0.9997 and 1.0004 are the paper's for a 30B model and have to be chosen anew for another."""
    sequence_level = gain_is_mean = True

    def __init__(self, lo=0.9997, hi=1.0004, **kw):
        super().__init__(lo=lo, hi=hi, **kw)

    def weigh(self, batch):
        groups = by_question(batch)
        for group in groups:
            for s in group:
                s.share = 1 / (len(groups) * len(group))

    def gain(self, s, logp):
        return clipped((logp - s.old_logp).mean().exp(), s.adv, self.lo, self.hi)


class SAPO(GRPO):
    """SAPO, eq. 5 and 6: a smooth gate instead of a hard limit. The further a token has moved, the less it counts; negative advantages fade faster."""
    tau_pos = 1.0
    tau_neg = 1.05

    def gain(self, s, logp):
        tau = torch.where(s.adv > 0, self.tau_pos, self.tau_neg)
        return 4 / tau * torch.sigmoid(tau * (ratio(s, logp) - 1)) * s.adv


class LUSPO(GSPO):
    """LUSPO, eq. 7: GSPO times the answer's length. The geometric mean gives every token the factor 1/T; this takes it back, for a KL term too.
    0.998 and 1.0025 are the paper's limits (sec. 5.1), to be chosen anew like GSPO's."""
    gain_is_mean = False

    def __init__(self, lo=0.998, hi=1.0025, **kw):
        super().__init__(lo=lo, hi=hi, **kw)

    def gain(self, s, logp):
        return s.length * super().gain(s, logp)


class VESPO(GSPO):
    """VESPO, sec. 3.3: the weight of an answer is W^c1 exp(c2 (1 - W)) of its complete ratio W, a smooth curve that is 1 for a fresh answer,
    highest (1.2) at W = c1 / c2 and near 0 far out on both sides. Made for answers written by an older version of the model."""
    gain_is_mean = False  # ln pi of the whole answer is a sum over its tokens
    c_pos = (2.0, 3.0)
    c_neg = (3.0, 2.0)

    def gain(self, s, logp):
        c1, c2 = self.c_pos if s.adv > 0 else self.c_neg
        log_w = (logp - s.old_logp).detach().double().sum().clamp(max=50)  # beyond e^50 the weight is 0 anyway
        weight = (c1 * log_w - c2 * torch.expm1(log_w)).exp().to(logp.dtype)
        return weight * s.adv * logp.sum()


ONLINE = dict(reinforce=Reinforce, grpo=GRPO, rloo=RLOO, reinforce_pp=ReinforcePP, reinforce_pp_baseline=ReinforcePPBaseline,
              dr_grpo=DrGRPO, dapo=DAPO, cispo=CISPO, gspo=GSPO, sapo=SAPO, luspo=LUSPO, vespo=VESPO)
