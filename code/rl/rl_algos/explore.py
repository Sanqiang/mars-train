"""Methods that choose tokens: which ones may still pull the model along, so that it does not become sure of itself too early.

Both papers run on the same basis: standardised advantages, the mean over all tokens of the batch, questions without a difference left out. That is
DAPO here (2505.22617 with the usual limit 1.2, 2506.01939 with DAPO's 1.28). The choice is made once per batch from the probabilities at writing
time, so it does not depend on how a trainer cuts the batch into pieces; the papers choose anew in every mini-batch."""
import torch

from rl_algos.online import DAPO, ratio


def entropy(logp):
    """How spread out each position is, H = - sum of p ln p over all words (2506.01939, eq. 1). logp: [positions, words], log-probabilities.
    It belongs to the whole row: the surprise -ln p of the one word that was drawn can be large where the entropy is small."""
    return torch.special.entr(logp.exp()).sum(-1)


def covariance(batch):
    """2505.22617, eq. 10, for all tokens of the batch in a row: (ln pi - its mean) x (A - its mean). The larger, the more the update of this token
    lowers the entropy (theorem 2): a likely token that is rewarded, or an unlikely one that is punished. Needs adv, so after prepare."""
    logp = torch.cat([s.old_logp for s in batch])
    adv = torch.cat([s.adv.expand(s.length) for s in batch])
    return (logp - logp.mean()) * (adv - adv.mean())


def per_answer(values, batch):
    return zip(batch, values.split([s.length for s in batch]))


class ClipCov(DAPO):
    """Clip-Cov, eq. 11 and 12: among the tokens whose covariance lies between low and high, a random `part` x N (N tokens in the batch) get no
    gradient. They still count in the average, as in the paper's listing. The number is rounded down: with the paper's part a batch of less than
    5000 tokens loses none. ln pi is at most 0, so the covariance of a rewarded token is at most A times the batch's mean surprise, as a rule below 1:
    what is left out are punishments of unlikely tokens. low and high belong to standardised advantages and have to be chosen anew for others."""
    part, low, high = 2e-4, 1.0, 5.0

    def __init__(self, hi=1.2, **kw):
        super().__init__(hi=hi, **kw)

    def prepare(self, batch):
        batch = super().prepare(batch)
        if batch:
            cov = covariance(batch)
            candidates = ((cov > self.low) & (cov < self.high)).nonzero()[:, 0]
            drawn = torch.randperm(len(candidates), device=cov.device)[:int(self.part * len(cov))]
            keep = torch.ones_like(cov)
            keep[candidates[drawn]] = 0
            for s, k in per_answer(keep, batch):
                s.keep = k
        return batch


class KLCov(DAPO):
    """KL-Cov, eq. 13 and 14: the `part` x N tokens with the highest covariance are held back by beta x |ln pi/pi_old|, all others learn freely,
    without clipping. The absolute value is from the paper's listing; eq. 14 has the KL divergence, estimated here from the one token that was written.
    The pull starts once a token has moved, so with a single update per batch it does nothing; after that a token whose advantage is smaller than
    beta stays where it was. part: 2e-3 for the paper's 7B model, 2e-4 for its 32B model, rounded down like above."""
    part, beta = 2e-3, 1.0

    def prepare(self, batch):
        batch = super().prepare(batch)
        if batch:
            cov = covariance(batch)
            held = torch.zeros_like(cov)
            held[cov.topk(int(self.part * len(cov))).indices] = 1
            for s, h in per_answer(held, batch):
                s.extra['held'] = h
        return batch

    def gain(self, s, logp):
        return ratio(s, logp) * s.adv - self.beta * s.extra['held'] * (logp - s.old_logp).abs()


class HighEntropy(DAPO):
    """Beyond the 80/20 Rule, eq. 6: DAPO in which only the `part` of the batch's positions with the highest entropy is trained on. The sum is divided
    by the number of these positions, not by all: each weighs 1/part times what it weighs in DAPO. The limit holds for the whole batch, so one
    answer can have many of them and another none. part has to fit the text: 0.2 is for one in which few positions are uncertain. In the toy world
    45% are, and a third of the places at which answers go wrong gets no gradient."""
    needs = ('entropy',)
    part = 0.2

    def prepare(self, batch):
        batch = super().prepare(batch)
        if batch:
            h = torch.cat([s.entropy for s in batch])
            chosen = h >= h.topk(max(1, int(self.part * len(h)))).values[-1]
            for s, k in per_answer(chosen.to(h.dtype), batch):
                s.keep, s.extra['weight'] = k, len(h) / int(chosen.sum())
        return batch

    def gain(self, s, logp):
        """The larger weight belongs here and not into share: a KL term is about all positions and must not grow with it."""
        return super().gain(s, logp) * s.extra['weight']


EXPLORE = dict(clip_cov=ClipCov, kl_cov=KLCov, high_entropy=HighEntropy)
