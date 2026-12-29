"""On-policy distillation from a teacher that shows no probabilities, or that has other words.

  GAD    the teacher only gives texts. A discriminator learns to tell them from the student's, and the student learns to please it
  GOLD   the teacher shows its tables, but cuts a text into other tokens than the student does. The words both know are compared by name
  ALM    the same, but only how likely each finds the pieces of the text as they stand there"""
import torch
import torch.nn.functional as F

from .distill import OPD
from .online import GRPO, token_mean
from .opd import mean_of_answers, written


# ---------------------------------------------------------------- GAD

def discriminator_loss(theirs, own):
    """GAD, 2511.10643: the teacher's answer to a question shall score higher than each of the student's. theirs: one number, own: one per answer of the
    student. The mean over the pairs of -ln sigmoid(theirs - own)."""
    return F.softplus(own - theirs).mean()


class GAD(GRPO):
    """GAD, 2511.10643: GRPO with the discriminator's number as the score of an answer, taken before it learns from this batch. It learns in every step from
    the student's newest answers, else the student finds texts that please it and are bad. For the best possible discriminator the score is
    ln q - ln p of the whole answer and something that is the same for all answers to a question: so this is the reverse KL of MiniLLM, learned from
    texts alone. The discriminator starts as a copy of the student with a new last layer that gives one number, read at the end of an answer. Before all this
    both warm up: the student on the teacher's texts, the discriminator on the student's answers.
    std_floor: the paper divides the scores of a question by their std like GRPO. When the student writes well they hardly differ, and the division makes
    full-size advantages out of the discriminator's noise. A number of the discriminator has a meaning of its own (1 more: 73% sure), so differences
    below this are left small. In the toy world the training broke down without it and with 1. With 5 and the small learning rate it ended about where the
    warm-up had left it. So in all our tests it was the imitation that helped, and the discriminator brought nothing."""
    passes, answers, teacher, writer, reads, judged = 1, 8, 'strong', 'student', None, False  # the trainer brings the discriminator

    def __init__(self, kl=0.001, std_floor=5.0, **settings):
        super().__init__(kl=kl, std_floor=std_floor, **settings)

    def weigh(self, batch):
        token_mean(batch)


# ---------------------------------------------------------------- GOLD

def align(mine, theirs):
    """Where two ways to cut the same text meet. mine, theirs: per token the place in the text at which it ends. Returns the pieces between two such places,
    as (my tokens, their tokens). What is left at the end, if both sides have some, is a piece as well."""
    pieces, a, b, i, j = [], [], [], 0, 0
    while i < len(mine) and j < len(theirs):
        x, y = mine[i], theirs[j]
        if x <= y:
            a.append(i)
            i += 1
        if y <= x:
            b.append(j)
            j += 1
        if x == y:
            pieces.append((a, b))
            a, b = [], []
    a += range(i, len(mine))
    b += range(j, len(theirs))
    return pieces + [(a, b)] * bool(a and b)


def merge(table, tokens, pieces):
    """One row per piece, [pieces, V]: how likely each word is as the last token of this piece, together with the tokens before it as they stand there. By the
    chain rule a sum of logarithms. table: [T, V], tokens: [T], pieces: lists of positions."""
    own = written(table, tokens)
    before = torch.stack([own[p[:-1]].sum() for p in pieces])
    return table[[p[-1] for p in pieces]] + before[:, None]


def by_size(p, q):
    """ULD, 2402.12030: the sum of the differences of two rows of probabilities when each is put in order of size, the shorter one filled up with zeros. It
    sees how sure somebody is, and not of what."""
    p, q = (x.sort(-1, descending=True).values for x in (p, q))
    n = max(p.size(-1), q.size(-1))
    return (F.pad(p, (0, n - p.size(-1))) - F.pad(q, (0, n - q.size(-1)))).abs().sum(-1)


def likelihoods(table, tokens, pieces):
    """ALM: the logarithm of the probability of every piece of the text as it stands there, [pieces]."""
    own = written(table, tokens)
    return torch.stack([own[p].sum() for p in pieces])


def binary(mine, theirs, tau=5.0):
    """ALM: the forward KL between 'this piece' and 'something else' under both models, from the logarithms of the piece's probability, which are first
    divided by tau: so that differences between very unlikely pieces count too."""
    p, q = (x / tau for x in (mine, theirs))
    rest = lambda x: torch.log1p(-x.exp().clamp(max=1 - 1e-7))
    return q.exp() * (q - p) + rest(q).exp() * (rest(q) - rest(p))


class ALM(OPD):
    """ALM, 2503.20083: the teacher has another tokenizer. The text is cut into the pieces that both see as whole tokens, see align(). For every piece the two
    probabilities that just this text comes next are compared, 'this piece' against 'something else', see binary(). It needs one number per
    piece and no common vocabulary. A trainer supplies extra['pieces'], the student's side of align(), and extra['likely'], the teacher's likelihoods(). The
    paper trains on given texts and with tau 100; 1 and 5 were as good. Not here: its correction for the end of words, which needs spaces between them."""
    tau = 5.0

    def weigh(self, batch):
        for s in batch:
            s.share = 1 / (len(batch) * max(1, len(s.extra['pieces'])))

    def gain(self, s, logp):
        """One number per piece, not per token."""
        if not s.extra['pieces']:
            return logp.sum(-1) * 0
        return -binary(likelihoods(logp, s.extra['tokens'], s.extra['pieces']), s.extra['likely'].detach(), self.tau)


class GOLD(ALM):
    """GOLD (Hugging Face, in TRL), built on ULD, 2402.12030: as ALM, but at pieces that are one token for both the whole tables are compared: words that both
    vocabularies have by name (the Jensen-Shannon divergence), all others only by size, see by_size(). The two parts weigh as the shared words' share
    of the teacher's vocabulary and the rest. A trainer supplies as extra['teacher'] the teacher's merged rows, see merge().
    split: what happens at the other pieces. 'text': ALM. 'merge', as in TRL: the last tokens are compared by name there too, although '1' + '2' and '12' are
    the same text and have different names. In the toy world, where half of the pieces are like that, this ruins the model."""

    shared = None  # (numbers of the words in the student's vocabulary, the same words in the teacher's), set by the trainer
    beta, split = 0.5, 'text'  # beta: of the divergence, as in distill.jsd

    def gain(self, s, logp):
        if not s.extra['pieces']:
            return logp.sum(-1) * 0
        mine, theirs = merge(logp, s.extra['tokens'], s.extra['pieces']).exp(), s.extra['teacher'].detach().exp()
        a, b = self.shared
        p, q = mine[:, a].clamp_min(1e-30), theirs[:, b].clamp_min(1e-30)
        middle = (1 - self.beta) * p + self.beta * q
        named = (self.beta * q * (q / middle).log() + (1 - self.beta) * p * (p / middle).log()).sum(-1)
        others = by_size(*(x.index_fill(-1, known, 0.0) for x, known in ((mine, a), (theirs, b))))
        weight = len(b) / theirs.size(-1)
        gain = -(weight * named + (1 - weight) * others)
        return gain if self.split == 'merge' else torch.where(s.extra['single'], gain, super().gain(s, logp))


OPD_WORDS = dict(gad=GAD, gold=GOLD, alm=ALM)
