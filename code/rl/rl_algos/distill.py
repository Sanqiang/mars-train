"""Distillation: a teacher reads what the student has written and says at every position how likely it finds each possible next token. The student
moves towards that. So every token gets a signal of its own, where a score gives one number to the whole answer.

Who the teacher is and what it reads makes the method:
  OPD    a stronger model, which reads the same as the student
  SDPO   the model itself, which also reads an answer to the same question that turned out right
  SDFT   the model itself, which also reads a demonstration

The interface is that of online.py with two differences. `logp` is the student's whole distribution at every position, [T, V] instead of [T]. And
the trainer puts the teacher's distribution at the same positions into extra['teacher'], computed without a gradient. Scores are not used.
Two dozen variants of the first method are in opd.py. The attributes of Distillation tell a trainer what each of them needs."""
import math

import torch

from .online import Method, token_mean


# ---------------------------------------------------------------- how far two distributions are apart: one number per position

def kl(p, q):
    """KL(p || q) from log-probabilities [T, V], both finite. Never negative, and 0 only where the two agree."""
    return (p.exp() * (p - q)).sum(-1)


def forward_kl(student, teacher):
    """KL(teacher || student): large where the student hardly gives a chance to what the teacher expects."""
    return kl(teacher, student)


def reverse_kl(student, teacher):
    """KL(student || teacher): large where the student does what the teacher would not do. It may leave out what the teacher could also do."""
    return kl(student, teacher)


def jsd(student, teacher, beta=0.5):
    """GKD, eq. 1, the generalised Jensen-Shannon divergence: each against the mixture beta teacher + (1 - beta) student. It has an upper limit (ln 2
    for beta 0.5), so no single token can dominate. Near beta 0 it is beta x the forward KL, near 1 it is (1 - beta) x the reverse KL."""
    mixture = torch.logaddexp(teacher + math.log(beta), student + math.log(1 - beta))
    return beta * kl(teacher, mixture) + (1 - beta) * kl(student, mixture)


def shorten(logp, tokens):
    """SDPO, sec. A.3, for a large vocabulary: [T, V] becomes [T, K + 1]. The given tokens stay (the K likeliest of the student, for both sides the
    same), and all others are added up to one more entry. The result is a distribution again, so every divergence above can be taken of it."""
    kept = logp.gather(-1, tokens)
    rest = logp.scatter(-1, tokens, -math.inf).logsumexp(-1, keepdim=True)  # 1 - sum(kept) is rounded to 0 where the student is certain
    return torch.cat([kept, rest], -1)


# ---------------------------------------------------------------- 13 OPD, 24 SDPO and SDFT

class Distillation(Method):
    """The common part: minus the divergence takes the place of the gain, and nobody is compared with anybody."""
    passes = 1  # as in all three papers every answer is used once: the student learns from what it writes now
    needs = ('teacher',)  # the tables a trainer puts into extra, [T, V] each
    divergence = staticmethod(forward_kl)
    # What the trainer has to arrange. A method that wants something else says so
    teacher = 'strong'  # a stronger model. Or 'self': the model itself, which reads something the student does not
    reads = None  # what the teacher reads in addition
    follow, every = 0.0, 1  # 'self': after every so many updates its weights go this share of the way towards the student's. 0: it stays as it began
    writer = 'student'  # who writes the answers. top_p and limit: without its unlikeliest tokens, and at most so many
    top_p, limit = 1.0, None
    judged, answers = False, 1  # whether it needs scores, and how many answers to every question
    look = None  # look(s, logp) -> {name: one number per token}: shown every answer before prepare, which finds the numbers in extra['look']

    def at(self, step, steps):
        """Called before batch number `step` of `steps`, from 0 on: for what changes in the course of a training."""

    def prepare(self, batch):
        self.weigh(batch)
        return batch

    def gain(self, s, logp):
        return -self.divergence(logp, s.extra['teacher'].detach())


class OPD(Distillation):
    """GKD, eq. 2 and algorithm 1: the mean over the positions of an answer, then over the answers. Who writes is up to the trainer. With the chance
    lambda the student writes a whole batch, else it comes from a fixed set (reference answers or the teacher's own). Lambda 1 is on-policy
    distillation, 0 the usual supervised one. No gradient goes through the writing."""

    def weigh(self, batch):
        for s in batch:
            s.share = 1 / (len(batch) * s.length)


class SDPO(Distillation):
    """SDPO, eq. 1 and algorithm 1: every token of the batch counts the same (fig. 14). The teacher has the feedback in its prompt, see feedback(),
    then reads the answer the student wrote without it; its weights follow the student's, see follow(). Eq. 1 is the reverse KL, used with
    written feedback. Where scores are the only feedback, the paper takes the JSD (table 12)."""
    divergence = staticmethod(reverse_kl)
    teacher, reads, follow, judged, answers = 'self', 'feedback', 0.01, True, 8

    def weigh(self, batch):
        token_mean(batch)


class SDFT(Distillation):
    """SDFT, eq. 2 and algorithm 1: the sum over the positions of an answer, the mean over the answers, one answer per question. Eq. 1 is the reverse
    KL, but the paper found the forward KL to work best (sec. 3) and uses it. The teacher reads question and demonstration, then the student's
    answer; its weights follow the student's. `keep` can mask the first tokens, against phrases like 'Following the example' (sec. 5).
    In the toy world only the reverse KL learns; the forward KL ruins the model. After a mistake of the student the teacher's advice is poor, and
    the forward KL follows it at any price. The teacher then follows the student and forgets how to read the demonstration. So look first at
    what the teacher says after mistakes, not only at how well it writes by itself."""
    teacher, reads, follow = 'self', 'solution', 0.02

    def weigh(self, batch):
        for s in batch:
            s.share = 1 / len(batch)


def feedback(scores, right=1.0):
    """SDPO, table 2: which answer to the question the teacher reads as the correct solution, for every answer of the group. A right one reads itself,
    a wrong one the first that is right. None if there is none: without other feedback the teacher then knows no more than the student."""
    first = next((i for i, score in enumerate(scores) if score >= right), None)
    return [i if score >= right else first for i, score in enumerate(scores)]


@torch.no_grad()
def follow(teacher, student, rate):
    """After every update: teacher <- (1 - rate) teacher + rate student, for two lists of weights (SDPO, sec. A.2; SDFT, algorithm 1, line 19). The
    papers use 0.01 to 0.05. A frozen teacher stops getting better, and the student itself as teacher made both papers' training unstable."""
    for t, s in zip(teacher, student):
        t.lerp_(s, rate)


DISTILL = dict(opd=OPD, sdpo=SDPO, sdft=SDFT)
