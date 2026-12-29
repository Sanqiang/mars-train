"""On-policy distillation together with scores: a teacher says at every token what it would write, a verifier or a judge says how good the whole answer is.
The interface is that of opd.py; every question gets several answers.

  the teacher is a stronger model              KDRL      the two are added up
                                               Uni-OPD   the scores correct the teacher where it prefers wrong answers
                                               SCOPE     right answers are repeated, wrong ones are distilled
  the teacher is the model itself, and reads   RLSD      ... a solution. It only says how the credit of a score is shared among the tokens
  something the student does not               RLCSD     ... a right and some wrong solutions. The same with their difference
                                               SRPO      ... a right answer. Only wrong answers are distilled, the others learn from their score
                                               SD-Zero   ... its own answer and whether it is right. It has been trained to correct itself

Most of them were made for answers that are right or wrong. `right` is the score from which on an answer counts as right; with None the better half of a
question is right, for a judge who gives points."""
import torch

from .distill import OPD, jsd, reverse_kl
from .explore import entropy
from .online import by_question, rewards, standardised
from .opd import TML, sum_of_answers, written


def better(r, right=None):
    """Which scores count as right: those from `right` on, or those above the median. The mean would not do: one summary that was cut off, with the score 0,
    pulls it down so far that nearly all others are above it. If more than half share the best score, these are right. If all are the same, none is."""
    if right is not None:
        return r >= right
    above = r > r.median() + 1e-6
    return above if above.any() else (r > r.max() - 1e-6) & (r.min() < r.max() - 1e-6)


class Judged(TML):
    """The common part."""
    judged, answers, right = True, 8, 1.0

    def marks(self, group):
        """Which answers to a question are right."""
        return better(rewards(group), self.right)

    def compared(self, batch):
        """(question's answers, their advantages as in GRPO, which are right) for every question."""
        return [(group, standardised(rewards(group), self.std_floor), self.marks(group)) for group in by_question(batch)]


class KDRL(Judged):
    """KDRL, 2506.02208: GRPO and TML in one sum. The reward of a token is the advantage of its answer plus beta x (ln q - ln p). beta falls in a straight
    line from 0.2 to 0.002, here in 200 steps, in the paper in 250 of 480: its setting for a model that has not been through GRPO before. For one that has it
    takes 0.005 to 0.001, next to which the teacher can hardly be noticed. MiMo-V2-Flash adds the same two up with the weight on the other side.
    only 'wrong': the teacher has a say in wrong answers alone, which kept the paper's answers shorter."""
    first, fall, least, only = 0.2, 1e-3, 2e-3, None
    beta = first

    def at(self, step, steps):
        self.beta = max(self.first - self.fall * step, self.least)

    def prepare(self, batch):
        groups = self.compared(batch)
        for group, adv, right in groups:
            for s, a, good in zip(group, adv, right):
                s.extra.update(advantage=a, beta=0.0 if self.only == 'wrong' and good else self.beta)
                s.share = 1 / (len(groups) * sum(x.length for x in group))
        return batch

    def credit(self, s, logp):
        return s.extra['advantage'] + s.extra['beta'] * super().credit(s, logp)


class UniOPD(Judged):
    """Uni-OPD, 2605.03677: a teacher often likes a wrong answer better than a right one. So the mean reward ln q - ln p of a question's right answers has
    to be at least 0.4 above that of the wrong ones. What is missing is added to every token of the right ones and taken from every token of the wrong
    ones, half each. Of the side with more answers the surplus is left out at random."""
    gap, balance = 0.4, True

    def look(self, s, logp):
        return dict(credit=super().credit(s, logp))

    def prepare(self, batch):
        stay = []
        for group in by_question(batch):
            right, mean = self.marks(group), torch.stack([s.extra['look']['credit'].mean() for s in group])
            both = right.any() and not right.all()
            shift = (self.gap - (mean[right].mean() - mean[~right].mean())).clamp_min(0) / 2 if both else 0.0
            for s, good in zip(group, right):
                s.adv = s.extra['look']['credit'] + (shift if good else -shift)
            sides = [[s for s, good in zip(group, right) if good == side] for side in (True, False)]
            most = min(map(len, sides)) if both and self.balance else len(group)
            stay += [side[i] for side in sides for i in torch.randperm(len(side))[:most].tolist()]
        for s in stay:
            s.share = 1 / (len(stay) * s.length)
        return stay


class SCOPE(Judged):
    """SCOPE, 2604.10688: right answers are learned as they are, the more unusual ones for the student with more weight; wrong ones are distilled as in TML,
    those that the teacher finds plausible with more weight. The weights of each side add up to 1 in every question. The sum over the tokens. (The
    authors' program has the sign of the first weight the other way round; the paper reports that this is worse.)
    Ours: no answer counts more than e^2 = 7 times the middle one of its side. Else a text that says the same thing over and over until it is cut off, which every
    model finds very likely, would take all the weight."""
    tau = 1.0

    def look(self, s, logp):
        own, theirs = (written(x, s.extra['tokens']) for x in (logp, s.extra['teacher']))
        return dict(own=own, theirs=theirs)

    def prepare(self, batch):
        groups = by_question(batch)
        for group in groups:
            mean = lambda name: torch.stack([s.extra['look'][name].mean() for s in group])
            right = self.marks(group)
            near = lambda x, side: x.clamp(max=x[side].median() + 2 * self.tau) if side.any() else x
            repeat, correct = ((near(x, side) / self.tau).masked_fill(~side, -torch.inf).softmax(0) for x, side in ((-mean('own'), right), (mean('theirs'), ~right)))
            for s, good, a, b in zip(group, right, repeat, correct):
                look = s.extra['look']
                s.adv = a.expand(s.length) if good else b * (look['theirs'] - look['own'])
                s.share = 1 / len(groups)
        return batch


class RLSD(Judged):
    """RLSD, 2604.03128: GRPO, in which the tokens of an answer do not share its advantage A equally. A copy of the model that knows the solution finds some
    tokens likelier than the student (q / p). In a right answer these get more of the praise, in a wrong one less of the blame. The weight
    (q / p)^sign(A) stays between 0.8 and 1.2, and counts for a half at first and for nothing after a quarter of the training. With these numbers of the
    paper it is GRPO but for a tenth. The copy is renewed every 10 steps. The formula is that of algorithm 1: eq. 16 as printed has no gradient."""
    teacher, reads, follow, every = 'self', 'solution', 1.0, 10
    first, until, clip = 0.5, 0.25, 0.2
    trust = first

    def at(self, step, steps):
        self.trust = self.first * max(0.0, 1 - step / (self.until * steps))

    def look(self, s, logp):
        return dict(credit=super().credit(s, logp))

    def prepare(self, batch):
        groups = self.compared(batch)
        for group, adv, _ in groups:
            for s, a in zip(group, adv):
                weight = (a.sign() * s.extra['look']['credit']).exp().clamp(1 - self.clip, 1 + self.clip)
                s.adv = a * (1 - self.trust + self.trust * weight)
                s.share = 1 / (len(groups) * len(group) * s.length)
        return batch


class RLCSD(Judged):
    """RLCSD, 2606.11709: like RLSD, but the frozen model reads the solution, and then up to 4 wrong answers in its place. What any solution in the prompt
    does to the style is the same in both and falls out of the difference e = ln q(right) - ln mean q(wrong). 0.5 tanh(e / 1.3) is added to the
    advantage, whose sign stays. Tokens that this hardly changes, and the others with weight 0.5, are averaged separately. Questions whose answers are all
    right or all wrong are left out. A trainer supplies as extra['wrong'] the logarithm of the mean of the tables with a wrong answer."""
    teacher, reads, needs, hints = 'self', 'solution', ('teacher', 'wrong'), 4
    strength, scale, least, weight = 0.5, 1.3, 0.02, 0.5

    def look(self, s, logp):
        return dict(contrast=written(s.extra['teacher'], s.extra['tokens']) - written(s.extra['wrong'], s.extra['tokens']))

    def prepare(self, batch):
        groups = [(group, adv) for group, adv, right in self.compared(batch) if right.any() and not right.all()]
        for group, adv in groups:
            for s, a in zip(group, adv):
                more = self.strength * torch.tanh(s.extra['look']['contrast'] / self.scale)
                changed = more.abs() > self.least
                new = (a + more).clamp_min(0) if a >= 0 else (a + more).clamp_max(0)
                n = int(changed.sum())
                s.adv = torch.where(changed, self.weight * new / max(1, n), a / max(1, s.length - n))
                s.share = 1 / (len(groups) * len(group))
        return [s for group, _ in groups for s in group]


class SRPO(Judged):
    """SRPO, 2604.02288: a right answer learns from its score as in GRPO. A wrong one is distilled from a slow copy of the model that reads a right answer to
    the same question, if there is one: the Jensen-Shannon divergence, and the surer the teacher is at a position (exp of minus its entropy, with
    mean 1), the more it counts. All tokens of the batch in one average. A trainer sets extra['shown'] to False where the teacher had nothing to
    read. SDPO distils right answers too."""
    teacher, reads, follow, doubt = 'self', 'feedback', 0.05, 1.0

    def look(self, s, logp):
        return dict(sure=(-self.doubt * entropy(s.extra['teacher'])).exp())

    def prepare(self, batch):
        for group, adv, right in self.compared(batch):
            for s, a, good in zip(group, adv, right):
                s.extra['distilled'] = bool(s.extra['shown'] and not good)
                s.adv = a
        learning = [s for s in batch if s.extra['distilled']]
        mean = torch.cat([s.extra['look']['sure'] for s in learning]).mean() if learning else 1.0
        for s in batch:
            s.extra['look']['sure'] = s.extra['look']['sure'] / mean
            s.share = 1 / sum(x.length for x in batch)
        return batch

    def gain(self, s, logp):
        if s.extra['distilled']:
            return -s.extra['look']['sure'] * jsd(logp, s.extra['teacher'].detach())
        return s.adv * written(logp, s.extra['tokens'])


class SDZero(OPD):
    """SD-Zero, 2604.12002: a verdict of one bit becomes a comment on every token. First the model is trained by ordinary supervised learning to write a
    better answer after its own one and the words 'right' or 'wrong' (examples in which the second answer is right: see revisions()). That model stands
    still from then on. It reads the student's whole answer and the verdict, then the same answer again as if it wrote it, and the student moves
    towards it. The reverse KL (the authors' program: the mean of both directions), the sum over an answer."""
    teacher, reads, judged, divergence = 'reviser', 'attempt', True, staticmethod(reverse_kl)

    def weigh(self, batch):
        sum_of_answers(batch)


def revisions(attempts, verdicts, second, right, prompt, after):
    """SD-Zero, eq. 1 to 3: the examples of its first phase, (prompt, text to learn), two for every attempt (question, answer) whose second try is right:
    the second answer to the prompt that shows the first one and its verdict; and to the question alone the whole way there. prompt(question, answer,
    verdict) builds the first prompt, after(answer, verdict) all that stands before the second answer: the first one and the words between them.
    right(question, answer) checks."""
    out = []
    for (q, a), verdict, b in zip(attempts, verdicts, second):
        if right(q, b):
            out += [(prompt(q, a, verdict), b), (q, after(a, verdict) + b)]
    return out


OPD_SCORED = dict(kdrl=KDRL, uniopd=UniOPD, scope=SCOPE, rlsd=RLSD, rlcsd=RLCSD, srpo=SRPO, sdzero=SDZero)
