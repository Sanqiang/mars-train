"""Variants of on-policy distillation, one class each. In all of them a teacher comments every position of an answer and the student moves towards what
it says, as in OPD (distill.py). Each changes one part of that:

  how the two tables are compared       DistiLLM, DistiLLM-2, f-DISTILL, AKL, LSM, Veto, EOPD
  one number per written token instead  TML (the form most toolkits have), MiniLLM, G-OPD, vOPD, AOPD, REOPOLD, TrOPD
  which tokens count                    TIP, TA-OPD, FiRe-OPD, IW-OPD
  who writes the answer                 SKD, Prefix OPD, Lightning OPD; also DistiLLM (old answers again) and TrOPD (the teacher begins)
  who teaches, and what it reads        OPSD, OPCD, CRISP, Purified OPSD, MOPD
Those that also look at scores are in opd_scores.py, those whose teacher has other words or shows no table in opd_words.py.

What a trainer does more than for OPD:
  extra['tokens']   the written tokens [T], and every table that `needs` names, [T, V] each:
                    'teacher'; 'base', the student as it was at the start; 'probe', see Purified
  extra['foreign']  True for an answer that the teacher has written; extra['theirs'], [T], True for the tokens it has written in an answer of both
  at, look          called as distill.Distillation says; `writer` says who writes, and with 'both' and 'together' the teacher takes part
The papers often write their loss with the ratio pi / pi_old and PPO's clipping around it. Here every answer is used for one update, so the ratio is
1 and nothing is ever clipped: it is left out. Where a paper estimates a KL from the written token only because moving whole tables between machines
is expensive, the whole table is used, which has the same expectation and no noise; where the method is about that one number, the number stays."""
import math

import torch

from .distill import OPD, Distillation, forward_kl, jsd, kl, reverse_kl
from .explore import entropy, per_answer


# ---------------------------------------------------------------- averages, for answers of which only some tokens are kept

def kept(s):
    return s.length if s.keep is None else int(s.keep.sum())


def mean_of_answers(batch):
    """The mean over the kept tokens of an answer, then over the answers: a long one counts as much as a short one."""
    for s in batch:
        s.share = 1 / (len(batch) * max(1, kept(s)))


def mean_of_tokens(batch):
    """Every kept token of the batch counts the same."""
    n = max(1, sum(map(kept, batch)))
    for s in batch:
        s.share = 1 / n


def sum_of_answers(batch):
    """The sum over the tokens of an answer, the mean over the answers."""
    for s in batch:
        s.share = 1 / len(batch)


# ---------------------------------------------------------------- more ways to compare two tables, [T, V] each: one number per position

def written(table, tokens):
    """The log-probability of the token that stands at each position."""
    return table.gather(-1, tokens[:, None])[:, 0]


def best(table, k):
    """The k likeliest tokens of every position."""
    return table.topk(min(k, table.size(-1)), -1).indices


def skew_forward(student, teacher, alpha=0.1):
    """DistiLLM: KL(teacher || alpha teacher + (1 - alpha) student). The little of the first in the second keeps the ratio below 1 / alpha: where the
    student gives nearly no chance to what the teacher expects, the forward KL and its gradient grow without limit, and this does not."""
    return kl(teacher, torch.logaddexp(teacher + math.log(alpha), student + math.log(1 - alpha)))


def skew_reverse(student, teacher, alpha=0.1):
    """DistiLLM: KL(student || alpha student + (1 - alpha) teacher)."""
    return skew_forward(teacher, student, alpha)


def tvd(student, teacher):
    """f-DISTILL: half the sum of |student - teacher|, the share of probability that would have to be moved. No logarithm, at most 1."""
    return (student.exp() - teacher.exp()).abs().sum(-1) / 2


def adaptive(student, teacher, head=0.5):
    """AKL, sec. 4.2: forward and reverse KL, weighted at every position by where the two still differ. The head are the teacher's likeliest tokens with
    together `head` of the probability. The more of the difference lies in it, the more counts the forward KL, else the reverse one."""
    chance, order = teacher.exp().sort(-1, descending=True)
    gap = (chance - student.detach().exp().gather(-1, order)).abs()
    before = torch.cat((torch.zeros_like(chance[..., :1]), chance.cumsum(-1)[..., :-1]), -1)
    near = (gap * (before < head)).sum(-1)
    share = torch.where(gap.sum(-1) > 0, near / gap.sum(-1).clamp_min(1e-30), 0.5)
    return share * forward_kl(student, teacher) + (1 - share) * reverse_kl(student, teacher)


def reverse_top(student, teacher, k=32):
    """LSM: the reverse KL among the teacher's k likeliest tokens, both tables made whole again on them. Without that the student is paid for moving
    its probability to other tokens. What it gives to other tokens costs nothing here."""
    some = best(teacher, k)
    return kl(*(x.gather(-1, some).log_softmax(-1) for x in (student, teacher)))


def forward_top(student, teacher, k, whole=False):
    """The forward KL over the teacher's k likeliest tokens. whole: its probabilities are made to add up to 1 on them; the student's never are."""
    some = best(teacher, k)
    wise = teacher.gather(-1, some)
    if whole:
        wise = wise.log_softmax(-1)
    return (wise.exp() * (wise - student.gather(-1, some))).sum(-1)


def forward_clipped(student, teacher, limit=0.05):
    """OPSD, sec. 3.2: the forward KL in which no single token of the vocabulary adds more than `limit`, against a few words of style of which a teacher
    that has read the solution is very sure. Careful: a clipped word loses its pull, and what is left makes the student's own words likelier. With 0.05 that
    begins as soon as the teacher gives a word 0.90 and the student 0.85, and where the two want different words the student moves away."""
    return (teacher.exp() * (teacher - student)).clamp(max=limit).sum(-1)


COMPARE = dict(forward_kl=forward_kl, reverse_kl=reverse_kl, jsd=jsd, skew_forward=skew_forward, skew_reverse=skew_reverse, tvd=tvd, adaptive=adaptive,
               reverse_top=reverse_top, forward_clipped=forward_clipped)


class DistiLLM(OPD):
    """DistiLLM, 2402.03898: the skewed reverse KL, and answers that are used again. The paper's algorithm 1: a new batch is written with the chance
    1 - step / steps and goes into a buffer, else one is drawn from there. The paper begins with given answers alone and mixes in a growing share of the
    student's; here they are the student's from the start. Old answers save the writing; sec. 3.2 finds that this divergence bears them."""
    divergence = staticmethod(skew_reverse)
    writer, buffer = 'buffer', 1000  # answers
    fresh = 1.0  # the chance that a batch is written and not drawn

    def at(self, step, steps):
        self.fresh = 1 - step / steps

    def weigh(self, batch):
        mean_of_tokens(batch)


class DistiLLM2(OPD):
    """DistiLLM-2, 2503.07067, eq. 2: two answers to every question. The teacher's own is learned with the skewed forward KL, the student's with the skewed
    reverse KL, and the weight moves from the first to the second: from 1/2 to 3/4 in the first half of the training. That is the formula in the authors'
    program, which has it switched off; the one printed in the paper gives up the first kind within the first epoch. Not here: another alpha for every
    answer (sec. 3.3), also switched off there."""
    writer, share_own, alpha = 'both', 0.5, 0.1

    def at(self, step, steps):
        self.share_own = 0.5 + 0.25 * min(1.0, 2 * step / steps)

    def gain(self, s, logp):
        teacher = s.extra['teacher'].detach()
        if s.extra.get('foreign'):
            return -(1 - self.share_own) * skew_forward(logp, teacher, self.alpha)
        return -self.share_own * skew_reverse(logp, teacher, self.alpha)


class FDistill(OPD):
    """f-DISTILL, 2307.15190, eq. 10: the total variation distance, half on the teacher's own answers and half on the student's. kind 'js' (eq. 8): the
    Jensen-Shannon divergence, of which each half stands on the answers of the one whose table comes first."""
    writer, kind = 'both', 'tvd'

    def weigh(self, batch):
        for some in ([s for s in batch if s.extra.get('foreign')], [s for s in batch if not s.extra.get('foreign')]):
            mean_of_tokens(some)
            for s in some:
                s.share /= 2

    def gain(self, s, logp):
        teacher = s.extra['teacher'].detach()
        if self.kind == 'tvd':
            return -tvd(logp, teacher)
        middle = torch.logaddexp(logp, teacher) - math.log(2)
        return -kl(teacher if s.extra.get('foreign') else logp, middle)


class AKL(OPD):
    """AKL, 2404.02657: at every position forward and reverse KL, weighted by where the two tables still differ. See adaptive(). The paper trains on given
    answers; here the student writes them."""
    divergence = staticmethod(adaptive)

    def weigh(self, batch):
        mean_of_tokens(batch)


class LSM(OPD):
    """Revisiting OPD, 2603.25562: the reverse KL among the teacher's 32 likeliest tokens, on answers written without the student's unlikeliest tokens
    (top-p 0.9). The paper needs both: its loss says nothing about tokens the teacher would never write."""
    top, top_p = 32, 0.9

    def weigh(self, batch):
        mean_of_tokens(batch)

    def gain(self, s, logp):
        return -reverse_top(logp, s.extra['teacher'].detach(), self.top)


class Veto(OPD):
    """Veto, 2601.07155: the forward KL to a target between the two, teacher x student^beta made whole again. So a token that the student finds impossible
    hardly pulls at first. beta falls in a straight line to 0, where the target is the teacher. The paper starts at 0.3 for summaries, 0.8 for maths and
    1 for programs."""
    first = beta = 0.3

    def at(self, step, steps):
        self.beta = self.first * (1 - step / steps)

    def gain(self, s, logp):
        return -kl((s.extra['teacher'] + self.beta * logp).detach().log_softmax(-1), logp)


# ---------------------------------------------------------------- one number per written token

class TML(Distillation):
    """OPD as in the Thinking Machines blog (2025), and in tinker, slime, SkyRL and rLLM: how much likelier the teacher finds the written token than the
    student, ln q - ln p, is the token's reward in a policy gradient. On average over what the student may write this is the gradient of the reverse
    KL, but every token is only judged by itself. The teacher has to say one number per token, not a table."""

    def weigh(self, batch):
        mean_of_tokens(batch)

    def credit(self, s, logp):
        """The reward of every written token, a constant. logp: the student's table without a gradient."""
        return written(s.extra['teacher'], s.extra['tokens']) - written(logp, s.extra['tokens'])

    def gain(self, s, logp):
        return (self.credit(s, logp.detach()) if s.adv is None else s.adv) * written(logp, s.extra['tokens'])


class MiniLLM(TML):
    """MiniLLM, 2306.08543: the reverse KL of whole answers. A token is also responsible for what comes after it: next to the exact KL at its position
    it gets the mean of ln q - ln p over all later tokens (eq. 3 and 7). The answers are written by a mixture of 0.2 teacher and 0.8 student (eq. 4), so
    that the student does not find odd texts the teacher happens to like; the weight p / mixture makes up for that. Not here: the ordinary language
    model loss on other texts."""
    writer, share, clip = 'together', 0.2, 0.2

    def mix(self, student, teacher, place=None):
        """The table from which the next token is drawn."""
        return torch.logaddexp(teacher + math.log(self.share), student + math.log(1 - self.share)) if self.share else student

    def look(self, s, logp):
        own = written(logp, s.extra['tokens'])
        return dict(credit=self.credit(s, logp), mixed=written(self.mix(logp, s.extra['teacher']), s.extra['tokens']), own=own)

    def prepare(self, batch):
        for s in batch:
            r = s.extra['look']['credit']
            after = r.flip(0).cumsum(0).flip(0) - r
            s.adv = after / torch.arange(len(r) - 1, -1, -1, device=r.device).clamp_min(1)
        self.weigh(batch)
        return batch

    def gain(self, s, logp):
        look = s.extra['look']
        ratio = (written(logp, s.extra['tokens']) - look['mixed']).exp()
        here = -(look['own'] - look['mixed']).exp() * reverse_kl(logp, s.extra['teacher'].detach())
        return here + s.adv * ratio.clamp(max=1 + self.clip)


class GOPD(TML):
    """G-OPD / ExOPD, 2602.12125: not to the teacher but beyond it. The target is base x (teacher / base)^scale, made whole again: what training has
    changed in the teacher, times 1.25. The base is the student at the start, or better the model the teacher was made from. With scale 1 this is OPD. The
    paper finds 1.5 unstable. one_token: the paper's estimate from the written token."""
    needs, scale, one_token = ('teacher', 'base'), 1.25, False

    def target(self, s):
        return (self.scale * s.extra['teacher'] + (1 - self.scale) * s.extra['base']).detach()

    def credit(self, s, logp):
        return written(self.target(s) - logp, s.extra['tokens'])

    def gain(self, s, logp):
        return super().gain(s, logp) if self.one_token else -reverse_kl(logp, self.target(s).log_softmax(-1))


class VOPD(TML):
    """vOPD, 2605.07865: the reward of TML minus what it is on average at this position, which is known exactly: minus the reverse KL. The expectation of
    the gradient stays the same. The noise mostly falls, but not where the student is sure of a token that the teacher rejects."""

    def credit(self, s, logp):
        return super().credit(s, logp) + reverse_kl(logp, s.extra['teacher'])


class AOPD(TML):
    """AOPD, 2605.06387: a written token that the teacher finds likelier than the student is reinforced as in TML. At all others nothing is pushed down:
    there the forward KL over the teacher's 32 likeliest tokens says what to write instead. The sum over them, as in the authors' program; the paper
    prints their mean."""
    top = 32

    def weigh(self, batch):
        mean_of_answers(batch)

    def gain(self, s, logp):
        return torch.where(self.credit(s, logp.detach()) > 0, super().gain(s, logp), -forward_top(logp, s.extra['teacher'].detach(), self.top))


class REOPOLD(TML):
    """REOPOLD, 2603.11137: the reward of a token is never below ln(0.3) / 0.7 = -1.72, because few tokens with a huge negative one hold nearly all of the
    gradient. In the first third of the training tokens below that are left out; after it only the fifth of all tokens is trained on at which the
    student is least sure."""
    floor, part, switch, refining = 0.3, 0.2, 1 / 3, False

    def at(self, step, steps):
        self.refining = step >= self.switch * steps

    def look(self, s, logp):
        return dict(credit=self.credit(s, logp), unsure=entropy(logp))

    def prepare(self, batch):
        low, every = math.log(self.floor) / (1 - self.floor), lambda name: torch.cat([s.extra['look'][name] for s in batch])
        chosen = every('unsure') >= every('unsure').quantile(1 - self.part) if self.refining else every('credit') >= low
        for s, k in per_answer(chosen.float(), batch):
            s.adv, s.keep = s.extra['look']['credit'].clamp_min(low), k
        self.weigh(batch)
        return batch


class TrOPD(TML):
    """TrOPD, 2606.01249: every token passes a test with the chance min(q / p, 1), as in speculative decoding: would the teacher have written it as well?
    If so it is rewarded as in TML, else the forward KL over the teacher's 64 likeliest tokens takes its place. In the beginning the teacher writes the
    whole answer, later only its first part, at the end nothing (a cosine); on its tokens the student is trained as on demonstrations, with
    the small weight 0.001. That is small only next to tokens of the student: Adam divides a factor out that all gradients share. So `longest`, the tokens
    the teacher writes at first, is less than most summaries have: two thirds of the meetings ask for at most about 480 characters, which is 250 to 450
    tokens. The authors take a share of the length of an answer that the teacher has finished before."""
    writer, top, theirs, longest, ahead = 'together', 64, 0.001, 256, 0

    def at(self, step, steps):
        self.ahead = round(self.longest / 2 * (1 + math.cos(math.pi * step / steps)))

    def mix(self, student, teacher, place):
        """place: how many tokens every answer has so far, [answers]."""
        return torch.where((place < self.ahead)[:, None], teacher, student)

    def look(self, s, logp):
        return dict(passed=(torch.rand_like(logp[:, 0]).log() < self.credit(s, logp)).float())

    def gain(self, s, logp):
        own, teacher = super().gain(s, logp), s.extra['teacher'].detach()
        mine = torch.where(s.extra['look']['passed'] > 0, own, -forward_top(logp, teacher, self.top))
        return torch.where(s.extra['theirs'], self.theirs * written(logp, s.extra['tokens']), mine) if 'theirs' in s.extra else mine


class EOPD(TML):
    """EOPD, 2603.07079: TML everywhere, and where the teacher itself is unsure (entropy above 0.8) also the forward KL over its 16 likeliest tokens. The
    reverse KL alone makes the student choose one of several good ways to go on; this keeps the others."""
    top, unsure, weight = 16, 0.8, 1.0

    def gain(self, s, logp):
        teacher = s.extra['teacher'].detach()
        return super().gain(s, logp) - self.weight * (entropy(teacher) > self.unsure) * forward_top(logp, teacher, self.top, whole=True)


# ---------------------------------------------------------------- which tokens count

def spread(x, low=None, high=None):
    """x moved and stretched so that low becomes 0 and high 1, cut off beyond. Without limits: its smallest and largest value."""
    low, high = x.min() if low is None else low, x.max() if high is None else high
    return ((x - low) / (high - low)).clamp(0, 1) if high > low else torch.zeros_like(x)


class TIP(OPD):
    """TIP, 2604.14084: the reverse KL at half of an answer's tokens: where the student is unsure or the two disagree. Each is measured on the scale of the
    batch from 0 to 1, a and b, and the score is a + b - ab. The entropy's highest 2% are cut off first."""
    divergence, part = staticmethod(reverse_kl), 0.5

    def look(self, s, logp):
        return dict(unsure=entropy(logp), apart=reverse_kl(logp, s.extra['teacher']))

    def prepare(self, batch):
        a, b = (torch.cat([s.extra['look'][name] for s in batch]) for name in ('unsure', 'apart'))
        a, b = spread(a.clamp(max=a.quantile(0.98))), spread(b)
        for s, score in per_answer(a + b - a * b, batch):
            s.keep = torch.zeros_like(score).index_fill(0, score.topk(max(1, int(self.part * len(score)))).indices, 1.0)
        mean_of_answers(batch)
        return batch


class TAOPD(OPD):
    """TA-OPD, 2605.26844: the reverse KL at the tenth of the batch's tokens where there is something to learn that can be learned: the two disagree, and the
    teacher's probability lies on tokens the student considers too (its own 16 likeliest). The score is the product of the two, each stretched so
    that the 5% and the 95% quantile of the batch become 0 and 1. The paper's runs estimate the KL from the written token."""
    divergence, part, top = staticmethod(reverse_kl), 0.1, 16

    def look(self, s, logp):
        teacher = s.extra['teacher']
        mine, theirs = best(logp, self.top), best(teacher, self.top)
        either = torch.zeros_like(logp, dtype=torch.bool).scatter(-1, mine, True).scatter(-1, theirs, True)
        a, b = (torch.where(either, x, -math.inf).log_softmax(-1) for x in (teacher, logp))
        return dict(apart=torch.where(either, a.exp() * (a - b), 0.0).sum(-1), within=teacher.gather(-1, mine).exp().sum(-1))

    def prepare(self, batch):
        score = 1.0
        for name in ('apart', 'within'):
            x = torch.cat([s.extra['look'][name] for s in batch])
            low, high = x.quantile(0.05), x.quantile(0.95)
            score = score * (spread(x, low, high) if high > low else torch.ones_like(x))  # one that is the same everywhere decides nothing
        chosen = torch.zeros_like(score).index_fill(0, score.topk(math.ceil(self.part * len(score))).indices, 1.0)
        for s, k in per_answer(chosen, batch):
            s.keep = k
        mean_of_tokens(batch)
        return batch


class FiReOPD(TML):
    """FiRe-OPD, 2606.02684: first the fifth of the answers is thrown away that the teacher finds unlikeliest per token. In the others the tokens count
    (1 + how sure the teacher is) x (1 + how unsure the student is), each from 0 to 1 by the largest entropy of the batch, with mean 1 in every
    answer. The rest is TML."""
    drop = 0.2

    def look(self, s, logp):
        return dict(credit=self.credit(s, logp), likely=written(s.extra['teacher'], s.extra['tokens']), sure=entropy(s.extra['teacher']), unsure=entropy(logp))

    def prepare(self, batch):
        likely = torch.stack([s.extra['look']['likely'].mean() for s in batch])
        most = {name: max(s.extra['look'][name].max() for s in batch).clamp_min(1e-9) for name in ('sure', 'unsure')}
        stay = [s for s, x in zip(batch, likely) if x >= likely.quantile(self.drop)]
        for s in stay:
            look = s.extra['look']
            weight = (2 - look['sure'] / most['sure']) * (1 + look['unsure'] / most['unsure'])
            s.adv = weight / weight.mean() * look['credit']
        mean_of_answers(stay)
        return stay


class IWOPD(TML):
    """IW-OPD, 2606.22600 (also in Hugging Face's TRL): the further an answer has gone away from what the teacher would write, the less its advice is worth.
    A token counts 1 + 0.5 x the share of the answer's |ln q - ln p| that has not been used up before it: 1.5 for the first, about 1 for the last."""
    more = 0.5

    def look(self, s, logp):
        return dict(credit=self.credit(s, logp))

    def prepare(self, batch):
        for s in batch:
            r = s.extra['look']['credit']
            before = r.abs().cumsum(0) - r.abs()
            s.adv = (1 + self.more * (1 - before / r.abs().sum().clamp_min(1e-8))) * r
        self.weigh(batch)
        return batch


# ---------------------------------------------------------------- who writes the answer

def sharpen(table, temperature, top_p=1.0):
    """The table from which a sampler with this temperature and top-p really draws, as probabilities."""
    chance = (table / temperature).softmax(-1)
    if top_p < 1:
        ordered, order = chance.sort(-1, descending=True)
        out = ordered.cumsum(-1) - ordered >= top_p  # the first token beyond the limit still stays in
        chance = chance.masked_fill(out.gather(-1, order.argsort(-1)), 0)
        chance = chance / chance.sum(-1, keepdim=True)
    return chance


class SKD(OPD):
    """SKD, 2410.11325: the student writes, but a token that is not among the teacher's 25 likeliest is thrown away and written by the teacher, and
    the student goes on. So a weak student does not learn on broken texts. The loss is OPD's, the forward KL at every position. mix() gives the table
    from which such an answer is drawn; the paper reaches the same by letting the teacher check 5 tokens at a time. Its student writes with temperature
    0.5 and top-p 0.5, its teacher with 0.2 (and 0.5 for summaries): with temperature 1 it was much worse. So several answers to one question are nearly the
    same; better more questions."""
    writer, top, own, theirs = 'together', 25, (0.5, 0.5), (0.2, 0.5)  # temperature and top-p

    def mix(self, student, teacher, place=None):
        good = torch.zeros_like(teacher).scatter(-1, best(teacher, self.top), 1.0)
        accepted = sharpen(student, *self.own) * good
        return (accepted + (1 - accepted.sum(-1, keepdim=True)).clamp_min(0) * sharpen(teacher, *self.theirs)).log()


class PrefixOPD(TML):
    """Prefix OPD, 2602.15260: only the beginning of an answer is written and learned from, and from step to step a longer one. The teacher's advice is worth
    most there, and the writing gets cheaper. The limit grows in a straight line up to `longest` at the last step (the paper: 256 tokens per step,
    up to 15,000). The sum over the tokens of an answer. A small student that only sees beginnings gets worse at the rest (finding 3), so the limit should
    pass the usual length early: with 2,048 half of the summaries are whole after a third of the training."""
    longest = limit = 2048

    def at(self, step, steps):
        self.limit = max(1, round(self.longest * (step + 1) / steps))

    def weigh(self, batch):
        sum_of_answers(batch)


class Lightning(TML):
    """Lightning OPD, 2604.13010: the student as it was at the start has written all answers, once, and the teacher's number for every token is kept.
    Training needs neither the writing nor the teacher. The student's part of the reward is new at every step. ln q - ln p is cut off at 10.
    correct: the paper makes no correction for the answers being old. But the old student goes on writing words that the new one has long given up, each with
    a large punishment, as often as at the beginning; in the toy world 55% right answers became 16 within ten steps. So a token counts here as many times
    as the student writes it more often today, at most twice. 0: as in the paper, which wants a student that has learned from this teacher's texts before."""
    needs, writer, most, correct = ('teacher', 'base'), 'start', 10.0, 2.0

    def weigh(self, batch):
        mean_of_answers(batch)

    def credit(self, s, logp):
        credit = super().credit(s, logp).clamp(-self.most, self.most)
        return credit * written(logp - s.extra['base'], s.extra['tokens']).exp().clamp(max=self.correct) if self.correct else credit


# ---------------------------------------------------------------- who teaches, and what it reads

class OPSD(OPD):
    """OPSD, 2601.18734 (Self-Distilled Reasoner): the model as it was at the start teaches itself. It also reads a worked solution. The forward KL, limited so
    that a few words of style do not drown the rest. SDFT is the same idea with a teacher that follows.
    most: no position adds more than this to the loss; beyond it the pull is divided by distance / most. A word that the student hardly knows (distance 4.5)
    then pulls about a quarter as hard as one at 0.5. The paper limits every single word of the vocabulary instead, at 0.05: that is `words`. It turns the direction round where the two disagree, see forward_clipped(), and ruined the toy model: 55% right
    answers became 9, with `most` 93."""
    teacher, reads, most, words = 'self', 'solution', 0.5, 0.0

    def gain(self, s, logp):
        teacher = s.extra['teacher'].detach()
        if self.words:
            return -forward_clipped(logp, teacher, self.words)
        apart = forward_kl(logp, teacher)
        return -apart * self.most / apart.detach().clamp_min(self.most)


class OPCD(OPD):
    """OPCD, 2602.12275: a long instruction or collected experience becomes part of the weights. The teacher, the model as it was at the start or a larger
    one, reads it in front of every question, the student never does. The reverse KL (the paper: over the student's 256 likeliest tokens)."""
    teacher, reads, divergence = 'self', 'context', staticmethod(reverse_kl)


class CRISP(OPD):
    """CRISP / OPSDC, 2603.05433: the model teaches itself to be brief. The teacher is told to use far fewer words. It is replaced by the student every 50
    updates and stands still in between: a teacher that follows at every step made the training collapse. The reverse KL; the forward KL collapsed too."""
    teacher, reads, divergence, follow, every = 'self', 'brief', staticmethod(reverse_kl), 1.0, 50

    def weigh(self, batch):
        mean_of_tokens(batch)


class Purified(OPD):
    """Purified OPSD, 2607.02234: most of what a teacher says that has read the solution is 'copy the solution'. So the same model is also asked with the
    solution but without the question ('probe'). Only what the question adds, ln teacher - ln probe, is added to the model as it was at the start
    ('base'), and that is the target. The difference is centred and held within +-10 by a tanh. The Jensen-Shannon divergence."""
    teacher, reads, needs, beta, bound = 'self', 'solution', ('teacher', 'probe', 'base'), 1.0, 10.0

    def target(self, s):
        more = s.extra['teacher'] - s.extra['probe']
        more = self.bound * torch.tanh((more - more.mean(-1, keepdim=True)) / self.bound)
        return (s.extra['base'] + more / self.beta).log_softmax(-1).detach()

    def gain(self, s, logp):
        return -jsd(logp, self.target(s))


class MOPD(TML):
    """MOPD, 2606.30406 (MiMo), the last step of MiMo-V2-Flash, GLM-5 and DeepSeek-V4: several teachers, each the best of its own subject, and every
    question goes to the one of its subject. TML with rewards cut off at 5. top: the other form of the paper, the reverse KL over the teacher's 64 likeliest
    tokens with a correction for their mass (- p + q), without which the student would not come to rest at the teacher."""
    teacher, most, top = 'several', 5.0, 0

    def weigh(self, batch):
        mean_of_answers(batch)

    def credit(self, s, logp):
        return super().credit(s, logp).clamp(-self.most, self.most)

    def gain(self, s, logp):
        if not self.top:
            return super().gain(s, logp)
        some = best(s.extra['teacher'], self.top)
        p, q = logp.gather(-1, some), s.extra['teacher'].detach().gather(-1, some)
        return -(p.exp() * (p - q) - p.exp() + q.exp()).sum(-1)


OPD_VARIANTS = dict(distillm=DistiLLM, distillm2=DistiLLM2, fdistill=FDistill, akl=AKL, lsm=LSM, veto=Veto, eopd=EOPD,
                    tml=TML, minillm=MiniLLM, gopd=GOPD, vopd=VOPD, aopd=AOPD, reopold=REOPOLD, tropd=TrOPD,
                    tip=TIP, taopd=TAOPD, fireopd=FiReOPD, iwopd=IWOPD,
                    skd=SKD, prefixopd=PrefixOPD, lightning=Lightning,
                    opsd=OPSD, opcd=OPCD, crisp=CRISP, purified=Purified, mopd=MOPD)
