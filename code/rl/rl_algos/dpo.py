"""Variants of DPO, one class each. DPO, IPO, SimPO, ORPO and KTO themselves are functions in preference.py.

All of them learn from answers that somebody has compared or scored. DPO takes a pair and asks that the better answer gain more probability against a frozen
reference model than the worse one: Delta = ln pi/pi_ref of the better answer minus the same of the worse one, and the loss is -ln sigmoid(beta Delta). Each
variant changes one part of that:

  how much lead is enough                SLiC, GPO, f-DPO, cDPO, robust DPO, UDPO, EXO, DiscoPOP, AOT, beta-DPO, group robust DPO
  something that holds the good answer   IRPO (and RPO), DPOP, CPO, MPO, SPPO, NCA, BCO, APO; NPO, which has only bad answers
  the length and the single tokens       R-DPO, LN-DPO, LD-DPO, TDPO, WPO
  scores, and more than two answers      ODPO, RPO (NVIDIA), MODPO, S-DPO, RRHF, PRO, LiPO
  who writes, and who is the reference   SPIN, RSO, TR-DPO (and sDPO), online DPO, Step-DPO

The losses are functions of log-probabilities, one number per token the model wrote (no prompt, no padding). A trainer hands over groups, one per question.
What it has to fill in beside logp stands in `needs`: 'ref' the same tokens under the reference model, 'score', 'goals', 'apart' (TDPO) and 'sharp' (WPO).
Everything is a sum or a mean over pairs, answers or groups, so preference.token_weights() works for all of them: a trainer needs only one answer at a time
in its memory.

The constants in the classes are those of the papers, as far as they name one. Most belong to a length: Delta is a sum over the tokens of an answer, and beta
says at which Delta the pull ends (about 3 / beta). For answers of 600 tokens beta has to be smaller than for answers of 60, else the training ends before it
has begun, or larger if the model is to stay near its reference. So no trainer here uses them as they are: see the settings in meeting/train_offline.py and
toy/train_dpo.py."""
import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from . import preference
from .online import Method, by_question
from .choose import rejection_sampling  # noqa: F401, the other half of RSO


@dataclass
class Answer:
    """One answer. Tensors have one entry per token."""
    logp: torch.Tensor  # ln pi of the token under the model that learns
    ref: torch.Tensor | None = None  # the same under the reference model
    score: float = 0.0  # how good it is
    goals: dict = field(default_factory=dict)  # the parts of the score, by name: MODPO
    apart: torch.Tensor | None = None  # KL(pi_ref || pi) of the whole table before every token, with a gradient: TDPO
    sharp: torch.Tensor | None = None  # ln of the sum of pi^2 over the whole table before every token: WPO

    @property
    def length(self):
        return self.logp.numel()

    @property
    def gain(self):
        """ln pi/pi_ref of the whole answer: a sum, as the probability of an answer is the product over its tokens."""
        return (self.logp - self.ref).sum()


@dataclass
class Group:
    """The answers to one question, and which of them are better than which: (better, worse) as places in the list."""
    answers: list
    pairs: list
    source: object = None  # the kind of question: group robust DPO

    def ranked(self):
        """The answers from the best to the worst."""
        return sorted(self.answers, key=lambda a: -a.score)


def enough(x):
    """-ln sigmoid(x): large where x is below 0, and nearly 0 from 3 on."""
    return -F.logsigmoid(x)


class Variant:
    """The common part. A subclass says what the loss of a pair is, or of a whole group (terms), or of a whole batch (loss)."""
    needs = ('ref',)
    beta = 0.1
    follow, every = 0.0, 1  # after every so many updates the reference moves this share of the way towards the model. 0: it stays as it was
    _idle, _words = (), {}  # settings that a class has from here and does not use; and which words a setting can have

    def __init__(self, **settings):
        for name, value in settings.items():
            if name[0] == '_' or callable(getattr(type(self), name, len)) or name in ('needs', *self._idle):  # a typing error, or something that would change nothing
                raise TypeError(f'{type(self).__name__} has no setting {name}')
            if value not in self._words.get(name, (value,)):
                raise TypeError(f'{type(self).__name__} has no {name} {value!r}, only {", ".join(self._words[name])}')
            setattr(self, name, value)
        self.memory = {}  # what a method keeps from one step to the next: numbers by name. A trainer saves it with every checkpoint

    def pair(self, win, lose):
        raise NotImplementedError

    def terms(self, group):
        return [self.pair(group.answers[i], group.answers[j]) for i, j in group.pairs]

    def loss(self, groups):
        """The mean over all pairs of the batch (or whatever terms() lists). Without any: 0, with a gradient of 0."""
        terms = [x for g in groups for x in self.terms(g)]
        return torch.stack(terms).mean() if terms else 0 * sum(a.logp.sum() for g in groups for a in g.answers)

    def remember(self, groups):
        """Called once after every update, with the numbers from before it: what the next step needs to know of this one."""


class Curve(Variant):
    """The variants that look at a pair as DPO does and only bend the curve: a function of beta Delta."""

    def lead(self, win, lose):
        return self.beta * (win.gain - lose.gain)

    def curve(self, x):
        return enough(x)

    def pair(self, win, lose):
        return self.curve(self.lead(win, lose))


# ---------------------------------------------------------------- how much lead is enough

class SLiC(Variant):
    """SLiC-HF, 2305.10425: the better answer has to be likelier than the worse one by `margin`, then the pull ends at once. No reference model: the imitation of a
    good text, here the better answer of the pair, keeps the model where it was (lam: the paper does not say how strong). All likelihoods are sums over the
    tokens.
    normed: against the reference instead, max(0, 1 - beta Delta), as RSO's 'hinge-norm' and TRL's 'hinge'. Then there is no imitation."""
    margin, lam, normed = 1.0, 1.0, False

    def __init__(self, **settings):
        super().__init__(**settings)
        if self.normed and {'margin', 'lam'} & settings.keys():
            raise TypeError(f'{type(self).__name__} with normed has no setting margin or lam')

    def pair(self, win, lose):
        if self.normed:
            return F.relu(1 - self.beta * (win.gain - lose.gain))
        return F.relu(self.margin - win.logp.sum() + lose.logp.sum()) - self.lam * win.logp.sum()


CURVES = dict(exponential=lambda x: (-x).exp(), logistic=enough, hinge=lambda x: F.relu(1 - x), squared=lambda x: (x - 1) ** 2,
              truncated_quadratic=lambda x: F.relu(1 - x) ** 2, savage=lambda x: torch.sigmoid(-x) ** 2)


class GPO(Curve):
    """GPO, 2402.05749: DPO, IPO and SLiC are one method with three curves (logistic, squared, hinge), and any convex curve that falls at 0 will do. The one here by
    default is new: truncated_quadratic is IPO that does not pull back what is already beyond the goal. exponential pushes hardest where the order is
    wrong; savage is the only one that is not convex: it gives up pairs that are hopelessly wrong, which helps when some are labelled the wrong way round."""
    kind, _words = 'truncated_quadratic', dict(kind=tuple(CURVES))

    def curve(self, x):
        return CURVES[self.kind](x)


class FDPO(Curve):
    """f-DPO, 2309.16240: other ways to be near the reference than the reverse KL of DPO. In the place of ln u stands f'(u), u = pi/pi_ref of an answer.
      js        ln 2u/(1+u): an answer that has gained a few nats is not pulled any higher, a falling one falls as in DPO
      forward   -1/u, the forward KL: keeps everything the reference could do. It explodes when an answer becomes much rarer
      alpha     (1 - u^-alpha) / alpha, between the reverse KL (alpha near 0) and the forward one (1)
      reverse   ln u: DPO
    Careful with long answers: u is the ratio of a whole answer, so forward and alpha 0.5 have nothing left to say after 10 to 20 nats, whatever beta is, and a
    better answer that has fallen by as much is pulled thousands of times as hard. With 600 tokens only js can be used, or an alpha of 0.05."""
    kind, alpha, cap = 'js', 0.5, 30.0  # cap: of the exponent, so that the gradient of a whole model can still be squared and added up in 32 bits
    _words = dict(kind=('js', 'forward', 'alpha', 'reverse'))

    def slope(self, gain):
        """f'(u) up to a constant that falls out of the difference."""
        if self.kind == 'js':
            return math.log(2) - F.softplus(-gain)
        if self.kind == 'reverse':
            return gain
        a = 1.0 if self.kind == 'forward' else self.alpha
        return (1 - (-a * gain).clamp(max=self.cap).exp()) / a

    def lead(self, win, lose):
        return self.beta * (self.slope(win.gain) - self.slope(lose.gain))


class CDPO(Curve):
    """Conservative DPO (Mitchell 2023, a note by an author of DPO): one label in `flipped` is the wrong way round, so the model is to be right with the probability
    1 - flipped and not 1. The lead has a goal, ln((1 - flipped) / flipped) / beta, and is pulled back beyond it."""
    flipped = 0.1

    def curve(self, x):
        return (1 - self.flipped) * enough(x) + self.flipped * enough(-x)


class RobustDPO(Curve):
    """Provably robust DPO, 2403.00409: the same suspicion, but the other conclusion. If a share `flipped` of the labels is wrong, this loss is on average the loss
    DPO would have with the right labels. So it pulls harder than DPO, not less, and has no lower limit: a pair with a large lead is pushed on for ever, and a
    model that learns its pairs well is ruined by that. stop (not in the paper): a pair with beta Delta above it is left alone."""
    flipped, stop = 0.1, 0.0

    def curve(self, x):
        x = x.clamp(max=self.stop) if self.stop else x
        return ((1 - self.flipped) * enough(x) - self.flipped * enough(-x)) / (1 - 2 * self.flipped)


class UDPO(Curve):
    """UDPO, 2607.03248: -ln (e^x + a) / (e^x + 1) with a = flipped / (1 - flipped). A pair that is hopelessly the wrong way round costs at most -ln a, and its pull
    fades away: the model stops believing the label. Like robust DPO its best policy is the one for right labels, but the loss is bounded. flipped is a
    limit and no guess: that stays the best policy as long as fewer labels are wrong. full: times (1 + sqrt a) / (1 - sqrt a), which makes the steepest pull as
    strong as DPO's (alpha-UDPO)."""
    flipped, full = 4 / 9, True

    def curve(self, x):
        a = self.flipped / (1 - self.flipped)
        if not a:
            return enough(x)
        return (F.softplus(x) - torch.logaddexp(x, torch.full_like(x, math.log(a)))) * ((1 + a ** 0.5) / (1 - a ** 0.5) if self.full else 1)


class EXO(Variant):
    """EXO, 2402.00856: DPO is a forward KL from the labels to the model. EXO turns it round: what the model believes (a softmax of beta ln pi/pi_ref over the answers) is
    to put no weight where the labels put none. With two answers and labels (1 - flipped, flipped) it gives up a pair that is far on the wrong side.
    listed: all answers of a question at once, with the softmax of score / heat as the labels."""
    needs, beta, flipped, listed, heat = ('ref', 'score'), 0.5, 1e-3, False, 0.1

    def terms(self, group):
        if not self.listed:
            return super().terms(group)
        mine = (self.beta * torch.stack([a.gain for a in group.answers])).log_softmax(0)
        wanted = (torch.tensor([a.score for a in group.answers]).to(mine) / self.heat).log_softmax(0)
        return [(mine.exp() * (mine - wanted)).sum()]

    def pair(self, win, lose):
        x = self.beta * (win.gain - lose.gain)
        return x.sigmoid() * (F.logsigmoid(x) - math.log(1 - self.flipped)) + (-x).sigmoid() * (F.logsigmoid(-x) - math.log(self.flipped))


class DiscoPOP(Curve):
    """DiscoPOP, 2406.08414: a loss that a language model invented and that beat DPO in the paper's tests with instructions, but not with summaries. A mixture of
    DPO's curve and the exponential one, by sigmoid(x / tau). Careful: it has a dent. For x between about -0.12 and 0.07 it pulls the wrong way, and a training
    that starts at x = 0 with small steps slides into the dent and stays there, every pair a little on the wrong side. With tau 0.2 there is no dent."""
    beta, tau = 0.05, 0.05

    def curve(self, x):
        share = torch.sigmoid(x / self.tau)
        return (1 - share) * enough(x) + share * (-x).exp()


class AOT(Variant):
    """AOT, 2406.05882: not every pair, but the two crowds. The gains of all better answers of the batch are put in order, those of all worse ones too, and then the
    lowest better one is compared with the lowest worse one and so on. So the pairs need not even belong together, and one that is labelled wrongly does less harm than
    in DPO. But a good answer that has become rare is forgiven as long as some bad one has become rarer still. paired: the leads of the model
    are put in order against the leads that the reference already had."""
    beta, paired = 0.01, False

    def loss(self, groups):
        pairs = [(g.answers[i], g.answers[j]) for g in groups for i, j in g.pairs]
        if self.paired:
            up, down = ([a.logp.sum() - b.logp.sum() for a, b in pairs], [a.ref.sum() - b.ref.sum() for a, b in pairs])
        else:
            up, down = zip(*((a.gain, b.gain) for a, b in pairs))
        up, down = (torch.stack(list(x)).sort().values for x in (up, down))
        return enough(self.beta * (up - down)).mean()


class BetaDPO(Variant):
    """beta-DPO, 2407.08639: pairs that the model already tells apart clearly shall move it carefully, close ones boldly. M = beta Delta says how clear a pair is.
    The beta of a batch is beta (1 + alpha (mean M - M0)), M0 the running mean of M. And only the share `keep` of the batch is used: drawn by chance, the
    likelier the nearer their M is to M0, measured by its running spread. draw = False takes the nearest. In the paper M0 begins at 0, here with the first
    batch. The formula is the printed one. The authors' program leaves beta out of M; then alpha = 0.6 makes beta jump between 0 and several times its size when
    a batch has 16 pairs of long answers."""
    alpha, inertia, keep, draw = 0.6, 0.9, 0.8, True

    def clear(self, groups):
        return torch.stack([self.beta * (g.answers[i].gain - g.answers[j].gain) for g in groups for i, j in g.pairs])

    def now(self, m):
        """The running mean and spread, with this batch in them."""
        fresh = dict(middle=m.mean().item(), wide=m.std().item() if len(m) > 1 else 0.0)
        return {k: self.inertia * self.memory[k] + (1 - self.inertia) * x if k in self.memory else x for k, x in fresh.items()}

    def loss(self, groups):
        m = self.clear(groups)
        still, now = m.detach(), self.now(m.detach())
        likely = -((still - now['middle']) / (now['wide'] or 1.0)) ** 2 / 2  # the logarithm of the chance to be drawn
        if self.draw:  # Gumbel noise and then the largest are a draw without putting back. The numbers belong to the step: its loss is worked out more than once
            noise = torch.rand(len(m), generator=torch.Generator().manual_seed(self.memory.get('step', 0))).clamp_min(1e-30)
            likely = likely - (-noise.log()).log().to(likely)
        chosen = likely.topk(max(1, math.floor(self.keep * len(m) + 1e-9))).indices
        factor = max(0.01, 1 + self.alpha * (still[chosen].mean().item() - now['middle']))
        return enough(factor * m[chosen]).mean()

    def remember(self, groups):
        self.memory = dict(self.now(self.clear(groups).detach()), step=self.memory.get('step', 0) + 1)


class GroupRobust(Curve):
    """Group robust preference optimization, 2405.20304 (GR-DPO): the questions come from different sources, and the model is to become good at the one it is worst
    at. Every source has a weight, which grows with its loss: weight x exp(step x robust x its mean loss in the batch), made to add up to 1 again, and the
    batch's loss is the sum of the sources' mean losses with the new weights. Careful: a source whose labels are noise never gets better and takes all the
    weight. So only the share `robust` of the weight is given out in this way, the rest equally (their appendix B.4). squared: IPO's curve instead of DPO's
    (GR-IPO). A source that is not in the batch keeps its weight, and what is there is weighted as if it were everything. The paper changes the weights after
    every single pair."""
    beta, step, robust, squared = 1.0, 0.5, 1.0, False

    def curve(self, x):
        return (x - 1) ** 2 if self.squared else enough(x)

    def means(self, groups):
        """source -> its mean loss."""
        kinds = {}
        for g in groups:
            kinds.setdefault(str(g.source), []).extend(self.terms(g))
        return {s: torch.stack(x).mean() for s, x in kinds.items() if x}

    def weights(self, means):
        """source -> its weight after this batch."""
        old = {**dict.fromkeys(means, sum(self.memory.values()) / max(1, len(self.memory)) or 1.0), **self.memory}  # a new one begins with the average weight
        middle = sum(x.item() for x in means.values()) / len(means)
        grown = {s: w * math.exp(self.step * self.robust * (means[s].item() - middle)) if s in means else w for s, w in old.items()}
        return {s: w / sum(grown.values()) for s, w in grown.items()}

    def loss(self, groups):
        means = self.means(groups)
        new = self.weights(means)
        given = {s: (1 - self.robust) / len(new) + self.robust * new[s] for s in means}
        return sum(given[s] * x for s, x in means.items()) / sum(given.values())

    def remember(self, groups):
        self.memory = self.weights(self.means(groups))


# ---------------------------------------------------------------- something that holds the good answer

class IRPO(Curve):
    """Iterative RPO, 2404.19733: DPO plus the imitation of the better answer, alpha x its mean -ln pi per token. DPO alone can win by making both answers rarer as long as
    the worse one falls faster; this holds against it. The paper does it in rounds, with new answers of the model and the last round's model as reference. Llama 3
    was trained with a loss like it (alpha 0.2). whole: the sum over the tokens in the place of the mean. With beta 0.01 and alpha 5e-5 that is Regularized
    Preference Optimization (2405.16436)."""
    alpha, whole = 1.0, False

    def pair(self, win, lose):
        return super().pair(win, lose) - self.alpha * (win.logp.sum() if self.whole else win.logp.mean())


class DPOP(Curve):
    """DPO-Positive (Smaug), 2402.13228: the lead is reduced by lam x what the better answer has lost against the reference. So it hardly may lose anything: the paper
    takes lam = 50. Made for pairs that differ in a few tokens, where DPO makes both rarer. With answers that differ everywhere some better one is always below its
    start, and with a large lam its pull drowns the rest: then this is nothing but imitation."""
    beta, lam = 0.3, 50.0

    def lead(self, win, lose):
        return super().lead(win, lose) - self.beta * self.lam * F.relu(-win.gain)


class CPO(Variant):
    """CPO, 2401.08417: DPO without a reference model (as if it found every text equally likely), beta (ln pi of the better answer - ln pi of the worse one), each summed
    over the tokens, plus the imitation of the better one. SimPO takes means in the place of the sums, and no imitation."""
    needs, lam, _idle = (), 1.0, ('follow', 'every')

    def pair(self, win, lose):
        return enough(self.beta * (win.logp.sum() - lose.logp.sum())) - self.lam * win.logp.mean()


def two_classes(win, lose, middle):
    """BCO's loss for one answer of each kind: is it a good or a bad one? middle: the number between the two."""
    return enough(win - middle) + enough(middle - lose)


class BCO(Variant):
    """BCO, 2404.04656: beta ln pi/pi_ref as the number of a classifier that tells good answers from bad ones, one by one. The limit between the two is not 0 but
    the mean of what both kinds have now, so it does not matter if all answers have become rarer. It needs no pairs, only marks. This loss is never below DPO's
    for the same pair. The limit is the running mean of the earlier batches; how fast it runs (inertia) the paper does not say."""
    inertia = 0.9

    def middle(self, groups):
        both = [[self.beta * g.answers[p[side]].gain.detach() for g in groups for p in g.pairs] for side in (0, 1)]
        return sum(torch.stack(x).mean() for x in both).item() / 2

    def loss(self, groups):
        limit = self.memory.get('middle', None)
        limit = self.middle(groups) if limit is None else limit
        return torch.stack([two_classes(self.beta * g.answers[i].gain, self.beta * g.answers[j].gain, limit) for g in groups for i, j in g.pairs]).mean()

    def remember(self, groups):
        now = self.middle(groups)
        self.memory['middle'] = self.inertia * self.memory['middle'] + (1 - self.inertia) * now if 'middle' in self.memory else now


class MPO(BCO):
    """Mixed Preference Optimization (InternVL), 2411.10442: three questions at once. Which is better (DPO, weight 0.8), is each good or bad (BCO, 0.2), and how is a good
    one written (the imitation of the better answer, 1.0)."""
    weights = (0.8, 0.2, 1.0)

    def loss(self, groups):
        pairs = [(g.answers[i], g.answers[j]) for g in groups for i, j in g.pairs]
        first = torch.stack([enough(self.beta * (a.gain - b.gain)) for a, b in pairs]).mean()
        third = -torch.stack([a.logp.mean() for a, _ in pairs]).mean()
        return self.weights[0] * first + self.weights[1] * super().loss(groups) + self.weights[2] * third


class SPPO(Variant):
    """SPPO, 2405.00675: every answer by itself, with a goal: ln pi/pi_ref -> (win rate - 1/2) / beta. The win rate is how often the answer beats the model's other
    answers, from a preference model. hard, as in TRL: 1 for the better answer of a pair and 0 for the worse one. Else it is estimated from the scores of the
    group: the mean of sigmoid((score - other score) / heat). A square loss like IPO's, but for both answers separately, so neither can drag the other along.
    The paper goes in rounds, each with the last model as reference."""
    needs, beta, hard, heat = ('ref', 'score'), 1e-3, True, 0.1

    def aim(self, answer, rate):
        return (answer.gain - (rate - 0.5) / self.beta) ** 2

    def pair(self, win, lose):
        return self.aim(win, 1.0) + self.aim(lose, 0.0)

    def terms(self, group):
        if self.hard:
            return super().terms(group)
        scores = torch.tensor([a.score for a in group.answers], dtype=torch.float64)
        rates = torch.sigmoid((scores[:, None] - scores) / self.heat).mean(1).tolist()
        return [self.aim(a, r) for a, r in zip(group.answers, rates)]


class NCA(Variant):
    """NCA, 2402.05369: every answer is asked: do you come from the improved model or from the reference? The answers count as improved ones with the softmax of
    score / heat, and all equally as answers of the reference. So the better answer is not only compared with the others, it has a goal of its own (in a pair ln
    2 / beta), and neither becomes rarer nor is pulled up for ever. The paper's InfoNCA is DPO with more than two answers and such soft labels: contrast = True.
    With pairs and hard labels (heat 0) NCA is TRL's 'nca_pair'; the paper's main results are with scores and beta 0.01."""
    needs, beta, heat, contrast = ('ref', 'score'), 0.1, 0.0, False

    def terms(self, group):
        if self.heat:
            return [self.of(group.answers, (torch.tensor([a.score for a in group.answers]) / self.heat).softmax(0))]
        return [self.of([group.answers[i], group.answers[j]], torch.tensor([1.0, 0.0])) for i, j in group.pairs]

    def of(self, answers, wanted):
        x = self.beta * torch.stack([a.gain for a in answers])
        wanted = wanted.to(x)
        if self.contrast:
            return -(wanted * x.log_softmax(0)).sum()
        return (wanted * enough(x) + enough(-x) / len(answers)).sum()


class APO(Variant):
    """Anchored Preference Optimization, 2408.06266: DPO only asks for a lead, and says nothing of whether the better answer shall rise. Here it is said.
      zero   the better one up, the worse one down, each for itself: KTO with pairs and without its reference point. For answers better than the model's own
      down   both down, the worse one more. For answers of a weaker model"""
    kind, _words = 'zero', dict(kind=('zero', 'down'))

    def pair(self, win, lose):
        a, b = self.beta * win.gain, self.beta * lose.gain
        return torch.sigmoid(b) - torch.sigmoid(a) if self.kind == 'zero' else torch.sigmoid(a) - torch.sigmoid(a - b)


class NPO(Variant):
    """Negative Preference Optimization, 2404.05868: DPO without the better answer, (2 / beta) ln(1 + (pi/pi_ref)^beta) for the worse one alone. Made to make a
    model forget: simply pushing a text down ruins a model, and here the push fades as the text becomes rarer. It says nothing of what to write instead. keep:
    imitation of the better answer, which stands for the paper's texts that are not to be forgotten."""
    keep = 0.0

    def pair(self, win, lose):
        return 2 / self.beta * F.softplus(self.beta * lose.gain) - self.keep * win.logp.mean()


# ---------------------------------------------------------------- the length and the single tokens

class RDPO(Curve):
    """R-DPO, 2403.19159: people and judges like longer answers, and DPO learns that first. The reward is taken to hold alpha points per token that are not deserved: a
    better answer that is longer needs less lead, and one that is shorter needs more. So the model learns less from pairs in which the longer answer won."""
    alpha = 0.01

    def lead(self, win, lose):
        return super().lead(win, lose) + self.alpha * (win.length - lose.length)


class LNDPO(Curve):
    """Length-normalised DPO, as Tulu 3 (2411.15124) and TRL's 'sigmoid_norm' use it: means over the tokens in the place of the sums, of ln pi and of ln pi_ref.
    SimPO with a reference model. beta is much larger: a mean gain of 0.2 per token is a sum of 120 for 600 tokens."""
    beta = 5.0

    def lead(self, win, lose):
        return self.beta * (win.gain / win.length - lose.gain / lose.length)


class LDDPO(Curve):
    """LD-DPO, 2409.06411: of the longer answer the tokens beyond the length of the shorter one count only alpha. So DPO cannot win by making a long answer rarer at its
    many last tokens. alpha 1 is DPO, 0 looks only at the length both have.
    full_ref: ln pi_ref counts in full. So the paper reads, which only prints how ln pi is cut. Then the lead does not begin at 0 but at beta (1 - alpha) x what
    the reference finds surprising in the end of the longer answer: a pair won by the longer one looks half learned and pulls little, one won by the shorter one
    pulls hard. That is a penalty on length. False: the end of ln pi_ref counts alpha too, as in TRL since 0.29, and every pair begins at 0."""
    alpha, full_ref = 0.5, True

    def lead(self, win, lose):
        both = min(win.length, lose.length)
        cut = lambda x, share: x[:both].sum() + share * x[both:].sum()
        part = lambda a: cut(a.logp, self.alpha) - cut(a.ref, 1.0 if self.full_ref else self.alpha)
        return self.beta * (part(win) - part(lose))


class TDPO(Curve):
    """Token-level DPO, 2404.11999: DPO holds the model near its reference only at the tokens that stand in the answers. This also looks at the whole table before
    every token: KL(pi_ref || pi), summed over an answer. From the lead is taken alpha x beta x (that of the worse answer - that of the better one), and only
    the KL of the worse answer carries a gradient (TDPO2). first: TDPO1, with alpha 1 and both gradients. Without this DPO makes the tables along the worse
    answers drift away."""
    needs, alpha, first = ('ref', 'apart'), 0.5, False

    def lead(self, win, lose):
        a, b = win.apart.sum(), lose.apart.sum()
        return super().lead(win, lose) - self.beta * (b - a if self.first else self.alpha * (b - a.detach()))


class WPO(Curve):
    """WPO, 2406.11827: the pairs were written by somebody else, and what the model would never write teaches it little. A pair counts w(better) x w(worse), and w is how
    likely the model finds an answer per token, compared with what it writes itself: exp of the mean of ln pi(token) - ln sum of pi^2. Both without a
    gradient, and they are not made to add up to 1. cap: what a pair counts at most (0: no limit); the authors' program has 1, the paper does not say so."""
    needs, beta, cap = ('ref', 'sharp'), 0.01, 0.0

    def weight(self, a):
        return (a.logp - a.sharp).mean().detach().exp()

    def pair(self, win, lose):
        weight = self.weight(win) * self.weight(lose)
        return (weight.clamp(max=self.cap) if self.cap else weight) * super().pair(win, lose)


# ---------------------------------------------------------------- scores, and more than two answers

class ODPO(Curve):
    """DPO with an offset, 2402.10571: an answer that is much better has to lead by more. The offset is alpha x ln(difference of the scores); log = False: alpha x
    the difference itself. scale: by which the scores are multiplied first. The paper's go from 1 to 7 where it is about summaries. Of scores between 0 and 1
    every logarithm is below 0, and then no pair has to lead by more than in DPO: those with nearly equal scores only count less."""
    needs, beta, alpha, log, scale = ('ref', 'score'), 0.5, 1.0, True, 1.0

    def lead(self, win, lose):
        gap = self.scale * max(win.score - lose.score, 1e-6)
        return super().lead(win, lose) - self.alpha * (math.log(gap) if self.log else gap)


class RPO(Variant):
    """Reward-aware Preference Optimization (NVIDIA: Nemotron-4, Llama-Nemotron), 2502.00203: beta Delta is to match scale x the difference of the scores. As
    chances: the KL from the chance that the scores give the better answer, sigmoid(scale x gap), to the one the model gives it. So every pair has its own goal,
    and a pair with nearly equal scores teaches nearly nothing. squared: (beta Delta - scale x gap)^2 / 2 instead. scale to infinity is DPO. (The paper: beta
    from 0.001 to 0.01, scale from 1 to 100.)"""
    needs, beta, scale, squared = ('ref', 'score'), 0.01, 1.0, False

    def pair(self, win, lose):
        x, wanted = self.beta * (win.gain - lose.gain), torch.tensor(self.scale * (win.score - lose.score)).to(win.logp)
        if self.squared:
            return (x - wanted) ** 2 / 2
        p, rest = wanted.sigmoid(), (-wanted).sigmoid()
        return p * (F.logsigmoid(wanted) + enough(x)) + rest * (F.logsigmoid(-wanted) + enough(-x))


class MODPO(Variant):
    """Multi-objective DPO, 2310.03708: a score that has several parts. The pairs are made by one of them alone (goal), and the others stand in the margin: a better answer
    that is also better in the rest has to lead by more, one that pays for it elsewhere by less. weight: the share of the goal in the whole score.
    -ln sigmoid((beta Delta - (1 - weight) x difference in the rest) / weight). The answers of a group are paired anew here, by the goal.
    scale: by which the rest is multiplied. The margin has to be on the scale of the labels, where sigmoid(difference) is the chance that a label says so. With
    scores from 0 to 1 as they are the other goal would hardly count."""
    needs, goal, weight, scale = ('ref', 'goals'), 'recall', 0.5, 1.0

    def rest(self, a):
        others = [x for name, x in a.goals.items() if name != self.goal]
        return self.scale * sum(others) / len(others)

    def pair(self, win, lose):
        return enough((self.beta * (win.gain - lose.gain) - (1 - self.weight) * (self.rest(win) - self.rest(lose))) / self.weight)

    def terms(self, group):
        order = sorted(group.answers, key=lambda a: -a.goals[self.goal])
        pairs = [(order[k], order[-1 - k]) for k in range(len(order) // 2)]
        return [self.pair(a, b) for a, b in pairs if a.goals[self.goal] > b.goals[self.goal]]


class SDPO(Variant):
    """Softmax-DPO, 2406.09215: one better answer against several worse ones at once: -ln of its share in the softmax of beta ln pi/pi_ref. The worse answer that
    has gained most gets the strongest push. With one worse answer it is DPO. Made for recommending one of many things, where all others are equally wrong. So
    answers whose score is less than `gap` below the best are left out here: they would be pushed down although they are as good. beta 1 is for titles of a few
    tokens."""
    needs, beta, gap = ('ref', 'score'), 1.0, 0.0

    def terms(self, group):
        best, *others = group.ranked()
        worse = [a for a in others if best.score - a.score > self.gap]
        return [-torch.stack([self.beta * a.gain for a in (best, *worse)]).log_softmax(0)[0]] if worse else []


class RRHF(Variant):
    """RRHF, 2304.05302: the model's own order of all answers to a question is to be that of the scores. For every two of them that are the wrong way round, the difference
    of their mean ln pi per token; none for those that are in order, and no margin. Plus the imitation of the best answer. No reference model.
    whole: the imitation is a sum over the tokens, as printed. Then for answers of 600 tokens it is 170 times as strong as the ranking, and nothing but
    imitation is left. False: a mean like the ranking; that is about what the authors' program does, which divides both by one length."""
    needs, imitate, whole, _idle = ('score',), 1.0, True, ('beta', 'follow', 'every')

    def terms(self, group):
        order = group.ranked()
        wrong = [F.relu(b.logp.mean() - a.logp.mean()) for k, a in enumerate(order) for b in order[k + 1:] if a.score > b.score]
        return [sum(wrong) - self.imitate * (order[0].logp.sum() if self.whole else order[0].logp.mean())]


class PRO(Variant):
    """Preference Ranking Optimization, 2306.17492: the best answer against all others, then the second best against the rest and so on: a softmax over the mean ln
    pi per token, each multiplied by the difference of the scores (one over the paper's temperature): a clearly worse answer is pushed harder. Plus imitate x
    (answers - 1)^2 x the imitation of the best answer, a sum over its tokens. No reference model.
    scale: by which the scores are multiplied first. The paper's come from a reward model, whose numbers usually go over several units. With a judge's, 0.1
    apart, and long answers the ranking would be a thousandth of the imitation."""
    needs, imitate, scale, _idle = ('score',), 0.05, 1.0, ('beta', 'follow', 'every')

    def terms(self, group):
        order, total = group.ranked(), 0.0
        for k, a in enumerate(order[:-1]):
            gaps = [self.scale * (a.score - b.score) for b in order[k + 1:]]
            x = torch.stack([max(gaps) * a.logp.mean(), *(g * b.logp.mean() for g, b in zip(gaps, order[k + 1:]))])
            total = total - x.log_softmax(0)[0]
        return [total - self.imitate * (len(order) - 1) ** 2 * order[0].logp.sum()]


class LiPO(Variant):
    """LiPO-lambda, 2402.01878: all pairs of a list with DPO's curve, but a pair counts as much as the order of the list would improve by exchanging the two: the
    difference of their gains 2^label - 1 times the difference of 1 / log2(1 + place), where place is the one the model gives them now. So what stands at the
    top counts most, and pairs with nearly equal labels hardly at all: good for a noisy judge.
    noise: the labels are how often an answer beats the others of its list if every score has an error of this size; so they fill the range from 0 to 1 as the
    paper's do, which come from a model that compares two answers. 0: the scores are the labels."""
    needs, beta, noise = ('ref', 'score'), 0.05, 0.0

    def labels(self, scores):
        if not self.noise:
            return scores
        return [sum((1 + math.erf((a - b) / (2 * self.noise))) / 2 for b in scores) / len(scores) for a in scores]

    def terms(self, group):
        s, labels = [self.beta * a.gain for a in group.answers], self.labels([a.score for a in group.answers])
        order = sorted(range(len(s)), key=lambda i: -s[i].item())
        place = {i: k + 1 for k, i in enumerate(order)}
        total = 0.0 * sum(s)
        for i, a in enumerate(labels):
            for j, b in enumerate(labels):
                if a > b:
                    total = total + abs(2 ** a - 2 ** b) * abs(1 / math.log2(1 + place[i]) - 1 / math.log2(1 + place[j])) * enough(s[i] - s[j])
        return [total]


# ---------------------------------------------------------------- who writes, and who is the reference

class SPIN(Curve):
    """Self-Play Fine-Tuning, 2401.01335: DPO's loss, but the better answer is a demonstration and the worse one is the model's own. Nobody judges anything. In rounds: new
    answers of the model, and the model of the last round as reference, until its answers cannot be told from the demonstrations. It cannot
    become better than those. If the reference writes the answers just before they are needed, follow = 1 and every = the steps of a round are all there is to it."""


class RSO(SLiC):
    """Statistical Rejection Sampling, 2309.06657: the pairs are not made of any answers but of such as the improved model would write: see rejection_sampling(). The loss
    is the normed hinge, or DPO's (hinge = False)."""
    normed, beta, hinge, _idle = True, 0.05, True, ('normed', 'margin', 'lam')

    def pair(self, win, lose):
        return super().pair(win, lose) if self.hinge else enough(self.beta * (win.gain - lose.gain))


class TRDPO(Curve):
    """TR-DPO, 2404.09656: DPO whose reference follows the model, or the training gets stuck: the further the model has gone, the harder it is held, and DPO then
    lowers the probability of everything. Hard: after `every` so many updates the reference becomes a copy. Soft (the paper: follow 0.6, every 1): it goes that
    share of the way after every update. Careful: nothing holds the model at its start any more. sDPO (2403.19270) is the hard form with a new part of the data
    after every copy."""
    beta, follow, every = 0.05, 1.0, 512


class StepDPO(Curve):
    """Step-DPO, 2406.18629: DPO's loss for one step of a solution: after a beginning that is right, the next right step against the first wrong one. The beginning
    belongs to the prompt, so nothing is learned about it. Needs somebody who finds the first mistake."""
    beta = 0.4


# ---------------------------------------------------------------- pairs of answers the model has just written

class OnlineDPO(Method):
    """Online DPO (OAIF, 2402.04792; online IPO, 2403.08635; 2312.11456 and 2405.07863 do the same in a few large rounds): in every step the model writes several
    answers to a question, a judge scores them, and one update of DPO is made from the pairs. So it never learns from texts it would not write any more, which
    is what offline DPO suffers from. best_worst: one pair per question, else all pairs. kind: dpo, ipo or slic (the hinge); the last two have the goal 1 /
    beta.

    For rl_algos.online's trainers. The gradient of a pair loss is a number for each answer times the gradient of its ln pi, and right after the writing that number is
    known: so prepare() turns the pairs into an advantage for every answer, and the update is an ordinary one. It belongs to the moment of the writing. A
    further pass goes on in the same direction and sees neither the brake of dpo nor the goal of the others, so they can have only one. The usual KL term has no
    place here: beta is the leash."""
    passes, needs = 1, ('ref_logp',)
    beta, best_worst, min_gap, kind = 0.1, True, 0.0, 'dpo'

    def __init__(self, **settings):
        super().__init__(**settings)
        if self.kind not in ('dpo', 'ipo', 'slic') or self.kind != 'dpo' and self.passes > 1 or self.kl:
            raise ValueError(f'online DPO: kind must be dpo, ipo or slic, passes 1 for the last two, and kl 0, not {self.kind}, {self.passes} and {self.kl}')

    def pairs(self, batch):
        out = []
        for group in by_question(batch):
            order = sorted(group, key=lambda s: -s.reward)
            some = [(order[0], order[-1])] if self.best_worst else [(a, b) for k, a in enumerate(order) for b in order[k + 1:]]
            out += [(a, b) for a, b in some if a.reward - b.reward > max(self.min_gap - 1e-9, 1e-9)]
        return out

    def pair_loss(self, x):
        """x = beta Delta."""
        return dict(dpo=enough, ipo=lambda x: (x - 1) ** 2, slic=lambda x: F.relu(1 - x))[self.kind](x)

    def prepare(self, batch):
        pairs = self.pairs(batch)
        if not pairs:
            return []
        gain = {id(s): torch.tensor((s.old_logp - s.ref_logp).sum().item(), requires_grad=True) for s in batch}
        torch.stack([self.pair_loss(self.beta * (gain[id(a)] - gain[id(b)])) for a, b in pairs]).mean().backward()
        learning = [s for s in batch if gain[id(s)].grad is not None]
        for s in learning:
            s.adv, s.share = -gain[id(s)].grad.to(s.old_logp), 1.0  # how much its ln pi is to rise: that of the better one of a pair up, that of the worse one down
        return learning

    def gain(self, s, logp):
        return s.adv * logp


# ---------------------------------------------------------------- the five older ones with the same interface, to compare with

class DPO(Curve):
    """DPO, 2305.18290"""


class IPO(Variant):
    """IPO, 2310.12036"""
    tau, _idle = 0.1, ('beta',)

    def pair(self, win, lose):
        return preference.ipo(win.logp, lose.logp, win.ref, lose.ref, tau=self.tau)


class SimPO(Variant):
    """SimPO, 2405.14734"""
    needs, beta, gamma, _idle = (), 2.0, 1.0, ('follow', 'every')

    def pair(self, win, lose):
        return preference.simpo(win.logp, lose.logp, beta=self.beta, gamma=self.gamma)


class ORPO(Variant):
    """ORPO, 2403.07691"""
    needs, lam, _idle = (), 0.1, ('beta', 'follow', 'every')

    def pair(self, win, lose):
        return preference.orpo(win.logp, lose.logp, lam=self.lam)


class KTO(Variant):
    """KTO, 2402.01306, with 0 as its reference point. A trainer that can also put answers behind other questions uses preference.reference_point."""

    def pair(self, win, lose):
        zero = torch.zeros((), device=win.logp.device)
        return (preference.kto(win.logp, win.ref, True, zero, beta=self.beta) + preference.kto(lose.logp, lose.ref, False, zero, beta=self.beta)) / 2


OLDER = dict(dpo=DPO, ipo=IPO, simpo=SimPO, orpo=ORPO, kto=KTO)
DPO_VARIANTS = dict(slic=SLiC, gpo=GPO, fdpo=FDPO, cdpo=CDPO, robust_dpo=RobustDPO, udpo=UDPO, exo=EXO, discopop=DiscoPOP, aot=AOT, beta_dpo=BetaDPO,
                    group_dpo=GroupRobust,
                    irpo=IRPO, dpop=DPOP, cpo=CPO, mpo=MPO, sppo=SPPO, nca=NCA, bco=BCO, apo=APO, npo=NPO,
                    rdpo=RDPO, lndpo=LNDPO, lddpo=LDDPO, tdpo=TDPO, wpo=WPO,
                    odpo=ODPO, rpo=RPO, modpo=MODPO, sdpo_softmax=SDPO, rrhf=RRHF, pro=PRO, lipo=LiPO,
                    spin=SPIN, rso=RSO, trdpo=TRDPO, step_dpo=StepDPO)
