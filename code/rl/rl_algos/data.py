"""What a model learns from when it is not simply its own answers with their true scores:
  STaR, rejection sampling   right answers are picked out and become demonstrations for supervised learning
  TTRL                       nobody knows the right result, the majority of the answers stands in for it
  LUFFY                      answers of a stronger model stand in the group next to the student's own
  DAPO's other half          a penalty for answers near the length limit, and asking until enough questions are of use

Nothing here needs a model: where answers have to be written or checked, the trainer passes a function that does it."""
from collections import Counter

import torch

from .online import DrGRPO, Method, Sample, by_question, ratio, token_mean


def foreign(question, score, length):
    """An answer the student has not written itself. How likely its writer found each token is unknown and taken as 1 (LUFFY, sec. 3.1), so the
    ratio pi / pi_old of a token is the student's own probability. With the student's probability as old_logp the ratio would be 1, a lie."""
    return Sample(question, score, torch.zeros(length), extra=dict(foreign=True))


# ---------------------------------------------------------------- 21 STaR, 15 rejection sampling: right answers become demonstrations

class SFT(Method):
    """Supervised learning: every token of the given answers becomes likelier, all of them counting the same. Scores are not looked at: who made the
    batch has already chosen."""
    passes = 1

    def prepare(self, batch):
        token_mean(batch)
        return batch

    def gain(self, s, logp):
        return logp


def star_round(questions, write, right, hint=None):
    """STaR, algorithm 1, lines 3 to 6: the demonstrations of one round, as (question, answer) pairs in two lists. First the answers the model got
    right by itself. Then, for the questions it failed, what it writes when the prompt gives the result away, if that is right (rationalisation).
    The hint does not stand in the pair: the model is to learn the answer as if it had found it alone. Without `hint`: algorithm 2.
      write(prompts) -> answers      right(question, answer) -> bool      hint(question) -> prompt
    After every round the paper starts the training from the original model again, with 20% more steps than in the round before. It takes the
    likeliest answers (greedy): among sampled ones more are right by luck, with wrong steps, and those teach badly. The model has to understand
    the hint. The toy model does not understand the mere result as one: it then finds a few right results, all of them with wrong steps."""
    answers = write(questions)
    marks = [right(q, a) for q, a in zip(questions, answers)]
    solved = [(q, a) for q, a, good in zip(questions, answers, marks) if good]
    failed = [q for q, good in zip(questions, marks) if not good]
    again = write([hint(q) for q in failed]) if hint and failed else []
    return solved, [(q, a) for q, a in zip(failed, again) if right(q, a)]


def best_answers(batch, least, keep=1):
    """Rejection sampling, as before DeepSeek-R1's second supervised round (handbook, chapter 15): of the answers to a question the `keep` best, if
    they score at least `least`. They teach a model that starts from the base again. It gets the text, not the weights of the model that wrote it."""
    return [s for group in by_question(batch) for s in sorted(group, key=lambda s: -s.reward)[:keep] if s.reward >= least]


# ---------------------------------------------------------------- 21 TTRL: scores without knowing the right result

def vote(results):
    """TTRL, eq. 3 and 4: the most frequent result of a question stands in for the right one. An answer with this result scores 1, any other 0, and a
    method of online.py learns from that. Equal results have to be equal objects, 0.5 and 1/2 the same number. None, no result, has no vote.
    The more votes the better: the paper lets 64 answers vote and trains on 32 of them. But what most answers get wrong becomes the rule.
    Returns the scores and the elected result."""
    votes = Counter(r for r in results if r is not None)
    elected = max(votes, key=votes.get, default=None)  # of several that are equally frequent the first
    return [float(r is not None and r == elected) for r in results], elected


# ---------------------------------------------------------------- 20 LUFFY: another model's answers in the group

class LUFFY(DrGRPO):
    """LUFFY, eq. 4 to 6: foreign answers, see foreign(), are compared with the student's own in one group. As long as the student fails they are far
    above the average and pull; once it succeeds, they fade. A foreign token counts with f(pi) = pi / (pi + gamma), unclipped, which gives more
    weight than pi itself to tokens the student finds unlikely, and less to those it would write anyway. Own answers as usual.
    As in all experiments of the paper (sec. 4) without the std and with a constant length, which eq. 4 and 5 still have. Its best run does not
    clip the own answers either (sec. E.1: lo=0, hi=inf); with 4 passes over every batch that learned more slowly in the toy world.
    Not here: the paper also rewards the model's entropy, with a weight of 0.01."""
    gamma = 0.1  # None: f(pi) = pi, Mixed-Policy GRPO (eq. 5)

    def gain(self, s, logp):
        if not s.extra.get('foreign'):
            return super().gain(s, logp)
        x = ratio(s, logp)
        return (x if self.gamma is None else x / (x + self.gamma)) * s.adv


# ---------------------------------------------------------------- 07 DAPO: its two parts outside of the loss

def overlong_penalty(length, max_length, buffer, factor=1.0):
    """DAPO, eq. 13, to be added to the score: 0 up to max_length - buffer tokens, from there in a straight line down to -factor at max_length. In the
    paper 20480, 4096 and 1, with 1 for a right answer. It only teaches something where the answers to one question differ in length."""
    return factor * max(-1.0, min(0.0, (max_length - buffer - length) / buffer))


def dynamic_sampling(ask, informative, wanted, most):
    """DAPO, eq. 11 and algorithm 1, lines 2 to 8: goes on asking until `wanted` questions have answers with different scores. ask(n), with n the
    number still missing, returns the scored answers to at least one new question; it may ask more at once to save time (the paper asks a whole
    batch), what is left over is wasted. informative is DAPO.informative, which says whether a group is of use. After `most` questions it gives
    up, since a model that solves everything would keep it busy for ever.
    Returns the batch and its price: how many questions were asked, and how many answers and tokens were written for nothing."""
    batch, kept, price = [], 0, dict(asked=0, answers_wasted=0, tokens_wasted=0)
    while kept < wanted and price['asked'] < most:
        for group in by_question(ask(wanted - kept)):
            price['asked'] += 1
            if kept < wanted and informative(group):
                for s in group:
                    s.question = kept  # ask() may count its questions from 0 every time
                batch += group
                kept += 1
            else:
                price['answers_wasted'] += len(group)
                price['tokens_wasted'] += sum(s.length for s in group)
    return batch, price
