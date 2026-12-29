"""Choosing answers by their scores. Without torch: meeting/offline_data.py runs before that is installed."""
import math


def rejection_sampling(scores, count, beta, chance):
    """RSO, algorithm 1: which of the answers are kept, as places in the order in which they were accepted. An answer is accepted with exp((score - best) / beta),
    where best is the highest score of those that are not accepted yet, and there are as many rounds as it takes. So a small beta keeps the best ones, a large
    one any. chance(): a new number between 0 and 1."""
    left, accepted = list(range(len(scores))), []
    while len(accepted) < min(count, len(scores)):
        best, taken = max(scores[i] for i in left), []
        for i in left:
            if chance() < math.exp((scores[i] - best) / beta):
                taken.append(i)
                if len(accepted) + len(taken) == count:
                    break
        accepted += taken
        left = [i for i in left if i not in taken]
    return accepted
