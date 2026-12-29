"""PPO. A second model, the critic, predicts before every token how many points the answer will still bring. A token's advantage is what then came
out better than predicted, so the tokens of one answer can be judged differently, and one answer per question is enough."""
import torch

from rl_algos.online import ReinforcePP


def to_go(x, decay=1.0):
    """For every position the sum of its own value and all later ones, where each step further away counts `decay` times as much."""
    total, out = 0.0, []
    for v in reversed(x.tolist()):
        total = v + decay * total
        out.append(total)
    return x.new_tensor(out[::-1])


def gae(reward, values, gamma=1.0, lam=0.95):
    """Generalised advantage estimation, eq. 16 of 1506.02438: A_t = sum over l of (gamma lam)^l delta_t+l, where delta_t = r_t + gamma V_t+1 - V_t
    is the surprise at one token. values: the critic's estimate before each token; after the last one it is 0, the answer is over.
    lam=0 (eq. 17) believes the critic, lam=1 (eq. 18) only the real result; the paper finds the best values between 0.9 and 0.99."""
    after = torch.cat([values[1:], values.new_zeros(1)])
    return to_go(reward + gamma * after - values, gamma * lam)


class PPO(ReinforcePP):
    """PPO, 1707.06347 eq. 7: the clipped ratio times the GAE advantage, standardised over the tokens of the batch. That is REINFORCE++ with a critic,
    and with a critic that always says 0 and lam=1 it is REINFORCE++ exactly. gamma is 1: a discount would pay for short answers.
    The rewards are token_reward if it is filled in (a reward after every step: Math-Shepherd's step-by-step PPO, 2312.08935 sec. 3.5), else the
    answer's score on its last token. kl: InstructGPT's penalty inside the reward, r_t - kl x ln pi_old/pi_ref (eq. 2 of 2402.03300)."""
    needs = ('values',)
    gamma, lam = 1.0, 0.95

    def returns(self, batch):
        """The advantages before they are standardised. Leaves in extra['target'] what the critic should have said."""
        out = []
        for s in batch:
            r = s.token_reward
            if r is None:
                r = torch.zeros_like(s.old_logp)
                r[-1] = s.reward
            if self.kl:
                r = r - self.kl * (s.old_logp - s.ref_logp)
            out.append(gae(r, s.values, self.gamma, self.lam))
            s.extra['target'] = out[-1] + s.values
        return out


def value_loss(s, values):
    """The critic's share for one answer: half the squared error of its current estimates, averaged over the tokens of the batch. Not clipped, like
    eq. 28 of the GAE paper; the target V_old + A is the one of its footnote 2. The advantages have to come from the critic as it was before this
    update (sec. 6.1), so prepare comes first."""
    return ((values - s.extra['target']) ** 2).sum() * s.share / 2


CRITIC = dict(ppo=PPO)
