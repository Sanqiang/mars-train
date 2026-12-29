"""The discriminator of GAD (rl_algos.opd_words): a second copy of the 2B model that gives one number for a whole summary, high for the teacher's."""
import torch

from rl_algos.opd_words import discriminator_loss
from rl_extra import Companion
from rl_update import accumulate, end_states, frozen_scores, take_step


class Discriminator(Companion):
    """It learns in every step from the same summaries as the student, a moment later: the student's scores are from before.

    lr: five times the student's. The paper takes the same for both, but first lets both learn for 800 steps with 2,048 summaries each. alone: so many
    steps of a run only it learns, warmup: in so many after that the student learns from the teacher's texts as they are (cross-entropy). In our tests only
    this second part helped, so it is the longest: of 200 steps 60 are left for the discriminator's scores."""
    lr, alone, warmup = 5e-6, 20, 120

    def __init__(self, model, make_optimizer, **settings):
        head = model.lm_head
        model.value = torch.nn.Linear(head.in_features, 1, device=head.weight.device, dtype=torch.float32)
        torch.nn.init.zeros_(model.value.weight)
        torch.nn.init.zeros_(model.value.bias)
        super().__init__(model, make_optimizer, **settings)

    @staticmethod
    def read(model, sequences, prompt_len):
        return list(model.value(end_states(model, sequences).float())[:, 0].split(1))

    def scores(self, groups, limit, token_budget):
        """Its numbers for the summaries of every meeting. groups: [(prompt length, [token ids])]. One tensor per meeting."""
        return [torch.cat([x.reshape(1) for x in frozen_scores(self.model, seq, n, limit, token_budget, self.read)]) for n, seq in groups]

    def learn(self, own, theirs, mine, wise, limit, token_budget):
        """One step on all pairs. own, theirs: samples of the student's summaries and of the teacher's, the latter one per meeting; mine, wise: its numbers for
        them, per meeting. The loss joins the two, but its gradient is a factor for each number, and that is all accumulate() needs."""
        factors, value = {}, 0.0
        for i, (a, b) in enumerate(zip(mine, wise)):
            a, b = a.clone().requires_grad_(), b.clone().requires_grad_()
            loss = discriminator_loss(b, a) / len(mine)
            loss.backward()
            value += loss.item()
            factors[i] = a.grad, b.grad
        for s in own:
            s.extra['pull'] = factors[s.question][0][s.extra['number']]
        for s in theirs:
            s.extra['pull'] = factors[s.question][1][0]
        accumulate(self.model, self.optimizer, [*own, *theirs], lambda s, x: s.extra['pull'] * x.sum(), limit, token_budget, self.read)
        if take_step(self.model, self.optimizer) is None:
            print('[Train] the gradient of the discriminator is not finite, no update of it from this batch', flush=True)
        pairs = torch.cat([b > a for a, b in zip(mine, wise)]).float()
        spread = torch.stack([a.std(unbiased=False) for a in mine]).mean().item()  # against GAD.std_floor: far below it the student hardly learns from them
        return dict(discriminator_loss=value, discriminator_right=pairs.mean().item(), discriminator_spread=spread)
