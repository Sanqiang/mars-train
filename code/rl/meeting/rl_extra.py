"""What four of the methods need besides the policy and the reference model.

  PPO     a critic, which says before every token how many points the summary will still bring
  PRIME   a reward model, which learns from the judge's scores of whole summaries what every single token has contributed
  LUFFY   the human reference summaries, each scored once by the judge
  RLHF    a reward model that was taught the judge's order beforehand (train_offline.py) and scores the summaries in its place

The critic and PRIME's reward model are a second copy of the 2B model with an optimizer of its own. They learn next to the policy, from the same
batches, and stand in the same checkpoint. RLHF's reward model does not learn any more."""
import asyncio
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

import mixed_keyfacts as keyfacts
from hallucination_reward import RewardResult, Unfinished, unfinished_result
from mixed_b2 import STOPPING
from rl_algos.critic import value_loss
from rl_algos.data import foreign
from rl_algos.online import by_question, portions
from rl_algos.process import implicit_reward, prm_loss
from rl_store import LocalStore
from rl_update import accumulate, answer_states, end_states, frozen_scores, take_step, token_scores


# ---------------------------------------------------------------- PPO and PRIME: a second model

class Companion:
    """The common part. A subclass says what the model reads off a summary (read), what the method gets of it (fill), what a summary teaches it
    (loss) and how well it had foreseen the scores of a batch (foresight)."""
    lr = 1e-6
    warmup = 0  # it learns alone from so many batches before the policy moves
    read = staticmethod(token_scores)

    def __init__(self, model, make_optimizer, **settings):
        for name, value in settings.items():
            if not hasattr(type(self), name):
                raise TypeError(f'{type(self).__name__} has no setting {name}')
            setattr(self, name, value)
        self.model, self.optimizer = model, make_optimizer(model, self.lr)

    def state(self):
        """What a restart needs. The tensors are those in use: copy them before the next step."""
        return dict(model=dict(self.model.named_parameters()), optimizer=self.optimizer.state_dict())

    @torch.no_grad()
    def load(self, saved):
        for name, p in self.model.named_parameters():
            p.copy_(saved['model'][name])
        self.optimizer.load_state_dict(saved['optimizer'])

    def learn(self, samples, passes, limit, token_budget, parts=1):
        """So many passes over the batch, with a step after each part. Returns the numbers for the log, from before it learned from what they are about."""
        out, cut = {**self.foresight(samples), 'companion_loss': 0.0}, portions(samples, parts)
        for number in range(passes * len(cut)):
            some, factor = cut[number % len(cut)]
            loss, _, limit = accumulate(self.model, self.optimizer, some, lambda s, x: self.loss(s, x, len(samples)) * factor, limit, token_budget, self.read)
            if number < len(cut):
                out['companion_loss'] += loss / factor
            if take_step(self.model, self.optimizer) is None:
                print(f'[Train] the gradient of the {type(self).__name__} is not finite, no update of it from this batch', flush=True)
                out['companion_not_finite'] = 1
                break
        return out


class Critic(Companion):
    """PPO's critic: one number per position from the last hidden state. It says 0 at first; until it knows better, PPO is REINFORCE++.

    lr: twenty times the policy's. It starts from nothing, and its errors cannot spoil the policy's weights.
    warmup: until it can tell an easy meeting from a hard one, every summary of an easy one looks like a success. While the policy rests it makes
    2 passes over a batch in 4 parts, 80 steps in 10 batches. An estimate: one step moves its answer by about 0.02, and the scores lie around 0.5, so
    25 steps are for the level alone. 10 batches are 2% of a run."""
    lr, warmup = 1e-5, 10

    def __init__(self, model, make_optimizer, **settings):
        head = model.lm_head
        model.value = torch.nn.Linear(head.in_features, 1, device=head.weight.device, dtype=torch.float32)
        torch.nn.init.zeros_(model.value.weight)
        torch.nn.init.zeros_(model.value.bias)
        super().__init__(model, make_optimizer, **settings)

    @staticmethod
    def read(model, sequences, prompt_len):
        states, lengths = answer_states(model, sequences, prompt_len)
        return model.value(states.float())[:, 0].split(lengths)

    def fill(self, s, x):
        s.values = x

    def loss(self, s, x, n):
        return value_loss(s, x)

    def foresight(self, samples):
        """critic_explained: how much of the differences between the real results it has foreseen. 1 all, 0 nothing, below 0 worse than one number
        for everything."""
        real, said = torch.cat([s.extra['target'] for s in samples]), torch.cat([s.values for s in samples])
        return dict(critic_explained=(1 - (real - said).var() / real.var()).item())


class RewardModel(Companion):
    """PRIME's implicit reward model (rl_algos.process). It starts as a copy of the reference model, so all its rewards are 0 at first. What it is to
    predict is the judge's score itself, a number between 0 and 1, where the paper has right or wrong.

    lr: twice the policy's, as in the paper, whose 1e-6 and 5e-7 are also the numbers here. beta: the paper's, for answers of a thousand tokens; these
    have 300 to 1,500."""
    lr, beta = 1e-6, 0.05

    def fill(self, s, x):
        s.token_reward = implicit_reward(x, s.ref_logp, self.beta)

    def loss(self, s, x, n):
        return prm_loss(x, s.ref_logp, s.reward, self.beta) / n

    def foresight(self, samples):
        """prm_order: how often it gives the better of two summaries of one meeting more per token, which is what PRIME compares. 0.5 is guessing."""
        pairs = [(a.token_reward.mean() - b.token_reward.mean()).item() * (a.reward - b.reward)
                 for group in by_question(samples) for a, b in combinations(group, 2) if a.reward != b.reward]
        return dict(prm_order=sum((x > 0) + (x == 0) / 2 for x in pairs) / max(1, len(pairs)))


# ---------------------------------------------------------------- LUFFY: the summaries people have written

def reference_scores(scorer, meetings, path, together=128):
    """The judge's score of every human reference summary, or None where there is no summary or no score. meetings: [(transcript, summary or None)].
    Every summary is judged once, by two requests. The scores are kept in `path`, which later starts and other runs with the same reward read."""
    name = lambda pair: hashlib.sha256('\n'.join(pair).encode()).hexdigest()
    known = {row['id']: row['score'] for row in keyfacts._rows(path)}
    todo = [pair for pair in meetings if pair[1] and name(pair) not in known]
    print(f'[References] {sum(bool(x) for _, x in meetings)} human summaries, {len(todo)} of them to be judged', flush=True)
    delay, tries = 30, Counter()
    while todo:
        part, todo = todo[:together], todo[together:]
        lost = []
        for pair, result in zip(part, asyncio.run(scorer.score_batch(part))):
            if result.parse_ok or result.permanent or tries[pair] == 2:
                known[name(pair)] = result.reward if result.parse_ok else None
                keyfacts._append(path, dict(id=name(pair), score=known[name(pair)]))
            else:
                lost.append(pair)
        todo += lost
        if len(lost) == len(part):  # the judge is offline,
            if scorer.works():  # or it is not and never manages these summaries: do not wait for them forever
                tries.update(lost)
            print(f'[References] no score at the moment, asking again in {delay}s', flush=True)
            STOPPING.wait(delay)
            delay = min(600, delay * 2)
    return [known[name(pair)] if pair[1] else None for pair in meetings]


def with_reference(group, ids, score):
    """The summaries of one meeting and the human one (token ids with the prompt, score) as a foreign answer, if it is better than they are on
    average. The paper's foreign answers are all right ones; one below the average would only push the policy away from how people write."""
    own = group[0]
    if score is None or score <= sum(s.reward for s in group) / len(group):
        return group
    human = foreign(own.question, score, ids.size(1) - own.extra['prompt'])
    human.old_logp = human.old_logp.to(own.old_logp)
    human.extra.update(ids=ids, prompt=own.extra['prompt'])
    return [*group, human]


# ---------------------------------------------------------------- RLHF: a trained reward model in the judge's place

SCALE = 'reward_scale.json'  # in the checkpoint of a reward model, written by its exam: how its number becomes a score of the judge


def best_reward_model(run):
    """The checkpoint of a run of `run_offline.sh reward_model` that did best in its exam. None: there is no such run, or it has not had its last exam.
    Until then a better checkpoint can take the place of this one on the disk, and a run that has learned from it could never go on."""
    note, scores = Path(run) / 'settings.json', LocalStore(run).scores()
    if not note.is_file() or scores.get(json.loads(note.read_text(encoding='utf-8'))['steps']) is None:
        return None
    best = max((step for step in LocalStore(run).steps() if scores.get(step) is not None), key=lambda step: (scores[step], step))
    return Path(run) / f'step_{best}'


class OwnJudge:
    """The second half of RLHF: the reward model scores the summaries the policy learns from, and nobody is paid for it. The judge only scores the
    validations. They also show when the policy has found out how to please the reward model without writing better: reward/mean goes on rising and
    validation/reward falls. Whether this works is decided before it begins, by the exam of the reward model. In the small world of the rehearsal the
    judge's score rose from 0.45 to 0.59 and 0.70 with two that knew 90 and 88% of the pairs (0.84 with the judge himself), and did not rise with one that
    knew 82% by counting empty phrases.

    It has learned the judge's part of the reward (offline_data.same_step). The other part needs no model and stays as it was: the length factor, and 0
    for an output that was cut off. Its number has no unit; a line that was fitted to the judge's scores makes one of them out of it. So the length
    factor and the charts mean what they mean with the judge. The floor of the std does not quite: the line leaves of the differences only what the
    model really knows, about half with an exam of 0.75, and so nearly every meeting is below the floor. The weaker the model, the less its scores pull.

    It stands in the place of mixed_prewarm.TrainingJudge, but it works after the writing instead of next to it: both need the GPU."""
    warms = ()

    def __init__(self, folder, model, tokenizer, limit, token_budget):
        self.model, self.tokenizer, self.limit, self.token_budget = model, tokenizer, limit, token_budget
        scale = json.loads((Path(folder) / SCALE).read_text())
        self.slope, self.offset = scale['slope'], scale['offset']
        state = torch.load(str(Path(folder) / 'trainer_state.pt'), map_location='cpu', weights_only=True, mmap=True)  # 6 GB, of which 8 kB are read
        self.head = state['optimizer']['head'].clone().to(next(model.parameters()).device)

    def batch(self, transcripts, prompts):
        self.transcripts, self.prompts, self.texts, self.wall_s = transcripts, prompts, {}, 0.0
        return self

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        pass

    def release(self, index, texts):
        self.texts[index] = texts

    def result(self):
        """The scores of all summaries in their order. A meeting with fewer than 2 outputs has none, as with the judge."""
        began = perf_counter()
        out = [r for i, given in enumerate(zip(self.transcripts, self.prompts)) if len(self.texts[i]) >= 2 for r in self.meeting(*given, self.texts[i])]
        self.wall_s = perf_counter() - began
        return out

    def meeting(self, transcript, prompt, texts):
        """Every summary is read as in its training (train_offline.encode): behind the prompt, closed with the end token.

        No score is above 1. But the model was only taught the differences inside a meeting, not how high a meeting lies, and so it can put the best
        summaries of one above that. Then all of the meeting come down: cut off at 1 one by one, they would be equal, and GRPO could not tell them apart."""
        end = torch.tensor([[self.tokenizer.eos_token_id]])
        ids = [torch.cat((prompt, torch.cat((self.tokenizer(str(x), add_special_tokens=False, return_tensors='pt')['input_ids'], end), 1).to(prompt.device)), 1)
               for x in texts if not isinstance(x, Unfinished)]
        numbers = [x.item() for x in frozen_scores(self.model, ids, prompt.size(1), self.limit, self.token_budget, self.read)] if ids else []
        above, numbers = max([0.0, *(self.slope * x + self.offset - 1 for x in numbers)]), iter(numbers)
        return [unfinished_result(transcript, x) if isinstance(x, Unfinished) else self.score(transcript, x, next(numbers), above) for x in texts]

    def read(self, model, sequences, prompt_len):
        return F.linear(end_states(model, sequences).float(), self.head)

    def score(self, transcript, summary, number, above=0.0):
        quality = min(1.0, max(0.0, self.slope * number + self.offset - above))
        factor, length, budget = keyfacts.length_check(summary, transcript)
        return RewardResult(reward=quality * factor, faithfulness_rate=0.0, num_claims=0, num_unsupported=0, num_contradicted=0, claims=[], parse_ok=True,
                            raw_response=f'{number:.4f}', length=length, budget=budget, length_factor=factor, quality=quality)


CHARTS = (  # as rl_update.CHARTS
    ('algo/companion_loss', 'algo/companion_loss', 'loss of the critic (PPO) or the reward model (PRIME) on a batch it has not learned from yet'),
    ('algo/critic_explained', 'algo/critic_explained', 'PPO: how much of the differences between the results the critic had foreseen. 1: all'),
    ('algo/prm_order', 'algo/prm_order', 'PRIME: how often the reward model finds the better of two summaries of a meeting. 0.5 is guessing'),
    ('algo/references', 'algo/references', "LUFFY: meetings in which the human summary was better than the model's own on average, and was learned from"),
    ('algo/foreign_probability', 'algo/foreign_probability', 'LUFFY: how likely the policy finds a token of these human summaries'),
)
