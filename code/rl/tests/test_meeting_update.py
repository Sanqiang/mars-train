#!/usr/bin/env python3
"""The update step of the real trainer (meeting/rl_update.py) and its second models (rl_extra.py), on the processor with a small stand-in for the
language model. The trainer as a whole: rehearse_online.py.
  python tests/test_meeting_update.py"""
import copy, json, os, sys, tempfile, types
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'meeting')]
os.environ.update(RL_ALGO='grpo', PYTORCH_ENABLE_MPS_FALLBACK='1')
for name in ('botocore', 'botocore.exceptions'):  # not installed here, and not used by what is tested
    sys.modules[name] = types.ModuleType(name)
for name in ('ClientError SSLError ConnectionClosedError ReadTimeoutError EndpointConnectionError ResponseStreamingError ConnectTimeoutError '
             'IncompleteReadError').split():
    setattr(sys.modules['botocore.exceptions'], name, type(name, (Exception,), {}))
sys.modules['openai'] = types.ModuleType('openai')
sys.modules['openai'].AsyncOpenAI = sys.modules['openai'].APIConnectionError = type('Unused', (Exception,), {})
import torch
import torch.nn as nn
import torch.nn.functional as F
import mixed_coverage as coverage
import mixed_metrics as diag
import rl_extra as X
import rl_update as U
from hallucination_reward import RewardResult, Unfinished
from rl_algos.critic import PPO
from rl_algos.data import LUFFY
from rl_algos.dpo import OnlineDPO
from rl_algos.explore import EXPLORE
from rl_algos.online import ONLINE, GRPO, ReinforcePP, by_question
from rl_algos.process import PRIME

torch.set_num_threads(2)
METHODS = {**ONLINE, **EXPLORE, 'ppo': PPO, 'prime': PRIME, 'luffy': LUFFY, 'online_dpo': OnlineDPO}
failures = 0


def check(name, good, detail=''):
    global failures
    failures += not good
    print(('PASS ' if good else 'FAIL ') + name + ('' if good else f' :: {detail}'))


class Tiny(nn.Module):
    """Has what the trainer uses of a language model: .model(input_ids=...).last_hidden_state and .lm_head. Every position sees its own word and the
    average of all so far."""

    def __init__(self, words=50, d=16):
        super().__init__()
        self.embed, self.mix, self.lm_head = nn.Embedding(words, d), nn.Linear(2 * d, d), nn.Linear(d, words)

    def model(self, input_ids, use_cache):
        x = self.embed(input_ids)
        so_far = x.cumsum(1) / torch.arange(1, x.size(1) + 1, device=x.device)[:, None]
        return types.SimpleNamespace(last_hidden_state=torch.tanh(self.mix(torch.cat((x, so_far), -1))))


torch.manual_seed(0)
policy, reference = Tiny(), Tiny()


def meeting(prompt, lengths, rewards):
    head = torch.randint(0, 50, (1, prompt))
    sequences = [torch.cat((head, torch.randint(0, 50, (1, n))), 1) for n in lengths]
    return dict(sequences=sequences, prompt_len=prompt, rewards=rewards, human=torch.cat((head, torch.randint(0, 50, (1, 6))), 1))


GROUPS = [meeting(7, [5, 9, 3, 6], [0.9, 0.2, 0.5, 0.4]), meeting(4, [8, 2, 7, 4], [0.1, 0.3, 0.8, 0.8]), meeting(5, [4, 4], [0.6, 0.1])]


def second(name, device='cpu', **settings):
    """The critic or the reward model of a method, None for the others. With plain SGD, so that a test sees the gradient in the weights."""
    kind = dict(ppo=X.Critic, prime=X.RewardModel).get(name)
    return kind and kind(copy.deepcopy(reference).to(device), lambda model, lr: torch.optim.SGD(model.parameters(), lr=lr), **settings)


def samples(method, model=policy, helper=None, groups=GROUPS, limit=2, device='cpu'):
    """One batch as the trainer puts it together, ready to learn from. helper: the second model."""
    read = lambda who, g, **more: U.frozen_scores(who, [x.to(device) for x in g['sequences']], g['prompt_len'], limit, 10 ** 6, **more)
    batch, ref = [], reference.to(device)
    for n, g in enumerate(groups):
        old = read(model, g, entropy='entropy' in method.needs)
        group = U.summaries(n, g['prompt_len'], [x.to(device) for x in g['sequences']], g['rewards'], old, read(ref, g))
        if helper:
            for s, x in zip(group, read(helper.model, g, read=helper.read)):
                helper.fill(s, x)
        if isinstance(method, LUFFY):
            group = X.with_reference(group, g['human'].to(device), 0.7)
        batch += group
    reference.to('cpu')
    return method.prepare(batch)


def make(name):
    """The method with settings that do something in a batch this small."""
    own = dict(luffy=dict(kl=0, max_length=6), dr_grpo=dict(max_length=6), clip_cov=dict(part=0.1, low=0.0), kl_cov=dict(part=0.1),
               online_dpo=dict(kl=0, best_worst=False, passes=2))  # all pairs, so that every summary is in one
    return METHODS[name](**{'kl': 0.01, **own.get(name, {})})


class Catch:
    """An optimizer that changes nothing and keeps the first gradient."""

    def __init__(self, model):
        self.model, self.caught = model, {}

    def zero_grad(self, set_to_none=True):
        for x in self.model.parameters():
            x.grad = None

    def step(self):
        self.caught = self.caught or {n: x.grad.clone() for n, x in self.model.named_parameters() if x.grad is not None}


def gradients(batch, loss, limit, budget=10 ** 6, model=policy, read=U.token_scores):
    p = copy.deepcopy(model)
    U.accumulate(p, opt := Catch(p), batch, loss, limit, budget, read)
    opt.step()
    return opt.caught


same = lambda a, b, tol=1e-6: a.keys() == b.keys() and max(float((a[k] - b[k]).abs().max()) for k in a) <= tol

# ---- the same scores, the same GRPO update and the same numbers for the log as the trainer that has been used until now
source = (ROOT.parent / 'baseline-mixed-v2r1' / 'train_grpo_full.py').read_text(encoding='utf-8')
begin, end = source.index('def batched_logprobs('), source.index('class EarlyUpdate:')
old = dict(torch=torch, F=F, THINK_BUDGET=0, THINK_END=None, TRAIN_TOKEN_BUDGET=10 ** 6, CLIP_EPS=0.2, KL_BETA=0.01, ADV_STD_FLOOR=0.05, diag=diag)
exec(compile('from __future__ import annotations\n' + source[begin:end], 'v2r1', 'exec'), old)
for g in GROUPS:
    a, b = old['batched_logprobs'](policy, g['sequences'], g['prompt_len']), U.token_scores(policy, g['sequences'], g['prompt_len'])
    check('token scores as in v2r1', all(torch.equal(x[0], y) for x, y in zip(a, b)))
batch = samples(GRPO(std_floor=0.05, kl=0.01, passes=1))
drawn = {id(s.extra['ids']): s.old_logp + 0.01 * torch.randn(s.length) for s in batch}  # what the sampler says it drew them with
tracker = lambda: types.SimpleNamespace(behavior=dict(drawn), counts=Counter(), extra={}, opt={})
diag.active.set(before := tracker())
p, groups = copy.deepcopy(policy), []
for group in by_question(batch):
    r = torch.tensor([s.reward for s in group])
    groups.append(([s.extra['ids'] for s in group], group[0].extra['prompt'], [s.ref_logp[None] for s in group],
                   old['scaled_advantages'](r, r.mean(), r.std(unbiased=False))))
loss, kl = old['backward_groups'](p, groups, True, 2)
diag.active.set(None)
want, biggest = {n: x.grad for n, x in p.named_parameters()}, max(float(x.grad.abs().max()) for x in p.parameters())
got = gradients(batch, GRPO(std_floor=0.05, kl=0.01).loss, 2)
check('GRPO with one pass is the update of v2r1', same(got, want, 2e-3 * biggest), (biggest, {k: float((got[k] - want[k]).abs().max()) for k in got}))
trainer = (ROOT / 'meeting' / 'train_rl.py').read_text(encoding='utf-8')
new = dict(diag=diag, torch=torch, by_question=by_question)
exec(trainer[trainer.index('def writer_numbers('):trainer.index('def foreign_answer(')], new)
mean, largest = new['writer_numbers'](batch, after := tracker())
check('train/kl and the largest KL of a token as in v2r1', abs(mean - kl) < 1e-6 and abs(largest - before.opt['max_token_kl']) < 1e-5,
      (mean, kl, largest, before.opt))
other = {k: (v, after.extra.get(k)) for k, v in before.extra.items() if not abs(v - after.extra.get(k, 9)) < 2e-3}
check('and all its other numbers about the policy',
      before.extra.keys() == after.extra.keys() and 'sampling/approx_entropy' in after.extra and not other, other)
out = U.update(copy.deepcopy(policy), Catch(policy), GRPO(std_floor=0.05, kl=0.01, passes=1), batch, 2, 10 ** 6)
check('the loss of the log too', abs(out['loss'] - loss) < 1e-4, (out['loss'], loss))

# ---- cutting the batch into pieces changes nothing, for the policy and for the second model. Seen in a later pass, when the policy has moved
later = copy.deepcopy(policy)
with torch.no_grad():
    for x in later.parameters():
        x += 0.02 * torch.randn_like(x)
for name in METHODS:
    torch.manual_seed(1)
    m, helper = make(name), second(name)
    batch = samples(m, helper=helper)
    a, b, c = (gradients(batch, m.loss, n, budget, later) for n, budget in ((1, 10 ** 6), (4, 10 ** 6), (4, 20)))
    check(f'{name}: the same gradient in any pieces', same(a, b) and same(a, c))
    if helper:
        share = lambda s, x: helper.loss(s, x, len(batch))
        a, b, c = (gradients(batch, share, n, budget, helper.model, helper.read) for n, budget in ((1, 10 ** 6), (4, 10 ** 6), (4, 20)))
        check(f'{name}: the same for its {type(helper).__name__}', same(a, b) and same(a, c))

# ---- online DPO: the update from the advantages is DPO from the pairs, written down directly with all summaries in memory at once
m = OnlineDPO(beta=0.3)
batch = samples(m)
check('online_dpo: the best and the worst summary of every meeting', sorted((s.question, s.reward) for s in batch) == [(0, 0.2), (0, 0.9), (1, 0.1), (1, 0.8), (2, 0.1), (2, 0.6)])
p, loss = copy.deepcopy(policy), 0.0
for g in GROUPS:
    score = lambda k: U.token_scores(p, [g['sequences'][k]], g['prompt_len'])[0].sum() - U.frozen_scores(reference, [g['sequences'][k]], g['prompt_len'], 1, 10 ** 6)[0].sum()
    good, bad = g['rewards'].index(max(g['rewards'])), g['rewards'].index(min(g['rewards']))
    loss = loss - F.logsigmoid(0.3 * (score(good) - score(bad))) / len(GROUPS)
loss.backward()
check('online_dpo: the gradient is that of DPO', same(gradients(batch, m.loss, 2), {n: x.grad for n, x in p.named_parameters()}, 1e-5))

# ---- several passes
for name in METHODS:
    p, m, helper = copy.deepcopy(policy), make(name), second(name)
    batch = samples(m, p, helper)
    before = [x.clone() for x in p.parameters()]
    out = U.update(p, torch.optim.SGD(p.parameters(), lr=0.05), m, batch, 2, 10 ** 6)
    moved = any(not torch.equal(a, b) for a, b in zip(before, p.parameters()))
    check(f'{name}: {m.passes} passes, the model has changed', out['passes'] == m.passes and moved and out['summaries'] == 10, out)
    check(f'{name}: the first pass sees the probabilities at the time of writing, a later one others',
          abs(out['kl_start']) < 1e-9 and (out['kl_moved'] > 1e-9) == (m.passes > 1), out)
p = copy.deepcopy(policy)
out = U.update(p, torch.optim.SGD(p.parameters(), lr=50.0), GRPO(), samples(GRPO(), p), 2, 10 ** 6, target_kl=1e-4)
check('a policy that has moved too far gets no further pass', out['passes'] == 1 and out['stopped_early'] == 1, out)
p = copy.deepcopy(policy)
batch = samples(GRPO(), p)
with torch.no_grad():
    p.lm_head.weight[0, 0] = float('nan')
before = p.embed.weight.clone()
out = U.update(p, torch.optim.SGD(p.parameters(), lr=0.5), GRPO(), batch, 2, 10 ** 6)
check('a gradient that is not finite is never applied', out['not_finite'] == 1 and out['passes'] == 0 and torch.equal(before, p.embed.weight), out)
flat = [dict(g, rewards=[0.5] * len(g['rewards'])) for g in GROUPS]
check('DAPO: nothing to learn from equal scores', samples(ONLINE['dapo'](), groups=flat) == [])

# ---- a step after every part of the batch
adam = lambda model: torch.optim.Adam(model.parameters(), lr=0.01)
for name in ('grpo', 'vespo', 'ppo'):
    helper = second(name)
    m, p, q = make(name), copy.deepcopy(policy), copy.deepcopy(policy)
    batch, m.passes, m.parts = samples(m, helper=helper), 2, 2
    out, by_hand, losses = U.update(p, adam(p), m, batch, 2, 10 ** 6), adam(q), []
    for questions in ((0, 2), (1,), (0, 2), (1,)):  # every second meeting, and then again
        some = [s for s in batch if s.question in questions]
        lp = [U.token_scores(q, [s.extra['ids']], s.extra['prompt'])[0] for s in some]
        losses.append(sum(m.loss(s, x) for s, x in zip(some, lp)))
        by_hand.zero_grad()
        (losses[-1] * 10 / len(some)).backward()
        nn.utils.clip_grad_norm_(q.parameters(), 1.0)
        by_hand.step()
    apart = max(float((a - b).abs().max()) for a, b in zip(p.parameters(), q.parameters()))
    check(f'{name}: two passes in two parts are four steps, each from half of the meetings', apart < 1e-5 and (out['steps'], out['passes']) == (4, 2)
          and abs(out['loss'] - float(losses[0] + losses[1])) < 1e-5 and abs(out['kl_start']) < 1e-9, (apart, out, losses))
still = lambda parts: U.update(policy, Catch(policy), m := METHODS['luffy'](kl=0, max_length=6, passes=1, parts=parts), samples(m), 2, 10 ** 6)['foreign_probability']
check('luffy: the probability of the human summaries is that of all in the pass, not only of those in the last part', abs(still(3) - still(1)) < 1e-6, (still(3), still(1)))
p = copy.deepcopy(policy)
m = GRPO(passes=1, parts=3)
out = U.update(p, torch.optim.SGD(p.parameters(), lr=50.0), m, samples(m, p), 2, 10 ** 6, target_kl=1e-4)
check('the other parts of a pass are left out too when the policy has moved too far', (out['steps'], out['stopped_early']) == (1, 1), out)
check('and do not count as summaries it has learned from', (out['meetings'], out['summaries']) == (1, 4), out)

# ---- the log's share of tokens that counted for nothing. The KL term pulls at them all the same
m, p, q = GRPO(std_floor=0.05, kl=0.01, passes=2), copy.deepcopy(policy), copy.deepcopy(policy)
batch = samples(m)
U.update(p, torch.optim.SGD(p.parameters(), lr=5.0), GRPO(std_floor=0.05, kl=0.01, passes=1), batch, 2, 10 ** 6)
rho = [(U.frozen_scores(p, [s.extra['ids']], s.extra['prompt'], 1, 10 ** 6)[0] - s.old_logp).exp() for s in batch]  # as the second pass finds it
beyond = torch.cat([(x > 1.2) & (s.adv > 0) | (x < 0.8) & (s.adv < 0) for s, x in zip(batch, rho)]).float().mean().item()
out = U.update(q, torch.optim.SGD(q.parameters(), lr=5.0), m, batch, 2, 10 ** 6)
check('the log counts the tokens beyond the limit', beyond > 0.1 and abs(out['stopped'] - beyond) < 1e-6, (out['stopped'], beyond))

# ---- what the methods choose, they choose from the whole batch
m = EXPLORE['high_entropy'](part=0.2, kl=0.01)
batch = samples(m)
every, chosen = torch.cat([s.entropy for s in batch]), torch.cat([s.keep for s in batch])
check('high entropy: a fifth of all positions of the batch, those with the highest entropy', int(chosen.sum()) == int(0.2 * len(every))
      and every[chosen == 1].min() >= every[chosen == 0].max(), (int(chosen.sum()), len(every)))
out = U.update(copy.deepcopy(policy), Catch(policy), m, batch, 1, 10 ** 6)
compared = torch.cat([torch.full_like(s.keep, float(s.adv != 0)) for s in batch])
check('and the log says that the others counted for nothing',
      abs(out['stopped'] - ((1 - chosen) * compared).mean().item()) < 1e-6 and out['stopped'] > 0.7, out)
lp, h = U.frozen_scores(policy, GROUPS[0]['sequences'][:1], 7, 2, 10 ** 6, entropy=True)[0]
ids = GROUPS[0]['sequences'][0]
every = policy.lm_head(policy.model(ids, False).last_hidden_state)[0, 6:-1].log_softmax(-1)
check('entropy of the whole distribution', torch.allclose(h, -(every.exp() * every).sum(-1), atol=1e-5)
      and torch.allclose(lp, every.gather(1, ids[0, 7:, None])[:, 0], atol=1e-5))

# ---- PPO's critic
helper = second('ppo', lr=0.5)
batch = samples(PPO(lam=1.0), helper=helper)
plain = ReinforcePP()
check('critic: it says 0 at first, and PPO is REINFORCE++', all(s.values.abs().max() == 0 for s in batch)
      and same(gradients(batch, PPO(lam=1.0).loss, 2), gradients(samples(plain), plain.loss, 2)))
helper.learn(batch, 4, 2, 10 ** 6)
ids, other = GROUPS[0]['sequences'][1], GROUPS[0]['sequences'][1].clone()
other[0, 7 + 4] = (other[0, 7 + 4] + 1) % 50  # the fifth word of a summary of nine
with torch.no_grad():
    a, b = helper.read(helper.model, [ids], 7)[0], helper.read(helper.model, [other], 7)[0]
check('critic: one estimate per word, made before the word is known',
      len(a) == 9 and torch.equal(a[:5], b[:5]) and bool((a[5:] != b[5:]).all()), (a, b))
losses = [helper.learn(samples(PPO(lam=1.0), helper=helper), 4, 2, 10 ** 6) for _ in range(40)]
check('critic: it learns to foresee the results', losses[-1]['companion_loss'] < losses[0]['companion_loss'] / 2
      and losses[-1]['critic_explained'] > 0.5 > losses[0]['critic_explained'], (losses[0], losses[-1]))

a, b = second('ppo'), second('ppo')
batch = samples(PPO(), helper=a)
one, two = a.learn(batch, 1, 2, 10 ** 6), b.learn(batch, 1, 2, 10 ** 6, parts=2)
check('critic: in parts, the same numbers before it has learned, and as many steps as parts', abs(one['critic_explained'] - two['critic_explained']) < 1e-6
      and abs(one['companion_loss'] - two['companion_loss']) < 0.1 * one['companion_loss']
      and not torch.equal(a.model.value.weight, b.model.value.weight), (one, two))
for name in ('ppo', 'prime'):
    helper, by_hand = second(name, lr=0.5), second(name).model
    batch = samples(make(name), helper=helper)
    helper.learn(batch, 1, 2, 10 ** 6, parts=2)
    for questions in ((0, 2), (1,)):  # every second meeting
        some = [s for s in batch if s.question in questions]
        loss = sum(helper.loss(s, helper.read(by_hand, [s.extra['ids']], s.extra['prompt'])[0], len(batch)) for s in some) * len(batch) / len(some)
        by_hand.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(by_hand.parameters(), 1.0)
        torch.optim.SGD(by_hand.parameters(), lr=0.5).step()
    apart = max(float((a - b).abs().max()) for a, b in zip(helper.model.parameters(), by_hand.parameters()))
    check(f'{name}: the second model makes one step from each half of the meetings', apart < 1e-6, apart)

# ---- PRIME's reward model
helper = second('prime', lr=20.0)
batch = samples(PRIME(), helper=helper)
check('reward model: no rewards at first, and it only guesses',
      all(s.token_reward.abs().max() == 0 for s in batch) and helper.foresight(batch)['prm_order'] == 0.5)
one = {k: v.clone() for k, v in gradients(batch, lambda s, x: helper.loss(s, x, len(batch)), 2, model=helper.model).items()}
p = copy.deepcopy(helper.model)
gained = [(U.token_scores(p, [s.extra['ids']], s.extra['prompt'])[0] - s.ref_logp).sum() for s in batch]
torch.stack([F.binary_cross_entropy_with_logits(0.05 * x, torch.tensor(s.reward)) for x, s in zip(gained, batch)]).mean().backward()
check('reward model: the mean cross-entropy with the judge\'s scores', same(one, {n: x.grad for n, x in p.named_parameters()}))
losses = [helper.learn(samples(PRIME(), helper=helper), 4, 2, 10 ** 6) for _ in range(40)]
check('reward model: it learns which summary is better',
      losses[-1]['prm_order'] > 0.9 and losses[-1]['companion_loss'] < losses[0]['companion_loss'], (losses[0], losses[-1]))

# ---- the second model stands in the checkpoint
for name in ('ppo', 'prime'):
    adam = lambda model, lr: torch.optim.Adam(model.parameters(), lr=lr)
    a, b = (type(second(name))(copy.deepcopy(reference), adam, lr=0.01) for _ in range(2))
    a.learn(samples(make(name), helper=a), 2, 2, 10 ** 6)
    b.load(copy.deepcopy(a.state()))
    batch = samples(make(name), helper=a)
    alike = lambda one, two: all(torch.equal(x, y) for x, y in zip(one, two))
    check(f'{name}: after a restart the second model learns on as if nothing had happened',
          a.learn(batch, 2, 2, 10 ** 6) == b.learn(batch, 2, 2, 10 ** 6) and alike(a.model.parameters(), b.model.parameters()))
    before = [x.clone() for x in b.model.parameters()]
    batch[0].reward, batch[0].extra['target'] = float('nan'), torch.full_like(batch[0].old_logp, float('nan'))
    out = b.learn(batch, 2, 2, 10 ** 6)
    check(f'{name}: a gradient that is not finite does not reach it', out['companion_not_finite'] == 1 and alike(before, b.model.parameters()), out)
try:
    second('ppo', beta=1)
    check('a setting it does not have is refused', False)
except TypeError as exc:
    check('a setting it does not have is refused', 'Critic has no setting beta' in str(exc), exc)

# ---- LUFFY's human summaries
batch = samples(LUFFY(max_length=10))
humans = [s for s in batch if s.extra.get('foreign')]
check('LUFFY: the human summary joins the groups whose own summaries are worse on average',
      [s.question for s in humans] == [0, 1, 2] and all(s.length == 6 for s in humans))
better = U.summaries(0, 7, GROUPS[0]['sequences'], [0.9, 0.8, 0.8, 0.9], *[[torch.zeros(x.size(1) - 7) for x in GROUPS[0]['sequences']]] * 2)
check('LUFFY: not a group that is better already, nor one whose human summary has no score', X.with_reference(better, GROUPS[0]['human'], 0.7) is better
      and X.with_reference(better, None, None) is better)
p = copy.deepcopy(policy)
out = U.update(p, torch.optim.SGD(p.parameters(), lr=0.05), LUFFY(max_length=10), batch, 2, 10 ** 6)
words = torch.cat([x for s in humans for x in U.frozen_scores(policy, [s.extra['ids']], s.extra['prompt'], 1, 10 ** 6)])
now = torch.cat([x for s in humans for x in U.frozen_scores(p, [s.extra['ids']], s.extra['prompt'], 1, 10 ** 6)])
check('LUFFY: its words become likelier', now.mean() > words.mean(), (now.mean(), words.mean()))
check('LUFFY: the numbers about the policy leave them out',
      out['summaries'] == 10 and out['kl_moved'] < 0.1 and 0 < out['foreign_probability'] < 0.2, out)


class Judge:
    """Scores a text by its length, gives one up for good, loses one the first time and one every time."""
    def __init__(self):
        self.asked = []

    async def score_batch(self, pairs):
        self.asked += [text for _, text in pairs]
        ok = lambda text: text not in ('refused', 'always lost') and (text != 'lost' or self.asked.count(text) > 1)
        return [types.SimpleNamespace(parse_ok=ok(text), permanent=text == 'refused', reward=len(text) / 10) for _, text in pairs]

    def works(self):
        return True


with tempfile.TemporaryDirectory() as folder:
    file, judge = Path(folder) / 'scores' / 'x.jsonl', Judge()
    pairs = [('a', 'long'), ('b', None), ('c', 'refused'), ('d', 'lost'), ('e', 'longer')]
    naps = iter(range(20))  # one more is an error: it would wait forever
    X.STOPPING = types.SimpleNamespace(wait=lambda seconds: next(naps))
    check('human summaries: a score, or None without a summary or a score',
          X.reference_scores(judge, pairs, file, together=2) == [0.4, None, None, 0.4, 0.6], judge.asked)
    file.write_bytes(file.read_bytes()[:-9])  # the machine went off while the last line was written
    check('human summaries: only what is not on the disk is asked again', X.reference_scores(judge, pairs, file) == [0.4, None, None, 0.4, 0.6]
          and sorted(judge.asked) == ['long', 'longer', 'lost', 'lost', 'lost', 'refused'], judge.asked)
    check('human summaries: one that the working judge loses every time is given up',
          X.reference_scores(judge, [('f', 'always lost'), ('b', 'long')], file) == [None, 0.4] and judge.asked.count('always lost') == 4, judge.asked)

# ---- RLHF: the reward model in the judge's place
class Letters:
    """A tokenizer: a word per letter, 49 closes a text."""
    eos_token_id = 49

    def __call__(self, text, add_special_tokens, return_tensors):
        assert type(text) is str
        return {'input_ids': torch.tensor([[ord(c) % 40 for c in text]])}


torch.manual_seed(3)
with tempfile.TemporaryDirectory() as folder:
    run, head = Path(folder) / 'run', torch.randn(1, 16)
    check('reward model: none without a run', X.best_reward_model(run) is None)
    for step in (20, 30, 40, 60):
        (run / f'step_{step}').mkdir(parents=True)
        torch.save(dict(optimizer=dict(head=head)), run / f'step_{step}' / 'trainer_state.pt')
    (run / 'settings.json').write_text(json.dumps(dict(steps=60)))
    check('reward model: none before the first exam', X.best_reward_model(run) is None)
    (run / 'rewards.json').write_text(json.dumps({20: 0.7, 30: None, 40: 0.8}))
    check('reward model: none before the last exam: a better checkpoint could take its place on the disk', X.best_reward_model(run) is None)
    (run / 'rewards.json').write_text(json.dumps({20: 0.7, 30: None, 40: 0.8, 50: 0.9, 60: 0.8}))
    check('reward model: the checkpoint with the best exam that is still there, of two equal ones the later', X.best_reward_model(run) == run / 'step_60')
    (run / 'step_60' / X.SCALE).write_text(json.dumps(dict(slope=0.05, offset=0.4, exam=0.8)))
    own, words = X.OwnJudge(run / 'step_60', reference, Letters(), 2, 10 ** 6), lambda text: [ord(c) % 40 for c in text]
    prompts, cut = [torch.randint(0, 40, (1, n)) for n in (7, 4, 5)], Unfinished('it goes on and on')
    texts = [['short', cut, '长' * 900], ['the only one'], ['b', 'cc', 'ddd', 'the end']]
    with own.batch(['meeting one' * 9, 'two', 'three'], prompts) as asked:
        for i in (2, 0, 1):  # in the order in which they are written
            asked.release(i, texts[i])
        got = asked.result()

    def by_hand(prompt, text):
        """One summary alone: prompt, summary, end token, and the head on what the model has seen by then."""
        seen = reference.model(torch.tensor([prompt[0].tolist() + words(text) + [49]]), False).last_hidden_state[0, -1]
        return min(1, max(0, 0.05 * float(head[0] @ seen) + 0.4)), min(1, round(300 / len(text), 4))
    want = [by_hand(prompts[0], 'short'), (0, 0), by_hand(prompts[0], '长' * 900), *(by_hand(prompts[2], x) for x in texts[2])]
    check('reward model: a score for every summary in its order, none where there is nothing to compare', len(got) == 7
          and all(abs(r.reward - q * f) < 1e-5 for r, (q, f) in zip(got, want)) and len({round(r.reward, 5) for r in got}) == 7, (got, want))
    check('reward model: what is too long loses its share, what was cut off gets 0', got[2].length_factor == round(300 / 900, 4) and got[2].quality > 0
          and (got[1].reward, got[1].unfinished) == (0, 'truncated') and all(r.parse_ok for r in got), got[1:3])
    counted = coverage.training([([0] * len(x), x) for x in texts], got, [dict(chars=100, reference=None)] * 3)
    judged = coverage.training([([0] * 2, ['a', 'b'])], [RewardResult(x, 1.0, 1, 0, 0, [], True, precision=x) for x in (0.2, 0.6)], [dict(chars=100, reference=None)])
    check('reward model: the charts get the spread of its scores, and none of a precision that it does not give', 'coverage/precision_spread' not in counted
          and counted['coverage/reward_spread'] > 0 and abs(judged['coverage/precision_spread'] - 0.2) < 1e-9, (counted, judged))
    own.offset = 5
    check('reward model: never more than 1', own.score('three', 'x', 1.0).reward == 1)
    high, numbers = own.meeting('three', prompts[2], texts[2]), [(by_hand(prompts[2], x)[0] - 0.4) / 0.05 for x in texts[2]]
    check('reward model: a meeting that lies above 1 comes down as a whole, and the differences inside it stay', abs(max(r.reward for r in high) - 1) < 1e-9 and all(
        abs(a.reward - b.reward - 0.05 * (x - y)) < 1e-5 for a, x in zip(high, numbers) for b, y in zip(high, numbers)) and len({r.reward for r in high}) == 4, high)

# ---- too little memory
tries = []


def work(n):
    tries.append(n)
    if n > 2:
        raise torch.cuda.OutOfMemoryError()
    return 'done'


U.torch.cuda.empty_cache = lambda: None
check('out of memory: half as many at a time', U.halving(8, work) == ('done', 2) and tries == [8, 4, 2], tries)


class Small(Tiny):
    """Room for three summaries at a time, and only the second attempt at a group finds that out: the first one leaves half a gradient behind."""
    def model(self, input_ids, use_cache):
        if torch.is_grad_enabled() and len(input_ids) > 3:
            raise torch.cuda.OutOfMemoryError()
        return super().model(input_ids, use_cache)


small = Small()
small.load_state_dict(policy.state_dict())
order = [GROUPS[2], GROUPS[0], GROUPS[1]]  # the group of two fits, then a group of four does not
batch = samples(GRPO(), groups=order)
check('out of memory in the middle of a batch: the gradient is the one without the trouble',
      same(gradients(batch, GRPO().loss, 4, model=small), gradients(batch, GRPO().loss, 4)))

# ---- another device than the processor: nothing is left behind there. (VESPO needs numbers with 64 bits, which this device does not have.)
if torch.backends.mps.is_available():
    for name in METHODS:
        if name != 'vespo':
            torch.manual_seed(1)
            m, p, helper = make(name), copy.deepcopy(policy).to('mps'), second(name, 'mps')
            batch = samples(m, p, helper, device='mps')
            out = U.update(p, torch.optim.SGD(p.parameters(), lr=0.05), m, batch, 2, 10 ** 6)
            if helper:
                out.update(helper.learn(batch, m.passes, 2, 10 ** 6))
            check(f'{name}: on a graphics processor', out['passes'] == m.passes and all(x == x for x in out.values()), out)
else:
    print('SKIP  no graphics processor here')

print('RESULT:', 'all passed' if not failures else f'{failures} FAILED')
sys.exit(1 if failures else 0)
