"""The update step of the meeting-summary trainer, for every online method of rl_algos: from scored summaries to optimizer steps.

It takes the place of backward_group, train_batch and EarlyUpdate in baseline-mixed-v2r1. Two things are new:
- The method decides who is compared with whom and what the loss of a summary is (rl_algos). Nothing here knows a particular method.
- A batch can be used several times, and in parts, with an optimizer step after every pass or part. The probabilities at the time of writing are
  therefore scored once before the first step and kept; v2r1 made one step per batch, where they are the same as the current ones.
Meetings are no longer back-propagated while the judge is still busy with others: several methods need the scores of the whole batch first. In this
time the summaries are read by every model that has a say in the update (frozen_scores)."""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from rl_algos.online import Sample, by_question, portions


# ---------------------------------------------------------------- reading summaries

def answer_states(model, sequences, prompt_len):
    """For answers to one prompt: the last hidden state before every answer token, all in a row, and the lengths of the answers. The padding is on
    the right and never looked at, as in v2r1's batched_logprobs."""
    ends = [ids.size(1) for ids in sequences]
    ids = torch.cat([F.pad(x, (0, max(ends) - n)) for x, n in zip(sequences, ends)])
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    return torch.cat([hidden[i, prompt_len - 1:n - 1] for i, n in enumerate(ends)]), [n - prompt_len for n in ends]


def end_states(model, sequences):
    """For answers to one prompt: the last hidden state at the last token of every answer, when all of it has been read."""
    ends = [ids.size(1) for ids in sequences]
    ids = torch.cat([F.pad(x, (0, max(ends) - n)) for x, n in zip(sequences, ends)])
    return model.model(input_ids=ids, use_cache=False).last_hidden_state[torch.arange(len(ends)), [n - 1 for n in ends]]


def token_scores(model, sequences, prompt_len, entropy=False):
    """For answers to one prompt: the log-probability of every answer token, and with entropy=True also the entropy at each of these positions.
    The vocabulary is only expanded for 1,024 tokens at a time."""
    states, lengths = answer_states(model, sequences, prompt_len)
    targets = torch.cat([x[0, prompt_len:] for x in sequences])

    def score(h, y):
        logits = model.lm_head(h).float()
        lp = -F.cross_entropy(logits, y, reduction='none')
        if not entropy:
            return lp
        every = logits.log_softmax(-1)
        return torch.stack((lp, -(every.exp() * every).sum(-1)))
    parts = [checkpoint(score, h, y, use_reentrant=False) if torch.is_grad_enabled() else score(h, y)
             for h, y in zip(states.split(1024), targets.split(1024))]
    return torch.cat(parts, dim=-1).split(lengths, dim=-1)


def micro_slices(sequences, limit, token_budget):
    """At most `limit` answers, and at most token_budget tokens with padding, at a time."""
    width = max(1, min(limit, token_budget // max(x.size(1) for x in sequences)))
    for i in range(0, len(sequences), width):
        yield slice(i, i + width)


def halving(limit, work, clean=lambda: None):
    """Runs work(limit), with half the answers at a time whenever the GPU memory is not enough. Returns (result, the limit that worked)."""
    while True:
        try:
            return work(limit), limit
        except torch.cuda.OutOfMemoryError:
            if limit == 1:
                raise
            limit = max(1, limit // 2)
        clean()  # nothing of the half-finished work may stay
        torch.cuda.empty_cache()
        print(f'[Train] out of memory, going on with {limit} summaries at a time', flush=True)


@torch.no_grad()
def frozen_scores(model, sequences, prompt_len, limit, token_budget, read=token_scores, **more):
    """What `read` says about every answer, without a gradient and a few answers at a time."""
    def work(width):
        return [x for part in micro_slices(sequences, width, token_budget) for x in read(model, sequences[part], prompt_len, **more)]
    return halving(limit, work)[0]


def summaries(question, prompt_len, sequences, rewards, old, ref):
    """The summaries of one meeting as the methods want them. sequences: token ids, prompt included. old, ref: what token_scores says about each of
    them under the policy that has just written it and under the reference model."""
    out = []
    for ids, reward, mine, theirs in zip(sequences, rewards, old, ref):
        logp, entropy = mine if mine.dim() == 2 else (mine, None)
        out.append(Sample(question, float(reward), logp, ref_logp=theirs, entropy=entropy, extra=dict(ids=ids, prompt=prompt_len)))
    return out


# ---------------------------------------------------------------- learning from them

def accumulate(model, optimizer, samples, loss, limit, token_budget, read=token_scores):
    """The gradient of the sum of loss(sample, what `read` says about it) over all samples, a few summaries of one meeting at a time. Returns the sum,
    for every sample (sample, these numbers), and how many summaries at a time went into the memory."""
    def work(width):
        total, seen = 0.0, []
        for group in by_question(samples):
            for part in micro_slices([s.extra['ids'] for s in group], width, token_budget):
                mine = group[part]
                numbers = read(model, [s.extra['ids'] for s in mine], mine[0].extra['prompt'])
                value = torch.stack([loss(s, x) for s, x in zip(mine, numbers)]).sum()
                value.backward()
                total += value.item()
                seen += [(s, x.detach()) for s, x in zip(mine, numbers)]
        return total, seen

    def clean():
        optimizer.zero_grad(set_to_none=True)
    clean()
    model.train()
    (total, seen), limit = halving(limit, work, clean)
    model.eval()
    return total, seen, limit


def take_step(model, optimizer, max_norm=1.0):
    """One optimizer step, with the gradient shortened to max_norm. Returns its length before that, or None if it is not finite. Such a gradient is
    never applied: one NaN would reach every weight, the next checkpoint and every restart from it."""
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
    finite = torch.isfinite(norm).item()
    if finite:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return float(norm) if finite else None


def left_alone(method, s, logp):
    """True for every token from which the method takes nothing: cut off by a limit, or not chosen. Asked of its gain alone, because a KL term in the
    loss pulls at such a token all the same."""
    x = logp.clone().requires_grad_()
    gain = method.gain(s, x)
    (gain if s.keep is None else gain * s.keep).sum().backward()
    return (x.grad == 0) & (s.adv != 0)


def update(policy, optimizer, method, samples, limit, token_budget, target_kl=None):
    """All passes over one batch, whose samples method.prepare has been through, with a step after each of its parts. Returns the numbers for the log;
    loss and grad_norm are those of the first pass and the first step, as later ones start from a changed policy. With steps 0 and not_finite 1 the
    policy is as it was.

    target_kl: no further step once the policy has moved this far from the one that wrote the summaries (mean KL per token, estimated on them)."""
    own = [s for s in samples if not s.extra.get('foreign')]  # what the policy has written itself; LUFFY has other summaries too
    out = dict(passes=0, steps=0, meetings=len(by_question(samples)), summaries=len(own))
    cut = portions(samples, method.parts)
    for number in range(method.passes * len(cut)):
        some, factor = cut[number % len(cut)]
        loss, seen, limit = accumulate(policy, optimizer, some, lambda s, lp: method.loss(s, lp) * factor, limit, token_budget)
        mine = [(s, lp) for s, lp in seen if not s.extra.get('foreign')]
        moved = torch.cat([lp - s.old_logp for s, lp in mine])
        kl = (moved.exp() - 1 - moved).mean().item()
        if number == 0:
            out.update(loss=0.0, kl_start=kl)
        elif target_kl is not None and kl > target_kl:
            optimizer.zero_grad(set_to_none=True)
            out['stopped_early'] = 1
            break  # measured before this step: the policy is already as far away as allowed
        if number < len(cut):
            out['loss'] += loss / factor
        if number % len(cut) == 0:
            alone, theirs = [], []
        alone += [left_alone(method, s, lp) for s, lp in mine]
        theirs += [lp for s, lp in seen if s.extra.get('foreign')]
        norm = take_step(policy, optimizer)
        if norm is None:
            out['not_finite'] = 1
            break
        out.setdefault('grad_norm', norm)
        out.update(passes=number // len(cut) + 1, steps=number + 1, limit=limit, kl_moved=kl, ratio_max=moved.exp().max().item(),
                   stopped=torch.cat(alone).float().mean().item())
        if theirs:
            out['foreign_probability'] = torch.cat(theirs).exp().mean().item()
    if 0 < out['steps'] < len(cut):  # stopped in the first pass: from the other parts it has learned nothing
        learned = [s for some, _ in cut[:out['steps']] for s in some]
        out.update(meetings=len(by_question(learned)), summaries=sum(not s.extra.get('foreign') for s in learned))
    return out


# W&B shows these next to the charts of v2r1 (mixed_metrics.LAYOUT): name there, name in the program, what it tells
CHARTS = (
    ('algo/passes', 'algo/passes', 'passes over this batch: fewer than usual when the policy had moved too far, 0 while only the critic learns'),
    ('algo/steps', 'algo/steps', 'updates made from this batch: one per pass, or one for each part of it'),
    ('algo/summaries', 'algo/summaries', 'summaries the policy learned from, after the method has chosen'),
    ('algo/stopped', 'algo/stopped', 'share of the tokens that taught nothing in the last pass (the KL term aside): cut off by a limit or left out'),
    ('algo/kl_start', 'algo/kl_start', 'KL per token between writing and the first pass. Must be close to 0, or the old probabilities are wrong'),
    ('algo/kl_moved', 'algo/kl_moved', 'KL per token between the writer and the policy just before its last step on this batch'),
    ('algo/ratio_max', 'algo/ratio_max', 'largest pi / pi_old of a token at the same moment'),
)
