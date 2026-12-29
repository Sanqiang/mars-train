#!/usr/bin/env python3
"""Trains the small base model with one of the variants of on-policy distillation and prints how many exam questions it solves.
  python toy/train_opd.py minillm                    python toy/train_opd.py --list
  python toy/train_opd.py gopd --teacher noisy       with a teacher that is only somewhat better than the student: when sampling it solves 68%
  python toy/train_opd.py kdrl --set '{"first": 0.5, "fall": 0}'     with other settings of the method
  python toy/train_opd.py tml --answers 32 --steps 200 --lr 1e-3           with batches as small as those of the meetings
Every step takes 256 answers and one update, as in train_distill.py: 256 questions, or 32 with 8 answers each where answers are compared."""
import copy, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from rl_algos.distill import OPD, feedback, follow, reverse_kl
from rl_algos.online import Sample
from rl_algos.opd import OPD_VARIANTS, sharpen
from rl_algos.opd_scores import OPD_SCORED, revisions
from rl_algos.opd_words import OPD_WORDS, align, discriminator_loss, likelihoods, merge
from toy import world
from toy.train_data import SFT, demonstrations, main, with_solution

# Where the usual settings do not fit this world: 17 characters instead of 248,000 words, and answers of at most 10, on average 6.6.
SETTINGS = dict(skd=dict(top=2), lsm=dict(top=4), aopd=dict(top=4), eopd=dict(top=4), taopd=dict(top=3), veto=dict(first=0.8), prefixopd=dict(longest=world.MAX_ANSWER),
                opd_reverse=dict(divergence=reverse_kl), tropd=dict(top=4, longest=world.MAX_ANSWER // 2))


class PaperProbe(OPD_VARIANTS['purified']):
    """Purified OPSD with the probe of the paper: it has the solution but not the question. In the meetings it has the question and another one's solution"""
    alone = True


SIZE = 256  # answers per step


class Together(torch.nn.Module):
    """Two models that write one answer: mix(student's table, teacher's table, characters so far) is the table from which the next one is drawn."""

    def __init__(self, student, teacher, mix, prompts):
        super().__init__()
        self.student, self.teacher, self.mix, self.starts = student, teacher, mix, torch.tensor([len(p) for p in prompts])

    def forward(self, ids):
        p, q = (m(ids).log_softmax(-1).flatten(0, 1) for m in (self.student, self.teacher))
        place = torch.arange(1, ids.size(1) + 1)[None] - self.starts[:, None]
        return self.mix(p, q, place.flatten()).view(*ids.shape, -1)


def tables(model, prompts, answers):
    """As world.distributions. model can also be a list, one per answer: every answer is read by its own."""
    if not isinstance(model, list):
        return world.distributions(model, prompts, answers)
    out = [None] * len(answers)
    for one in {id(m): m for m in model}.values():
        rows = [i for i, m in enumerate(model) if m is one]
        for i, table in zip(rows, world.distributions(one, [prompts[i] for i in rows], [answers[i] for i in rows])):
            out[i] = table
    return out


def wrong_tables(model, method, qs, texts, scores, right):
    """For every answer the logarithm of the mean of the tables with a wrong answer to the same question in front, for up to method.hints others. Where
    there is none it is the table with the right one, `right`, and the difference is 0."""
    n = method.answers
    pairs = [(i, j) for i in range(len(qs)) for j in [j for j in range(i // n * n, i // n * n + n) if j != i and scores[j] < method.right][:method.hints]]
    every = world.distributions(model, [f'[{texts[j]}]{qs[i]}' for i, j in pairs], [texts[i] for i, _ in pairs]) if pairs else []
    groups = [[] for _ in qs]
    for (i, _), table in zip(pairs, every):
        groups[i].append(table)
    return [torch.stack(g).logsumexp(0) - torch.tensor(float(len(g))).log() if g else t for g, t in zip(groups, right)]


def distill(run, method, strong, start=None):
    """The common trainer: what it has to arrange stands in the attributes of the method. strong: the stronger model, or a function that gives a list of
    models for a list of questions. start: the model the student was at the beginning, if it is not the base model."""
    student, start = run.model, start or copy.deepcopy(run.model)
    teacher = copy.deepcopy(start) if method.teacher in ('self', 'reviser') else strong
    opt = torch.optim.AdamW(student.parameters(), lr=run.lr, weight_decay=0.0)
    buffer = []
    for step in range(run.steps):
        method.at(step, run.steps)
        group = method.answers
        foreign, scores = [False] * SIZE, [0.0] * SIZE
        if buffer and run.rng.random() >= method.fresh:
            qs, texts = zip(*run.rng.sample(buffer, SIZE))
        else:
            qs = [q for q in world.fresh_questions(run.rng, SIZE // group) for _ in range(group)]
            if method.writer == 'both':  # the first half of the answers is the student's
                half = SIZE // 2
                qs = qs[:half] * 2
                texts, foreign = run.write(qs[:half]) + run.write(qs[half:], teacher), [False] * half + [True] * half
            elif method.writer == 'together' or method.top_p < 1:
                mix = method.mix if method.writer == 'together' else lambda p, q, place: sharpen(p, 1.0, method.top_p).log()
                texts = world.write(Together(student, teacher if method.writer == 'together' else student, mix, qs), qs, run.g)
            else:
                texts = world.write(start if method.writer == 'start' else student, qs, run.g, most=method.limit or world.MAX_ANSWER)
            if method.writer == 'buffer':
                buffer = (buffer + list(zip(qs, texts)))[-method.buffer:]
        reads, shown = list(qs), [True] * SIZE
        if method.judged:
            scores = [world.correct(q, a) for q, a in zip(qs, texts)]
        if method.reads == 'feedback':
            siblings = [i + k if k is not None else None for i in range(0, SIZE, group) for k in feedback(scores[i:i + group], method.right)]
            reads, shown = [q if k is None else f'[{texts[k]}]{q}' for q, k in zip(qs, siblings)], [k is not None for k in siblings]
        elif method.reads == 'attempt':
            reads = [revision(q, a, good) for q, a, good in zip(qs, texts, scores)]
        elif method.reads == 'brief':
            reads = ['[.]' + q for q in qs]
        elif method.reads:  # a solution. This world knows no other help, so it also stands for the 'context' of OPCD
            reads = [with_solution(q) for q in qs]
        with torch.no_grad():
            seen = dict(teacher=tables(teacher(qs) if method.teacher == 'several' else teacher, reads, texts))
            if 'base' in method.needs:
                seen['base'] = world.distributions(start, qs, texts)
            if 'probe' in method.needs:
                strange = [r[:r.index(']') + 1] + q for r, q in zip(reads[1:] + reads[:1], qs)]
                seen['probe'] = world.distributions(start, [r[:r.index(']') + 1] for r in reads] if hasattr(method, 'alone') else strange, texts)
            if 'wrong' in method.needs:
                seen['wrong'] = wrong_tables(teacher, method, qs, texts, scores, seen['teacher'])
        now = world.distributions(student, qs, texts)
        batch = [Sample(question=i // group, reward=scores[i], old_logp=torch.zeros(len(a)),  # of old_logp only the length counts
                        extra=dict(row=i, tokens=torch.tensor(world.encode(a)), foreign=foreign[i], shown=shown[i], **{k: v[i] for k, v in seen.items()}))
                 for i, a in enumerate(texts)]
        if hasattr(method, 'ahead'):
            for s in batch:
                s.extra['theirs'] = torch.arange(s.length) < method.ahead
        if method.look:
            with torch.no_grad():
                for s in batch:
                    s.extra['look'] = method.look(s, now[s.extra['row']])
        batch = method.prepare(batch)
        if batch:
            loss = torch.stack([method.loss(s, now[s.extra['row']]) for s in batch]).sum()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
        if method.follow and (step + 1) % method.every == 0:
            follow(teacher.parameters(), student.parameters(), method.follow)
        if (step + 1) % run.every == 0:
            with torch.no_grad():
                apart = torch.cat([(p.exp() * (p - q)).sum(-1) for p, q in zip(now, seen['teacher'])]).mean().item()
            run.exam(step + 1, f'KL(student || teacher) {apart:.3f}, {sum(map(len, texts)) / SIZE:.1f} characters per answer')


# ---------------------------------------------------------------- the four methods that need more than that

def made(name, make):
    """A model that make() trains at the first call, then kept next to this file."""
    path = world.HERE / f'{name}.pt'
    if not path.exists():
        torch.save(make().state_dict(), path)
    model = world.load('base')
    model.load_state_dict(torch.load(path, weights_only=True))
    return model


def taught(model, next_batch, steps, lr=1e-3):
    """Ordinary supervised learning. next_batch() returns prompts and answers."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    for _ in range(steps):
        loss = -torch.cat(world.logps(model, *next_batch())).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def revision(q, attempt, good):
    """What SD-Zero's reviser reads: its first answer and the verdict. In the usual brackets if it was right, else in brackets the wrong way round."""
    return f'[{attempt}]{q}' if good else f']{attempt}[{q}'


def sdzero(run, method, _):
    """SD-Zero. The first phase: 400 updates on the model's own second tries that are right, after its first try and the verdict, and alone. The base model
    does not understand such a prompt yet, so its second try is simply another answer to the question."""
    def first_phase():
        def next_batch():
            qs = world.fresh_questions(run.rng, 384)
            attempts, second = run.write(qs), run.write(qs)
            verdicts = [bool(world.correct(q, a)) for q, a in zip(qs, attempts)]
            pairs = revisions(list(zip(qs, attempts)), verdicts, second, world.correct, revision, lambda a, good: '')
            return zip(*run.rng.sample(pairs, min(256, len(pairs))))
        return taught(run.model, next_batch, 400)
    run.model = made('reviser', first_phase)
    run.exam(0, 'after the first phase')
    distill(run, method, None)


def mopd(run, method, _):
    """MOPD: one teacher has only learned to add three numbers, the other one four; every question goes to its own"""
    def specialist(numbers):
        def next_batch(rng=random.Random(numbers)):
            qs = [world.question(rng, (numbers,)) for _ in range(128)]
            return qs, [world.solution(q) for q in qs]
        return made(f'only_{numbers}', lambda: taught(world.load('base'), next_batch, 300))
    three, four = specialist(3), specialist(4)
    distill(run, method, lambda qs: [three if q.count('+') == 2 else four for q in qs])


def crisp(run, method, _):
    """CRISP: the start model has learned to begin every answer with a superfluous '+', and with '[.]' in front of the question only every fourth. It teaches
    itself to leave the '+' out without being told: the answers get shorter by a part of a character and should not get worse. The few with a '+' have to
    be there: a teacher that has never seen one gives nonsense after it, and that ruined the student"""
    def two_ways():
        base = world.load('base')

        def next_batch():
            qs = world.fresh_questions(run.rng, 256)
            own = run.write(qs, base)
            return ['[.]' + q for q in qs[:128]] + qs[128:], ['+' * (i % 4 == 0 or i >= 128) + a for i, a in enumerate(own)]
        return taught(run.model, next_batch, 1200)
    run.model = made('two_ways', two_ways)
    run.exam(0, 'the start model')
    distill(run, method, None)


def gad(run, method, strong, alone=150, warm=20, faster=5):
    """GAD: the teacher shows only its answers. Eight answers of the student per question, scored by a discriminator that learns with it. First it learns
    alone for `alone` steps, then both warm up. It learns `faster` than the student: one that knows no more than the student sees no difference"""
    student, start = run.model, copy.deepcopy(run.model)
    judge = world.Model(head='value')
    judge.load_state_dict({k: v for k, v in student.state_dict().items() if not k.startswith('head')}, strict=False)
    torch.nn.init.zeros_(judge.head.weight), torch.nn.init.zeros_(judge.head.bias)
    opts = [torch.optim.AdamW(m.parameters(), lr=run.lr * x, weight_decay=0.0) for m, x in ((student, 1), (judge, faster))]

    def number(qs, texts):
        ids, spans = world.pack(qs, texts)
        return judge(ids)[torch.arange(len(ids)), [b - 1 for _, b in spans], 0]
    for step in range(-warm - alone, run.steps):
        qs = world.fresh_questions(run.rng, 32)
        theirs, many = run.write(qs, strong), [q for q in qs for _ in range(8)]
        texts = run.write(many)
        own = number(many, texts)
        known = number(qs, theirs)
        loss = torch.stack([discriminator_loss(a, b) for a, b in zip(known, own.view(32, 8))]).mean()
        opts[1].zero_grad(); loss.backward(); opts[1].step()
        differ = torch.tensor([texts[8 * i + k] != a for i, a in enumerate(theirs) for k in range(8)]).view(32, 8)  # of the same text nobody can say whose it is
        right = (known[:, None] > own.view(32, 8))[differ].float().mean().item() if differ.any() else 0.0
        if step < -warm:
            continue
        rests = step >= 0 and right <= 0.5  # as in the meetings: a discriminator that prefers the student's answers has nothing to teach
        if step < 0:  # the warm-up: the student learns from the teacher's texts as they are
            value = -torch.cat(world.logps(student, qs, theirs)).mean()
        else:
            with torch.no_grad():
                ref = world.logps(start, many, texts)
            now = world.logps(student, many, texts)
            batch = [Sample(i // 8, own[i].item(), lp.detach(), ref_logp=r) for i, (lp, r) in enumerate(zip(now, ref))]
            value = torch.stack([method.loss(s, lp) for s, lp in zip(method.prepare(batch), now)]).sum()
        if not rests:
            opts[0].zero_grad(); value.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opts[0].step()
        if step == -1:
            start = copy.deepcopy(student)
            run.exam(0, 'after the warm-up')
        if step >= 0 and (step + 1) % run.every == 0:
            run.exam(step + 1, f'the discriminator is right in {right:.0%} of the pairs that differ' + (', the student rests' if rests else ''))


def gold(run, method, _):
    """GOLD and ALM: the teacher's vocabulary also has the numbers from 10 to 39 as one word each, so it cuts the answers in another way"""
    teacher, words = world.load('other'), world.OTHER
    both = [w for w in world.CHARS if w in words]
    method.shared = tuple(torch.tensor([list(v).index(w) for w in both]) for v in (world.CHARS, words))
    opt = torch.optim.AdamW(run.model.parameters(), lr=run.lr, weight_decay=0.0)
    for step in range(run.steps):
        qs = world.fresh_questions(run.rng, 256)
        texts = run.write(qs)
        now, batch = world.distributions(run.model, qs, texts), []
        with torch.no_grad():
            wise = world.distributions(teacher, qs, texts, words)
        for i, (a, table) in enumerate(zip(texts, wise)):
            cut = world.cut(a, words)
            mine, theirs = zip(*align(range(1, len(a) + 1), torch.tensor([len(w) for w in cut]).cumsum(0).tolist()))
            said = table, torch.tensor([words.index(w) for w in cut]), theirs
            batch.append(Sample(i, 0.0, torch.zeros(len(a)), extra=dict(
                tokens=torch.tensor(world.encode(a)), pieces=mine, single=torch.tensor([len(p) == len(q) == 1 for p, q in zip(mine, theirs)]),
                teacher=merge(*said), likely=likelihoods(*said))))
        loss = torch.stack([method.loss(s, d) for s, d in zip(method.prepare(batch), now)]).sum()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(run.model.parameters(), 1.0)
        opt.step()
        if (step + 1) % run.every == 0:
            run.exam(step + 1, f'distance to the teacher {loss.item():.4f}')


METHODS = {'opd': OPD, 'opd_reverse': OPD, 'purified_paper': PaperProbe, **OPD_VARIANTS, **OPD_SCORED, **OPD_WORDS}  # the first three for comparison
SPECIAL = dict(sdzero=sdzero, mopd=mopd, crisp=crisp, gad=gad, gold=gold, alm=gold)


def runs(teacher, given):
    """name -> function(run), as train_data.main wants them."""
    def one(name):
        def go(run):
            method = METHODS[name](**{**SETTINGS.get(name, {}), **given})
            SPECIAL.get(name, distill)(run, method, world.load(teacher))
        go.__doc__ = METHODS[name].__doc__.split('\n')[0]
        return go
    return {name: one(name) for name in METHODS}


if __name__ == '__main__':
    options = {}
    for flag in ('--teacher', '--set', '--answers'):
        if flag in sys.argv:
            at = sys.argv.index(flag)
            options[flag] = sys.argv[at + 1]
            del sys.argv[at:at + 2]
    SIZE = int(options.get('--answers', SIZE))
    main(runs(options.get('--teacher', 'teacher'), json.loads(options.get('--set', '{}'))), __doc__)
