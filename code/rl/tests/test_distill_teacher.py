#!/usr/bin/env python3
"""meeting/distill_teacher.py: what the teacher reads, that both sides mean the same place by the t-th token, that cutting the batch into pieces changes
nothing, and that the following teacher really moves.
  python tests/test_distill_teacher.py"""
import copy, os, sys, tempfile, types
from dataclasses import replace
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'meeting'), str(ROOT / 'tests')]
os.environ.update(RL_ALGO='grpo', GRPO_REWARD_RECALL='0.5')
import torch
import torch.nn as nn
import distill_teacher as D
import mixed_keyfacts as K
from rehearse_distill import Model, Tokenizer, vocabulary
from rl_algos.distill import DISTILL, forward_kl, jsd, reverse_kl
from rl_algos.online import Sample
from rl_algos.opd import OPD_VARIANTS
from rl_algos.opd_scores import OPD_SCORED

torch.set_num_threads(2)
torch.manual_seed(0)
failures = 0


def check(name, good, detail=''):
    global failures
    failures += not good
    print(('PASS ' if good else 'FAIL ') + name + ('' if good else f' :: {detail}'))


# ---------------------------------------------------------------- what the teacher reads

MEETING = '说话人1: 预算表周五之前交给财务。\n说话人2: 好的，由王工负责。下周一开复盘会。'
FACTS = ['预算表周五前交给财务', '预算表由王工负责', '下周一开复盘会', '复盘会由李经理主持', '会议没有讨论招聘']
K._lists = {K.meeting_id(MEETING): FACTS}


def judged(reward, claims=(), coverage=None, **more):
    """What the judge's side of the trainer gives for one summary (hallucination_reward.RewardResult), as far as it is read here."""
    return types.SimpleNamespace(**{**dict(reward=reward, parse_ok=True, unfinished=None, claims=[dict(claim=c, label=x) for c, x in claims],
                                           coverage=coverage, length=50, budget=300, copied=0.1), **more})


C = 'covered'
results = [
    judged(0.5, [('预算表周四交', 'contradicted'), ('王工负责预算表', 'supported'), ('预算已经批准', 'unsupported')], ['contradicted', C, 'missing', 'partial', C]),
    judged(0.8, [('预算表周五交', 'supported')], [C, C, C, C, 'missing']),
    judged(1.0, [('预算表周五交', 'supported')], [C] * 5),
    judged(0.0, unfinished='truncated', length=2600),
    judged(0.0, parse_ok=False),
    judged(0.7, [('预算表周五交', 'supported')], [C] * 5, length=400, copied=0.6)]
texts = ['甲摘要', '乙摘要', '丙摘要', '丁摘要', '戊摘要', '己摘要']
reads = D.feedback(MEETING, texts, results)
check('the first summary: every wrong claim and every lost point, in the order of the kinds', reads[0] == '''供参考，这是这场会议的一份较好的摘要（可能仍有错误）：
丙摘要

你上一次写的摘要有这些问题：
与会议记录不符的内容：
- 预算表周四交
会议记录里没有依据的内容：
- 预算已经批准
漏写的要点：
- 下周一开复盘会
写得不完整的要点：
- 复盘会由李经理主持
写错的要点：
- 预算表周五前交给财务

请参考以上内容，写出忠实于会议记录的会议摘要（不超过300字）。直接写摘要，不要提到你看过参考资料：''', reads[0])
check('what is right is not repeated', '王工负责预算表' not in reads[0] and '甲摘要' not in reads[0])
check('a summary without a problem is its own solution', '丙摘要' in reads[2] and '问题' not in reads[2], reads[2])
check('one that was cut off is told so', '没有写完' in reads[3] and '丙摘要' in reads[3])
check('one without a judgement is left out', 4 not in reads and len(reads) == 5)
check('too long, and copied', '太长：写了400字，上限是300字。' in reads[5] and '照抄原文太多' in reads[5])
two = D.feedback(MEETING, texts[:2], results[:2])
check('the best one of the group reads only its problems', '较好的摘要' not in two[1] and '会议没有讨论招聘' in two[1] and '乙摘要' in two[0], two[1])
alone = D.feedback(MEETING, texts[:2], results[:2], show_best=False)
check('without the best summary', '较好的摘要' not in alone[0] and '预算表周四交' in alone[0])
os.environ['GRPO_REWARD_RECALL'] = 'off'
check('without key facts only the claims', '- 预算已经批准' in D.feedback(MEETING, texts[:1], [judged(0.5, [('预算已经批准', 'unsupported')])])[0])
os.environ['GRPO_REWARD_RECALL'] = '0.5'
check('nobody has a judgement', D.feedback(MEETING, texts[4:5], results[4:5]) == {})
check('opd with show_facts: the whole list, and nothing for a meeting without one', D.key_facts(MEETING) == '供参考，这场会议的关键事实有：\n- '
      + '\n- '.join(FACTS) + '\n\n' + D.AGAIN.format(K.length_budget(MEETING)) and D.key_facts('another meeting') is None)
LONG = '说话人1: 我们先看预算。' * 1500
check('purified: the list of another meeting, and the length limit of this one', K.length_budget(LONG) != K.length_budget(MEETING)
      and D.key_facts(LONG, MEETING) == D.key_facts(MEETING).replace(D.AGAIN.format(K.length_budget(MEETING)), D.AGAIN.format(K.length_budget(LONG))))
check('the example of sdft', D.example(MEETING, '人写的摘要').startswith(D.EXAMPLE.format('人写的摘要') + '\n\n请参考以上内容'))

# ---------------------------------------------------------------- the same place for both

tokenizer = Tokenizer(sorted({*vocabulary(), *MEETING, *''.join(FACTS), *''.join(texts), *'人写的摘要周四批准'}, key=lambda w: (w not in Tokenizer.SPECIAL, w)))
source = (ROOT / 'meeting' / 'train_rl.py').read_text(encoding='utf-8')
begin, end = source.index('def build_prompt_ids('), source.index('def generate_meetings(')
trainer = dict(torch=torch, keyfacts=K, SUMMARY_SYSTEM_PROMPT=K.STUDENT_SYSTEM_PROMPT, ENABLE_THINKING=K.ENABLE_THINKING,
               diag=types.SimpleNamespace(prompt_length=lambda n: 0))
exec(source[begin:end], trainer)
prompt = trainer['build_prompt_ids'](tokenizer, MEETING, 10 ** 6)
plain, helped = tokenizer.decode(prompt[0]), tokenizer.decode(D.teacher_prompt(tokenizer, MEETING, reads[0])[0])
cut = plain.rindex('<|im_end|>\n<|im_start|>assistant')
check("the teacher reads the student's conversation with the addition at the end of the user's message",
      helped == plain[:cut] + '\n\n' + reads[0] + plain[cut:], helped)

answers = [torch.randint(0, len(tokenizer.words), (1, n)) for n in (5, 1, 9, 4, 7)]
sequences = [torch.cat((prompt, a), 1) for a in answers]
extras = {0: reads[0], 1: reads[1], 3: None, 4: D.example(MEETING, '人写的摘要')}
lesson = D.lesson(tokenizer, MEETING, prompt, sequences, dict(teacher=[(None, 1, extras)], wrong=[(None, None, {0: 'a', 4: 'b'}), (None, None, {0: 'c'})]), {3: dict(reward=0.5)})
lesson.update(zip(('teacher_sequences', 'teacher_lens'), (lesson['read']['teacher'][0][k] for k in ('sequences', 'lens'))))
check('the summaries that are left out are out, the others in order', [x.size(1) - prompt.size(1) for x in lesson['sequences']] == [5, 1, 4, 7])
check('both sides end with the same tokens', all(torch.equal(t[0, n:], x[0, lesson['prompt_len']:]) for x, t, n in
                                                zip(lesson['sequences'], lesson['teacher_sequences'], lesson['teacher_lens'])))
check('without an addition both read the same', torch.equal(lesson['teacher_sequences'][2], sequences[3]))
check('a table with several readers: a summary can be missing in some of them', [[x is None for x in r['sequences']] for r in lesson['read']['wrong']]
      == [[False, True, True, False], [False, True, True, True]])
check('what a method finds in extra stands with its summary', lesson['marks'] == [{}, {}, dict(reward=0.5), {}])


class LastTwo(nn.Module):
    """Its state at a place says which token stands there and which one before: equal states mean the same place."""

    def model(self, input_ids, use_cache):
        before = nn.functional.pad(input_ids, (1, 0))[:, :-1]
        return types.SimpleNamespace(last_hidden_state=torch.stack((input_ids, before), -1).float())


mine = D.states_before(LastTwo(), lesson['sequences'], [lesson['prompt_len']] * 4)
theirs = D.states_before(LastTwo(), lesson['teacher_sequences'], lesson['teacher_lens'])
check('to the token: the states before every token of the summary are at the same place', all(torch.equal(a, b) and len(a) == x.size(1) - prompt.size(1)
                                                                                              for a, b, x in zip(mine, theirs, lesson['sequences'])))
check('they are the states from which the summary is predicted', all(torch.equal(a[1:, 0].long(), x[0, prompt.size(1):-1]) and a[0, 0] == prompt[0, -1]
                                                                    for a, x in zip(mine, lesson['sequences'])))
off = D.states_before(LastTwo(), lesson['teacher_sequences'], [n - 1 for n in lesson['teacher_lens']])
check('this test sees a shift by one token', not torch.equal(off[0][:-1], mine[0]))

# ---------------------------------------------------------------- the update

V = len(tokenizer.words)
policy, other = Model(V, 24), Model(V, 40)  # the teacher of opd has another width


def meeting(lengths, extra):
    p = torch.randint(0, V, (1, 11))
    rows = [torch.cat((p, torch.randint(0, V, (1, n))), 1) for n in lengths]
    heads = [torch.cat((p, torch.randint(0, V, (1, k))), 1) for k in extra]
    read = lambda model, weight, heads: dict(model=model, weight=weight, lens=[h is not None and h.size(1) for h in heads],
                                             sequences=[h if h is None else torch.cat((h, x[:, 11:]), 1) for h, x in zip(heads, rows)])
    short = [torch.randint(0, V, (1, 6)) for _ in rows]
    marks = [dict(reward=float(torch.rand(())), foreign=i % 2 == 1, theirs=torch.arange(n) < i, shown=i > 0) for i, n in enumerate(lengths)]
    return dict(sequences=rows, prompt_len=11, marks=marks, read=dict(
        teacher=[read(other, 1, heads)], base=[read(third, 1, [p] * len(rows))], probe=[read(third, 1, short)],
        wrong=[read(other, None, short), read(other, None, [None, *heads[1:]])]))


third = Model(V, 24)
BATCH = [meeting([5, 9, 3, 6], [4, 0, 7, 2]), meeting([8, 1], [3, 3]), meeting([4, 7, 2], [0, 0, 0])]
TOKENS = sum(x.size(1) - m['prompt_len'] for m in BATCH for x in m['sequences'])


class Caught:
    """Keeps the gradient instead of making a step."""

    def __init__(self, model):
        self.model, self.grad = model, None

    def zero_grad(self, set_to_none=True):
        for p in self.model.parameters():
            p.grad = None

    def step(self):
        self.grad = {n: p.grad.clone() for n, p in self.model.named_parameters()}


def lessons(teacher, batch=None):
    """The batch with another model as the teacher."""
    swap = lambda m: dict(m, read=dict(m['read'], teacher=[dict(m['read']['teacher'][0], model=teacher)]))
    return [swap(m) for m in batch or BATCH]


def gradient(method, limit=2, budget=10 ** 6, piece=256, student=policy, teacher=other):
    D.PIECE, p = piece, copy.deepcopy(student)
    caught = Caught(p)
    torch.manual_seed(3)
    out = D.update(p, caught, method, lessons(teacher), limit, budget, max_norm=1e9)
    return caught.grad, out


def whole(method):
    """The same without any cutting: every answer alone, its distributions over all words in one table, and the method's own loss."""
    p = copy.deepcopy(policy)
    table = lambda model, x, n: model.lm_head(model.model(x).last_hidden_state)[0, n - 1:-1].log_softmax(-1)
    now = [table(p, x, m['prompt_len']) for m in BATCH for x in m['sequences']]
    said = {name: [] for name in BATCH[0]['read']}
    for m in BATCH:
        for name, readers in m['read'].items():
            for i in range(len(m['sequences'])):
                some = [table(r['model'], r['sequences'][i], r['lens'][i]).detach() for r in readers if r['sequences'][i] is not None]
                said[name].append(some[0] if len(some) == 1 else torch.stack([x.exp() for x in some]).mean(0).log())
    samples = [Sample(n, marks['reward'], torch.zeros(x.size(1) - 11), extra=dict({k: v for k, v in marks.items() if k != 'reward'}, tokens=x[0, 11:]))
               for n, m in enumerate(BATCH) for x, marks in zip(m['sequences'], m['marks'])]
    for i, s in enumerate(samples):
        s.extra.update({name: tables[i] for name, tables in said.items()}, row=i)
    torch.manual_seed(3)
    if method.look:
        for s in samples:
            s.extra['look'] = method.look(s, now[s.extra['row']].detach())
    loss = sum(method.loss(s, now[s.extra['row']]) for s in method.prepare(samples))
    loss.backward()
    every, wise = torch.cat(now).detach(), torch.cat(said['teacher'])
    apart, spread = method.divergence(every, wise).mean(), -(every.exp() * every).sum(-1).mean()
    return {n: x.grad for n, x in p.named_parameters()}, [float(x) for x in (loss, apart, spread, reverse_kl(every, wise).mean())]


def far(a, b):
    return max(float((a[k] - b[k]).abs().max()) for k in a) / max(float(x.abs().max()) for x in b.values())


for name, kind in DISTILL.items():
    for divergence in (forward_kl, reverse_kl, jsd):
        method = kind(divergence=divergence)
        want, told = whole(method)
        (a, _), (b, out), (c, _) = (gradient(method, piece=k) for k in (1, 3, 256))
        off = [far(g, want) for g in (a, b, c)]
        check(f'{name}, {divergence.__name__}: pieces of 1, 3 or all tokens give the gradient of the whole', max(off) < 1e-5, off)
        off = [abs(out[k] - x) / max(1, abs(x)) for k, x in zip(('loss', 'divergence', 'entropy', 'apart'), told)]
        check(f'{name}, {divergence.__name__}: loss, divergence, entropy and KL to the teacher are those of the whole', max(off) < 1e-5, off)
for name, kind in {**OPD_VARIANTS, **OPD_SCORED}.items():
    method = kind(**(dict(right=None) if hasattr(kind, 'right') else {}))
    for step in (0, 70):
        method.at(step, 100)
        want, told = whole(method)
        off = [far(gradient(method, piece=k)[0], want) for k in (1, 3, 256)]
        near = 1e-2 if name == 'fdistill' else 1e-4  # the slope of |p - q| jumps where the two are equal, and rounding decides on which side they are
        check(f'{name}, step {step} of 100: pieces of 1, 3 or all tokens give the gradient of the whole', max(off) < near and told[0] == told[0], off)
mixed = [dict(m, read=dict(m['read'], teacher=[dict(m['read']['teacher'][0], weight=1.25), dict(m['read']['base'][0], weight=-0.25)])) for m in BATCH]
D.PIECE, got = 3, Caught(copy.deepcopy(policy))
D.update(got.model, got, DISTILL['opd'](divergence=reverse_kl), mixed, 2, 10 ** 6, max_norm=1e9)
beyond = OPD_VARIANTS['gopd']()
beyond.weigh = DISTILL['opd']().weigh
check('a teacher made of two models, 1.25 of one and -0.25 of the other: opd with the reverse KL is then gopd', far(got.grad, whole(beyond)[0]) < 1e-4)
method = DISTILL['sdpo']()
want, _ = gradient(method)
off = [far(gradient(method, *how)[0], want) for how in ((1,), (4,), (4, 40))]
check('one, four or as many answers at a time as 40 tokens allow: the same gradient', max(off) < 1e-5, off)

seen, BATCH = [], [dict(m, read=dict(teacher=m['read']['teacher'])) for m in BATCH]  # from here on nothing but the teacher's table
hook = other.lm_head.register_forward_hook(lambda module, args, out: seen.append(args[0].size(0)))
gradient(method, piece=3)
hook.remove()
check('never more than a piece of an answer over the whole vocabulary: once for the loss, once for the gradient',
      max(seen) == 3 and sum(seen) == 2 * TOKENS, (max(seen), sum(seen), TOKENS))


class Small(Model):
    """Its memory is enough for one batch of more than one answer, and no longer after that."""
    left = 1

    def model(self, input_ids, use_cache=False):
        if len(input_ids) > 1:
            self.left -= 1
            if self.left < 0:
                raise torch.cuda.OutOfMemoryError
        return super().model(input_ids)


small = Small(V, 24)
small.load_state_dict(policy.state_dict())
torch.cuda.empty_cache = lambda: None
got, out = gradient(method, limit=4, student=small)
check('out of memory in the middle: fewer answers at a time, and nothing counted twice', far(got, want) < 1e-5 and out['limit'] == 1, far(got, want))

before = {n: p.clone() for n, p in other.named_parameters()}
p = copy.deepcopy(policy)
D.update(p, torch.optim.SGD(p.parameters(), lr=0.1), method, BATCH, 2, 10 ** 6)
check('the student has moved, the teacher has not and holds no gradient', not torch.equal(p.lm_head.weight, policy.lm_head.weight)
      and all(torch.equal(before[n], q) and q.grad is None for n, q in other.named_parameters()))
steps = [D.update(p, opt, method, BATCH, 2, 10 ** 6)['divergence'] for opt in [torch.optim.Adam(p.parameters(), lr=0.01)] for _ in range(30)]
check('step by step the student comes closer', steps[-1] < 0.5 * steps[0], (steps[0], steps[-1]))
sick = copy.deepcopy(other)
sick.lm_head.weight.data[0, 0] = float('nan')
q = copy.deepcopy(p)
out = D.update(q, torch.optim.SGD(q.parameters(), lr=0.1), method, lessons(sick), 2, 10 ** 6)
check('a gradient that is not finite is never applied', 'not_finite' in out and all(torch.equal(a, b) for a, b in zip(p.parameters(), q.parameters())))
twin = copy.deepcopy(p)
same = [dict(m, read=dict(teacher=[dict(model=twin, weight=1, sequences=m['sequences'], lens=[m['prompt_len']] * len(m['sequences']))])) for m in BATCH]
out = D.update(p, torch.optim.SGD(p.parameters(), lr=0.1), method, same, 2, 10 ** 6)
check('the same model that reads the same has nothing to teach', abs(out['divergence']) < 1e-6 and out['grad_norm'] < 1e-5, out)
out = D.update(p, torch.optim.SGD(p.parameters(), lr=0.0), method, BATCH, 2, 10 ** 6)
lp = lambda model, x, n: float(model.lm_head(model.model(x).last_hidden_state)[0, n - 1:-1].log_softmax(-1).gather(1, x[0, n:, None]).mean())
m = BATCH[0]
gain = lp(other, m['read']['teacher'][0]['sequences'][1], m['read']['teacher'][0]['lens'][1]) - lp(p, m['sequences'][1], 11)
check('how much likelier the teacher finds each summary, per token', abs(out['gains'][1] - gain) < 1e-5, (out['gains'][1], gain))


# ---------------------------------------------------------------- the teacher that follows

class Master:
    """As train_rl.MasterAdamW8bit: the exact weights are FP32, the model gets them rounded. Every step moves each weight by 1e-6."""

    def __init__(self, params):
        self.param_groups, self.master = [dict(params=list(params))], {}

    def build_master(self, saved=None):
        self.master = {p: (p.detach().float() if saved is None else saved[i].clone()) for i, p in enumerate(self.param_groups[0]['params'])}

    @torch.no_grad()
    def step(self, closure=None):
        for p, x in self.master.items():
            p.copy_(x.add_(1e-6))

    def state_dict(self):
        return dict(master=[x.clone() for x in self.master.values()])

    def load_state_dict(self, saved):
        self.build_master(saved['master'])


class Optimizer(D.Followed, Master):
    pass


def pair():
    student = nn.Linear(40, 50).to(torch.bfloat16)
    return student, copy.deepcopy(student).requires_grad_(False)


student, teacher = pair()
naive, exact, start = copy.deepcopy(teacher), [p.detach().double() for p in teacher.parameters()], [p.clone() for p in teacher.parameters()]
opt = Optimizer(student.parameters())
opt.build_master()
opt.attach(teacher, 0.05)
reference = [x.double() for x in opt.master.values()]
saved = None
for n in range(400):
    opt.step()
    D.follow(naive.parameters(), student.parameters(), 0.05)
    for t, s in zip(exact, reference):
        s += 1e-6
        t.lerp_(s, 0.05)
    if n == 199:
        saved = copy.deepcopy(opt.state_dict())
        half = [x.clone() for x in opt.behind]
error = max(float((a.double() - b).abs().max()) for a, b in zip(opt.behind, exact))
check('the teacher follows as the formula says, in steps far below what BF16 can hold', error < 5e-6, error)
moved = [float((p != q).float().mean()) for p, q in zip(teacher.parameters(), start)]
check('after 400 steps of 1e-6 its BF16 weights have moved', moved[0] > 0.5, moved)
still = float((naive.weight != start[0]).float().mean())
check(f'computed in BF16 {still:.0%} of them would have moved, not {moved[0]:.0%}', still < 0.5 * moved[0])
check('it is behind the student', all((s > t).all() for s, t in zip(opt.exact(), opt.behind)))
again = Optimizer(student.parameters())
again.load_state_dict(saved)
fresh = copy.deepcopy(teacher)
again.attach(fresh, 0.05)
error = max(float((a - b).abs().max()) for a, b in zip(again.behind, half))
check('from a checkpoint it goes on where it was', error < 1e-6 and again.apart is None, error)
for n in range(200):
    again.step()
error = max(float((a - b).abs().max()) for a, b in zip(again.behind, opt.behind))
check('and arrives where it would have arrived', error < 1e-6 and float((fresh.weight != teacher.weight).float().mean()) < 0.01, error)

# ---------------------------------------------------------------- who may teach

swapped = Tokenizer([*tokenizer.words[:-2], tokenizer.words[-1], tokenizer.words[-2]])
longer, shorter = Tokenizer([*tokenizer.words, '一个新词']), Tokenizer(tokenizer.words[:-1])


def refused(what, *args):
    try:
        D.require_same_words(tokenizer, V, *args)
        return False
    except SystemExit as exc:
        return what in str(exc)


class OtherChat(Tokenizer):
    def apply_chat_template(self, messages, **kw):
        return super().apply_chat_template(messages, **kw).replace('<think>\n\n</think>\n\n', '')


ends = Tokenizer(tokenizer.words)
ends.eos_token_id = ends.pad_token_id
D.require_same_words(tokenizer, V, Tokenizer(list(tokenizer.words)), V)
D.require_same_words(tokenizer, V, longer, V)
check('a teacher with the same words is accepted, and one that knows a word more', True)
check('two words exchanged: refused', refused('vocabulary', swapped, V))
check('a word the student may write is missing: refused', refused('vocabulary', shorter, V))
check('another end of a turn: refused', refused('end of an answer', ends, V))
check('another form of conversation: refused', refused('chat format', OtherChat(tokenizer.words), V))
check('another number of outputs: refused', refused('number of outputs', Tokenizer(tokenizer.words), V + 64))
with tempfile.TemporaryDirectory() as t:
    policy.save_pretrained(Path(t) / 'a')
    policy.save_pretrained(Path(t) / 'elsewhere')
    p.save_pretrained(Path(t) / 'b')
    a, moved, b = (D.identity(Path(t) / x) for x in ('a', 'elsewhere', 'b'))
    check('a teacher is known by its weights, not by its folder', a == moved != b, (a, moved, b))

print('RESULT:', 'all passed' if not failures else f'{failures} FAILED')
sys.exit(1 if failures else 0)
