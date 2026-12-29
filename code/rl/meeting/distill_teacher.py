"""The teacher's side of distillation: what it reads, and the student's step towards what it says.

The student reads the usual prompt and writes a summary. The teacher reads the same conversation, with something added at the end of the user's
message, and then exactly the tokens the student wrote. So the t-th token of the summary is the same place for both, and at every place the two
distributions over the next token can be compared. What is added:
  opd    nothing: the teacher is a stronger model. Or, with the setting show_facts, the key facts of the meeting, which makes any teacher stronger
  sdpo   what the judge found wrong with this very summary, and the best summary of the same meeting
  sdft   the summary a person wrote
The variants (rl_algos.opd, opd_scores) read these and a few more: see readings() in train_distill.py.
The student never sees it. Nothing here knows how the divergence is measured or averaged: that is the method's."""
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import mixed_keyfacts as keyfacts
from rl_algos.distill import follow, reverse_kl
from rl_algos.explore import entropy
from rl_algos.online import Sample
from rl_algos.opd import written
from rl_algos.opd_words import likelihoods, merge
from rl_update import halving, micro_slices

# ---------------------------------------------------------------- what the teacher reads. The order is that of the papers' prompts (SDPO, table 2;
# SDFT, sec. 3): the question, a solution, what was wrong, and once more the request.
FACTS = '供参考，这场会议的关键事实有：\n- {}'
EXAMPLE = '供参考，这是人工为这场会议写的摘要（可能比较简短，没有写全）：\n{}'
BETTER = '供参考，这是这场会议的一份较好的摘要（可能仍有错误）：\n{}'
PROBLEMS = '你上一次写的摘要有这些问题：\n{}'
AGAIN = '请参考以上内容，写出忠实于会议记录的会议摘要（不超过{}字）。直接写摘要，不要提到你看过参考资料：'
UNSUPPORTED, CONTRADICTED = '会议记录里没有依据的内容', '与会议记录不符的内容'
MISSING, PARTIAL, WRONG = '漏写的要点', '写得不完整的要点', '写错的要点'
TOO_LONG, COPIED = '太长：写了{}字，上限是{}字。', '照抄原文太多，应当概括。'
UNFINISHED = dict(truncated='没有写完：到长度上限时还没有结束。', empty='没有写出摘要。', markup='混入了思考标记，没有可用的摘要。')
SIBLING = '供参考，这是这场会议的一份摘要：\n{}'  # rlcsd: the same words before a better and a worse one, or their difference would say something about the words
# opcd: what is to become part of the weights. It follows the judge's rule: every key fact, nothing invented, a length limit, no copying
CONTEXT = """写会议摘要的经验：
1. 先写结论：通过了什么，否决了什么，还有什么没定。
2. 每件要办的事写清楚谁来做、做什么、什么时候之前做完。会上没说由谁负责、什么时候完成的，就不写。
3. 数字、日期、金额、人名、地点照原文写，不换算，不四舍五入。
4. 会上没有说的负责人、期限、原因、态度和结果都不要补。
5. 意见不一致时，写清楚各方怎么说，不要只写最后一种。
6. 每个议题都要写到，后半场的也一样。
7. 用自己的话概括，不照抄整句，不写寒暄和重复的话。"""
BRIEF = '请写得更短：核心议题、结论、待办、关键数字和没有解决的分歧都要保留，只去掉铺垫、重复和解释。直接写摘要：'  # crisp
VERDICT = {True: '你写过这样一份摘要：\n{}\n\n这份摘要写得好。请为这场会议再写一份同样好的摘要：',  # sdzero: the reviser reads the summary and one bit
           False: '你写过这样一份摘要：\n{}\n\n这份摘要写得不好。请找出问题，重新写一份更好的：'}
TEXTS = hashlib.sha256(json.dumps([FACTS, EXAMPLE, BETTER, PROBLEMS, AGAIN, UNSUPPORTED, CONTRADICTED, MISSING, PARTIAL, WRONG, TOO_LONG, COPIED,
                                   UNFINISHED, SIBLING, BRIEF, *VERDICT.values()], ensure_ascii=False).encode()).hexdigest()[:8]
# TEXTS is part of a run's settings; CONTEXT too, but on its own, because a file of one's own can take its place


def problems(result, facts):
    """What cost this summary points, one kind after the other, in the judge's own words. '' when it lost none."""
    if result.unfinished:
        return UNFINISHED[result.unfinished]
    claims = lambda label: [c['claim'] for c in result.claims if c['label'] == label]
    points = lambda label: [fact for fact, x in zip(facts or (), result.coverage or ()) if x == label]
    kinds = {CONTRADICTED: claims('contradicted'), UNSUPPORTED: claims('unsupported'),
             MISSING: points('missing'), PARTIAL: points('partial'), WRONG: points('contradicted')}
    parts = ['\n- '.join([title + '：', *found]) for title, found in kinds.items() if found]
    if result.length > result.budget:
        parts.append(TOO_LONG.format(result.length, result.budget))
    if (result.copied or 0) > keyfacts.COPY_FREE:
        parts.append(COPIED)
    return '\n'.join(parts)


def feedback(transcript, texts, results, show_best=True):
    """SDPO: {number of the summary: what the teacher reads about it}, for the summaries of one meeting that the judge has scored. As in the paper a
    summary without a problem is its own solution. Scores are seldom perfect here, so the solution of all others is the best of the group: better,
    not right, and the text says so. The best one only reads its problems. The summary in question is not repeated: with it in its prompt the
    teacher mostly agrees (table 6)."""
    facts, scored = keyfacts.facts_for(transcript), [i for i, r in enumerate(results) if r.parse_ok]
    best = max(scored, key=lambda i: results[i].reward, default=None)
    out = {}
    for i in scored:
        found = problems(results[i], facts)
        solution = i if not found else best if show_best and results[best].reward > results[i].reward else None
        parts = [] if solution is None else [BETTER.format(texts[solution])]
        parts += [PROBLEMS.format(found)] if found else []
        out[i] = '\n\n'.join([*parts, AGAIN.format(keyfacts.length_budget(transcript))])
    return out


def key_facts(transcript, of=None):
    """OPD with show_facts: the list the judge made of this meeting before any training, the same against which recall is counted. The student never sees
    it: it has to learn from the conversation alone what such a list would hold. None for the few meetings without a list. of: another meeting whose list is
    shown instead (purified). The length limit stays that of this meeting."""
    facts = keyfacts.facts_for(of or transcript)
    return FACTS.format('\n- '.join(facts)) + '\n\n' + AGAIN.format(keyfacts.length_budget(transcript)) if facts else None


def example(transcript, reference):
    """SDFT: what the teacher reads for every summary of a meeting that a person has summarised."""
    return EXAMPLE.format(reference) + '\n\n' + AGAIN.format(keyfacts.length_budget(transcript))


def teacher_prompt(tokenizer, transcript, extra):
    """Token ids [1, n]: the student's conversation (train_rl.build_prompt_ids) with `extra` after the student's request."""
    messages = [{'role': 'system', 'content': keyfacts.STUDENT_SYSTEM_PROMPT},
                {'role': 'user', 'content': keyfacts.student_request(transcript) + '\n\n' + extra}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=keyfacts.ENABLE_THINKING)
    return tokenizer(text, add_special_tokens=False, return_tensors='pt')['input_ids']


def lesson(tokenizer, transcript, prompt, sequences, tables, marks=None):
    """One meeting as update() takes it: the student's token sequences, and for every table of the method what is read for it.
    tables: {name: [(model, weight, {number of the summary: what is added to the prompt, or None})]}. The summaries that
    stand in the first list of 'teacher' are the lesson. A table with several readers is their weighted sum of logarithms, made whole again; with
    weight None the mean of their probabilities, and a summary may then be missing in some of them.
    marks: {number of the summary: what the method finds in extra}.
    Every reader's sequence ends with the same tokens. The summary is never turned into text and read again: that could give other tokens."""
    n, chosen = prompt.size(1), list(tables['teacher'][0][2])
    head = lambda x: prompt if x is None else teacher_prompt(tokenizer, transcript, x)
    read = {}
    for name, readers in tables.items():
        read[name] = []
        for model, weight, texts in readers:
            heads = [head(texts[i]).to(prompt.device) if i in texts else None for i in chosen]
            read[name].append(dict(model=model, weight=weight, lens=[h is not None and h.size(1) for h in heads],
                                   sequences=[h if h is None else torch.cat((h, sequences[i][:, n:]), 1) for h, i in zip(heads, chosen)]))
    return dict(sequences=[sequences[i] for i in chosen], prompt_len=n, read=read, marks=[(marks or {}).get(i, {}) for i in chosen])


# ---------------------------------------------------------------- the update

PIECE = 256  # tokens at a time: two distributions over 248,000 words and what their divergence needs take about 10 MB per token


def states_before(model, sequences, prompt_lens):
    """Per sequence the last hidden states from which its answer's tokens are predicted, [T, d]: the one before each token. Padding on the right is
    never looked at, as in rl_update.token_scores."""
    ends = [x.size(1) for x in sequences]
    ids = torch.cat([F.pad(x, (0, max(ends) - n)) for x, n in zip(sequences, ends)])
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    return [hidden[i, start - 1:end - 1] for i, (start, end) in enumerate(zip(prompt_lens, ends))]


@torch.no_grad()
def read_all(lessons, limit, token_budget):
    """Every reader reads its summaries once. What is kept are its hidden states, 2 to 8 kB per token: the table over 248,000 words is made from them when it
    is needed. Returns per lesson and summary {name of the table: [(output layer, weight, states)]}, and the limit that fitted into the memory."""
    out = []
    for m in lessons:
        kept = [defaultdict(list) for _ in m['sequences']]
        for name, readers in m['read'].items():
            for r in readers:
                there = [i for i, x in enumerate(r['sequences']) if x is not None]
                sequences, lens = [r['sequences'][i] for i in there], [r['lens'][i] for i in there]

                def work(width):
                    return [x for part in micro_slices(sequences, width, token_budget) for x in states_before(r['model'], sequences[part], lens[part])]
                if there:
                    states, limit = halving(limit, work)
                    for i, x in zip(there, states):
                        kept[i][name].append((r['model'].lm_head, r['weight'], x.clone()))  # else the whole padded batch stays in the memory
        out.append(kept)
    return out, limit


def table(readers, rows):
    """The table [T, V] of some tokens from the hidden states of its readers."""
    every = [head(x[rows]).float().log_softmax(-1) for head, _, x in readers]
    weights = [w for _, w, _ in readers]
    if weights == [1]:
        return every[0]
    if None in weights:
        return torch.stack(every).logsumexp(0) - math.log(len(every))
    return sum(w * x for w, x in zip(weights, every)).log_softmax(-1)


def cut(s, rows):
    """Some tokens in a row of a summary as a summary of its own. All losses here are sums over the tokens, so the parts add up to the whole."""
    part = lambda x: x[rows] if isinstance(x, torch.Tensor) and x.dim() else x
    extra = {k: {name: v[rows] for name, v in x.items()} if k == 'look' else part(x) for k, x in s.extra.items()}
    return replace(s, old_logp=s.old_logp[rows], adv=part(s.adv), keep=part(s.keep), extra=extra)


def cuts(s):
    """The parts in which a summary is worked on: (its tokens, the teacher's, what is different in extra). The two are the same tokens, unless the teacher
    cuts the text in its own way. Then no piece of the text (opd_words.align) is torn apart."""
    if 'pieces' not in s.extra:
        for a in range(0, s.length, PIECE):
            yield slice(a, a + PIECE), slice(a, a + PIECE), {}
        return
    mine, theirs, first = s.extra['pieces'], s.extra['their_pieces'], 0
    for i in range(1, len(mine) + 1):
        if i == len(mine) or max(mine[i][-1] - mine[first][0], theirs[i][-1] - theirs[first][0]) >= PIECE:
            a, b = mine[first][0], theirs[first][0]
            yield slice(a, mine[i - 1][-1] + 1), slice(b, theirs[i - 1][-1] + 1), dict(
                pieces=[[x - a for x in p] for p in mine[first:i]], their_pieces=[[x - b for x in p] for p in theirs[first:i]], single=s.extra['single'][first:i])
            first = i


def in_parts(s, states, head, readers, work):
    """work(part of the summary with its tables, the student's table) for every part, added up or put in a row. The tables are made when they are needed,
    thrown away, and made again for the gradient."""
    def piece(mine, rows, theirs, changes):
        some = cut(s, rows)
        with torch.no_grad():
            tables = {name: table(r, theirs) for name, r in readers.items()}
            if changes:
                said = tables['teacher'], s.extra['their_tokens'][theirs], changes['their_pieces']
                tables, changes = dict(teacher=merge(*said)), dict(changes, likely=likelihoods(*said))
        return work(replace(some, extra={**some.extra, **changes, **tables}), head(mine).float().log_softmax(-1))
    run = (lambda *x: checkpoint(piece, *x, use_reentrant=False)) if torch.is_grad_enabled() else piece
    return [run(states[rows], rows, theirs, changes) for rows, theirs, changes in cuts(s)]


def answer_loss(method, s, states, head, readers):
    """The method's loss of one summary, and what the charts show: [loss, sum of the student's entropies, sum of ln teacher / student at the written tokens,
    sum of KL(student || teacher)]. The last two are 0 for a teacher with other words."""
    def work(part, now):
        still, both = now.detach(), 'pieces' not in s.extra
        said = part.extra['teacher']
        return torch.stack((method.loss(part, now), entropy(still).sum(), (written(said, part.extra['tokens']) - written(still, part.extra['tokens'])).sum()
                            if both else now.new_zeros(()), reverse_kl(still, said).sum() if both else now.new_zeros(())))
    return torch.stack(in_parts(s, states, head, readers, work)).sum(0)


def look(method, s, states, head, readers):
    """What method.look says about every token of a summary."""
    parts = in_parts(s, states, head, readers, lambda part, now: method.look(part, now))
    return {name: torch.cat([p[name] for p in parts]) for name in parts[0]}


def update(policy, optimizer, method, lessons, limit, token_budget, max_norm=1.0):
    """One optimizer step on one batch of lessons. Returns the numbers for the log. With 'not_finite' among them no step was made."""
    readers, limit = read_all(lessons, limit, token_budget)
    samples = [[Sample(question=n, reward=float(marks.get('reward', 0.0)), old_logp=torch.zeros(x.size(1) - m['prompt_len'], device=x.device),
                       extra=dict({k: v for k, v in marks.items() if k != 'reward'}, tokens=x[0, m['prompt_len']:], place=(n, i)))
                for i, (x, marks) in enumerate(zip(m['sequences'], m['marks']))] for n, m in enumerate(lessons)]  # of old_logp only the length counts
    clean = lambda: optimizer.zero_grad(set_to_none=True)

    def one_pass(work, chosen):
        """work(summary, its hidden states, its readers) for the chosen summaries of every meeting, a few at a time."""
        def go(width):
            rows = []
            for m, group, theirs in zip(lessons, samples, readers):
                some = [i for i in range(len(group)) if (group[i].question, i) in chosen]
                for part in micro_slices([m['sequences'][i] for i in some], width, token_budget) if some else ():
                    mine = states_before(policy, [m['sequences'][i] for i in some[part]], [m['prompt_len']] * len(some[part]))
                    rows.append(work([(chosen[group[i].question, i], x, theirs[i]) for i, x in zip(some[part], mine)]))
            return rows
        return go
    everyone = [s for group in samples for s in group]
    if method.look and everyone:
        def first(some):
            for s, x, theirs in some:
                s.extra['look'] = look(method, s, x, policy.lm_head, theirs)
        with torch.no_grad():
            limit = halving(limit, one_pass(first, {s.extra['place']: s for s in everyone}))[1]
    chosen = {s.extra['place']: s for s in method.prepare(everyone)} if everyone else {}

    def learn(some):
        rows = torch.stack([answer_loss(method, s, x, policy.lm_head, theirs) for s, x, theirs in some])
        rows[:, 0].sum().backward()
        return rows.detach()
    policy.train()
    clean()
    rows, limit = halving(limit, one_pass(learn, chosen), clean)
    policy.eval()
    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm)
    every = [s for group in samples for s in group if s.extra['place'] in chosen]
    rows = torch.cat(rows).cpu() if rows else torch.zeros(0, 4)
    lengths, shares = torch.tensor([s.length for s in every]), torch.tensor([s.share for s in every])
    per_token = lambda x: float(x.sum() / lengths.sum()) if every else 0.0
    out = dict(loss=float(rows[:, 0].sum()), divergence=per_token(rows[:, 0] / shares), entropy=per_token(rows[:, 1]), apart=per_token(rows[:, 3]),
               grad_norm=float(norm), limit=limit, gains=(rows[:, 2] / lengths).tolist(), places=[s.extra['place'] for s in every])
    if not every:
        out['nothing'] = 1  # the method found nothing to learn in this batch
    elif torch.isfinite(norm):
        optimizer.step()
    else:
        out['not_finite'] = 1  # never applied: one NaN would reach every weight and the next checkpoint
    clean()
    return out


# ---------------------------------------------------------------- who the teacher is

class Followed:
    """Mixed into the student's optimizer for sdpo, sdft and the variants whose teacher is the model itself: after every step, or after every so many, the
    teacher moves by `rate` of the distance towards the student (rl_algos.distill.follow). The exact weights of both are FP32 numbers in CPU memory: in BF16 the teacher would
    never move, because 1% of a change of 1e-6 is far less than the distance between two such numbers. The teacher's are saved with the
    optimizer's state, as their difference from the student's."""
    apart = None  # the saved difference, until the teacher is attached

    def attach(self, teacher, rate, every=1, made=0):
        """After build_master or load_state_dict: a new teacher starts as the student is, a saved one where it was. made: steps before this start."""
        self.teacher, self.rate, self.every, self.made = list(teacher.parameters()), rate, every, made
        apart, self.apart = self.apart or [torch.zeros(())] * len(self.teacher), None
        self.behind = [m + d.float() for m, d in zip(self.exact(), apart, strict=True)]
        self.show()

    def exact(self):
        return [self.master[p] for g in self.param_groups for p in g['params']]

    @torch.no_grad()
    def show(self):
        for p, x in zip(self.teacher, self.behind):
            p.copy_(x)

    def step(self, closure=None):
        super().step(closure)
        self.made += 1
        if self.made % self.every == 0:
            follow(self.behind, self.exact(), self.rate)
            self.show()

    def state_dict(self):
        return dict(super().state_dict(), teacher_apart=[(x - m).to(torch.bfloat16) for x, m in zip(self.behind, self.exact())])

    def load_state_dict(self, saved, **kw):
        saved = dict(saved)
        self.apart = saved.pop('teacher_apart')
        super().load_state_dict(saved, **kw)


def require_same_words(tokenizer, outputs, other_tokenizer, other_outputs):
    """opd: refuses a teacher that means something else by the same token number, or that expects another form of conversation. outputs: over how
    many tokens the model gives a distribution. The teacher may know more words than the student, who never writes them."""
    def chat(tok):
        return tok.apply_chat_template([{'role': 'system', 'content': '甲'}, {'role': 'user', 'content': '乙'}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=keyfacts.ENABLE_THINKING)
    theirs = other_tokenizer.get_vocab()
    same = {'vocabulary': all(theirs.get(word) == number for word, number in tokenizer.get_vocab().items()),
            'end of an answer': tokenizer.eos_token_id == other_tokenizer.eos_token_id,
            'chat format': chat(tokenizer) == chat(other_tokenizer), 'number of outputs': outputs == other_outputs}
    if not all(same.values()):
        raise SystemExit(f"This teacher cannot teach this student: not the same {', '.join(k for k, yes in same.items() if not yes)}.")


def identity(folder):
    """A short name for exactly this model, wherever its folder lies: from its config and a piece of every weight file."""
    digest = hashlib.sha256((Path(folder) / 'config.json').read_bytes())
    for file in sorted(Path(folder).glob('*.safetensors')):
        size = file.stat().st_size
        with file.open('rb') as f:
            f.seek(size // 2)
            digest.update(f'{file.name} {size}'.encode() + f.read(1 << 20))
    return digest.hexdigest()[:12]
