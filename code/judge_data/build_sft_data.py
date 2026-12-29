#!/usr/bin/env python3
"""SFT data for an own judge, from the judged summaries in /storage/judge_data/v1 (made by build_judge_data.py).

One sample is one judge call: the exact prompt the paid judge got, and its final answer without any thinking.
  claims    meeting + summary    ->  {"claims":[{"claim":"...","label":"supported"}, ...]}
  coverage  key facts + summary  ->  {"coverage":[{"id":1,"label":"covered"}, ...]}

Files written inside --out (it refuses to overwrite):
  train.jsonl.gz       training
  validation.jsonl.gz  the one validation set, used before, during and after training: 100 held-out training transcripts and
                       the 32 validation meetings, 8 summaries of each, so that the ranking inside a group can be compared
  view.json, stats.json, README.txt

Reads only. Makes no judge request and starts no training.
  python3 build_sft_data.py --measure     # lengths and label shares of the whole pool, nothing written
  python3 build_sft_data.py               # the files
In the Docker image: /tmp/judge-sft/bin/python build_sft_data.py --code /notebooks/rl/meeting
"""
import argparse, ast, gzip, hashlib, json, os, random, re, sys, time, unicodedata
from collections import Counter, defaultdict
from pathlib import Path

CLAIM_LABELS = ('supported', 'unsupported', 'contradicted')
FACT_LABELS = ('covered', 'partial', 'contradicted', 'missing')
QS = (0, 10, 25, 50, 75, 90, 95, 99, 100)
SEED = 17


def norm(text):
    return re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC', text or '').casefold())


def quant(xs):
    xs = sorted(xs)
    return [xs[min(len(xs) - 1, round(q / 100 * (len(xs) - 1)))] for q in QS] if xs else []


def constants(path, names):
    """The named module-level strings of a source file, without importing it."""
    space, wanted = {}, set(names)
    for node in ast.parse(Path(path).read_text(encoding='utf-8')).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                exec(compile(ast.Module([node], []), str(path), 'exec'), {'__builtins__': {}}, space)
            except Exception:
                continue
    missing = wanted - set(space)
    if missing:
        raise RuntimeError(f'{path}: {sorted(missing)} not found')
    return {n: space[n] for n in names}


class Prompts:
    def __init__(self, code):
        a = constants(Path(code) / 'hallucination_reward.py', ('JUDGEMENT_RULES', 'TRAIN_SYSTEM_PROMPT', 'USER_TEMPLATE'))
        b = constants(Path(code) / 'mixed_keyfacts.py', ('COVERAGE_PROMPT', 'COVERAGE_HEAD', 'COVERAGE_TAIL'))
        self.claims_system, self.user = a['TRAIN_SYSTEM_PROMPT'], a['USER_TEMPLATE']
        self.coverage_system, self.head, self.tail = b['COVERAGE_PROMPT'], b['COVERAGE_HEAD'], b['COVERAGE_TAIL']

    def claims(self, transcript, summary):
        head, tail = self.user.split('{transcript}', 1)  # as the judge does: a meeting may contain template-like text
        return self.claims_system, head + transcript + tail.replace('{summary}', summary)

    def coverage(self, facts, summary):
        listing = '\n'.join(f'{n}. {f}' for n, f in enumerate(facts, 1))
        return self.coverage_system, self.head + listing + self.tail.replace('{summary}', summary)


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'))


def render(messages):
    """The chat text of Qwen3.8 with thinking off: (what the model reads, what it has to write)."""
    system, user, answer = (m['content'].strip() for m in messages)
    return (f'<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n'
            f'<|im_start|>assistant\n<think>\n\n</think>\n\n', f'{answer}<|im_end|>')


class Tok:
    def __init__(self, folder):
        from tokenizers import Tokenizer
        self.t = Tokenizer.from_file(str(Path(folder) / 'tokenizer.json'))

    def lengths(self, texts, chunk=2000):
        out = []
        for i in range(0, len(texts), chunk):
            out += [len(e.ids) for e in self.t.encode_batch(texts[i:i + chunk], add_special_tokens=False)]
        return out

    def pieces(self, text):
        return self.t.encode(text, add_special_tokens=False).tokens


def read(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def load(src):
    meetings = {m['meeting']: m for m in read(src / 'meetings.jsonl.gz')}
    rows = read(src / 'judgements.jsonl.gz')
    parts = json.loads((src / 'split.json').read_text())
    notes = Counter()
    for i, r in enumerate(rows):
        r['row'] = i
        facts = meetings[r['meeting']].get('key_facts') or []
        if r['coverage'] is not None and (len(r['coverage']) != len(facts) or any(l not in FACT_LABELS for l in r['coverage'])):
            notes['coverage does not fit the key facts, left out'] += 1
            r['coverage'] = None
        if not r['claims_clean']:
            notes['no claim left after cleaning, left out'] += 1
    return meetings, rows, parts, notes


def facts_check(storage, meetings):
    """Do the key-fact files agree? A meeting with two different lists would put labels on the wrong facts."""
    seen, differ, files = {}, set(), []
    for path in sorted((storage / 'keyfacts').rglob('*.jsonl')):
        files.append(str(path.relative_to(storage / 'keyfacts')))
        for line in open(path, encoding='utf-8'):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row.get('id'), str) and isinstance(row.get('facts'), list) and row['id'] in meetings:
                facts = [str(x) for x in row['facts']]
                if seen.setdefault(row['id'], facts) != facts:
                    differ.add(row['id'])
    return dict(files=files, meetings=len(seen), two_different_lists=len(differ)), differ


def sample(task, row, meeting, prompts):
    if task == 'claims':
        system, user = prompts.claims(meeting['transcript'], row['summary'])
        labels = [c['label'] for c in row['claims_clean']]
        answer = compact({'claims': [{'claim': c['claim'], 'label': c['label']} for c in row['claims_clean']]})
        n = len(labels)
        score = max(0.0, 1 - (labels.count('unsupported') + 1.5 * labels.count('contradicted')) / n) * min(1.0, len(row['summary'].strip()) / 40)
    else:
        system, user = prompts.coverage(meeting['key_facts'], row['summary'])
        labels = row['coverage']
        answer = compact({'coverage': [{'id': i, 'label': l} for i, l in enumerate(labels, 1)]})
        score = row['recall']
    return dict(id=f'{task}-{row["run"]}-{row["phase"]}-{row["step"]}-{row["meeting"][:10]}-{row["row"]}', task=task, run=row['run'],
                phase=row['phase'], step=row['step'], meeting=row['meeting'], candidate=row['candidate'], source=meeting.get('source'),
                score=None if score is None else round(score, 4), labels=dict(Counter(labels)),
                messages=[dict(role='system', content=system), dict(role='user', content=user), dict(role='assistant', content=answer)])


def fits(task, row):
    return bool(row['claims_clean']) if task == 'claims' else bool(row['coverage'])


def choose(rows, task, new, old, rng, avoid, length, limit):
    """`new` summaries of v2r1, spread over the early, middle and late third of that run, and `old` ones of v2 or v1 that have
    at least one mistake or miss: the perfect ones of the old runs teach little. Shorter when a meeting has fewer."""
    bad = 'supported' if task == 'claims' else 'covered'
    flawed = lambda r: any(l != bad for l in ([c['label'] for c in r['claims_clean']] if task == 'claims' else r['coverage']))
    pool, seen = [], set()
    for r in rng.sample(rows, len(rows)):
        key = norm(r['summary'])
        if key in seen or not fits(task, r) or length(task, r) > limit:
            continue
        seen.add(key)
        pool.append(r)
    pool.sort(key=lambda r: r['row'] in avoid)  # first the summaries the other task did not take
    picked = []
    late = [r for r in pool if r['run'] == 'v2r1']
    for third in rng.sample(range(3), 3):
        if len(picked) < new:
            picked += [r for r in late if min(2, (r['step'] - 1) * 3 // 420) == third][:1]
    taken = {r['row'] for r in picked}
    picked += [r for r in late if r['row'] not in taken][:max(0, new - len(picked))]
    rest = [r for r in pool if r['run'] != 'v2r1' and flawed(r)]
    first = 'v1' if task == 'claims' and rng.random() < 0.3 else 'v2'
    rest.sort(key=lambda r: r['run'] != first)
    picked += rest[:old]
    taken = {r['row'] for r in picked}
    picked += [r for r in pool if r['row'] not in taken][:max(0, new + old - len(picked))]
    return picked


def group_of_eight(rows, rng, same_step):
    """8 summaries of one meeting. Training transcripts: written in the same step, the fullest group. Validation: any steps."""
    rows = [r for r in rows if r['run'] == 'v2r1' and r['claims_clean']]
    if same_step:
        by = defaultdict(list)
        for r in rows:
            by[r['step']].append(r)
        if not by:
            return []
        full = max(len(g) for g in by.values())
        rows = by[rng.choice(sorted(s for s, g in by.items() if len(g) == full))]
    return rng.sample(rows, min(8, len(rows)))


def shares(samples):
    out = {}
    for task, names in (('claims', CLAIM_LABELS), ('coverage', FACT_LABELS)):
        c = Counter()
        for s in samples:
            if s['task'] == task:
                c.update(s['labels'])
        n = sum(c.values())
        if n:
            out[task] = dict(n=n, **{l: round(c[l] / n, 4) for l in names})
    return out


def table(name, samples):
    lines = [f'== {name}: {len(samples)} samples, {len({s["meeting"] for s in samples})} transcripts, {sum(s["n_tokens"] for s in samples)/1e6:.1f} M tokens']
    for task in ('claims', 'coverage'):
        mine = [s for s in samples if s['task'] == task]
        if mine:
            lines.append(f'  {task}: {len(mine)}  runs {dict(Counter(s["run"] for s in mine))}')
            lines.append(f'    total tokens {quant([s["n_tokens"] for s in mine])} sum {sum(s["n_tokens"] for s in mine)/1e6:.1f} M')
            lines.append(f'    answer tokens {quant([s["n_answer"] for s in mine])} sum {sum(s["n_answer"] for s in mine)/1e6:.2f} M')
            lines.append(f'    labels {shares(mine).get(task)}')
            scores = [s['score'] for s in mine if s['score'] is not None]
            lines.append(f'    score {[round(x, 2) for x in quant(scores)]}')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--storage', default='/storage')
    ap.add_argument('--code', default='/notebooks/baseline-mixed-v2r1')
    ap.add_argument('--tokenizer', default='/storage/judge_data/qwen38_tokenizer')
    ap.add_argument('--out', default='/storage/judge_data/sft_v1')
    ap.add_argument('--claims', default='2+1', help='summaries per training transcript: from v2r1 + from v2 or v1')
    ap.add_argument('--coverage', default='2+1')
    ap.add_argument('--max-tokens', type=int, default=20480)
    ap.add_argument('--measure', action='store_true')
    args = ap.parse_args()
    began, rng = time.time(), random.Random(SEED)
    storage, out = Path(args.storage), Path(args.out)
    if out.exists() and not args.measure:
        sys.exit(f'{out} is there already: nothing done')
    prompts, tok = Prompts(args.code), Tok(args.tokenizer)
    meetings, rows, parts, notes = load(storage / 'judge_data' / 'v1')
    check, differ = facts_check(storage, meetings)
    print(f'{len(rows)} judged summaries, {len(meetings)} transcripts, {time.time()-began:.0f}s; notes {dict(notes)}; key facts {check}', flush=True)
    for r in rows:
        if r['meeting'] in differ:
            r['coverage'] = None

    # token counts of the parts: exact enough to choose with, the chosen samples are counted again in full
    ids = sorted(meetings)
    t_len = dict(zip(ids, tok.lengths([meetings[m]['transcript'] for m in ids])))
    f_len = dict(zip(ids, tok.lengths(['\n'.join(meetings[m].get('key_facts') or []) for m in ids])))
    s_len = tok.lengths([r['summary'] for r in rows])
    a_len = tok.lengths([compact({'claims': [{'claim': c['claim'], 'label': c['label']} for c in r['claims_clean']]}) for r in rows])
    p_claims = tok.lengths([prompts.claims_system + prompts.user])[0] + 30
    p_cover = tok.lengths([prompts.coverage_system + prompts.head + prompts.tail])[0] + 30

    def length(task, r):
        i = r['row']
        if task == 'claims':
            return p_claims + t_len[r['meeting']] + s_len[i] + a_len[i]
        facts = len(meetings[r['meeting']].get('key_facts') or [])
        return p_cover + f_len[r['meeting']] + 3 * facts + s_len[i] + 10 * facts

    print(f'counted tokens, {time.time()-began:.0f}s. quantiles are {" ".join(f"p{q}" for q in QS)}', flush=True)
    print(f'prompt tokens: claims {p_claims}, coverage {p_cover}')
    print(f'transcript tokens (every transcript once) {quant(list(t_len.values()))}; characters {quant([len(m["transcript"]) for m in meetings.values()])}')
    print(f'key facts per transcript {quant([len(m.get("key_facts") or []) for m in meetings.values()])}')
    for run in ('v1', 'v2', 'v2r1'):
        mine = [r for r in rows if r['run'] == run]
        print(f'{run}: summary tokens {quant([s_len[r["row"]] for r in mine])}; claims answer tokens {quant([a_len[r["row"]] for r in mine])}; '
              f'claims sample total {quant([length("claims", r) for r in mine])}; coverage sample total {quant([length("coverage", r) for r in mine if r["coverage"]])}')
    for limit in (8192, 12288, 16384, 20480, 24576):
        print(f'claims samples over {limit} tokens: {sum(length("claims", r) > limit for r in rows)/len(rows):.2%}')
    print('pieces of an answer:', tok.pieces('{"claims":[{"claim":"会议于周一召开","label":"supported"},{"claim":"预算已批准","label":"unsupported"},{"claim":"由王工负责","label":"contradicted"}]}'))
    print('pieces of an answer:', tok.pieces('{"coverage":[{"id":1,"label":"covered"},{"id":2,"label":"partial"},{"id":3,"label":"missing"},{"id":12,"label":"contradicted"}]}'))
    if args.measure:
        return

    held = set(parts['validation']) | set(parts['held_out_train']) | set(parts['linked_to_validation'])
    by = defaultdict(list)
    for r in rows:
        by[r['meeting']].append(r)
    (cn, co), (vn, vo) = (tuple(map(int, x.split('+'))) for x in (args.claims, args.coverage))
    train = []
    for m in sorted(by):
        if m in held:
            continue
        mine = [r for r in by[m] if r['phase'] == 'train']
        a = choose(mine, 'claims', cn, co, rng, set(), length, args.max_tokens)
        b = choose(mine, 'coverage', vn, vo, rng, {r['row'] for r in a}, length, args.max_tokens) if meetings[m].get('key_facts') else []
        train += [sample('claims', r, meetings[m], prompts) for r in a] + [sample('coverage', r, meetings[m], prompts) for r in b]
    order = sorted(m for m in parts['held_out_train'] if m in by)
    rng.shuffle(order)
    # Until 2026-12-21 the first 40 of them were a separate small check with 2 summaries each. Their draws are still made here,
    # so that the other 92 transcripts keep the summaries they had, and the 40 get their groups of 8 from a generator of their own.
    first, others, second = order[:40], order[40:], random.Random(SEED + 1)
    for m in first:
        pool = [r for r in by[m] if r['run'] == 'v2r1' and r['claims_clean']]
        rng.sample(pool, min(2, len(pool)))
    validation = []
    for m, same, draw in ([(m, True, rng) for m in others] + [(m, False, rng) for m in sorted(parts['validation']) if m in by]
                          + [(m, True, second) for m in first]):
        for r in group_of_eight(by[m], draw, same):
            validation += [dict(sample(t, r, meetings[m], prompts), group=m[:10], luna=dict(precision=r['precision'], recall=r['recall'],
                           length_factor=r['length_factor'], reward=r['reward'])) for t in ('claims', 'coverage') if fits(t, r)]
    rng.shuffle(train)
    sets = dict(train=train, validation=validation)
    for name, samples in sets.items():
        texts = [render(s['messages']) for s in samples]
        for s, a, b in zip(samples, tok.lengths([x for x, _ in texts]), tok.lengths([y for _, y in texts])):
            s['n_tokens'], s['n_answer'] = a + b, b
    # every promise the files make
    groups = lambda xs: {s['meeting'] for s in xs}
    problems = []
    if groups(train) & held:
        problems.append('a held-out transcript is in the training file')
    if len({s['group'] for s in validation}) != len(groups(validation)):
        problems.append('two validation transcripts share a group name')
    for name, samples in sets.items():
        if len({s['id'] for s in samples}) != len(samples):
            problems.append(f'{name}: an id appears twice')
        for s in samples:
            obj = json.loads(s['messages'][2]['content'])
            if s['task'] == 'claims' and not all(set(c) == {'claim', 'label'} and c['label'] in CLAIM_LABELS for c in obj['claims']):
                problems.append(f'{s["id"]}: bad answer')
            if s['task'] == 'coverage' and [c['id'] for c in obj['coverage']] != list(range(1, len(meetings[s['meeting']]['key_facts']) + 1)):
                problems.append(f'{s["id"]}: bad answer')
    if max(s['n_tokens'] for s in train) > args.max_tokens:
        over = [s for s in train if s['n_tokens'] > args.max_tokens]
        print(f'{len(over)} training samples are over {args.max_tokens} tokens after the exact count: left out')
        train[:] = [s for s in train if s['n_tokens'] <= args.max_tokens]
    template = 'not checked'
    try:
        from transformers import AutoTokenizer
        t = AutoTokenizer.from_pretrained(args.tokenizer)
        same = sum(t.apply_chat_template(s['messages'], tokenize=False, enable_thinking=False) == ''.join(render(s['messages'])) + '\n'
                   for s in train[:200])
        template = f'{same} of {len(train[:200])} samples equal to the official chat template'
        if same != len(train[:200]):
            problems.append('chat text differs from the official template')
    except Exception as exc:
        template = f'not checked: {type(exc).__name__}: {str(exc)[:200]}'
    text = '\n'.join(table(n, s) for n, s in sets.items())
    text += f'\nsources, training transcripts: {dict(Counter(meetings[m].get("source") or "unknown" for m in groups(train)))}'
    text += f'\nsources, validation transcripts: {dict(Counter(meetings[m].get("source") or "unknown" for m in groups(validation)))}'
    everyone = {m for m in by if m not in held}
    text += f'\ntraining transcripts without a claims sample (too long): {len(everyone - {s["meeting"] for s in train if s["task"] == "claims"})} of {len(everyone)}; without a coverage sample: {len(everyone - {s["meeting"] for s in train if s["task"] == "coverage"})}'
    text += f'\ntraining samples from the last third of v2, where that run fell apart: {sum(s["run"] == "v2" and s["step"] > 173 for s in train)}'
    text += f'\nlabels changed by the majority vote in the training file: {sum(1 for s in train if s["task"] == "claims" for c in rows[int(s["id"].rsplit("-", 1)[1])]["claims_clean"] if "original" in c)}'
    text += f'\nvalidation groups of 8: {sum(v == 8 for v in Counter(s["group"] for s in validation if s["task"] == "claims").values())} of {len(groups(validation))}'
    text += f'\nchat template: {template}\nproblems: {problems or "none"}'
    print(text, flush=True)
    if problems:
        sys.exit('nothing written')
    out.mkdir(parents=True)
    for name, samples in sets.items():
        with gzip.open(out / f'{name}.jsonl.gz', 'wt', encoding='utf-8') as f:
            for s in samples:
                f.write(compact(s) + '\n')
    (out / 'view.json').write_text(json.dumps(view(sets, meetings, rows), ensure_ascii=False))
    (out / 'stats.json').write_text(json.dumps(dict(report=text, arguments=vars(args), shares={n: shares(s) for n, s in sets.items()},
                                    validation=sorted(groups(validation))), ensure_ascii=False, indent=1))
    (out / 'README.txt').write_text(__doc__ + '\nPrivate: do not publish or share (made with a third-party judge).\n')
    print(f'wrote {out} ({sum(p.stat().st_size for p in out.iterdir())/1e6:.0f} MB) in {time.time()-began:.0f}s')


def view(sets, meetings, rows):
    """A few samples to look at: whole prompts and answers, from every kind."""
    rng, out = random.Random(3), []
    size = lambda s: len(meetings[s['meeting']]['transcript'])
    full = lambda s: s['task'] == 'claims' and all(s['labels'].get(l) for l in CLAIM_LABELS)
    pick = lambda name, test, n: rng.sample([s for s in sets[name] if test(s)], min(n, sum(map(test, sets[name]))))
    chosen = [('train', s) for s in pick('train', lambda s: s['run'] == 'v2r1' and full(s) and size(s) < 3500, 3)]
    chosen += [('train', s) for s in pick('train', lambda s: s['run'] == 'v2r1' and s['task'] == 'coverage' and len(s['labels']) > 2 and size(s) < 3500, 2)]
    chosen += [('train', s) for s in pick('train', lambda s: s['run'] == 'v2' and s['task'] == 'claims' and s['score'] < 0.3 and size(s) < 3500, 1)]
    chosen += [('train', s) for s in pick('train', lambda s: s['run'] == 'v1' and s['task'] == 'claims' and size(s) < 3500, 1)]
    chosen += [('validation', s) for s in pick('validation', lambda s: full(s) and size(s) < 3500, 1)]
    for name, s in chosen:
        out.append(dict(s, file=name))
    return out


if __name__ == '__main__':
    main()
