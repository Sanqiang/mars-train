#!/usr/bin/env python3
"""meeting/offline_data.py on small invented runs, in which it is known what has to be kept, and on real summaries of the 10-step trial.
  python tests/test_offline_data.py"""
import contextlib, importlib.util, io, json, math, os, random, subprocess, sys, tempfile
from collections import Counter
from hashlib import sha256
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'meeting'))
os.environ['RL_ALGO'] = 'grpo'
import mixed_keyfacts as keyfacts
import offline_data as D

failures = 0


def check(name, good, detail=''):
    global failures
    failures += not good
    print(('PASS ' if good else 'FAIL ') + name + ('' if good else f' :: {detail}'))


def words(n, seed):
    """A summary of n letters, for every seed another one."""
    return ''.join(random.Random(seed).choices('会议决定预算周五提交由王工负责下月上线讨论结论', k=n))


def judged(run, transcript, text, quality, unfinished=None, ok=True, key_facts=9):
    """What asdict(RewardResult) of that run holds, as far as it matters here."""
    if unfinished:
        return dict(reward=0.0, parse_ok=True, precision=None, recall=None, quality=None, unfinished=unfinished)
    if not ok:
        return dict(reward=0.0, parse_ok=False, precision=None, recall=None, quality=None, unfinished=None)
    if run == 'v1':
        return dict(reward=quality, parse_ok=True)
    out = dict(reward=quality, parse_ok=True, precision=quality + 0.02, recall=quality - 0.02, key_facts=key_facts)
    if run == 'v2r1':
        out.update(quality=quality, reward=round(quality * keyfacts.length_check(text, transcript)[0], 4), unfinished=None)
    return out


class World:
    """A folder like /storage with a data split and the rollouts of three runs."""

    def __init__(self, folder, train, validation):
        self.root, self.rows = Path(folder), {run: [] for run in D.RUNS}
        data = self.root / 'datasets' / D.SPLIT
        data.mkdir(parents=True)
        for name, some in (('train', train), ('validation', validation)):
            (data / f'{name}.jsonl').write_text(''.join(json.dumps(dict(transcript=t, meeting_id=m, reference_summary=human[0] if human else None), ensure_ascii=False)
                                                        + '\n' for t, m, *human in some), encoding='utf-8')

    def add(self, run, step, transcript, answers):
        """answers: (text, quality) or (text, quality, settings of judged)."""
        rollouts = [dict(summary=a[0], judgement=judged(run, transcript, a[0], a[1], **(a[2] if len(a) > 2 else {}))) for a in answers]
        self.rows[run].append(json.dumps(dict(transcript=transcript, global_step=step, rollouts=rollouts), ensure_ascii=False))

    def build(self):
        (self.root / 'rollouts').mkdir(exist_ok=True)
        for run, rows in self.rows.items():
            (self.root / 'rollouts' / f'{D.RUNS[run]}.jsonl').write_text(''.join(row + '\n' for row in rows), encoding='utf-8')
        D.STORAGE = self.root
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            D.main()
        return said.getvalue(), {name: D.load(name)[0] for name in ('pairs', 'groups', 'exam', 'rso', 'spin')}


def counts(said):
    """The printed table as (reason, run) -> number."""
    lines = said.splitlines()
    end = next(i for i, line in enumerate(lines) if line.startswith('transcripts with'))
    return {(' '.join(line.split()[:-3]), run): int(n) for line in lines[1:end] for run, n in zip(D.RUNS, line.split()[-3:])}


def pairs_of(line):
    return [(line['answers'][i], line['answers'][j]) for i, j in line['pairs']]


TEXTS = [f'会议{i}：' + words(400, f'm{i}') for i in range(40)]

# ---------------------------------------------------------------- what is kept, and why the rest is not
with tempfile.TemporaryDirectory() as t:
    train = [(TEXTS[i], f'M{i}') for i in range(3)] + [(TEXTS[3], 'V0')]  # the last one is a part of a validation meeting
    w = World(t, train, [(TEXTS[30], 'V0'), (TEXTS[31], 'V1')])
    w.add('v1', 5, TEXTS[0], [(words(80, 1), 1.0), (words(80, 2), 0.5)])
    w.add('v2', 180, TEXTS[0], [(words(80, 3), 0.7), (words(80, 4), 0.4), (words(80, 17), 0.6, dict(key_facts=8)),
                                  (words(80, 7), 0.5)])  # v2r1 has written the last one too
    w.add('v2', 181, TEXTS[0], [(words(80, 5), 0.9), (words(80, 6), 0.1)])
    w.add('v2r1', 3, TEXTS[0], [(words(80, 7), 0.9), (words(80, 8), 0.2), (words(80, 7), 0.9), (words(80, 9), 0.0, dict(ok=False)),
                                (words(900, 10), 0.0, dict(unfinished='truncated')), ('', 0.0, dict(unfinished='empty')),
                                ('<think>', 0.0, dict(unfinished='markup')), (' ', 0.0, dict(unfinished='truncated'))])  # the last one: only line breaks
    w.add('v2r1', 3, TEXTS[3], [(words(80, 11), 0.9), (words(80, 12), 0.2)])
    w.add('v2r1', 3, TEXTS[30], [(words(80, 13), 0.9), (words(80, 14), 0.2)])
    w.add('v2r1', 3, TEXTS[35], [(words(80, 15), 0.9), (words(80, 16), 0.2)])  # of an older split
    w.rows['v2r1'].append('{"transcript": "会议')  # the machine stopped here
    on_disk, fsync = set(), os.fsync
    os.fsync = lambda f: (fsync(f), on_disk.add(os.fstat(f).st_ino))
    said, files = w.build()
    os.fsync = fsync
    check('all six files are on the disk before the folder gets its name', len(on_disk) == 6 and {p.stat().st_ino for p in D.folder().iterdir()} == on_disk)
    want = {('used', 'v2'): 2, ('used', 'v2r1'): 3, ('recall was never measured', 'v1'): 2, ('v2 after step 180', 'v2'): 2, ('checked against other key facts than in v2r1', 'v2'): 1, ('the same text again', 'v2r1'): 1,
            ('the same text again', 'v2'): 1, ('no score from the judge', 'v2r1'): 1, ('empty, or with thinking markup', 'v2r1'): 3, ('a validation meeting', 'v2r1'): 2,
            ('not in the training data, or part of a validation meeting', 'v2r1'): 4, ('line cut short', 'v2r1'): 1}
    got = {k: n for k, n in counts(said).items() if n}
    check('every summary is counted once, with the reason', got == want, (got, want))
    every = [a for lines in files.values() for line in lines for a in line['answers']]
    check('only the first transcript is learned from', {line['meeting'] for lines in files.values() for line in lines} == {0})
    check('runs can be mixed in a pair: all are on one scale', {a['run'] for a in every} == {'v2', 'v2r1'})
    chosen = [p for line in files['pairs'] for p in pairs_of(line)]
    check('best against worst: 0.9 against the cut-off one, 0.7 against 0.2, and 0.4 has nobody left', sorted((a['score'], b['score'], b['ended']) for a, b in chosen) ==
          [(0.7, 0.2, True), (0.9, 0.0, False)], [(a['score'], b['score']) for a, b in chosen])
    before = {p.name: p.read_bytes() for p in D.folder().iterdir()}
    w.add('v2r1', 4, TEXTS[1], [(words(80, 20), 0.9), (words(80, 21), 0.2)])
    said, _ = w.build()
    check('files that are there are never changed', 'already there' in said and before == {p.name: p.read_bytes() for p in D.folder().iterdir()})

# ---------------------------------------------------------------- one scale
with tempfile.TemporaryDirectory() as t:
    w = World(t, [(TEXTS[0], 'M0'), (TEXTS[1], 'M1')], [(TEXTS[30], 'V0')])
    budget = keyfacts.length_budget(TEXTS[0])
    w.add('v2', 9, TEXTS[0], [(words(2 * budget, 1), 0.9), (words(budget, 2), 0.7)])
    w.add('v2r1', 9, TEXTS[0], [(words(round(1.25 * budget), 3), 0.8), (words(budget, 4), 0.3)])
    w.build()
    pool = {a['quality']: a for run in ('v2', 'v2r1') for a in D.read(run, *D.split()[:2], Counter(), {}, set())[0]}
    check('v2, twice the budget: half the reward', (pool[0.9]['score'], pool[0.9]['fill']) == (0.45, 2.0), pool[0.9])
    check('v2, within the budget: its reward', pool[0.7]['score'] == 0.7)
    check('v2r1, a quarter too long: its own reward', pool[0.8]['score'] == round(0.8 * 0.8, 4), pool[0.8])
with tempfile.TemporaryDirectory() as t:
    w = World(t, [(TEXTS[0], 'M0')], [(TEXTS[30], 'V0')])
    w.add('v2r1', 9, TEXTS[0], [(words(80, 1), 0.9), (words(80, 2), 0.2)])
    w.build()
    (w.root / 'rollouts' / 'baseline-mixed-v1.jsonl').unlink()
    table = Counter()
    check('v1 or v2 may be missing', D.read('v1', *D.split()[:2], table, {}, set()) == {} and table == {('the file is not there', 'v1'): 1})
    for p in D.folder().iterdir():
        p.unlink()
    D.folder().rmdir()
    w.rows['v2r1'][0] = w.rows['v2r1'][0].replace('"reward": 0.9', '"reward": 0.6')
    try:
        w.build()
        check('rewards of another scale: nothing is written', False)
    except SystemExit as stop:
        check('rewards of another scale: nothing is written', '1 of 2' in str(stop) and not D.folder().exists(), stop)

# ---------------------------------------------------------------- the pairs of one transcript
answer = lambda score, fill=0.8, ended=True: dict(text=f'{score}{fill}', ended=ended, score=score, quality=score, fill=fill, run='v2r1', step=1)
scores = lambda pool: [(a['score'], b['score']) for a, b in D.comparisons(pool)]
check('pairs: outside in', scores([answer(x) for x in (0.5, 0.9, 0.3, 0.8, 0.6)]) == [(0.9, 0.3), (0.8, 0.5)], scores([answer(x) for x in (0.5, 0.9, 0.3, 0.8, 0.6)]))
check('pairs: differences the size of the noise do not count', scores([answer(x) for x in (0.70, 0.65, 0.61, 0.60)]) == [(0.70, 0.60)])
check('pairs: at most four', len(D.comparisons([answer(i / 20) for i in range(20)])) == 4)
check('pairs: nothing to compare', D.comparisons([answer(0.5)]) == [] and D.comparisons([]) == [] and D.comparisons([answer(0.5), answer(0.55)]) == [])
long = [answer(0.10, 4.0), answer(0.12, 3.0), answer(0.0, 13.0, False), answer(0.95, 1.6)]
some = D.comparisons([answer(x) for x in (0.9, 0.8, 0.7, 0.4, 0.3, 0.2)] + long)
check('pairs: only one much too long summary, as a loser', [(a['score'], b['score']) for a, b in some] == [(0.9, 0.0), (0.8, 0.2), (0.7, 0.3)], [(a['score'], b['score']) for a, b in some])
rng = random.Random(3)
for _ in range(300):
    pool = [answer(round(rng.random(), 2), round(rng.random() * 3, 2), rng.random() < 0.9) for _ in range(rng.randint(0, 30))]
    some = D.comparisons(pool)
    used = [id(s) for p in some for s in p]
    if (len(set(used)) != len(used) or any(a['score'] - b['score'] < 0.0999 or a['fill'] > 1.5 or not a['ended'] for a, b in some)
            or sum(b['fill'] > 1.5 or not b['ended'] for _, b in some) > 1 or [a['score'] for a, _ in some] != sorted((a['score'] for a, _ in some), reverse=True)):
        check('pairs: the rules hold for random scores', False, pool)
        break
else:
    check('pairs: the rules hold for random scores', True)


# ---------------------------------------------------------------- rso: pairs of summaries as the improved model would write them
pool = [answer(x / 20) for x in range(1, 20)]
draws = [D.as_improved(pool, random.Random(seed)) for seed in range(400)]
how_often = [sum(any(s is a for a in some) for some in draws) / 400 for s in pool]
check('rso: 8 different summaries are drawn, the better the likelier', all(len({id(a) for a in some}) == 8 for some in draws) and how_often[-1] == 1 > how_often[-8] > how_often[-11] > how_often[0],
      how_often)
some = [p for d in draws for p in D.comparisons(d, D.RSO_GAP)]
check('rso: a smaller difference counts, and both sides are good', min(a['score'] - b['score'] for a, b in some) < 0.1 and sum(b['score'] for _, b in some) / len(some) > 0.55)
check('rso: with fewer summaries than wanted all are taken', len(D.as_improved(pool[:3], random.Random(0))) == 3)

# ---------------------------------------------------------------- rso: the place in the pool does not matter, only the score
twice = [dict(text=str(k), score=0.6 + 0.01 * (k % 10), ended=True) for k in range(20)]  # as if a transcript had been visited two times with the same scores
draws = [{s['text'] for s in D.as_improved(twice, random.Random(k))} for k in range(4000)]
first, second = (sum(len([x for x in some if (int(x) < 10) == early]) for some in draws) / 4000 for early in (True, False))
check('rso: what stands in front is drawn as often as what stands behind', abs(first - second) < 0.15 and abs(first + second - 8) < 1e-9, (first, second))

# ---------------------------------------------------------------- the order of things
answer = lambda score, step=1: dict(text=f'{score}{step}', score=score, quality=score, ended=True, fill=0.9, run='v2r1', step=step)
four = D.comparisons([answer(x) for x in (0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1)])
check('the first and the third pair for the first pass, the second and the fourth for the second',
      [[(a['score'], b['score']) for a, b in pairs_of(line)] for line in D.as_lines(0, four)] == [[(0.9, 0.1), (0.7, 0.3)], [(0.8, 0.2), (0.6, 0.4)]])
many = [answer(0.5 + k / 100, step) for step in range(1, 7) for k in range(2)]
check('groups: which step of a transcript comes first is drawn', len({D.by_step(many, random.Random(seed))[0][0]['step'] for seed in range(40)}) == 6)

# ---------------------------------------------------------------- spin: only what people wrote. The rest comes from the model during the training
with tempfile.TemporaryDirectory() as t:
    w = World(t, [(TEXTS[0], 'M0', '人写的摘要。'), (TEXTS[1], 'M1'), (TEXTS[2], 'M2', ' ')], [(TEXTS[30], 'V0')])
    for i in range(3):
        w.add('v2r1', 60, TEXTS[i], [(words(80, f'{i}{k}'), 0.9 - k / 10) for k in range(3)])
    lines = w.build()[1]['spin']
    check('spin: the transcript with a human summary, once for each pass, and no pairs yet', [(line['meeting'], line['pairs'], [a['text'] for a in line['answers']]) for line in lines]
          == [(0, [], ['人写的摘要。'])] * 2, lines)

# ---------------------------------------------------------------- a whole data set: 330 transcripts of 250 meetings, one of them in 14 parts
def whole(folder):
    rng = random.Random(5)
    train = [(f'会议{i}：' + words(rng.randint(60, 900), f't{i}'), 'long' if i < 14 else f'M{i % 250}') for i in range(330)]
    w = World(folder, train, [(f'验证{i}：' + words(90, f'v{i}'), f'V{i}') for i in range(5)])
    for run, visits in (('v1', 1), ('v2', 1), ('v2r1', 2)):
        for v in range(visits):
            for i in rng.sample(range(330), 330):
                step = rng.randint(1, 420 if run == 'v2r1' else 258)
                w.add(run, step, train[i][0], [(words(rng.randint(100, 1500 if run == 'v2' else 400), rng.random()), round(rng.uniform(0.3, 1), 4)) for _ in range(8)])
    return w, train


with tempfile.TemporaryDirectory() as t:
    w, train = whole(t)
    said, files = w.build()
    lines, meetings = files['pairs'], [m for _, m in train]
    first = len({line['meeting'] for line in lines})
    turn = [line['meeting'] for line in lines]
    check('two passes: every transcript comes once before any comes twice', len(set(turn[:first])) == first and max(Counter(turn).values()) == 2 and len(set(turn[first:])) == len(turn) - first)
    check('two pairs per line, four per transcript', max(len(line['pairs']) for line in lines) == 2 and max(Counter(turn).values()) * 2 == 4)
    check('no meeting dominates: 10 of its 14 parts', all(len({line['meeting'] for line in files[name] if meetings[line['meeting']] == 'long'}) == 10 for name in ('pairs', 'groups')))
    check('the better one has the higher score, by at least 0.1', all(a['score'] - b['score'] >= 0.0999 for name in ('pairs', 'groups') for line in files[name] for a, b in pairs_of(line)))
    alike = [line for name in ('groups', 'exam') for line in files[name]]
    check('groups: up to 8 finished summaries of the same step of v2r1', all(len(line['answers']) <= 8 and len({(a['step'], a['run'], a['ended']) for a in line['answers']}) == 1
          and line['answers'][0]['run'] == 'v2r1' for line in alike))
    check('groups: all pairs from 0.1 on, in the exam from 0.05 on', all(len(line['pairs']) == sum(a['score'] - b['score'] >= gap - 1e-9 for a in line['answers'] for b in line['answers'])
          for name, gap in (('groups', 0.1), ('exam', 0.05)) for line in files[name]))
    check('groups: scored without the length factor', any(a['fill'] > 1 for line in alike for a in line['answers']) and all(a['score'] == a['quality'] for line in alike for a in line['answers']))
    turn = [line['meeting'] for line in files['groups']]
    first = len(set(turn))
    check('groups: one step of every transcript, then the next one of each', len(set(turn[:first])) == first and len(turn) > 1.5 * first
          and max(Counter(turn[first:]).values()) == 1 and len({(line['meeting'], line['answers'][0]['step']) for line in files['groups']}) == len(turn), (first, len(turn)))
    exam, taught = ({meetings[line['meeting']] for line in files[name]} for name in ('exam', 'groups'))
    check('the exam has at least 100 transcripts, and none of their meetings is taught', len({line['meeting'] for line in files['exam']}) >= 100 and not exam & taught, len(files['exam']))
    spec = importlib.util.spec_from_file_location('build_judge_data', ROOT.parent / '裁判模型' / 'build_judge_data.py')
    judge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(judge)
    key = lambda text: sha256(text.encode()).hexdigest()
    theirs = judge.split([dict(phase='train', meeting=key(text)) for text, _ in train], {}, {key(text): dict(part='train', group=m, source='x') for text, m in train})
    check('it is the exam of the own judge model', set(theirs['held_out_train']) == {key(train[i][0]) for i in D.held_out(D.split()[0].values())})
    check('rso: as many lines as pairs has, or a few less, and the two passes', 0.8 < len(files['rso']) / len(files['pairs']) <= 1.05 and max(Counter(line['meeting'] for line in files['rso']).values()) == 2,
          (len(files['rso']), len(files['pairs'])))
    check('precision and recall keep their names (modpo)', all(math.isclose(a['precision'] - a['quality'], 0.02) and math.isclose(a['quality'] - a['recall'], 0.02)
          for name in ('pairs', 'rso', 'groups') for line in files[name] for a in line['answers'] if a['ended']))
    low = {name: [b['score'] for line in files[name] for _, b in pairs_of(line)] for name in ('pairs', 'rso')}
    gaps = [a['score'] - b['score'] for line in files['rso'] for a, b in pairs_of(line)]
    check('rso.jsonl is made of what was drawn: its worse ones are far better than those of pairs.jsonl, and a difference from 0.05 on counts',
          sum(low['rso']) / len(low['rso']) > sum(low['pairs']) / len(low['pairs']) + 0.2 and 0.0499 < min(gaps) < 0.0999, min(gaps))
    for name in ('pairs', 'groups', 'rso'):
        turn = [line['meeting'] for line in files[name]]
        first = turn[:len(set(turn))]
        up = sum(a < b for a, b in zip(first, first[1:])) / (len(first) - 1)
        check(f'{name}: the lines stand in a random order, not meeting by meeting', 0.35 < up < 0.65, up)
    print(said)
    raw = {p.name: p.read_bytes() for p in D.folder().iterdir()}
    for seed in ('1', '2'):  # another process, another order of sets and dictionaries
        for p in D.folder().iterdir():
            p.unlink()
        D.folder().rmdir()
        code = f'import sys; sys.path.insert(0, {str(ROOT / "meeting")!r}); import offline_data as D; from pathlib import Path; D.STORAGE = Path({t!r}); D.main()'
        subprocess.run([sys.executable, '-B', '-c', code], check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, PYTHONHASHSEED=seed))
        check(f'the same files again (hash seed {seed})', raw == {p.name: p.read_bytes() for p in D.folder().iterdir()})
    before, D.HEAT = D.folder(), 0.05
    with contextlib.redirect_stdout(io.StringIO()) as told:
        D.main()
    now = {p.name: p.read_bytes() for p in D.folder().iterdir()}
    check('another constant: other files in a folder of their own, those from before stay', D.folder() != before and 'written:' in told.getvalue() and now['rso.jsonl'] != raw['rso.jsonl']
          and now['pairs.jsonl'] == raw['pairs.jsonl'] and raw == {p.name: p.read_bytes() for p in before.iterdir()})
    D.HEAT = 0.1

# ---------------------------------------------------------------- real summaries: the 10 steps of the trial with tools, 80 meetings with 8 each
trial = sorted((ROOT.parent / '试跑生成查看' / 'site' / 'data').glob('step-*.json'))
if trial:
    with tempfile.TemporaryDirectory() as t:
        steps = [json.loads(p.read_text(encoding='utf-8')) for p in trial]
        w = World(t, [(m['transcript'], m['sha']) for some in steps for m in some], [(TEXTS[30], 'V0')])
        for step, some in enumerate(steps, 1):
            for m in some:
                full = [(r['summary'], r['judge']) for r in m['rollouts'] if r['judge'] and r['judge']['parse_ok'] and not r['judge']['unfinished'] and r['judge']['recall'] is not None]
                w.add('v2r1', step, m['transcript'], [(text, j['quality']) for text, j in full])
        D.HELD_OUT = 10
        said, files = w.build()
        print(said)
        pairs = [p for line in files['pairs'] for p in pairs_of(line)]
        longer = sum(a['fill'] > b['fill'] for a, b in pairs) / len(pairs)
        check('real summaries: each of the 80 transcripts, with 8 summaries of one step, gives a pair', len({line['meeting'] for line in files['pairs']}) == 80, len(pairs))
        check('real summaries: the better one is not mostly the longer one', 0.3 < longer < 0.6, longer)

print('RESULT:', 'all passed' if not failures else f'{failures} FAILED')
sys.exit(1 if failures else 0)
