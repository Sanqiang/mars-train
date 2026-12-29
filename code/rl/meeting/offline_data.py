#!/usr/bin/env python3
"""The training data of the offline methods: summaries of the finished runs v1, v2 and v2r1, which the judge has already scored.

  python offline_data.py      prints what is kept, what is not and why, and writes the files once. Needs neither a GPU nor the judge.

One scale. The runs were paid with three rewards: v1 by precision alone, v2 by the mean of precision and recall, v2r1 by that mean times a factor
for the length. A score here is always v2r1's reward. For v2 only the factor is missing and is computed from the text; the judge's instructions
were the same. For v2r1 the same calculation has to give back the reward in the file, or nothing is written.
  v1 is left out. Nobody asked which key facts its summaries state, and by precision alone the shortest win: the opposite of what counts now.
  v2 counts up to step 180, then it began to fall apart. The later text is nothing this model would ever write, so it would learn nothing from it.
  Summaries that were cut off (only v2r1 kept them) have the score 0 and can only lose.

One prompt. v2's request did not name a length limit, v2r1's does. Every summary is learned as an answer to v2r1's prompt, the one validation uses.
For a summary of v2 this pretends that it was written although the limit stood in the request. That is fine for comparisons and demonstrations, which
only say what is a better answer to this prompt. It would be wrong for a method that needs to know how likely its writer found the text.

pairs.jsonl    for dpo, its variants, kto and best_of_n: per transcript its best summary against its worst, the second best against the second
               worst and so on, whatever run and step they come from
rso.jsonl      for rso: first some summaries are drawn by their scores (statistical rejection sampling: the better the likelier), then the same with these
               alone. So the worse ones are not bad, only not as good. The paper draws from 64 new answers of the base model, this from what the
               finished runs have left of a transcript
spin.jsonl     for spin: only the summary a person wrote, for the transcripts that have one. The others are written by the model during the training
groups.jsonl   for the reward model: 8 summaries that v2r1 wrote at the same step, as GRPO would ask it to rank them. First one step of every
               transcript, then another one of each, as far as there are any
exam.jsonl     the same for 100 transcripts whose meetings are in no line of groups.jsonl
A line is one transcript with some of its answers and the pairs among them, (better, worse) as positions. The trainer takes the lines in their order."""
import json
import os
import random
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # rl_algos stands next to this folder
os.environ['RL_ALGO'] = 'grpo'  # mixed_split and train_rl want the name of an online method; nothing the offline trainer uses of them depends on it
import mixed_keyfacts as keyfacts
from mixed_split import SPLIT
from rl_algos.choose import rejection_sampling

STORAGE = Path(os.getenv('RL_STORAGE', '/storage'))  # as in train_rl.py
RUNS = dict(v1='baseline-mixed-v1', v2='baseline-mixed-v2', v2r1='baseline-mixed-v2r1')
V2_SOUND = 180  # its KL and gradients grew from step 200 on, the share of copied text from 183 on
# The smallest difference between two scores that counts. The judge scored 102 summaries twice; its two precisions were 0.04 apart on average, 0.10 in
# one case of ten. With such noise added to the scores of 80 real meetings 1 to 2% of the pairs from 0.05 on are the wrong way round, and up to 10% if the
# noise is one and a half times as large (recall was never tested). From 0.1 on it is less than 0.1%, and up to 3%. One key fact is worth 0.02 to 0.07.
MIN_GAP = 0.1
EXAM_GAP = 0.05  # as in the exam of the own judge model (exam_judge.py), so that the two can be compared
PER_TRANSCRIPT = 4  # pairs
PARTS = 10  # transcripts of the same meeting: the parts of a long one share their meeting_id, and none may dominate
# Summaries longer than FAR budgets, and those that were cut off, can only lose, and only once per transcript. v2's are up to four budgets long: they would
# be the worst everywhere, and all there would be to learn is to write less.
FAR = 1.5
GROUP, HELD_OUT, SEED = 8, 100, 17
# rso: how many summaries are drawn, and how fast the chance falls: one that is HEAT below the best is accepted with 37%. The scores of a meeting have a std of
# 0.07. Among the summaries that are left the differences are smaller, so the gap has to be too: about the judge's noise.
DRAWN, HEAT, RSO_GAP = 8, 0.1, 0.05
FORMAT = 2  # goes up when a file is added or a line holds something new


def folder():
    """The name changes with the rules of scoring, with the prompt and with the constants above, so files that belong to other rules are never used."""
    rules = [FORMAT, V2_SOUND, MIN_GAP, EXAM_GAP, PER_TRANSCRIPT, PARTS, FAR, GROUP, HELD_OUT, SEED, DRAWN, HEAT, RSO_GAP]
    return STORAGE / 'offline' / f'{SPLIT}-{keyfacts.SCORING}-{sha256(json.dumps(rules).encode()).hexdigest()[:6]}'


def load(name):
    """The lines of one of the files, and a mark that changes with their contents."""
    raw = (folder() / f'{name}.jsonl').read_bytes()
    return [json.loads(line) for line in raw.splitlines()], sha256(raw).hexdigest()[:12]


# ---------------------------------------------------------------- reading

def split():
    """transcript -> (its place in the training data, its meeting), the transcripts of validation, and place -> the summary a person wrote, for those that have
    one. No part of a validation meeting is in the first."""
    rows = {part: [json.loads(line) for line in open(STORAGE / 'datasets' / SPLIT / f'{part}.jsonl', 'rb')] for part in ('train', 'validation')}
    held = {r['meeting_id'] for r in rows['validation']}
    train = {r['transcript']: (i, r['meeting_id']) for i, r in enumerate(rows['train']) if r['meeting_id'] not in held}
    validation = {r['transcript'] for r in rows['validation']}
    human = {i: r['reference_summary'].strip() for i, r in enumerate(rows['train']) if isinstance(r.get('reference_summary'), str) and r['reference_summary'].strip()}
    return {t: place for t, place in train.items() if t not in validation}, validation, human


def why_not(run, step, text, judged, facts):
    """The first reason against a summary of a training meeting. None: it can be used. facts: how many key facts v2r1 checked for this meeting."""
    if run == 'v2' and step > V2_SOUND:
        return f'v2 after step {V2_SOUND}'
    if not judged['parse_ok']:
        return 'no score from the judge'
    if judged.get('unfinished') in ('empty', 'markup') or not text.strip():
        return 'empty, or with thinking markup'
    if judged.get('unfinished') is None and judged.get('recall') is None:
        return 'recall was never measured'
    if run == 'v2' and facts not in (None, judged['key_facts']):
        return 'checked against other key facts than in v2r1'


def read(run, train, validation, table, facts, seen):
    """The usable summaries of one run, by the place of their transcript. table counts all of them: (reason or 'used', run). facts: the number of key
    facts of each meeting, filled in by v2r1, which is therefore read first. seen: all texts that are used already, also those of the other runs."""
    pools, checked, wrong = defaultdict(list), 0, 0
    path = STORAGE / 'rollouts' / f'{RUNS[run]}.jsonl'
    if not path.is_file():
        if run == 'v2r1':
            raise SystemExit(f'No old summaries: {path}. In the Docker image, "train-data rollouts" brings them.')
        table['the file is not there', run] += 1  # the older runs are welcome, but nothing depends on them
        return pools
    for line in open(path, 'rb'):
        try:
            record = json.loads(line)
        except ValueError:  # the machine stopped while this line was written
            table['line cut short', run] += 1
            continue
        transcript, step = record['transcript'], record['global_step']
        place = train[transcript][0] if transcript in train else None
        for answer in record['rollouts']:
            judged, text = answer['judgement'], answer['summary']
            if place is None:
                reason = 'a validation meeting' if transcript in validation else 'not in the training data, or part of a validation meeting'
            else:
                reason = why_not(run, step, text, judged, facts.get(place)) or ('the same text again' if (place, text) in seen else None)
            table[reason or 'used', run] += 1
            if reason:
                continue
            seen.add((place, text))
            ended = judged.get('unfinished') is None
            quality = 0.0 if not ended else judged['reward'] if judged.get('quality') is None else judged['quality']  # before the length factor
            factor, length, budget = keyfacts.length_check(text, transcript)
            score = round(quality * factor, 4)
            if run == 'v2r1':
                checked, wrong = checked + 1, wrong + (abs(score - judged['reward']) > 1e-4)
                if ended:
                    facts[place] = judged['key_facts']
            pools[place].append(dict(text=text, ended=ended, score=score, quality=quality, fill=round(length / budget, 3), run=run, step=step,
                                     precision=judged.get('precision') or 0.0, recall=judged.get('recall') or 0.0))
    if wrong:
        raise SystemExit(f'{wrong} of {checked} summaries of v2r1 do not get their own reward back: they were scored with another length budget')
    return pools


# ---------------------------------------------------------------- choosing

def comparisons(pool, gap=MIN_GAP):
    """Up to PER_TRANSCRIPT pairs of one transcript, the best against the worst first. Every summary is in one pair at most."""
    too_long = lambda s: not s['ended'] or s['fill'] > FAR
    ranked = sorted(pool, key=lambda s: -s['score'])
    worst, longs = [], 0
    for s in reversed(ranked):
        longs += too_long(s)
        if not too_long(s) or longs == 1:
            worst.append(s)
    return [(a, b) for a, b in list(zip([s for s in ranked if not too_long(s)], worst))[:PER_TRANSCRIPT] if a['score'] - b['score'] > gap - 1e-9]


def as_improved(pool, rng):
    """rso: summaries of one transcript as the improved model would write them. Those that were cut off have the score 0 and are practically never drawn. Shuffled
    first: the drawing stops as soon as it has enough, so what stands in front has better chances, and the pool is in the order of the steps."""
    pool = rng.sample(pool, len(pool))
    return [pool[i] for i in rejection_sampling([s['score'] for s in pool], DRAWN, HEAT, rng.random)]


def demonstration(place, text, transcript):
    """spin: the summary a person wrote. Its score is not known, and nothing uses it."""
    _, length, budget = keyfacts.length_check(text, transcript)
    return dict(meeting=place, answers=[dict(text=text, ended=True, score=1.0, fill=round(length / budget, 3), run='human', step=0)], pairs=[])


def as_lines(place, pairs):
    """Two lines per transcript, for the first and the second pass through the meetings, so that a batch sees each meeting with 2 pairs."""
    return [dict(meeting=place, answers=[a for a, _ in some] + [b for _, b in some], pairs=[[k, len(some) + k] for k in range(len(some))])
            for some in (pairs[0::2], pairs[1::2])]


def by_step(pool, rng):
    """The summaries of every step at which v2r1 wrote some for this transcript, in a random order. Cut-off ones do not take part: their 0 comes from the
    code, not from the judge. So does the length factor, therefore the judge's part of the reward is what a reward model has to learn."""
    steps = defaultdict(list)
    for s in pool:
        if s['run'] == 'v2r1' and s['ended']:
            steps[s['step']].append(dict(s, score=s['quality']))
    out = [some[:GROUP] for _, some in sorted(steps.items()) if len(some) > 1]
    rng.shuffle(out)
    return out


def ranking(place, group, gap):
    pairs = [[i, j] for i, a in enumerate(group) for j, b in enumerate(group) if a['score'] - b['score'] > gap - 1e-9]
    return dict(meeting=place, answers=group, pairs=pairs)


def held_out(places):
    """The transcripts of the exam: the same 100 as in the exam of the own judge model (build_judge_data.split). Whole meetings, none in many parts."""
    parts = defaultdict(list)
    for place, meeting in places:
        parts[meeting].append(place)
    order, chosen = sorted(parts), []
    random.Random(SEED).shuffle(order)
    for meeting in order:
        if len(chosen) < HELD_OUT and len(parts[meeting]) <= 10:
            chosen += parts[meeting]
    return set(chosen)


def choose(pools, train, human):
    """The lines of the files, in a random order that is always the same, and how many transcripts PARTS left out."""
    rng, parts, names = random.Random(SEED), defaultdict(list), {place: transcript for transcript, (place, _) in train.items()}
    draw, drawn, people = random.Random(SEED + 1), ([], []), []  # with random numbers of its own: the other files do not depend on these
    for place, meeting in sorted(train.values()):
        if place in pools:
            parts[meeting].append(place)
    exam, passes, groups, left = held_out(train.values()), ([], []), defaultdict(list), 0
    for meeting in sorted(parts):
        some = rng.sample(parts[meeting], min(PARTS, len(parts[meeting])))
        left += len(parts[meeting]) - len(some)
        for place in some:
            for lines, line in zip(passes, as_lines(place, comparisons(pools[place]))):
                lines.append(line)
            for lines, line in zip(drawn, as_lines(place, comparisons(as_improved(pools[place], draw), RSO_GAP))):
                lines.append(line)
            if place in human:
                people.append(demonstration(place, human[place], names[place]))
            for turn, some in enumerate(by_step(pools[place], rng) if place not in exam else ()):
                groups[turn].append(ranking(place, some, MIN_GAP))
    for lines in (*passes, *groups.values()):
        rng.shuffle(lines)
    for lines in drawn:
        draw.shuffle(lines)
    tests = [ranking(place, max(by_step(pools[place], rng), key=len, default=[]), EXAM_GAP) for place in sorted(exam) if place in pools]
    full = lambda lines: [line for line in lines if line['pairs']]
    return dict(pairs=full(passes[0]) + full(passes[1]), groups=full([line for turn in sorted(groups) for line in groups[turn]]), exam=full(tests),
                rso=full(drawn[0]) + full(drawn[1]), spin=draw.sample(people, len(people)) + draw.sample(people, len(people))), left


# ---------------------------------------------------------------- telling

def about(name, lines, meetings):
    """What is in a file, in a few numbers. Above all: are the better summaries the longer ones? The losses would learn that first."""
    pairs = [(line['answers'][i], line['answers'][j]) for line in lines for i, j in line['pairs']]
    mean = lambda values: sum(values) / len(values)
    if name == 'spin' and lines:
        return f"{name}: {len(lines)} lines, summaries that people wrote for {len({line['meeting'] for line in lines})} transcripts, twice each; length/budget {mean([line['answers'][0]['fill'] for line in lines]):.2f}"
    if not pairs:
        return f'{name}: empty'
    middle = lambda values: sorted(values)[len(values) // 2]
    side = lambda which: (f"score {mean([p[which]['score'] for p in pairs]):.3f}, length/budget {mean([min(p[which]['fill'], 9) for p in pairs]):.2f}, "
                          f"step {middle([p[which]['step'] for p in pairs])} (middle), from " +
                          ' and '.join(f'{run} {n / len(pairs):.0%}' for run, n in Counter(p[which]['run'] for p in pairs).most_common()))
    gaps = sorted(a['score'] - b['score'] for a, b in pairs)
    share = lambda what: mean([what(a, b) for a, b in pairs])
    return '\n'.join((
        f"{name}: {len(lines)} lines, {len(pairs)} pairs of {sum(len(line['answers']) for line in lines)} summaries, "
        f"{len({line['meeting'] for line in lines})} transcripts, {len({meetings[line['meeting']] for line in lines})} meetings",
        f'  better: {side(0)}', f'  worse:  {side(1)}',
        f'  apart by {gaps[0]:.2f} to {gaps[-1]:.2f}, middle {gaps[len(gaps) // 2]:.2f}; the better one is the longer one in '
        f"{share(lambda a, b: a['fill'] > b['fill']):.0%}",
        f"  the worse one was cut off in {share(lambda a, b: not b['ended']):.1%}, longer than {FAR} budgets in "
        f"{share(lambda a, b: b['ended'] and b['fill'] > FAR):.1%}"))


def as_text(table):
    """The table of what is kept and what is not: a line per reason, a column per run."""
    reasons = sorted({reason for reason, _ in table}, key=lambda r: (r != 'used', -sum(table[r, run] for run in RUNS)))
    width = max(map(len, reasons))
    rows = [f'{"summaries":{width}}' + ''.join(f'{run:>9}' for run in RUNS)]
    rows += [f'{reason:{width}}' + ''.join(f'{table[reason, run]:9}' for run in RUNS) for reason in reasons]
    return '\n'.join(rows)


def main():
    if folder().exists():
        print((folder() / 'report.txt').read_text(encoding='utf-8') + f'\nThese files are already there: {folder()}')
        return
    train, validation, human = split()
    table, pools, facts, seen = Counter(), defaultdict(list), {}, set()
    for run in reversed(RUNS):
        for place, some in read(run, train, validation, table, facts, seen).items():
            pools[place] += some
    files, left = choose(pools, train, human)
    meetings = dict(train.values())
    report = '\n'.join((
        as_text(table), f'transcripts with a usable summary: {len(pools)} of {len(train)}, left out because {PARTS} of the same meeting are in: {left}',
        *(about(name, lines, meetings) for name, lines in files.items())))
    print(report)
    texts = {f'{name}.jsonl': ''.join(json.dumps(line, ensure_ascii=False) + '\n' for line in lines) for name, lines in files.items()}
    new = folder().with_name(folder().name + '.part')
    new.mkdir(parents=True, exist_ok=True)
    for name, text in {**texts, 'report.txt': report}.items():
        with open(new / name, 'w', encoding='utf-8') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())  # on the disk before the folder gets its name: it is complete, or not there at all
    new.rename(folder())
    print('written:', folder())


if __name__ == '__main__':
    main()
