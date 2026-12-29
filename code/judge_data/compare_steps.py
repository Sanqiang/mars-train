"""Is one validation point really better than another? Both are scored on the same meetings, so the meetings are drawn again in pairs:
the luck of which meetings are in the validation set falls out. CPU only, reads the saved answers, changes nothing.

  python compare_steps.py 0 100 200 300        every step against the one before it, and the last against the first
"""
import gzip, json, math, random, sys
from collections import defaultdict

FOLDER = '/storage/judge_sft/judge-sft-qwen38-27b-v1/validation'


def load(step):
    """meeting -> [(my reward, Luna's)] of its 8 summaries, each minus the meeting's mean. As in exam_judge.py: only the 100 meetings
    whose summaries come from one training step; an unusable answer counts as the mean of its meeting."""
    both, meetings, out = defaultdict(dict), defaultdict(list), {}
    with gzip.open(f'{FOLDER}/step_{step:04d}.jsonl.gz', 'rt', encoding='utf-8') as f:
        for r in map(json.loads, f):
            if '-train-' in r['id']:
                both[r['group'], r['summary']][r['task']] = (r['hard'] if r['soft'] is None else r['soft'], r['luna'])
    for (meeting, _), v in both.items():
        (a, x), (b, y) = v['claims'], v['coverage']
        meetings[meeting].append((None if a is None or b is None else (a + b) / 2, (x['precision'] + y['recall']) / 2))
    for meeting, pairs in meetings.items():
        known = [a for a, _ in pairs if a is not None]
        ma, mb = sum(known) / len(known) if known else 0.0, sum(b for _, b in pairs) / len(pairs)
        out[meeting] = [((ma if a is None else a) - ma, b - mb) for a, b in pairs]
    return out


def corr(parts):
    a, b = [x for p in parts for x, _ in p], [y for p in parts for _, y in p]
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def main():
    steps = [int(x) for x in sys.argv[1:]]
    data = {s: load(s) for s in steps}
    names = sorted(data[steps[0]])
    pairs = list(zip(steps, steps[1:])) + ([(steps[0], steps[-1])] if len(steps) > 2 else [])
    for old, new in pairs:
        rng, gains = random.Random(1), []
        for _ in range(2000):
            some = rng.choices(names, k=len(names))
            gains.append(corr([data[new][m] for m in some]) - corr([data[old][m] for m in some]))
        gains.sort()
        a, b = corr(list(data[old].values())), corr(list(data[new].values()))
        print(f'step {old} -> {new}: {a:.3f} -> {b:.3f}, gain {b - a:+.3f}, 95% range {gains[50]:+.3f} to {gains[1949]:+.3f}, '
              f'better in {100 * sum(g > 0 for g in gains) / 2000:.1f}% of the draws ({len(names)} meetings)')


if __name__ == '__main__':
    main()
