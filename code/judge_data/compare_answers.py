#!/usr/bin/env python3
"""Two validations of the same model, sample by sample: are the answers the same?  python compare_answers.py A.jsonl.gz B.jsonl.gz"""
import gzip, json, sys
a, b = ({r['id']: r for r in map(json.loads, gzip.open(p, 'rt', encoding='utf-8'))} for p in sys.argv[1:3])
both = sorted(set(a) & set(b))
for task in ('claims', 'coverage'):
    ids = [i for i in both if a[i]['task'] == task]
    if not ids:
        continue
    text = sum(a[i]['text'] == b[i]['text'] for i in ids)
    labels = sum(a[i]['labels'] == b[i]['labels'] for i in ids)
    d = sorted(abs(a[i]['hard'] - b[i]['hard']) for i in ids if a[i]['hard'] is not None and b[i]['hard'] is not None)
    s = sorted(abs(a[i]['soft'] - b[i]['soft']) for i in ids if a[i]['soft'] is not None and b[i]['soft'] is not None)
    bias = sum(a[i]['hard'] - b[i]['hard'] for i in ids if a[i]['hard'] is not None and b[i]['hard'] is not None) / len(d)
    q = lambda xs: f'mean {sum(xs) / len(xs):.4f}, median {xs[len(xs) // 2]:.4f}, 90% {xs[len(xs) * 9 // 10]:.4f}'
    print(f'{task}: {len(ids)} samples; same text {text / len(ids):.0%}, same labels {labels / len(ids):.0%}; score difference {q(d)}, signed {bias:+.4f}; soft score {q(s)}')
