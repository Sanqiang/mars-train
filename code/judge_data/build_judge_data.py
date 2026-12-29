#!/usr/bin/env python3
"""Collect every judged summary of v1, v2 and v2r1 into one dataset for training a judge, and report the score ranges.

Reads only: /storage/rollouts/<run>.jsonl (training rollouts with the judge's full answers), /storage/keyfacts/**.jsonl,
/storage/datasets/baseline-mixed-v3/train.jsonl, and the validation judgements of the same runs in the B2 archive
(list and read, through the project's own mixed_b2 settings). Writes only inside OUT. Makes no judge request.
Never prints a setting or a key.

  python3 build_judge_data.py --limit 40            # quick look: 40 meetings per run, no files written
  python3 build_judge_data.py                       # everything, writes OUT
In the Docker image (its python3 has no packages, and mixed_b2.py stands in another folder):
  RL_ALGO=grpo JUDGE_DATA_CODE=/notebooks/rl/meeting /tmp/judge-sft/bin/python build_judge_data.py
"""
import argparse, gzip, hashlib, json, math, os, random, re, sys, time, unicodedata
from collections import Counter, defaultdict
from pathlib import Path

RUNS = {'v1': ('baseline-mixed-v1', 'o4vt3g6u'),
        'v2': ('baseline-mixed-v2', 'bkrx6yj9'),
        'v2r1': ('baseline-mixed-v2r1', 'ezkhslvz')}
STORAGE = Path(os.getenv('JUDGE_DATA_STORAGE', '/storage'))
OUT = Path(os.getenv('JUDGE_DATA_OUT', str(STORAGE / 'judge_data' / 'v1')))
CODE = os.getenv('JUDGE_DATA_CODE', '/notebooks')  # mixed_b2.py lives here
LABELS = ('supported', 'unsupported', 'contradicted')
HELD_OUT, SEED, PER_MEETING = 100, 17, 30
QS = (0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100)


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def norm(text):
    return re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC', text or '').casefold())


def quantiles(xs):
    xs = sorted(xs)
    return [round(xs[min(len(xs) - 1, round(q / 100 * (len(xs) - 1)))], 4) for q in QS] if xs else []


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def std(xs):
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs)) if xs else None


def precision_of(claims, text):
    """The precision every version of the reward uses: 1 - (unsupported + 1.5 contradicted) / claims, less for < 40 chars."""
    n = len(claims)
    u = sum(c['label'] == 'unsupported' for c in claims)
    k = sum(c['label'] == 'contradicted' for c in claims)
    return max(0.0, 1 - (u + 1.5 * k) / n) * min(1.0, len(text.strip()) / 40)


def judged(run, phase, step, meeting, cid, text, r):
    """One row for a summary the judge answered in full. None for the others (not judged, or no usable answer)."""
    if not isinstance(r, dict) or r.get('unfinished') or not r.get('parse_ok'):
        return None
    claims = [dict(claim=c['claim'], label=c['label']) for c in r.get('claims') or []
              if isinstance(c, dict) and c.get('label') in LABELS and isinstance(c.get('claim'), str)]
    if not claims:
        return None
    coverage = r.get('coverage') if isinstance(r.get('coverage'), list) else None
    return dict(run=run, phase=phase, step=int(step or 0), meeting=meeting, candidate=cid, summary=text, claims=claims,
                coverage=coverage, precision=round(precision_of(claims, text), 4), recall=r.get('recall'),
                reward=r.get('reward'), quality=r.get('quality'), length_factor=r.get('length_factor'))


def read_training(name, limit, counts):
    """(rows, groups, transcripts) of one run's rollout log. A group is one meeting at one step: up to 8 summaries."""
    path = STORAGE / 'rollouts' / f'{RUNS[name][0]}.jsonl'
    rows, groups, transcripts = [], [], {}
    if not path.is_file():
        print(f'[{name}] missing {path}', flush=True)
        return rows, groups, transcripts
    with open(path, encoding='utf-8') as f:
        for n, line in enumerate(f):
            if limit and n >= limit:
                break
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                counts[name, 'bad_lines'] += 1
                continue
            mid = sha(rec['transcript'])
            transcripts[mid] = (rec['transcript'], rec.get('data_idx'))
            group = []
            for ro in rec.get('rollouts') or []:
                row = judged(name, 'train', rec.get('global_step'), mid, ro.get('candidate_id'), ro.get('summary') or '',
                             ro.get('judgement'))
                counts[name, 'train_judged' if row else 'train_not_judged'] += 1
                if row:
                    row['epoch'] = rec.get('epoch')
                    group.append(len(rows))
                    rows.append(row)
            if len(group) > 1:
                groups.append(group)
    return rows, groups, transcripts


def archive_store():
    """The project's own B2 settings, used here only to list and read."""
    sys.path.insert(0, CODE)
    import mixed_b2
    import boto3
    from botocore.config import Config
    cfg = mixed_b2._settings()
    if not all(cfg.values()):
        raise RuntimeError('no B2 settings on this machine')
    endpoint = cfg['B2_ENDPOINT'].rstrip('/').removeprefix('https://')
    client = boto3.client('s3', endpoint_url='https://' + endpoint, region_name=endpoint.split('.')[1],
                          aws_access_key_id=cfg['B2_KEY_ID'], aws_secret_access_key=cfg['B2_APPLICATION_KEY'],
                          config=Config(signature_version='s3v4', s3={'addressing_style': 'path'}, read_timeout=120,
                                        retries={'mode': 'standard', 'max_attempts': 6}))
    return client, cfg['B2_BUCKET'], mixed_b2.PREFIX


def read_validation(name, store, limit, counts):
    """The validation judgements of a run from the B2 archive: start events carry the text, result events the labels."""
    client, bucket, prefix = store
    base = f'{prefix}experiments/{RUNS[name][1]}/validation/'
    keys = [o['Key'] for page in client.get_paginator('list_objects_v2').paginate(Bucket=bucket, Prefix=base)
            for o in page.get('Contents', []) if '/judgements/' in o['Key']]
    starts, results, transcripts = {}, {}, {}
    for key in keys[:limit or None]:
        body = client.get_object(Bucket=bucket, Key=key)['Body'].read()
        for line in gzip.decompress(body).decode('utf-8').splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            d = ev['data']
            jid = d.get('judgement_id')
            if d.get('event') == 'start':
                starts[jid] = (ev['step'], d)
            elif d.get('event') == 'result':
                results[jid] = d.get('result')
    rows = []
    for jid, (step, d) in starts.items():
        text, transcript = d.get('summary') or '', d.get('transcript')
        mid = sha(transcript) if isinstance(transcript, str) else d.get('transcript_sha')
        if isinstance(transcript, str):
            transcripts[mid] = (transcript, None)
        row = judged(name, 'validation', step, mid, d.get('candidate_id'), text, results.get(jid))
        counts[name, 'validation_judged' if row else 'validation_not_judged'] += 1
        if row:
            rows.append(row)
    print(f'[{name}] validation: {len(keys)} archive files, {len(rows)} judged summaries', flush=True)
    return rows, transcripts


def keyfacts():
    facts = {}
    for path in sorted((STORAGE / 'keyfacts').rglob('*.jsonl')):
        for line in open(path, encoding='utf-8'):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row.get('id'), str) and isinstance(row.get('facts'), list):
                facts[row['id']] = [str(x) for x in row['facts']]
    return facts


def sources():
    """Meeting id -> source, dataset part, and the dataset's meeting_id: the segments of one long meeting and its full
    text share it."""
    out, keys, folder = {}, [], STORAGE / 'datasets' / 'baseline-mixed-v3'
    for part in ('train', 'validation'):
        path = folder / f'{part}.jsonl'
        if not path.is_file():
            continue
        for line in open(path, encoding='utf-8'):
            row = json.loads(line)
            keys = keys or sorted(row)
            out[sha(row['transcript'])] = dict(source=row.get('source'), group=row.get('meeting_id'), part=part)
    return out, keys


def clean(rows):
    """One label per repeated sentence of a meeting: the majority over every summary that contains it. Ties are dropped."""
    votes = defaultdict(Counter)
    for r in rows:
        for c in r['claims']:
            k = norm(c['claim'])
            if len(k) >= 4:
                votes[r['meeting'], k][c['label']] += 1
    repeated = {k: v for k, v in votes.items() if sum(v.values()) > 1}
    conflicts = {k: v for k, v in repeated.items() if len(v) > 1}
    decided = {}
    for k, v in conflicts.items():
        top = v.most_common()
        decided[k] = top[0][0] if top[0][1] > top[1][1] else None
    changed = dropped = 0
    for r in rows:
        kept = []
        for c in r['claims']:
            key = (r['meeting'], norm(c['claim']))
            if key in decided:
                if decided[key] is None:
                    dropped += 1
                    continue
                changed += decided[key] != c['label']
                kept.append(dict(c, label=decided[key], original=c['label']) if decided[key] != c['label'] else c)
            else:
                kept.append(c)
        r['claims_clean'] = kept
    flagged = {k for k, v in repeated.items() if any(l != 'supported' for l in v)}
    return dict(distinct_claims=len(votes), repeated_claims=len(repeated), conflicting_claims=len(conflicts),
                flagged_repeated=len(flagged), flagged_consistent=sum(len(repeated[k]) == 1 for k in flagged),
                labels_changed=changed, labels_dropped=dropped)


def self_agreement(rows):
    """The same summary of the same meeting, judged more than once: how far apart are the judge's own two scores?"""
    same = defaultdict(list)
    for r in rows:
        same[r['meeting'], norm(r['summary'])].append(r)
    out = defaultdict(list)
    for group in same.values():
        if len(group) < 2:
            continue
        a, b = group[0], group[-1]
        out['precision'].append(abs(a['precision'] - b['precision']))
        if a['recall'] is not None and b['recall'] is not None:
            out['recall'].append(abs(a['recall'] - b['recall']))
        out['claims'].append(abs(len(a['claims']) - len(b['claims'])))
    return {k: dict(pairs=len(v), mean=round(mean(v), 4), p50=quantiles(v)[5], p90=quantiles(v)[7]) for k, v in out.items()}


def spread(rows, groups, field):
    """Within one meeting at one step: highest minus lowest, and the standard deviation, of a score over its summaries."""
    ranges, stds = [], []
    for g in groups:
        xs = [rows[i][field] for i in g if rows[i][field] is not None]
        if len(xs) > 1:
            ranges.append(max(xs) - min(xs))
            stds.append(std(xs))
    if not ranges:
        return None
    return dict(groups=len(ranges), range=quantiles(ranges), range_mean=round(mean(ranges), 4), std=quantiles(stds),
                std_mean=round(mean(stds), 4), range_under_0_1=round(mean([x < 0.1 for x in ranges]), 4))


def describe(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]
    if not xs:
        return None
    hist = Counter(min(9, int(x * 10)) if x < 1 else 10 for x in xs)  # bin 10: exactly 1 (or more)
    return dict(n=len(xs), q=quantiles(xs), mean=round(mean(xs), 4), std=round(std(xs), 4), zero=round(mean([x <= 0 for x in xs]), 4),
                one=round(mean([x >= 1 for x in xs]), 4), hist=[round(hist[b] / len(xs), 4) for b in range(11)])


def label_share(rows, field='claims'):
    c = Counter(x['label'] for r in rows for x in r[field])
    n = sum(c.values()) or 1
    return dict(n=n, **{l: round(c[l] / n, 4) for l in LABELS})


def coverage_share(rows):
    c = Counter(l for r in rows if r['coverage'] for l in r['coverage'])
    n = sum(c.values()) or 1
    return dict(n=n, **{l: round(v / n, 4) for l, v in c.most_common()})


def report(rows, groups, counts, extra):
    lines = ['quantiles are ' + ' '.join(f'p{q}' for q in QS)]
    for name in RUNS:
        for phase in ('train', 'validation'):
            mine = [r for r in rows if r['run'] == name and r['phase'] == phase]
            if not mine:
                continue
            lines.append(f'== {name} {phase}: {len(mine)} judged summaries, {len({r["meeting"] for r in mine})} meetings, '
                         f'steps {min(r["step"] for r in mine)}-{max(r["step"] for r in mine)}')
            for field in ('precision', 'recall', 'reward'):
                d = describe([r[field] for r in mine])
                if d:
                    lines.append(f'  {field:9} n {d["n"]} mean {d["mean"]:.3f} std {d["std"]:.3f} =0 {d["zero"]:.1%} =1 {d["one"]:.1%} '
                                 f'q {" ".join(f"{x:.2f}" for x in d["q"])}')
                    lines.append(f'            hist 0-.1 … .9-1, =1: {" ".join(f"{x:.1%}" for x in d["hist"])}')
            lines.append(f'  claims per summary q {quantiles([len(r["claims"]) for r in mine])} labels {label_share(mine)}')
            if any(r['coverage'] for r in mine):
                lines.append(f'  coverage labels {coverage_share(mine)}')
            for field in ('precision', 'recall', 'reward'):
                s = spread(rows, [g for g in groups if rows[g[0]]['run'] == name and rows[g[0]]['phase'] == phase], field)
                if s:
                    lines.append(f'  within a group, {field:9} range mean {s["range_mean"]:.3f} q {s["range"]} std mean {s["std_mean"]:.3f} '
                                 f'range<0.1 {s["range_under_0_1"]:.1%} ({s["groups"]} groups)')
    for k, v in extra.items():
        lines.append(f'{k}: {json.dumps(v, ensure_ascii=False)}')
    lines.append('counts: ' + json.dumps({f'{a}/{b}': v for (a, b), v in sorted(counts.items())}, ensure_ascii=False))
    return '\n'.join(lines)


def stage(rows, groups):
    """Scores by training stage: the first, second and last third of each run's steps."""
    out = {}
    for name in RUNS:
        mine = [r for r in rows if r['run'] == name and r['phase'] == 'train']
        if not mine:
            continue
        top = max(r['step'] for r in mine)
        for i, part in enumerate(('early', 'middle', 'late')):
            sel = [r for r in mine if top * i / 3 < r['step'] <= top * (i + 1) / 3]
            out[f'{name}/{part}'] = {f: describe([r[f] for r in sel]) for f in ('precision', 'recall', 'reward')}
    return out


def split(rows, transcripts, meta):
    """Held out: every validation meeting, about HELD_OUT training transcripts, and any training transcript that shares
    its meeting_id with a validation one. Whole meeting_ids go one way, so no part of an exam meeting is trained on."""
    rng = random.Random(SEED)
    validation = {r['meeting'] for r in rows if r['phase'] == 'validation'} | {m for m, x in meta.items() if x['part'] == 'validation'}
    group = lambda m: (meta.get(m) or {}).get('group') or m
    exam_groups = {group(m) for m in validation}
    train = sorted({r['meeting'] for r in rows if r['phase'] == 'train'} - validation)
    linked = [m for m in train if group(m) in exam_groups]
    groups = defaultdict(list)
    for m in train:
        if group(m) not in exam_groups:
            groups[group(m)].append(m)
    order = sorted(groups)
    rng.shuffle(order)
    chosen = []
    for g in order:
        if len(chosen) >= HELD_OUT:
            break
        if len(groups[g]) <= 10:  # one meeting cut into many segments must not fill the exam
            chosen += groups[g]
    mix = Counter((meta.get(m) or {}).get('source') or 'unknown' for m in chosen)
    return dict(validation=sorted(validation), held_out_train=sorted(chosen), linked_to_validation=sorted(linked), seed=SEED,
                exam_sources=dict(mix), train_meeting_ids=len(groups), training_left=len(train) - len(chosen) - len(linked))


def write(rows, transcripts, facts, meta, parts, stats):
    OUT.mkdir(parents=True, exist_ok=False)
    held = set(parts['validation']) | set(parts['held_out_train']) | set(parts['linked_to_validation'])
    with gzip.open(OUT / 'meetings.jsonl.gz', 'wt', encoding='utf-8') as f:
        for mid, (text, idx) in sorted(transcripts.items()):
            f.write(json.dumps(dict(meeting=mid, data_idx=idx, source=(meta.get(mid) or {}).get('source'),
                                    split='held_out' if mid in held else 'train', transcript=text,
                                    key_facts=facts.get(mid)), ensure_ascii=False) + '\n')
    with gzip.open(OUT / 'judgements.jsonl.gz', 'wt', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(dict(r, split='held_out' if r['meeting'] in held else 'train'), ensure_ascii=False) + '\n')
    (OUT / 'split.json').write_text(json.dumps(parts, ensure_ascii=False, indent=1))
    (OUT / 'stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    (OUT / 'README.txt').write_text('Judge training data made by build_judge_data.py from the runs v1, v2, v2r1.\n'
                                    'claims: the judge\'s own labels; claims_clean: the same sentence of a meeting gets one label '
                                    '(majority; ties dropped).\nsplit held_out: never train on these meetings.\n'
                                    'Private: do not publish or share (made with a third-party judge).\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='meetings (and archive files) per run, for a quick look')
    ap.add_argument('--no-b2', action='store_true', help='skip the validation judgements in the B2 archive')
    args = ap.parse_args()
    began, counts = time.time(), Counter()
    rows, groups, transcripts = [], [], {}
    for name in RUNS:
        r, g, t = read_training(name, args.limit, counts)
        groups += [[i + len(rows) for i in x] for x in g]
        rows += r
        transcripts.update(t)
        print(f'[{name}] training: {len(r)} judged summaries, {len(g)} groups, {time.time()-began:.0f}s', flush=True)
    if not args.no_b2:
        try:
            store = archive_store()
            for name in RUNS:
                r, t = read_validation(name, store, args.limit, counts)
                rows += r
                transcripts.update(t)
        except Exception as exc:  # the training part stands on its own
            print(f'validation judgements not read: {type(exc).__name__}: {str(exc)[:120]}', flush=True)
    facts, (meta, fields) = keyfacts(), sources()
    print(f'key facts for {sum(m in facts for m in transcripts)} of {len(transcripts)} meetings; dataset fields {fields}', flush=True)
    cleaned = clean(rows)
    agreement = self_agreement(rows)
    extra = {'claims cleaning (repeated sentences of one meeting)': cleaned,
             'same summary judged twice, |difference|': agreement}
    parts = split(rows, transcripts, meta)
    extra['held out'] = {k: (len(v) if isinstance(v, list) else v) for k, v in parts.items()}
    text = report(rows, groups, counts, extra)
    print(text, flush=True)
    stats = dict(report=text, cleaning=cleaned, self_agreement=agreement, stages=stage(rows, groups),
                 groups={f'{n}/{f}': spread(rows, [g for g in groups if rows[g[0]]['run'] == n], f)
                         for n in RUNS for f in ('precision', 'recall', 'reward')})
    if args.limit:
        print('quick look only: nothing written')
        return
    write(rows, transcripts, facts, meta, parts, stats)
    print(f'wrote {OUT} ({sum(p.stat().st_size for p in OUT.iterdir())/1e6:.0f} MB) in {time.time()-began:.0f}s')


if __name__ == '__main__':
    main()
