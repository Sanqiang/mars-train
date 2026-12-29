"""Omission and reward diagnostics. They are only logged: the reward and the training do not use them.
Pure Python on texts and judgements that already exist, so no extra judge request and no GPU work.
The recall that is part of the reward is not made here: see mixed_keyfacts."""
import inspect
import json
import os
import re
import unicodedata
from math import sqrt
from statistics import fmean

RUN = re.compile(r'[㐀-鿿]+|[a-z]+|\d+(?:\.\d+)?')
SOURCES = ('VCSum_segment', 'VCSum_full', 'AISHELL4', 'AliMeeting')


def units(text):
    """Pairs of neighbouring Chinese characters, and whole numbers and Latin words."""
    out = set()
    for run in RUN.findall(unicodedata.normalize('NFKC', text).casefold()):
        if run[0] >= '㐀':
            out.update(run[i:i+2] for i in range(len(run)-1))
        else:
            out.add(run)
    return out


def recall(reference, summary):
    """Share of the human reference summary that appears in this summary. None without a reference."""
    if not isinstance(reference, str) or not isinstance(summary, str):
        return None
    want = units(reference)
    return len(want & units(summary))/len(want) if want else None


def corr(xs, ys):
    """Pearson correlation. None when one side does not vary."""
    mx, my = fmean(xs), fmean(ys)
    sx, sy = sum((x-mx)**2 for x in xs), sum((y-my)**2 for y in ys)
    if sx < 1e-12 or sy < 1e-12:
        return None
    return sum((x-mx)*(y-my) for x, y in zip(xs, ys))/sqrt(sx*sy)


def reward_settings():
    """The weights in use, read from the reward code itself."""
    from hallucination_reward import compute_reward_from_claims
    import mixed_keyfacts as keyfacts
    given = inspect.signature(compute_reward_from_claims).parameters
    fixed = {k: p.default for k, p in given.items() if p.default is not inspect.Parameter.empty}
    return {**fixed, 'recall_weight': keyfacts.weight() or 0.0, 'partial_credit': keyfacts.PARTIAL_CREDIT,
            'min_key_facts': keyfacts.MIN_FACTS}  # the copy guard: see the run's reward_copy_guard_from


def lost_points(claims, unsupported, contradicted, precision, chars, settings):
    """Where a summary lost precision. The parts add up to 1 - precision."""
    penalty_u = settings.get('unsupported_weight', 1.0)*unsupported/claims if claims else 0.0
    penalty_c = settings.get('contradicted_weight', 1.5)*contradicted/claims if claims else 0.0
    total = penalty_u + penalty_c
    base = max(0.0, 1-total)
    scale = (1-base)/total if total else 0.0
    short = base*(1-min(1.0, chars/max(1, settings.get('min_summary_chars', 40))))
    return dict(lost_unsupported=penalty_u*scale, lost_contradicted=penalty_c*scale, lost_short=short,
                lost_other=base-short-precision)


def spread(values):
    """Standard deviation inside one meeting, the number the advantage divides by (the trainer never divides by
    less than its ADV_STD_FLOOR)."""
    mean = fmean(values)
    return sqrt(fmean((v-mean)**2 for v in values))


def mean_of(rows):
    return {k: fmean(r[k] for r in rows) for k in rows[0]} if rows else {}


def supported(r):
    return r.num_claims-r.num_unsupported-r.num_contradicted


def training(batches, judged, meetings):
    """batches: [(sequences, texts)], judged: results in the same order, meetings: one dict per batch."""
    settings = reward_settings()
    cursor = 0
    covered, ratio, facts, parts = [], [], [], []
    by_length, by_facts, by_cover, by_parts = [], [], [], []
    spreads = dict(reward=[], precision=[], recall=[])
    listed, complete = [], []  # key facts per meeting, and per summary: does it state them all
    perfect = zero = groups = with_reference = unlisted = 0
    for (seq, texts), meeting in zip(batches, meetings, strict=True):
        if len(seq) < 2:
            continue  # this meeting was not sent to the judge
        mine = judged[cursor:cursor+len(seq)]
        cursor += len(seq)
        scored = [(t, r) for t, r in zip(texts, mine, strict=True) if r.parse_ok]
        if len(scored) < 2:
            continue
        groups += 1
        everything = [r.reward for _, r in scored]  # what the advantage sees: an unfinished output's 0 too
        perfect += min(everything) >= 1
        zero += max(everything) <= 0
        spreads['reward'].append(spread(everything))
        rows = [(t, r) for t, r in scored if not getattr(r, 'unfinished', None)]  # the summaries the judge read
        if len(rows) < 2:
            continue
        rewards = [r.reward for _, r in rows]
        quality = [r.reward if getattr(r, 'quality', None) is None else r.quality for _, r in rows]  # before the length check
        precision = [r.reward if getattr(r, 'precision', None) is None else r.precision for _, r in rows]
        recalls = [r.recall for _, r in rows if getattr(r, 'recall', None) is not None]
        chars = [len(t.strip()) for t, _ in rows]
        good = [supported(r) for _, r in rows]
        facts += good
        ratio += [c/max(1, meeting['chars']) for c in chars]
        parts += [lost_points(r.num_claims, r.num_unsupported, r.num_contradicted, p, c, settings)
                  for (_, r), c, p in zip(rows, chars, precision)]
        if any(getattr(r, 'precision', None) is not None for _, r in rows):  # a reward model (rl_extra.OwnJudge) gives a reward and no precision
            spreads['precision'].append(spread(precision))
        if len(recalls) == len(rows):  # a meeting with key facts
            spreads['recall'].append(spread(recalls))
            by_parts.append(corr(precision, recalls))
            listed.append(rows[0][1].key_facts)
            complete += [value >= 1 for value in recalls]
        else:
            unlisted += 1
        by_length.append(corr(chars, quality))  # the reward itself falls above the budget by design
        by_facts.append(corr(good, rewards))
        share = [recall(meeting['reference'], t) for t, _ in rows]
        if share[0] is not None:
            with_reference += 1
            covered += share
            by_cover.append(corr(share, rewards))
    if cursor != len(judged):
        raise ValueError('judge results do not match the batch')
    if not groups:
        return {}
    out = {'grpo/all_perfect_group_rate': perfect/groups,
           'grpo/all_zero_group_rate': zero/groups,
           # The advantage of a summary is (reward - mean) / spread inside its meeting, the spread taken as at least
           # the trainer's ADV_STD_FLOOR. Of precision and recall, the one that varies more inside a meeting decides
           # which summaries are reinforced.
           'coverage/reward_spread': fmean(spreads['reward'])}
    if not facts:  # no meeting with 2 finished summaries: the numbers about their text have nothing to go on
        return out
    out.update({'coverage/supported_claims_per_summary': fmean(facts),
                'coverage/summary_to_meeting_ratio': fmean(ratio),
                'coverage/reference_meetings': with_reference})
    if spreads['precision']:
        out['coverage/precision_spread'] = fmean(spreads['precision'])
    if settings['recall_weight']:
        out['coverage/meetings_without_key_facts'] = unlisted
    if listed:
        out.update({'coverage/recall_spread': fmean(spreads['recall']),
                    'coverage/key_facts_per_meeting': fmean(listed),
                    'coverage/full_recall_rate': fmean(complete)})
    if covered:
        out['coverage/reference_recall_mean'] = fmean(covered)
    # Inside one meeting: -1 means the reward prefers the summaries that say less. quality_vs_length: the score
    # before the length check, so it shows whether the judge itself pays for length.
    for name, values in (('quality_vs_length', by_length), ('reward_vs_supported_claims', by_facts),
                         ('reward_vs_reference_recall', by_cover), ('precision_vs_recall', by_parts)):
        values = [v for v in values if v is not None]
        if values:
            out[f'coverage/{name}_corr'] = fmean(values)
    out.update({'reward_parts/'+k: v for k, v in mean_of(parts).items()})
    return out


def validation(details, claims, scores, cohorts, parts=None):
    """Same measurements for one complete validation. Keys get the validation/ prefix later.
    parts: {index: [precision, recall]} when the child kept them."""
    settings = reward_settings()
    good = {i: claims[i]['claims']-claims[i]['unsupported']-claims[i]['contradicted'] if i in claims else 0
            for i in details}
    out = {'coverage_supported_claims_per_summary': fmean(good.values()),
           'coverage_summary_to_meeting_ratio': fmean(d['answer_chars']/max(1, d['meeting_chars']) for d in details.values())}
    share = sorted(d['recall'] for d in details.values() if d['recall'] is not None)
    if share:
        out.update(coverage_reference_recall_mean=fmean(share), coverage_reference_recall_p50=share[len(share)//2],
                   coverage_reference_recall_min=share[0], coverage_reference_meetings=len(share))
    for source in SOURCES:
        indices = cohorts.get(source.lower()) or ()
        if indices:
            out['coverage_supported_claims_'+source.lower()] = fmean(good[i] for i in indices)

    def precision(i):
        part = parts.get(str(i)) if parts else None
        return part[0] if isinstance(part, list) and part[0] is not None else scores[str(i)]
    out.update(mean_of([lost_points(c['claims'], c['unsupported'], c['contradicted'], precision(i),
                                    details[i]['answer_chars'], settings) for i, c in claims.items()]))
    return out


def validation_parts(parts, total):
    """Precision, recall and copying of one complete validation. parts: {index: [precision, recall, copied,
    quality, length factor]} for a scored summary, 'blank' for an empty or cut-off one, 'unscored' for one the
    judge gave no score. precision_mean and recall_mean count a summary without a score as 0, as the reward does;
    the _finished means and quality_mean are over the scored summaries only."""
    if not parts or len(parts) != total:
        return {}
    scored = [p for p in parts.values() if isinstance(p, list)]
    out = {'unscored': sum(p == 'unscored' for p in parts.values())}
    if all(p[0] is not None for p in scored):
        out['precision_mean'] = sum(p[0] for p in scored)/total
        if scored:
            out['precision_finished_mean'] = fmean(p[0] for p in scored)
    if scored and all(p[1] is not None for p in scored):
        out['recall_mean'] = sum(p[1] for p in scored)/total
        out['recall_finished_mean'] = fmean(p[1] for p in scored)
        out['full_recall_rate'] = sum(p[1] >= 1 for p in scored)/total
    copied = [p[2] for p in scored if len(p) > 2 and p[2] is not None]
    if copied:
        out['copied_share_mean'] = fmean(copied)
    quality = [p[3] for p in scored if len(p) > 3 and p[3] is not None]
    if quality and len(quality) == len(scored):
        out['quality_mean'] = fmean(quality)
    factors = [p[4] for p in scored if len(p) > 4 and p[4] is not None]
    if factors and len(factors) == len(scored):
        out['length_factor_mean'] = fmean(factors)
    return out


# The fixed validation meetings whose full summaries are shown in W&B, one per source.
SAMPLE_COLUMNS = ['step', 'meeting', 'source', 'reward', 'precision', 'recall', 'reference_recall', 'supported',
                  'unsupported', 'contradicted', 'answer_tokens', 'summary', 'missed_key_facts', 'wrong_claims',
                  'reference_summary']


def meetings_info(records):
    return [dict(source=r.get('source'), chars=len(r['transcript']),
                 reference=r.get('reference_summary') if isinstance(r.get('reference_summary'), str) else None)
            for r in records]


def fixed_meetings(info):
    first = {}
    for i, m in enumerate(info):
        first.setdefault(m['source'], i)
    return [first[s] for s in SOURCES if s in first]


def load_info(count):
    """The validation child reads what the trainer wrote. Without the file, coverage is simply not logged."""
    try:
        with open(os.environ['MIXED_VALIDATION_INFO'], encoding='utf-8') as f:
            info = json.load(f)
        if len(info) == count:
            return info
    except (KeyError, OSError, ValueError):
        pass
    return [dict(source=None, chars=0, reference=None)]*count


def sample_row(step, i, meeting, text, reward, result, details, missed=''):
    claims = result.claims if result else []
    wrong = [f"[{c.get('label')}] {c.get('claim')}" for c in claims if c.get('label') != 'supported']
    return [int(step), i, meeting['source'], reward, getattr(result, 'precision', None), getattr(result, 'recall', None),
            details.get('recall'), supported(result) if result else 0,
            result.num_unsupported if result else 0, result.num_contradicted if result else 0,
            details.get('answer_tokens'), str(text), missed, '\n'.join(wrong), meeting['reference']]


def paired(now, before):
    """Change on the same meetings. The error is much smaller than that of two separate means."""
    diff = [a-b for a, b in zip(now, before, strict=True)]
    mean = fmean(diff)
    return dict(mean=mean, sem=sqrt(sum((d-mean)**2 for d in diff)/(len(diff)-1)/len(diff)),
                better_rate=fmean(d > 0 for d in diff), worse_rate=fmean(d < 0 for d in diff))


class Totals:
    """Running sums on disk. They continue after a machine restart, unlike counters in memory."""
    def __init__(self, path):
        self.path = path
        try:
            self.data = {k: float(v) for k, v in json.loads(path.read_text()).items()}
        except (OSError, ValueError, AttributeError):
            self.data = {}

    def add(self, **values):
        for k, v in values.items():
            self.data[k] = self.data.get(k, 0.0)+float(v)

    def save(self):
        temp = self.path.with_suffix('.part')
        with open(temp, 'w') as f:  # on the disk before the rename: a machine that dies must not empty the totals
            f.write(json.dumps(self.data)); f.flush(); os.fsync(f.fileno())
        os.replace(temp, self.path)
