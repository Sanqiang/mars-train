#!/usr/bin/env python3
"""The validation of the judge: it writes its own answers for the held-out meetings, and its scores are compared with the paid
judge's. What counts is the order of the 8 summaries of one meeting: that is all GRPO uses. Makes no paid request.

  python exam_judge.py --step 0               the untrained Qwen3.8-27B
  python exam_judge.py --step 200             the adapter of step 200, first merged into the model on the temporary disk
  python exam_judge.py --test NAME --limit 4  4 meetings only, for a quick look (--plain: without sharing the meeting's text)
  python exam_judge.py --teacher              test of the scoring: the paid judge's own answers go in
  python exam_judge.py --report 0 200         saved results next to each other
  python exam_judge.py --again 0              scores the saved answers of a step again (after a change of the scoring)

Input:  /storage/judge_data/sft_v1/validation.jsonl.gz (never trained on).
Output: /storage/judge_sft/<run>/validation/step_NNNN.json (result) and .jsonl.gz (every answer). Finished answers are written
        at once: after a shutdown the same command goes on where it stopped.
"""
import argparse, gzip, json, math, os, random, re, shutil, subprocess, sys, time
from collections import Counter, defaultdict
from pathlib import Path

RUN = Path(os.getenv('JUDGE_RUN', '/storage/judge_sft/judge-sft-qwen38-27b-v1'))
DATA = Path(os.getenv('JUDGE_EXAM_DATA', '/storage/judge_data/sft_v1/validation.jsonl.gz'))
BASE = Path(os.getenv('JUDGE_BASE', '/tmp/models/Qwen3.8-27B'))
MERGED = Path('/tmp/judge_merged')
TOKENIZER = '/storage/judge_data/qwen38_tokenizer/tokenizer.json'
CLAIMS = ('supported', 'unsupported', 'contradicted')
FACTS = ('covered', 'partial', 'contradicted', 'missing')
CREDIT = dict(covered=1.0, partial=0.25, contradicted=0.0, missing=0.0)  # as in the reward


def read(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def write_json(path, obj):
    new = path.with_name(path.name + '.new')
    new.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    new.rename(path)


def prompt_text(messages):
    system, user = (m['content'].strip() for m in messages[:2])
    return (f'<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n'
            f'<|im_start|>assistant\n<think>\n\n</think>\n\n')


# ---------------------------------------------------------------- scoring

def parse(task, text, facts):
    """The labels of a complete answer in the agreed format, or None."""
    a, b = text.find('{'), text.rfind('}')
    try:
        items = json.loads(text[a:b + 1])['claims' if task == 'claims' else 'coverage']
        labels = [x['label'] for x in items]
    except (ValueError, KeyError, TypeError):
        return None
    if not labels or any(l not in (CLAIMS if task == 'claims' else FACTS) for l in labels):
        return None
    if task == 'coverage' and [x.get('id') for x in items] != list(range(1, facts + 1)):
        return None
    return labels


def score(task, labels, soft, chars):
    """(the score the reward would use, the same from the label probabilities)"""
    if task == 'claims':
        f = min(1.0, chars / 40)
        hard = max(0.0, 1 - (labels.count('unsupported') + 1.5 * labels.count('contradicted')) / len(labels)) * f
        easy = max(0.0, 1 - sum(p[1] + 1.5 * p[2] for p in soft) / len(soft)) * f if soft else None
    else:
        hard = sum(CREDIT[l] for l in labels) / len(labels)
        easy = sum(sum(CREDIT[n] * x for n, x in zip(FACTS, p)) for p in soft) / len(soft) if soft else None
    return hard, easy


def agreement(pairs_by_group):
    """pairs_by_group: group -> [(mine or None, the paid judge's)] of one kind of score. None: no usable answer. It says nothing about
    the order, so it counts as the mean of its group: it costs agreement, and the comparison is always over the same summaries."""
    parts, right, compared, off = [], 0.0, 0, []
    for pairs in pairs_by_group.values():
        known = [x for x, _ in pairs if x is not None]
        ma, mb = sum(known) / len(known) if known else 0.0, sum(y for _, y in pairs) / len(pairs)
        off += [x - y for x, y in pairs if x is not None]
        full = [(ma if x is None else x, y) for x, y in pairs]
        parts.append([(x - ma, y - mb) for x, y in full])
        for i in range(len(full)):
            for j in range(i):
                d = full[i][1] - full[j][1]
                if abs(d) >= 0.05:  # closer ones are within the paid judge's own noise
                    e = full[i][0] - full[j][0]
                    right += 1.0 if e * d > 0 else 0.5 if e == 0 else 0.0
                    compared += 1

    def corr(some):
        a, b = [x for p in some for x, _ in p], [y for p in some for _, y in p]
        n = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
        return sum(x * y for x, y in zip(a, b)) / n if n > 1e-12 else 0.0  # the same score for every summary: no agreement
    rng = random.Random(0)
    again = [corr(rng.choices(parts, k=len(parts))) for _ in range(300)]
    m = sum(again) / len(again)
    r = lambda x: None if x is None else round(x, 4)
    return dict(within_group_correlation=r(corr(parts)), uncertainty=r(math.sqrt(sum((x - m) ** 2 for x in again) / len(again))),
                right_order=r(right / compared if compared else None), pairs=compared, meetings=len(parts),
                mean_difference=r(sum(map(abs, off)) / len(off) if off else None), bias=r(sum(off) / len(off) if off else None))


def evaluate(rows):
    """Agreement with the paid judge. The main numbers are over the meetings whose 8 summaries were written at the same training step, as
    in GRPO. The 32 validation meetings bring 8 summaries of 8 different steps: early against late is easier to tell, so they stand
    apart ("32 meetings"). The length factor of the reward is left out: it comes from code, not from the judge."""
    out, both = {}, defaultdict(dict)
    grpo = lambda r: '-train-' in r['id']
    for r in rows:
        if r['hard'] is not None and r['soft'] is None:
            r['soft'] = r['hard']  # an answer without label probabilities
            r['no_probabilities'] = True
    for task in ('claims', 'coverage'):
        mine, name = [r for r in rows if r['task'] == task], 'precision' if task == 'claims' else 'recall'
        if not mine:
            continue
        good = [r for r in mine if r['hard'] is not None]
        res = dict(samples=len(mine), no_usable_answer=len(mine) - len(good), no_probabilities=sum(bool(r.get('no_probabilities')) for r in good),
                   answer_tokens=round(sum(r['tokens'] for r in mine) / len(mine)))
        for kind in ('hard', 'soft'):
            for where, test in (('', grpo), (' 32 meetings', lambda r: not grpo(r))):
                groups = defaultdict(list)
                for r in mine:
                    if test(r) and r['luna'][name] is not None:
                        groups[r['group']].append((r[kind], r['luna'][name]))
                groups = {g: v for g, v in groups.items() if len(v) > 1}
                if groups:
                    res[kind + where] = agreement(groups)
        if task == 'claims':
            c, t = Counter(l for r in good for l in r['labels']), Counter()
            for r in good:
                t.update(r['teacher'])
            res['label_shares'] = {l: [round(c[l] / max(1, sum(c.values())), 4), round(t[l] / max(1, sum(t.values())), 4)] for l in CLAIMS}
            res['claims_per_summary'] = [round(sum(c.values()) / max(1, len(good)), 1), round(sum(t.values()) / max(1, len(good)), 1)]
        else:
            pairs = Counter((a, b) for r in good for a, b in zip(r['teacher'], r['labels']))
            n = sum(pairs.values()) or 1
            res['label_accuracy'] = round(sum(pairs[l, l] for l in FACTS) / n, 4)
            res['f1'] = {l: round(2 * pairs[l, l] / max(1, sum(pairs[l, x] for x in FACTS) + sum(pairs[x, l] for x in FACTS)), 4) for l in FACTS}
        out[task] = res
        for r in mine:
            both[r['group'], r['summary']][task] = r
    for kind in ('hard', 'soft'):  # the reward: the mean of precision and recall
        for where, test in (('', grpo), (' 32 meetings', lambda r: not grpo(r))):
            groups = defaultdict(list)
            for (g, _), v in both.items():
                if len(v) == 2 and test(v['claims']) and v['coverage']['luna']['recall'] is not None:
                    mine = None if v['claims'][kind] is None or v['coverage'][kind] is None else 0.5 * (v['claims'][kind] + v['coverage'][kind])
                    groups[g].append((mine, 0.5 * (v['claims']['luna']['precision'] + v['coverage']['luna']['recall'])))
            groups = {g: v for g, v in groups.items() if len(v) > 1}
            if groups:
                out[f'reward_{kind}{where}'] = agreement(groups)
    return out


def summary_of(result):
    """The few numbers for the charts. corr: agreement with the paid judge inside a meeting. 1: the same order and distances, 0: none."""
    def get(*keys):
        x = result
        for k in keys:
            x = x.get(k) if isinstance(x, dict) else None
        return x
    shares = get('claims', 'label_shares') or {}
    flagged = lambda i: round(sum(shares[l][i] for l in CLAIMS[1:]), 4) if shares else None
    samples = sum((get(t, 'samples') or 0) for t in ('claims', 'coverage'))
    corr = 'within_group_correlation'
    return dict(reward_corr=get('reward_soft', corr), reward_corr_uncertainty=get('reward_soft', 'uncertainty'),
                reward_corr_hard=get('reward_hard', corr), reward_right_order=get('reward_soft', 'right_order'),
                reward_corr_32_meetings=get('reward_soft 32 meetings', corr), precision_corr=get('claims', 'soft', corr),
                recall_corr=get('coverage', 'soft', corr), precision_bias=get('claims', 'hard', 'bias'), recall_bias=get('coverage', 'hard', 'bias'),
                flagged_share=flagged(0), flagged_share_luna=flagged(1), recall_label_accuracy=get('coverage', 'label_accuracy'),
                unusable_answers=round(sum((get(t, 'no_usable_answer') or 0) for t in ('claims', 'coverage')) / max(1, samples), 4))


def row_of(s, text, tokens, soft, reason):
    teacher = [x['label'] for x in json.loads(s['messages'][2]['content'])['claims' if s['task'] == 'claims' else 'coverage']]
    labels = parse(s['task'], text, len(teacher)) if reason == 'stop' else None
    summary = s['messages'][1]['content'].split('【待评测摘要】\n')[-1].rsplit('\n\n请', 1)[0]
    hard, easy = score(s['task'], labels, soft if labels and len(soft) == len(labels) else [], len(summary.strip())) if labels else (None, None)
    return dict(id=s['id'], task=s['task'], group=s['group'], summary=s['id'].split('-', 1)[1], luna=s['luna'], teacher=teacher,
                labels=labels, hard=hard, soft=easy, tokens=tokens, reason=reason, text=text)


# ---------------------------------------------------------------- the trained model

def to_bf16(x, generator):
    """float32 -> bfloat16, up or down at random in proportion to the distance: right on average. Plain rounding would drop every
    change that is smaller than half a step of the format, because the base weights sit exactly on its steps."""
    import torch
    i = x.view(torch.int32)
    i = i + torch.randint(0, 65536, i.shape, device=i.device, generator=generator, dtype=torch.int32)
    return i.bitwise_and(-65536).view(torch.float32).to(torch.bfloat16)


def merge(adapter, base, out, prefix='model.language_model.'):
    """A copy of the base model with the adapter added to its matrices. Every adapter part must find its matrix."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    began, device = time.time(), 'cuda' if torch.cuda.is_available() else 'cpu'
    adapter, base, out = Path(adapter), Path(base), Path(out)
    cfg = json.loads((adapter / 'adapter_config.json').read_text())
    if cfg.get('use_rslora') or cfg.get('use_dora') or cfg.get('rank_pattern') or cfg.get('alpha_pattern') or cfg.get('bias') != 'none':
        raise RuntimeError('this adapter has settings that merge() does not know')
    scale, pairs = cfg['lora_alpha'] / cfg['r'], defaultdict(dict)
    for name, x in load_file(str(adapter / 'adapter_model.safetensors'), device=device).items():
        m = re.fullmatch(r'base_model\.model\.model\.(layers\.\d+\..+)\.lora_([AB])\.weight', name)
        if not m:
            raise RuntimeError(f'unexpected adapter part {name}')
        pairs[f'{prefix}{m[1]}.weight'][m[2]] = x.float()
    index = json.loads((base / 'model.safetensors.index.json').read_text())['weight_map']
    lost = [n for n, p in pairs.items() if n not in index or set(p) != {'A', 'B'}]
    if lost or not pairs:
        raise RuntimeError(f'{len(lost)} adapter parts have no matrix in the base model, for example {lost[:2]}')
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for f in base.iterdir():
        if f.is_file() and f.suffix != '.safetensors' and not f.name.startswith('.'):
            shutil.copy(f, out / f.name)
    generator, done, change = torch.Generator(device).manual_seed(0), set(), []
    for shard in sorted(set(index.values())):
        tensors = {}
        with safe_open(str(base / shard), 'pt') as f:
            meta = f.metadata()
            for name in f.keys():
                x = f.get_tensor(name)
                if name in pairs:
                    w, d = x.to(device).float(), pairs[name]['B'] @ pairs[name]['A'] * scale
                    if d.shape != w.shape:
                        raise RuntimeError(f'{name}: {tuple(d.shape)} does not fit {tuple(w.shape)}')
                    y = to_bf16(w + d, generator)
                    change.append((d.norm() / w.norm()).item())
                    x = y.cpu()
                    done.add(name)
                tensors[name] = x.contiguous()
        save_file(tensors, str(out / shard), metadata=meta or {'format': 'pt'})
    assert done == set(pairs)
    change.sort()
    print(f'[merge] {len(done)} matrices changed, by {change[0]:.2%} to {change[-1]:.2%} of their size (median {change[len(change) // 2]:.2%}), {time.time() - began:.0f} s', flush=True)


# ---------------------------------------------------------------- generation

class Engine:
    def __init__(self, model, samples, seqs, share):
        from importlib.metadata import version
        from tokenizers import Tokenizer
        from vllm import LLM
        self.tok, self.seqs, self.share = Tokenizer.from_file(TOKENIZER), seqs, share
        one = lambda t: self.tok.encode(t, add_special_tokens=False).ids
        self.first = dict(claims=[one(l)[0] for l in CLAIMS], coverage=[one(l)[0] for l in FACTS])
        self.ids = dict(zip([s['id'] for s in samples], [e.ids for e in self.tok.encode_batch([prompt_text(s['messages']) for s in samples], add_special_tokens=False)]))
        self.llm = LLM(model=str(model), tokenizer=str(model), dtype='bfloat16', max_model_len=max(map(len, self.ids.values())) + 6100,
                       gpu_memory_utilization=0.92, max_num_seqs=seqs, limit_mm_per_prompt=dict(image=0, video=0), enable_prefix_caching=True, seed=0,
                       disable_log_stats=False, enforce_eager=version('triton') != '3.6.0')  # PyTorch 2.10 compiles with 3.6.0; a Blackwell card has a newer one
        cache = self.llm.llm_engine.vllm_config.cache_config
        self.block, self.room = cache.block_size, int(0.95 * (cache.num_gpu_blocks or 440))

    def losses(self, items):
        """Mean cross entropy of the paid judge's whole answer, one short sample at a time: to compare with the training code."""
        from vllm import SamplingParams
        out = {}
        for s in items:
            p, a = self.ids[s['id']], self.tok.encode(s['messages'][2]['content'].strip() + '<|im_end|>', add_special_tokens=False).ids
            o = self.llm.generate([dict(prompt_token_ids=p + a)], SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1, detokenize=False), use_tqdm=False)[0]
            out[s['id']] = -sum(o.prompt_logprobs[len(p) + i][t].logprob for i, t in enumerate(a)) / len(a)
        return out

    def need(self, sample):
        """Cache blocks of one request beside the shared text: its own prompt and answer, and the state of the linear-attention layers."""
        own = len(self.ids[sample['id']]) - self.shared[sample['id']] + (1300 if sample['task'] == 'claims' else 220)
        return -(-own // self.block) + 4

    def run(self, samples, finished):
        """Answers every sample. The 8 summaries of a meeting share its text: it is read once by a request of its own, which ends at a
        cache block, and only then do the 8 requests follow. A meeting starts only when the cache has room for all of it: otherwise the
        engine throws out texts that are still needed and reads them again, which halved the speed for long meetings."""
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        engine, last = self.llm.llm_engine, RequestOutputKind.FINAL_ONLY
        params = dict(claims=SamplingParams(temperature=0, max_tokens=6000, logprobs=5, output_kind=last),
                      coverage=SamplingParams(temperature=0, max_tokens=600, logprobs=5, output_kind=last))
        single = SamplingParams(temperature=0, max_tokens=1, detokenize=False, output_kind=last)
        groups, self.shared, common = defaultdict(list), {}, {}
        for s in samples:
            groups[s['task'], s['group']].append(s)
        for key, group in groups.items():
            texts = [self.ids[s['id']] for s in group]
            low, high, same = min(texts), max(texts), 0  # what these two share, all of them share
            while same < min(len(low), len(high)) and low[same] == high[same]:
                same += 1
            common[key] = same // self.block * self.block if self.share and len(group) > 1 else 0
            self.shared.update((s['id'], common[key]) for s in group)
        cost = {key: common[key] // self.block + sum(map(self.need, group)) for key, group in groups.items()}
        # the long ones first, so that no long answer is left alone at the end
        waiting = sorted(groups, key=lambda key: -max(len(self.ids[s['id']]) for s in groups[key]))
        key_of, by_id = {s['id']: key for key, group in groups.items() for s in group}, {s['id']: s for s in samples}
        flying, used, open_, reading = 0, 0, {}, {}
        began, said, total, made, read_once, reused = time.time(), time.time(), 0, 0, 0, 0

        def submit(key):
            for s in groups[key]:
                engine.add_request(s['id'], dict(prompt_token_ids=self.ids[s['id']]), params[s['task']])
        while waiting or engine.has_unfinished_requests():
            for key in list(waiting):
                n = len(groups[key])
                if flying and (flying + n > self.seqs or used + cost[key] > self.room):
                    continue  # perhaps a smaller meeting still fits
                waiting.remove(key)
                flying, used, open_[key] = flying + n, used + cost[key], n
                if common[key]:
                    name = f'read-{len(waiting)}'
                    reading[name] = key
                    engine.add_request(name, dict(prompt_token_ids=self.ids[groups[key][0]['id']][:common[key] + 1]), single)
                    read_once += common[key]
                    reused += common[key] * n
                else:
                    submit(key)
            for o in engine.step():
                if not o.finished:
                    continue
                if o.request_id in reading:
                    submit(reading.pop(o.request_id))
                    continue
                s, key = by_id[o.request_id], key_of[o.request_id]
                flying, used, open_[key] = flying - 1, used - self.need(s), open_[key] - 1
                if not open_[key]:
                    used -= common[key] // self.block
                x = o.outputs[0]
                got, soft = list(x.token_ids), []
                for i in range(1, len(got)):  # a label is what follows "label":" in the text, however it is spaced
                    if got[i] in self.first[s['task']] and re.search(r'"label"\s*:\s*"$', self.tok.decode(got[max(0, i - 8):i], skip_special_tokens=False)):
                        lp = {t: v.logprob for t, v in x.logprobs[i].items()}
                        p = [math.exp(lp[t]) if t in lp else 0.0 for t in self.first[s['task']]]
                        soft.append([v / sum(p) for v in p])
                total, made = total + 1, made + len(got)
                finished(row_of(s, x.text, len(got), soft, x.finish_reason))
                if time.time() - said > 60 or total == len(samples):
                    said, t = time.time(), time.time() - began
                    print(f'[exam] {total} of {len(samples)} answers, {t / 60:.1f} min, {made / t:.0f} tokens written a second; '
                          f'now {flying} in work, {used} of {self.room} cache blocks planned', flush=True)
        prompts = sum(len(self.ids[s['id']]) for s in samples)
        print(f'[exam] {prompts / 1e6:.2f} M prompt tokens, of which {reused / 1e6:.2f} M came from {read_once / 1e6:.2f} M read once', flush=True)


def same_model(engine, samples, step, folder):
    """Is this really the model of that step? The loss of a few short samples here, against the training code's with and without
    the adapter."""
    files = [folder / f'loss_{k:04d}.json' for k in (step, 0)]
    if not step or not all(f.exists() for f in files):
        print('[same model?] not checked: ' + ('the untrained model' if not step else 'no losses from the training code'), flush=True)
        return None
    trained, plain = (json.loads(f.read_text())['per_sample'] for f in files)
    items = []
    for task in ('claims', 'coverage'):
        items += sorted((s for s in samples if s['task'] == task and s['id'] in trained and s['n_tokens'] < 1500),  # longer ones need too much
                        key=lambda s: s['n_tokens'])[:6]                                                          # memory for their losses
    here = engine.losses(items)
    mean = lambda other: sum(abs(here[s['id']] - other[s['id']]) for s in items) / len(items)
    off, apart = mean(trained), mean(plain)
    print(f'[same model?] {len(items)} samples: loss here differs by {off:.4f} from the trained model of step {step}, by {apart:.4f} from the untrained one', flush=True)
    if off > max(0.3 * apart, 0.006):  # the two programs themselves differ by about 0.002
        raise SystemExit('this is not the model of that step: nothing was validated')
    return dict(from_trained=round(off, 5), from_untrained=round(apart, 5))


def show(name, result):
    print(f'===== {name}')
    for key, value in result.items():
        print(f'{key}: {json.dumps(value, ensure_ascii=False)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step', type=int)
    ap.add_argument('--test')
    ap.add_argument('--adapter', help='with --test: a folder with an adapter')
    ap.add_argument('--limit', type=int, default=0, help='with --test: meetings')
    ap.add_argument('--plain', action='store_true')
    ap.add_argument('--seqs', type=int, default=48)
    ap.add_argument('--teacher', action='store_true')
    ap.add_argument('--report', nargs='+')
    ap.add_argument('--again', type=int)
    ap.add_argument('--merge', help='internal: merges this adapter in a process of its own, which gives its GPU memory back')
    args = ap.parse_args()
    folder = RUN / 'validation'
    if args.merge:
        return merge(args.merge, BASE, MERGED)
    if args.again is not None:
        name = f'step_{args.again:04d}'
        old, result = json.loads((folder / f'{name}.json').read_text()), evaluate(read(folder / f'{name}.jsonl.gz'))
        write_json(folder / f'{name}.json', dict(old, summary=summary_of(result), result=result))
        show(name, result)
        print(f'[exam] summary {json.dumps(summary_of(result))}')
        return
    if args.report:
        for name in args.report:
            path = folder / (f'step_{int(name):04d}.jsonl.gz' if name.isdigit() else f'{name}.jsonl.gz')
            show(name, evaluate(read(path)))
        return
    samples = read(DATA)
    if args.limit:
        names = sorted({s['group'] for s in samples})
        keep = set(names[::max(1, len(names) // args.limit)][:args.limit])
        samples = [s for s in samples if s['group'] in keep]
    if args.teacher:
        show('the paid judge itself', evaluate([row_of(s, s['messages'][2]['content'], 0, [], 'stop') for s in samples]))
        return
    if (args.step is None) == (args.test is None):
        ap.error('one of --step and --test is needed')
    name = f'step_{args.step:04d}' if args.step is not None else args.test
    folder.mkdir(parents=True, exist_ok=True)
    final, part = folder / f'{name}.json', folder / f'{name}.part.jsonl'
    if final.exists():
        print(f'{final} is there already: nothing done')
        return
    rows = {}
    if part.exists():
        for line in part.read_text(encoding='utf-8', errors='replace').splitlines():
            try:
                row = json.loads(line)
                rows[row['id']] = row
            except ValueError:  # cut off by a shutdown
                pass
    known = {s['id'] for s in samples}
    rows = {k: v for k, v in rows.items() if k in known}
    left = [s for s in samples if s['id'] not in rows]
    print(f'[exam] {name}: {len(samples)} samples, {len(rows)} answered before', flush=True)
    began, checked = time.time(), None
    if left:
        adapter = args.adapter or (RUN / 'adapters' / name if args.step else None)
        model = BASE
        if adapter:
            subprocess.run([sys.executable, '-u', os.path.abspath(__file__), '--merge', str(adapter)], check=True)
            model = MERGED
        engine = Engine(model, samples, args.seqs, not args.plain)
        print(f'[exam] engine ready after {time.time() - began:.0f} s, room for {engine.room} cache blocks of {engine.block} tokens', flush=True)
        if args.step is not None:
            checked = same_model(engine, samples, args.step, folder)
        with open(part, 'a', encoding='utf-8') as f:
            def finished(row):
                rows[row['id']] = row
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
                f.flush()
            engine.run(left, finished)
    rows = [rows[s['id']] for s in samples]
    result = evaluate(rows)
    with gzip.open(folder / f'{name}.jsonl.gz', 'wt', encoding='utf-8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    write_json(final, dict(step=args.step, summary=summary_of(result), result=result, same_model=checked, minutes=round((time.time() - began) / 60, 1)))
    part.unlink(missing_ok=True)
    show(name, result)
    print(f'[exam] summary {json.dumps(summary_of(result))}; {(time.time() - began) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('VLLM_LOG_STATS_INTERVAL', '60')
    main()
