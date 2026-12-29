"""Per-meeting rollout diagnostics, macro averaged over eligible meetings."""
import math
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from statistics import fmean

CLAIM_COSINE = 0.90
TOKEN = re.compile(r'[\u3400-\u9fff]|[a-z]+|\d+(?:\.\d+)?|[^\W\d_]', re.UNICODE)


def normalize(s):
    return unicodedata.normalize('NFKC', s).casefold().strip()


def lexical(texts):
    # Han characters and Latin words. Never form n-grams across answers.
    docs = [TOKEN.findall(normalize(s)) for s in texts]
    docs = [d for d in docs if d]
    if len(docs) < 2:
        return {}
    logs = [[] for d in docs]
    result = {}
    for n in range(1, 5):
        counts = [Counter(zip(*(d[j:] for j in range(n)))) for d in docs]
        if n in (2, 3):
            total = sum(sum(c.values()) for c in counts)
            if total:
                result['distinct_'+str(n)] = len(set().union(*counts)) / total
        for i, hyp in enumerate(counts):
            if not hyp:
                continue
            ref = Counter()
            for j, c in enumerate(counts):
                if i != j:
                    ref |= c
            hits = sum((hyp & ref).values())
            # BLEU-4, epsilon smoothing for missing orders, effective order for short texts.
            logs[i].append(math.log((hits or 0.1) / sum(hyp.values())))
    scores = []
    for i, d in enumerate(docs):
        length = len(d)
        target = min((len(r) for j, r in enumerate(docs) if j != i),
                     key=lambda x: (abs(length-x), x))
        scores.append(math.exp(min(0, 1-target/length) + fmean(logs[i])))
    result['self_bleu'] = fmean(scores)
    return result


MODEL = 'BAAI/bge-small-zh-v1.5'
REV = '7999e1d3359715c523056ef9478215996d62a620'
CACHE = Path('/storage/hf_cache') / ('diversity-bge-' + REV[:10])


def prepare():
    """Download pinned public weights only during setup, never during training."""
    import hashlib
    import requests
    import tempfile
    CACHE.mkdir(exist_ok=True, parents=True)
    r = requests.get(f'https://huggingface.co/api/models/{MODEL}/revision/{REV}?blobs=true', timeout=15)
    r.raise_for_status()
    info = r.json()
    assert info['sha'] == REV
    meta = {x['rfilename']: x for x in info['siblings']}
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                 'vocab.txt', 'model.safetensors'):
        entry = meta[name]
        def ok(data):
            if 'lfs' in entry:
                return hashlib.sha256(data).hexdigest() == entry['lfs']['sha256']
            blob = ('blob %d' % len(data)).encode() + bytes([0]) + data
            return hashlib.sha1(blob).hexdigest() == entry['blobId']
        path = CACHE / name
        if path.exists() and ok(path.read_bytes()):
            continue
        r = requests.get(f'https://huggingface.co/{MODEL}/resolve/{REV}/{name}', timeout=(10, 60))
        if r.status_code != 200 or not ok(r.content):
            raise ValueError((name, r.status_code, len(r.content)))
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as f:
            f.write(r.content)
        Path(f.name).replace(path)
        print('Verified', name, path.stat().st_size, flush=True)


@lru_cache(maxsize=1)
def encoder():
    import torch
    from transformers import AutoTokenizer, AutoModel
    if not (CACHE / 'model.safetensors').exists():
        raise FileNotFoundError('Run python mixed_diversity.py --prepare')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        tokenizer = AutoTokenizer.from_pretrained(CACHE, local_files_only=True, trust_remote_code=False)
        model = AutoModel.from_pretrained(CACHE, local_files_only=True, use_safetensors=True,
                                          trust_remote_code=False).eval()
    return tokenizer, model


def embed(strings):
    """Chunk long answers, average normalised CLS vectors weighted by token count."""
    import torch
    import torch.nn.functional as F
    tok, model = encoder()
    items = list(dict.fromkeys(strings))
    chunks = []
    for i, ids in enumerate(tok(items, add_special_tokens=False, truncation=False,
                                verbose=False)['input_ids']):
        for start in range(0, len(ids), 510):
            part = ids[start:start+510]
            chunks.append((i, [tok.cls_token_id, *part, tok.sep_token_id]))
    chunks.sort(key=lambda p: len(p[1]))
    with torch.inference_mode(), torch.device('cpu'):
        sums = torch.zeros(len(items), model.config.hidden_size)
        for offset in range(0, len(chunks), 16):
            batch = chunks[offset:offset+16]
            width = len(batch[-1][1])
            ids = torch.tensor([x + [tok.pad_token_id]*(width-len(x)) for _, x in batch])
            mask = ids.ne(tok.pad_token_id).long()
            vec = F.normalize(model(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0], dim=1)
            for (i, x), v in zip(batch, vec):
                sums[i] += v * (len(x)-2)
        if not (sums.norm(dim=1) > 0).all():
            raise ValueError('Empty embedding')
        return dict(zip(items, F.normalize(sums, dim=1).numpy()))


def claim_ratio(sets, vectors):
    """Count supported fact clusters / candidate-cluster incidences, ignoring local repeats."""
    import numpy as np
    if sum(bool(s) for s in sets) < 2:
        return None
    claims = sorted(set().union(*sets))
    nums = [tuple(re.findall(r'\d+(?:\.\d+)?', c)) for c in claims]
    vectors = np.stack([vectors[c] for c in claims])
    sim = vectors @ vectors.T
    clusters = []
    for i in range(len(claims)):
        # Complete linkage prevents chaining through one ambiguous match.
        matches = [(min(float(sim[i,j]) for j in group), k) for k,group in enumerate(clusters)
                   if nums[group[0]] == nums[i]]
        best, k = max(matches, default=(-1., -1))
        if best >= CLAIM_COSINE:
            clusters[k].append(i)
        else:
            clusters.append([i])
    cluster = {claims[i]: k for k,group in enumerate(clusters) for i in group}
    total = sum(len({cluster[c] for c in s}) for s in sets)
    return len(clusters) / total


def report(batches, judged):
    """Calculate before filtering flat groups. Only log aggregates, never meeting text."""
    values = defaultdict(list)
    cursor = 0
    jobs = []
    for seq, texts in batches:
        if len(seq) < 2:
            continue
        scores = judged[cursor:cursor+len(seq)]
        cursor += len(seq)
        if len(scores) != len(texts):
            raise ValueError('Unaligned judge batch')
        valid = [(text, r) for text, r in zip(texts, scores)
                 if r.parse_ok and text.strip() and math.isfinite(r.reward)]
        if len(valid) < 2:
            continue
        texts = [text for text, _ in valid]
        values['zero_reward_variance_rate'].append(float(len({r.reward for _,r in valid}) == 1))
        for key,v in lexical(texts).items():
            values[key].append(v)
        facts = [{normalize(c['claim']) for c in r.claims or [] if c.get('label') == 'supported'
                  and isinstance(c.get('claim'), str) and c['claim'].strip()} for _, r in valid]
        jobs.append((texts, facts))
    if cursor != len(judged):
        raise ValueError('Unexpected judge count')
    if jobs:
        try:
            vec = embed([s for texts,facts in jobs for s in texts+sorted(set().union(*facts))])
            for texts, facts in jobs:
                sim = fmean(float(vec[a] @ vec[b]) for a,b in combinations(texts, 2))
                values['semantic_similarity'].append(max(-1., min(1., sim)))
                ratio = claim_ratio(facts, vec)
                if ratio is not None:
                    values['unique_claim_ratio'].append(ratio)
        except Exception as exc:
            print('[diversity] embeddings unavailable:', type(exc).__name__, flush=True)
    result = {'diversity/'+k:fmean(v) for k,v in values.items() if v}
    result['diversity/eligible_groups'] = len(jobs)
    result['diversity/claim_groups'] = len(values['unique_claim_ratio'])
    result['diversity/semantic_groups'] = len(values['semantic_similarity'])
    return result


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['--prepare']:
        prepare()
    elif sys.argv[1:] == ['--report']:
        import json
        from types import SimpleNamespace
        data = json.load(sys.stdin)
        # report() only needs the number of sequences, never the token tensors.
        print(json.dumps(report([(texts, texts) for texts in data['texts']],
                                [SimpleNamespace(**r) for r in data['judged']])))

