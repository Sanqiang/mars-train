"""Scalar diagnostics for Luna Flex. Do not retain any prompt or response text."""
from collections import Counter
from contextvars import ContextVar
from math import ceil
from time import perf_counter

# One context per concurrent summary, not per meeting or API attempt.
_active = ContextVar('luna_measurements', default=None)
ERROR_TYPES = ('fabrication', 'numeric_error', 'speaker_misattribution', 'contradiction')


async def on_request(request):
    item = _active.get()
    if item is not None:
        item['counts']['http_requests'] += 1
        if request.headers.get('x-stainless-retry-count', '0') != '0':
            item['counts']['sdk_retries'] += 1


async def on_response(response):
    item = _active.get()
    if item is not None:
        status = response.status_code
        if status == 429:
            item['counts']['http_429'] += 1
        elif status >= 500:
            item['counts']['http_5xx'] += 1
        elif 400 <= status < 500:
            item['counts']['http_other_4xx'] += 1


# GPT-6 Luna text, global endpoint, USD per million tokens (2026-12-15).
# https://developers.openai.com/api/docs/pricing?latest-pricing=flex
# Input, cache read, 30m write, 12h write, output. Apply length per call.
_LUNA_FLEX = (0.05, 0.005, 0.0625, 0.125, 0.25)


def _price_response(counts, response, usage, details, tier):
    model = getattr(response, 'model', None)
    if model and model != 'gpt-6-luna' and not model.startswith('gpt-6-luna-'):
        return
    # The judge requests Flex and explicitly sets 30m TTL.
    scale = {'flex': 1, 'default': 2, 'standard': 2}.get(tier or 'flex')
    inputs = getattr(usage, 'input_tokens', None)
    outputs = getattr(usage, 'output_tokens', None)
    reads = getattr(details, 'cached_tokens', None)
    writes = getattr(details, 'cache_write_tokens', None)
    ttls = getattr(details, 'cache_write_tokens_details', None)
    short = getattr(ttls, 'ttl_30m_tokens', None)
    long = getattr(ttls, 'ttl_12h_tokens', None)
    if isinstance(ttls, dict):
        short, long = ttls.get('ttl_30m_tokens'), ttls.get('ttl_12h_tokens')
    if not scale or any(type(x) is not int or x < 0 for x in (inputs, outputs, reads)):
        return
    if short is None and long is None:
        short, long = writes, 0
    if any(type(x) is not int or x < 0 for x in (short, long)):
        return
    if writes is not None and writes != short + long:
        return
    ordinary = inputs - reads - short - long
    if ordinary < 0:
        return
    a, b, c, d, e = _LUNA_FLEX
    in_scale = scale * (2 if inputs > 272_000 else 1)
    out_scale = scale * (1.5 if inputs > 272_000 else 1)
    # output_tokens already includes reasoning. Use the partitioned write counts once.
    counts['input_usd'] += (ordinary*a + reads*b + short*c + long*d) * in_scale / 1_000_000
    counts['output_usd'] += outputs * e * out_scale / 1_000_000
    counts['priced_calls'] += 1
    counts['tier_assumed'] += int(not tier)


def observe(counts, response, requested_tier='flex'):
    counts['responses'] += 1
    status = getattr(response, 'status', None)
    counts['completed'] += int(status == 'completed')
    counts['incomplete'] += int(status == 'incomplete')
    reason = getattr(getattr(response, 'incomplete_details', None), 'reason', None)
    counts['output_limit_hits'] += int(status == 'incomplete' and reason == 'max_output_tokens')
    tier = getattr(response, 'service_tier', None)
    if tier:
        counts['tier_reported'] += 1
        counts['flex_responses'] += int(tier == 'flex')
    usage = getattr(response, 'usage', None)
    details = getattr(usage, 'input_tokens_details', None)
    output = getattr(usage, 'output_tokens_details', None)
    for obj, field in ((usage, 'input_tokens'), (usage, 'output_tokens'),
                       (details, 'cached_tokens'), (details, 'cache_write_tokens'),
                       (output, 'reasoning_tokens')):
        n = getattr(obj, field, None)
        if type(n) is int and n >= 0:
            counts[field] += n
    total = getattr(usage, 'input_tokens', None)
    cached = getattr(details, 'cached_tokens', None)
    if type(total) is int and type(cached) is int and 0 <= cached <= total:
        counts['cache_observations'] += 1
        counts['cache_hits'] += int(cached > 0)
        counts['cache_input'] += total
        counts['cache_read'] += cached
    if type(total) is int and type(getattr(usage, 'output_tokens', None)) is int:
        counts['usage_responses'] += 1
    if not tier and requested_tier == 'default':
        counts['standard_tier_assumed'] += 1
        tier = 'default'
    _price_response(counts, response, usage, details, tier)


def _backoff(exc, number):
    import random
    headers = getattr(getattr(exc, 'response', None), 'headers', {})
    for name, factor in (('retry-after-ms', .001), ('retry-after', 1.0)):
        try:
            delay = float(headers.get(name)) * factor
            if 0 < delay <= 120:
                return delay + random.uniform(0, .25)
        except (TypeError, ValueError):
            pass
    return (2 ** (number - 1)) * random.uniform(.8, 1.2)


async def request(client, payload, attempt):
    import asyncio
    from openai import APIConnectionError, APITimeoutError
    # The scorer shares one client across tasks. Never change its tier or retry settings.
    if getattr(client, 'max_retries', 0):
        client = client.with_options(max_retries=0)
    if payload.get('service_tier') != 'flex':
        return await _request_once(client, payload, attempt)
    item = _active.get()
    limited = transient = 0
    while True:
        try:
            return await _request_once(client, payload, attempt + limited + transient)
        except Exception as exc:
            status = getattr(exc, 'status_code', None)
            if getattr(exc, 'code', None) == 'insufficient_quota':
                raise
            if isinstance(exc, APITimeoutError):
                raise  # it used up all of GRPO_LUNA_TIMEOUT. Do not hold the batch for two more rounds.
            if status == 429:
                if limited == 3:
                    break
                limited += 1
                if item is not None:
                    item['counts']['flex_429_retries'] += 1
                delay = _backoff(exc, limited)
            elif (status in (408, 409) or (status or 0) >= 500 or
                  isinstance(exc, (APIConnectionError, TimeoutError))):
                if transient == 2:
                    raise
                transient += 1
                delay = _backoff(exc, transient)
            else:
                raise
        await asyncio.sleep(delay)

    if item is not None:
        item['counts']['standard_fallbacks'] += 1
    print('[Luna] Flex 429 after 3 retries, using Standard once', flush=True)
    return await _request_once(client, dict(payload, service_tier='default'),
                               attempt + limited + transient + 1)


import mixed_archive as archive

async def _request_once(client, payload, attempt):
    import json
    try:
        response = await archive.request(_measured_request,client,payload,attempt)
    except json.JSONDecodeError:
        raise TimeoutError('damaged response body') from None  # temporary
    if isinstance(response, str):  # the SDK returns the raw text when a 200 is not JSON
        raise TimeoutError('damaged response body')
    return response

async def _measured_request(client, payload, attempt):
    item = _active.get()
    if item is None:
        return await client.responses.create(**payload)
    counts = item['counts']
    counts['api_calls'] += 1
    counts['app_retries'] += int(attempt > 0)
    start = perf_counter()
    call = dict(kind=item.get('kind') or ('prewarm' if payload.get('prompt_cache_options', {}).get('prewarm') else 'score'),
                attempt=attempt, requested_tier=payload.get('service_tier'),
                cached_tokens=None, cache_write_tokens=None, cost_usd=None)
    prior = counts['input_usd'] + counts['output_usd']
    priced = counts['priced_calls']
    try:
        response = await client.responses.create(**payload)
    except BaseException as exc:
        counts['api_failures'] += 1
        counts['timeouts'] += int(isinstance(exc, TimeoutError) or 'Timeout' in type(exc).__name__)
        status = getattr(exc, 'status_code', None)
        # Rate limits and answers in a wrong format have counters of their own; a cancelled request did not fail.
        counts['other_failures'] += int(isinstance(exc, Exception) and status != 429 and not (
            status == 400 and getattr(exc, 'code', None) == 'invalid_response'))
        call.update(status='error', error=type(exc).__name__, http_status=getattr(exc,'status_code',None))
        raise
    else:
        try:
            observe(counts, response, payload.get('service_tier'))
            usage = getattr(response, 'usage', None)
            details = getattr(usage, 'input_tokens_details', None)
            call.update(status=getattr(response, 'status', None), tier=getattr(response, 'service_tier', None),
                        input_tokens=getattr(usage, 'input_tokens', None),
                        output_tokens=getattr(usage, 'output_tokens', None),
                        cached_tokens=getattr(details, 'cached_tokens', None),
                        cache_write_tokens=getattr(details, 'cache_write_tokens', None))
            if counts['priced_calls'] > priced:
                call['cost_usd'] = counts['input_usd'] + counts['output_usd'] - prior
        except Exception as exc:
            print('[Luna metrics]', type(exc).__name__, flush=True)
        return response
    finally:
        call['elapsed_s'] = perf_counter() - start
        item['latencies'].append(call['elapsed_s'])
        item.setdefault('calls', []).append(call)
        print('[Luna call]', call['kind'], 'elapsed_s=%.3f' % call['elapsed_s'],
              'cached_tokens=', call['cached_tokens'], 'cache_write_tokens=', call['cache_write_tokens'],
              'cost_usd=', call['cost_usd'], flush=True)


async def aside(kind, method, *args, **kwargs):
    """A second request for the same summary, made while the first one is still running. It counts on its
    own, so that each request's cost stays its own. _score adds it to the summary's numbers at the end."""
    parent = _active.get()
    if parent is None:
        return await method(*args, **kwargs)
    item = {'counts': Counter(), 'latencies': [], 'kind': kind}
    token = _active.set(item)
    try:
        return await method(*args, **kwargs)
    finally:
        _active.reset(token)
        parent.setdefault('asides', []).append(item)


def _add_asides(item):
    # The transcript-cache counters are left out: these requests do not contain the transcript.
    for extra in item.pop('asides', ()):
        counts, kind = extra['counts'], extra['kind']
        for key in ('cache_observations', 'cache_hits', 'cache_input', 'cache_read'):
            counts.pop(key, None)
        item['counts'][kind + '_invalid_outputs'] += counts.pop('invalid_outputs', 0)  # kept apart: another prompt
        item['counts'].update(counts)
        item['counts'][kind + '_calls'] += counts['api_calls']
        item.setdefault(kind + '_latencies', []).extend(extra['latencies'])
        item.setdefault('calls', []).extend(extra.get('calls', ()))


def carry(old, new):
    """A summary is asked again after a temporary failure. The requests of the attempt that failed were made,
    and some were answered and billed: they stay in the numbers of the summary. Times are those of the answer
    that was used."""
    before, after = getattr(old, '_luna_stats', None), getattr(new, '_luna_stats', None)
    if before and after:
        after['counts'].update(before['counts'])
    elif before:
        new._luna_stats = before


def invalid_output():
    item = _active.get()
    if item is not None:
        item['counts']['invalid_outputs'] += 1


async def score(method, *args, **kwargs):
    from functools import partial
    return await archive.judge(partial(_score,method),*args,**kwargs)

async def _score(method, *args, **kwargs):
    item = {'counts': Counter(), 'latencies': []}
    token = _active.set(item)
    start = perf_counter()
    try:
        result = await method(*args, **kwargs)
    finally:
        _active.reset(token)
    _add_asides(item)
    item['score_s'] = perf_counter() - start
    counts = item['counts']
    counts['valid'] = int(result.parse_ok)
    if result.parse_ok:
        for claim in result.claims:
            counts['claims'] += 1
            label = claim.get('label')
            if label in ('supported', 'unsupported', 'contradicted'):
                counts[label] += 1
            if 'error_type' in claim:
                counts['typed_claims'] += 1
            kind = claim.get('error_type')
            if kind in ERROR_TYPES:
                counts[kind] += 1
    # Outside the dataclass fields so the rollout JSON format is unchanged.
    result._luna_stats = item
    return result


def collect(results):
    return [r._luna_stats for r in results if hasattr(r, '_luna_stats')]


def _summary_metrics(rows, prefix):
    if not rows:
        return {}
    counts = Counter()
    for item in rows:
        counts.update(item['counts'])
    n = len(rows)
    out = {key: counts[key] for key in (
        'api_calls', 'app_retries','flex_429_retries','standard_fallbacks','standard_tier_assumed', 'api_failures', 'timeouts', 'responses',
        'incomplete', 'output_limit_hits', 'invalid_outputs', 'usage_responses',
        'cache_observations', 'claims')}
    if counts['api_calls']:
        out['cost_coverage_rate'] = counts['priced_calls'] / counts['api_calls']
    if counts['priced_calls']:
        out['cost_usd'] = counts['input_usd'] + counts['output_usd']
        out['input_cost_usd'] = counts['input_usd']
        out['output_cost_usd'] = counts['output_usd']
        out['cost_per_summary_usd'] = out['cost_usd'] / n
        out['cost_assumed_flex_calls'] = counts['tier_assumed']
    for key in ('input_tokens','output_tokens','cached_tokens','cache_write_tokens','reasoning_tokens'):
        if key in counts:
            out[key] = counts[key]
    if counts['http_requests']:
        for key in ('http_requests','sdk_retries','http_429','http_5xx','http_other_4xx'):
            out[key] = counts[key]
    out.update(summaries=n, parse_success_rate=counts['valid']/n,
               api_calls_per_summary=counts['api_calls']/n)
    for key, num, den in [('cache_token_hit_rate','cache_read','cache_input'),
                          ('cache_request_hit_rate','cache_hits','cache_observations'),
                          ('flex_rate','flex_responses','tier_reported'),
                          ('completion_rate','completed','api_calls'),
                          ('claims_per_valid_summary','claims','valid')]:
        if counts[den]:
            out[key] = counts[num]/counts[den]
    if counts['claims']:
        for key in ('supported', 'unsupported', 'contradicted'):
            out[key+'_rate'] = counts[key]/counts['claims']
    if counts['typed_claims']:
        for key in ERROR_TYPES:
            out[key+'_rate'] = counts[key] / counts['typed_claims']
    for key, durations in [('api', [t for r in rows for t in r['latencies']]),
                           ('summary', [r['score_s'] for r in rows])]:
        if durations:
            out[key+'_latency_mean_s'] = sum(durations)/len(durations)
            out[key+'_latency_p95_s'] = sorted(durations)[ceil(.95*len(durations))-1]
    out['other_failures'] = counts['other_failures']  # timeouts, 5xx, lost connections, refused requests
    extra = [t for r in rows for t in r.get('coverage_latencies', ())]
    if extra:  # the second request of each summary: which key facts it states
        out['coverage_calls'] = counts['coverage_calls']
        out['coverage_latency_mean_s'] = sum(extra)/len(extra)
        out['coverage_invalid_outputs'] = counts['coverage_invalid_outputs']
    return {prefix+'/'+k:v for k,v in out.items()}


def warm_item():
    return dict(counts=Counter(), latencies=[], calls=[], elapsed_s=0., ok=False,
                fallback=False, status='not_started')


async def prewarm(scorer, client, transcript, sem, timeout, item):
    """One bounded Flex attempt, no SDK/app retries or Standard fallback."""
    import asyncio
    start = perf_counter()
    token = _active.set(item)
    try:
        payload = scorer.prewarm_payload(transcript)
        async with asyncio.timeout(timeout):
            async with sem:
                response = await _request_once(client, payload, 0)
        item['status'] = getattr(response, 'status', None)
        # A completed call can be ineligible for caching (e.g. a short prefix).
        counts = item['counts']
        item['ok'] = item['status'] == 'completed' and bool(
            counts['cached_tokens'] or counts['cache_write_tokens'])
        if item['status'] == 'completed' and not item['ok']:
            item['status'] = 'uncached'
    except asyncio.CancelledError:
        item['status'] = 'cancelled'
        raise
    except Exception as exc:
        item['status'] = type(exc).__name__
    finally:
        _active.reset(token)
        item['elapsed_s'] = perf_counter() - start
        print('[Luna prewarm]', item['status'], '%.3fs' % item['elapsed_s'],
              'cached_tokens=', item['counts'].get('cached_tokens'),
              'cache_write_tokens=', item['counts'].get('cache_write_tokens'), flush=True)
    return item['ok']


def aggregate(rows, prefix, prewarms=()):
    """Preserve summary/parse metrics. Include all billed attempts in batch costs."""
    out = _summary_metrics(rows, prefix)
    if not prewarms:
        return out
    warm, total = Counter(), Counter()
    for item in prewarms:
        warm.update(item['counts'])
    total.update(warm)
    for item in rows:
        total.update(item['counts'])
    timings = [w['elapsed_s'] for w in prewarms]
    values = dict(prewarm_meetings=len(prewarms),
                  prewarm_successes=sum(w['ok'] for w in prewarms),
                  prewarm_fallbacks=sum(w['fallback'] for w in prewarms),
                  prewarm_timeouts=sum('Timeout' in w['status'] for w in prewarms),
                  prewarm_cancelled=sum(w['status']=='cancelled' for w in prewarms),
                  prewarm_latency_mean_s=sum(timings)/len(timings),
                  prewarm_latency_max_s=max(timings))
    for key in ('api_calls', 'priced_calls', 'input_tokens', 'cached_tokens', 'cache_write_tokens', 'output_tokens'):
        values['prewarm_'+key] = warm[key]
        values['total_'+key] = total[key]
    if total['api_calls']:
        values['cost_coverage_rate'] = total['priced_calls'] / total['api_calls']
    if warm['priced_calls']:
        values['prewarm_cost_usd'] = warm['input_usd'] + warm['output_usd']
    if total['priced_calls']:
        values['input_cost_usd'] = total['input_usd']
        values['output_cost_usd'] = total['output_usd']
        values['cost_usd'] = total['input_usd'] + total['output_usd']
        if rows:
            values['cost_per_summary_usd'] = values['cost_usd'] / len(rows)
    out.update({prefix+'/'+key: value for key, value in values.items()})
    return out
