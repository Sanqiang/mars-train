import asyncio
import mixed_luna_metrics as luna_metrics
import mixed_keyfacts as keyfacts
import json
import os
import re
from dataclasses import dataclass
from typing import Any
from openai import AsyncOpenAI, APIConnectionError

JUDGEMENT_RULES = """你是一名极其严格的中文会议纪要事实核查裁判 (Hallucination Detector)。
你的唯一任务是检查【待评测摘要】中的每一条事实陈述是否严格忠实于【原始会议记录】，绝不允许依赖常识脑补原文未提及的信息。

请按以下步骤执行：
1. 将【待评测摘要】拆分为独立的原子事实陈述（claims），重点关注：说话人归属、具体数字/时间/金额、决策结论、待办事项与负责人。
2. 逐条对照【原始会议记录】判定标签（label）：
   - "supported": 原文有明确直接依据支持。
   - "unsupported": 原文未提及、过度推断或无中生有（轻度至中度幻觉）。
   - "contradicted": 与原文内容直接矛盾，包括数字/时间错误、结论相反、或把 A 的观点/任务张冠李戴给 B（严重幻觉）。
"""

TRAIN_SYSTEM_PROMPT = JUDGEMENT_RULES + """3. 完整覆盖摘要中的所有原子事实，每条仅写一次。保留人物、数字、时间、否定词及限定条件，简洁表述。
4. 仅输出一行紧凑 JSON。顶层仅含非空 claims 数组。每项依次只写 claim 和 label。label 只能取 supported、unsupported 或 contradicted。字符串外不要加空白。格式示例：
{"claims":[{"claim":"会议于周一召开","label":"supported"},{"claim":"预算已批准","label":"unsupported"}]}"""

def _compact_claims(claims):
    pairs = [{'claim': c['claim'], 'label': c['label']} for c in claims]
    return json.dumps({'claims': pairs}, ensure_ascii=False, separators=(',', ':'))


USER_TEMPLATE = """【原始会议记录】
{transcript}

【待评测摘要】
{summary}

请严格按 JSON 格式输出逐条事实核查结果："""


@dataclass
class RewardResult:
    reward: float
    faithfulness_rate: float
    num_claims: int
    num_unsupported: int
    num_contradicted: int
    claims: list[dict[str, Any]]
    parse_ok: bool
    raw_response: str = ""
    permanent: bool = False  # asking again will not help
    precision: float | None = None  # how much of what the summary says is right (the whole reward of the first run)
    recall: float | None = None  # how much of the meeting's key facts the summary states. None: not measured
    key_facts: int = 0  # length of the meeting's list, when recall was measured
    covered: int = 0
    partial: int = 0
    coverage: list[str] | None = None  # one label per key fact, in the order of the list
    copied: float | None = None  # share of the summary copied word for word from the meeting, when recall was measured
    length: int | None = None  # letters and digits of the summary, as the length budget counts them
    budget: int | None = None  # the length budget of its meeting (mixed_keyfacts.length_budget)
    length_factor: float | None = None  # what the length check left of the reward: 1 within the budget
    quality: float | None = None  # the reward before the length check
    unfinished: str | None = None  # 'truncated', 'empty' or 'markup': not judged, reward 0 (see Unfinished)


class Unfinished(str):
    """An output with no summary to judge: it ran into the generation limit ('truncated'), or it ended without a
    usable summary ('empty', 'markup'). Training keeps it in its meeting's group with reward 0 instead of dropping
    it, and never sends it to the judge: so the update learns to finish within the limit, and the length budget
    cannot be escaped by never finishing. The text is what was generated, for the logs and the length charts."""
    reason = 'truncated'


def unfinished_result(transcript, summary):
    """The score of an output that is not judged: 0, with its length and budget."""
    _, length, most = keyfacts.length_check(summary, transcript)
    return RewardResult(reward=0.0, faithfulness_rate=0.0, num_claims=0, num_unsupported=0, num_contradicted=0,
                        claims=[], parse_ok=True, length=length, budget=most, unfinished=summary.reason)


def _extract_json(text: str) -> dict[str, Any] | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None

def _valid_judgement(raw: str) -> dict[str, Any] | None:
    obj = _extract_json(raw)
    claims = obj.get('claims') if isinstance(obj, dict) else None
    if not isinstance(claims, list) or not claims:
        return None
    for item in claims:
        if not isinstance(item, dict) or item.get('label') not in ('supported', 'unsupported', 'contradicted'):
            return None
        if not isinstance(item.get('claim'), str) or not item['claim'].strip():
            return None
    return obj



def compute_reward_from_claims(
    claims: list[dict[str, Any]],
    summary_text: str,
    min_summary_chars: int = 40,
    unsupported_weight: float = 1.0,
    contradicted_weight: float = 1.5,
) -> tuple[float, float, int, int]:
    """Precision: 1 minus the weighted share of claims the meeting does not support."""
    valid_claims = [c for c in claims if isinstance(c, dict)]
    if not valid_claims:
        return 0.0, 0.0, 0, 0

    n = len(valid_claims)
    n_unsup = sum(1 for c in valid_claims if c.get("label") == "unsupported")
    n_contra = sum(1 for c in valid_claims if c.get("label") == "contradicted")
    n_sup = sum(1 for c in valid_claims if c.get("label") == "supported")

    faithfulness = n_sup / n
    penalty = (unsupported_weight * n_unsup + contradicted_weight * n_contra) / n
    base_reward = max(0.0, 1.0 - penalty)

    length_factor = min(1.0, len(summary_text.strip()) / max(1, min_summary_chars))
    return round(base_reward * length_factor, 4), round(faithfulness, 4), n_unsup, n_contra


def combine_reward(precision: float, recall: float | None, weight: float | None) -> float:
    """reward = (1 - weight) * precision + weight * recall. weight 0.5: the average of the two.
    Without a weight, or for a meeting without key facts (recall None), the reward is precision alone."""
    if not weight or recall is None:
        return precision
    return round((1 - weight) * precision + weight * recall, 4)


LUNA_MODEL = 'gpt-6-luna'
LUNA_ENDPOINT = 'https://api.openai.com/v1'
LUNA_TIMEOUT = 900.0


def luna_key():
    token = os.getenv('OPENAI_API_KEY', '').strip()
    if not token:
        raise RuntimeError('Set OPENAI_API_KEY in the training environment before using Luna Flex.')
    return token


_LUNA_CLAIM = {
    'type': 'object', 'additionalProperties': False,
    'required': ['claim', 'label'],
    'properties': {
        'claim': {'type': 'string'},
        'label': {'type': 'string', 'enum': ['supported', 'unsupported', 'contradicted']},
    },
}
_LUNA_FORMAT = {
    'type': 'json_schema', 'name': 'meeting_claim_labels', 'strict': True,
    'schema': {
        'type': 'object', 'additionalProperties': False,
        'required': ['claims'],
        'properties': {'claims': {'type': 'array', 'items': _LUNA_CLAIM, 'minItems': 1}},
    },
}



# A tiny fixed sample: when the judge scores this, it is online.
PROBE = ('主持人：预算表周五之前交给财务。王工：好的，这件事由我负责。',
         '会议决定：预算表在周五之前交给财务，由王工负责完成，没有其他待办事项，也没有提出其他问题。')
PROBE_FACTS = ('预算表在周五之前交给财务', '预算表由王工负责', '下周一召开复盘会')


class LunaFlexScorer:
    REASONING_EFFORT = 'medium'
    prompt = TRAIN_SYSTEM_PROMPT
    schema = _LUNA_FORMAT

    def __init__(self, max_concurrency=64):
        if max_concurrency < 1:
            raise ValueError("Luna concurrency must be positive")
        self.max_concurrency = max_concurrency
        self.max_transcript_chars = None  # None: the judge reads the whole meeting
        self.max_output_tokens = None  # None: no output limit is sent
        self.model = LUNA_MODEL
        self.api_key = luna_key()
        self.timeout = float(os.getenv('GRPO_LUNA_TIMEOUT', str(LUNA_TIMEOUT)))
        if not 0 < self.timeout < float('inf'):
            raise ValueError('GRPO_LUNA_TIMEOUT must be a finite positive number of seconds')

    def _new_client(self):
        # mixed_luna_metrics.request owns retries so each 429 counts exactly once.
        from openai import DefaultAsyncHttpxClient
        http = DefaultAsyncHttpxClient(timeout=self.timeout, event_hooks={
            'request': [luna_metrics.on_request], 'response': [luna_metrics.on_response]})
        return AsyncOpenAI(base_url=LUNA_ENDPOINT, api_key=self.api_key, http_client=http,
                           timeout=self.timeout, max_retries=0)

    def _payload(self, transcript, summary, budget):
        import hashlib
        if self.max_transcript_chars and len(transcript) > self.max_transcript_chars:
            transcript = transcript[:self.max_transcript_chars] + '\n...[原文过长已截断]'
        # Preserve template boundaries even if the meeting contains template-like text.
        head, tail = USER_TEMPLATE.split('{transcript}', 1)
        prefix = head + transcript
        suffix = tail.format(summary=summary)
        prompt = self.prompt
        schema = self.schema
        route = hashlib.sha256((prompt + prefix).encode()).hexdigest()[:40]
        limit = {} if budget is None else {'max_output_tokens': budget}
        return dict(
            model=self.model, service_tier='flex', reasoning={'effort': self.REASONING_EFFORT}, store=False,
            **limit, text={'format': schema},
            prompt_cache_key='meeting-' + route,
            prompt_cache_options={'mode': 'explicit', 'ttl': '30m'},
            input=[{'role': 'developer', 'content': prompt},
                   {'role': 'user', 'content': [
                       {'type': 'input_text', 'text': prefix,
                        'prompt_cache_breakpoint': {'mode': 'explicit'}},
                       {'type': 'input_text', 'text': suffix}]}],
        )

    def prewarm_payload(self, transcript):
        # Derive both requests from the same truncation, prompt, key and schema.
        payload = self._payload(transcript, '', self.max_output_tokens)
        content = payload['input'][-1]['content']
        prefix, _ = content
        if prefix.get('prompt_cache_breakpoint') != {'mode': 'explicit'}:
            raise ValueError('Missing explicit transcript breakpoint')
        payload['input'][-1]['content'] = [prefix]
        payload['prompt_cache_options']['prewarm'] = True
        return payload

    def _coverage_payload(self, facts, summary):
        # The same request shape as _payload. The numbered key facts take the place of the transcript.
        import hashlib
        prefix, suffix = keyfacts.coverage_input(facts, summary)
        route = hashlib.sha256((keyfacts.COVERAGE_PROMPT + prefix).encode()).hexdigest()[:40]
        return dict(
            model=self.model, service_tier='flex', reasoning={'effort': self.REASONING_EFFORT}, store=False,
            text={'format': keyfacts.COVERAGE_FORMAT},
            prompt_cache_key='coverage-' + route,
            prompt_cache_options={'mode': 'explicit', 'ttl': '30m'},
            input=[{'role': 'developer', 'content': keyfacts.COVERAGE_PROMPT},
                   {'role': 'user', 'content': [
                       {'type': 'input_text', 'text': prefix,
                        'prompt_cache_breakpoint': {'mode': 'explicit'}},
                       {'type': 'input_text', 'text': suffix}]}],
        )

    def _coverage_slots(self, sem):
        """The second request of every summary waits in a line of its own, as long as the first one's. So the
        two really run side by side, and the transcript request waits exactly as long as it did without recall."""
        if sem is None:
            return None
        slots = getattr(sem, 'coverage_slots', None)
        if slots is None:
            slots = sem.coverage_slots = asyncio.Semaphore(self.max_concurrency)
        return slots

    async def _coverage_complete(self, client, facts, summary, sem):
        """Which key facts the summary states: one label per fact. None: no usable answer after 3 tries."""
        payload = self._coverage_payload(facts, summary)
        sem = self._coverage_slots(sem)
        for attempt in range(3):
            try:
                if sem is None:
                    response = await luna_metrics.request(client, payload, attempt)
                else:
                    async with sem:
                        response = await luna_metrics.request(client, payload, attempt)
            except Exception as exc:
                if (getattr(exc, 'status_code', None) != 400 or
                        getattr(exc, 'code', None) != 'invalid_response'):
                    raise
                luna_metrics.invalid_output()
                if attempt == 2:
                    break
                await asyncio.sleep(2 ** attempt)
                continue
            if response.status == 'incomplete':
                break
            if response.status != 'completed':
                if getattr(getattr(response, 'error', None), 'code', None) == 'invalid_prompt':
                    break  # a real rejection
                raise TimeoutError(f'response status {response.status}')  # temporary, asked again later
            raw = response.output_text or ''
            labels = keyfacts.parse_coverage(raw, len(facts))
            if labels:
                return labels
            luna_metrics.invalid_output()
            if not raw:
                break
        print('[Luna] coverage: no usable answer, candidate left unscored', flush=True)
        return None

    async def _judge_complete(self, client, transcript, summary, sem, depth=0):
        budget = self.max_output_tokens
        for attempt in range(3):
            payload = self._payload(transcript, summary, budget)
            try:
                if sem is None:
                    response = await luna_metrics.request(client, payload, attempt)
                else:
                    async with sem:
                        response = await luna_metrics.request(client, payload, attempt)
            except Exception as exc:
                # Only model output errors are candidate-local. Other 400s must surface.
                if (getattr(exc, 'status_code', None) != 400 or
                        getattr(exc, 'code', None) != 'invalid_response'):
                    raise
                luna_metrics.invalid_output()
                if attempt == 2:
                    print('[Luna] invalid_response: unscored candidate after 3 attempts', flush=True)
                    return ''
                print(f'[Luna] invalid_response: retry {attempt+1}/2', flush=True)
                await asyncio.sleep(2 ** attempt)
                continue
            usage = response.usage
            details = getattr(usage, 'input_tokens_details', None)
            print('[Luna] tier=%s status=%s in=%s cached=%s cache_write=%s out=%s' % (
                getattr(response, 'service_tier', None), response.status,
                getattr(usage, 'input_tokens', None), getattr(details, 'cached_tokens', None),
                getattr(details, 'cache_write_tokens', None), getattr(usage, 'output_tokens', None)),
                flush=True)
            if response.status == 'incomplete':
                if getattr(response.incomplete_details, 'reason', '') != 'max_output_tokens':
                    break
                if budget is None:  # the model's own maximum: asking again would not help
                    break
                budget = min(2 * budget, 16384)
                continue
            if response.status != 'completed':
                if getattr(getattr(response, 'error', None), 'code', None) == 'invalid_prompt':
                    break  # a real rejection
                raise TimeoutError(f'response status {response.status}')  # temporary, asked again later
            raw = response.output_text or ''
            parsed = _valid_judgement(raw)
            valid = self._validated_response(parsed, raw)
            if valid:
                return valid
            luna_metrics.invalid_output()
            if not raw:  # Refusal or no output. Never treat it as a scored summary.
                break
        return ''

    @staticmethod
    def _validated_response(parsed, raw):
        if parsed and set(parsed) == {'claims'} and all(
            set(c) == {'claim','label'} for c in parsed['claims']
        ):
            return _compact_claims(parsed['claims'])
        return ''

    async def score_one(self, transcript, summary, client=None, sem=None):
        if isinstance(summary, Unfinished):  # no request, so it is not in the judge's numbers either
            return unfinished_result(transcript, summary)
        return await luna_metrics.score(self._score_one, transcript, summary, client=client, sem=sem)

    async def _score_one(
        self,
        transcript: str,
        summary: str,
        client: AsyncOpenAI | None = None,
        sem: asyncio.Semaphore | None = None,
        facts: list[str] | None = None,
    ) -> RewardResult:
        owns_client = client is None
        if owns_client:
            client = self._new_client()
        if facts is None:
            facts = keyfacts.facts_for(transcript)  # None: this meeting is scored on precision alone
        labels = None
        try:
            if facts:
                # Two requests at the same time: is what the summary says right, and what does it leave out.
                raw, labels = await asyncio.gather(
                    self._judge_complete(client, transcript, summary, sem),
                    luna_metrics.aside('coverage', self._coverage_complete, client, facts, summary, sem),
                    return_exceptions=True)
                failed = [x for x in (raw, labels) if isinstance(x, BaseException)]
                if failed:  # the one that ends the run first, so that it is not taken for a pause
                    raise next((x for x in failed if getattr(x, 'status_code', None) in (401, 403, 404)
                                or getattr(x, 'code', None) == 'insufficient_quota'), failed[0])
            else:
                raw = await self._judge_complete(client, transcript, summary, sem)
        except Exception as e:
            status = getattr(e, 'status_code', None)
            if status in (401, 403, 404) or getattr(e, 'code', None) == 'insufficient_quota':
                raise RuntimeError(f'Luna Flex request rejected ({status}). Check API access and settings.'
                                   + (' A 403 also comes when the machine stands in a country that OpenAI does not serve.' if status == 403 else '')) from None
            if status in (400, 422):
                print(f'[Luna] HTTP {status} code={getattr(e, "code", None)}: candidate left unscored', flush=True)
                return RewardResult(0.0, 0.0, 0, 0, 0, [], False, '', permanent=True)
            if status is None and not isinstance(e, (APIConnectionError, TimeoutError)):
                raise RuntimeError(f'Luna Flex client error ({type(e).__name__})') from None
            e = RuntimeError(f'Luna Flex {type(e).__name__} status={status}')
            print(f"[Teacher Warning] score_one failed: {e}", flush=True)
            return RewardResult(
                reward=0.0,
                faithfulness_rate=0.0,
                num_claims=0,
                num_unsupported=0,
                num_contradicted=0,
                claims=[],
                parse_ok=False,
                raw_response="",
            )
        finally:
            if owns_client:
                await client.close()

        parsed = _valid_judgement(raw)
        if parsed is None:
            return RewardResult(
                reward=0.0,
                faithfulness_rate=0.0,
                num_claims=0,
                num_unsupported=0,
                num_contradicted=0,
                claims=[],
                parse_ok=False,
                raw_response=raw,
                permanent=True,
            )

        if facts and labels is None:  # no recall for this summary: a reward of precision alone would not compare
            return RewardResult(0.0, 0.0, 0, 0, 0, [], False, raw, permanent=True)

        claims = parsed['claims']
        precision, faith, n_unsup, n_contra = compute_reward_from_claims(claims, summary)
        recall, covered, partial = keyfacts.recall(labels) if labels else (None, 0, 0)
        reward, copied = combine_reward(precision, recall, keyfacts.weight()), None
        if labels:  # a summary that pastes the meeting gets both numbers for free: take that back
            copied = keyfacts.copied_share(summary, transcript)
            reward = round(reward * keyfacts.copy_guard(copied), 4)
        # Every scored summary, with or without key facts: above its meeting's budget the reward shrinks by
        # budget / length, so writing longer no longer pays by itself.
        quality = reward
        factor, length, most = keyfacts.length_check(summary, transcript)
        reward = round(reward * factor, 4)
        return RewardResult(
            reward=reward,
            faithfulness_rate=faith,
            num_claims=len(claims),
            num_unsupported=n_unsup,
            num_contradicted=n_contra,
            claims=claims,
            parse_ok=True,
            raw_response=raw,
            precision=precision,
            recall=recall,
            key_facts=len(labels) if labels else 0,
            covered=covered,
            partial=partial,
            coverage=labels,
            copied=copied,
            length=length,
            budget=most,
            length_factor=factor,
            quality=quality,
        )

    def works(self):
        """True: the judge is online, so a summary that keeps failing is itself the problem. False: wait."""
        facts = list(PROBE_FACTS) if keyfacts.weight() is not None else None  # with recall: both kinds of request
        for _ in range(2):
            result = asyncio.run(self._score_one(*PROBE, facts=facts))
            if not result.permanent:
                return result.parse_ok
        raise RuntimeError('The judge refuses every request. Check the OpenAI account and the judge settings.')

    async def score_batch(self, pairs):
        # Let the first real request populate the prefix, then release the others.
        # Different meetings proceed concurrently. Never combine multiple summaries.
        pairs = list(pairs)
        groups = {}
        for index, (transcript, summary) in enumerate(pairs):
            groups.setdefault(transcript, []).append((index, summary))
        results = [None] * len(pairs)
        sem = asyncio.Semaphore(self.max_concurrency)
        async with self._new_client() as client:
            async def score_meeting(transcript, items):
                async def score(index, summary):
                    results[index] = await self.score_one(transcript, summary, client=client, sem=sem)
                await score(*items[0])
                await asyncio.gather(*(score(*item) for item in items[1:]))
            await asyncio.gather(*(score_meeting(t, items) for t, items in groups.items()))
        return results
