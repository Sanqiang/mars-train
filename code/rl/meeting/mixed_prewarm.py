"""Overlap one prefix-only Flex call per meeting with its GPU rollout."""
import asyncio
from concurrent.futures import Future, InvalidStateError, ThreadPoolExecutor
import math
import os
import queue
from time import perf_counter

import mixed_luna_metrics as metrics


def enabled():
    return os.getenv('GRPO_LUNA_PREWARM', '1') == '1'


def timeout_s():
    value = float(os.getenv('GRPO_LUNA_PREWARM_TIMEOUT', '60'))
    if not math.isfinite(value) or value <= 0:
        raise ValueError('GRPO_LUNA_PREWARM_TIMEOUT must be positive and finite')
    return value


class TrainingJudge:
    """One async worker and HTTP pool for a batch. GPU code only signals readiness."""
    def __init__(self, scorer, transcripts, *, enabled):
        self.scorer = scorer
        self.transcripts = list(transcripts)
        self.inputs = [Future() for _ in self.transcripts]
        self.timeout = timeout_s() if enabled else None
        self.warms = [metrics.warm_item() for _ in self.inputs] if enabled else []
        self.first_ready = None
        self.wall_s = 0.
        self.scored = queue.SimpleQueue()  # (meeting, its scores) as soon as a meeting is complete

    def __enter__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='train-luna')
        self.job = self.pool.submit(asyncio.run, self._run())
        return self

    def __exit__(self, exc_type, exc, tb):
        # Never leave a worker waiting for outputs that failed to generate.
        for f in self.inputs:
            if not f.done():
                f.cancel()
        if exc_type and hasattr(self, 'loop') and not self.job.done():
            try:
                self.loop.call_soon_threadsafe(self.task.cancel)
            except RuntimeError:  # worker already closed
                pass
        self.pool.shutdown(wait=True)

    def release(self, index, texts):
        # Keep original slot order, even when meetings finish out of order.
        usable = tuple(texts) if len(texts) >= 2 else ()
        if usable and self.first_ready is None:
            self.first_ready = perf_counter()
        try:
            self.inputs[index].set_result(usable)
        except InvalidStateError:
            self.job.result()  # the judge already stopped: show its own error (no credit, wrong key)
            raise

    def result(self):
        if not all(f.done() for f in self.inputs):
            raise RuntimeError('Unreleased meeting in training batch')
        return self.job.result()

    def completed(self):
        """Each meeting with all its scores, in the order they finish. Ends with the worker: result() has its error."""
        left = len(self.transcripts)
        while left:
            try:
                item = self.scored.get(timeout=.2)
            except queue.Empty:
                if self.job.done() and self.scored.empty():
                    return
                continue
            left -= 1
            yield item

    async def _run(self):
        self.task = asyncio.current_task()
        self.loop = asyncio.get_running_loop()
        sem = asyncio.Semaphore(self.scorer.max_concurrency)
        async with self.scorer._new_client() as client:
            jobs = [asyncio.create_task(self._report(i, t, client, sem))
                    for i, t in enumerate(self.transcripts)]
            try:
                groups = await asyncio.gather(*jobs)
            finally:
                for job in jobs:
                    job.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)
        if self.first_ready is not None:
            self.wall_s = perf_counter() - self.first_ready
        return [r for group in groups for r in group]

    async def _report(self, index, *call):
        scores = await self._meeting(index, *call)
        self.scored.put((index, scores))
        return scores

    async def _meeting(self, index, transcript, client, sem):
        warm = None
        if self.warms:
            warm = asyncio.create_task(metrics.prewarm(
                self.scorer, client, transcript, sem, self.timeout, self.warms[index]))
        try:
            texts = await asyncio.wrap_future(self.inputs[index])
            # Account for billed writes even if generation yielded no usable pair.
            warm_ok = await warm if warm else False
            if not texts:
                return []
        finally:
            if warm and not warm.done():
                warm.cancel()
                await asyncio.gather(warm, return_exceptions=True)

        async def score(text):
            return await self.scorer.score_one(transcript, text, client=client, sem=sem)

        # The shared HTTP semaphore is the only concurrency cap. The scores stay in the order of the texts.
        results = [None] * len(texts)
        rest = list(range(len(texts)))
        if not warm_ok:
            if self.warms:
                self.warms[index]['fallback'] = True
            # The first request writes the cache for the others. An output that is not judged sends none.
            first = next((i for i, text in enumerate(texts) if not getattr(text, 'reason', None)), None)
            if first is not None:
                results[first] = await score(texts[first])
                rest.remove(first)
        for i, result in zip(rest, await asyncio.gather(*(score(texts[i]) for i in rest))):
            results[i] = result
        return results
