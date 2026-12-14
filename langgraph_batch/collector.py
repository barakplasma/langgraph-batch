"""One event-loop-local barrier and submission worker per abatch call."""

import asyncio
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import count

from .errors import BatchError
from .settings import BatchSettings
from .transport import run_batch

_run: ContextVar[tuple[int, count]] = ContextVar("langgraph_batch_run")


class Collector:
    def __init__(self, settings: BatchSettings, job_id: str):
        self.settings = settings
        self.job_id = job_id
        self.active = 0
        self.parked: Counter[int] = Counter()
        self.pending: dict[str, tuple[dict, asyncio.Future]] = {}
        self.changed = asyncio.Event()
        self.deadline = 0.0

    @contextmanager
    def run(self, index: int):
        token = _run.set((index, count()))
        self.active += 1
        try:
            yield
        finally:
            self.active -= 1
            _run.reset(token)
            self.changed.set()

    async def submit(self, payload: dict) -> dict:
        index, sequence = _run.get()
        key = f"{self.job_id}:{index}:{next(sequence)}"
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        if not self.pending:
            self.deadline = loop.time() + self.settings.flush_seconds
        self.pending[key] = payload, future
        self.parked[index] += 1
        self.changed.set()
        try:
            return await future
        finally:
            self.pending.pop(key, None)
            self.parked[index] -= 1
            if not self.parked[index]:
                del self.parked[index]
            self.changed.set()

    async def serve(self) -> None:
        while True:
            await self.changed.wait()
            self.changed.clear()
            if not self.pending:
                continue
            # Count distinct runs so parallel calls in one node cannot satisfy
            # the barrier for other runs that are still doing local work.
            if len(self.parked) < self.active:
                try:
                    async with asyncio.timeout_at(self.deadline):
                        await self.changed.wait()
                    continue
                except TimeoutError:
                    pass
            pending, self.pending = self.pending, {}
            lines = {key: body for key, (body, _) in pending.items()}
            try:
                results = await run_batch(self.settings, self.job_id, lines)
            except Exception as exc:  # noqa: BLE001 - propagate transport failures to every waiter
                results = dict.fromkeys(lines, exc)
            for key, (_, future) in pending.items():
                if future.done():
                    continue
                result = results.get(key)
                if result is None:
                    future.set_exception(BatchError(f"Missing result for {key}"))
                elif isinstance(result, Exception):
                    future.set_exception(result)
                else:
                    future.set_result(result)
