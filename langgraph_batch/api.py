import asyncio
import logging
from typing import Any, Generic, TypeVar
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import get_config_list
from langgraph.pregel import Pregel

from .collector import Collector
from .intercept import _ACTIVE_COLLECTOR
from .settings import BatchSettings

Input = TypeVar("Input")
Output = TypeVar("Output")
logger = logging.getLogger(__name__)


class BatchAPI(Generic[Input, Output]):
    """Run an async graph with OpenAI chat completions collected into batches."""

    def __init__(
        self, graph: Pregel, settings: BatchSettings, *, job_id: str | None = None
    ) -> None:
        self.graph = graph
        self.settings = settings
        self.job_id = job_id

    async def abatch(
        self,
        inputs: list[Input],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any,
    ) -> list[Output]:
        configs = get_config_list(config, len(inputs))
        if not inputs:
            return []
        limit = configs[0].get("max_concurrency")
        if limit is not None and limit < 1:
            raise ValueError("max_concurrency must be positive")
        if limit is not None and limit < len(inputs):
            logger.warning("max_concurrency=%d reduces batch size", limit)
        slots = asyncio.Semaphore(limit or len(inputs))
        job_id = self.job_id or uuid4().hex
        collector = Collector(self.settings, job_id)

        async def invoke(index: int, value: Input):
            cfg = configs[index]
            cfg.setdefault("configurable", {}).setdefault(
                "thread_id", f"{job_id}:{index}"
            )
            async with slots:
                with collector.run(index):
                    return await self.graph.ainvoke(value, cfg, **kwargs)

        worker = asyncio.create_task(collector.serve())
        token = _ACTIVE_COLLECTOR.set(collector)
        try:
            tasks = [asyncio.create_task(invoke(i, v)) for i, v in enumerate(inputs)]
        finally:
            _ACTIVE_COLLECTOR.reset(token)
        try:
            return await asyncio.gather(*tasks, return_exceptions=return_exceptions)
        finally:
            # On early failure or caller cancellation, don't leave sibling
            # invocations waiting on a collector that's no longer running.
            for task in tasks:
                if not task.done():
                    task.cancel()
            worker.cancel()
            await asyncio.gather(worker, *tasks, return_exceptions=True)
