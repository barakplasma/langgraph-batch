"""Route model calls to the collector owned by the current batch context."""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING

from ._lc_openai import install_hooks

if TYPE_CHECKING:
    from .collector import Collector

_ACTIVE_COLLECTOR: ContextVar[Collector | None] = ContextVar(
    "langgraph_batch_active_collector", default=None
)


def _is_active() -> bool:
    return _ACTIVE_COLLECTOR.get() is not None


async def _submit(payload: dict) -> dict:
    collector = _ACTIVE_COLLECTOR.get()
    if collector is None:
        raise RuntimeError("langgraph-batch collector is missing")
    return await collector.submit(payload)


def install() -> None:
    install_hooks(_is_active, _submit)
