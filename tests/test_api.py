import asyncio
from unittest.mock import AsyncMock

import pytest

from langgraph_batch import BatchAPI, BatchSettings
from langgraph_batch.intercept import _ACTIVE_COLLECTOR


@pytest.fixture
def settings():
    return BatchSettings(base_url="http://localhost:1/v1", api_key="test")


@pytest.fixture
def rounds(monkeypatch):
    calls = []

    async def run_batch(settings, job_id, lines):
        calls.append(lines)
        return dict(reversed(list(lines.items())))

    monkeypatch.setattr("langgraph_batch.collector.run_batch", run_batch)
    return calls


class Graph:
    async def ainvoke(self, value, config, **kwargs):
        return await _ACTIVE_COLLECTOR.get().submit(
            {"value": value, "thread": config["configurable"]["thread_id"], **kwargs}
        )


async def test_config_and_concurrency(settings, rounds):
    api = BatchAPI(Graph(), settings, job_id="test")
    config = {"max_concurrency": 2, "configurable": {}}
    records = await api.abatch([4, 3, 2], config, output_keys="x")
    assert list(map(len, rounds)) == [2, 1]
    assert records == [
        {"value": value, "thread": f"test:{i}", "output_keys": "x"}
        for i, value in enumerate([4, 3, 2])
    ]
    assert config["configurable"] == {}
    records = await api.abatch([1, 2], [{"configurable": {"thread_id": "a"}}, {}])
    assert [r["thread"] for r in records] == ["a", "test:1"]
    assert await api.abatch([]) == []
    with pytest.raises(ValueError, match="same length"):
        await api.abatch([1], [])
    assert _ACTIVE_COLLECTOR.get() is None


async def test_slow_run_and_multiple_rounds(settings, rounds):
    ready = asyncio.Event()

    class SlowGraph:
        async def ainvoke(self, value, config):
            if value == 1:
                await ready.wait()
                return "done"
            collector = _ACTIVE_COLLECTOR.get()
            await collector.submit({"seq": 1})
            ready.set()
            return await collector.submit({"seq": 2})

    settings.flush_interval = "10ms"
    async with asyncio.timeout(2):
        assert await BatchAPI(SlowGraph(), settings).abatch([0, 1]) == [
            {"seq": 2},
            "done",
        ]
    assert len(rounds) == 2


@pytest.mark.parametrize("collect", [True, False])
async def test_transport_failure(settings, monkeypatch, collect):
    monkeypatch.setattr(
        "langgraph_batch.collector.run_batch",
        AsyncMock(side_effect=ValueError("failed")),
    )
    async with asyncio.timeout(2):
        call = BatchAPI(Graph(), settings).abatch([1, 2], return_exceptions=collect)
        if collect:
            assert all(isinstance(e, ValueError) for e in await call)
        else:
            with pytest.raises(ValueError, match="failed"):
                await call
    assert _ACTIVE_COLLECTOR.get() is None


async def test_cancel_stops_worker(settings, monkeypatch):
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def blocked(*args):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    monkeypatch.setattr("langgraph_batch.collector.run_batch", blocked)
    async with asyncio.timeout(2):
        task = asyncio.create_task(BatchAPI(Graph(), settings).abatch([1]))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stopped.is_set()


async def test_failed_line_stays_in_its_slot(settings, monkeypatch):
    async def mixed(settings, job_id, lines):
        return {
            key: ValueError("line failed") if body["value"] == 2 else body
            for key, body in reversed(lines.items())
        }

    monkeypatch.setattr("langgraph_batch.collector.run_batch", mixed)
    api = BatchAPI(Graph(), settings)
    async with asyncio.timeout(2):
        first, failed, last = await api.abatch([1, 2, 3], return_exceptions=True)
        assert (first["value"], last["value"]) == (1, 3)
        assert isinstance(failed, ValueError)
        with pytest.raises(ValueError, match="line failed"):
            await api.abatch([1, 2, 3])
