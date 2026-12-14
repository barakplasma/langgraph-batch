import asyncio

import pytest
from langchain_openai import ChatOpenAI
from openai import DefaultAsyncHttpxClient

from examples.classify import build_graph
from langgraph_batch import BatchAPI, BatchSettings


@pytest.fixture
def graph_and_batch(mockagents_url):
    model = ChatOpenAI(model="gpt-4o-mini", base_url=mockagents_url, api_key="test")
    graph = build_graph(model)
    batch = BatchAPI(
        graph,
        BatchSettings(base_url=mockagents_url, api_key="test", poll_interval="1s"),
    )
    return graph, batch


async def test_batch_matches_ordinary_graph_for_1000_inputs(
    graph_and_batch, monkeypatch
):
    graph, batch = graph_and_batch
    inputs = [{"text": f"message-{index:04}"} for index in range(1000)]
    requests = []
    send = DefaultAsyncHttpxClient.send

    async def record(client, request, *args, **kwargs):
        requests.append((request.method, request.url.path))
        return await send(client, request, *args, **kwargs)

    monkeypatch.setattr(DefaultAsyncHttpxClient, "send", record)

    ordinary = await graph.abatch(inputs, config={"max_concurrency": 25})
    assert requests == [("POST", "/v1/chat/completions")] * len(inputs)
    assert ordinary == [
        {"text": item["text"], "label": item["text"]} for item in inputs
    ]
    requests.clear()

    batched = await batch.abatch(inputs)

    assert batched == ordinary
    assert requests.count(("POST", "/v1/files")) == 1
    assert requests.count(("POST", "/v1/batches")) == 1
    assert all(path.startswith(("/v1/files", "/v1/batches")) for _, path in requests)


async def test_ordinary_invocation_is_isolated_during_batch(
    graph_and_batch, monkeypatch
):
    graph, batch = graph_and_batch
    submitting = asyncio.Event()
    resume_batch = asyncio.Event()
    requests = []
    send = DefaultAsyncHttpxClient.send

    async def pause_submission(client, request, *args, **kwargs):
        path = request.url.path
        requests.append((request.method, path))
        if request.method == "POST" and path == "/v1/batches":
            submitting.set()
            await resume_batch.wait()
        return await send(client, request, *args, **kwargs)

    monkeypatch.setattr(DefaultAsyncHttpxClient, "send", pause_submission)

    async with asyncio.TaskGroup() as tasks:
        run = tasks.create_task(batch.abatch([{"text": "batch-only"}]))
        await asyncio.wait_for(submitting.wait(), timeout=10)
        ordinary = await graph.ainvoke({"text": "interactive-only"})
        assert not run.done()
        resume_batch.set()

    assert ordinary == {"text": "interactive-only", "label": "interactive-only"}
    assert run.result() == [{"text": "batch-only", "label": "batch-only"}]
    assert requests.count(("POST", "/v1/chat/completions")) == 1
