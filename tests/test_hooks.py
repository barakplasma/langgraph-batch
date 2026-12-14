import asyncio
from contextlib import contextmanager

import httpx
import pytest
from langchain_openai import ChatOpenAI

from langgraph_batch.intercept import _ACTIVE_COLLECTOR, install


def completion(content):
    return {
        "id": "test",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


class StubCollector:
    def __init__(self, label):
        self.label = label
        self.requests = []

    async def submit(self, payload):
        self.requests.append(payload)
        await asyncio.sleep(0)
        return completion(self.label)


@contextmanager
def active_collector(collector):
    token = _ACTIVE_COLLECTOR.set(collector)
    try:
        yield
    finally:
        _ACTIVE_COLLECTOR.reset(token)


@pytest.fixture
async def chat_client():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=completion("interactive"))

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        with httpx.Client(transport=transport) as sync_client:
            yield (
                {
                    "model": "test-model",
                    "api_key": "test-key",
                    "base_url": "https://mock-batch.example/v1",
                    "max_retries": 0,
                    "http_client": sync_client,
                    "http_async_client": client,
                },
                requests,
            )


async def test_context_isolation_and_idempotent_install(chat_client):
    client_options, interactive = chat_client
    model = ChatOpenAI(**client_options)
    first, second = StubCollector("first"), StubCollector("second")

    install()
    install()

    async def batch_call(collector):
        with active_collector(collector):
            return await asyncio.create_task(model.ainvoke("classify this"))

    results = await asyncio.gather(
        batch_call(first), batch_call(second), model.ainvoke("outside context")
    )

    assert [message.content for message in results] == [
        "first",
        "second",
        "interactive",
    ]
    assert len(interactive) == 1
    for collector in (first, second):
        (request,) = collector.requests
        assert request["model"] == "test-model"
        assert request["messages"] == [{"role": "user", "content": "classify this"}]
        assert "stream" not in request
        assert "stream_options" not in request


async def test_sync_invoke_is_guarded_only_in_batch(chat_client):
    client_options, interactive = chat_client
    model = ChatOpenAI(**client_options)
    collector = StubCollector("unused")

    with (
        active_collector(collector),
        pytest.raises(RuntimeError, match="needs async nodes"),
    ):
        model.invoke("input")

    assert model.invoke("input").content == "interactive"
    assert len(interactive) == 1
    assert not collector.requests


@pytest.mark.parametrize("responses", [False, True])
async def test_explicit_streaming_is_rejected(chat_client, responses):
    client_options, interactive = chat_client
    model = ChatOpenAI(**client_options, use_responses_api=responses)
    collector = StubCollector("unused")

    with active_collector(collector):
        with pytest.raises(RuntimeError, match="token streaming"):
            list(model.stream("input"))
        with pytest.raises(RuntimeError, match="token streaming"):
            await anext(model.astream("input"))

    assert not interactive
    assert not collector.requests


@pytest.mark.parametrize(
    ("options", "kwargs", "message"),
    [
        ({"streaming": True}, {}, "token streaming"),
        ({}, {"stream": True}, "token streaming"),
        ({"use_responses_api": True}, {}, "only supports Chat Completions"),
    ],
)
async def test_unsupported_invocation_is_rejected(
    chat_client, options, kwargs, message
):
    client_options, interactive = chat_client
    model = ChatOpenAI(**client_options, **options)
    collector = StubCollector("unused")

    with active_collector(collector), pytest.raises(RuntimeError, match=message):
        await model.ainvoke("input", **kwargs)

    assert not interactive
    assert not collector.requests
