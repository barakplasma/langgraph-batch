import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from openai import APIStatusError

from langgraph_batch import transport
from langgraph_batch.errors import BatchError, BatchExpiredError, BatchLineError
from langgraph_batch.settings import BatchSettings


@pytest.fixture
def mock_client(monkeypatch):
    client = AsyncMock()
    client.__aenter__.return_value = client
    constructor = MagicMock(return_value=client)
    monkeypatch.setattr(transport, "AsyncOpenAI", constructor)
    client.files.create.return_value = SimpleNamespace(id="input")
    return client, constructor


async def test_transport_downloads_output_and_errors(mock_client, tmp_path):
    client, constructor = mock_client
    token_file = tmp_path / "token"
    token_file.write_text("first\n")
    settings = BatchSettings(
        base_url="https://gateway.example/v1",
        token_file=token_file,
        metadata={"purpose": "test", "job": "overridden"},
        poll_interval="1ms",
        completion_window="1s",
    )
    lines = {custom_id: {"model": "fake"} for custom_id in ("ok", "bad", "missing")}

    async def upload(**kwargs):
        assert await constructor.call_args.kwargs["api_key"]() == "first"
        token_file.write_text("second")
        return SimpleNamespace(id="input")

    async def retrieve(batch_id):
        assert batch_id == "batch"
        assert await constructor.call_args.kwargs["api_key"]() == "second"
        return SimpleNamespace(
            id=batch_id,
            status="completed",
            output_file_id="output",
            error_file_id="error",
        )

    client.files.create.side_effect = upload
    client.batches.create.return_value = SimpleNamespace(
        id="batch", status="validating"
    )
    client.batches.retrieve.side_effect = retrieve
    client.files.content.side_effect = [
        SimpleNamespace(
            text=json.dumps(
                {
                    "custom_id": "ok",
                    "response": {"status_code": 200, "body": {"result": 42}},
                }
            )
        ),
        SimpleNamespace(
            text=json.dumps(
                {
                    "custom_id": "bad",
                    "response": {"status_code": 429, "body": {"error": "busy"}},
                }
            )
        ),
    ]

    results = await transport.run_batch(settings, "job-1", lines)

    assert results["ok"] == {"result": 42}
    assert isinstance(results["bad"], BatchLineError)
    assert isinstance(results["bad"], APIStatusError)
    assert results["bad"].status_code == 429
    assert isinstance(results["missing"], BatchError)
    args = client.files.create.call_args.kwargs
    assert args["purpose"] == "batch"
    rows = [json.loads(row) for row in args["file"][1].splitlines()]
    assert rows == [
        {
            "custom_id": custom_id,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": body,
        }
        for custom_id, body in lines.items()
    ]
    client.batches.create.assert_awaited_once_with(
        input_file_id="input",
        endpoint="/v1/chat/completions",
        completion_window="1s",
        metadata={"purpose": "test", "job": "job-1"},
    )
    assert {call.args[0] for call in client.files.delete.await_args_list} == {
        "input",
        "output",
        "error",
    }


async def test_transport_deadline_applies_while_polling(mock_client):
    client, constructor = mock_client
    client.batches.create.return_value = SimpleNamespace(
        id="batch", status="validating"
    )
    settings = BatchSettings(
        base_url="https://gateway.example/v1", api_key="test", completion_window="1ms"
    )

    with pytest.raises(BatchExpiredError, match="exceeded its completion window"):
        await transport.run_batch(settings, "job-2", {"line": {"model": "fake"}})

    assert constructor.call_args.kwargs["api_key"] == "test"
    client.batches.retrieve.assert_not_awaited()
    client.files.delete.assert_not_awaited()


@pytest.mark.parametrize(
    "limits", [{"max_lines_per_file": 1}, {"max_bytes_per_file": 1}]
)
async def test_transport_rejects_an_oversize_round(mock_client, limits):
    client, _ = mock_client
    settings = BatchSettings(base_url="https://gateway.example/v1", **limits)
    lines = {"first": {"model": "fake"}, "second": {"model": "fake"}}

    with pytest.raises(BatchError, match="The batch exceeds"):
        await transport.run_batch(settings, "job-3", lines)

    client.files.create.assert_not_awaited()
