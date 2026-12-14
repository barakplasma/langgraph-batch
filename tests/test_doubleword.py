"""Explicitly opt in to a small, potentially billable hosted batch."""

import os

import pytest
from langchain_openai import ChatOpenAI

from examples.classify import build_graph
from langgraph_batch import BatchAPI, BatchSettings


@pytest.mark.skipif(
    os.getenv("RUN_DOUBLEWORD") != "1",
    reason="Set RUN_DOUBLEWORD=1 to opt in to the live Doubleword test",
)
async def test_doubleword_smoke():
    if not os.getenv("DOUBLEWORD_MODEL", "").strip():
        pytest.fail("Set DOUBLEWORD_MODEL before running the live Doubleword test")
    token_file = os.getenv("DOUBLEWORD_TOKEN_FILE")
    if not token_file and not os.getenv("DOUBLEWORD_API_KEY"):
        pytest.fail("Set DOUBLEWORD_API_KEY or DOUBLEWORD_TOKEN_FILE")

    settings = BatchSettings(
        base_url="https://api.doubleword.ai/v1",
        **(
            {"token_file": token_file}
            if token_file
            else {"api_key": os.environ["DOUBLEWORD_API_KEY"]}
        ),
    )
    model = ChatOpenAI(
        model=os.environ["DOUBLEWORD_MODEL"],
        api_key="unused-for-batching",
        base_url=settings.base_url,
        use_responses_api=False,
    )
    inputs = [{"text": "I love this!"}, {"text": "I hate this."}]
    results = await BatchAPI(build_graph(model), settings).abatch(inputs)
    assert [item["text"] for item in results] == [item["text"] for item in inputs]
    assert all(item["label"].strip() for item in results)
