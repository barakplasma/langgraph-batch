"""Explicitly opt in to a small, potentially billable hosted batch."""

import os

import pytest
from langchain_openai import ChatOpenAI

from examples.classify import build_graph
from langgraph_batch import BatchAPI, BatchSettings


@pytest.mark.skipif(
    os.getenv("RUN_DOUBLEWORD") != "1",
    reason="Set RUN_DOUBLEWORD=1, DOUBLEWORD_API_KEY and DOUBLEWORD_MODEL to opt in",
)
async def test_doubleword_smoke():
    for name in ("DOUBLEWORD_API_KEY", "DOUBLEWORD_MODEL"):
        if not os.getenv(name, "").strip():
            pytest.fail(f"Set {name} before running the live Doubleword test")

    settings = BatchSettings(
        base_url="https://api.doubleword.ai/v1",
        api_key=os.environ["DOUBLEWORD_API_KEY"],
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
