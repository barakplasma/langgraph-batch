"""One graph, usable with both graph.abatch and BatchAPI.abatch."""

import asyncio
import os
from typing import NotRequired, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from langgraph_batch import BatchAPI, BatchSettings


class Record(TypedDict):
    text: str
    label: NotRequired[str]


def build_graph(model: ChatOpenAI):
    async def classify(state: Record):
        response = await model.ainvoke(
            [
                (
                    "system",
                    "Classify sentiment. Reply only positive, neutral, or negative.",
                ),
                ("human", state["text"]),
            ]
        )
        return {"label": response.content}

    graph = StateGraph(Record)
    graph.add_node("classify", classify)
    graph.add_edge(START, "classify")
    graph.add_edge("classify", END)
    return graph.compile()


async def main():
    settings = BatchSettings.from_env()
    model = ChatOpenAI(
        model=os.environ["BATCH_MODEL"],
        base_url=settings.base_url,
        api_key="unused-for-batching",
        use_responses_api=False,
    )
    records = [{"text": "I love it!"}, {"text": "Very disappointing."}]
    results = await BatchAPI(build_graph(model), settings).abatch(records)
    for result in results:
        print(result["label"])


if __name__ == "__main__":
    asyncio.run(main())
