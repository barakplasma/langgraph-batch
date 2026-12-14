# langgraph-batch

[![CI](https://github.com/barakplasma/langgraph-batch/actions/workflows/ci.yml/badge.svg)](https://github.com/barakplasma/langgraph-batch/actions/workflows/ci.yml)

An M0 Python spike for running async LangGraph nodes through an OpenAI-compatible
Batch API. Keep the compiled graph and replace its `abatch` call.

```python
from langgraph_batch import BatchAPI, BatchSettings

results = await BatchAPI(graph, BatchSettings.from_env()).abatch(
    inputs, config, return_exceptions=True
)
```

Results follow input order. With `return_exceptions=True`, failed inputs contain
exceptions. By default the first failure raises and pending local runs are
cancelled. The wrapper forwards graph kwargs and preserves caller-supplied thread IDs.

## Run locally

Use Python 3.11+ and the [MockAgents v0.5.0 binary](https://github.com/mockagents/mockagents/releases/tag/v0.5.0)
for your platform. Put `mockagents` on PATH or set `MOCKAGENTS_BIN` to its full path.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
```

The integration tests start and stop MockAgents on a temporary port. They skip
if the binary is missing. CI installs checksum-verified MockAgents binaries. Linux tests run on pushes and
pull requests to `main`. Windows tests run only when a GitHub release is published.
The same one-node graph processes 1,000 distinct inputs via ordinary chat calls
and then a single batch. The echo fixture makes swapped or missing answers
visible. The test checks that the batch client calls only Files and Batches.

To run the example by hand, start the server in a separate terminal using the
fixture from this checkout. MockAgents stores local data in its working directory.

```sh
agents="$PWD/tests/agents"
cd "$(mktemp -d)"
mockagents start --agents-dir "$agents" --port 8765
```

Then run this from the checkout with the virtual environment active.

```sh
BATCH_BASE_URL=http://127.0.0.1:8765/v1 BATCH_API_KEY=test \
  BATCH_MODEL=gpt-4o-mini BATCH_POLL_INTERVAL=1s python -m examples.classify
```

The mock echoes the two inputs. A real chat model sees the sentiment classification
instruction. To run the optional **billable** Doubleword smoke test, set
`DOUBLEWORD_API_KEY` and `DOUBLEWORD_MODEL` in your environment and run
`RUN_DOUBLEWORD=1 python -m pytest tests/test_doubleword.py`.

## Configuration

| Environment variable | Default or purpose |
| --- | --- |
| `BATCH_BASE_URL` | Required API root including `/v1` |
| `BATCH_API_KEY` | Optional static key, takes precedence over the token file |
| `BATCH_TOKEN_FILE` | `/var/run/secrets/kubernetes.io/serviceaccount/token`, reread for each request |
| `BATCH_COMPLETION_WINDOW` | `24h` per submission, also sets the local deadline |
| `BATCH_POLL_INTERVAL` | `30s`, doubles up to five minutes |
| `BATCH_FLUSH_INTERVAL` | `30s` safety timeout for slow runs |
| `BATCH_MAX_LINES` / `BATCH_MAX_BYTES` | Reject rounds exceeding 50,000 lines or 200,000,000 bytes by default |
| `BATCH_DELETE_FILES` | `true`, best-effort gateway file cleanup after terminal status |

The request model comes from `ChatOpenAI`. Only the example reads `BATCH_MODEL`.
Use synthetic data for tests. Avoid sensitive identifiers in `job_id` and metadata.

## How the spike works

Importing the package installs context-aware LangChain OpenAI hooks. Inside
`BatchAPI.abatch`, each async chat call waits on a future. Once all active runs
are waiting or the safety timeout expires, the collector uploads one in-memory
JSONL file, creates a batch, polls it and maps output and error lines back by
`custom_id`. Limiting `max_concurrency` reduces the number of runs in each round.
Ordinary invocations outside the batch context keep their original behavior.

M0 targets non-streaming `ChatOpenAI.ainvoke` with Chat Completions. Synchronous
calls, streaming and Responses API requests on this model raise inside a batch.
Raw SDK calls, other model providers and embeddings bypass interception.
There is no interactive fallback, persistent recovery, automatic file splitting
or retry policy. Local cancellation does not cancel a submitted remote batch.
