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

Use Python 3.11 and Node.js 24 for the test suite. Node runs
[AIMock](https://github.com/CopilotKit/aimock) locally and is only needed for testing.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
npm ci --prefix tests --ignore-scripts --no-audit --no-fund
python -m pytest -q
```

Pytest starts AIMock on a temporary loopback port. No hosted provider or API key
is required. Linux tests run on pushes and pull requests to `main`. Windows tests
run only when a GitHub release is published.

The same graph processes 1,000 inputs via ordinary chat calls and then a single
batch. The test checks parity and verifies that the batch client calls only Files
and Batches. AIMock returns fixed completion text, so a separate test uses distinct
model names echoed in response metadata to verify per-input routing.

To try the example, run `node tests/aimock.mjs 8765` in a separate terminal.
Then run this from the checkout with the virtual environment active.

```sh
BATCH_BASE_URL=http://127.0.0.1:8765/v1 BATCH_API_KEY=test \
  BATCH_MODEL=gpt-4o-mini BATCH_POLL_INTERVAL=1s python -m examples.classify
```

Both labels will read `Mock batch completion`. A real model receives the sentiment
classification instruction.

## Optional live Doubleword smoke test

Run [Doubleword OIDC](https://github.com/barakplasma/langgraph-batch/actions/workflows/doubleword.yml)
manually on `main`. By default it checks access to `Qwen/Qwen4-35B-A3B-FP8`
via `/v1/models`. Selecting `run_batch` submits two synthetic sentiment prompts in
one potentially billable batch. The job refreshes short-lived tokens and stops
after 60 minutes. A remote batch may continue beyond that limit.

The [Doubleword trust policy](https://app.doubleword.ai/auth?tab=oidc) must allow
issuer `https://token.actions.githubusercontent.com`, audience `https://api.doubleword.ai/v1`,
subject `repo:barakplasma@62937/langgraph-batch@1496735421:ref:refs/heads/main` and scopes
`models:read batches files`. No static GitHub secret is needed.

### Local live test

The default test suite skips it. No Node.js installation is needed for this test.

1. Store a [Doubleword API key](https://app.doubleword.ai/api-keys) in your
   environment as `DOUBLEWORD_API_KEY`. Keep it out of source control.
2. Ensure your account has credits and batch access to `Qwen/Qwen4-35B-A3B-FP8`.
   Set `DOUBLEWORD_MODEL` to override the default.
3. Run `RUN_DOUBLEWORD=1 python -m pytest -q tests/test_doubleword.py`.

The test uses the [Doubleword Batch API](https://docs.doubleword.ai/inference-api/batch-inference)
with a 24-hour completion window. It waits for both responses and checks input
order and nonempty labels. Stopping pytest does not cancel a submitted job.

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
