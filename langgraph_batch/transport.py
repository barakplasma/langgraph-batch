"""Submit and collect one OpenAI-compatible chat completions batch."""

import asyncio
import json
import logging
from typing import Any

from openai import APIStatusError, AsyncOpenAI, OpenAIError

from .errors import (
    BatchCancelledError,
    BatchError,
    BatchExpiredError,
    BatchFailedError,
    BatchLineError,
)
from .settings import BatchSettings

_CHAT_ENDPOINT = "/v1/chat/completions"
_TERMINAL = {"completed", "failed", "expired", "cancelled"}
_LOGGER = logging.getLogger(__name__)


async def run_batch(
    settings: BatchSettings, job_id: str, lines: dict[str, dict]
) -> dict[str, dict | Exception]:
    if not lines:
        return {}

    if len(lines) > settings.max_lines_per_file:
        raise BatchError("The batch exceeds max_lines_per_file")

    async def read_token() -> str:
        token = await asyncio.to_thread(settings.token_file.read_text, encoding="utf-8")
        if not token.strip():
            raise BatchError("The batch gateway token file is empty")
        return token.strip()

    key = (
        settings.api_key.get_secret_value()
        if settings.api_key is not None
        else read_token
    )
    payload = "".join(
        json.dumps(
            {
                "custom_id": custom_id,
                "method": "POST",
                "url": _CHAT_ENDPOINT,
                "body": body,
            },
            separators=(",", ":"),
        )
        + "\n"
        for custom_id, body in lines.items()
    ).encode("utf-8")

    if len(payload) > settings.max_bytes_per_file:
        raise BatchError("The batch exceeds max_bytes_per_file")

    async with AsyncOpenAI(
        base_url=settings.base_url, api_key=key, max_retries=0
    ) as client:
        file_ids: list[str] = []
        can_delete = True
        try:
            async with asyncio.timeout(settings.completion_seconds):
                source = await client.files.create(
                    file=("batch.jsonl", payload, "application/jsonl"), purpose="batch"
                )
                file_ids.append(source.id)
                can_delete = False
                try:
                    batch = await client.batches.create(
                        input_file_id=source.id,
                        endpoint=_CHAT_ENDPOINT,
                        completion_window=settings.completion_window,
                        metadata={**settings.metadata, "job": job_id},
                    )
                except APIStatusError as exc:
                    # On a client error the gateway explicitly rejected creation.
                    can_delete = 400 <= exc.status_code < 500
                    raise

                interval = settings.poll_seconds
                while batch.status not in _TERMINAL:
                    await asyncio.sleep(interval)
                    batch = await client.batches.retrieve(batch.id)
                    interval = min(2 * interval, 300)

                can_delete = True
                for file_id in (batch.output_file_id, batch.error_file_id):
                    if file_id and file_id not in file_ids:
                        file_ids.append(file_id)

                if batch.status == "failed":
                    raise BatchFailedError(batch.id, batch.errors)
                if batch.status == "cancelled":
                    raise BatchCancelledError(f"Batch {batch.id} was cancelled")

                results: dict[str, dict | Exception] = {}
                for file_id in dict.fromkeys(
                    (batch.output_file_id, batch.error_file_id)
                ):
                    if file_id:
                        content = await client.files.content(file_id)
                        _collect_rows(content.text, lines, results)

                for custom_id in lines.keys() - results.keys():
                    if batch.status == "expired":
                        results[custom_id] = BatchExpiredError(
                            f"Batch {batch.id} expired"
                        )
                    else:
                        results[custom_id] = BatchError(
                            f"Batch {batch.id} returned no result for {custom_id}"
                        )
                return results
        except TimeoutError as exc:
            raise BatchExpiredError(
                f"Batch job {job_id} exceeded its completion window"
            ) from exc
        finally:
            if settings.delete_files and can_delete and file_ids:
                await asyncio.gather(
                    *(_delete_file(client, file_id) for file_id in file_ids)
                )


async def _delete_file(client: AsyncOpenAI, file_id: str) -> None:
    try:
        async with asyncio.timeout(10):
            await client.files.delete(file_id)
    except (OpenAIError, OSError, UnicodeError, BatchError, TimeoutError):
        _LOGGER.warning("Could not delete batch file %s", file_id)


def _collect_rows(
    content: str, lines: dict[str, dict], results: dict[str, dict | Exception]
) -> None:
    for raw_row in content.splitlines():
        if not raw_row.strip():
            continue
        try:
            row: Any = json.loads(raw_row)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        custom_id = row.get("custom_id")
        if (
            not isinstance(custom_id, str)
            or custom_id not in lines
            or custom_id in results
        ):
            continue
        response = row.get("response")
        if not isinstance(response, dict):
            response = {}
        status = response.get("status_code")
        body = response.get("body")
        error = row.get("error")
        if isinstance(status, int) and 200 <= status < 300 and isinstance(body, dict):
            results[custom_id] = body
        elif isinstance(status, int) and not 200 <= status < 300:
            results[custom_id] = BatchLineError(status, body, custom_id)
        elif error is not None:
            results[custom_id] = BatchLineError(500, error, custom_id)
        else:
            results[custom_id] = BatchError(
                f"Batch request {custom_id} returned an invalid result"
            )
