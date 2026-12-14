"""Exceptions raised by the batch gateway adapter."""

from typing import Any

import httpx
from openai import APIStatusError


class BatchError(Exception):
    """The batch gateway could not deliver a result."""


class BatchLineError(APIStatusError, BatchError):
    """The gateway returned an error for a particular request."""

    def __init__(self, status_code: int, body: Any, custom_id: str) -> None:
        self.custom_id = custom_id
        response = httpx.Response(
            status_code, request=httpx.Request("POST", "/v1/chat/completions")
        )
        super().__init__(
            f"Batch request {custom_id} failed with status {status_code}",
            response=response,
            body=body,
        )


class BatchFailedError(BatchError):
    def __init__(self, batch_id: str, errors: Any) -> None:
        self.batch_id = batch_id
        self.errors = errors
        super().__init__(f"Batch {batch_id} failed")


class BatchExpiredError(BatchError):
    """The batch expired or exceeded its completion window."""


class BatchCancelledError(BatchError):
    """The gateway cancelled the batch."""
