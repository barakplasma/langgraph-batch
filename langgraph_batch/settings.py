"""Configuration for the in-memory batch adapter."""

import math
import os
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, field_validator


def _seconds(value: str) -> float:
    # Accept both simple durations and compound Go durations such as 1h30m.
    units = {
        "h": 3600,
        "m": 60,
        "s": 1,
        "ms": 1e-3,
        "us": 1e-6,
        "µs": 1e-6,
        "μs": 1e-6,
        "ns": 1e-9,
    }
    parts = list(re.finditer(r"(\d+(?:\.\d*)?|\.\d+)(ms|us|µs|μs|ns|h|m|s)", value))
    if "".join(part.group() for part in parts) != value:
        raise ValueError("Use a positive duration such as '30s', '5m', or '24h'")
    seconds = sum(float(part[1]) * units[part[2]] for part in parts)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Duration must be positive and finite")
    return seconds


class BatchSettings(BaseModel):
    base_url: str
    token_file: Path = Path("/var/run/secrets/kubernetes.io/serviceaccount/token")
    api_key: SecretStr | None = None
    completion_window: str = "24h"
    max_lines_per_file: int = Field(default=50_000, gt=0)
    max_bytes_per_file: int = Field(default=200_000_000, gt=0)
    flush: Literal["barrier"] = "barrier"
    flush_interval: str = "30s"
    poll_interval: str = "30s"
    delete_files: bool = True
    metadata: dict[str, str] = Field(default_factory=dict)

    @field_validator("completion_window", "flush_interval", "poll_interval")
    @classmethod
    def _valid_duration(cls, value: str) -> str:
        _seconds(value)
        return value

    @property
    def completion_seconds(self) -> float:
        return _seconds(self.completion_window)

    @property
    def flush_seconds(self) -> float:
        return _seconds(self.flush_interval)

    @property
    def poll_seconds(self) -> float:
        return _seconds(self.poll_interval)

    @classmethod
    def from_env(cls) -> "BatchSettings":
        names = {
            "base_url": "BATCH_BASE_URL",
            "token_file": "BATCH_TOKEN_FILE",
            "api_key": "BATCH_API_KEY",
            "completion_window": "BATCH_COMPLETION_WINDOW",
            "max_lines_per_file": "BATCH_MAX_LINES",
            "max_bytes_per_file": "BATCH_MAX_BYTES",
            "flush": "BATCH_FLUSH",
            "flush_interval": "BATCH_FLUSH_INTERVAL",
            "poll_interval": "BATCH_POLL_INTERVAL",
            "delete_files": "BATCH_DELETE_FILES",
        }
        return cls.model_validate(
            {
                field: os.environ[name]
                for field, name in names.items()
                if name in os.environ
            }
        )
