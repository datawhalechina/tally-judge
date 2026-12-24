import asyncio
import hashlib
import logging
import sys
from collections.abc import Awaitable, Callable
from typing import Any, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from tallyjudge.sdk.errors import ClientLoopError, ModelError
from tallyjudge.sdk.gate import record_request
from tallyjudge.sdk.usage import RequestKind, RequestRecord, Usage

logger = logging.getLogger(__name__)


class ClientConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, frozen=True
    )
    model: str = Field(min_length=1)
    endpoint_id: str | None = None
    request_timeout: float = Field(default=60.0, gt=0)
    transport_retries: int = Field(default=0, ge=0)
    retry_backoff: float = Field(default=0.5, gt=0)

    def with_endpoint(self, client: Any) -> Self:
        """Identify the scoring deployment without exposing the client's URL."""
        if self.endpoint_id is not None:
            return self
        url = getattr(client, "base_url", None)
        if url:
            digest = hashlib.sha256(str(url).encode()).hexdigest()
            endpoint_id = f"url-sha256:{digest}"
        else:
            endpoint_id = f"instance:{uuid4()}"
        return self.model_copy(update={"endpoint_id": endpoint_id})


def _is_retryable_transport_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in (408, 409, 429) or status >= 500
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    return type(exc).__name__ in ("APITimeoutError", "APIConnectionError")


class ClientTransport:
    def __init__(self, client: Any, config: ClientConfig, kind: RequestKind):
        sync_client = getattr(sys.modules.get("openai"), "OpenAI", ())
        if isinstance(client, sync_client):
            raise TypeError("Pass AsyncOpenAI for asynchronous model requests")
        view = client.with_options(max_retries=0, timeout=config.request_timeout)
        self.kind: RequestKind = kind
        self._transport_retries = config.transport_retries
        self._retry_backoff = config.retry_backoff
        resource = view.chat.completions if kind == "generation" else view.embeddings
        self._create: Callable[..., Awaitable[Any]] = resource.create
        if not callable(self._create):
            raise TypeError("The client resource must provide an async create method")
        self._loop: asyncio.AbstractEventLoop | None = None

    async def send(self, records: list[RequestRecord], **kwargs: Any) -> Any:
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif self._loop is not loop:
            raise ClientLoopError(
                "This model's client is bound to another event loop. "
                "Use the same event loop for all requests made with this model and client."
            )

        attempt = 0
        while True:
            with record_request(self.kind, records) as record:
                try:
                    response = await self._create(**kwargs)
                except Exception as exc:
                    if (
                        attempt >= self._transport_retries
                        or not _is_retryable_transport_error(exc)
                    ):
                        raise ModelError("Model request failed") from exc
                    delay = self._retry_backoff * (2**attempt)
                    attempt += 1
                else:
                    record.usage = observed_usage(response)
                    return response
            await asyncio.sleep(delay)


def observed_usage(response: Any) -> Usage | None:
    raw = getattr(response, "usage", None)
    if raw is None:
        return None

    def count(name: str) -> int | None:
        value = getattr(raw, name, None)
        if value is None or type(value) is int and value >= 0:
            return value
        logger.warning("Invalid token count for %s", name)
        return None

    return Usage(count("prompt_tokens"), count("completion_tokens"))
