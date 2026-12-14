"""The private LangChain OpenAI integration used by the M0 spike."""

from collections.abc import Awaitable, Callable
from functools import wraps
from threading import Lock

from langchain_openai.chat_models.base import BaseChatOpenAI

CHAT_COMPLETIONS = "/v1/chat/completions"
_STREAMING_ERROR = "langgraph-batch does not support token streaming"
_INSTALL_LOCK = Lock()


def build_request(model, messages, stop, kwargs):
    """Use LangChain's request conversion within the supported Batch subset."""
    if model.streaming or kwargs.get("stream"):
        raise RuntimeError(_STREAMING_ERROR)
    payload = model._get_request_payload(messages, stop=stop, **kwargs)
    if payload.pop("stream", False):
        raise RuntimeError(_STREAMING_ERROR)
    payload.pop("stream_options", None)
    if model._use_responses_api(payload):
        raise RuntimeError("langgraph-batch only supports Chat Completions")
    if model.include_response_headers or any(
        key in payload
        for key in ("extra_headers", "extra_query", "extra_body", "timeout")
    ):
        raise RuntimeError("langgraph-batch does not support per-call HTTP options")
    if isinstance(payload.get("response_format"), type):
        raise TypeError("langgraph-batch requires a JSON-serializable response_format")
    return CHAT_COMPLETIONS, payload


def parse_response(model, endpoint, body):
    """Convert a raw Chat Completions response to LangChain's ChatResult."""
    if endpoint != CHAT_COMPLETIONS:
        raise RuntimeError("langgraph-batch only supports Chat Completions")
    return model._create_chat_result(body)


def install_hooks(
    is_active: Callable[[], bool],
    submit: Callable[[dict], Awaitable[dict]],
) -> None:
    """Install context-aware guards once on the LangChain model class."""
    with _INSTALL_LOCK:
        original_agenerate = BaseChatOpenAI._agenerate
        if getattr(original_agenerate, "_langgraph_batch_installed", False):
            return
        original_generate = BaseChatOpenAI._generate

        @wraps(original_agenerate)
        async def agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            if not is_active():
                return await original_agenerate(
                    self, messages, stop=stop, run_manager=run_manager, **kwargs
                )
            endpoint, body = build_request(self, messages, stop, kwargs)
            return parse_response(self, endpoint, await submit(body))

        @wraps(original_generate)
        def generate(self, messages, stop=None, run_manager=None, **kwargs):
            if is_active():
                raise RuntimeError("langgraph-batch needs async nodes")
            return original_generate(
                self, messages, stop=stop, run_manager=run_manager, **kwargs
            )

        def guard_stream(original):
            @wraps(original)
            def stream(self, *args, **kwargs):
                if is_active():
                    raise RuntimeError(_STREAMING_ERROR)
                yield from original(self, *args, **kwargs)

            return stream

        def guard_astream(original):
            @wraps(original)
            async def astream(self, *args, **kwargs):
                if is_active():
                    raise RuntimeError(_STREAMING_ERROR)
                async for chunk in original(self, *args, **kwargs):
                    yield chunk

            return astream

        agenerate._langgraph_batch_installed = True
        BaseChatOpenAI._generate = generate
        # LangChain can stream directly before reaching either generation hook.
        BaseChatOpenAI._stream = guard_stream(BaseChatOpenAI._stream)
        BaseChatOpenAI._astream = guard_astream(BaseChatOpenAI._astream)
        BaseChatOpenAI._stream_responses = guard_stream(
            BaseChatOpenAI._stream_responses
        )
        BaseChatOpenAI._astream_responses = guard_astream(
            BaseChatOpenAI._astream_responses
        )
        BaseChatOpenAI._agenerate = agenerate
