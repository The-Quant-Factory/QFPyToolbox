"""A model behind an OpenAI-compatible chat completions endpoint (``POST {url}/v1/chat/completions``).

Standard library only. The HTTPS proxy comes from the environment (``HTTPS_PROXY``), and the trusted
certificates from ``SSL_CERT_FILE`` when it is set. The key is sent as ``Authorization: Bearer``; never
print or store it.
"""

from __future__ import annotations

import json
import os
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

__all__ = ["ChatClient", "ChatReply", "OpenAIChatClient", "ToolCall"]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text, as the model wrote it


@dataclass
class ChatReply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0
    model: str = ""


class ChatClient(Protocol):
    """Anything that answers a list of chat messages, with tools or not."""

    model: str

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> ChatReply: ...


class OpenAIChatClient:
    """One model through an OpenAI-compatible gateway (OpenAI, LiteLLM, OpenRouter, vLLM, ...)."""

    def __init__(
        self,
        url: str,
        model: str,
        key: str = "",
        *,
        timeout: float = 120.0,
        max_tokens: int = 2000,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self._key = key
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.extra = dict(extra or {})  # e.g. {"reasoning_effort": "low"}

    def __repr__(self) -> str:
        return f"OpenAIChatClient({self.url!r}, {self.model!r})"  # never the key

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> ChatReply:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens}
        if tools:
            body["tools"] = tools
        body |= self.extra
        request = urllib.request.Request(
            f"{self.url}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"},
            method="POST",
        )
        context = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE") or None)
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout, context=context) as response:  # noqa: S310
                data = json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"{self.model}: HTTP {error.code}: {error.read()[:300]!r}") from None
        message = data["choices"][0]["message"]
        return ChatReply(
            text=(message.get("content") or "").strip(),
            tool_calls=[
                ToolCall(c["id"], c["function"]["name"], c["function"].get("arguments") or "{}")
                for c in message.get("tool_calls") or []
            ],
            usage=data.get("usage") or {},
            seconds=round(time.monotonic() - started, 3),
            model=data.get("model") or self.model,
        )
