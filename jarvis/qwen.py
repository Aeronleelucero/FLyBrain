"""Client for a Qwen model served behind an OpenAI-compatible HTTP API.

Works with vLLM, LM Studio, llama.cpp server and Ollama's /v1 endpoint.
"""

from __future__ import annotations

import re

import httpx

_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class QwenError(RuntimeError):
    """Raised when the Qwen server cannot be reached or returns an error."""


class QwenClient:
    def __init__(
        self,
        base_url: str,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=timeout,
            transport=transport,
        )
        self._model = model

    def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as error:
            raise QwenError(
                f"Cannot reach Qwen at {self.base_url}: {error}"
            ) from error
        if response.status_code >= 400:
            raise QwenError(
                f"Qwen server returned HTTP {response.status_code}: "
                f"{response.text[:500]}"
            )
        try:
            return response.json()
        except ValueError as error:
            raise QwenError("Qwen server returned a non-JSON response.") from error

    def list_models(self) -> list[str]:
        data = self._request("GET", "/models")
        return [entry["id"] for entry in data.get("data", []) if "id" in entry]

    @property
    def model(self) -> str:
        if self._model is None:
            models = self.list_models()
            if not models:
                raise QwenError(
                    "Qwen server lists no models; set QWEN_MODEL explicitly."
                )
            self._model = models[0]
        return self._model

    def chat(self, messages: list[dict], max_tokens: int = 4096) -> str:
        """Send a chat completion request and return the reply text.

        Qwen reasoning models wrap their reasoning in <think> tags; that
        part is removed so only the answer is returned.
        """

        data = self._request(
            "POST",
            "/chat/completions",
            json={
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
            },
        )
        try:
            content = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as error:
            raise QwenError(f"Unexpected Qwen response shape: {data!r:.500}") from error
        return _THINK_BLOCK.sub("", content).strip()

    def health(self) -> dict:
        try:
            return {"ok": True, "base_url": self.base_url, "models": self.list_models()}
        except QwenError as error:
            return {"ok": False, "base_url": self.base_url, "error": str(error)}
