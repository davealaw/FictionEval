"""Cloud backend implementation using OpenAI/OpenRouter-compatible API."""
from __future__ import annotations

import logging
import os
import re
import time
from typing import Any, Dict, List, Optional

from .base import BackendConnectionError, BackendError, ModelBackend, ModelResponse

try:
    import openai

    OPENAI_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on optional install
    OPENAI_AVAILABLE = False

logger = logging.getLogger(__name__)


def expand_env_vars(value: str) -> str:
    """Expand ${VAR_NAME} references in a string."""
    if not value:
        return value
    pattern = r"\$\{([^}]+)\}"

    def replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        env_value = os.environ.get(var_name)
        if env_value is None:
            logger.warning("Environment variable %s not set", var_name)
            return match.group(0)
        return env_value

    return re.sub(pattern, replace, value)


class CloudBackend(ModelBackend):
    """OpenAI/OpenRouter-compatible cloud backend."""

    KNOWN_PROVIDERS = {
        "openai": "https://api.openai.com/v1",
        "openrouter": "https://openrouter.ai/api/v1",
    }

    def __init__(
        self,
        api_url: str,
        api_key: str,
        timeout: int = 120,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ) -> None:
        if not OPENAI_AVAILABLE:
            raise BackendError("openai library not installed. Run: pip install openai>=1.0.0")

        if api_url.lower() in self.KNOWN_PROVIDERS:
            api_url = self.KNOWN_PROVIDERS[api_url.lower()]

        api_key = expand_env_vars(api_key)
        if not api_key or api_key.startswith("${"):
            raise BackendError("API key not configured or environment variable not set")

        self.api_url = api_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.request_count = 0

        self.client = openai.OpenAI(
            base_url=api_url,
            api_key=api_key,
            timeout=timeout,
        )

        logger.info("☁️  Cloud backend initialized: %s", api_url)

    def query(
        self,
        prompt: str,
        model_key: str,
        system_prompt: str = "You are a helpful assistant.",
        config: Optional[Dict[str, Any]] = None,
    ) -> ModelResponse:
        config = config or {}
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        request_params: Dict[str, Any] = {
            "model": model_key,
            "messages": messages,
        }
        if "temperature" in config:
            request_params["temperature"] = config["temperature"]
        if "max_tokens" in config:
            request_params["max_tokens"] = config["max_tokens"]
        if "top_p" in config:
            request_params["top_p"] = config["top_p"]

        ignored_params: List[str] = []
        if config.get("top_k", 0):
            ignored_params.append("top_k")
        if config.get("repeat_penalty", 1.0) != 1.0:
            ignored_params.append("repeat_penalty")

        if "frequency_penalty" in config:
            request_params["frequency_penalty"] = config["frequency_penalty"]
        if "presence_penalty" in config:
            request_params["presence_penalty"] = config["presence_penalty"]

        last_error = None
        for attempt in range(self.max_retries):
            try:
                start_time = time.time()
                response = self.client.chat.completions.create(**request_params)
                elapsed_time = time.time() - start_time

                self.request_count += 1
                if response.usage:
                    self.total_prompt_tokens += response.usage.prompt_tokens
                    self.total_completion_tokens += response.usage.completion_tokens

                completion_tokens = response.usage.completion_tokens if response.usage else 0
                tokens_per_second = completion_tokens / elapsed_time if elapsed_time > 0 else 0

                finish_reason = response.choices[0].finish_reason
                stop_reason_map = {
                    "stop": "stop",
                    "length": "length",
                    "max_tokens": "max_tokens",
                    "content_filter": "content_filter",
                    "tool_calls": "tool_calls",
                    "function_call": "function_call",
                }
                stop_reason = stop_reason_map.get(finish_reason, finish_reason)

                stats = {
                    "tokens_per_second": tokens_per_second,
                    "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                    "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                    "total_tokens": response.usage.total_tokens if response.usage else 0,
                    "stop_reason": stop_reason,
                    "structured": False,
                    "backend": "cloud",
                    "model_used": response.model,
                    "api_url": self.api_url,
                    "response_time": elapsed_time,
                    "ignored_params": ignored_params,
                }

                content = response.choices[0].message.content or ""
                return ModelResponse(content=content.strip(), stats=stats)

            except openai.RateLimitError as exc:
                last_error = exc
                wait_time = self.retry_delay * (2**attempt)
                logger.warning(
                    "Rate limited, waiting %ss before retry %s/%s",
                    wait_time,
                    attempt + 1,
                    self.max_retries,
                )
                time.sleep(wait_time)

            except openai.APIConnectionError as exc:
                raise BackendConnectionError(f"Failed to connect to {self.api_url}: {exc}") from exc

            except openai.AuthenticationError as exc:
                raise BackendError(f"Authentication failed: {exc}") from exc

            except Exception as exc:
                logger.error("Cloud API error: %s", exc)
                raise BackendError(f"Cloud API error: {exc}") from exc

        raise BackendError(f"Max retries exceeded. Last error: {last_error}")

    def is_available(self) -> bool:
        try:
            self.client.models.list()
            return True
        except Exception as exc:
            logger.debug("Cloud API not available: %s", exc)
            return False

    def list_models(self) -> List[str]:
        try:
            models = self.client.models.list()
            return [m.id for m in models.data]
        except Exception as exc:
            logger.debug("Model listing not supported: %s", exc)
            return []

    def get_backend_type(self) -> str:
        return "cloud"

    def get_usage_stats(self) -> Dict[str, Any]:
        return {
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
            "request_count": self.request_count,
            "api_url": self.api_url,
        }
