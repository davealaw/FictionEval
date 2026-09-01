"""LM Studio backend implementation using lmstudio-python library."""
from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any, Dict, List, Optional

from .base import BackendError, ModelBackend, ModelResponse

try:
    import lmstudio

    LMSTUDIO_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on optional install
    LMSTUDIO_AVAILABLE = False

try:
    from ..model_handling import DEFAULT_CONFIG as _DEFAULT_CONFIG
except Exception:  # pragma: no cover - optional legacy import
    _DEFAULT_CONFIG = {
        "timeout": 180,
        "SYSTEM_PROMPT": "You are a helpful assistant.",
        "GENERATION_PARAMS": {
            "temperature": 0.75,
            "topPSampling": 1.0,
            "topKSampling": 0,
            "repeatPenalty": 1.0,
            "maxTokens": 2000,
        },
    }

DEFAULT_CONFIG = _DEFAULT_CONFIG

logger = logging.getLogger(__name__)


class LMStudioBackend(ModelBackend):
    """Backend implementation for LM Studio using IPC communication."""

    def __init__(self, timeout: int = 180) -> None:
        if not LMSTUDIO_AVAILABLE:
            raise BackendError("lmstudio library not installed")
        self.timeout = timeout

    @staticmethod
    def _normalize_stop_reason(stop_reason: Any) -> str:
        if stop_reason is None:
            return "unknown"

        normalized = str(stop_reason).strip()
        if not normalized:
            return "unknown"

        lowered = normalized.lower()
        if lowered in {"stop", "eos", "eosfound", "end_of_text", "finished", "success"}:
            return "eos"
        if lowered in {
            "length",
            "max_tokens",
            "maxtokens",
            "maxpredictedtokensreached",
            "truncated",
            "limit",
            "token_limit",
        }:
            return "max_tokens"
        if lowered in {"error", "failed", "exception"}:
            return "error"
        return lowered

    def query(
        self,
        prompt: str,
        model_key: str,
        system_prompt: str = "You are a helpful assistant.",
        config: Optional[Dict[str, Any]] = None,
    ) -> ModelResponse:
        config = config or {}
        defaults = DEFAULT_CONFIG.get("GENERATION_PARAMS", {})
        effective_system_prompt = system_prompt or DEFAULT_CONFIG.get(
            "SYSTEM_PROMPT", "You are a helpful assistant."
        )

        try:
            model = lmstudio.llm(model_key)
            chat = lmstudio.Chat(effective_system_prompt)
            chat.add_user_message(prompt)

            gen_params = {
                "temperature": config.get("temperature", defaults.get("temperature", 0.75)),
                "topPSampling": config.get("top_p", defaults.get("topPSampling", 1.0)),
                "topKSampling": config.get("top_k", defaults.get("topKSampling", 0)),
                "repeatPenalty": config.get("repeat_penalty", defaults.get("repeatPenalty", 1.0)),
                "maxTokens": config.get("max_tokens", defaults.get("maxTokens", 2000)),
            }

            response_format = config.get("response_format")
            response = model.respond(
                chat,
                config=gen_params,
                response_format=response_format,
            )

            # lmstudio-python 1.x exposes validated structured data through
            # ``parsed``. Serializing that value gives downstream code the JSON
            # it requested instead of any model analysis present in ``content``.
            parsed = getattr(response, "parsed", None)
            if response_format and getattr(response, "structured", False) and isinstance(parsed, Mapping):
                content = json.dumps(parsed, ensure_ascii=False)
            else:
                content = response.content

            stats = {
                "tokens_per_second": response.stats.tokens_per_second,
                "prompt_tokens": response.stats.prompt_tokens_count,
                "completion_tokens": response.stats.predicted_tokens_count,
                "total_tokens": response.stats.total_tokens_count,
                "stop_reason": self._normalize_stop_reason(response.stats.stop_reason),
                "structured": response.structured,
                "backend": "lmstudio",
            }
            return ModelResponse(content=content.strip(), stats=stats)

        except Exception as exc:
            logger.error("LM Studio query failed: %s", exc)
            raise BackendError(f"LM Studio query failed: {exc}") from exc

    def is_available(self) -> bool:
        try:
            lmstudio.list_loaded_models()
            return True
        except Exception as exc:
            logger.debug("LM Studio not available: %s", exc)
            return False

    def list_models(self) -> List[str]:
        try:
            models = lmstudio.list_downloaded_models("llm")
            return [m.model_key for m in models if hasattr(m, "model_key")]
        except Exception as exc:
            logger.error("Failed to list LM Studio models: %s", exc)
            return []

    def list_models_with_arch(self) -> Dict[str, str]:
        """Return mapping of model_key -> architecture."""
        try:
            models = lmstudio.list_downloaded_models("llm")
            return {
                m.model_key: getattr(m.info, "architecture", "").strip().lower()
                for m in models
                if hasattr(m, "model_key") and hasattr(m, "info")
            }
        except Exception as exc:
            logger.error("Failed to list LM Studio models with arch: %s", exc)
            return {}

    def list_loaded_models(self) -> List[str]:
        """Return list of currently loaded model keys."""
        try:
            loaded = lmstudio.list_loaded_models("llm")
            return [m.identifier for m in loaded if hasattr(m, "identifier")]
        except Exception as exc:
            logger.error("Failed to list loaded LM Studio models: %s", exc)
            return []

    def get_backend_type(self) -> str:
        return "lmstudio"

    def supports_model_loading(self) -> bool:
        return True

    def load_model(self, model_key: str) -> bool:
        try:
            logger.info("🔄 Loading model: %s...", model_key)
            lmstudio.llm(model_key)
            logger.info("✅ Loaded model: %s", model_key)
            return True
        except Exception as exc:
            logger.error("Failed to load model %s: %s", model_key, exc)
            return False

    def unload_model(self, model_key: Optional[str] = None) -> bool:
        try:
            model = lmstudio.llm()
            model.unload()
            logger.info("✅ Unloaded model: %s", model_key or "[active]")
            return True
        except Exception as exc:
            logger.error("Failed to unload model: %s", exc)
            return False
