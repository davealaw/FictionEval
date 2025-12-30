"""Abstract base class for model backends."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


class BackendError(Exception):
    """Base exception for backend errors."""


class BackendConnectionError(BackendError):
    """Raised when backend connection fails."""


@dataclass
class ModelResponse:
    """Standardized response from any backend."""

    content: str
    stats: Dict[str, Any]

    def __post_init__(self) -> None:
        defaults = {
            "tokens_per_second": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "stop_reason": "unknown",
            "structured": False,
        }
        for key, default in defaults.items():
            self.stats.setdefault(key, default)


class ModelBackend(ABC):
    """Abstract base class for model backends."""

    @abstractmethod
    def query(
        self,
        prompt: str,
        model_key: str,
        system_prompt: str = "You are a helpful assistant.",
        config: Optional[Dict[str, Any]] = None,
    ) -> ModelResponse:
        """Send a prompt to the model and return response."""

    @abstractmethod
    def is_available(self) -> bool:
        """Check if the backend is available and ready."""

    @abstractmethod
    def list_models(self) -> List[str]:
        """List available models from this backend."""

    @abstractmethod
    def get_backend_type(self) -> str:
        """Return the backend type identifier (e.g., 'lmstudio', 'cloud')."""

    def supports_model_loading(self) -> bool:
        """Check if this backend supports explicit model loading/unloading."""
        return False

    def load_model(self, model_key: str) -> bool:
        """Load a model (if supported by backend)."""
        return True

    def unload_model(self, model_key: Optional[str] = None) -> bool:
        """Unload a model (if supported by backend)."""
        return True
