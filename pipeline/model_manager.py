"""
Enhanced Model Manager for Story Pipeline Integration.

This module provides a high-level interface for managing model backends with
enhanced error handling, retry logic, and validation capabilities.
"""

from __future__ import annotations

import logging
import time
import traceback
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

from .backends import BackendError, CloudBackend, LMStudioBackend, ModelBackend

if TYPE_CHECKING:  # pragma: no cover - typing only
    from config.pipeline_config import PipelineConfig
    from config.pipeline_config import GenerationConfig, EvaluationConfig

logger = logging.getLogger(__name__)


class ModelStatus(Enum):
    """Enumeration of possible model states."""

    UNKNOWN = "unknown"
    AVAILABLE = "available"
    LOADED = "loaded"
    NOT_FOUND = "not_found"
    ERROR = "error"


@dataclass
class ModelInfo:
    """Information about a model."""

    model_key: str
    status: ModelStatus
    architecture: Optional[str] = None
    is_loaded: bool = False
    error_message: Optional[str] = None


@dataclass
class RetryConfig:
    """Configuration for retry logic."""

    max_attempts: int = 3
    base_delay: float = 1.0
    max_delay: float = 10.0
    exponential_base: float = 2.0


class ModelManagerError(Exception):
    """Base exception for model manager errors."""


class ModelNotFoundError(ModelManagerError):
    """Raised when a requested model is not found."""


class ModelLoadError(ModelManagerError):
    """Raised when a model fails to load."""


class LMStudioConnectionError(ModelManagerError):
    """Raised when LM Studio connection fails."""


class ModelManager:
    """
    Enhanced model manager that supports multiple backends with retry logic.

    This class provides a high-level interface for managing LM Studio models and
    cloud APIs with comprehensive error handling, retry mechanisms, and model
    state management. It serves as the central point for all model operations
    in the pipeline.
    """

    def __init__(
        self,
        retry_config: Optional[RetryConfig] = None,
        generator_backend: Optional[ModelBackend] = None,
        evaluator_backend: Optional[ModelBackend] = None,
        generator_backend_type: str = "lmstudio",
        evaluator_backend_type: str = "lmstudio",
    ) -> None:
        self.retry_config = retry_config or RetryConfig()
        self.generator_backend = generator_backend
        self.evaluator_backend = evaluator_backend
        self.generator_backend_type = generator_backend_type
        self.evaluator_backend_type = evaluator_backend_type
        self.backend_errors: Dict[str, str] = {}

        self._model_cache: Dict[str, ModelInfo] = {}
        self._last_cache_update = 0.0
        self._cache_ttl = 30.0  # Cache TTL in seconds

        if (
            self.generator_backend is None
            and self.evaluator_backend is None
            and self.generator_backend_type == "lmstudio"
            and self.evaluator_backend_type == "lmstudio"
        ):
            if LMStudioBackend is not None:
                try:
                    self.generator_backend = LMStudioBackend()
                    self.evaluator_backend = self.generator_backend
                    self.generator_backend_type = "lmstudio"
                    self.evaluator_backend_type = "lmstudio"
                except BackendError as exc:
                    logger.warning("LM Studio backend not available: %s", exc)
                    self.backend_errors["generator"] = str(exc)
            else:
                logger.warning("LM Studio backend class not available")
                self.backend_errors["generator"] = "LM Studio backend unavailable"

        logger.info(
            "🔧 ModelManager initialized with retry config: max_attempts=%s, base_delay=%ss",
            self.retry_config.max_attempts,
            self.retry_config.base_delay,
        )

    @classmethod
    def from_config(cls, config: "PipelineConfig") -> "ModelManager":
        """Create ModelManager from pipeline configuration."""
        retry_config = RetryConfig(
            max_attempts=getattr(config, "max_retries", 3),
            base_delay=getattr(config, "retry_delay", 1.0),
            max_delay=10.0,
            exponential_base=2.0,
        )

        generator_backend = None
        evaluator_backend = None
        backend_errors: Dict[str, str] = {}

        generator_type = getattr(config, "generator_backend", "lmstudio") or "lmstudio"
        evaluator_type = getattr(config, "evaluator_backend", "lmstudio") or "lmstudio"

        if generator_type == "cloud":
            if not getattr(config, "generator_api_url", "") or not getattr(config, "generator_api_key", ""):
                backend_errors["generator"] = (
                    "Generator cloud backend selected but generator_api_url/api_key not provided"
                )
            elif CloudBackend is None:
                backend_errors["generator"] = "Cloud backend unavailable (openai library missing)"
            else:
                try:
                    generator_backend = CloudBackend(
                        api_url=config.generator_api_url,
                        api_key=config.generator_api_key,
                        timeout=config.cloud_timeout,
                        max_retries=config.cloud_max_retries,
                        retry_delay=config.cloud_retry_delay,
                    )
                except BackendError as exc:
                    backend_errors["generator"] = str(exc)
        else:
            if LMStudioBackend is None:
                backend_errors["generator"] = "LM Studio backend unavailable"
            else:
                try:
                    generator_backend = LMStudioBackend()
                except BackendError as exc:
                    backend_errors["generator"] = str(exc)

        if evaluator_type == "cloud":
            if not getattr(config, "evaluator_api_url", "") or not getattr(config, "evaluator_api_key", ""):
                backend_errors["evaluator"] = (
                    "Evaluator cloud backend selected but evaluator_api_url/api_key not provided"
                )
            elif CloudBackend is None:
                backend_errors["evaluator"] = "Cloud backend unavailable (openai library missing)"
            else:
                if (
                    generator_type == "cloud"
                    and generator_backend is not None
                    and config.evaluator_api_url == config.generator_api_url
                    and config.evaluator_api_key == config.generator_api_key
                ):
                    evaluator_backend = generator_backend
                else:
                    try:
                        evaluator_backend = CloudBackend(
                            api_url=config.evaluator_api_url,
                            api_key=config.evaluator_api_key,
                            timeout=config.cloud_timeout,
                            max_retries=config.cloud_max_retries,
                            retry_delay=config.cloud_retry_delay,
                        )
                    except BackendError as exc:
                        backend_errors["evaluator"] = str(exc)
        else:
            if generator_type == "lmstudio" and generator_backend is not None:
                evaluator_backend = generator_backend
            elif LMStudioBackend is None:
                backend_errors["evaluator"] = "LM Studio backend unavailable"
            else:
                try:
                    evaluator_backend = LMStudioBackend()
                except BackendError as exc:
                    backend_errors["evaluator"] = str(exc)

        manager = cls(
            retry_config=retry_config,
            generator_backend=generator_backend,
            evaluator_backend=evaluator_backend,
            generator_backend_type=generator_type,
            evaluator_backend_type=evaluator_type,
        )
        manager.backend_errors.update(backend_errors)
        return manager

    def _get_backend(self, selector: Optional[str] = None) -> ModelBackend:
        backend_key = selector or "generator"
        if backend_key in ("generator", "gen"):
            backend = self.generator_backend
        elif backend_key in ("evaluator", "eval"):
            backend = self.evaluator_backend
        else:
            raise ModelManagerError(f"Unknown backend selector: {backend_key}")

        if backend is None:
            error_msg = self.backend_errors.get(backend_key, "Backend not configured")
            raise ModelManagerError(error_msg)

        return backend

    def _get_lmstudio_backend(self) -> Optional[ModelBackend]:
        for backend in (self.generator_backend, self.evaluator_backend):
            if backend and backend.get_backend_type() == "lmstudio":
                return backend
        return None

    def _with_retry(self, operation_name: str, func, *args, **kwargs):
        """
        Execute a function with retry logic and comprehensive error logging.
        """
        last_exception = None
        operation_start_time = time.time()

        logger.info(
            "Starting %s with retry config: max_attempts=%s, base_delay=%ss",
            operation_name,
            self.retry_config.max_attempts,
            self.retry_config.base_delay,
        )

        for attempt in range(self.retry_config.max_attempts):
            attempt_start_time = time.time()
            try:
                logger.debug(
                    "Attempting %s (attempt %s/%s)",
                    operation_name,
                    attempt + 1,
                    self.retry_config.max_attempts,
                )
                result = func(*args, **kwargs)

                attempt_duration = time.time() - attempt_start_time
                total_duration = time.time() - operation_start_time

                logger.info(
                    "✅ %s succeeded on attempt %s (attempt: %.2fs, total: %.2fs)",
                    operation_name,
                    attempt + 1,
                    attempt_duration,
                    total_duration,
                )
                return result

            except Exception as exc:
                last_exception = exc
                attempt_duration = time.time() - attempt_start_time

                error_details = {
                    "operation": operation_name,
                    "attempt": attempt + 1,
                    "max_attempts": self.retry_config.max_attempts,
                    "duration": attempt_duration,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "args": args,
                    "kwargs": kwargs,
                }

                if attempt < self.retry_config.max_attempts - 1:
                    delay = min(
                        self.retry_config.base_delay * (self.retry_config.exponential_base**attempt),
                        self.retry_config.max_delay,
                    )
                    logger.warning(
                        "⚠️  %s failed on attempt %s/%s: %s",
                        operation_name,
                        attempt + 1,
                        self.retry_config.max_attempts,
                        exc,
                    )
                    logger.debug("Error details: %s", error_details)
                    logger.info("Retrying %s in %.2f seconds...", operation_name, delay)
                    time.sleep(delay)
                else:
                    logger.error(
                        "💥 %s failed on final attempt %s: %s",
                        operation_name,
                        attempt + 1,
                        exc,
                    )
                    logger.debug("Final error details: %s", error_details)
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug("Full traceback:\n%s", traceback.format_exc())

        total_duration = time.time() - operation_start_time
        error_msg = (
            f"{operation_name} failed after {self.retry_config.max_attempts} attempts in {total_duration:.2f}s"
        )
        if last_exception:
            error_msg += f": {last_exception}"

        logger.error("💥 Final failure: %s", error_msg)
        raise ModelManagerError(error_msg)

    def _update_model_cache(self, force: bool = False) -> None:
        """Update the internal LM Studio model cache."""
        lmstudio_backend = self._get_lmstudio_backend()
        if lmstudio_backend is None:
            return

        current_time = time.time()
        if not force and (current_time - self._last_cache_update) < self._cache_ttl:
            return

        try:
            if not hasattr(lmstudio_backend, "list_models_with_arch"):
                raise ModelManagerError("LM Studio backend does not support model listing")

            models_with_arch = self._with_retry(
                "list_models_with_arch", lmstudio_backend.list_models_with_arch
            )
            loaded_models = []
            if hasattr(lmstudio_backend, "list_loaded_models"):
                loaded_models = self._with_retry(
                    "list_loaded_models", lmstudio_backend.list_loaded_models
                )

            self._model_cache.clear()
            for model_key, architecture in models_with_arch.items():
                is_loaded = model_key in loaded_models
                self._model_cache[model_key] = ModelInfo(
                    model_key=model_key,
                    status=ModelStatus.LOADED if is_loaded else ModelStatus.AVAILABLE,
                    architecture=architecture,
                    is_loaded=is_loaded,
                )

            self._last_cache_update = current_time
            logger.debug("Updated model cache with %s models", len(self._model_cache))

        except Exception as exc:
            logger.error("Failed to update model cache: %s", exc)
            raise ModelManagerError(f"Failed to update model cache: {exc}") from exc

    def validate_backends(self, generator_model: str, evaluator_model: str) -> List[str]:
        """Validate configured backends and required credentials."""
        errors: List[str] = []

        if self.backend_errors:
            for key, message in self.backend_errors.items():
                errors.append(f"{key.capitalize()} backend error: {message}")

        lmstudio_backend = self._get_lmstudio_backend()
        if self.generator_backend_type == "lmstudio" or self.evaluator_backend_type == "lmstudio":
            if lmstudio_backend is None:
                errors.append("LM Studio backend requested but not available")
            else:
                try:
                    if not self._with_retry("check_lm_studio_connection", lmstudio_backend.is_available):
                        errors.append("LM Studio server is not running or not accessible")
                except Exception as exc:
                    errors.append(f"LM Studio connection failed: {exc}")

                if not errors:
                    try:
                        models_to_check = []
                        if self.generator_backend_type == "lmstudio" and generator_model:
                            models_to_check.append(generator_model)
                        if self.evaluator_backend_type == "lmstudio" and evaluator_model:
                            models_to_check.append(evaluator_model)

                        if models_to_check:
                            availability = self.validate_model_availability(models_to_check)
                            for model, available in availability.items():
                                if not available:
                                    errors.append(f"Model '{model}' is not available in LM Studio")
                    except Exception as exc:
                        errors.append(f"Failed to validate LM Studio model availability: {exc}")

        if self.generator_backend_type == "cloud" and self.generator_backend is None:
            errors.append("Generator cloud backend not configured")
        if self.evaluator_backend_type == "cloud" and self.evaluator_backend is None:
            errors.append("Evaluator cloud backend not configured")

        return errors

    def validate_lm_studio_connection(self) -> bool:
        """Validate that LM Studio is running and accessible."""
        lmstudio_backend = self._get_lmstudio_backend()
        if lmstudio_backend is None:
            raise LMStudioConnectionError("LM Studio backend not configured")

        try:
            is_running = self._with_retry("check_lm_studio_connection", lmstudio_backend.is_available)
            if not is_running:
                raise LMStudioConnectionError("LM Studio server is not running or not accessible")
            return True
        except ModelManagerError:
            raise
        except Exception as exc:
            raise LMStudioConnectionError(f"Failed to validate LM Studio connection: {exc}") from exc

    def validate_model_availability(self, model_keys: List[str]) -> Dict[str, bool]:
        """Validate that specified models are available in LM Studio."""
        if not model_keys:
            return {}

        self.validate_lm_studio_connection()
        self._update_model_cache()

        result = {}
        for model_key in model_keys:
            if model_key in self._model_cache:
                result[model_key] = self._model_cache[model_key].status in [
                    ModelStatus.AVAILABLE,
                    ModelStatus.LOADED,
                ]
            else:
                result[model_key] = False

        return result

    def get_model_info(self, model_key: str) -> ModelInfo:
        """Get detailed information about a specific LM Studio model."""
        self._update_model_cache()

        if model_key not in self._model_cache:
            raise ModelNotFoundError(f"Model '{model_key}' not found in available models")

        return self._model_cache[model_key]

    def list_available_models(self) -> List[ModelInfo]:
        """Get a list of all available LM Studio models."""
        self._update_model_cache()
        return list(self._model_cache.values())

    def list_loaded_models(self) -> List[str]:
        """Get a list of currently loaded LM Studio models."""
        self._update_model_cache()
        return [
            model_key for model_key, info in self._model_cache.items() if info.is_loaded
        ]

    def load_model_if_needed(self, model_key: str, backend: str = "generator") -> bool:
        """Load a model if it's not already loaded with error handling."""
        load_start_time = time.time()
        backend_obj = self._get_backend(backend)

        if not backend_obj.supports_model_loading():
            logger.debug("Backend %s does not support model loading; skipping", backend)
            return True

        logger.info("🔄 Loading model '%s' if needed...", model_key)

        try:
            model_info = self.get_model_info(model_key)
            logger.debug(
                "Model info for '%s': status=%s, loaded=%s",
                model_key,
                model_info.status,
                model_info.is_loaded,
            )

            if model_info.is_loaded:
                logger.info("✅ Model '%s' is already loaded", model_key)
                return True

            logger.info("📥 Loading model '%s'...", model_key)
            loaded = self._with_retry("load_model", backend_obj.load_model, model_key)
            if loaded is False:
                raise ModelLoadError(
                    f"Backend reported failure loading model '{model_key}'"
                )

            self._update_model_cache(force=True)
            updated_info = self.get_model_info(model_key)
            if not updated_info.is_loaded:
                error_msg = (
                    f"Model '{model_key}' load operation completed but model is not loaded"
                )
                logger.error("💥 %s", error_msg)
                raise ModelLoadError(error_msg)

            load_duration = time.time() - load_start_time
            logger.info("✅ Successfully loaded model '%s' in %.2fs", model_key, load_duration)
            return True

        except ModelNotFoundError:
            load_duration = time.time() - load_start_time
            logger.error("💥 Model '%s' not found after %.2fs", model_key, load_duration)
            raise
        except ModelManagerError as exc:
            load_duration = time.time() - load_start_time
            logger.error(
                "💥 Failed to load model '%s' after %.2fs: %s", model_key, load_duration, exc
            )
            raise ModelLoadError(f"Failed to load model '{model_key}': {exc}") from exc
        except Exception as exc:
            load_duration = time.time() - load_start_time
            logger.error(
                "💥 Unexpected error loading model '%s' after %.2fs: %s",
                model_key,
                load_duration,
                exc,
            )
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("Full traceback:\n%s", traceback.format_exc())
            raise ModelLoadError(f"Failed to load model '{model_key}': {exc}") from exc

    def unload_model(self, model_key: Optional[str] = None, backend: str = "generator") -> bool:
        """Unload a specific model or the currently active model."""
        backend_obj = self._get_backend(backend)
        if not backend_obj.supports_model_loading():
            logger.debug("Backend %s does not support model unloading; skipping", backend)
            return True

        try:
            unloaded = self._with_retry("unload_model", backend_obj.unload_model, model_key)
            if unloaded is False:
                raise ModelManagerError("Backend reported failure unloading model")
            self._update_model_cache(force=True)
            logger.info("Successfully unloaded model: %s", model_key or "[active model]")
            return True
        except Exception as exc:
            logger.error("Failed to unload model '%s': %s", model_key or "[active model]", exc)
            return False

    def switch_model(
        self,
        from_model: str,
        to_model: str,
        from_backend: str = "generator",
        to_backend: str = "generator",
    ) -> bool:
        """Switch from one model to another, handling unloading and loading."""
        logger.info("Switching from model '%s' to '%s'", from_model, to_model)

        if from_model:
            try:
                self.unload_model(from_model, backend=from_backend)
            except Exception as exc:
                logger.warning("Failed to unload model '%s': %s", from_model, exc)

        return self.load_model_if_needed(to_model, backend=to_backend)

    def _build_generation_config_dict(self, config: "GenerationConfig") -> Dict[str, Any]:
        return {
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "top_p": config.top_p,
            "top_k": config.top_k,
            "repeat_penalty": config.repeat_penalty,
        }

    def _build_evaluation_config_dict(self, config: "EvaluationConfig") -> Dict[str, Any]:
        score_properties = {
            criterion: {
                "type": "number",
                "minimum": 1,
                "maximum": 5,
            }
            for criterion in config.criteria
        }
        response_schema = {
            "type": "object",
            "properties": {
                **score_properties,
                "summary": {"type": "string"},
            },
            "required": [*config.criteria, "summary"],
            "additionalProperties": False,
        }
        return {
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "top_p": 1.0,
            "top_k": 0,
            "repeat_penalty": 1.0,
            # LM Studio accepts a JSON Schema directly as response_format. Other
            # backends may ignore this and still follow the JSON prompt contract.
            "response_format": response_schema,
        }

    def query_for_generation(
        self, prompt: str, model_key: str, config: "GenerationConfig", current: int = 0
    ) -> Tuple[str, Dict[str, Any]]:
        """Query the generator backend using GenerationConfig parameters."""
        return self.query_model_with_validation(
            prompt=prompt,
            model_key=model_key,
            current=current,
            backend="generator",
            config=self._build_generation_config_dict(config),
            system_prompt=config.system_prompt,
        )

    def query_for_evaluation(
        self, prompt: str, model_key: str, config: "EvaluationConfig", current: int = 0
    ) -> Tuple[str, Dict[str, Any]]:
        """Query the evaluator backend using EvaluationConfig parameters."""
        return self.query_model_with_validation(
            prompt=prompt,
            model_key=model_key,
            current=current,
            backend="evaluator",
            config=self._build_evaluation_config_dict(config),
            system_prompt=config.system_prompt,
        )

    def query_model_with_validation(
        self,
        prompt: str,
        model_key: str,
        current: int = 0,
        *,
        backend: str = "generator",
        config: Optional[Dict[str, Any]] = None,
        system_prompt: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Query a model with validation and enhanced error handling."""
        query_start_time = time.time()
        prompt_length = len(prompt)

        logger.debug(
            "🤖 Querying model '%s' (item %s, prompt length: %s chars)",
            model_key,
            current,
            prompt_length,
        )

        try:
            backend_obj = self._get_backend(backend)

            if backend_obj.supports_model_loading():
                self.load_model_if_needed(model_key, backend=backend)

            response = self._with_retry(
                "query_model",
                backend_obj.query,
                prompt,
                model_key,
                system_prompt=system_prompt or "You are a helpful assistant.",
                config=config,
            )

            query_duration = time.time() - query_start_time
            response_length = len(response.content) if response.content else 0

            query_stats = {
                "model": model_key,
                "item": current,
                "prompt_length": prompt_length,
                "response_length": response_length,
                "query_duration": query_duration,
                "tokens_per_second": response.stats.get("tokens_per_second", 0),
            }

            logger.info(
                "✅ Query completed for model '%s' item %s: %s chars in %.2fs (%.1f tok/s)",
                model_key,
                current,
                response_length,
                query_duration,
                response.stats.get("tokens_per_second", 0),
            )
            logger.debug("Query stats: %s", query_stats)

            return response.content, response.stats

        except ModelManagerError:
            query_duration = time.time() - query_start_time
            logger.error(
                "💥 Model query failed for '%s' item %s after %.2fs",
                model_key,
                current,
                query_duration,
            )
            raise
        except Exception as exc:
            query_duration = time.time() - query_start_time
            logger.error(
                "💥 Unexpected error querying model '%s' item %s after %.2fs: %s",
                model_key,
                current,
                query_duration,
                exc,
            )
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("Full traceback:\n%s", traceback.format_exc())
            raise ModelManagerError(f"Failed to query model '{model_key}': {exc}") from exc

    def cleanup_models(self, models_to_unload: List[str]) -> Dict[str, bool]:
        """Unload multiple models for resource cleanup."""
        results = {}
        backend_order: List[str] = []

        if self.generator_backend and self.generator_backend.supports_model_loading():
            backend_order.append("generator")
        if (
            self.evaluator_backend
            and self.evaluator_backend.supports_model_loading()
            and "evaluator" not in backend_order
        ):
            backend_order.append("evaluator")

        if not backend_order:
            return {model_key: True for model_key in models_to_unload}

        for model_key in models_to_unload:
            try:
                success = False
                for backend in backend_order:
                    if self.unload_model(model_key, backend=backend):
                        success = True
                        break
                results[model_key] = success
            except Exception as exc:
                logger.error("Failed to unload model '%s' during cleanup: %s", model_key, exc)
                results[model_key] = False

        return results

    def get_usage_summary(self) -> Dict[str, Any]:
        """Get usage summary from cloud backends."""
        summary: Dict[str, Any] = {}

        if self.generator_backend and hasattr(self.generator_backend, "get_usage_stats"):
            summary["generator"] = self.generator_backend.get_usage_stats()

        if (
            self.evaluator_backend
            and self.evaluator_backend is not self.generator_backend
            and hasattr(self.evaluator_backend, "get_usage_stats")
        ):
            summary["evaluator"] = self.evaluator_backend.get_usage_stats()

        return summary

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get statistics about the model cache."""
        return {
            "cached_models": len(self._model_cache),
            "loaded_models": len([m for m in self._model_cache.values() if m.is_loaded]),
            "last_update": self._last_cache_update,
            "cache_age_seconds": time.time() - self._last_cache_update,
            "cache_ttl": self._cache_ttl,
        }
