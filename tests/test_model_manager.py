"""
Unit tests for the enhanced model manager.

These tests use mocking to avoid requiring actual LM Studio connections.
"""

import sys
import unittest
import time
import logging
from types import SimpleNamespace
from unittest.mock import Mock, patch
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.model_manager import (
    ModelManager,
    ModelInfo,
    ModelStatus,
    RetryConfig,
    ModelManagerError,
    ModelNotFoundError,
    ModelLoadError,
    LMStudioConnectionError,
)
from pipeline.backends import ModelResponse
from pipeline.backends.lmstudio_backend import LMStudioBackend
from config.pipeline_config import EvaluationConfig, GenerationConfig


def create_lmstudio_backend(models_with_arch, loaded_models):
    """Create a mock LM Studio backend with required methods."""
    backend = Mock()
    backend.get_backend_type.return_value = "lmstudio"
    backend.supports_model_loading.return_value = True
    backend.is_available.return_value = True
    backend.list_models_with_arch.return_value = models_with_arch
    backend.list_loaded_models.return_value = loaded_models
    backend.load_model.return_value = True
    backend.unload_model.return_value = True
    backend.query.return_value = ModelResponse(
        content="Test response",
        stats={"tokens": 10},
    )
    return backend


class TestModelManager(unittest.TestCase):
    """Test cases for the ModelManager class."""

    def setUp(self):
        """Set up test fixtures."""
        self.retry_config = RetryConfig(max_attempts=2, base_delay=0.1, max_delay=1.0)

        # Mock model data
        self.mock_models_with_arch = {
            "test-model-1": "llama",
            "test-model-2": "qwen",
            "test-model-3": "mistral",
        }
        self.mock_loaded_models = ["test-model-1"]

        self.backend = create_lmstudio_backend(
            self.mock_models_with_arch,
            self.mock_loaded_models,
        )
        self.manager = ModelManager(
            retry_config=self.retry_config,
            generator_backend=self.backend,
            evaluator_backend=self.backend,
            generator_backend_type="lmstudio",
            evaluator_backend_type="lmstudio",
        )

    def test_validate_lm_studio_connection_success(self):
        """Test successful LM Studio connection validation."""
        self.backend.is_available.return_value = True

        result = self.manager.validate_lm_studio_connection()

        self.assertTrue(result)
        self.backend.is_available.assert_called_once()

    def test_validate_lm_studio_connection_failure(self):
        """Test LM Studio connection validation failure."""
        self.backend.is_available.return_value = False

        with self.assertRaises(LMStudioConnectionError):
            self.manager.validate_lm_studio_connection()

    def test_validate_model_availability(self):
        """Test model availability validation."""
        model_keys = ["test-model-1", "test-model-2", "nonexistent-model"]
        result = self.manager.validate_model_availability(model_keys)

        expected = {
            "test-model-1": True,
            "test-model-2": True,
            "nonexistent-model": False,
        }
        self.assertEqual(result, expected)

    def test_get_model_info_success(self):
        """Test successful model info retrieval."""
        info = self.manager.get_model_info("test-model-1")

        self.assertEqual(info.model_key, "test-model-1")
        self.assertEqual(info.architecture, "llama")
        self.assertTrue(info.is_loaded)
        self.assertEqual(info.status, ModelStatus.LOADED)

    def test_get_model_info_not_found(self):
        """Test model info retrieval for nonexistent model."""
        with self.assertRaises(ModelNotFoundError):
            self.manager.get_model_info("nonexistent-model")

    def test_list_available_models(self):
        """Test listing all available models."""
        models = self.manager.list_available_models()

        self.assertEqual(len(models), 3)
        model_keys = [m.model_key for m in models]
        self.assertIn("test-model-1", model_keys)
        self.assertIn("test-model-2", model_keys)
        self.assertIn("test-model-3", model_keys)

    def test_list_loaded_models(self):
        """Test listing currently loaded models."""
        loaded = self.manager.list_loaded_models()

        self.assertEqual(loaded, ["test-model-1"])

    def test_load_model_if_needed_already_loaded(self):
        """Test loading a model that's already loaded."""
        result = self.manager.load_model_if_needed("test-model-1")

        self.assertTrue(result)
        self.backend.load_model.assert_not_called()

    def test_load_model_if_needed_success(self):
        """Test successfully loading a model that's not loaded."""
        self.backend.list_loaded_models.side_effect = [
            self.mock_loaded_models,
            self.mock_loaded_models + ["test-model-2"],
        ]

        result = self.manager.load_model_if_needed("test-model-2")

        self.assertTrue(result)
        self.backend.load_model.assert_called_once_with("test-model-2")

    def test_load_model_if_needed_not_found(self):
        """Test loading a model that doesn't exist."""
        self.backend.list_models_with_arch.return_value = {
            "test-model-1": "llama",
        }

        with self.assertRaises(ModelNotFoundError):
            self.manager.load_model_if_needed("nonexistent-model")

    def test_load_model_if_needed_load_failure(self):
        """Test handling of model load failure."""
        self.backend.load_model.side_effect = Exception("Load failed")

        with self.assertRaises(ModelLoadError):
            self.manager.load_model_if_needed("test-model-2")

    def test_unload_model_success(self):
        """Test successful model unloading."""
        result = self.manager.unload_model("test-model-1")

        self.assertTrue(result)
        self.backend.unload_model.assert_called_once_with("test-model-1")

    def test_unload_model_failure(self):
        """Test handling of model unload failure."""
        self.backend.unload_model.side_effect = Exception("Unload failed")

        result = self.manager.unload_model("test-model-1")

        self.assertFalse(result)

    @patch.object(ModelManager, "load_model_if_needed")
    @patch.object(ModelManager, "unload_model")
    def test_switch_model_success(self, mock_unload, mock_load_if_needed):
        """Test successful model switching."""
        mock_load_if_needed.return_value = True

        result = self.manager.switch_model("test-model-1", "test-model-2")

        self.assertTrue(result)
        mock_unload.assert_called_once_with("test-model-1", backend="generator")
        mock_load_if_needed.assert_called_once_with("test-model-2", backend="generator")

    def test_query_model_with_validation_success(self):
        """Test successful model querying with validation."""
        response, stats = self.manager.query_model_with_validation("Test prompt", "test-model-1")

        self.assertEqual(response, "Test response")
        self.assertEqual(stats["tokens"], 10)
        self.backend.query.assert_called_once()

    def test_query_for_generation_uses_config_system_prompt(self):
        """Generation queries should forward the configured system prompt."""
        config = GenerationConfig(system_prompt="Custom generator prompt")

        self.manager.query_for_generation("Test prompt", "test-model-1", config)

        self.assertEqual(
            self.backend.query.call_args.kwargs["system_prompt"],
            "Custom generator prompt",
        )

    def test_query_for_evaluation_uses_config_system_prompt(self):
        """Evaluation queries should forward the configured system prompt."""
        self.backend.query.reset_mock()
        config = EvaluationConfig(system_prompt="Custom evaluator prompt")

        self.manager.query_for_evaluation("Test prompt", "test-model-1", config)

        self.assertEqual(
            self.backend.query.call_args.kwargs["system_prompt"],
            "Custom evaluator prompt",
        )

    def test_query_for_evaluation_requests_required_score_schema(self):
        """Evaluation queries should request a complete structured score object."""
        self.backend.query.reset_mock()
        config = EvaluationConfig(criteria=["grammar", "engagement"])

        self.manager.query_for_evaluation("Test prompt", "test-model-1", config)

        response_format = self.backend.query.call_args.kwargs["config"]["response_format"]
        self.assertEqual(
            response_format["required"],
            ["grammar", "engagement", "summary"],
        )
        self.assertEqual(response_format["properties"]["grammar"]["minimum"], 1)
        self.assertEqual(response_format["properties"]["grammar"]["maximum"], 5)

    def test_cleanup_models(self):
        """Test cleanup of multiple models."""
        self.backend.unload_model.side_effect = [True, Exception("Unload failed")]

        models_to_cleanup = ["test-model-1", "test-model-2"]
        results = self.manager.cleanup_models(models_to_cleanup)

        expected = {
            "test-model-1": True,
            "test-model-2": False,
        }
        self.assertEqual(results, expected)

    def test_retry_logic_success_on_second_attempt(self):
        """Test retry logic succeeds on second attempt."""
        mock_func = Mock(side_effect=[Exception("First failure"), "Success"])

        result = self.manager._with_retry("test_operation", mock_func)

        self.assertEqual(result, "Success")
        self.assertEqual(mock_func.call_count, 2)

    def test_retry_logic_all_attempts_fail(self):
        """Test retry logic when all attempts fail."""
        mock_func = Mock(side_effect=Exception("Always fails"))

        with self.assertRaises(ModelManagerError):
            self.manager._with_retry("test_operation", mock_func)

        self.assertEqual(mock_func.call_count, self.retry_config.max_attempts)

    def test_cache_ttl_behavior(self):
        """Test that cache respects TTL."""
        self.manager._update_model_cache()
        first_update_time = self.manager._last_cache_update

        self.manager._update_model_cache()
        second_update_time = self.manager._last_cache_update

        self.assertEqual(first_update_time, second_update_time)

        time.sleep(0.1)
        self.manager._update_model_cache(force=True)
        third_update_time = self.manager._last_cache_update

        self.assertGreater(third_update_time, first_update_time)

    def test_get_cache_stats(self):
        """Test cache statistics retrieval."""
        stats = self.manager.get_cache_stats()

        expected_keys = [
            "cached_models",
            "loaded_models",
            "last_update",
            "cache_age_seconds",
            "cache_ttl",
        ]
        for key in expected_keys:
            self.assertIn(key, stats)


class TestRetryConfig(unittest.TestCase):
    """Test cases for RetryConfig."""

    def test_default_values(self):
        """Test default retry configuration values."""
        config = RetryConfig()

        self.assertEqual(config.max_attempts, 3)
        self.assertEqual(config.base_delay, 1.0)
        self.assertEqual(config.max_delay, 10.0)
        self.assertEqual(config.exponential_base, 2.0)

    def test_custom_values(self):
        """Test custom retry configuration values."""
        config = RetryConfig(
            max_attempts=5,
            base_delay=0.5,
            max_delay=20.0,
            exponential_base=1.5,
        )

        self.assertEqual(config.max_attempts, 5)
        self.assertEqual(config.base_delay, 0.5)
        self.assertEqual(config.max_delay, 20.0)
        self.assertEqual(config.exponential_base, 1.5)


class TestLMStudioBackendStopReasonNormalization(unittest.TestCase):
    """Test stop-reason normalization for LM Studio responses."""

    def test_normalize_stop_reason_maps_lmstudio_variants(self):
        self.assertEqual(LMStudioBackend._normalize_stop_reason("eosFound"), "eos")
        self.assertEqual(
            LMStudioBackend._normalize_stop_reason("maxPredictedTokensReached"),
            "max_tokens",
        )
        self.assertEqual(LMStudioBackend._normalize_stop_reason("FAILED"), "error")

    @patch("pipeline.backends.lmstudio_backend.lmstudio.Chat")
    @patch("pipeline.backends.lmstudio_backend.lmstudio.llm")
    def test_structured_response_uses_parsed_json(self, mock_llm, mock_chat):
        """SDK structured data should replace analysis text for evaluation parsing."""
        response = SimpleNamespace(
            content="analysis that does not contain scores",
            parsed={"grammar": 4, "engagement": 5, "summary": "Strong"},
            structured=True,
            stats=SimpleNamespace(
                tokens_per_second=10.0,
                prompt_tokens_count=20,
                predicted_tokens_count=10,
                total_tokens_count=30,
                stop_reason="eosFound",
            ),
        )
        model = mock_llm.return_value
        model.respond.return_value = response
        schema = {
            "type": "object",
            "properties": {"grammar": {"type": "number"}},
            "required": ["grammar"],
        }

        result = LMStudioBackend().query(
            "Evaluate",
            "test-model",
            config={"response_format": schema},
        )

        self.assertEqual(
            result.content,
            '{"grammar": 4, "engagement": 5, "summary": "Strong"}',
        )
        self.assertEqual(model.respond.call_args.kwargs["response_format"], schema)
        self.assertTrue(result.stats["structured"])


class TestModelInfo(unittest.TestCase):
    """Test cases for ModelInfo dataclass."""

    def test_model_info_creation(self):
        """Test ModelInfo object creation."""
        info = ModelInfo(
            model_key="test-model",
            status=ModelStatus.LOADED,
            architecture="llama",
            is_loaded=True,
        )

        self.assertEqual(info.model_key, "test-model")
        self.assertEqual(info.status, ModelStatus.LOADED)
        self.assertEqual(info.architecture, "llama")
        self.assertTrue(info.is_loaded)
        self.assertIsNone(info.error_message)


if __name__ == "__main__":
    # Configure logging for tests
    logging.basicConfig(level=logging.DEBUG)

    # Run the tests
    unittest.main()
