"""
Unit tests for the enhanced model manager.

These tests use mocking to avoid requiring actual LM Studio connections.
"""

import sys
import unittest
from unittest.mock import Mock, patch, MagicMock
import time
from pathlib import Path
from typing import Dict, List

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
    LMStudioConnectionError
)


class TestModelManager(unittest.TestCase):
    """Test cases for the ModelManager class"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.retry_config = RetryConfig(max_attempts=2, base_delay=0.1, max_delay=1.0)
        self.manager = ModelManager(retry_config=self.retry_config)
        
        # Mock model data
        self.mock_models_with_arch = {
            "test-model-1": "llama",
            "test-model-2": "qwen",
            "test-model-3": "mistral"
        }
        self.mock_loaded_models = ["test-model-1"]
    
    @patch('pipeline.model_manager.is_lm_studio_server_running')
    def test_validate_lm_studio_connection_success(self, mock_is_running):
        """Test successful LM Studio connection validation"""
        mock_is_running.return_value = True
        
        result = self.manager.validate_lm_studio_connection()
        
        self.assertTrue(result)
        mock_is_running.assert_called_once()
    
    @patch('pipeline.model_manager.is_lm_studio_server_running')
    def test_validate_lm_studio_connection_failure(self, mock_is_running):
        """Test LM Studio connection validation failure"""
        mock_is_running.return_value = False
        
        with self.assertRaises(LMStudioConnectionError):
            self.manager.validate_lm_studio_connection()
    
    @patch('pipeline.model_manager.is_lm_studio_server_running')
    @patch('pipeline.model_manager.list_models_with_arch')
    @patch('pipeline.model_manager.list_loaded_models')
    def test_validate_model_availability(self, mock_loaded, mock_with_arch, mock_is_running):
        """Test model availability validation"""
        mock_is_running.return_value = True
        mock_with_arch.return_value = self.mock_models_with_arch
        mock_loaded.return_value = self.mock_loaded_models
        
        model_keys = ["test-model-1", "test-model-2", "nonexistent-model"]
        result = self.manager.validate_model_availability(model_keys)
        
        expected = {
            "test-model-1": True,
            "test-model-2": True,
            "nonexistent-model": False
        }
        self.assertEqual(result, expected)
    
    @patch('pipeline.model_manager.list_models_with_arch')
    @patch('pipeline.model_manager.list_loaded_models')
    def test_get_model_info_success(self, mock_loaded, mock_with_arch):
        """Test successful model info retrieval"""
        mock_with_arch.return_value = self.mock_models_with_arch
        mock_loaded.return_value = self.mock_loaded_models
        
        info = self.manager.get_model_info("test-model-1")
        
        self.assertEqual(info.model_key, "test-model-1")
        self.assertEqual(info.architecture, "llama")
        self.assertTrue(info.is_loaded)
        self.assertEqual(info.status, ModelStatus.LOADED)
    
    @patch('pipeline.model_manager.list_models_with_arch')
    @patch('pipeline.model_manager.list_loaded_models')
    def test_get_model_info_not_found(self, mock_loaded, mock_with_arch):
        """Test model info retrieval for nonexistent model"""
        mock_with_arch.return_value = self.mock_models_with_arch
        mock_loaded.return_value = self.mock_loaded_models
        
        with self.assertRaises(ModelNotFoundError):
            self.manager.get_model_info("nonexistent-model")
    
    @patch('pipeline.model_manager.list_models_with_arch')
    @patch('pipeline.model_manager.list_loaded_models')
    def test_list_available_models(self, mock_loaded, mock_with_arch):
        """Test listing all available models"""
        mock_with_arch.return_value = self.mock_models_with_arch
        mock_loaded.return_value = self.mock_loaded_models
        
        models = self.manager.list_available_models()
        
        self.assertEqual(len(models), 3)
        model_keys = [m.model_key for m in models]
        self.assertIn("test-model-1", model_keys)
        self.assertIn("test-model-2", model_keys)
        self.assertIn("test-model-3", model_keys)
    
    @patch('pipeline.model_manager.list_models_with_arch')
    @patch('pipeline.model_manager.list_loaded_models')
    def test_list_loaded_models(self, mock_loaded, mock_with_arch):
        """Test listing currently loaded models"""
        mock_with_arch.return_value = self.mock_models_with_arch
        mock_loaded.return_value = self.mock_loaded_models
        
        loaded = self.manager.list_loaded_models()
        
        self.assertEqual(loaded, ["test-model-1"])
    
    @patch('pipeline.model_manager.load_model')
    @patch('pipeline.model_manager.list_models_with_arch')
    @patch('pipeline.model_manager.list_loaded_models')
    def test_load_model_if_needed_already_loaded(self, mock_loaded, mock_with_arch, mock_load):
        """Test loading a model that's already loaded"""
        mock_with_arch.return_value = self.mock_models_with_arch
        mock_loaded.return_value = self.mock_loaded_models
        
        result = self.manager.load_model_if_needed("test-model-1")
        
        self.assertTrue(result)
        mock_load.assert_not_called()  # Should not attempt to load
    
    @patch('pipeline.model_manager.load_model')
    @patch('pipeline.model_manager.list_models_with_arch')
    @patch('pipeline.model_manager.list_loaded_models')
    def test_load_model_if_needed_success(self, mock_loaded, mock_with_arch, mock_load):
        """Test successfully loading a model that's not loaded"""
        # Initial state: model-2 is not loaded
        mock_with_arch.return_value = self.mock_models_with_arch
        mock_loaded.side_effect = [
            self.mock_loaded_models,  # First call for cache update
            self.mock_loaded_models + ["test-model-2"]  # Second call after loading
        ]
        
        result = self.manager.load_model_if_needed("test-model-2")
        
        self.assertTrue(result)
        mock_load.assert_called_once_with("test-model-2")
    
    @patch('pipeline.model_manager.load_model')
    @patch('pipeline.model_manager.list_models_with_arch')
    @patch('pipeline.model_manager.list_loaded_models')
    def test_load_model_if_needed_not_found(self, mock_loaded, mock_with_arch, mock_load):
        """Test loading a model that doesn't exist"""
        mock_with_arch.return_value = self.mock_models_with_arch
        mock_loaded.return_value = self.mock_loaded_models
        
        with self.assertRaises(ModelNotFoundError):
            self.manager.load_model_if_needed("nonexistent-model")
    
    @patch('pipeline.model_manager.load_model')
    @patch('pipeline.model_manager.list_models_with_arch')
    @patch('pipeline.model_manager.list_loaded_models')
    def test_load_model_if_needed_load_failure(self, mock_loaded, mock_with_arch, mock_load):
        """Test handling of model load failure"""
        mock_with_arch.return_value = self.mock_models_with_arch
        mock_loaded.return_value = self.mock_loaded_models
        mock_load.side_effect = Exception("Load failed")
        
        with self.assertRaises(ModelLoadError):
            self.manager.load_model_if_needed("test-model-2")
    
    @patch('pipeline.model_manager.unload_model')
    @patch('pipeline.model_manager.list_models_with_arch')
    @patch('pipeline.model_manager.list_loaded_models')
    def test_unload_model_success(self, mock_loaded, mock_with_arch, mock_unload):
        """Test successful model unloading"""
        mock_with_arch.return_value = self.mock_models_with_arch
        mock_loaded.side_effect = [
            self.mock_loaded_models,  # Before unload
            []  # After unload
        ]
        
        result = self.manager.unload_model("test-model-1")
        
        self.assertTrue(result)
        mock_unload.assert_called_once_with("test-model-1")
    
    @patch('pipeline.model_manager.unload_model')
    def test_unload_model_failure(self, mock_unload):
        """Test handling of model unload failure"""
        mock_unload.side_effect = Exception("Unload failed")
        
        result = self.manager.unload_model("test-model-1")
        
        self.assertFalse(result)
    
    @patch.object(ModelManager, 'load_model_if_needed')
    @patch('pipeline.model_manager.unload_model')
    def test_switch_model_success(self, mock_unload, mock_load_if_needed):
        """Test successful model switching"""
        mock_load_if_needed.return_value = True
        
        result = self.manager.switch_model("test-model-1", "test-model-2")
        
        self.assertTrue(result)
        mock_unload.assert_called_once_with("test-model-1")
        mock_load_if_needed.assert_called_once_with("test-model-2")
    
    @patch('pipeline.model_manager.query_model')
    @patch('pipeline.model_manager.load_model')
    @patch('pipeline.model_manager.list_models_with_arch')
    @patch('pipeline.model_manager.list_loaded_models')
    def test_query_model_with_validation_success(self, mock_loaded, mock_with_arch, mock_load, mock_query):
        """Test successful model querying with validation"""
        mock_with_arch.return_value = self.mock_models_with_arch
        mock_loaded.return_value = self.mock_loaded_models
        mock_query.return_value = ("Test response", {"tokens": 10})
        
        response, stats = self.manager.query_model_with_validation("Test prompt", "test-model-1")
        
        self.assertEqual(response, "Test response")
        self.assertEqual(stats["tokens"], 10)
        mock_query.assert_called_once_with("Test prompt", "test-model-1", 0)
    
    @patch('pipeline.model_manager.unload_model')
    def test_cleanup_models(self, mock_unload):
        """Test cleanup of multiple models"""
        mock_unload.side_effect = [None, Exception("Unload failed")]
        
        models_to_cleanup = ["test-model-1", "test-model-2"]
        results = self.manager.cleanup_models(models_to_cleanup)
        
        expected = {
            "test-model-1": True,
            "test-model-2": False
        }
        self.assertEqual(results, expected)
    
    def test_retry_logic_success_on_second_attempt(self):
        """Test retry logic succeeds on second attempt"""
        mock_func = Mock(side_effect=[Exception("First failure"), "Success"])
        
        result = self.manager._with_retry("test_operation", mock_func)
        
        self.assertEqual(result, "Success")
        self.assertEqual(mock_func.call_count, 2)
    
    def test_retry_logic_all_attempts_fail(self):
        """Test retry logic when all attempts fail"""
        mock_func = Mock(side_effect=Exception("Always fails"))
        
        with self.assertRaises(ModelManagerError):
            self.manager._with_retry("test_operation", mock_func)
        
        self.assertEqual(mock_func.call_count, self.retry_config.max_attempts)
    
    @patch('pipeline.model_manager.list_models_with_arch')
    @patch('pipeline.model_manager.list_loaded_models')
    def test_cache_ttl_behavior(self, mock_loaded, mock_with_arch):
        """Test that cache respects TTL"""
        mock_with_arch.return_value = self.mock_models_with_arch
        mock_loaded.return_value = self.mock_loaded_models
        
        # First call should update cache
        self.manager._update_model_cache()
        first_update_time = self.manager._last_cache_update
        
        # Immediate second call should not update cache
        self.manager._update_model_cache()
        second_update_time = self.manager._last_cache_update
        
        self.assertEqual(first_update_time, second_update_time)
        
        # Force update should work
        time.sleep(0.1)  # Small delay to ensure different timestamp
        self.manager._update_model_cache(force=True)
        third_update_time = self.manager._last_cache_update
        
        self.assertGreater(third_update_time, first_update_time)
    
    def test_get_cache_stats(self):
        """Test cache statistics retrieval"""
        stats = self.manager.get_cache_stats()
        
        expected_keys = [
            "cached_models", "loaded_models", "last_update", 
            "cache_age_seconds", "cache_ttl"
        ]
        for key in expected_keys:
            self.assertIn(key, stats)


class TestRetryConfig(unittest.TestCase):
    """Test cases for RetryConfig"""
    
    def test_default_values(self):
        """Test default retry configuration values"""
        config = RetryConfig()
        
        self.assertEqual(config.max_attempts, 3)
        self.assertEqual(config.base_delay, 1.0)
        self.assertEqual(config.max_delay, 10.0)
        self.assertEqual(config.exponential_base, 2.0)
    
    def test_custom_values(self):
        """Test custom retry configuration values"""
        config = RetryConfig(
            max_attempts=5,
            base_delay=0.5,
            max_delay=20.0,
            exponential_base=1.5
        )
        
        self.assertEqual(config.max_attempts, 5)
        self.assertEqual(config.base_delay, 0.5)
        self.assertEqual(config.max_delay, 20.0)
        self.assertEqual(config.exponential_base, 1.5)


class TestModelInfo(unittest.TestCase):
    """Test cases for ModelInfo dataclass"""
    
    def test_model_info_creation(self):
        """Test ModelInfo object creation"""
        info = ModelInfo(
            model_key="test-model",
            status=ModelStatus.LOADED,
            architecture="llama",
            is_loaded=True
        )
        
        self.assertEqual(info.model_key, "test-model")
        self.assertEqual(info.status, ModelStatus.LOADED)
        self.assertEqual(info.architecture, "llama")
        self.assertTrue(info.is_loaded)
        self.assertIsNone(info.error_message)


if __name__ == '__main__':
    # Configure logging for tests
    logging.basicConfig(level=logging.DEBUG)
    
    # Run the tests
    unittest.main()