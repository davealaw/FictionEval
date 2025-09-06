"""
Enhanced Model Manager for Story Pipeline Integration

This module provides a high-level interface for managing LM Studio models with
enhanced error handling, retry logic, and validation capabilities.
"""

import logging
import time
import traceback
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum

# Import existing model handling functions
from .model_handling import (
    is_lm_studio_server_running,
    list_models,
    list_models_with_arch,
    list_loaded_models,
    load_model,
    unload_model,
    query_model
)

logger = logging.getLogger(__name__)


class ModelStatus(Enum):
    """Enumeration of possible model states"""
    UNKNOWN = "unknown"
    AVAILABLE = "available"
    LOADED = "loaded"
    NOT_FOUND = "not_found"
    ERROR = "error"


@dataclass
class ModelInfo:
    """Information about a model"""
    model_key: str
    status: ModelStatus
    architecture: Optional[str] = None
    is_loaded: bool = False
    error_message: Optional[str] = None


@dataclass
class RetryConfig:
    """Configuration for retry logic"""
    max_attempts: int = 3
    base_delay: float = 1.0
    max_delay: float = 10.0
    exponential_base: float = 2.0


class ModelManagerError(Exception):
    """Base exception for model manager errors"""
    pass


class ModelNotFoundError(ModelManagerError):
    """Raised when a requested model is not found"""
    pass


class ModelLoadError(ModelManagerError):
    """Raised when a model fails to load"""
    pass


class LMStudioConnectionError(ModelManagerError):
    """Raised when LM Studio connection fails"""
    pass


class ModelManager:
    """
    Enhanced model manager that wraps existing model_handling.py functions
    with additional validation, error handling, and retry logic.
    
    This class provides a high-level interface for managing LM Studio models with
    comprehensive error handling, retry mechanisms, and model state management.
    It serves as the central point for all model operations in the pipeline.
    
    Key Features:
    - Automatic model loading and unloading
    - Retry logic with exponential backoff
    - Model availability validation
    - Connection health monitoring
    - Resource cleanup and management
    - Comprehensive logging and error reporting
    
    Example:
        >>> retry_config = RetryConfig(max_attempts=3, base_delay=1.0)
        >>> manager = ModelManager(retry_config)
        >>> manager.load_model_if_needed("llama-3.2-3b")
        >>> response, stats = manager.query_model_with_validation("Tell me a story", "llama-3.2-3b")
    """
    
    def __init__(self, retry_config: Optional[RetryConfig] = None):
        """
        Initialize the model manager.
        
        Args:
            retry_config: Configuration for retry logic. Uses defaults if None.
        """
        self.retry_config = retry_config or RetryConfig()
        self._model_cache: Dict[str, ModelInfo] = {}
        self._last_cache_update = 0
        self._cache_ttl = 30  # Cache TTL in seconds
        
        logger.info(f"🔧 ModelManager initialized with retry config: "
                   f"max_attempts={self.retry_config.max_attempts}, "
                   f"base_delay={self.retry_config.base_delay}s")
        
    def _with_retry(self, operation_name: str, func, *args, **kwargs):
        """
        Execute a function with retry logic and comprehensive error logging.
        
        Args:
            operation_name: Name of the operation for logging
            func: Function to execute
            *args: Arguments to pass to the function
            **kwargs: Keyword arguments to pass to the function
            
        Returns:
            The result of the function call
            
        Raises:
            ModelManagerError: If all retry attempts fail
        """
        last_exception = None
        operation_start_time = time.time()
        
        logger.info(f"Starting {operation_name} with retry config: max_attempts={self.retry_config.max_attempts}, base_delay={self.retry_config.base_delay}s")
        
        for attempt in range(self.retry_config.max_attempts):
            attempt_start_time = time.time()
            try:
                logger.debug(f"Attempting {operation_name} (attempt {attempt + 1}/{self.retry_config.max_attempts})")
                result = func(*args, **kwargs)
                
                attempt_duration = time.time() - attempt_start_time
                total_duration = time.time() - operation_start_time
                
                logger.info(f"✅ {operation_name} succeeded on attempt {attempt + 1} (attempt: {attempt_duration:.2f}s, total: {total_duration:.2f}s)")
                return result
                
            except Exception as e:
                last_exception = e
                attempt_duration = time.time() - attempt_start_time
                
                # Log detailed error information
                error_details = {
                    'operation': operation_name,
                    'attempt': attempt + 1,
                    'max_attempts': self.retry_config.max_attempts,
                    'duration': attempt_duration,
                    'error_type': type(e).__name__,
                    'error_message': str(e),
                    'args': args,
                    'kwargs': kwargs
                }
                
                if attempt < self.retry_config.max_attempts - 1:
                    delay = min(
                        self.retry_config.base_delay * (self.retry_config.exponential_base ** attempt),
                        self.retry_config.max_delay
                    )
                    logger.warning(f"⚠️  {operation_name} failed on attempt {attempt + 1}/{self.retry_config.max_attempts}: {e}")
                    logger.debug(f"Error details: {error_details}")
                    logger.info(f"Retrying {operation_name} in {delay:.2f} seconds...")
                    time.sleep(delay)
                else:
                    logger.error(f"💥 {operation_name} failed on final attempt {attempt + 1}: {e}")
                    logger.debug(f"Final error details: {error_details}")
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(f"Full traceback:\n{traceback.format_exc()}")
        
        # All attempts failed
        total_duration = time.time() - operation_start_time
        error_msg = f"{operation_name} failed after {self.retry_config.max_attempts} attempts in {total_duration:.2f}s"
        if last_exception:
            error_msg += f": {last_exception}"
        
        logger.error(f"💥 Final failure: {error_msg}")
        raise ModelManagerError(error_msg)
    
    def _update_model_cache(self, force: bool = False) -> None:
        """
        Update the internal model cache.
        
        Args:
            force: Force cache update even if TTL hasn't expired
        """
        current_time = time.time()
        if not force and (current_time - self._last_cache_update) < self._cache_ttl:
            return
            
        try:
            # Get available models with architectures
            models_with_arch = self._with_retry("list_models_with_arch", list_models_with_arch)
            loaded_models = self._with_retry("list_loaded_models", list_loaded_models)
            
            # Update cache
            self._model_cache.clear()
            for model_key, architecture in models_with_arch.items():
                is_loaded = model_key in loaded_models
                self._model_cache[model_key] = ModelInfo(
                    model_key=model_key,
                    status=ModelStatus.LOADED if is_loaded else ModelStatus.AVAILABLE,
                    architecture=architecture,
                    is_loaded=is_loaded
                )
            
            self._last_cache_update = current_time
            logger.debug(f"Updated model cache with {len(self._model_cache)} models")
            
        except Exception as e:
            logger.error(f"Failed to update model cache: {e}")
            raise ModelManagerError(f"Failed to update model cache: {e}")
    
    def validate_lm_studio_connection(self) -> bool:
        """
        Validate that LM Studio is running and accessible.
        
        Returns:
            True if LM Studio is accessible, False otherwise
            
        Raises:
            LMStudioConnectionError: If connection validation fails
        """
        try:
            is_running = self._with_retry("check_lm_studio_connection", is_lm_studio_server_running)
            if not is_running:
                raise LMStudioConnectionError("LM Studio server is not running or not accessible")
            return True
            
        except ModelManagerError:
            raise
        except Exception as e:
            raise LMStudioConnectionError(f"Failed to validate LM Studio connection: {e}")
    
    def validate_model_availability(self, model_keys: List[str]) -> Dict[str, bool]:
        """
        Validate that specified models are available in LM Studio.
        
        Args:
            model_keys: List of model keys to validate
            
        Returns:
            Dictionary mapping model keys to availability status
            
        Raises:
            LMStudioConnectionError: If LM Studio connection fails
        """
        self.validate_lm_studio_connection()
        self._update_model_cache()
        
        result = {}
        for model_key in model_keys:
            if model_key in self._model_cache:
                result[model_key] = self._model_cache[model_key].status in [
                    ModelStatus.AVAILABLE, ModelStatus.LOADED
                ]
            else:
                result[model_key] = False
                
        return result
    
    def get_model_info(self, model_key: str) -> ModelInfo:
        """
        Get detailed information about a specific model.
        
        Args:
            model_key: The model key to get information for
            
        Returns:
            ModelInfo object with model details
            
        Raises:
            ModelNotFoundError: If the model is not found
        """
        self._update_model_cache()
        
        if model_key not in self._model_cache:
            raise ModelNotFoundError(f"Model '{model_key}' not found in available models")
            
        return self._model_cache[model_key]
    
    def list_available_models(self) -> List[ModelInfo]:
        """
        Get a list of all available models.
        
        Returns:
            List of ModelInfo objects for all available models
        """
        self._update_model_cache()
        return list(self._model_cache.values())
    
    def list_loaded_models(self) -> List[str]:
        """
        Get a list of currently loaded model keys.
        
        Returns:
            List of model keys for currently loaded models
        """
        self._update_model_cache()
        return [
            model_key for model_key, info in self._model_cache.items()
            if info.is_loaded
        ]
    
    def load_model_if_needed(self, model_key: str) -> bool:
        """
        Load a model if it's not already loaded with comprehensive error handling.
        
        Args:
            model_key: The model key to load
            
        Returns:
            True if model was loaded or already loaded, False otherwise
            
        Raises:
            ModelNotFoundError: If the model is not available
            ModelLoadError: If the model fails to load
        """
        load_start_time = time.time()
        logger.info(f"🔄 Loading model '{model_key}' if needed...")
        
        try:
            # Check if model exists
            model_info = self.get_model_info(model_key)
            logger.debug(f"Model info for '{model_key}': status={model_info.status}, loaded={model_info.is_loaded}")
            
            if model_info.is_loaded:
                logger.info(f"✅ Model '{model_key}' is already loaded")
                return True
            
            logger.info(f"📥 Loading model '{model_key}'...")
            self._with_retry("load_model", load_model, model_key)
            
            # Update cache to reflect the loaded model
            logger.debug("Updating model cache after load operation...")
            self._update_model_cache(force=True)
            
            # Verify the model was actually loaded
            updated_info = self.get_model_info(model_key)
            if not updated_info.is_loaded:
                error_msg = f"Model '{model_key}' load operation completed but model is not loaded"
                logger.error(f"💥 {error_msg}")
                raise ModelLoadError(error_msg)
            
            load_duration = time.time() - load_start_time
            logger.info(f"✅ Successfully loaded model '{model_key}' in {load_duration:.2f}s")
            return True
            
        except ModelNotFoundError:
            # Re-raise ModelNotFoundError as-is to maintain API compatibility
            load_duration = time.time() - load_start_time
            logger.error(f"💥 Model '{model_key}' not found after {load_duration:.2f}s")
            raise
        except ModelManagerError as e:
            load_duration = time.time() - load_start_time
            logger.error(f"💥 Failed to load model '{model_key}' after {load_duration:.2f}s: {e}")
            raise ModelLoadError(f"Failed to load model '{model_key}': {e}")
        except Exception as e:
            load_duration = time.time() - load_start_time
            logger.error(f"💥 Unexpected error loading model '{model_key}' after {load_duration:.2f}s: {e}")
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"Full traceback:\n{traceback.format_exc()}")
            raise ModelLoadError(f"Failed to load model '{model_key}': {e}")
    
    def unload_model(self, model_key: Optional[str] = None) -> bool:
        """
        Unload a specific model or the currently active model.
        
        Args:
            model_key: The model key to unload. If None, unloads the active model.
            
        Returns:
            True if model was unloaded successfully, False otherwise
        """
        try:
            self._with_retry("unload_model", unload_model, model_key)
            
            # Update cache to reflect the unloaded model
            self._update_model_cache(force=True)
            
            logger.info(f"Successfully unloaded model: {model_key or '[active model]'}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to unload model '{model_key or '[active model]'}': {e}")
            return False
    
    def switch_model(self, from_model: str, to_model: str) -> bool:
        """
        Switch from one model to another, handling unloading and loading.
        
        Args:
            from_model: The model key to unload (can be None to skip unloading)
            to_model: The model key to load
            
        Returns:
            True if switch was successful, False otherwise
            
        Raises:
            ModelNotFoundError: If the target model is not available
            ModelLoadError: If the target model fails to load
        """
        logger.info(f"Switching from model '{from_model}' to '{to_model}'")
        
        # Unload the current model if specified
        if from_model:
            try:
                self.unload_model(from_model)
            except Exception as e:
                logger.warning(f"Failed to unload model '{from_model}': {e}")
                # Continue with loading the new model even if unloading failed
        
        # Load the new model
        return self.load_model_if_needed(to_model)
    
    def query_model_with_validation(self, prompt: str, model_key: str, current: int = 0) -> Tuple[str, Dict[str, Any]]:
        """
        Query a model with validation and enhanced error handling.
        
        Args:
            prompt: The input prompt to send to the model
            model_key: The key of the model to query
            current: The current question index for logging purposes
            
        Returns:
            Tuple of (response, statistics)
            
        Raises:
            ModelNotFoundError: If the model is not available
            ModelManagerError: If the query fails
        """
        query_start_time = time.time()
        prompt_length = len(prompt)
        
        logger.debug(f"🤖 Querying model '{model_key}' (item {current}, prompt length: {prompt_length} chars)")
        
        try:
            # Ensure the model is loaded
            self.load_model_if_needed(model_key)
            
            # Execute query with retry logic
            response, stats = self._with_retry("query_model", query_model, prompt, model_key, current)
            
            query_duration = time.time() - query_start_time
            response_length = len(response) if response else 0
            
            # Log query statistics
            query_stats = {
                'model': model_key,
                'item': current,
                'prompt_length': prompt_length,
                'response_length': response_length,
                'query_duration': query_duration,
                'tokens_per_second': stats.get('tokens_per_second', 0) if stats else 0
            }
            
            logger.info(f"✅ Query completed for model '{model_key}' item {current}: "
                       f"{response_length} chars in {query_duration:.2f}s "
                       f"({stats.get('tokens_per_second', 0):.1f} tok/s)")
            logger.debug(f"Query stats: {query_stats}")
            
            return response, stats
            
        except ModelManagerError:
            # Re-raise model manager errors with additional context
            query_duration = time.time() - query_start_time
            logger.error(f"💥 Model query failed for '{model_key}' item {current} after {query_duration:.2f}s")
            raise
        except Exception as e:
            query_duration = time.time() - query_start_time
            logger.error(f"💥 Unexpected error querying model '{model_key}' item {current} after {query_duration:.2f}s: {e}")
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"Full traceback:\n{traceback.format_exc()}")
            raise ModelManagerError(f"Failed to query model '{model_key}': {e}")
    
    def cleanup_models(self, models_to_unload: List[str]) -> Dict[str, bool]:
        """
        Unload multiple models for resource cleanup.
        
        Args:
            models_to_unload: List of model keys to unload
            
        Returns:
            Dictionary mapping model keys to success status
        """
        results = {}
        
        for model_key in models_to_unload:
            try:
                success = self.unload_model(model_key)
                results[model_key] = success
            except Exception as e:
                logger.error(f"Failed to unload model '{model_key}' during cleanup: {e}")
                results[model_key] = False
                
        return results
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the model cache.
        
        Returns:
            Dictionary with cache statistics
        """
        return {
            "cached_models": len(self._model_cache),
            "loaded_models": len([m for m in self._model_cache.values() if m.is_loaded]),
            "last_update": self._last_cache_update,
            "cache_age_seconds": time.time() - self._last_cache_update,
            "cache_ttl": self._cache_ttl
        }