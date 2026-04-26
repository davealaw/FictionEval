"""
Configuration classes for the FictionEval benchmarking system.

This module defines the configuration dataclasses used throughout the benchmark
for generation, evaluation, and overall benchmarking settings.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import json
import os

DEFAULT_GENERATION_MAX_TOKENS = 5000


@dataclass
class GenerationConfig:
    """
    Configuration for story generation parameters.
    
    This class defines all parameters that control how stories are generated,
    including model sampling parameters, output constraints, and system prompts.
    
    Attributes:
        temperature (float): Controls randomness in generation (0.0-2.0).
            Higher values produce more creative but less coherent text.
        max_tokens (int): Maximum number of tokens to generate per story.
        top_p (float): Nucleus sampling parameter (0.0-1.0).
            Controls diversity by limiting token selection to top probability mass.
        top_k (int): Top-k sampling parameter. Limits selection to k most likely tokens.
            Set to 0 to disable top-k sampling.
        repeat_penalty (float): Penalty for repeating tokens (1.0 = no penalty).
            Values > 1.0 discourage repetition.
        system_prompt (str): System prompt that defines the assistant's role and behavior.
        adaptive_token_retry_enabled (bool): Retry once with a larger token budget when
            a response looks truncated by token pressure.
        adaptive_token_retry_factor (float): Multiplier applied to max_tokens for the
            adaptive retry.
        adaptive_token_retry_threshold (float): Completion/max_tokens ratio that counts
            as token-cap pressure.
        adaptive_token_retry_max_tokens (Optional[int]): Optional ceiling for the
            adaptive retry token budget.
        continue_on_missing_end (bool): Attempt a single continuation if END marker is missing.
        continuation_max_tokens (Optional[int]): Token limit for continuation requests (defaults to max_tokens).
        ending_repair_enabled (bool): Attempt one final ending-only repair when a long,
            otherwise usable story prefix fails with a truncation-like ending issue.
        ending_repair_min_words (int): Minimum cleaned story prefix length, in words,
            required before ending repair is allowed.
        ending_repair_max_tokens (Optional[int]): Optional ceiling for ending-repair
            requests. Defaults to a small derived budget.
    
    Example:
        >>> config = GenerationConfig(
        ...     temperature=0.8,
        ...     max_tokens=DEFAULT_GENERATION_MAX_TOKENS,
        ...     system_prompt="You are a creative storyteller..."
        ... )
    """
    temperature: float = 0.75
    max_tokens: int = DEFAULT_GENERATION_MAX_TOKENS
    top_p: float = 1.0
    top_k: int = 0
    repeat_penalty: float = 1.0
    system_prompt: str = "You are a helpful assistant who writes engaging and original short stories."
    adaptive_token_retry_enabled: bool = True
    adaptive_token_retry_factor: float = 1.5
    adaptive_token_retry_threshold: float = 0.9
    adaptive_token_retry_max_tokens: Optional[int] = None
    continue_on_missing_end: bool = True
    continuation_max_tokens: Optional[int] = None
    ending_repair_enabled: bool = True
    ending_repair_min_words: int = 500
    ending_repair_max_tokens: Optional[int] = None


@dataclass
class EvaluationConfig:
    """
    Configuration for story evaluation parameters.
    
    This class defines all parameters that control how stories are evaluated,
    including model parameters, evaluation criteria, scoring rubrics, and quality control settings.
    
    Attributes:
        temperature (float): Controls randomness in evaluation (typically 0.0 for consistency).
        max_tokens (int): Maximum tokens for evaluation responses.
        criteria (List[str]): List of evaluation criteria to assess.
            Common criteria: grammar, engagement, originality, character, plot, dialogue, setting, theme.
        system_prompt (str): System prompt that defines the evaluator's role and standards.
        quality_control_config (Optional[Dict[str, Any]]): Quality control configuration for evaluation reliability.
            If None, uses default quality control settings. Set to False to disable quality control.
    
    The evaluation system supports flexible criteria and automatically generates
    appropriate prompts based on the specified criteria list. Quality control
    enhances reliability by analyzing stop reasons and implementing retry logic.
    
    Example:
        >>> config = EvaluationConfig(
        ...     temperature=0.0,
        ...     criteria=["grammar", "engagement", "originality"],
        ...     system_prompt="You are a literary critic...",
        ...     quality_control_config={
        ...         "enabled": True,
        ...         "retry_policy": {"max_retries": 2}
        ...     }
        ... )
    """
    temperature: float = 0.0
    max_tokens: int = 512
    criteria: List[str] = field(default_factory=lambda: ["grammar", "engagement", "originality", "character"])
    system_prompt: str = "You are a meticulous literary critic who evaluates stories based on a strict rubric."
    quality_control_config: Optional[Dict[str, Any]] = field(default_factory=lambda: None)
    
    def __post_init__(self):
        """Validate evaluation configuration parameters after initialization."""
        # Validate temperature
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError(f"Temperature must be between 0.0 and 2.0, got {self.temperature}")
        
        # Validate max_tokens
        if self.max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {self.max_tokens}")
        
        # Validate criteria
        if not self.criteria:
            raise ValueError("At least one evaluation criterion must be specified")
        
        # Validate system_prompt
        if not self.system_prompt or not self.system_prompt.strip():
            raise ValueError("system_prompt cannot be empty")
        
        # Validate and set default quality control config if needed
        if self.quality_control_config is None:
            self.quality_control_config = self._get_default_quality_control_config()
        elif self.quality_control_config is not False:
            # Validate quality control config if provided
            self._validate_quality_control_config(self.quality_control_config)
    
    def _get_default_quality_control_config(self) -> Dict[str, Any]:
        """
        Get default quality control configuration with sensible defaults.
        
        Returns:
            Dictionary with default quality control settings
        """
        return {
            "enabled": True,
            "stop_reason_thresholds": {
                "length": 0.8,
                "max_tokens": 0.8,
                "error": 0.9,
                "timeout": 0.9,
                "interrupted": 0.8,
                "stop": 0.1,
                "eos": 0.1,
                "end_of_text": 0.1
            },
            "retry_policy": {
                "max_retries": 2,
                "retry_on_incomplete": True,
                "retry_on_unreliable": True,
                "retry_with_increased_tokens": True,
                "token_increase_factor": 1.5,
                "retry_delay": 1.0,
                "temperature_adjustment": -0.1
            },
            "auto_adjust_parameters": False,
            "quality_reporting": True,
            "min_confidence_threshold": 0.7
        }
    
    def _validate_quality_control_config(self, config: Dict[str, Any]) -> None:
        """
        Validate quality control configuration parameters.
        
        Args:
            config: Quality control configuration dictionary or QualityControlConfig object
            
        Raises:
            ValueError: If configuration parameters are invalid
        """
        # Handle QualityControlConfig objects by validating them can be converted to dicts
        if hasattr(config, 'to_dict') and callable(getattr(config, 'to_dict')):
            # Validate by converting to dict temporarily, but keep the original object
            dict_config = config.to_dict()
            config = dict_config  # Use dict version for validation below
        elif not isinstance(config, dict):
            raise ValueError("quality_control_config must be a dictionary, QualityControlConfig object, or None/False")
        
        # Validate enabled flag
        if "enabled" in config and not isinstance(config["enabled"], bool):
            raise ValueError("quality_control_config.enabled must be a boolean")
        
        # Validate stop reason thresholds
        if "stop_reason_thresholds" in config:
            thresholds = config["stop_reason_thresholds"]
            if not isinstance(thresholds, dict):
                raise ValueError("stop_reason_thresholds must be a dictionary")
            
            for stop_reason, threshold in thresholds.items():
                if not isinstance(threshold, (int, float)):
                    raise ValueError(f"Threshold for '{stop_reason}' must be a number")
                if not 0.0 <= threshold <= 1.0:
                    raise ValueError(f"Threshold for '{stop_reason}' must be between 0.0 and 1.0, got {threshold}")
        
        # Validate retry policy
        if "retry_policy" in config:
            retry_policy = config["retry_policy"]
            if not isinstance(retry_policy, dict):
                raise ValueError("retry_policy must be a dictionary")
            
            # Validate max_retries
            if "max_retries" in retry_policy:
                max_retries = retry_policy["max_retries"]
                if not isinstance(max_retries, int) or max_retries < 0:
                    raise ValueError("retry_policy.max_retries must be a non-negative integer")
            
            # Validate boolean flags
            bool_flags = ["retry_on_incomplete", "retry_on_unreliable", "retry_with_increased_tokens"]
            for flag in bool_flags:
                if flag in retry_policy and not isinstance(retry_policy[flag], bool):
                    raise ValueError(f"retry_policy.{flag} must be a boolean")
            
            # Validate numeric parameters
            if "token_increase_factor" in retry_policy:
                factor = retry_policy["token_increase_factor"]
                if not isinstance(factor, (int, float)) or factor <= 0:
                    raise ValueError("retry_policy.token_increase_factor must be a positive number")
            
            if "retry_delay" in retry_policy:
                delay = retry_policy["retry_delay"]
                if not isinstance(delay, (int, float)) or delay < 0:
                    raise ValueError("retry_policy.retry_delay must be a non-negative number")
            
            if "temperature_adjustment" in retry_policy:
                adjustment = retry_policy["temperature_adjustment"]
                if not isinstance(adjustment, (int, float)):
                    raise ValueError("retry_policy.temperature_adjustment must be a number")
        
        # Validate other boolean flags
        bool_flags = ["auto_adjust_parameters", "quality_reporting"]
        for flag in bool_flags:
            if flag in config and not isinstance(config[flag], bool):
                raise ValueError(f"quality_control_config.{flag} must be a boolean")
        
        # Validate min_confidence_threshold
        if "min_confidence_threshold" in config:
            threshold = config["min_confidence_threshold"]
            if not isinstance(threshold, (int, float)):
                raise ValueError("min_confidence_threshold must be a number")
            if not 0.0 <= threshold <= 1.0:
                raise ValueError(f"min_confidence_threshold must be between 0.0 and 1.0, got {threshold}")
    
    def get_quality_control_enabled(self) -> bool:
        """
        Check if quality control is enabled.
        
        Returns:
            True if quality control is enabled, False otherwise
        """
        if self.quality_control_config is False:
            return False
        if isinstance(self.quality_control_config, dict):
            return self.quality_control_config.get("enabled", True)
        return True
    
    def get_quality_control_config_dict(self) -> Optional[Dict[str, Any]]:
        """
        Get the quality control configuration as a dictionary.
        
        Returns:
            Quality control configuration dictionary, or None if disabled
        """
        if self.quality_control_config is False:
            return None
        return self.quality_control_config
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to dictionary for serialization.
        
        Returns:
            Dictionary representation of the configuration
        """
        result = {}
        for key, value in self.__dict__.items():
            if key == 'quality_control_config' and hasattr(value, 'to_dict'):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result
    
    @classmethod
    def from_dict(cls, config_data: Dict[str, Any]) -> 'EvaluationConfig':
        """
        Create configuration from a dictionary.
        
        Args:
            config_data: Dictionary with configuration data
            
        Returns:
            EvaluationConfig instance
        """
        config_data = config_data.copy()
        
        # Handle quality control config if it's a dict
        if 'quality_control_config' in config_data:
            qc_config = config_data['quality_control_config']
            if isinstance(qc_config, dict) and qc_config is not False:
                from pipeline.quality_control import QualityControlConfig
                config_data['quality_control_config'] = QualityControlConfig.from_dict(qc_config)
        
        return cls(**config_data)


@dataclass
class PipelineConfig:
    """
    Main configuration class for the entire pipeline.
    
    This class combines all configuration aspects for the story generation and
    evaluation pipeline, including model specifications, file paths, operational
    settings, and nested generation/evaluation configurations.
    
    Attributes:
        generator_model (str): Model key for story generation (e.g., "llama-3.2-3b").
        evaluator_model (str): Model key for story evaluation (e.g., "qwen2.5-7b").
        prompts_file (str): Path to JSONL file containing story prompts.
        generator_backend (str): Backend for generator ("lmstudio" or "cloud").
        generator_api_url (str): API URL for cloud generator.
        generator_api_key (str): API key for cloud generator.
        evaluator_backend (str): Backend for evaluator ("lmstudio" or "cloud").
        evaluator_api_url (str): API URL for cloud evaluator.
        evaluator_api_key (str): API key for cloud evaluator.
        cloud_timeout (int): Timeout for cloud API requests in seconds.
        cloud_max_retries (int): Max retries for cloud rate limits.
        cloud_retry_delay (float): Base retry delay for cloud requests.
        output_dir (str): Directory for output files and logs.
        generation (GenerationConfig): Configuration for story generation.
        evaluation (EvaluationConfig): Configuration for story evaluation.
        auto_load_models (bool): Whether to automatically load/switch models.
        cleanup_models (bool): Whether to unload models after pipeline completion.
        verbose (bool): Enable verbose logging output.
        log_level (str): Logging level (DEBUG, INFO, WARNING, ERROR).
        enable_progress_bars (bool): Show progress bars during processing.
        retry_failed_operations (bool): Enable retry logic for failed operations.
        max_retries (int): Maximum number of retry attempts.
        retry_delay (float): Base delay between retries in seconds.
    
    The configuration supports hierarchical loading from JSON files with
    command-line overrides and provides methods for serialization and merging.
    
    Example:
        >>> config = PipelineConfig(
        ...     generator_model="llama-3.2-3b",
        ...     evaluator_model="qwen2.5-7b",
        ...     prompts_file="prompts.jsonl",
        ...     verbose=True
        ... )
        >>> config.save_to_file("my_config.json")
    """
    generator_model: str
    evaluator_model: str
    prompts_file: str
    generator_backend: str = "lmstudio"
    generator_api_url: str = ""
    generator_api_key: str = ""
    evaluator_backend: str = "lmstudio"
    evaluator_api_url: str = ""
    evaluator_api_key: str = ""
    cloud_timeout: int = 120
    cloud_max_retries: int = 3
    cloud_retry_delay: float = 1.0
    output_dir: str = "output"
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    auto_load_models: bool = True
    cleanup_models: bool = False
    verbose: bool = False
    log_level: str = "INFO"  # DEBUG, INFO, WARNING, ERROR
    enable_progress_bars: bool = True
    retry_failed_operations: bool = True
    max_retries: int = 3
    retry_delay: float = 1.0
    
    @classmethod
    def from_file(cls, config_path: str) -> 'PipelineConfig':
        """Load configuration from a JSON file."""
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            config_data = json.load(f)
        
        return cls.from_dict(config_data)
    
    @classmethod
    def from_dict(cls, config_data: Dict[str, Any]) -> 'PipelineConfig':
        """Create configuration from a dictionary."""
        # Make a copy to avoid modifying the original
        config_data = config_data.copy()
        
        # Extract nested configs
        generation_data = config_data.pop('generation', {})
        evaluation_data = config_data.pop('evaluation', {})
        
        # Create nested config objects
        generation_config = GenerationConfig(**generation_data)
        evaluation_config = EvaluationConfig(**evaluation_data)
        
        # Create main config
        return cls(
            generation=generation_config,
            evaluation=evaluation_config,
            **config_data
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary for serialization."""
        result = {}
        for key, value in self.__dict__.items():
            if isinstance(value, (GenerationConfig, EvaluationConfig)):
                result[key] = value.__dict__
            else:
                result[key] = value
        return result
    
    def save_to_file(self, config_path: str) -> None:
        """Save configuration to a JSON file."""
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        with open(config_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


def load_default_config() -> PipelineConfig:
    """Load the default configuration from default_config.json."""
    default_config_path = os.path.join(os.path.dirname(__file__), 'default_config.json')
    
    if os.path.exists(default_config_path):
        return PipelineConfig.from_file(default_config_path)
    else:
        # Return hardcoded defaults if file doesn't exist
        return PipelineConfig(
            generator_model="",
            evaluator_model="",
            prompts_file=""
        )


def merge_configs(base_config: PipelineConfig, override_config: Dict[str, Any]) -> PipelineConfig:
    """Merge configuration with command-line overrides."""
    config_dict = base_config.to_dict()
    
    # Handle nested config updates
    for key, value in override_config.items():
        if key in ['generation', 'evaluation'] and isinstance(value, dict):
            config_dict[key].update(value)
        else:
            config_dict[key] = value
    
    return PipelineConfig.from_dict(config_dict)
