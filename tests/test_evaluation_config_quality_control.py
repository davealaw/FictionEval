"""
Unit tests for EvaluationConfig quality control functionality.

This module tests the quality control configuration features of EvaluationConfig,
including validation, default handling, and integration with the pipeline configuration system.
"""

import pytest
import json
import tempfile
import os
from config.pipeline_config import EvaluationConfig, PipelineConfig


class TestEvaluationConfigQualityControl:
    """Test suite for EvaluationConfig quality control features."""
    
    def test_default_quality_control_config(self):
        """Test that default quality control configuration is properly set."""
        config = EvaluationConfig()
        
        # Should have default quality control config
        assert config.quality_control_config is not None
        assert isinstance(config.quality_control_config, dict)
        
        # Check default values
        qc_config = config.quality_control_config
        assert qc_config["enabled"] is True
        assert qc_config["auto_adjust_parameters"] is False
        assert qc_config["quality_reporting"] is True
        assert qc_config["min_confidence_threshold"] == 0.7
        
        # Check stop reason thresholds
        thresholds = qc_config["stop_reason_thresholds"]
        assert thresholds["length"] == 0.8
        assert thresholds["error"] == 0.9
        assert thresholds["stop"] == 0.1
        
        # Check retry policy
        retry_policy = qc_config["retry_policy"]
        assert retry_policy["max_retries"] == 2
        assert retry_policy["retry_on_incomplete"] is True
        assert retry_policy["retry_on_unreliable"] is True
        assert retry_policy["token_increase_factor"] == 1.5
    
    def test_custom_quality_control_config(self):
        """Test that custom quality control configuration is properly validated."""
        custom_config = {
            "enabled": False,
            "min_confidence_threshold": 0.8,
            "retry_policy": {
                "max_retries": 3,
                "retry_on_incomplete": False
            }
        }
        
        config = EvaluationConfig(quality_control_config=custom_config)
        
        assert config.quality_control_config["enabled"] is False
        assert config.quality_control_config["min_confidence_threshold"] == 0.8
        assert config.quality_control_config["retry_policy"]["max_retries"] == 3
        assert config.quality_control_config["retry_policy"]["retry_on_incomplete"] is False
    
    def test_disabled_quality_control(self):
        """Test that quality control can be completely disabled."""
        config = EvaluationConfig(quality_control_config=False)
        
        assert config.quality_control_config is False
        assert config.get_quality_control_enabled() is False
        assert config.get_quality_control_config_dict() is None
    
    def test_quality_control_enabled_check(self):
        """Test the get_quality_control_enabled method."""
        # Default config should be enabled
        config1 = EvaluationConfig()
        assert config1.get_quality_control_enabled() is True
        
        # Explicitly disabled
        config2 = EvaluationConfig(quality_control_config=False)
        assert config2.get_quality_control_enabled() is False
        
        # Disabled via config dict
        config3 = EvaluationConfig(quality_control_config={"enabled": False})
        assert config3.get_quality_control_enabled() is False
        
        # Enabled via config dict
        config4 = EvaluationConfig(quality_control_config={"enabled": True})
        assert config4.get_quality_control_enabled() is True
    
    def test_basic_parameter_validation(self):
        """Test validation of basic EvaluationConfig parameters."""
        # Valid config should not raise
        EvaluationConfig(
            temperature=0.5,
            max_tokens=1000,
            criteria=["grammar", "style"],
            system_prompt="Test prompt"
        )
        
        # Invalid temperature
        with pytest.raises(ValueError, match="Temperature must be between 0.0 and 2.0"):
            EvaluationConfig(temperature=-0.1)
        
        with pytest.raises(ValueError, match="Temperature must be between 0.0 and 2.0"):
            EvaluationConfig(temperature=2.1)
        
        # Invalid max_tokens
        with pytest.raises(ValueError, match="max_tokens must be positive"):
            EvaluationConfig(max_tokens=0)
        
        with pytest.raises(ValueError, match="max_tokens must be positive"):
            EvaluationConfig(max_tokens=-100)
        
        # Empty criteria
        with pytest.raises(ValueError, match="At least one evaluation criterion must be specified"):
            EvaluationConfig(criteria=[])
        
        # Empty system prompt
        with pytest.raises(ValueError, match="system_prompt cannot be empty"):
            EvaluationConfig(system_prompt="")
        
        with pytest.raises(ValueError, match="system_prompt cannot be empty"):
            EvaluationConfig(system_prompt="   ")
    
    def test_quality_control_config_validation(self):
        """Test validation of quality control configuration parameters."""
        # Invalid config type
        with pytest.raises(ValueError, match="quality_control_config must be a dictionary"):
            EvaluationConfig(quality_control_config="invalid")
        
        # Invalid enabled flag
        with pytest.raises(ValueError, match="quality_control_config.enabled must be a boolean"):
            EvaluationConfig(quality_control_config={"enabled": "yes"})
        
        # Invalid stop reason thresholds
        with pytest.raises(ValueError, match="stop_reason_thresholds must be a dictionary"):
            EvaluationConfig(quality_control_config={"stop_reason_thresholds": "invalid"})
        
        # Invalid threshold value type
        with pytest.raises(ValueError, match="Threshold for 'length' must be a number"):
            EvaluationConfig(quality_control_config={
                "stop_reason_thresholds": {"length": "high"}
            })
        
        # Invalid threshold value range
        with pytest.raises(ValueError, match="Threshold for 'length' must be between 0.0 and 1.0"):
            EvaluationConfig(quality_control_config={
                "stop_reason_thresholds": {"length": 1.5}
            })
        
        with pytest.raises(ValueError, match="Threshold for 'error' must be between 0.0 and 1.0"):
            EvaluationConfig(quality_control_config={
                "stop_reason_thresholds": {"error": -0.1}
            })
    
    def test_retry_policy_validation(self):
        """Test validation of retry policy configuration."""
        # Invalid retry policy type
        with pytest.raises(ValueError, match="retry_policy must be a dictionary"):
            EvaluationConfig(quality_control_config={"retry_policy": "invalid"})
        
        # Invalid max_retries
        with pytest.raises(ValueError, match="retry_policy.max_retries must be a non-negative integer"):
            EvaluationConfig(quality_control_config={
                "retry_policy": {"max_retries": -1}
            })
        
        with pytest.raises(ValueError, match="retry_policy.max_retries must be a non-negative integer"):
            EvaluationConfig(quality_control_config={
                "retry_policy": {"max_retries": "two"}
            })
        
        # Invalid boolean flags
        with pytest.raises(ValueError, match="retry_policy.retry_on_incomplete must be a boolean"):
            EvaluationConfig(quality_control_config={
                "retry_policy": {"retry_on_incomplete": "yes"}
            })
        
        # Invalid token increase factor
        with pytest.raises(ValueError, match="retry_policy.token_increase_factor must be a positive number"):
            EvaluationConfig(quality_control_config={
                "retry_policy": {"token_increase_factor": 0}
            })
        
        with pytest.raises(ValueError, match="retry_policy.token_increase_factor must be a positive number"):
            EvaluationConfig(quality_control_config={
                "retry_policy": {"token_increase_factor": "1.5"}
            })
        
        # Invalid retry delay
        with pytest.raises(ValueError, match="retry_policy.retry_delay must be a non-negative number"):
            EvaluationConfig(quality_control_config={
                "retry_policy": {"retry_delay": -1.0}
            })
        
        # Invalid temperature adjustment
        with pytest.raises(ValueError, match="retry_policy.temperature_adjustment must be a number"):
            EvaluationConfig(quality_control_config={
                "retry_policy": {"temperature_adjustment": "low"}
            })
    
    def test_other_quality_control_flags_validation(self):
        """Test validation of other quality control boolean flags."""
        # Invalid auto_adjust_parameters
        with pytest.raises(ValueError, match="quality_control_config.auto_adjust_parameters must be a boolean"):
            EvaluationConfig(quality_control_config={"auto_adjust_parameters": "yes"})
        
        # Invalid quality_reporting
        with pytest.raises(ValueError, match="quality_control_config.quality_reporting must be a boolean"):
            EvaluationConfig(quality_control_config={"quality_reporting": 1})
        
        # Invalid min_confidence_threshold type
        with pytest.raises(ValueError, match="min_confidence_threshold must be a number"):
            EvaluationConfig(quality_control_config={"min_confidence_threshold": "high"})
        
        # Invalid min_confidence_threshold range
        with pytest.raises(ValueError, match="min_confidence_threshold must be between 0.0 and 1.0"):
            EvaluationConfig(quality_control_config={"min_confidence_threshold": 1.5})
        
        with pytest.raises(ValueError, match="min_confidence_threshold must be between 0.0 and 1.0"):
            EvaluationConfig(quality_control_config={"min_confidence_threshold": -0.1})
    
    def test_valid_quality_control_configurations(self):
        """Test various valid quality control configurations."""
        # Minimal valid config
        config1 = EvaluationConfig(quality_control_config={"enabled": True})
        assert config1.quality_control_config["enabled"] is True
        
        # Complete custom config
        custom_config = {
            "enabled": True,
            "stop_reason_thresholds": {
                "length": 0.9,
                "error": 0.95,
                "stop": 0.05
            },
            "retry_policy": {
                "max_retries": 1,
                "retry_on_incomplete": False,
                "retry_on_unreliable": True,
                "retry_with_increased_tokens": False,
                "token_increase_factor": 2.0,
                "retry_delay": 0.5,
                "temperature_adjustment": 0.1
            },
            "auto_adjust_parameters": True,
            "quality_reporting": False,
            "min_confidence_threshold": 0.8
        }
        
        config2 = EvaluationConfig(quality_control_config=custom_config)
        assert config2.quality_control_config == custom_config
        
        # Edge case values
        edge_config = {
            "stop_reason_thresholds": {"test": 0.0},  # Minimum threshold
            "retry_policy": {
                "max_retries": 0,  # No retries
                "token_increase_factor": 0.1,  # Very small factor
                "retry_delay": 0.0,  # No delay
                "temperature_adjustment": -2.0  # Large negative adjustment
            },
            "min_confidence_threshold": 1.0  # Maximum threshold
        }
        
        config3 = EvaluationConfig(quality_control_config=edge_config)
        assert config3.quality_control_config["min_confidence_threshold"] == 1.0


class TestPipelineConfigQualityControlIntegration:
    """Test integration of quality control with PipelineConfig."""
    
    def test_pipeline_config_with_quality_control(self):
        """Test that PipelineConfig properly handles quality control in EvaluationConfig."""
        config_dict = {
            "generator_model": "test-gen",
            "evaluator_model": "test-eval",
            "prompts_file": "test.jsonl",
            "evaluation": {
                "temperature": 0.1,
                "max_tokens": 800,
                "quality_control_config": {
                    "enabled": True,
                    "min_confidence_threshold": 0.8,
                    "retry_policy": {
                        "max_retries": 1
                    }
                }
            }
        }
        
        pipeline_config = PipelineConfig.from_dict(config_dict)
        
        # Check that evaluation config has quality control
        eval_config = pipeline_config.evaluation
        assert eval_config.temperature == 0.1
        assert eval_config.max_tokens == 800
        assert eval_config.get_quality_control_enabled() is True
        assert eval_config.quality_control_config["min_confidence_threshold"] == 0.8
        assert eval_config.quality_control_config["retry_policy"]["max_retries"] == 1
    
    def test_pipeline_config_serialization_with_quality_control(self):
        """Test that PipelineConfig properly serializes quality control configuration."""
        # Create config with custom quality control
        pipeline_config = PipelineConfig(
            generator_model="test-gen",
            evaluator_model="test-eval",
            prompts_file="test.jsonl",
            evaluation=EvaluationConfig(
                quality_control_config={
                    "enabled": False,
                    "min_confidence_threshold": 0.9
                }
            )
        )
        
        # Convert to dict and back
        config_dict = pipeline_config.to_dict()
        restored_config = PipelineConfig.from_dict(config_dict)
        
        # Check that quality control settings are preserved
        assert restored_config.evaluation.get_quality_control_enabled() is False
        assert restored_config.evaluation.quality_control_config["min_confidence_threshold"] == 0.9
    
    def test_pipeline_config_file_operations_with_quality_control(self):
        """Test loading and saving PipelineConfig with quality control to files."""
        config_data = {
            "generator_model": "test-gen",
            "evaluator_model": "test-eval",
            "prompts_file": "test.jsonl",
            "evaluation": {
                "quality_control_config": {
                    "enabled": True,
                    "retry_policy": {
                        "max_retries": 3,
                        "token_increase_factor": 2.0
                    }
                }
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(config_data, f)
            temp_file = f.name
        
        try:
            # Load from file
            loaded_config = PipelineConfig.from_file(temp_file)
            
            # Check quality control settings
            assert loaded_config.evaluation.get_quality_control_enabled() is True
            assert loaded_config.evaluation.quality_control_config["retry_policy"]["max_retries"] == 3
            assert loaded_config.evaluation.quality_control_config["retry_policy"]["token_increase_factor"] == 2.0
            
            # Save to another file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f2:
                temp_file2 = f2.name
            
            loaded_config.save_to_file(temp_file2)
            
            # Load the saved file and verify
            reloaded_config = PipelineConfig.from_file(temp_file2)
            assert reloaded_config.evaluation.get_quality_control_enabled() is True
            assert reloaded_config.evaluation.quality_control_config["retry_policy"]["max_retries"] == 3
            
        finally:
            # Clean up temp files
            if os.path.exists(temp_file):
                os.unlink(temp_file)
            if os.path.exists(temp_file2):
                os.unlink(temp_file2)
    
    def test_pipeline_config_disabled_quality_control(self):
        """Test PipelineConfig with disabled quality control."""
        config_dict = {
            "generator_model": "test-gen",
            "evaluator_model": "test-eval",
            "prompts_file": "test.jsonl",
            "evaluation": {
                "quality_control_config": False
            }
        }
        
        pipeline_config = PipelineConfig.from_dict(config_dict)
        
        # Check that quality control is disabled
        assert pipeline_config.evaluation.get_quality_control_enabled() is False
        assert pipeline_config.evaluation.get_quality_control_config_dict() is None
    
    def test_pipeline_config_default_quality_control(self):
        """Test that PipelineConfig uses default quality control when not specified."""
        config_dict = {
            "generator_model": "test-gen",
            "evaluator_model": "test-eval",
            "prompts_file": "test.jsonl",
            "evaluation": {
                "temperature": 0.0
                # No quality_control_config specified
            }
        }
        
        pipeline_config = PipelineConfig.from_dict(config_dict)
        
        # Should have default quality control
        assert pipeline_config.evaluation.get_quality_control_enabled() is True
        qc_config = pipeline_config.evaluation.quality_control_config
        assert qc_config["enabled"] is True
        assert qc_config["min_confidence_threshold"] == 0.7
        assert qc_config["retry_policy"]["max_retries"] == 2


class TestQualityControlConfigExamples:
    """Test realistic quality control configuration examples."""
    
    def test_basic_quality_control_example(self):
        """Test basic quality control configuration example."""
        config = EvaluationConfig(
            quality_control_config={
                "enabled": True,
                "min_confidence_threshold": 0.7,
                "retry_policy": {
                    "max_retries": 2,
                    "retry_on_incomplete": True,
                    "retry_on_unreliable": True
                }
            }
        )
        
        assert config.get_quality_control_enabled() is True
        assert config.quality_control_config["min_confidence_threshold"] == 0.7
        assert config.quality_control_config["retry_policy"]["max_retries"] == 2
    
    def test_advanced_quality_control_example(self):
        """Test advanced quality control configuration example."""
        config = EvaluationConfig(
            quality_control_config={
                "enabled": True,
                "auto_adjust_parameters": True,
                "stop_reason_thresholds": {
                    "length": 0.8,
                    "error": 0.9
                },
                "retry_policy": {
                    "max_retries": 3,
                    "retry_with_increased_tokens": True,
                    "token_increase_factor": 1.5
                },
                "quality_reporting": True,
                "min_confidence_threshold": 0.8
            }
        )
        
        assert config.get_quality_control_enabled() is True
        assert config.quality_control_config["auto_adjust_parameters"] is True
        assert config.quality_control_config["stop_reason_thresholds"]["length"] == 0.8
        assert config.quality_control_config["retry_policy"]["token_increase_factor"] == 1.5
    
    def test_conservative_quality_control_example(self):
        """Test conservative quality control configuration (minimal retries)."""
        config = EvaluationConfig(
            quality_control_config={
                "enabled": True,
                "retry_policy": {
                    "max_retries": 1,
                    "retry_on_incomplete": True,
                    "retry_on_unreliable": False,
                    "retry_delay": 0.5
                },
                "min_confidence_threshold": 0.9
            }
        )
        
        assert config.get_quality_control_enabled() is True
        assert config.quality_control_config["retry_policy"]["max_retries"] == 1
        assert config.quality_control_config["retry_policy"]["retry_on_unreliable"] is False
        assert config.quality_control_config["min_confidence_threshold"] == 0.9
    
    def test_aggressive_quality_control_example(self):
        """Test aggressive quality control configuration (many retries, auto-adjust)."""
        config = EvaluationConfig(
            quality_control_config={
                "enabled": True,
                "auto_adjust_parameters": True,
                "retry_policy": {
                    "max_retries": 5,
                    "retry_on_incomplete": True,
                    "retry_on_unreliable": True,
                    "retry_with_increased_tokens": True,
                    "token_increase_factor": 2.0,
                    "temperature_adjustment": -0.2
                },
                "min_confidence_threshold": 0.6
            }
        )
        
        assert config.get_quality_control_enabled() is True
        assert config.quality_control_config["auto_adjust_parameters"] is True
        assert config.quality_control_config["retry_policy"]["max_retries"] == 5
        assert config.quality_control_config["retry_policy"]["token_increase_factor"] == 2.0
        assert config.quality_control_config["min_confidence_threshold"] == 0.6


if __name__ == "__main__":
    pytest.main([__file__])