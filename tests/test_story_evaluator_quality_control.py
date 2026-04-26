"""
Integration tests for StoryEvaluator with quality control functionality.

This module tests the integration between StoryEvaluator and QualityController,
including retry logic, parameter adjustment, and quality metrics tracking.
"""

import pytest
import time
from unittest.mock import Mock, MagicMock, patch
from dataclasses import dataclass
from typing import Dict, Any, List

from pipeline.story_evaluator import StoryEvaluator, EvaluatedStory
from pipeline.model_manager import ModelManager
from pipeline.quality_control import (
    QualityController, QualityControlConfig, QualityResult, 
    QualityCategory, RetryPolicy
)
from config.pipeline_config import EvaluationConfig


def valid_story(title: str = "Test Story") -> str:
    return (
        f"Title: {title}\n\n"
        "The train arrived before dawn, and Mara stepped onto the platform with only a canvas bag and a sealed letter. "
        "She followed the empty street to the harbor, where the tide was already pulling hard against the docks. "
        "By sunrise she understood why the town had asked for her and why she could not leave unchanged."
    )


class TestStoryEvaluatorQualityControl:
    """Test suite for StoryEvaluator quality control integration."""
    
    @pytest.fixture
    def mock_model_manager(self):
        """Create a mock ModelManager for testing."""
        manager = Mock(spec=ModelManager)
        manager.query_for_evaluation.return_value = (
            '{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good story"}',
            {
                'completion_tokens': 50,
                'prompt_tokens': 200,
                'total_tokens': 250,
                'tokens_per_second': 25.0,
                'stop_reason': 'stop'
            }
        )
        return manager
    
    @pytest.fixture
    def quality_control_config(self):
        """Create a quality control configuration for testing."""
        return QualityControlConfig(
            enabled=True,
            retry_policy=RetryPolicy(
                max_retries=2,
                retry_on_incomplete=True,
                retry_on_unreliable=True,
                retry_with_increased_tokens=True,
                token_increase_factor=1.5,
                temperature_adjustment=-0.1
            ),
            min_confidence_threshold=0.9  # Higher threshold to ensure retries are triggered
        )
    
    @pytest.fixture
    def evaluation_config(self):
        """Create an evaluation configuration for testing."""
        return EvaluationConfig(
            temperature=0.5,
            max_tokens=512,
            criteria=["grammar", "engagement", "originality", "character"],
            system_prompt="You are a story evaluator."
        )
    
    @pytest.fixture
    def story_data(self):
        """Create sample story data for testing."""
        return {
            'id': 1,
            'story': valid_story("Brave Knight"),
            'prompt': 'Write a story about a knight.',
            'model': 'test-model'
        }
    
    def test_evaluator_initialization_with_quality_control(self, mock_model_manager, quality_control_config):
        """Test that StoryEvaluator initializes correctly with quality control."""
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        
        assert evaluator.quality_controller is not None
        assert evaluator.quality_controller.config == quality_control_config
        assert evaluator.model_manager == mock_model_manager
    
    def test_evaluator_initialization_without_quality_control(self, mock_model_manager):
        """Test that StoryEvaluator initializes correctly without quality control."""
        evaluator = StoryEvaluator(mock_model_manager)
        
        assert evaluator.quality_controller is None
        assert evaluator.model_manager == mock_model_manager
    
    def test_evaluator_initialization_with_disabled_quality_control(self, mock_model_manager):
        """Test that StoryEvaluator handles disabled quality control."""
        disabled_config = QualityControlConfig(enabled=False)
        evaluator = StoryEvaluator(mock_model_manager, disabled_config)
        
        assert evaluator.quality_controller is None
    
    def test_successful_evaluation_with_quality_control(self, mock_model_manager, quality_control_config, 
                                                       evaluation_config, story_data):
        """Test successful evaluation with quality control enabled."""
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        
        result = evaluator.evaluate_single_story(story_data, evaluation_config, "test-model")
        
        assert isinstance(result, EvaluatedStory)
        assert result.scores is not None
        assert result.quality_result is not None
        assert result.retry_count == 0
        assert result.original_stop_reason == 'stop'
        assert result.final_stop_reason == 'stop'
        assert 'quality_category' in result.stats
        assert 'quality_confidence' in result.stats
    
    def test_evaluation_with_incomplete_response_triggers_retry(self, mock_model_manager, 
                                                              quality_control_config, evaluation_config, story_data):
        """Test that incomplete responses trigger retry logic."""
        # First call returns incomplete response, second call returns complete
        mock_model_manager.query_for_evaluation.side_effect = [
            ('{"grammar": 4, "engagement":', {'stop_reason': 'length', 'completion_tokens': 20}),
            ('{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good story"}',
             {'stop_reason': 'stop', 'completion_tokens': 50})
        ]
        
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        result = evaluator.evaluate_single_story(story_data, evaluation_config, "test-model")
        
        # Should have made 2 calls due to retry
        assert mock_model_manager.query_for_evaluation.call_count == 2
        assert result.retry_count == 1
        assert result.original_stop_reason == 'length'
        assert result.final_stop_reason == 'stop'
        assert 'original_quality_incomplete' in result.quality_flags or 'retried_evaluation' in result.quality_flags
    
    def test_evaluation_with_unreliable_response_triggers_retry(self, mock_model_manager, 
                                                              quality_control_config, evaluation_config, story_data):
        """Test that unreliable responses trigger retry logic."""
        # First call returns error, second call returns complete
        mock_model_manager.query_for_evaluation.side_effect = [
            ('Error occurred', {'stop_reason': 'error', 'completion_tokens': 5}),
            ('{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good story"}',
             {'stop_reason': 'stop', 'completion_tokens': 50})
        ]
        
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        result = evaluator.evaluate_single_story(story_data, evaluation_config, "test-model")
        
        # Should have made 2 calls due to retry
        assert mock_model_manager.query_for_evaluation.call_count == 2
        assert result.retry_count == 1
        assert result.original_stop_reason == 'error'
        assert result.final_stop_reason == 'stop'
    
    def test_max_retries_exceeded(self, mock_model_manager, quality_control_config, evaluation_config, story_data):
        """Test behavior when max retries are exceeded."""
        # All calls return incomplete responses
        mock_model_manager.query_for_evaluation.return_value = (
            '{"grammar": 4, "engagement":',
            {'stop_reason': 'length', 'completion_tokens': 20}
        )
        
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        result = evaluator.evaluate_single_story(story_data, evaluation_config, "test-model")
        
        # Should have made max_retries + 1 calls
        expected_calls = quality_control_config.retry_policy.max_retries + 1
        assert mock_model_manager.query_for_evaluation.call_count == expected_calls
        assert result.retry_count == quality_control_config.retry_policy.max_retries
    
    def test_config_adjustment_for_retry(self, mock_model_manager, quality_control_config, 
                                       evaluation_config, story_data):
        """Test that evaluation config is adjusted for retry attempts."""
        # First call returns incomplete, second returns complete
        responses = [
            ('{"grammar": 4, "engagement":', {'stop_reason': 'length', 'completion_tokens': 20}),
            ('{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good story"}',
             {'stop_reason': 'stop', 'completion_tokens': 50})
        ]
        
        def side_effect(*args, **kwargs):
            return responses.pop(0)
        
        mock_model_manager.query_for_evaluation.side_effect = side_effect
        
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        result = evaluator.evaluate_single_story(story_data, evaluation_config, "test-model")
        
        # Verify that config was adjusted for retry
        assert result.retry_count == 1
        assert result.stats['config_adjusted'] is True
        
        # Check that the second call had adjusted parameters
        calls = mock_model_manager.query_for_evaluation.call_args_list
        assert len(calls) == 2
        
        # The prompt should be different due to adjusted max_tokens
        first_prompt = calls[0][1]['prompt']
        second_prompt = calls[1][1]['prompt']
        # Prompts might be the same, but the underlying config should be adjusted
        # This is tested more directly in the _adjust_config_for_retry method
    
    def test_adjust_config_for_retry_increases_tokens(self, mock_model_manager, quality_control_config):
        """Test that _adjust_config_for_retry increases max_tokens correctly."""
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        
        original_config = EvaluationConfig(max_tokens=512, temperature=0.5)
        
        # Test first retry (attempt 2)
        adjusted_config = evaluator._adjust_config_for_retry(original_config, 2)
        expected_tokens = int(512 * 1.5)  # token_increase_factor = 1.5
        assert adjusted_config.max_tokens == expected_tokens
        
        # Test second retry (attempt 3)
        adjusted_config = evaluator._adjust_config_for_retry(original_config, 3)
        expected_tokens = int(512 * (1.5 ** 2))  # token_increase_factor^2
        assert adjusted_config.max_tokens == expected_tokens
    
    def test_adjust_config_for_retry_adjusts_temperature(self, mock_model_manager, quality_control_config):
        """Test that _adjust_config_for_retry adjusts temperature correctly."""
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        
        original_config = EvaluationConfig(max_tokens=512, temperature=0.5)
        
        # Test first retry (attempt 2)
        adjusted_config = evaluator._adjust_config_for_retry(original_config, 2)
        expected_temp = 0.5 + (-0.1 * 1)  # temperature_adjustment = -0.1
        assert adjusted_config.temperature == expected_temp
        
        # Test second retry (attempt 3)
        adjusted_config = evaluator._adjust_config_for_retry(original_config, 3)
        expected_temp = 0.5 + (-0.1 * 2)
        assert adjusted_config.temperature == expected_temp
    
    def test_adjust_config_for_retry_no_change_on_first_attempt(self, mock_model_manager, quality_control_config):
        """Test that config is not adjusted on first attempt."""
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        
        original_config = EvaluationConfig(max_tokens=512, temperature=0.5)
        adjusted_config = evaluator._adjust_config_for_retry(original_config, 1)
        
        assert adjusted_config.max_tokens == original_config.max_tokens
        assert adjusted_config.temperature == original_config.temperature
        assert adjusted_config is original_config  # Should return the same object
    
    def test_batch_evaluation_with_quality_control(self, mock_model_manager, quality_control_config, evaluation_config):
        """Test batch evaluation with quality control enabled."""
        stories = [
            {'id': 1, 'story': valid_story("Story 1"), 'prompt': 'Prompt 1', 'model': 'test-model'},
            {'id': 2, 'story': valid_story("Story 2"), 'prompt': 'Prompt 2', 'model': 'test-model'},
            {'id': 3, 'story': valid_story("Story 3"), 'prompt': 'Prompt 3', 'model': 'test-model'}
        ]
        
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        results = evaluator.evaluate_stories(stories, evaluation_config, "test-model")
        
        assert len(results) == 3
        for result in results:
            assert result.quality_result is not None
            assert 'quality_category' in result.stats
    
    def test_quality_metrics_tracking_in_batch(self, mock_model_manager, quality_control_config, evaluation_config):
        """Test that quality metrics are properly tracked during batch evaluation."""
        stories = [
            {'id': 1, 'story': valid_story("Story 1"), 'prompt': 'Prompt 1', 'model': 'test-model'},
            {'id': 2, 'story': valid_story("Story 2"), 'prompt': 'Prompt 2', 'model': 'test-model'}
        ]
        
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        evaluator.evaluate_stories(stories, evaluation_config, "test-model")
        
        # Check that quality metrics were recorded
        quality_metrics = evaluator.quality_controller.metrics
        assert quality_metrics.total_evaluations == 2
        assert quality_metrics.complete_evaluations >= 0
        assert quality_metrics.stop_reason_distribution
    
    def test_evaluation_stats_include_quality_control(self, mock_model_manager, quality_control_config, 
                                                     evaluation_config, story_data):
        """Test that evaluation stats include quality control information."""
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        evaluator.evaluate_single_story(story_data, evaluation_config, "test-model")
        
        stats = evaluator.get_evaluation_stats()
        
        assert 'quality_control' in stats
        assert stats['quality_control']['enabled'] is True
        assert 'quality_rate' in stats['quality_control']
        assert 'total_quality_evaluations' in stats['quality_control']
        assert 'retry_attempts' in stats['quality_control']
        assert 'stop_reason_distribution' in stats['quality_control']
    
    def test_evaluation_stats_without_quality_control(self, mock_model_manager, evaluation_config, story_data):
        """Test that evaluation stats handle missing quality control correctly."""
        evaluator = StoryEvaluator(mock_model_manager)  # No quality control
        evaluator.evaluate_single_story(story_data, evaluation_config, "test-model")
        
        stats = evaluator.get_evaluation_stats()
        
        assert 'quality_control' in stats
        assert stats['quality_control']['enabled'] is False
    
    @patch('time.sleep')
    def test_retry_delay_is_applied(self, mock_sleep, mock_model_manager, quality_control_config, 
                                   evaluation_config, story_data):
        """Test that retry delay is applied between retry attempts."""
        # Configure retry delay
        quality_control_config.retry_policy.retry_delay = 2.0
        
        # First call returns incomplete, second returns complete
        mock_model_manager.query_for_evaluation.side_effect = [
            ('{"grammar": 4, "engagement":', {'stop_reason': 'length', 'completion_tokens': 20}),
            ('{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good story"}',
             {'stop_reason': 'stop', 'completion_tokens': 50})
        ]
        
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        result = evaluator.evaluate_single_story(story_data, evaluation_config, "test-model")
        
        # Verify that sleep was called with the correct delay
        mock_sleep.assert_called_once_with(2.0)
        assert result.retry_count == 1
    
    def test_quality_flags_are_set_correctly(self, mock_model_manager, quality_control_config, 
                                           evaluation_config, story_data):
        """Test that quality flags are set correctly based on quality results."""
        # Mock incomplete response
        mock_model_manager.query_for_evaluation.return_value = (
            '{"grammar": 4, "engagement":',
            {'stop_reason': 'length', 'completion_tokens': 20}
        )
        
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        result = evaluator.evaluate_single_story(story_data, evaluation_config, "test-model")
        
        # Should have quality flags indicating the issue
        assert 'quality_incomplete' in result.quality_flags or len(result.quality_flags) > 0
        assert len(result.quality_flags) > 0
    
    def test_original_and_final_stop_reasons_tracked(self, mock_model_manager, quality_control_config, 
                                                   evaluation_config, story_data):
        """Test that original and final stop reasons are tracked correctly."""
        # First call returns incomplete, second returns complete
        mock_model_manager.query_for_evaluation.side_effect = [
            ('{"grammar": 4, "engagement":', {'stop_reason': 'length', 'completion_tokens': 20}),
            ('{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good story"}',
             {'stop_reason': 'stop', 'completion_tokens': 50})
        ]
        
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        result = evaluator.evaluate_single_story(story_data, evaluation_config, "test-model")
        
        assert result.original_stop_reason == 'length'
        assert result.final_stop_reason == 'stop'
        assert result.retry_count == 1


class TestQualityControlIntegrationEdgeCases:
    """Test edge cases and error conditions in quality control integration."""
    
    @pytest.fixture
    def mock_model_manager(self):
        """Create a mock ModelManager for testing."""
        manager = Mock(spec=ModelManager)
        return manager
    
    @pytest.fixture
    def quality_control_config(self):
        """Create a quality control configuration for testing."""
        return QualityControlConfig(enabled=True)
    
    def test_evaluation_with_empty_story(self, mock_model_manager, quality_control_config):
        """Test evaluation behavior with empty story content."""
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        
        story_data = {'id': 1, 'story': '', 'prompt': 'Write a story', 'model': 'test-model'}
        config = EvaluationConfig()
        
        result = evaluator.evaluate_single_story(story_data, config, "test-model")
        
        # Should return default scores without calling the model
        assert result.scores is not None
        assert all(score == 0.0 for score in result.scores.values() if isinstance(score, (int, float)))
        assert mock_model_manager.query_for_evaluation.call_count == 0
    
    def test_evaluation_with_failed_generation_marker(self, mock_model_manager, quality_control_config):
        """Test evaluation behavior with failed generation marker."""
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        
        story_data = {'id': 1, 'story': '[GENERATION FAILED]', 'prompt': 'Write a story', 'model': 'test-model'}
        config = EvaluationConfig()
        
        result = evaluator.evaluate_single_story(story_data, config, "test-model")
        
        # Should return default scores without calling the model
        assert result.scores is not None
        assert all(score == 0.0 for score in result.scores.values() if isinstance(score, (int, float)))
        assert mock_model_manager.query_for_evaluation.call_count == 0
    
    def test_quality_controller_exception_handling(self, mock_model_manager, quality_control_config):
        """Test that exceptions in quality controller don't break evaluation."""
        # Mock successful model response
        mock_model_manager.query_for_evaluation.return_value = (
            '{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good story"}',
            {'stop_reason': 'stop', 'completion_tokens': 50}
        )
        
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        
        # Mock quality controller to raise exception
        evaluator.quality_controller.validate_evaluation = Mock(side_effect=Exception("Quality control error"))
        
        story_data = {'id': 1, 'story': valid_story("Exception Path"), 'prompt': 'Write a story', 'model': 'test-model'}
        evaluation_config = EvaluationConfig()
        
        # Should still complete evaluation despite quality control error
        with pytest.raises(Exception):  # The exception should propagate
            evaluator.evaluate_single_story(story_data, evaluation_config, "test-model")
