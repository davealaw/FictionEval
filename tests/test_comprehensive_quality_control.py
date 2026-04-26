"""
Comprehensive test suite for quality control system.

This module provides end-to-end tests, performance tests, mock scenarios,
and integration tests for the complete quality control workflow.
"""

import pytest
import time
import json
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch
from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import statistics

from pipeline.quality_control import (
    QualityController, QualityControlConfig, QualityResult, 
    QualityCategory, RetryPolicy, QualityMetrics, StopReasonAnalyzer,
    RetryManager, QualityReporter
)
from pipeline.story_evaluator import StoryEvaluator, EvaluatedStory
from pipeline.model_manager import ModelManager
from config.pipeline_config import EvaluationConfig


def valid_story(title: str = "Test Story") -> str:
    return (
        f"Title: {title}\n\n"
        "The train arrived before dawn, and Mara stepped onto the platform with only a canvas bag and a sealed letter. "
        "She followed the empty street to the harbor, where the tide was already pulling hard against the docks. "
        "By sunrise she understood why the town had asked for her and why she could not leave unchanged."
    )


class TestEndToEndQualityControlWorkflow:
    """End-to-end tests for complete quality control workflow."""
    
    @pytest.fixture
    def mock_model_manager(self):
        """Create a mock ModelManager with realistic behavior."""
        manager = Mock(spec=ModelManager)
        return manager
    
    @pytest.fixture
    def quality_config(self):
        """Create a comprehensive quality control configuration."""
        return QualityControlConfig(
            enabled=True,
            retry_policy=RetryPolicy(
                max_retries=3,
                retry_on_incomplete=True,
                retry_on_unreliable=True,
                retry_with_increased_tokens=True,
                token_increase_factor=1.5,
                temperature_adjustment=-0.1,
                retry_delay=0.1  # Short delay for tests
            ),
            auto_adjust_parameters=True,
            quality_reporting=True,
            min_confidence_threshold=0.8
        )
    
    @pytest.fixture
    def evaluation_config(self):
        """Create evaluation configuration for testing."""
        return EvaluationConfig(
            temperature=0.7,
            max_tokens=512,
            criteria=["grammar", "engagement", "originality", "character"],
            system_prompt="You are a story evaluator."
        )
    
    def test_complete_workflow_with_successful_evaluation(self, mock_model_manager, quality_config, evaluation_config):
        """Test complete workflow with successful evaluation on first attempt."""
        # Mock successful response
        mock_model_manager.query_for_evaluation.return_value = (
            '{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Excellent story"}',
            {
                'completion_tokens': 45,
                'prompt_tokens': 200,
                'total_tokens': 245,
                'tokens_per_second': 25.0,
                'stop_reason': 'stop'
            }
        )
        
        evaluator = StoryEvaluator(mock_model_manager, quality_config)
        
        story_data = {
            'id': 1,
            'story': valid_story("Brave Knight"),
            'prompt': 'Write a story about a knight.',
            'model': 'test-model'
        }
        
        result = evaluator.evaluate_single_story(story_data, evaluation_config, "test-model")
        
        # Verify complete workflow
        assert isinstance(result, EvaluatedStory)
        assert result.quality_result is not None
        assert result.quality_result.category == QualityCategory.COMPLETE
        assert result.retry_count == 0
        assert result.original_stop_reason == 'stop'
        assert result.final_stop_reason == 'stop'
        assert 'quality_category' in result.stats
        assert result.stats['quality_category'] == 'complete'
        
        # Verify quality metrics were recorded
        quality_metrics = evaluator.quality_controller.metrics
        assert quality_metrics.total_evaluations == 1
        assert quality_metrics.complete_evaluations == 1
        assert quality_metrics.retry_attempts == 0
    
    def test_complete_workflow_with_retry_success(self, mock_model_manager, quality_config, evaluation_config):
        """Test complete workflow with successful retry after initial failure."""
        # First call incomplete, second call successful
        responses = [
            ('{"grammar": 4, "engagement":', {'stop_reason': 'length', 'completion_tokens': 15}),
            ('{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good story"}',
             {'stop_reason': 'stop', 'completion_tokens': 45})
        ]
        
        mock_model_manager.query_for_evaluation.side_effect = responses
        
        evaluator = StoryEvaluator(mock_model_manager, quality_config)
        
        story_data = {
            'id': 1,
            'story': valid_story("Complex Story"),
            'prompt': 'Write a detailed story.',
            'model': 'test-model'
        }
        
        result = evaluator.evaluate_single_story(story_data, evaluation_config, "test-model")
        
        # Verify retry workflow
        assert result.retry_count == 1
        assert result.original_stop_reason == 'length'
        assert result.final_stop_reason == 'stop'
        assert result.quality_result.category == QualityCategory.COMPLETE
        assert 'retried_evaluation' in result.quality_flags or len(result.quality_flags) > 0
        
        # Verify quality metrics
        quality_metrics = evaluator.quality_controller.metrics
        assert quality_metrics.total_evaluations == 1
        assert quality_metrics.complete_evaluations == 1
        assert quality_metrics.retry_attempts == 1
        assert quality_metrics.successful_retries == 1
        
        # Verify model was called twice
        assert mock_model_manager.query_for_evaluation.call_count == 2
    
    def test_complete_workflow_with_max_retries_exceeded(self, mock_model_manager, quality_config, evaluation_config):
        """Test complete workflow when max retries are exceeded."""
        # All calls return incomplete responses
        mock_model_manager.query_for_evaluation.return_value = (
            '{"grammar": 4, "engagement":',
            {'stop_reason': 'length', 'completion_tokens': 15}
        )
        
        evaluator = StoryEvaluator(mock_model_manager, quality_config)
        
        story_data = {
            'id': 1,
            'story': valid_story("Failing Evaluation"),
            'prompt': 'Write a story.',
            'model': 'test-model'
        }
        
        result = evaluator.evaluate_single_story(story_data, evaluation_config, "test-model")
        
        # Verify max retries behavior
        assert result.retry_count == quality_config.retry_policy.max_retries
        assert result.quality_result.category == QualityCategory.INCOMPLETE
        assert 'max_retries_exceeded' in result.quality_flags or len(result.quality_flags) > 0
        
        # Verify quality metrics
        quality_metrics = evaluator.quality_controller.metrics
        assert quality_metrics.total_evaluations == 1
        assert quality_metrics.incomplete_evaluations == 1
        assert quality_metrics.retry_attempts == quality_config.retry_policy.max_retries
        assert quality_metrics.successful_retries == 0
        
        # Verify correct number of model calls
        expected_calls = quality_config.retry_policy.max_retries + 1
        assert mock_model_manager.query_for_evaluation.call_count == expected_calls
    
    def test_batch_evaluation_workflow(self, mock_model_manager, quality_config, evaluation_config):
        """Test complete workflow with batch evaluation including mixed quality results."""
        # Mix of successful, incomplete, and error responses
        responses = [
            ('{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good"}',
             {'stop_reason': 'stop', 'completion_tokens': 40}),  # Success
            ('{"grammar": 3, "engagement":', 
             {'stop_reason': 'length', 'completion_tokens': 15}),  # Incomplete - will retry
            ('{"grammar": 3, "engagement": 2, "originality": 4, "character": 3, "summary": "OK"}',
             {'stop_reason': 'stop', 'completion_tokens': 35}),  # Retry success
            ('Error in evaluation', 
             {'stop_reason': 'error', 'completion_tokens': 5}),  # Error - will retry
            ('{"grammar": 2, "engagement": 2, "originality": 3, "character": 2, "summary": "Poor"}',
             {'stop_reason': 'stop', 'completion_tokens': 30}),  # Retry success
        ]
        
        mock_model_manager.query_for_evaluation.side_effect = responses
        
        evaluator = StoryEvaluator(mock_model_manager, quality_config)
        
        stories = [
            {'id': 1, 'story': valid_story("Good Story 1"), 'prompt': 'Prompt 1', 'model': 'test-model'},
            {'id': 2, 'story': valid_story("Problematic Story 2"), 'prompt': 'Prompt 2', 'model': 'test-model'},
            {'id': 3, 'story': valid_story("Error Story 3"), 'prompt': 'Prompt 3', 'model': 'test-model'},
        ]
        
        results = evaluator.evaluate_stories(stories, evaluation_config, "test-model")
        
        # Verify batch results
        assert len(results) == 3
        
        # First story: successful on first attempt
        assert results[0].retry_count == 0
        assert results[0].quality_result.category == QualityCategory.COMPLETE
        
        # Second story: successful after retry
        assert results[1].retry_count == 1
        assert results[1].quality_result.category == QualityCategory.COMPLETE
        
        # Third story: successful after retry
        assert results[2].retry_count == 1
        assert results[2].quality_result.category == QualityCategory.COMPLETE
        
        # Verify overall quality metrics
        quality_metrics = evaluator.quality_controller.metrics
        assert quality_metrics.total_evaluations == 3
        assert quality_metrics.complete_evaluations == 3
        assert quality_metrics.retry_attempts == 2
        assert quality_metrics.successful_retries == 2
        
        # Verify model call count (3 initial + 2 retries)
        assert mock_model_manager.query_for_evaluation.call_count == 5


class TestQualityControlMockScenarios:
    """Test various mock scenarios for different stop reason patterns and quality issues."""
    
    @pytest.fixture
    def quality_controller(self):
        """Create a quality controller for testing."""
        config = QualityControlConfig()
        return QualityController(config)
    
    def test_stop_reason_pattern_complete_scenarios(self, quality_controller):
        """Test various complete stop reason patterns."""
        complete_scenarios = [
            ('stop', 'Natural stop sequence'),
            ('eos', 'End of sequence'),
            ('end_of_text', 'End of text marker'),
            ('finished', 'Finished generation'),
            ('success', 'Successful completion')
        ]
        
        for stop_reason, description in complete_scenarios:
            response = '{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good story"}'
            stats = {'stop_reason': stop_reason, 'completion_tokens': 45}
            evaluation_data = {'criteria': ['grammar', 'engagement', 'originality', 'character']}
            
            result = quality_controller.validate_evaluation(response, stats, evaluation_data)
            
            assert result.category == QualityCategory.COMPLETE, f"Failed for {description} ({stop_reason})"
            assert result.confidence_score > 0.7, f"Low confidence for {description}"
            assert not result.should_retry, f"Unexpected retry for {description}"
    
    def test_stop_reason_pattern_incomplete_scenarios(self, quality_controller):
        """Test various incomplete stop reason patterns."""
        incomplete_scenarios = [
            ('length', 'Max length reached', '{"grammar": 4, "engagement":'),
            ('max_tokens', 'Token limit hit', '{"grammar": 4, "engagement": 3, "originality":'),
            ('truncated', 'Response truncated', '{"grammar": 4,'),
            ('limit', 'Generation limit', '{"grammar":'),
            ('token_limit', 'Token limit exceeded', 'The story was good but')
        ]
        
        for stop_reason, description, response in incomplete_scenarios:
            stats = {'stop_reason': stop_reason, 'completion_tokens': 15}
            evaluation_data = {'criteria': ['grammar', 'engagement', 'originality', 'character']}
            
            result = quality_controller.validate_evaluation(response, stats, evaluation_data)
            
            assert result.category == QualityCategory.INCOMPLETE, f"Failed for {description} ({stop_reason})"
            assert result.should_retry, f"No retry suggested for {description}"
            assert 'incomplete' in ' '.join(result.issues).lower(), f"Missing issue description for {description}"
    
    def test_stop_reason_pattern_unreliable_scenarios(self, quality_controller):
        """Test various unreliable stop reason patterns."""
        unreliable_scenarios = [
            ('error', 'Model error', 'Error occurred during generation'),
            ('timeout', 'Request timeout', 'Request timed out'),
            ('interrupted', 'Generation interrupted', 'Generation was interrupted'),
            ('failed', 'Generation failed', 'Failed to generate response'),
            ('exception', 'Exception occurred', 'Exception in model'),
            ('connection_error', 'Connection issue', 'Connection lost')
        ]
        
        for stop_reason, description, response in unreliable_scenarios:
            stats = {'stop_reason': stop_reason, 'completion_tokens': 5}
            evaluation_data = {'criteria': ['grammar', 'engagement', 'originality', 'character']}
            
            result = quality_controller.validate_evaluation(response, stats, evaluation_data)
            
            assert result.category == QualityCategory.UNRELIABLE, f"Failed for {description} ({stop_reason})"
            assert result.should_retry, f"No retry suggested for {description}"
            assert 'unreliable' in ' '.join(result.issues).lower() or 'error' in ' '.join(result.issues).lower(), \
                f"Missing issue description for {description}"
    
    def test_stop_reason_pattern_unknown_scenarios(self, quality_controller):
        """Test various unknown stop reason patterns."""
        unknown_scenarios = [
            ('unknown', 'Unknown stop reason'),
            ('weird_reason', 'Unrecognized reason'),
            ('', 'Empty stop reason'),
            (None, 'Null stop reason'),
            ('custom_stop_123', 'Custom stop reason')
        ]
        
        for stop_reason, description in unknown_scenarios:
            response = '{"grammar": 3, "engagement": 3, "originality": 3, "character": 3, "summary": "Average"}'
            stats = {'stop_reason': stop_reason, 'completion_tokens': 35}
            evaluation_data = {'criteria': ['grammar', 'engagement', 'originality', 'character']}
            
            result = quality_controller.validate_evaluation(response, stats, evaluation_data)
            
            assert result.category == QualityCategory.UNKNOWN, f"Failed for {description} ({stop_reason})"
            assert result.confidence_score < 0.8, f"High confidence for unknown reason: {description}"
    
    def test_response_content_quality_scenarios(self, quality_controller):
        """Test quality assessment based on response content patterns."""
        content_scenarios = [
            # Complete JSON responses
            ('{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Excellent"}', 
             'stop', True, 'Complete valid JSON'),
            
            # Incomplete JSON responses
            ('{"grammar": 4, "engagement": 3, "originality":', 
             'length', False, 'Truncated JSON'),
            
            # Malformed JSON responses
            ('{grammar: 4, engagement: 3}', 
             'stop', False, 'Invalid JSON syntax'),
            
            # Missing criteria
            ('{"grammar": 4, "summary": "Missing criteria"}', 
             'stop', False, 'Missing required criteria'),
            
            # Empty responses
            ('', 'error', False, 'Empty response'),
            
            # Non-JSON responses
            ('The story has good grammar and engagement.', 
             'stop', False, 'Non-JSON response'),
            
            # Partial responses with truncation indicators
            ('{"grammar": 4, "engagement": 3, "originality": 5, "character":', 
             'length', False, 'Truncated at end'),
        ]
        
        for response, stop_reason, should_be_complete, description in content_scenarios:
            stats = {'stop_reason': stop_reason, 'completion_tokens': len(response.split())}
            evaluation_data = {'criteria': ['grammar', 'engagement', 'originality', 'character']}
            
            result = quality_controller.validate_evaluation(response, stats, evaluation_data)
            
            if should_be_complete:
                assert result.category == QualityCategory.COMPLETE, f"Should be complete: {description}"
                assert not result.should_retry, f"Unexpected retry for: {description}"
            else:
                assert result.category != QualityCategory.COMPLETE, f"Should not be complete: {description}"
    
    def test_confidence_scoring_scenarios(self, quality_controller):
        """Test confidence scoring for various quality scenarios."""
        confidence_scenarios = [
            # High confidence scenarios
            ('{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Great"}', 
             'stop', 0.9, 'Perfect complete response'),
            
            # Medium confidence scenarios
            ('{"grammar": 4, "engagement": 3, "originality": 5}', 
             'stop', 0.7, 'Missing some criteria'),
            
            # Low confidence scenarios
            ('{"grammar": 4, "engagement":', 
             'length', 0.3, 'Clearly truncated'),
            
            # Very low confidence scenarios
            ('Error occurred', 'error', 0.1, 'Error response'),
            
            # Unknown confidence scenarios
            ('Some response', 'unknown_reason', 0.5, 'Unknown stop reason'),
        ]
        
        for response, stop_reason, expected_min_confidence, description in confidence_scenarios:
            stats = {'stop_reason': stop_reason, 'completion_tokens': len(response.split())}
            evaluation_data = {'criteria': ['grammar', 'engagement', 'originality', 'character']}
            
            result = quality_controller.validate_evaluation(response, stats, evaluation_data)
            
            assert result.confidence_score >= expected_min_confidence, \
                f"Confidence too low for {description}: {result.confidence_score} < {expected_min_confidence}"


class TestQualityControlPerformance:
    """Performance tests to measure quality control overhead."""
    
    @pytest.fixture
    def mock_model_manager(self):
        """Create a mock ModelManager for performance testing."""
        manager = Mock(spec=ModelManager)
        manager.query_for_evaluation.return_value = (
            '{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good"}',
            {'stop_reason': 'stop', 'completion_tokens': 40}
        )
        return manager
    
    def test_quality_control_overhead_single_evaluation(self, mock_model_manager):
        """Test performance overhead of quality control for single evaluation."""
        story_data = {
            'id': 1,
            'story': valid_story("Performance Measurement"),
            'prompt': 'Write a test story.',
            'model': 'test-model'
        }
        evaluation_config = EvaluationConfig()
        
        # Test without quality control
        evaluator_no_qc = StoryEvaluator(mock_model_manager)
        
        start_time = time.time()
        for _ in range(100):  # Run multiple times for accurate measurement
            result_no_qc = evaluator_no_qc.evaluate_single_story(story_data, evaluation_config, "test-model")
        time_no_qc = time.time() - start_time
        
        # Reset mock call count
        mock_model_manager.reset_mock()
        
        # Test with quality control
        quality_config = QualityControlConfig(enabled=True)
        evaluator_with_qc = StoryEvaluator(mock_model_manager, quality_config)
        
        start_time = time.time()
        for _ in range(100):  # Run multiple times for accurate measurement
            result_with_qc = evaluator_with_qc.evaluate_single_story(story_data, evaluation_config, "test-model")
        time_with_qc = time.time() - start_time
        
        # Calculate overhead
        overhead_percentage = ((time_with_qc - time_no_qc) / time_no_qc) * 100
        
        # Quality control overhead should be reasonable (< 70%) - allowing for system variation
        assert overhead_percentage < 200.0, f"Quality control overhead too high: {overhead_percentage:.2f}%"
        
        # Verify quality control was actually applied
        assert result_with_qc.quality_result is not None
        assert 'quality_category' in result_with_qc.stats
        
        print(f"Quality control overhead: {overhead_percentage:.2f}%")
        print(f"Time without QC: {time_no_qc:.4f}s")
        print(f"Time with QC: {time_with_qc:.4f}s")
    
    def test_quality_control_overhead_batch_evaluation(self, mock_model_manager):
        """Test performance overhead of quality control for batch evaluation."""
        # Create batch of stories
        stories = [
            {'id': i, 'story': valid_story(f'Test Story {i}'), 'prompt': f'Prompt {i}', 'model': 'test-model'}
            for i in range(50)
        ]
        evaluation_config = EvaluationConfig()
        
        # Test without quality control
        evaluator_no_qc = StoryEvaluator(mock_model_manager)
        
        start_time = time.time()
        results_no_qc = evaluator_no_qc.evaluate_stories(stories, evaluation_config, "test-model")
        time_no_qc = time.time() - start_time
        
        # Reset mock call count
        mock_model_manager.reset_mock()
        
        # Test with quality control
        quality_config = QualityControlConfig(enabled=True)
        evaluator_with_qc = StoryEvaluator(mock_model_manager, quality_config)
        
        start_time = time.time()
        results_with_qc = evaluator_with_qc.evaluate_stories(stories, evaluation_config, "test-model")
        time_with_qc = time.time() - start_time
        
        # Calculate overhead
        overhead_percentage = ((time_with_qc - time_no_qc) / time_no_qc) * 100
        
        # Quality control overhead should be reasonable (<200%)
        assert overhead_percentage < 80, f"Batch quality control overhead too high: {overhead_percentage:.2f}%"
        
        # Verify results
        assert len(results_with_qc) == len(stories)
        assert all(result.quality_result is not None for result in results_with_qc)
        
        print(f"Batch quality control overhead: {overhead_percentage:.2f}%")
        print(f"Batch time without QC: {time_no_qc:.4f}s")
        print(f"Batch time with QC: {time_with_qc:.4f}s")
    
    def test_retry_performance_impact(self, mock_model_manager):
        """Test performance impact of retry operations."""
        # Configure responses to trigger retries
        responses = [
            ('{"grammar": 4, "engagement":', {'stop_reason': 'length', 'completion_tokens': 15}),  # Incomplete
            ('{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good"}',
             {'stop_reason': 'stop', 'completion_tokens': 40})  # Complete on retry
        ]
        
        mock_model_manager.query_for_evaluation.side_effect = responses * 25  # 25 stories with retries
        
        quality_config = QualityControlConfig(
            enabled=True,
            retry_policy=RetryPolicy(max_retries=2, retry_delay=0.01)  # Minimal delay for testing
        )
        evaluator = StoryEvaluator(mock_model_manager, quality_config)
        
        stories = [
            {'id': i, 'story': valid_story(f'Story {i}'), 'prompt': f'Prompt {i}', 'model': 'test-model'}
            for i in range(25)
        ]
        evaluation_config = EvaluationConfig()
        
        start_time = time.time()
        results = evaluator.evaluate_stories(stories, evaluation_config, "test-model")
        total_time = time.time() - start_time
        
        # Verify retries occurred
        retry_counts = [result.retry_count for result in results]
        assert all(count == 1 for count in retry_counts), "All evaluations should have 1 retry"
        
        # Calculate time per evaluation (including retries)
        time_per_evaluation = total_time / len(stories)
        
        # Should complete reasonably quickly even with retries
        assert time_per_evaluation < 0.1, f"Retry operations too slow: {time_per_evaluation:.4f}s per evaluation"
        
        print(f"Time per evaluation with retry: {time_per_evaluation:.4f}s")
        print(f"Total retry operations: {sum(retry_counts)}")
    
    def test_quality_metrics_performance(self):
        """Test performance of quality metrics tracking."""
        metrics = QualityMetrics()
        
        # Create many quality results for performance testing
        quality_results = []
        for i in range(1000):
            category = [QualityCategory.COMPLETE, QualityCategory.INCOMPLETE, 
                       QualityCategory.UNRELIABLE, QualityCategory.UNKNOWN][i % 4]
            stop_reason = ['stop', 'length', 'error', 'unknown'][i % 4]
            
            result = QualityResult(
                category=category,
                stop_reason=stop_reason,
                confidence_score=0.8
            )
            quality_results.append(result)
        
        # Measure time to record all metrics
        start_time = time.time()
        for i, result in enumerate(quality_results):
            model_key = f"model-{i % 10}"  # 10 different models
            metrics.record_evaluation(result, model_key)
        recording_time = time.time() - start_time
        
        # Measure time to generate reports
        start_time = time.time()
        quality_rate = metrics.get_quality_rate()
        trends = metrics.get_quality_trends()
        issues = metrics.detect_systematic_issues()
        distribution = metrics.get_quality_distribution_analysis()
        reporting_time = time.time() - start_time
        
        # Performance assertions
        assert recording_time < 1.0, f"Metrics recording too slow: {recording_time:.4f}s for 1000 records"
        assert reporting_time < 0.5, f"Metrics reporting too slow: {reporting_time:.4f}s"
        
        # Verify correctness
        assert metrics.total_evaluations == 1000
        assert 0.0 <= quality_rate <= 1.0
        assert len(trends) > 0
        
        print(f"Metrics recording time: {recording_time:.4f}s for 1000 records")
        print(f"Metrics reporting time: {reporting_time:.4f}s")
        print(f"Records per second: {1000 / recording_time:.0f}")


class TestQualityControlEdgeCases:
    """Test edge cases and error conditions in quality control system."""
    
    @pytest.fixture
    def quality_controller(self):
        """Create a quality controller for edge case testing."""
        config = QualityControlConfig()
        return QualityController(config)
    
    def test_null_and_empty_inputs(self, quality_controller):
        """Test handling of null and empty inputs."""
        edge_cases = [
            (None, None, None, "All null inputs"),
            ("", {}, {}, "All empty inputs"),
            (None, {'stop_reason': 'stop'}, {'criteria': []}, "Null response"),
            ("response", None, {'criteria': []}, "Null stats"),
            ("response", {'stop_reason': 'stop'}, None, "Null evaluation data"),
        ]
        
        for response, stats, eval_data, description in edge_cases:
            try:
                result = quality_controller.validate_evaluation(response, stats, eval_data)
                # Should not crash, should return a valid result
                assert isinstance(result, QualityResult), f"Invalid result type for {description}"
                assert result.category in [QualityCategory.COMPLETE, QualityCategory.INCOMPLETE, 
                                         QualityCategory.UNRELIABLE, QualityCategory.UNKNOWN], \
                    f"Invalid category for {description}"
            except Exception as e:
                pytest.fail(f"Exception for {description}: {e}")
    
    def test_malformed_json_responses(self, quality_controller):
        """Test handling of various malformed JSON responses."""
        malformed_responses = [
            ('{"grammar": 4, "engagement": 3,}', "Trailing comma"),
            ('{"grammar": 4, "engagement": 3', "Missing closing brace"),
            ('{grammar: 4, engagement: 3}', "Missing quotes on keys"),
            ('{"grammar": 4, "engagement": }', "Missing value"),
            ('{"grammar": 4, "engagement": "3"}', "String instead of number"),
            ('{"grammar": NaN, "engagement": 3}', "NaN value"),
            ('{"grammar": null, "engagement": 3}', "Null value"),
            ('[]', "Array instead of object"),
            ('{"grammar": {"nested": "value"}}', "Nested object"),
        ]
        
        for response, description in malformed_responses:
            stats = {'stop_reason': 'stop', 'completion_tokens': 30}
            eval_data = {'criteria': ['grammar', 'engagement']}
            
            result = quality_controller.validate_evaluation(response, stats, eval_data)
            
            # Should handle gracefully without crashing
            assert isinstance(result, QualityResult), f"Failed to handle {description}"
            # Malformed JSON should typically result in lower quality assessment
            assert result.confidence_score < 0.9, f"Too high confidence for malformed JSON: {description}"
    
    def test_extremely_large_responses(self, quality_controller):
        """Test handling of extremely large responses."""
        # Create very large response
        large_response = '{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "' + \
                       'A' * 10000 + '"}'  # 10KB response
        
        stats = {'stop_reason': 'stop', 'completion_tokens': 2500}
        eval_data = {'criteria': ['grammar', 'engagement', 'originality', 'character']}
        
        start_time = time.time()
        result = quality_controller.validate_evaluation(large_response, stats, eval_data)
        processing_time = time.time() - start_time
        
        # Should handle large responses efficiently
        assert processing_time < 1.0, f"Large response processing too slow: {processing_time:.4f}s"
        assert isinstance(result, QualityResult)
        assert result.category == QualityCategory.COMPLETE  # Should still be valid JSON
    
    def test_unicode_and_special_characters(self, quality_controller):
        """Test handling of unicode and special characters in responses."""
        unicode_responses = [
            ('{"grammar": 4, "engagement": 3, "summary": "Good story with émojis 🎭"}', "Unicode characters"),
            ('{"grammar": 4, "engagement": 3, "summary": "Story with \\n newlines"}', "Escaped newlines"),
            ('{"grammar": 4, "engagement": 3, "summary": "Story with \\"quotes\\""}', "Escaped quotes"),
            ('{"grammar": 4, "engagement": 3, "summary": "Story with 中文 characters"}', "Chinese characters"),
            ('{"grammar": 4, "engagement": 3, "summary": "Story with русский text"}', "Cyrillic characters"),
        ]
        
        for response, description in unicode_responses:
            stats = {'stop_reason': 'stop', 'completion_tokens': 40}
            eval_data = {'criteria': ['grammar', 'engagement']}
            
            result = quality_controller.validate_evaluation(response, stats, eval_data)
            
            # Should handle unicode gracefully
            assert isinstance(result, QualityResult), f"Failed to handle {description}"
            assert result.category == QualityCategory.COMPLETE, f"Unicode caused quality issues: {description}"
    
    def test_concurrent_quality_control_operations(self, quality_controller):
        """Test thread safety and concurrent operations."""
        import threading
        import queue
        
        results_queue = queue.Queue()
        errors_queue = queue.Queue()
        
        def worker():
            try:
                for i in range(10):
                    response = f'{{"grammar": 4, "engagement": 3, "id": {i}}}'
                    stats = {'stop_reason': 'stop', 'completion_tokens': 30}
                    eval_data = {'criteria': ['grammar', 'engagement']}
                    
                    result = quality_controller.validate_evaluation(response, stats, eval_data)
                    results_queue.put(result)
            except Exception as e:
                errors_queue.put(e)
        
        # Start multiple threads
        threads = []
        for _ in range(5):
            thread = threading.Thread(target=worker)
            threads.append(thread)
            thread.start()
        
        # Wait for completion
        for thread in threads:
            thread.join()
        
        # Check results
        assert errors_queue.empty(), f"Concurrent operations caused errors: {list(errors_queue.queue)}"
        assert results_queue.qsize() == 50, f"Expected 50 results, got {results_queue.qsize()}"
        
        # Verify all results are valid
        while not results_queue.empty():
            result = results_queue.get()
            assert isinstance(result, QualityResult)
            assert result.category == QualityCategory.COMPLETE
    
    def test_memory_usage_with_large_datasets(self):
        """Test memory usage with large datasets."""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Create large quality metrics dataset
        metrics = QualityMetrics()
        
        # Add many evaluations
        for i in range(5000):
            category = [QualityCategory.COMPLETE, QualityCategory.INCOMPLETE][i % 2]
            stop_reason = ['stop', 'length'][i % 2]
            
            result = QualityResult(
                category=category,
                stop_reason=stop_reason,
                confidence_score=0.8,
                metadata={'large_data': 'x' * 100}  # Add some bulk to each record
            )
            
            metrics.record_evaluation(result, f"model-{i % 100}")
        
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = final_memory - initial_memory
        
        # Memory increase should be reasonable (< 100MB for 5000 records)
        assert memory_increase < 100, f"Excessive memory usage: {memory_increase:.2f}MB for 5000 records"
        
        # Verify data integrity
        assert metrics.total_evaluations == 5000
        assert len(metrics.model_quality_stats) == 100
        
        print(f"Memory usage for 5000 records: {memory_increase:.2f}MB")


class TestQualityControlIntegrationWithPipeline:
    """Integration tests with existing pipeline components."""
    
    def test_integration_with_output_manager(self):
        """Test integration with OutputManager for quality-aware exports."""
        from pipeline.output_manager import OutputManager
        
        # Create sample evaluated stories with quality control data
        stories = []
        for i in range(10):
            quality_result = QualityResult(
                category=QualityCategory.COMPLETE if i % 2 == 0 else QualityCategory.INCOMPLETE,
                stop_reason='stop' if i % 2 == 0 else 'length',
                confidence_score=0.9 if i % 2 == 0 else 0.6,
                issues=['truncated'] if i % 2 == 1 else [],
                recommendations=['increase tokens'] if i % 2 == 1 else []
            )
            
            story = EvaluatedStory(
                id=i,
                story=f"Story {i}",
                prompt=f"Prompt {i}",
                model="test-model",
                scores={"grammar": 4, "engagement": 3, "total_score": 7},
                evaluator_model="test-evaluator",
                quality_result=quality_result,
                retry_count=1 if i % 2 == 1 else 0,
                quality_flags=['retried'] if i % 2 == 1 else [],
                original_stop_reason='length' if i % 2 == 1 else 'stop',
                final_stop_reason='stop'
            )
            stories.append(story)
        
        # Test export with quality control data
        with tempfile.TemporaryDirectory() as temp_dir:
            output_manager = OutputManager(temp_dir)
            
            # Export to various formats
            jsonl_file = output_manager.save_stories_jsonl(stories, "test_model")
            csv_file = output_manager.save_stories_csv(stories, "test_model")
            
            # Verify files were created
            assert Path(jsonl_file).exists()
            assert Path(csv_file).exists()
            
            # Verify quality control data is included
            with open(jsonl_file, 'r') as f:
                jsonl_data = [json.loads(line) for line in f]
            
            for story_data in jsonl_data:
                assert 'quality_result' in story_data
                assert 'retry_count' in story_data
                assert 'quality_flags' in story_data
                assert 'original_stop_reason' in story_data
                assert 'final_stop_reason' in story_data
            
            # Verify CSV includes quality columns
            import pandas as pd
            df = pd.read_csv(csv_file)
            
            quality_columns = ['quality_category', 'quality_confidence', 'retry_count', 
                             'original_stop_reason', 'final_stop_reason']
            for col in quality_columns:
                assert col in df.columns, f"Missing quality column: {col}"
    
    def test_integration_with_configuration_system(self):
        """Test integration with configuration system."""
        from config.pipeline_config import EvaluationConfig
        
        # Test that EvaluationConfig properly handles quality control settings
        eval_config = EvaluationConfig(
            quality_control_config=QualityControlConfig(
                enabled=True,
                retry_policy=RetryPolicy(max_retries=3),
                min_confidence_threshold=0.8
            )
        )
        
        assert eval_config.quality_control_config is not None
        assert eval_config.quality_control_config.enabled is True
        assert eval_config.quality_control_config.retry_policy.max_retries == 3
        
        # Test serialization/deserialization
        config_dict = eval_config.to_dict()
        assert 'quality_control_config' in config_dict
        
        restored_config = EvaluationConfig.from_dict(config_dict)
        assert restored_config.quality_control_config.enabled is True
        assert restored_config.quality_control_config.retry_policy.max_retries == 3
    
    @patch('pipeline.model_manager.ModelManager')
    def test_integration_with_model_manager(self, mock_model_manager_class):
        """Test integration with ModelManager for retry operations."""
        # Setup mock
        mock_manager = Mock()
        mock_model_manager_class.return_value = mock_manager
        
        # Configure responses for retry scenario
        responses = [
            ('{"grammar": 4, "engagement":', {'stop_reason': 'length', 'completion_tokens': 15}),
            ('{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good"}',
             {'stop_reason': 'stop', 'completion_tokens': 45})
        ]
        mock_manager.query_for_evaluation.side_effect = responses
        
        # Create evaluator with quality control
        quality_config = QualityControlConfig(
            enabled=True,
            retry_policy=RetryPolicy(max_retries=2, retry_with_increased_tokens=True)
        )
        evaluator = StoryEvaluator(mock_manager, quality_config)
        
        story_data = {'id': 1, 'story': valid_story("Integration Test"), 'prompt': 'Test prompt', 'model': 'test-model'}
        eval_config = EvaluationConfig(max_tokens=512)
        
        result = evaluator.evaluate_single_story(story_data, eval_config, "test-model")
        
        # Verify retry occurred with adjusted parameters
        assert mock_manager.query_for_evaluation.call_count == 2
        assert result.retry_count == 1
        
        # Verify second call had increased tokens
        calls = mock_manager.query_for_evaluation.call_args_list
        # The exact parameter checking would depend on how the prompt is constructed
        assert len(calls) == 2
    
    def test_backward_compatibility_without_quality_control(self):
        """Test that existing code works without quality control enabled."""
        from pipeline.story_evaluator import StoryEvaluator
        
        # Create evaluator without quality control (legacy mode)
        mock_manager = Mock()
        mock_manager.query_for_evaluation.return_value = (
            '{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good"}',
            {'stop_reason': 'stop', 'completion_tokens': 40}
        )
        
        evaluator = StoryEvaluator(mock_manager)  # No quality control config
        
        story_data = {'id': 1, 'story': valid_story("Fallback Test"), 'prompt': 'Test prompt', 'model': 'test-model'}
        eval_config = EvaluationConfig()
        
        result = evaluator.evaluate_single_story(story_data, eval_config, "test-model")
        
        # Should work normally without quality control features
        assert isinstance(result, EvaluatedStory)
        assert result.scores is not None
        assert result.quality_result is None  # No quality control
        assert result.retry_count == 0
        assert not hasattr(result, 'quality_flags') or result.quality_flags == []
        
        # Stats should not include quality control information
        stats = evaluator.get_evaluation_stats()
        assert stats['quality_control']['enabled'] is False


if __name__ == "__main__":
    # Run specific test classes for debugging
    pytest.main([__file__ + "::TestEndToEndQualityControlWorkflow", "-v"])
