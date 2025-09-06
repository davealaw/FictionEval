"""
Integration tests for batch evaluation quality control functionality.

This module tests the enhanced batch evaluation capabilities including
quality control reporting, filtering, and analysis features.
"""

import pytest
import logging
from unittest.mock import Mock, MagicMock, patch
from typing import List, Dict, Any
from dataclasses import dataclass

from pipeline.story_evaluator import StoryEvaluator, EvaluatedStory
from pipeline.model_manager import ModelManager
from pipeline.quality_control import (
    QualityController, QualityControlConfig, QualityResult, 
    QualityCategory, RetryPolicy
)
from config.pipeline_config import EvaluationConfig


@pytest.fixture
def mock_model_manager():
    """Create a mock model manager for testing."""
    manager = Mock(spec=ModelManager)
    manager.query_model_with_validation.return_value = (
        '{"grammar": 4, "engagement": 3, "originality": 4, "character": 3, "summary": "Good story"}',
        {'stop_reason': 'stop', 'completion_tokens': 50, 'prompt_tokens': 100, 'total_tokens': 150, 'tokens_per_second': 25.0}
    )
    manager.load_model_if_needed.return_value = True
    manager.get_cache_stats.return_value = {'hits': 10, 'misses': 2}
    return manager


@pytest.fixture
def quality_control_config():
    """Create a quality control configuration for testing."""
    return QualityControlConfig(
        enabled=True,
        min_confidence_threshold=0.7,
        retry_policy=RetryPolicy(
            max_retries=2,
            retry_on_incomplete=True,
            retry_on_unreliable=True,
            retry_with_increased_tokens=True,
            token_increase_factor=1.5
        )
    )


@pytest.fixture
def evaluation_config():
    """Create an evaluation configuration for testing."""
    return EvaluationConfig(
        criteria=['grammar', 'engagement', 'originality', 'character'],
        temperature=0.7,
        max_tokens=500
    )


@pytest.fixture
def sample_stories():
    """Create sample story data for testing."""
    return [
        {
            'id': 1,
            'prompt': 'Write a story about a dragon',
            'story': 'Once upon a time, there was a mighty dragon who lived in a cave...',
            'model': 'test-model',
            'theme': 'fantasy',
            'timestamp': '2024-01-01T10:00:00'
        },
        {
            'id': 2,
            'prompt': 'Write a story about space',
            'story': 'In the year 2150, humanity had finally reached the stars...',
            'model': 'test-model',
            'theme': 'sci-fi',
            'timestamp': '2024-01-01T10:05:00'
        },
        {
            'id': 3,
            'prompt': 'Write a story about friendship',
            'story': 'Two unlikely friends met at the local coffee shop...',
            'model': 'test-model',
            'theme': 'contemporary',
            'timestamp': '2024-01-01T10:10:00'
        }
    ]


class TestBatchQualityControlReporting:
    """Test batch evaluation quality control reporting functionality."""
    
    def test_batch_evaluation_with_quality_control_enabled(self, mock_model_manager, 
                                                          quality_control_config, 
                                                          evaluation_config, 
                                                          sample_stories):
        """Test batch evaluation with quality control enabled generates proper reports."""
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        
        # Mock quality controller to return predictable results
        mock_quality_result = QualityResult(
            category=QualityCategory.COMPLETE,
            stop_reason='stop',
            confidence_score=0.85,
            issues=[],
            recommendations=[],
            should_retry=False,
            metadata={}
        )
        
        with patch.object(evaluator.quality_controller, 'validate_evaluation', return_value=mock_quality_result):
            evaluated_stories = evaluator.evaluate_stories(sample_stories, evaluation_config, 'test-model')
        
        # Verify all stories were evaluated
        assert len(evaluated_stories) == 3
        
        # Verify quality control data is present
        for story in evaluated_stories:
            assert story.quality_result is not None
            assert story.quality_result.category == QualityCategory.COMPLETE
            assert story.quality_result.confidence_score == 0.85
            assert story.retry_count == 0
    
    def test_batch_quality_report_generation(self, mock_model_manager, 
                                           quality_control_config, 
                                           evaluation_config, 
                                           sample_stories):
        """Test comprehensive batch quality report generation."""
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        
        # Create mock evaluated stories with different quality results
        evaluated_stories = []
        quality_results = [
            QualityResult(QualityCategory.COMPLETE, 'stop', 0.9, [], [], False, {}),
            QualityResult(QualityCategory.INCOMPLETE, 'length', 0.6, ['truncated'], ['increase tokens'], True, {}),
            QualityResult(QualityCategory.UNRELIABLE, 'error', 0.3, ['connection error'], ['retry'], True, {})
        ]
        
        for i, (story_data, quality_result) in enumerate(zip(sample_stories, quality_results)):
            story = EvaluatedStory(
                id=story_data['id'],
                prompt=story_data['prompt'],
                story=story_data['story'],
                model=story_data['model'],
                scores={'grammar': 4, 'engagement': 3, 'total_score': 3.5},
                evaluator_model='test-model',
                quality_result=quality_result,
                retry_count=1 if quality_result.should_retry else 0
            )
            evaluated_stories.append(story)
        
        # Generate batch quality report
        batch_report = evaluator._generate_batch_quality_report(
            evaluated_stories, 10.0, 3, 3.33, 25.0, 3.5, 
            {'grammar': [4, 3, 4], 'engagement': [3, 4, 3]}, []
        )
        
        # Verify report structure
        assert 'batch_stats' in batch_report
        assert 'quality_analysis' in batch_report
        assert 'criterion_analysis' in batch_report
        assert 'failure_analysis' in batch_report
        assert 'recommendations' in batch_report
        
        # Verify batch stats
        batch_stats = batch_report['batch_stats']
        assert batch_stats['total_stories'] == 3
        assert batch_stats['successful_evaluations'] == 3
        assert batch_stats['success_rate'] == 100.0
        
        # Verify quality analysis is present
        quality_analysis = batch_report['quality_analysis']
        assert 'filtering' in quality_analysis
        assert 'model_analysis' in quality_analysis
    
    def test_quality_based_filtering_analysis(self, mock_model_manager, 
                                            quality_control_config):
        """Test quality-based filtering analysis functionality."""
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        
        # Create evaluated stories with different quality levels
        evaluated_stories = [
            EvaluatedStory(
                id=1, prompt='test', story='test story', model='test-model',
                quality_result=QualityResult(QualityCategory.COMPLETE, 'stop', 0.9, [], [], False, {}),
                retry_count=0, quality_flags=[]
            ),
            EvaluatedStory(
                id=2, prompt='test', story='test story', model='test-model',
                quality_result=QualityResult(QualityCategory.INCOMPLETE, 'length', 0.6, ['truncated'], [], True, {}),
                retry_count=1, quality_flags=['quality_incomplete']
            ),
            EvaluatedStory(
                id=3, prompt='test', story='test story', model='test-model',
                quality_result=QualityResult(QualityCategory.UNRELIABLE, 'error', 0.3, ['error'], [], True, {}),
                retry_count=2, quality_flags=['quality_unreliable', 'retried_evaluation']
            )
        ]
        
        filtering_analysis = evaluator._analyze_quality_based_filtering(evaluated_stories)
        
        # Verify filtering analysis structure
        assert 'total_count' in filtering_analysis
        assert 'quality_category_counts' in filtering_analysis
        assert 'quality_flag_counts' in filtering_analysis
        assert 'retry_counts' in filtering_analysis
        assert 'confidence_score_stats' in filtering_analysis
        assert 'filtering_recommendations' in filtering_analysis
        
        # Verify counts
        assert filtering_analysis['total_count'] == 3
        assert filtering_analysis['quality_category_counts']['complete'] == 1
        assert filtering_analysis['quality_category_counts']['incomplete'] == 1
        assert filtering_analysis['quality_category_counts']['unreliable'] == 1
        
        # Verify confidence stats
        confidence_stats = filtering_analysis['confidence_score_stats']
        assert confidence_stats['avg_confidence'] == pytest.approx(0.6, rel=1e-2)
        assert confidence_stats['high_quality_count'] == 1  # Only one story above 0.8 threshold
    
    def test_model_quality_pattern_analysis(self, mock_model_manager, 
                                          quality_control_config):
        """Test model-specific quality pattern analysis."""
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        
        # Create evaluated stories with different models
        evaluated_stories = [
            EvaluatedStory(
                id=1, prompt='test', story='test story', model='test-model',
                evaluator_model='model-a',
                quality_result=QualityResult(QualityCategory.COMPLETE, 'stop', 0.9, [], [], False, {}),
                scores={'total_score': 4.0},
                stats={'evaluation_time': 2.0}
            ),
            EvaluatedStory(
                id=2, prompt='test', story='test story', model='test-model',
                evaluator_model='model-a',
                quality_result=QualityResult(QualityCategory.COMPLETE, 'stop', 0.8, [], [], False, {}),
                scores={'total_score': 3.5},
                stats={'evaluation_time': 2.5}
            ),
            EvaluatedStory(
                id=3, prompt='test', story='test story', model='test-model',
                evaluator_model='model-b',
                quality_result=QualityResult(QualityCategory.INCOMPLETE, 'length', 0.6, [], [], True, {}),
                scores={'total_score': 3.0},
                stats={'evaluation_time': 3.0},
                retry_count=1
            )
        ]
        
        model_analysis = evaluator._analyze_model_quality_patterns(evaluated_stories)
        
        # Verify analysis structure
        assert 'model_summaries' in model_analysis
        assert 'best_performing_model' in model_analysis
        assert 'worst_performing_model' in model_analysis
        assert 'total_models' in model_analysis
        
        # Verify model summaries
        model_summaries = model_analysis['model_summaries']
        assert 'model-a' in model_summaries
        assert 'model-b' in model_summaries
        
        # Verify model-a stats (better performing)
        model_a_stats = model_summaries['model-a']
        assert model_a_stats['total_evaluations'] == 2
        assert model_a_stats['quality_rate'] == 1.0  # 100% complete
        assert model_a_stats['avg_confidence'] == pytest.approx(0.85, rel=1e-2)
        assert model_a_stats['avg_retry_count'] == 0.0
        
        # Verify model-b stats (worse performing)
        model_b_stats = model_summaries['model-b']
        assert model_b_stats['total_evaluations'] == 1
        assert model_b_stats['quality_rate'] == 0.0  # 0% complete
        assert model_b_stats['avg_retry_count'] == 1.0
        
        # Verify best/worst model identification
        best_model = model_analysis['best_performing_model']
        assert best_model[0] == 'model-a'
        assert best_model[1]['quality_rate'] == 1.0
    
    def test_batch_recommendations_generation(self, mock_model_manager, 
                                            quality_control_config):
        """Test batch recommendation generation based on quality analysis."""
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        
        # Test low success rate scenario
        batch_stats = {'success_rate': 70.0, 'avg_evaluation_time': 35.0}
        quality_analysis = {
            'basic_metrics': {
                'quality_rate': 0.6,  # 60% quality rate
                'retry_success_rate': 0.3,  # 30% retry success rate
                'retry_attempts': 10
            }
        }
        failure_analysis = {
            'failure_rate': 15.0,
            'failure_patterns': {'most_common_error_type': 'timeout'}
        }
        
        recommendations = evaluator._generate_batch_recommendations(
            batch_stats, quality_analysis, failure_analysis
        )
        
        # Verify recommendations are generated for identified issues
        assert len(recommendations) > 0
        
        # Check for specific recommendation patterns
        recommendation_text = ' '.join(recommendations).lower()
        assert 'success rate' in recommendation_text or 'quality rate' in recommendation_text
        assert 'performance' in recommendation_text or 'failure rate' in recommendation_text
    
    def test_quality_filtering_functionality(self, mock_model_manager, 
                                           quality_control_config):
        """Test quality-based filtering of evaluated stories."""
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        
        # Create evaluated stories with different quality levels
        evaluated_stories = [
            EvaluatedStory(
                id=1, prompt='test', story='test story', model='test-model',
                quality_result=QualityResult(QualityCategory.COMPLETE, 'stop', 0.9, [], [], False, {}),
                retry_count=0
            ),
            EvaluatedStory(
                id=2, prompt='test', story='test story', model='test-model',
                quality_result=QualityResult(QualityCategory.INCOMPLETE, 'length', 0.6, [], [], True, {}),
                retry_count=1
            ),
            EvaluatedStory(
                id=3, prompt='test', story='test story', model='test-model',
                quality_result=QualityResult(QualityCategory.COMPLETE, 'stop', 0.7, [], [], False, {}),
                retry_count=0
            )
        ]
        
        # Test filtering by quality category
        complete_stories = evaluator.filter_evaluations_by_quality(
            evaluated_stories, quality_filter='complete'
        )
        assert len(complete_stories) == 2
        assert all(story.quality_result.category == QualityCategory.COMPLETE for story in complete_stories)
        
        # Test filtering by confidence threshold
        high_confidence_stories = evaluator.filter_evaluations_by_quality(
            evaluated_stories, quality_filter='all', min_confidence=0.8
        )
        assert len(high_confidence_stories) == 1
        assert high_confidence_stories[0].id == 1
        
        # Test excluding retried stories
        non_retried_stories = evaluator.filter_evaluations_by_quality(
            evaluated_stories, quality_filter='all', exclude_retried=True
        )
        assert len(non_retried_stories) == 2
        assert all(story.retry_count == 0 for story in non_retried_stories)
    
    def test_quality_summary_for_export(self, mock_model_manager, 
                                      quality_control_config):
        """Test quality summary generation for export functionality."""
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        
        # Create evaluated stories with quality data
        evaluated_stories = [
            EvaluatedStory(
                id=1, prompt='test', story='test story', model='test-model',
                quality_result=QualityResult(QualityCategory.COMPLETE, 'stop', 0.9, [], [], False, {}),
                retry_count=0
            ),
            EvaluatedStory(
                id=2, prompt='test', story='test story', model='test-model',
                quality_result=QualityResult(QualityCategory.INCOMPLETE, 'length', 0.6, [], [], True, {}),
                retry_count=2
            ),
            EvaluatedStory(
                id=3, prompt='test', story='test story', model='test-model',
                quality_result=None,  # No quality data
                retry_count=0
            )
        ]
        
        quality_summary = evaluator.get_quality_summary_for_export(evaluated_stories)
        
        # Verify summary structure
        assert 'total_stories' in quality_summary
        assert 'stories_with_quality_data' in quality_summary
        assert 'quality_coverage' in quality_summary
        assert 'quality_distribution' in quality_summary
        assert 'quality_percentages' in quality_summary
        assert 'confidence_stats' in quality_summary
        assert 'retry_stats' in quality_summary
        
        # Verify counts
        assert quality_summary['total_stories'] == 3
        assert quality_summary['stories_with_quality_data'] == 2
        assert quality_summary['quality_coverage'] == pytest.approx(66.67, rel=1e-2)
        
        # Verify quality distribution
        quality_dist = quality_summary['quality_distribution']
        assert quality_dist['complete'] == 1
        assert quality_dist['incomplete'] == 1
        assert quality_dist['unreliable'] == 0
        assert quality_dist['unknown'] == 0
        
        # Verify retry stats
        retry_stats = quality_summary['retry_stats']
        assert retry_stats['total_retries'] == 2
        assert retry_stats['stories_retried'] == 1
        assert retry_stats['retry_rate'] == pytest.approx(33.33, rel=1e-2)


class TestBatchQualityControlIntegration:
    """Test integration of batch quality control with existing pipeline."""
    
    def test_batch_evaluation_without_quality_control(self, mock_model_manager, 
                                                    evaluation_config, 
                                                    sample_stories):
        """Test batch evaluation works correctly when quality control is disabled."""
        evaluator = StoryEvaluator(mock_model_manager, None)  # No quality control
        
        evaluated_stories = evaluator.evaluate_stories(sample_stories, evaluation_config, 'test-model')
        
        # Verify evaluation works without quality control
        assert len(evaluated_stories) == 3
        
        # Verify no quality control data is present
        for story in evaluated_stories:
            assert story.quality_result is None
            assert story.retry_count == 0
            assert len(story.quality_flags) == 0
    
    def test_batch_evaluation_with_mixed_quality_results(self, mock_model_manager, 
                                                       quality_control_config, 
                                                       evaluation_config, 
                                                       sample_stories):
        """Test batch evaluation with mixed quality results and retries."""
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        
        # Mock different quality results for different stories
        quality_results = [
            QualityResult(QualityCategory.COMPLETE, 'stop', 0.9, [], [], False, {}),
            QualityResult(QualityCategory.INCOMPLETE, 'length', 0.6, ['truncated'], ['increase tokens'], True, {}),
            QualityResult(QualityCategory.COMPLETE, 'stop', 0.8, [], [], False, {})
        ]
        
        call_count = 0
        def mock_validate_evaluation(*args, **kwargs):
            nonlocal call_count
            result = quality_results[min(call_count, len(quality_results) - 1)]
            call_count += 1
            return result
        
        with patch.object(evaluator.quality_controller, 'validate_evaluation', side_effect=mock_validate_evaluation):
            with patch.object(evaluator.quality_controller, 'should_retry', return_value=False):  # Disable retries for simplicity
                evaluated_stories = evaluator.evaluate_stories(sample_stories, evaluation_config, 'test-model')
        
        # Verify all stories were processed
        assert len(evaluated_stories) == 3
        
        # Verify quality results are assigned
        assert evaluated_stories[0].quality_result.category == QualityCategory.COMPLETE
        assert evaluated_stories[1].quality_result.category == QualityCategory.INCOMPLETE
        assert evaluated_stories[2].quality_result.category == QualityCategory.COMPLETE
    
    def test_batch_evaluation_statistics_integration(self, mock_model_manager, 
                                                   quality_control_config, 
                                                   evaluation_config, 
                                                   sample_stories):
        """Test integration of quality control statistics with batch evaluation."""
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        
        # Mock quality controller to track metrics
        mock_quality_result = QualityResult(
            category=QualityCategory.COMPLETE,
            stop_reason='stop',
            confidence_score=0.85,
            issues=[],
            recommendations=[],
            should_retry=False,
            metadata={}
        )
        
        with patch.object(evaluator.quality_controller, 'validate_evaluation', return_value=mock_quality_result):
            evaluated_stories = evaluator.evaluate_stories(sample_stories, evaluation_config, 'test-model')
        
        # Get evaluation statistics
        stats = evaluator.get_evaluation_stats()
        
        # Verify quality control statistics are included
        assert 'quality_control' in stats
        quality_stats = stats['quality_control']
        assert quality_stats['enabled'] is True
        assert 'quality_rate' in quality_stats
        assert 'total_quality_evaluations' in quality_stats
        assert 'systematic_issues' in quality_stats
    
    @patch('pipeline.story_evaluator.logger')
    def test_quality_control_logging_integration(self, mock_logger, mock_model_manager, 
                                               quality_control_config, 
                                               evaluation_config, 
                                               sample_stories):
        """Test that quality control logging is properly integrated with batch evaluation."""
        evaluator = StoryEvaluator(mock_model_manager, quality_control_config)
        
        # Mock quality results with some issues
        mock_quality_result = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason='length',
            confidence_score=0.6,
            issues=['Response truncated'],
            recommendations=['Increase max_tokens'],
            should_retry=False,
            metadata={}
        )
        
        with patch.object(evaluator.quality_controller, 'validate_evaluation', return_value=mock_quality_result):
            evaluated_stories = evaluator.evaluate_stories(sample_stories, evaluation_config, 'test-model')
        
        # Verify quality control logging occurred
        # Check that info-level logs were called (quality control summary)
        info_calls = [call for call in mock_logger.info.call_args_list if 'Quality Control Summary' in str(call)]
        assert len(info_calls) > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])