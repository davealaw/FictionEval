#!/usr/bin/env python3
"""
Demo script for batch evaluation quality control functionality.

This script demonstrates the enhanced batch evaluation capabilities including
quality control reporting, filtering, and analysis features.
"""

import logging
import json
from typing import List, Dict, Any
from unittest.mock import Mock

from pipeline.story_evaluator import StoryEvaluator, EvaluatedStory
from pipeline.model_manager import ModelManager
from pipeline.quality_control import (
    QualityController, QualityControlConfig, QualityResult, 
    QualityCategory, RetryPolicy
)
from config.pipeline_config import EvaluationConfig

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def create_mock_model_manager():
    """Create a mock model manager for demonstration."""
    manager = Mock(spec=ModelManager)
    
    # Mock different response patterns to simulate various quality scenarios
    responses = [
        # Complete response
        ('{"grammar": 4, "engagement": 4, "originality": 3, "character": 4, "summary": "Well-written fantasy story with good character development"}',
         {'stop_reason': 'stop', 'completion_tokens': 45, 'prompt_tokens': 120, 'total_tokens': 165, 'tokens_per_second': 22.5}),
        
        # Incomplete response (truncated)
        ('{"grammar": 3, "engagement": 4, "originality": 3, "character"',
         {'stop_reason': 'length', 'completion_tokens': 100, 'prompt_tokens': 120, 'total_tokens': 220, 'tokens_per_second': 20.0}),
        
        # Unreliable response (error)
        ('Error: Connection timeout',
         {'stop_reason': 'error', 'completion_tokens': 0, 'prompt_tokens': 120, 'total_tokens': 120, 'tokens_per_second': 0.0}),
        
        # Complete but low quality
        ('{"grammar": 2, "engagement": 2, "originality": 2, "character": 2, "summary": "Basic story"}',
         {'stop_reason': 'stop', 'completion_tokens': 25, 'prompt_tokens': 120, 'total_tokens': 145, 'tokens_per_second': 18.0}),
        
        # Complete high quality
        ('{"grammar": 5, "engagement": 5, "originality": 4, "character": 5, "summary": "Exceptional story with vivid descriptions and compelling characters"}',
         {'stop_reason': 'stop', 'completion_tokens': 60, 'prompt_tokens': 120, 'total_tokens': 180, 'tokens_per_second': 25.0})
    ]
    
    call_count = 0
    def mock_query(*args, **kwargs):
        nonlocal call_count
        response = responses[call_count % len(responses)]
        call_count += 1
        return response
    
    manager.query_model_with_validation.side_effect = mock_query
    manager.load_model_if_needed.return_value = True
    manager.get_cache_stats.return_value = {'hits': 15, 'misses': 3}
    
    return manager


def create_sample_stories() -> List[Dict[str, Any]]:
    """Create sample story data for demonstration."""
    return [
        {
            'id': 1,
            'prompt': 'Write a fantasy story about a dragon and a knight',
            'story': 'In the ancient kingdom of Eldoria, Sir Gareth faced the mighty dragon Pyraxis in an epic battle that would determine the fate of the realm. The dragon\'s scales gleamed like molten gold as it breathed fire across the battlefield...',
            'model': 'llama-3.2-3b',
            'theme': 'fantasy',
            'timestamp': '2024-01-01T10:00:00'
        },
        {
            'id': 2,
            'prompt': 'Write a sci-fi story about space exploration',
            'story': 'Captain Sarah Chen piloted the starship Horizon through the nebula, her crew of scientists eager to discover what lay beyond the cosmic veil. The ship\'s sensors detected unusual energy signatures...',
            'model': 'llama-3.2-3b',
            'theme': 'sci-fi',
            'timestamp': '2024-01-01T10:05:00'
        },
        {
            'id': 3,
            'prompt': 'Write a mystery story about a missing person',
            'story': 'Detective Martinez examined the empty apartment, noting the overturned chair and the open window. The missing person case was becoming more complex by the hour...',
            'model': 'llama-3.2-3b',
            'theme': 'mystery',
            'timestamp': '2024-01-01T10:10:00'
        },
        {
            'id': 4,
            'prompt': 'Write a romance story about unexpected love',
            'story': 'Emma never expected to fall in love at the coffee shop where she worked, but when Alex walked in with his warm smile and kind eyes, everything changed...',
            'model': 'llama-3.2-3b',
            'theme': 'romance',
            'timestamp': '2024-01-01T10:15:00'
        },
        {
            'id': 5,
            'prompt': 'Write an adventure story about treasure hunting',
            'story': 'The ancient map led Professor Williams deep into the Amazon rainforest, where legends spoke of a lost city filled with golden artifacts and mysterious powers...',
            'model': 'llama-3.2-3b',
            'theme': 'adventure',
            'timestamp': '2024-01-01T10:20:00'
        }
    ]


def demonstrate_batch_quality_control():
    """Demonstrate batch evaluation with quality control."""
    print("=" * 80)
    print("BATCH EVALUATION QUALITY CONTROL DEMONSTRATION")
    print("=" * 80)
    
    # Create configurations
    quality_config = QualityControlConfig(
        enabled=True,
        min_confidence_threshold=0.7,
        retry_policy=RetryPolicy(
            max_retries=2,
            retry_on_incomplete=True,
            retry_on_unreliable=True,
            retry_with_increased_tokens=True,
            token_increase_factor=1.5,
            retry_delay=0.1  # Short delay for demo
        )
    )
    
    evaluation_config = EvaluationConfig(
        criteria=['grammar', 'engagement', 'originality', 'character'],
        temperature=0.7,
        max_tokens=500
    )
    
    # Create mock model manager and evaluator
    mock_model_manager = create_mock_model_manager()
    evaluator = StoryEvaluator(mock_model_manager, quality_config)
    
    # Create sample stories
    sample_stories = create_sample_stories()
    
    print(f"\n📚 Evaluating {len(sample_stories)} stories with quality control enabled...")
    print(f"Quality Control Config:")
    print(f"  • Min confidence threshold: {quality_config.min_confidence_threshold}")
    print(f"  • Max retries: {quality_config.retry_policy.max_retries}")
    print(f"  • Retry on incomplete: {quality_config.retry_policy.retry_on_incomplete}")
    print(f"  • Retry on unreliable: {quality_config.retry_policy.retry_on_unreliable}")
    
    # Mock quality controller to return varied results
    quality_results = [
        QualityResult(QualityCategory.COMPLETE, 'stop', 0.9, [], [], False, {}),
        QualityResult(QualityCategory.INCOMPLETE, 'length', 0.5, ['Response truncated'], ['Increase max_tokens'], True, {}),
        QualityResult(QualityCategory.UNRELIABLE, 'error', 0.2, ['Connection error'], ['Retry evaluation'], True, {}),
        QualityResult(QualityCategory.COMPLETE, 'stop', 0.6, ['Low quality scores'], [], False, {}),
        QualityResult(QualityCategory.COMPLETE, 'stop', 0.95, [], [], False, {})
    ]
    
    call_count = 0
    def mock_validate_evaluation(*args, **kwargs):
        nonlocal call_count
        result = quality_results[call_count % len(quality_results)]
        call_count += 1
        return result
    
    # Mock the quality controller methods
    evaluator.quality_controller.validate_evaluation = mock_validate_evaluation
    evaluator.quality_controller.should_retry = lambda qr, attempt: qr.should_retry and attempt < 2
    
    # Perform batch evaluation
    evaluated_stories = evaluator.evaluate_stories(sample_stories, evaluation_config, 'qwen2.5-7b-instruct')
    
    print(f"\n✅ Batch evaluation completed! Processed {len(evaluated_stories)} stories.")
    
    # Demonstrate quality-based filtering
    print(f"\n🔍 QUALITY-BASED FILTERING DEMONSTRATION")
    print("-" * 50)
    
    # Filter by quality category
    complete_stories = evaluator.filter_evaluations_by_quality(evaluated_stories, quality_filter='complete')
    incomplete_stories = evaluator.filter_evaluations_by_quality(evaluated_stories, quality_filter='incomplete')
    unreliable_stories = evaluator.filter_evaluations_by_quality(evaluated_stories, quality_filter='unreliable')
    
    print(f"Complete evaluations: {len(complete_stories)}")
    print(f"Incomplete evaluations: {len(incomplete_stories)}")
    print(f"Unreliable evaluations: {len(unreliable_stories)}")
    
    # Filter by confidence threshold
    high_confidence_stories = evaluator.filter_evaluations_by_quality(
        evaluated_stories, quality_filter='all', min_confidence=0.8
    )
    print(f"High confidence evaluations (≥0.8): {len(high_confidence_stories)}")
    
    # Filter excluding retried stories
    non_retried_stories = evaluator.filter_evaluations_by_quality(
        evaluated_stories, quality_filter='all', exclude_retried=True
    )
    print(f"Non-retried evaluations: {len(non_retried_stories)}")
    
    # Demonstrate quality summary for export
    print(f"\n📊 QUALITY SUMMARY FOR EXPORT")
    print("-" * 50)
    
    quality_summary = evaluator.get_quality_summary_for_export(evaluated_stories)
    print(f"Total stories: {quality_summary['total_stories']}")
    print(f"Stories with quality data: {quality_summary['stories_with_quality_data']}")
    print(f"Quality coverage: {quality_summary['quality_coverage']:.1f}%")
    
    print(f"\nQuality Distribution:")
    for category, percentage in quality_summary['quality_percentages'].items():
        print(f"  • {category.title()}: {percentage:.1f}%")
    
    print(f"\nConfidence Statistics:")
    conf_stats = quality_summary['confidence_stats']
    print(f"  • Average confidence: {conf_stats['avg_confidence']:.2f}")
    print(f"  • Min confidence: {conf_stats['min_confidence']:.2f}")
    print(f"  • Max confidence: {conf_stats['max_confidence']:.2f}")
    
    print(f"\nRetry Statistics:")
    retry_stats = quality_summary['retry_stats']
    print(f"  • Total retries: {retry_stats['total_retries']}")
    print(f"  • Stories retried: {retry_stats['stories_retried']}")
    print(f"  • Retry rate: {retry_stats['retry_rate']:.1f}%")
    
    # Demonstrate evaluation statistics with quality control
    print(f"\n📈 EVALUATION STATISTICS WITH QUALITY CONTROL")
    print("-" * 50)
    
    eval_stats = evaluator.get_evaluation_stats()
    quality_control_stats = eval_stats.get('quality_control', {})
    
    if quality_control_stats.get('enabled'):
        print(f"Quality control enabled: ✅")
        print(f"Quality rate: {quality_control_stats.get('quality_rate', 0):.1%}")
        print(f"Total quality evaluations: {quality_control_stats.get('total_quality_evaluations', 0)}")
        print(f"Retry attempts: {quality_control_stats.get('retry_attempts', 0)}")
        print(f"Successful retries: {quality_control_stats.get('successful_retries', 0)}")
        print(f"Retry success rate: {quality_control_stats.get('retry_success_rate', 0):.1%}")
        
        # Show systematic issues if any
        systematic_issues = quality_control_stats.get('systematic_issues', [])
        if systematic_issues:
            print(f"\n⚠️  Systematic Issues Detected:")
            for issue in systematic_issues[:3]:  # Show first 3 issues
                print(f"  • {issue.get('description', 'Unknown issue')} (Severity: {issue.get('severity', 'unknown')})")
    else:
        print(f"Quality control enabled: ❌")
    
    # Show individual story details
    print(f"\n📋 INDIVIDUAL STORY QUALITY DETAILS")
    print("-" * 50)
    
    for i, story in enumerate(evaluated_stories[:3], 1):  # Show first 3 stories
        print(f"\nStory {story.id} ({story.theme}):")
        if story.quality_result:
            qr = story.quality_result
            print(f"  • Quality: {qr.category.value} (confidence: {qr.confidence_score:.2f})")
            print(f"  • Stop reason: {qr.stop_reason}")
            if qr.issues:
                print(f"  • Issues: {', '.join(qr.issues)}")
            if qr.recommendations:
                print(f"  • Recommendations: {', '.join(qr.recommendations)}")
        else:
            print(f"  • No quality data available")
        
        print(f"  • Retry count: {story.retry_count}")
        if story.quality_flags:
            print(f"  • Quality flags: {', '.join(story.quality_flags)}")
        
        if story.scores:
            total_score = story.scores.get('total_score', 0)
            print(f"  • Total score: {total_score:.2f}")
    
    print(f"\n🎉 Demonstration completed successfully!")
    print("=" * 80)


if __name__ == '__main__':
    demonstrate_batch_quality_control()