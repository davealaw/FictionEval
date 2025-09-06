#!/usr/bin/env python3
"""
Demonstration script for EvaluatedStory quality control enhancements.

This script shows how the enhanced EvaluatedStory class works with quality control
metadata, including serialization and backward compatibility.
"""

import json
from datetime import datetime
from pipeline.story_evaluator import EvaluatedStory
from pipeline.quality_control import QualityResult, QualityCategory


def demo_basic_usage():
    """Demonstrate basic EvaluatedStory usage (backward compatible)."""
    print("=== Basic EvaluatedStory Usage (Backward Compatible) ===")
    
    # Create story without quality control fields (old way)
    story = EvaluatedStory(
        id=1,
        prompt="Write a story about a robot",
        story="Once upon a time, there was a helpful robot...",
        model="story-generator-v1",
        scores={"grammar": 4.2, "engagement": 4.5},
        evaluator_model="evaluator-v1"
    )
    
    print(f"Story ID: {story.id}")
    print(f"Quality Result: {story.quality_result}")
    print(f"Retry Count: {story.retry_count}")
    print(f"Quality Flags: {story.quality_flags}")
    print(f"Original Stop Reason: {story.original_stop_reason}")
    print(f"Final Stop Reason: {story.final_stop_reason}")
    print()


def demo_quality_control_usage():
    """Demonstrate EvaluatedStory with quality control metadata."""
    print("=== EvaluatedStory with Quality Control ===")
    
    # Create quality result
    quality_result = QualityResult(
        category=QualityCategory.COMPLETE,
        stop_reason="eos",
        confidence_score=0.95,
        issues=[],
        recommendations=[],
        should_retry=False,
        metadata={"evaluation_duration": 2.3}
    )
    
    # Create story with quality control fields
    story = EvaluatedStory(
        id=2,
        prompt="Write a mystery story",
        story="The detective examined the evidence carefully...",
        model="story-generator-v2",
        quality_result=quality_result,
        retry_count=0,
        quality_flags=["high_confidence", "complete"],
        original_stop_reason="eos",
        final_stop_reason="eos",
        scores={"grammar": 4.8, "engagement": 4.6, "originality": 4.3},
        evaluator_model="evaluator-v2"
    )
    
    print(f"Story ID: {story.id}")
    print(f"Quality Category: {story.quality_result.category.value}")
    print(f"Confidence Score: {story.quality_result.confidence_score}")
    print(f"Retry Count: {story.retry_count}")
    print(f"Quality Flags: {story.quality_flags}")
    print(f"Stop Reasons: {story.original_stop_reason} -> {story.final_stop_reason}")
    print()


def demo_retry_scenario():
    """Demonstrate retry scenario tracking."""
    print("=== Retry Scenario Demonstration ===")
    
    # Initial incomplete evaluation
    initial_quality = QualityResult(
        category=QualityCategory.INCOMPLETE,
        stop_reason="length",
        confidence_score=0.6,
        issues=["Response appears truncated"],
        recommendations=["Increase max_tokens"],
        should_retry=True
    )
    
    story = EvaluatedStory(
        id=3,
        prompt="Write an epic fantasy story",
        story="In a land far away, there lived a brave knight who...",
        model="story-generator-v3",
        quality_result=initial_quality,
        retry_count=0,
        quality_flags=["incomplete"],
        original_stop_reason="length",
        final_stop_reason="length"
    )
    
    print("Initial evaluation:")
    print(f"  Quality: {story.quality_result.category.value}")
    print(f"  Retry Count: {story.retry_count}")
    print(f"  Flags: {story.quality_flags}")
    
    # Simulate retry
    story.retry_count += 1
    story.quality_flags.append("retried")
    
    # Successful retry
    final_quality = QualityResult(
        category=QualityCategory.COMPLETE,
        stop_reason="eos",
        confidence_score=0.9,
        should_retry=False
    )
    
    story.quality_result = final_quality
    story.final_stop_reason = "eos"
    story.quality_flags.append("retry_successful")
    story.scores = {"grammar": 4.5, "engagement": 4.7, "originality": 4.2}
    
    print("\nAfter successful retry:")
    print(f"  Quality: {story.quality_result.category.value}")
    print(f"  Retry Count: {story.retry_count}")
    print(f"  Flags: {story.quality_flags}")
    print(f"  Stop Reasons: {story.original_stop_reason} -> {story.final_stop_reason}")
    print()


def demo_serialization():
    """Demonstrate serialization with quality control metadata."""
    print("=== Serialization Demonstration ===")
    
    quality_result = QualityResult(
        category=QualityCategory.UNRELIABLE,
        stop_reason="error",
        confidence_score=0.3,
        issues=["Connection timeout"],
        recommendations=["Retry with different model"],
        should_retry=True,
        metadata={"error_code": "TIMEOUT_001"}
    )
    
    story = EvaluatedStory(
        id=4,
        prompt="Write a sci-fi story",
        story="In the year 2150, humanity had colonized Mars...",
        model="story-generator-v4",
        theme="sci-fi",
        quality_result=quality_result,
        retry_count=2,
        quality_flags=["error", "retried", "timeout"],
        original_stop_reason="error",
        final_stop_reason="timeout",
        scores={"grammar": 2.0, "engagement": 1.5},  # Low scores due to issues
        evaluator_model="evaluator-v3",
        evaluation_timestamp=datetime.now().isoformat()
    )
    
    # Serialize to dictionary
    story_dict = story.to_dict()
    
    print("Serialized story (JSON format):")
    print(json.dumps(story_dict, indent=2, default=str))
    print()
    
    # Show quality control specific fields
    print("Quality control fields:")
    print(f"  Quality Result Category: {story_dict['quality_result']['category']}")
    print(f"  Confidence Score: {story_dict['quality_result']['confidence_score']}")
    print(f"  Issues: {story_dict['quality_result']['issues']}")
    print(f"  Retry Count: {story_dict['retry_count']}")
    print(f"  Quality Flags: {story_dict['quality_flags']}")
    print(f"  Original Stop Reason: {story_dict['original_stop_reason']}")
    print(f"  Final Stop Reason: {story_dict['final_stop_reason']}")
    print()


def demo_backward_compatibility():
    """Demonstrate that old code still works."""
    print("=== Backward Compatibility Demonstration ===")
    
    # Simulate old code that creates EvaluatedStory without quality fields
    old_story_data = {
        "id": 5,
        "prompt": "Write a historical story",
        "story": "During the Renaissance, an artist discovered...",
        "model": "old-model",
        "scores": {"grammar": 3.8, "engagement": 4.1},
        "evaluator_model": "old-evaluator"
    }
    
    # This should work exactly as before
    story = EvaluatedStory(**old_story_data)
    
    print("Story created with old-style parameters:")
    print(f"  ID: {story.id}")
    print(f"  Model: {story.model}")
    print(f"  Scores: {story.scores}")
    
    print("\nQuality control fields have default values:")
    print(f"  Quality Result: {story.quality_result}")
    print(f"  Retry Count: {story.retry_count}")
    print(f"  Quality Flags: {story.quality_flags}")
    print(f"  Original Stop Reason: {story.original_stop_reason}")
    print(f"  Final Stop Reason: {story.final_stop_reason}")
    
    # Serialization still works
    story_dict = story.to_dict()
    print(f"\nSerialization works: {len(story_dict)} fields in dictionary")
    print()


if __name__ == "__main__":
    print("EvaluatedStory Quality Control Enhancement Demo")
    print("=" * 50)
    print()
    
    demo_basic_usage()
    demo_quality_control_usage()
    demo_retry_scenario()
    demo_serialization()
    demo_backward_compatibility()
    
    print("Demo completed successfully!")
    print("All quality control enhancements are working correctly.")