"""
Unit tests for EvaluatedStory quality control enhancements.

This module tests the quality control metadata fields added to EvaluatedStory
including serialization, backward compatibility, and data validation.
"""

import pytest
from dataclasses import asdict
from datetime import datetime
from typing import Dict, Any

from pipeline.story_evaluator import EvaluatedStory
from pipeline.quality_control import QualityResult, QualityCategory


class TestEvaluatedStoryQualityControl:
    """Test suite for EvaluatedStory quality control enhancements."""
    
    def test_evaluated_story_basic_creation(self):
        """Test basic EvaluatedStory creation without quality control fields."""
        story = EvaluatedStory(
            id=1,
            prompt="Test prompt",
            story="Test story content",
            model="test-model"
        )
        
        assert story.id == 1
        assert story.prompt == "Test prompt"
        assert story.story == "Test story content"
        assert story.model == "test-model"
        
        # Quality control fields should have default values
        assert story.quality_result is None
        assert story.retry_count == 0
        assert story.quality_flags == []
        assert story.original_stop_reason is None
        assert story.final_stop_reason is None
    
    def test_evaluated_story_with_quality_result(self):
        """Test EvaluatedStory creation with quality control metadata."""
        quality_result = QualityResult(
            category=QualityCategory.COMPLETE,
            stop_reason="eos",
            confidence_score=0.9,
            issues=[],
            recommendations=[],
            should_retry=False
        )
        
        story = EvaluatedStory(
            id=2,
            prompt="Test prompt",
            story="Test story content",
            model="test-model",
            quality_result=quality_result,
            retry_count=1,
            quality_flags=["high_confidence"],
            original_stop_reason="length",
            final_stop_reason="eos"
        )
        
        assert story.quality_result == quality_result
        assert story.retry_count == 1
        assert story.quality_flags == ["high_confidence"]
        assert story.original_stop_reason == "length"
        assert story.final_stop_reason == "eos"
    
    def test_evaluated_story_quality_flags_list(self):
        """Test that quality_flags properly handles list operations."""
        story = EvaluatedStory(
            id=3,
            prompt="Test prompt",
            story="Test story content",
            model="test-model"
        )
        
        # Test adding flags
        story.quality_flags.append("incomplete")
        story.quality_flags.append("retried")
        
        assert len(story.quality_flags) == 2
        assert "incomplete" in story.quality_flags
        assert "retried" in story.quality_flags
        
        # Test removing flags
        story.quality_flags.remove("incomplete")
        assert len(story.quality_flags) == 1
        assert "retried" in story.quality_flags
    
    def test_evaluated_story_serialization_without_quality_result(self):
        """Test serialization of EvaluatedStory without quality control data."""
        story = EvaluatedStory(
            id=4,
            prompt="Test prompt",
            story="Test story content",
            model="test-model",
            theme="fantasy",
            scores={"grammar": 4.5, "engagement": 3.8},
            evaluator_model="eval-model",
            evaluation_timestamp="2024-01-01T12:00:00"
        )
        
        result_dict = story.to_dict()
        
        # Check basic fields
        assert result_dict["id"] == 4
        assert result_dict["prompt"] == "Test prompt"
        assert result_dict["story"] == "Test story content"
        assert result_dict["model"] == "test-model"
        assert result_dict["theme"] == "fantasy"
        assert result_dict["scores"] == {"grammar": 4.5, "engagement": 3.8}
        
        # Check quality control fields have default values
        assert result_dict["quality_result"] is None
        assert result_dict["retry_count"] == 0
        assert result_dict["quality_flags"] == []
        assert result_dict["original_stop_reason"] is None
        assert result_dict["final_stop_reason"] is None
    
    def test_evaluated_story_serialization_with_quality_result(self):
        """Test serialization of EvaluatedStory with quality control data."""
        quality_result = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason="length",
            confidence_score=0.7,
            issues=["Response truncated"],
            recommendations=["Increase max_tokens"],
            should_retry=True,
            metadata={"original_length": 1000}
        )
        
        story = EvaluatedStory(
            id=5,
            prompt="Test prompt",
            story="Test story content",
            model="test-model",
            quality_result=quality_result,
            retry_count=2,
            quality_flags=["incomplete", "retried"],
            original_stop_reason="length",
            final_stop_reason="eos"
        )
        
        result_dict = story.to_dict()
        
        # Check quality control fields
        assert result_dict["retry_count"] == 2
        assert result_dict["quality_flags"] == ["incomplete", "retried"]
        assert result_dict["original_stop_reason"] == "length"
        assert result_dict["final_stop_reason"] == "eos"
        
        # Check quality_result serialization
        quality_dict = result_dict["quality_result"]
        assert quality_dict is not None
        assert quality_dict["category"] == "incomplete"
        assert quality_dict["stop_reason"] == "length"
        assert quality_dict["confidence_score"] == 0.7
        assert quality_dict["issues"] == ["Response truncated"]
        assert quality_dict["recommendations"] == ["Increase max_tokens"]
        assert quality_dict["should_retry"] is True
        assert quality_dict["metadata"] == {"original_length": 1000}
    
    def test_evaluated_story_backward_compatibility(self):
        """Test that existing code can create EvaluatedStory without quality fields."""
        # Simulate old code that doesn't know about quality control fields
        story_data = {
            "id": 6,
            "prompt": "Old prompt",
            "story": "Old story content",
            "model": "old-model",
            "scores": {"grammar": 3.0},
            "evaluator_model": "old-eval-model"
        }
        
        # Should be able to create story with just the old fields
        story = EvaluatedStory(**story_data)
        
        assert story.id == 6
        assert story.prompt == "Old prompt"
        assert story.story == "Old story content"
        assert story.model == "old-model"
        assert story.scores == {"grammar": 3.0}
        assert story.evaluator_model == "old-eval-model"
        
        # Quality control fields should have defaults
        assert story.quality_result is None
        assert story.retry_count == 0
        assert story.quality_flags == []
        assert story.original_stop_reason is None
        assert story.final_stop_reason is None
    
    def test_evaluated_story_asdict_compatibility(self):
        """Test that asdict() still works with the enhanced EvaluatedStory."""
        quality_result = QualityResult(
            category=QualityCategory.UNRELIABLE,
            stop_reason="error",
            confidence_score=0.3,
            issues=["Connection error"],
            recommendations=["Retry with different model"]
        )
        
        story = EvaluatedStory(
            id=7,
            prompt="Test prompt",
            story="Test story content",
            model="test-model",
            quality_result=quality_result,
            retry_count=1,
            quality_flags=["error", "retried"]
        )
        
        # Test using dataclasses.asdict directly
        result_dict = asdict(story)
        
        assert result_dict["id"] == 7
        assert result_dict["retry_count"] == 1
        assert result_dict["quality_flags"] == ["error", "retried"]
        
        # Note: asdict() will include the QualityResult as a nested dict
        # but won't call its to_dict() method, so we get the raw dataclass fields
        quality_dict = result_dict["quality_result"]
        assert quality_dict["category"] == QualityCategory.UNRELIABLE
        assert quality_dict["stop_reason"] == "error"
    
    def test_evaluated_story_retry_scenarios(self):
        """Test EvaluatedStory fields for retry scenarios."""
        # Initial evaluation with incomplete result
        initial_quality = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason="length",
            confidence_score=0.6,
            should_retry=True
        )
        
        story = EvaluatedStory(
            id=8,
            prompt="Test prompt",
            story="Test story content",
            model="test-model",
            quality_result=initial_quality,
            retry_count=0,
            original_stop_reason="length",
            final_stop_reason="length"  # Same as original initially
        )
        
        # Simulate retry
        story.retry_count += 1
        story.quality_flags.append("retried")
        
        # After successful retry
        final_quality = QualityResult(
            category=QualityCategory.COMPLETE,
            stop_reason="eos",
            confidence_score=0.9,
            should_retry=False
        )
        
        story.quality_result = final_quality
        story.final_stop_reason = "eos"
        story.quality_flags.append("retry_successful")
        
        # Verify retry tracking
        assert story.retry_count == 1
        assert story.original_stop_reason == "length"
        assert story.final_stop_reason == "eos"
        assert "retried" in story.quality_flags
        assert "retry_successful" in story.quality_flags
        assert story.quality_result.category == QualityCategory.COMPLETE
    
    def test_evaluated_story_multiple_retries(self):
        """Test EvaluatedStory with multiple retry attempts."""
        story = EvaluatedStory(
            id=9,
            prompt="Test prompt",
            story="Test story content",
            model="test-model",
            original_stop_reason="error"
        )
        
        # Simulate multiple retries
        for i in range(3):
            story.retry_count += 1
            story.quality_flags.append(f"retry_{i+1}")
        
        story.final_stop_reason = "eos"
        story.quality_flags.append("finally_successful")
        
        assert story.retry_count == 3
        assert story.original_stop_reason == "error"
        assert story.final_stop_reason == "eos"
        assert len(story.quality_flags) == 4  # 3 retries + final success
        assert "retry_1" in story.quality_flags
        assert "retry_2" in story.quality_flags
        assert "retry_3" in story.quality_flags
        assert "finally_successful" in story.quality_flags
    
    def test_evaluated_story_quality_flags_edge_cases(self):
        """Test edge cases for quality_flags field."""
        story = EvaluatedStory(
            id=10,
            prompt="Test prompt",
            story="Test story content",
            model="test-model"
        )
        
        # Test empty list behavior
        assert len(story.quality_flags) == 0
        assert story.quality_flags == []
        
        # Test duplicate flags
        story.quality_flags.extend(["flag1", "flag2", "flag1"])
        assert len(story.quality_flags) == 3
        assert story.quality_flags.count("flag1") == 2
        
        # Test clearing flags
        story.quality_flags.clear()
        assert len(story.quality_flags) == 0
    
    def test_evaluated_story_serialization_edge_cases(self):
        """Test serialization edge cases and error handling."""
        # Test with None quality_result
        story = EvaluatedStory(
            id=11,
            prompt="Test prompt",
            story="Test story content",
            model="test-model",
            quality_result=None
        )
        
        result_dict = story.to_dict()
        assert result_dict["quality_result"] is None
        
        # Test with empty quality_flags
        story.quality_flags = []
        result_dict = story.to_dict()
        assert result_dict["quality_flags"] == []
        
        # Test with None stop reasons
        story.original_stop_reason = None
        story.final_stop_reason = None
        result_dict = story.to_dict()
        assert result_dict["original_stop_reason"] is None
        assert result_dict["final_stop_reason"] is None
    
    def test_evaluated_story_complete_workflow(self):
        """Test a complete evaluation workflow with quality control."""
        # Initial story creation
        story = EvaluatedStory(
            id=12,
            prompt="Write a short story about time travel",
            story="Once upon a time, a scientist discovered...",
            model="story-generator-v1",
            theme="sci-fi",
            generation_params={"temperature": 0.8, "max_tokens": 500},
            stats={"generation_time": 2.5, "tokens": 150},
            timestamp="2024-01-01T10:00:00"
        )
        
        # First evaluation attempt - incomplete
        initial_quality = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason="length",
            confidence_score=0.6,
            issues=["Response appears truncated"],
            recommendations=["Increase max_tokens parameter"],
            should_retry=True
        )
        
        story.quality_result = initial_quality
        story.original_stop_reason = "length"
        story.final_stop_reason = "length"
        story.quality_flags.append("incomplete_evaluation")
        
        # Retry attempt
        story.retry_count = 1
        story.quality_flags.append("retried")
        
        # Final successful evaluation
        final_quality = QualityResult(
            category=QualityCategory.COMPLETE,
            stop_reason="eos",
            confidence_score=0.95,
            issues=[],
            recommendations=[],
            should_retry=False
        )
        
        story.quality_result = final_quality
        story.final_stop_reason = "eos"
        story.scores = {
            "grammar": 4.2,
            "engagement": 4.5,
            "originality": 3.8,
            "total_score": 4.17
        }
        story.evaluator_model = "evaluator-v2"
        story.evaluation_timestamp = "2024-01-01T10:05:00"
        story.quality_flags.append("evaluation_complete")
        
        # Verify complete workflow
        assert story.retry_count == 1
        assert story.original_stop_reason == "length"
        assert story.final_stop_reason == "eos"
        assert len(story.quality_flags) == 3
        assert story.quality_result.category == QualityCategory.COMPLETE
        assert story.scores["total_score"] == 4.17
        
        # Test serialization of complete workflow
        result_dict = story.to_dict()
        
        assert result_dict["retry_count"] == 1
        assert result_dict["original_stop_reason"] == "length"
        assert result_dict["final_stop_reason"] == "eos"
        assert len(result_dict["quality_flags"]) == 3
        assert result_dict["quality_result"]["category"] == "complete"
        assert result_dict["scores"]["total_score"] == 4.17


if __name__ == "__main__":
    pytest.main([__file__])