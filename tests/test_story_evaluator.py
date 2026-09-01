"""
Unit tests for the Story Evaluator module.

Tests cover evaluation functionality, JSON parsing edge cases, error handling,
and configuration customization.
"""

import sys
import pytest
import json
import time
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.story_evaluator import (
    StoryEvaluator, EvaluatedStory, StoryEvaluationError, 
    EvaluationParsingError
)
from config.pipeline_config import EvaluationConfig
from pipeline.model_manager import ModelManagerError


def valid_story(title: str = "Test Story") -> str:
    return (
        f"Title: {title}\n\n"
        "The train arrived before dawn, and Mara stepped onto the platform with only a canvas bag and a sealed letter. "
        "She followed the empty street to the harbor, where the tide was already pulling hard against the docks. "
        "By sunrise she understood why the town had asked for her and why she could not leave unchanged."
    )


# Global fixtures for all test classes
@pytest.fixture
def mock_model_manager():
    """Create a mock model manager for testing."""
    mock_manager = Mock()
    mock_manager.query_for_evaluation.return_value = (
        '{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good story"}',
        {"completion_tokens": 50}
    )
    mock_manager.load_model_if_needed.return_value = True
    mock_manager.get_cache_stats.return_value = {"cache_hits": 5}
    return mock_manager

@pytest.fixture
def evaluator(mock_model_manager):
    """Create a StoryEvaluator instance for testing."""
    return StoryEvaluator(mock_model_manager)

@pytest.fixture
def sample_config():
    """Create a sample evaluation configuration."""
    return EvaluationConfig(
        temperature=0.0,
        max_tokens=512,
        criteria=["grammar", "engagement", "originality", "character"],
        system_prompt="You are a literary critic."
    )

@pytest.fixture
def sample_story_data():
    """Create sample story data for testing."""
    return {
        "id": 1,
        "prompt": "Write a story about a robot",
        "story": valid_story("Bob of Tin Harbor"),
        "model": "test-model",
        "theme": "sci-fi",
        "time_period": "future",
        "generation_params": {"temperature": 0.7},
        "stats": {"generation_time": 2.5},
        "timestamp": "2024-01-01T12:00:00"
    }


class TestStoryEvaluator:
    """Test cases for StoryEvaluator class."""


class TestEvaluationPromptBuilding:
    """Test evaluation prompt building functionality."""
    
    def test_build_evaluation_prompt_default_criteria(self, evaluator, sample_config):
        """Test building evaluation prompt with default criteria."""
        story = "Test story content"
        prompt = evaluator._build_evaluation_prompt(story, sample_config)
        
        assert "Grammar and Spelling" in prompt
        assert "Engagement and Interest" in prompt
        assert "Originality and Avoidance of Tropes" in prompt
        assert "Character Depth and Consistency" in prompt
        assert story in prompt
        assert '"grammar": x' in prompt
        assert '"engagement": x' in prompt
        assert "You are a literary critic." not in prompt
    
    def test_build_evaluation_prompt_custom_criteria(self, evaluator):
        """Test building evaluation prompt with custom criteria."""
        config = EvaluationConfig(
            criteria=["plot", "dialogue", "setting"],
            system_prompt="Custom prompt"
        )
        story = "Test story"
        prompt = evaluator._build_evaluation_prompt(story, config)
        
        assert "Plot Structure and Pacing" in prompt
        assert "Dialogue Quality and Realism" in prompt
        assert "Setting Description and Atmosphere" in prompt
        assert '"plot": x' in prompt
        assert '"dialogue": x' in prompt
        assert '"setting": x' in prompt
        assert "Custom prompt" not in prompt
    
    def test_build_evaluation_prompt_unknown_criteria(self, evaluator):
        """Test building evaluation prompt with unknown criteria."""
        config = EvaluationConfig(criteria=["custom_criterion"])
        story = "Test story"
        prompt = evaluator._build_evaluation_prompt(story, config)
        
        assert "Custom_Criterion (1=poor, 5=excellent)" in prompt
        assert '"custom_criterion": x' in prompt


class TestJSONParsing:
    """Test JSON response parsing with various edge cases."""
    
    def test_parse_valid_json_response(self, evaluator):
        """Test parsing a valid JSON response."""
        response = '{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good story"}'
        criteria = ["grammar", "engagement", "originality", "character"]
        
        result = evaluator.parse_evaluation_response(response, criteria)
        
        assert result["grammar"] == 4.0
        assert result["engagement"] == 3.0
        assert result["originality"] == 5.0
        assert result["character"] == 4.0
        assert result["summary"] == "Good story"
        assert result["total_score"] == 4.0
    
    def test_parse_json_with_code_blocks(self, evaluator):
        """Test parsing JSON wrapped in code blocks."""
        response = '''Here's my evaluation:
        ```json
        {"grammar": 5, "engagement": 4, "originality": 3, "character": 4, "summary": "Well written"}
        ```'''
        criteria = ["grammar", "engagement", "originality", "character"]
        
        result = evaluator.parse_evaluation_response(response, criteria)
        
        assert result["grammar"] == 5.0
        assert result["total_score"] == 4.0
    
    def test_parse_json_with_extra_text(self, evaluator):
        """Test parsing JSON with extra text around it."""
        response = '''Based on my analysis, here's the evaluation:
        {"grammar": 3, "engagement": 5, "originality": 2, "character": 4, "summary": "Mixed quality"}
        This concludes my evaluation.'''
        criteria = ["grammar", "engagement", "originality", "character"]
        
        result = evaluator.parse_evaluation_response(response, criteria)
        
        assert result["grammar"] == 3.0
        assert result["engagement"] == 5.0
    
    def test_parse_malformed_json_fallback(self, evaluator):
        """Test fallback parsing for malformed JSON."""
        response = '''grammar: 4
        engagement: 3
        originality: 5
        character: 4
        Summary: This is a decent story with good character development.'''
        criteria = ["grammar", "engagement", "originality", "character"]
        
        result = evaluator.parse_evaluation_response(response, criteria)
        
        assert result["grammar"] == 4.0
        assert result["engagement"] == 3.0
        assert result["originality"] == 5.0
        assert result["character"] == 4.0
        assert "decent story" in result["summary"]
    
    def test_parse_partial_scores_with_defaults(self, evaluator):
        """Test parsing when some scores are missing."""
        response = '{"grammar": 4, "engagement": 3, "summary": "Partial evaluation"}'
        criteria = ["grammar", "engagement", "originality", "character"]
        
        result = evaluator.parse_evaluation_response(response, criteria)
        
        assert result["grammar"] == 4.0
        assert result["engagement"] == 3.0
        assert result["originality"] == 3.0  # Default value
        assert result["character"] == 3.0    # Default value
    
    def test_parse_invalid_score_values(self, evaluator):
        """Test handling of invalid score values."""
        response = '{"grammar": 10, "engagement": -1, "originality": "high", "character": 4, "summary": "Invalid scores"}'
        criteria = ["grammar", "engagement", "originality", "character"]
        
        # Should fall back to regex extraction when JSON parsing fails due to invalid values
        result = evaluator.parse_evaluation_response(response, criteria)
        
        # Check that we got fallback scores - invalid ones default to 3.0, valid ones are extracted
        assert result["grammar"] == 3.0  # Invalid (10 > 5), fallback to default
        assert result["engagement"] == 3.0  # Invalid (-1 < 1), fallback to default  
        assert result["originality"] == 3.0  # Invalid (string), fallback to default
        assert result["character"] == 4.0  # Valid score extracted by regex fallback
        assert "Invalid scores" in result["summary"]
    
    def test_parse_empty_response(self, evaluator):
        """Test handling of empty response."""
        criteria = ["grammar", "engagement"]
        
        with pytest.raises(EvaluationParsingError):
            evaluator.parse_evaluation_response("", criteria)
        
        with pytest.raises(EvaluationParsingError):
            evaluator.parse_evaluation_response(None, criteria)
    
    def test_parse_non_json_response(self, evaluator):
        """Test handling of completely non-JSON response."""
        response = "This is just plain text with no scores or structure."
        criteria = ["grammar", "engagement"]
        
        # A response with no scores must not masquerade as a neutral evaluation.
        with pytest.raises(EvaluationParsingError, match="none of the expected"):
            evaluator.parse_evaluation_response(response, criteria)

    def test_parse_unrelated_json_does_not_create_neutral_scores(self, evaluator):
        """Analysis JSON without rubric keys is not a successful evaluation."""
        response = '{"analysis": "The story has a clear arc", "summary": "Good"}'

        with pytest.raises(EvaluationParsingError, match="none of the expected"):
            evaluator.parse_evaluation_response(response, ["grammar", "engagement"])


class TestSingleStoryEvaluation:
    """Test single story evaluation functionality."""
    
    def test_evaluate_single_story_success(self, evaluator, mock_model_manager, sample_config, sample_story_data):
        """Test successful evaluation of a single story."""
        result = evaluator.evaluate_single_story(sample_story_data, sample_config, "evaluator-model")
        
        assert isinstance(result, EvaluatedStory)
        assert result.id == 1
        assert result.story == sample_story_data["story"]
        assert result.evaluator_model == "evaluator-model"
        assert result.scores is not None
        assert "grammar" in result.scores
        assert result.evaluation_timestamp is not None
        
        # Verify model manager was called correctly
        mock_model_manager.query_for_evaluation.assert_called_once()
        call_args = mock_model_manager.query_for_evaluation.call_args
        assert "evaluator-model" in call_args[1]["model_key"]
    
    def test_evaluate_failed_generation_story(self, evaluator, sample_config):
        """Test evaluation of a story that failed generation."""
        failed_story_data = {
            "id": 1,
            "prompt": "Test prompt",
            "story": "[GENERATION FAILED]",
            "model": "test-model"
        }
        
        result = evaluator.evaluate_single_story(failed_story_data, sample_config, "evaluator-model")
        
        assert result.scores is not None
        assert all(score == 0.0 for score in result.scores.values() if isinstance(score, (int, float)))

    def test_evaluate_skips_invalid_generation_metadata(self, evaluator, mock_model_manager, sample_config):
        """Non-empty stories with failed generation validation should not be evaluated."""
        invalid_story_data = {
            "id": 1,
            "prompt": "Test prompt",
            "story": "Title: Bad Output\n\nThis looks like a story, but it should not be evaluated.",
            "model": "test-model",
            "stats": {
                "story_validation": {
                    "passed": False,
                    "error_code": "meta_contamination",
                }
            },
        }

        result = evaluator.evaluate_single_story(invalid_story_data, sample_config, "evaluator-model")

        assert result.stats["evaluation_error"] == "invalid generation output"
        assert result.stats["skip_reason"] == "meta_contamination"
        mock_model_manager.query_for_evaluation.assert_not_called()

    def test_evaluate_skips_stale_positive_generation_metadata(self, evaluator, mock_model_manager, sample_config):
        """Stories should be revalidated before evaluation even if old metadata says passed=true."""
        invalid_story_data = {
            "id": 1,
            "prompt": "Test prompt",
            "story": (
                "Title: The Masque of Truth\n\n"
                "Thinking Process:\n"
                "1. Pick the strongest title.\n"
                "2. Draft the scenes afterward."
            ),
            "model": "test-model",
            "stats": {
                "story_validation": {
                    "passed": True,
                    "error_code": None,
                }
            },
        }

        result = evaluator.evaluate_single_story(invalid_story_data, sample_config, "evaluator-model")

        assert result.stats["evaluation_error"] == "invalid generation output"
        assert result.stats["skip_reason"] == "meta_contamination"
        mock_model_manager.query_for_evaluation.assert_not_called()
    
    def test_evaluate_single_story_model_error(self, evaluator, mock_model_manager, sample_config, sample_story_data):
        """Test handling of model manager errors during evaluation."""
        mock_model_manager.query_for_evaluation.side_effect = ModelManagerError("Model failed")
        
        with pytest.raises(ModelManagerError):
            evaluator.evaluate_single_story(sample_story_data, sample_config, "evaluator-model")
    
    def test_evaluate_single_story_parsing_error(self, evaluator, mock_model_manager, sample_config, sample_story_data):
        """Test handling of evaluation parsing errors."""
        # Return invalid JSON that can't be parsed
        mock_model_manager.query_for_evaluation.return_value = (
            "This is not valid JSON at all",
            {"completion_tokens": 20}
        )
        
        result = evaluator.evaluate_single_story(sample_story_data, sample_config, "evaluator-model")
        
        # A parsing failure must remain visible instead of becoming 3.0 scores.
        assert result.scores is not None
        assert all(result.scores[criterion] is None for criterion in sample_config.criteria)
        assert result.scores["parsing_error"] is True
        assert "evaluation_error" in result.stats


class TestBatchEvaluation:
    """Test batch story evaluation functionality."""
    
    def test_evaluate_stories_success(self, evaluator, mock_model_manager, sample_config):
        """Test successful batch evaluation."""
        stories = [
            {"id": 1, "story": valid_story("Story 1"), "prompt": "Prompt 1", "model": "gen-model"},
            {"id": 2, "story": valid_story("Story 2"), "prompt": "Prompt 2", "model": "gen-model"}
        ]
        
        results = evaluator.evaluate_stories(stories, sample_config, "evaluator-model")
        
        assert len(results) == 2
        assert all(isinstance(result, EvaluatedStory) for result in results)
        assert results[0].id == 1
        assert results[1].id == 2
        
        # Verify model loading was called
        mock_model_manager.load_model_if_needed.assert_called_with(
            "evaluator-model",
            backend="evaluator",
        )
    
    def test_evaluate_stories_empty_list(self, evaluator, sample_config):
        """Test batch evaluation with empty story list."""
        with pytest.raises(StoryEvaluationError, match="No stories provided"):
            evaluator.evaluate_stories([], sample_config, "evaluator-model")
    
    def test_evaluate_stories_no_model(self, evaluator, sample_config):
        """Test batch evaluation without specifying model."""
        stories = [{"id": 1, "story": valid_story("No Model"), "prompt": "Test", "model": "gen"}]
        
        with pytest.raises(StoryEvaluationError, match="No evaluator model"):
            evaluator.evaluate_stories(stories, sample_config, "")
    
    def test_evaluate_stories_model_loading_failure(self, evaluator, mock_model_manager, sample_config):
        """Test batch evaluation when model loading fails."""
        mock_model_manager.load_model_if_needed.side_effect = Exception("Model loading failed")
        stories = [{"id": 1, "story": valid_story("Load Failure"), "prompt": "Test", "model": "gen"}]
        
        with pytest.raises(StoryEvaluationError, match="Failed to load evaluator model"):
            evaluator.evaluate_stories(stories, sample_config, "evaluator-model")
    
    def test_evaluate_stories_partial_failures(self, evaluator, mock_model_manager, sample_config):
        """Test batch evaluation with some stories failing."""
        stories = [
            {"id": 1, "story": valid_story("Story 1"), "prompt": "Prompt 1", "model": "gen-model"},
            {"id": 2, "story": valid_story("Story 2"), "prompt": "Prompt 2", "model": "gen-model"}
        ]
        
        # Make the second evaluation fail
        def side_effect(*args, **kwargs):
            current = kwargs.get('current', 0)
            if current == 2:
                raise ModelManagerError("Model error for story 2")
            return ('{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good"}', 
                   {"completion_tokens": 50})
        
        mock_model_manager.query_for_evaluation.side_effect = side_effect
        
        results = evaluator.evaluate_stories(stories, sample_config, "evaluator-model")
        
        assert len(results) == 2
        assert results[0].scores["grammar"] == 4.0  # Successful evaluation
        assert results[1].scores["grammar"] == 0.0  # Failed evaluation with default scores


class TestConfigurationCustomization:
    """Test evaluation criteria customization from configuration."""
    
    def test_custom_criteria_evaluation(self, evaluator, mock_model_manager):
        """Test evaluation with custom criteria."""
        custom_config = EvaluationConfig(
            criteria=["plot", "dialogue", "setting", "theme"],
            system_prompt="Custom evaluation prompt"
        )
        
        mock_model_manager.query_for_evaluation.return_value = (
            '{"plot": 5, "dialogue": 4, "setting": 3, "theme": 4, "summary": "Custom evaluation"}',
            {"completion_tokens": 60}
        )
        
        story_data = {
            "id": 1,
            "story": valid_story("Custom Criteria"),
            "prompt": "Test prompt",
            "model": "gen-model"
        }
        
        result = evaluator.evaluate_single_story(story_data, custom_config, "evaluator-model")
        
        assert "plot" in result.scores
        assert "dialogue" in result.scores
        assert "setting" in result.scores
        assert "theme" in result.scores
        assert result.scores["plot"] == 5.0
        assert result.scores["total_score"] == 4.0
    
    def test_minimal_criteria_evaluation(self, evaluator, mock_model_manager):
        """Test evaluation with minimal criteria."""
        minimal_config = EvaluationConfig(criteria=["overall"])
        
        mock_model_manager.query_for_evaluation.return_value = (
            '{"overall": 4, "summary": "Single criterion evaluation"}',
            {"completion_tokens": 30}
        )
        
        story_data = {
            "id": 1,
            "story": valid_story("Minimal Criteria"),
            "prompt": "Test prompt", 
            "model": "gen-model"
        }
        
        result = evaluator.evaluate_single_story(story_data, minimal_config, "evaluator-model")
        
        assert len([k for k in result.scores.keys() if k != 'summary' and k != 'total_score']) == 1
        assert result.scores["overall"] == 4.0


class TestEvaluationStats:
    """Test evaluation statistics functionality."""
    
    def test_get_evaluation_stats(self, evaluator, mock_model_manager):
        """Test getting evaluation statistics."""
        stats = evaluator.get_evaluation_stats()
        
        assert "total_evaluations" in stats
        assert "model_manager_stats" in stats
        assert stats["total_evaluations"] == 0  # No evaluations run yet
        
        mock_model_manager.get_cache_stats.assert_called_once()
    
    def test_evaluation_count_tracking(self, evaluator, mock_model_manager, sample_config, sample_story_data):
        """Test that evaluation count is tracked correctly."""
        initial_stats = evaluator.get_evaluation_stats()
        assert initial_stats["total_evaluations"] == 0
        
        # Run an evaluation
        evaluator.evaluate_single_story(sample_story_data, sample_config, "evaluator-model")
        
        updated_stats = evaluator.get_evaluation_stats()
        assert updated_stats["total_evaluations"] == 1


class TestEvaluatedStoryDataClass:
    """Test EvaluatedStory dataclass functionality."""
    
    def test_evaluated_story_creation(self):
        """Test creating an EvaluatedStory instance."""
        story = EvaluatedStory(
            id=1,
            prompt="Test prompt",
            story="Test story",
            model="test-model",
            scores={"grammar": 4.0, "engagement": 3.0},
            evaluator_model="eval-model"
        )
        
        assert story.id == 1
        assert story.scores["grammar"] == 4.0
        assert story.evaluator_model == "eval-model"
    
    def test_evaluated_story_to_dict(self):
        """Test converting EvaluatedStory to dictionary."""
        story = EvaluatedStory(
            id=1,
            prompt="Test prompt",
            story="Test story",
            model="test-model",
            scores={"grammar": 4.0},
            evaluator_model="eval-model"
        )
        
        story_dict = story.to_dict()
        
        assert isinstance(story_dict, dict)
        assert story_dict["id"] == 1
        assert story_dict["scores"]["grammar"] == 4.0
        assert story_dict["evaluator_model"] == "eval-model"


if __name__ == "__main__":
    pytest.main([__file__])
