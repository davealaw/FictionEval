"""
Unit tests for the story generation engine with mocked LM Studio calls.
"""

import sys
import pytest
import json
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.story_generator import (
    StoryGenerator, StoryPrompt, GeneratedStory,
    StoryGenerationError, StoryValidationError
)
from config.pipeline_config import GenerationConfig
from pipeline.model_manager import ModelManager, ModelManagerError
from pipeline.story_validation import generation_succeeded, validate_story_candidate


class TestStoryPrompt:
    """Test cases for StoryPrompt class."""
    
    def test_story_prompt_creation(self):
        """Test basic StoryPrompt creation."""
        prompt = StoryPrompt(
            prompt="Write a story about adventure",
            theme="adventure",
            time_period="medieval"
        )
        
        assert prompt.prompt == "Write a story about adventure"
        assert prompt.theme == "adventure"
        assert prompt.time_period == "medieval"
        assert prompt.metadata is None
    
    def test_story_prompt_from_dict(self):
        """Test StoryPrompt creation from dictionary."""
        data = {
            "prompt": "Write a story about romance",
            "theme": "romance",
            "time_period": "victorian",
            "metadata": {"author": "test"}
        }
        
        prompt = StoryPrompt.from_dict(data)
        
        assert prompt.prompt == "Write a story about romance"
        assert prompt.theme == "romance"
        assert prompt.time_period == "victorian"
        assert prompt.metadata == {"author": "test"}
    
    def test_story_prompt_from_dict_minimal(self):
        """Test StoryPrompt creation from minimal dictionary."""
        data = {"prompt": "Write a story"}
        
        prompt = StoryPrompt.from_dict(data)
        
        assert prompt.prompt == "Write a story"
        assert prompt.theme is None
        assert prompt.time_period is None
        assert prompt.metadata is None


class TestGeneratedStory:
    """Test cases for GeneratedStory class."""
    
    def test_generated_story_creation(self):
        """Test basic GeneratedStory creation."""
        story = GeneratedStory(
            id=1,
            prompt="Write a story",
            story="Once upon a time...",
            model="test-model"
        )
        
        assert story.id == 1
        assert story.prompt == "Write a story"
        assert story.story == "Once upon a time..."
        assert story.model == "test-model"
    
    def test_generated_story_to_dict(self):
        """Test GeneratedStory serialization to dictionary."""
        story = GeneratedStory(
            id=1,
            prompt="Write a story",
            story="Once upon a time...",
            model="test-model",
            theme="fantasy",
            stats={"tokens": 100}
        )
        
        result = story.to_dict()
        
        assert result["id"] == 1
        assert result["prompt"] == "Write a story"
        assert result["story"] == "Once upon a time..."
        assert result["model"] == "test-model"
        assert result["theme"] == "fantasy"
        assert result["stats"] == {"tokens": 100}


class TestStoryGenerator:
    """Test cases for StoryGenerator class."""
    
    @pytest.fixture
    def mock_model_manager(self):
        """Create a mock ModelManager for testing."""
        mock_manager = Mock(spec=ModelManager)
        mock_manager.query_for_generation.return_value = (
            "This is a generated story with proper length and structure. It has multiple sentences. The story continues with more content to meet validation requirements.",
            {"completion_tokens": 50, "prompt_tokens": 20, "total_tokens": 70}
        )
        return mock_manager
    
    @pytest.fixture
    def story_generator(self, mock_model_manager):
        """Create a StoryGenerator instance with mocked dependencies."""
        return StoryGenerator(mock_model_manager)
    
    @pytest.fixture
    def sample_config(self):
        """Create a sample GenerationConfig for testing."""
        return GenerationConfig(
            temperature=0.7,
            max_tokens=1000,
            system_prompt="You are a creative writer."
        )
    
    @pytest.fixture
    def sample_prompt(self):
        """Create a sample StoryPrompt for testing."""
        return StoryPrompt(
            prompt="Write a story about adventure",
            theme="adventure",
            time_period="medieval"
        )
    
    def test_validate_generated_story_valid(self, story_generator):
        """Test story validation with valid story."""
        valid_story = "This is a great story. It has multiple sentences. The plot develops nicely."
        
        assert story_generator.validate_generated_story(valid_story) is True
    
    def test_validate_generated_story_too_short(self, story_generator):
        """Test story validation with too short story."""
        short_story = "Short."
        
        assert story_generator.validate_generated_story(short_story) is False
    
    def test_validate_generated_story_empty(self, story_generator):
        """Test story validation with empty story."""
        assert story_generator.validate_generated_story("") is False
        assert story_generator.validate_generated_story(None) is False
    
    def test_validate_generated_story_failure_indicators(self, story_generator):
        """Test story validation with failure indicators."""
        failure_stories = [
            "I cannot write this story because it's inappropriate.",
            "I can't generate content like this.",
            "As an AI, I'm unable to create this content.",
            "I apologize, but I cannot fulfill this request."
        ]
        
        for story in failure_stories:
            assert story_generator.validate_generated_story(story) is False
    
    def test_validate_generated_story_insufficient_structure(self, story_generator):
        """Test story validation with insufficient sentence structure."""
        no_structure = "This is just one long sentence without proper punctuation or structure"
        
        assert story_generator.validate_generated_story(no_structure) is False
    
    def test_prepare_generation_prompt_with_context(self, story_generator, sample_config, sample_prompt):
        """Test prompt preparation with context metadata."""
        result = story_generator._prepare_generation_prompt(sample_prompt, sample_config)
        
        assert "Theme: adventure" in result
        assert "Time Period: medieval" in result
        assert "Write a story about adventure" in result
        assert "You are a creative writer." not in result
        assert "{concise title}" not in result
        assert "{full story prose}" not in result
        assert "{story}" not in result
    
    def test_prepare_generation_prompt_without_context(self, story_generator, sample_config):
        """Test prompt preparation without context metadata."""
        prompt = StoryPrompt(prompt="Write a story")
        result = story_generator._prepare_generation_prompt(prompt, sample_config)
        
        assert "Write a story" in result
        assert "Theme:" not in result
        assert "Time Period:" not in result
        assert "You are a creative writer." not in result
        assert "{story}" not in result

    def test_prepare_continuation_prompt_avoids_literal_placeholders(
        self,
        story_generator,
        sample_config,
        sample_prompt,
    ):
        """Continuation prompts should avoid brace-style placeholders."""
        result = story_generator._prepare_continuation_prompt(
            sample_prompt,
            sample_config,
            "Title: The Opening\n\nA partial story already exists.",
        )

        assert "{continuation prose}" not in result
        assert "{story}" not in result
        assert "brace-delimited placeholders" not in result
        assert "OUTPUT CONTRACT" not in result
        assert "<<<BEGIN_STORY>>>" not in result
        assert "<<<END_STORY>>>" not in result
    
    def test_generate_single_story_success(self, story_generator, mock_model_manager, 
                                         sample_config, sample_prompt):
        """Test successful single story generation."""
        result = story_generator.generate_single_story(
            sample_prompt, sample_config, "test-model", 1
        )
        
        assert isinstance(result, GeneratedStory)
        assert result.id == 1
        assert result.prompt == sample_prompt.prompt
        assert result.model == "test-model"
        assert result.theme == sample_prompt.theme
        assert result.time_period == sample_prompt.time_period
        assert result.generation_params is not None
        assert result.stats is not None
        assert result.timestamp is not None
        
        # Verify model manager was called correctly
        mock_model_manager.query_for_generation.assert_called_once()

    def test_generate_single_story_continuation_missing_end_marker(self, story_generator, mock_model_manager,
                                                                 sample_config, sample_prompt):
        """Test continuation when END marker is missing."""
        first_response = (
            "<<<BEGIN_STORY>>>\n"
            "Title: The Cutoff\n\n"
            "Sentence one. Sentence two. Sentence three stretches on with extra detail about the market, "
            "the wind, and the narrow street so the response crosses the continuation threshold and feels midstream"
        )
        continuation_response = (
            "Continuation sentence one. Continuation sentence two. Continuation sentence three.\n"
            "<<<END_STORY>>>"
        )

        mock_model_manager.query_for_generation.side_effect = [
            (first_response, {"completion_tokens": 120, "stop_reason": "length"}),
            (continuation_response, {"completion_tokens": 60, "stop_reason": "stop"}),
        ]

        result = story_generator.generate_single_story(
            sample_prompt, sample_config, "test-model", 1
        )

        assert mock_model_manager.query_for_generation.call_count == 2
        assert "<<<BEGIN_STORY>>>" not in result.story
        assert "<<<END_STORY>>>" not in result.story
        assert result.story.startswith("Title: The Cutoff")
        assert "Sentence one." in result.story
        assert "Continuation sentence one." in result.story

    def test_generate_single_story_continues_after_prompt_echo_example_block(
        self,
        story_generator,
        mock_model_manager,
        sample_config,
        sample_prompt,
    ):
        """Continue the real story when an earlier example block already contains END."""
        first_response = (
            "Planning text about the required format.\n"
            "<<<BEGIN_STORY>>>\n"
            "Title: Example Title\n\n"
            "[Story]\n"
            "<<<END_STORY>>>\n"
            "Now writing the actual response.\n"
            "<<<BEGIN_STORY>>>\n"
            "Title: The Real Story\n\n"
            "This is the real story. It has several sentences. It keeps moving through the scene with enough detail to exceed the continuation threshold while remaining unfinished at the end of the response"
        )
        continuation_response = (
            "The continuation arrives. The conflict resolves. The final sentence closes the story.\n"
            "<<<END_STORY>>>"
        )

        mock_model_manager.query_for_generation.side_effect = [
            (first_response, {"completion_tokens": 120, "stop_reason": "max_tokens"}),
            (continuation_response, {"completion_tokens": 40, "stop_reason": "eos"}),
        ]

        result = story_generator.generate_single_story(
            sample_prompt, sample_config, "test-model", 1
        )

        assert mock_model_manager.query_for_generation.call_count == 2
        assert result.story.startswith("Title: The Real Story")
        assert "[Story]" not in result.story
        assert "The continuation arrives." in result.story

    def test_generate_single_story_contract_retry_on_placeholder_output(
        self,
        story_generator,
        mock_model_manager,
        sample_config,
        sample_prompt,
    ):
        """Retry when the model echoes template placeholders instead of a story."""
        placeholder_response = (
            "Thinking Process:\nPlan the story.\n"
            "<<<BEGIN_STORY>>>\nTitle: ...\n\n{story}\n<<<END_STORY>>>"
        )
        repaired_response = (
            "<<<BEGIN_STORY>>>\n"
            "Title: The Repaired Story\n\n"
            "This is a complete story. It has multiple sentences. The plot resolves cleanly.\n"
            "<<<END_STORY>>>"
        )
        mock_model_manager.query_for_generation.side_effect = [
            (placeholder_response, {"completion_tokens": 80, "stop_reason": "eos"}),
            (repaired_response, {"completion_tokens": 120, "stop_reason": "eos"}),
        ]

        result = story_generator.generate_single_story(
            sample_prompt, sample_config, "test-model", 1
        )

        assert mock_model_manager.query_for_generation.call_count == 2
        assert result.story.startswith("Title: The Repaired Story")
        assert "{story}" not in result.story
        assert result.stats["contract_retry"]["attempted"] is True
        assert result.stats["prompt_tokens"] == 0
        assert result.stats["completion_tokens"] == 200

    def test_generate_single_story_continues_after_meta_contamination_mid_story(
        self,
        story_generator,
        mock_model_manager,
        sample_config,
        sample_prompt,
    ):
        """Continuation should use the clean prefix when reasoning text interrupts the story."""
        first_response = (
            "<<<BEGIN_STORY>>>\n"
            "Title: The Charleston Conjuring\n\n"
            "Barnaby finally reached the stage, coat tails flying behind him. "
            "The orchestra hit a sour note. The crowd leaned forward. He opened the valise and found exactly what he feared,\n"
            "Here's a thinking process:\n"
            "1. **Analyze User Input:** continue from the last line.\n"
            "2. **Review and Refine:** finish at the target length.\n"
            "<<<END_STORY>>>"
        )
        continuation_response = (
            "a raccoon wearing the mayor's cufflinks. He improvised the rest of the act with a grin. "
            "By curtain call, the room was howling and Barnaby finally knew he belonged there.\n"
            "<<<END_STORY>>>"
        )
        mock_model_manager.query_for_generation.side_effect = [
            (first_response, {"completion_tokens": 140, "stop_reason": "max_tokens"}),
            (continuation_response, {"completion_tokens": 70, "stop_reason": "eos"}),
        ]

        result = story_generator.generate_single_story(
            sample_prompt, sample_config, "test-model", 1
        )

        assert mock_model_manager.query_for_generation.call_count == 2
        assert "thinking process" not in result.story.lower()
        assert "Analyze User Input" not in result.story
        assert "a raccoon wearing the mayor's cufflinks." in result.story
        assert result.stats["story_validation"]["passed"] is True

    def test_generate_single_story_retries_full_prompt_with_more_tokens_on_cap_pressure(
        self,
        story_generator,
        mock_model_manager,
        sample_config,
        sample_prompt,
    ):
        """Retry the full prompt with a larger budget when the first pass clearly hit the cap."""
        first_response = (
            "<<<BEGIN_STORY>>>\n"
            "Title: The Short Budget\n\n"
            "Sentence one opens in the market with a burst of noise and smoke. "
            "Sentence two follows the heroine through the crowd as she chases the missing map. "
            "Sentence three slows just enough to show the bridge swaying in the storm. "
            "Sentence four reaches the turning point and keeps going without landing the ending"
        )
        retried_response = (
            "<<<BEGIN_STORY>>>\n"
            "Title: The Right Budget\n\n"
            "This is a complete story. It has multiple sentences. The ending lands cleanly.\n"
            "<<<END_STORY>>>"
        )
        mock_model_manager.query_for_generation.side_effect = [
            (
                first_response,
                {
                    "prompt_tokens": 10,
                    "completion_tokens": sample_config.max_tokens,
                    "total_tokens": sample_config.max_tokens + 10,
                    "stop_reason": "max_tokens",
                },
            ),
            (
                retried_response,
                {
                    "prompt_tokens": 11,
                    "completion_tokens": 1200,
                    "total_tokens": 1211,
                    "stop_reason": "eos",
                },
            ),
        ]

        result = story_generator.generate_single_story(
            sample_prompt, sample_config, "test-model", 1
        )

        assert mock_model_manager.query_for_generation.call_count == 2
        retry_call = mock_model_manager.query_for_generation.call_args_list[1]
        assert retry_call.kwargs["config"].max_tokens == 1500
        assert result.generation_params["effective_max_tokens"] == 1500
        assert result.generation_params["adaptive_token_retry_used"] is True
        assert result.stats["token_retry"]["attempted"] is True
        assert result.stats["prompt_tokens"] == 21
        assert result.stats["completion_tokens"] == 2200
        assert result.story.startswith("Title: The Right Budget")

    def test_generate_single_story_skips_token_retry_for_placeholder_output(
        self,
        story_generator,
        mock_model_manager,
        sample_config,
        sample_prompt,
    ):
        """Do not treat placeholder/template output as a token-budget problem."""
        placeholder_response = (
            "<<<BEGIN_STORY>>>\n"
            "Title: ...\n\n"
            "{story}\n\n"
            "Do not forget to add the actual prose later because this is only a placeholder block.\n"
            "<<<END_STORY>>>"
        )
        repaired_response = (
            "<<<BEGIN_STORY>>>\n"
            "Title: Repaired\n\n"
            "This is a complete story. It has multiple sentences. The ending resolves well.\n"
            "<<<END_STORY>>>"
        )
        mock_model_manager.query_for_generation.side_effect = [
            (
                placeholder_response,
                {
                    "prompt_tokens": 10,
                    "completion_tokens": sample_config.max_tokens,
                    "total_tokens": sample_config.max_tokens + 10,
                    "stop_reason": "max_tokens",
                },
            ),
            (
                repaired_response,
                {
                    "prompt_tokens": 12,
                    "completion_tokens": 140,
                    "total_tokens": 152,
                    "stop_reason": "eos",
                },
            ),
        ]

        result = story_generator.generate_single_story(
            sample_prompt, sample_config, "test-model", 1
        )

        assert mock_model_manager.query_for_generation.call_count == 2
        retry_call = mock_model_manager.query_for_generation.call_args_list[1]
        assert retry_call.kwargs["config"].max_tokens == sample_config.max_tokens
        assert "token_retry" not in result.stats
        assert result.stats["contract_retry"]["attempted"] is True
        assert result.story.startswith("Title: Repaired")

    def test_generate_single_story_scales_continuation_budget_to_remaining_target_length(
        self,
        story_generator,
        mock_model_manager,
    ):
        """Continuation should not reuse the full base cap when only a small tail remains."""
        config = GenerationConfig(
            temperature=0.7,
            max_tokens=5000,
            system_prompt="You are a creative writer.",
        )
        prompt = StoryPrompt(
            prompt="Write a complete story of approximately 1800 words about adventure set in medieval times.",
            theme="adventure",
            time_period="medieval times",
        )
        body = "This is another sentence. " * 350
        first_response = (
            "<<<BEGIN_STORY>>>\n"
            "Title: Almost There\n\n"
            f"{body}"
        )
        continuation_response = (
            "The final paragraphs brought the quest home. The hero returned changed. "
            "The last line closed the story.\n"
            "<<<END_STORY>>>"
        )
        mock_model_manager.query_for_generation.side_effect = [
            (
                first_response,
                {
                    "prompt_tokens": 20,
                    "completion_tokens": 3200,
                    "total_tokens": 3220,
                    "stop_reason": "max_tokens",
                },
            ),
            (
                continuation_response,
                {
                    "prompt_tokens": 30,
                    "completion_tokens": 200,
                    "total_tokens": 230,
                    "stop_reason": "eos",
                },
            ),
        ]

        result = story_generator.generate_single_story(
            prompt, config, "test-model", 1
        )

        assert mock_model_manager.query_for_generation.call_count == 2
        continuation_call = mock_model_manager.query_for_generation.call_args_list[1]
        assert continuation_call.kwargs["config"].max_tokens < config.max_tokens
        assert continuation_call.kwargs["config"].max_tokens >= 256
        assert result.stats["continuation"]["max_tokens"] == continuation_call.kwargs["config"].max_tokens
        assert result.story.startswith("Title: Almost There")
        assert "The last line closed the story." in result.story

    def test_should_attempt_ending_repair_for_long_trimmed_prefix(
        self,
        story_generator,
        sample_config,
    ):
        """Long clean prefixes with truncation-like ending drift should qualify for ending repair."""
        body = (
            (
                "Mara crossed the rail yard with soot on her sleeves and a forged pass in her pocket. "
                "Every guard tower burned with cold white light while the river pressed black against the embankment. "
            ) * 34
            + "Mara reached the switch tower and pulled the hidden lever while the minister's train screamed toward the bridge"
        )
        result = validate_story_candidate(
            "<<<BEGIN_STORY>>>\n"
            "Title: Smoke and Steel\n\n"
            f"{body}\n\n"
            "We need to finish the story with a final confrontation and a clean ending.\n"
            "<<<END_STORY>>>",
            stop_reason="max_tokens",
        )

        should_repair, reason = story_generator._should_attempt_ending_repair(
            result,
            {"stop_reason": "max_tokens"},
            sample_config,
        )

        assert result.error_code == "meta_contamination"
        assert result.word_count >= sample_config.ending_repair_min_words
        assert should_repair is True
        assert "meta_contamination" in reason

    def test_generate_single_story_repairs_long_truncated_prefix_with_short_ending_pass(
        self,
        story_generator,
        mock_model_manager,
        sample_config,
        sample_prompt,
    ):
        """Use ending repair when a long story prefix keeps drifting during continuation-based recovery."""
        placeholder_response = (
            "Thinking Process:\nThis placeholder response is intentionally long enough to trigger a repair retry.\n"
            "<<<BEGIN_STORY>>>\n"
            "Title: ...\n\n"
            "{story}\n"
            "<<<END_STORY>>>"
        )
        body = (
            (
                "Mara crossed the rail yard with soot on her sleeves and a forged pass in her pocket. "
                "Every guard tower burned with cold white light while the river pressed black against the embankment. "
            ) * 34
            + "Mara reached the switch tower and pulled the hidden lever while the minister's train screamed toward the bridge"
        )
        retry_response = (
            "<<<BEGIN_STORY>>>\n"
            "Title: Smoke and Steel\n\n"
            f"{body}\n\n"
            "We need to finish the story with a final confrontation and a clean ending.\n"
            "<<<END_STORY>>>"
        )
        retry_continuation_response = (
            "I need to finish this carefully, but first I should outline the final confrontation and landing.\n"
        )
        ending_repair_response = (
            "At the switchyard tower, Mara tore the forged orders in half and fed them to the furnace before the minister "
            "could seize them back. When dawn broke over the river, the city heard the whistles fall silent for the first "
            "time in twenty years, and she finally let herself believe the smoke would lift.\n"
        )
        mock_model_manager.query_for_generation.side_effect = [
            (
                placeholder_response,
                {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30, "stop_reason": "eos"},
            ),
            (
                retry_response,
                {"prompt_tokens": 12, "completion_tokens": 400, "total_tokens": 412, "stop_reason": "max_tokens"},
            ),
            (
                retry_continuation_response,
                {"prompt_tokens": 14, "completion_tokens": 120, "total_tokens": 134, "stop_reason": "max_tokens"},
            ),
            (
                ending_repair_response,
                {"prompt_tokens": 16, "completion_tokens": 180, "total_tokens": 196, "stop_reason": "eos"},
            ),
        ]

        result = story_generator.generate_single_story(
            sample_prompt, sample_config, "test-model", 1
        )

        assert mock_model_manager.query_for_generation.call_count == 4
        ending_call = mock_model_manager.query_for_generation.call_args_list[3]
        assert ending_call.kwargs["config"].max_tokens < sample_config.max_tokens
        assert result.stats["contract_retry"]["attempted"] is True
        assert result.stats["ending_repair"]["attempted"] is True
        assert result.stats["ending_repair"]["used"] is True
        assert result.generation_params["ending_repair_used"] is True
        assert "I need to finish this carefully" not in result.story
        assert "the smoke would lift." in result.story

    def test_generate_single_story_retries_instead_of_continuing_titleless_meta_prefix(
        self,
        story_generator,
        mock_model_manager,
        sample_config,
        sample_prompt,
    ):
        """Do not continue a title-less, non-prose prefix; regenerate from scratch instead."""
        meta_response = (
            "<<<BEGIN_STORY>>>\n"
            "`. Format includes a title.\n"
            "` This is likely a placeholder or error in the prompt. I should treat it as the starting point, "
            "but since it's just a meta-instruction, I'll need to start the story properly while acknowledging "
            "the constraint.\n"
            "- Constraint 2: Return only new story prose.\n"
            "- Constraint 3: Do not restart the story.\n"
            "- Constraint 4: Do not repeat the title.\n"
            "<<<END_STORY>>>"
        )
        repaired_response = (
            "<<<BEGIN_STORY>>>\n"
            "Title: The Real Story\n\n"
            "This is the actual story. It has multiple sentences. The ending arrives cleanly.\n"
            "<<<END_STORY>>>"
        )
        mock_model_manager.query_for_generation.side_effect = [
            (
                meta_response,
                {"prompt_tokens": 10, "completion_tokens": 900, "total_tokens": 910, "stop_reason": "eos"},
            ),
            (
                repaired_response,
                {"prompt_tokens": 12, "completion_tokens": 120, "total_tokens": 132, "stop_reason": "eos"},
            ),
        ]

        result = story_generator.generate_single_story(
            sample_prompt, sample_config, "test-model", 1
        )

        assert mock_model_manager.query_for_generation.call_count == 2
        assert "continuation" not in result.stats
        assert result.stats["contract_retry"]["attempted"] is True
        assert result.story.startswith("Title: The Real Story")

    def test_generate_single_story_contract_retry_aggregates_attempt_stats(
        self,
        story_generator,
        mock_model_manager,
        sample_config,
        sample_prompt,
    ):
        """Retry stats should include the failed first pass plus the repaired pass exactly once."""
        placeholder_response = (
            "Thinking Process:\nThis placeholder response is intentionally long enough to trigger a repair retry.\n"
            "<<<BEGIN_STORY>>>\nTitle: ...\n\n{story}\n<<<END_STORY>>>"
        )
        repaired_response = (
            "<<<BEGIN_STORY>>>\n"
            "Title: Counted Once\n\n"
            "This is a complete story. It has multiple sentences. The ending resolves well.\n"
            "<<<END_STORY>>>"
        )
        mock_model_manager.query_for_generation.side_effect = [
            (
                placeholder_response,
                {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30, "stop_reason": "eos"},
            ),
            (
                repaired_response,
                {"prompt_tokens": 11, "completion_tokens": 21, "total_tokens": 32, "stop_reason": "eos"},
            ),
        ]

        result = story_generator.generate_single_story(
            sample_prompt, sample_config, "test-model", 1
        )

        assert result.stats["prompt_tokens"] == 21
        assert result.stats["completion_tokens"] == 41
        assert result.stats["total_tokens"] == 62

    def test_generate_single_story_strips_reasoning_from_successful_output(
        self,
        story_generator,
        mock_model_manager,
        sample_config,
        sample_prompt,
    ):
        """Store only the cleaned story when reasoning leaks before valid markers."""
        response = (
            "Thinking Process:\nOutline the story.\n"
            "<<<BEGIN_STORY>>>\nTitle: Clean Output\n\n"
            "This is the story itself. It has multiple sentences. It ends as a real story.\n"
            "<<<END_STORY>>>"
        )
        mock_model_manager.query_for_generation.return_value = (
            response,
            {"completion_tokens": 90, "stop_reason": "eos"},
        )

        result = story_generator.generate_single_story(
            sample_prompt, sample_config, "test-model", 1
        )

        assert "Thinking Process" not in result.story
        assert result.story.startswith("Title: Clean Output")
        assert result.stats["clean_story_length"] == len(result.story)
    
    def test_generate_single_story_validation_failure(self, story_generator, mock_model_manager,
                                                    sample_config, sample_prompt):
        """Test single story generation with validation failure."""
        # Mock a response that will fail validation
        mock_model_manager.query_for_generation.return_value = (
            "Short", {"completion_tokens": 1}
        )
        
        with pytest.raises(StoryValidationError):
            story_generator.generate_single_story(
                sample_prompt, sample_config, "test-model", 1
            )
    
    def test_generate_single_story_model_error(self, story_generator, mock_model_manager,
                                             sample_config, sample_prompt):
        """Test single story generation with model error."""
        mock_model_manager.query_for_generation.side_effect = ModelManagerError("Model failed")
        
        with pytest.raises(ModelManagerError):
            story_generator.generate_single_story(
                sample_prompt, sample_config, "test-model", 1
            )
    
    def test_generate_stories_success(self, story_generator, mock_model_manager,
                                    sample_config):
        """Test successful batch story generation."""
        prompts = [
            StoryPrompt(prompt="Story 1", theme="adventure"),
            StoryPrompt(prompt="Story 2", theme="romance"),
            StoryPrompt(prompt="Story 3", theme="mystery")
        ]
        
        results = story_generator.generate_stories(prompts, sample_config, "test-model")
        
        assert len(results) == 3
        assert all(isinstance(story, GeneratedStory) for story in results)
        assert results[0].id == 1
        assert results[1].id == 2
        assert results[2].id == 3
        
        # Verify model was loaded
        mock_model_manager.load_model_if_needed.assert_called_once_with(
            "test-model",
            backend="generator",
        )
    
    def test_generate_stories_empty_prompts(self, story_generator, sample_config):
        """Test batch generation with empty prompts list."""
        with pytest.raises(StoryGenerationError, match="No prompts provided"):
            story_generator.generate_stories([], sample_config, "test-model")
    
    def test_generate_stories_no_model(self, story_generator, sample_config, sample_prompt):
        """Test batch generation with no model key."""
        with pytest.raises(StoryGenerationError, match="No model key provided"):
            story_generator.generate_stories([sample_prompt], sample_config, "")
    
    def test_generate_stories_model_load_failure(self, story_generator, mock_model_manager,
                                               sample_config, sample_prompt):
        """Test batch generation with model loading failure."""
        mock_model_manager.load_model_if_needed.side_effect = Exception("Load failed")
        
        with pytest.raises(StoryGenerationError, match="Failed to load model"):
            story_generator.generate_stories([sample_prompt], sample_config, "test-model")
    
    def test_generate_stories_partial_failures(self, story_generator, mock_model_manager,
                                             sample_config):
        """Test batch generation with some failures."""
        prompts = [
            StoryPrompt(prompt="Story 1"),
            StoryPrompt(prompt="Story 2"),
            StoryPrompt(prompt="Story 3")
        ]
        
        # Mock alternating success and failure
        def mock_query(prompt, model_key, config=None, current=0, **kwargs):
            if current == 2:  # Second story fails
                raise ModelManagerError("Generation failed")
            return (
                "This is a valid story with proper length and structure. Multiple sentences here. The story continues with more content.",
                {"completion_tokens": 50}
            )
        
        mock_model_manager.query_for_generation.side_effect = mock_query
        
        results = story_generator.generate_stories(prompts, sample_config, "test-model")
        
        assert len(results) == 3
        assert results[0].story != "[GENERATION FAILED]"
        assert results[1].story == "[GENERATION FAILED]"  # Failed generation
        assert results[2].story != "[GENERATION FAILED]"
    
    def test_load_prompts_from_file_success(self, story_generator):
        """Test successful prompt loading from JSONL file."""
        prompts_data = [
            {"prompt": "Story 1", "theme": "adventure"},
            {"prompt": "Story 2", "theme": "romance", "time_period": "medieval"},
            {"prompt": "Story 3"}
        ]
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            for prompt in prompts_data:
                f.write(json.dumps(prompt) + '\n')
            temp_path = f.name
        
        try:
            results = story_generator.load_prompts_from_file(temp_path)
            
            assert len(results) == 3
            assert results[0].prompt == "Story 1"
            assert results[0].theme == "adventure"
            assert results[1].time_period == "medieval"
            assert results[2].theme is None
        finally:
            os.unlink(temp_path)
    
    def test_load_prompts_from_file_invalid_json(self, story_generator):
        """Test prompt loading with invalid JSON lines."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"prompt": "Valid story"}\n')
            f.write('invalid json line\n')
            f.write('{"prompt": "Another valid story"}\n')
            temp_path = f.name
        
        try:
            results = story_generator.load_prompts_from_file(temp_path)
            
            # Should skip invalid line and load valid ones
            assert len(results) == 2
            assert results[0].prompt == "Valid story"
            assert results[1].prompt == "Another valid story"
        finally:
            os.unlink(temp_path)
    
    def test_load_prompts_from_file_not_found(self, story_generator):
        """Test prompt loading with non-existent file."""
        with pytest.raises(StoryGenerationError, match="Prompts file not found"):
            story_generator.load_prompts_from_file("nonexistent.jsonl")
    
    def test_get_generation_stats(self, story_generator, mock_model_manager):
        """Test generation statistics retrieval."""
        mock_model_manager.get_cache_stats.return_value = {"cached_models": 2}
        
        stats = story_generator.get_generation_stats()
        
        assert "total_generations" in stats
        assert "model_manager_stats" in stats
        assert stats["model_manager_stats"]["cached_models"] == 2


class TestStoryGeneratorExtractStory:
    """Test cases for the extract_story static method."""
    
    def test_extract_story_with_begin_end_markers(self):
        """Test story extraction with proper BEGIN/END markers."""
        text = "Some intro text <<<BEGIN_STORY>>>\nTitle: Test Story\n\nOnce upon a time...\n<<<END_STORY>>>\nSome outro text"
        
        story, meta = StoryGenerator.extract_story(text)
        
        assert story == "Title: Test Story\n\nOnce upon a time..."
        assert meta["has_markers"] is True
        assert meta["ended_cleanly"] is True
        assert meta["removed_think"] is False
    
    def test_extract_story_without_markers_with_thinking(self):
        """Test story extraction with thinking patterns but no markers."""
        text = "<think>Let me think about this story</think>\nTitle: My Story\n\nOnce upon a time there was a dragon."
        
        story, meta = StoryGenerator.extract_story(text)
        
        assert "<think>" not in story
        assert "Title: My Story" in story
        assert "Once upon a time there was a dragon." in story
        assert meta["has_markers"] is False
        assert meta["removed_think"] is True
    
    def test_extract_story_with_multiple_thinking_patterns(self):
        """Test story extraction with various thinking patterns."""
        text = (
            "<reasoning>This should be a good story</reasoning>\n"
            "◁think▷Let me plan this out◁/think▷\n"
            "<analysis>The theme should be adventure</analysis>\n"
            "Title: Adventure Story\n\n"
            "The hero set out on a quest.\n"
            "<answer>This is the final story</answer>"
        )
        
        story, meta = StoryGenerator.extract_story(text)
        
        assert "<reasoning>" not in story
        assert "◁think▷" not in story
        assert "<analysis>" not in story
        assert "<answer>" not in story
        assert "Title: Adventure Story" in story
        assert "The hero set out on a quest." in story
        assert meta["removed_think"] is True
    
    def test_extract_story_with_title_extraction(self):
        """Test story extraction starting from Title line."""
        text = "Some preamble\n\nTitle: The Great Adventure\n\nIn a land far away, there lived a brave knight."
        
        story, meta = StoryGenerator.extract_story(text)
        
        assert story.startswith("Title: The Great Adventure")
        assert "Some preamble" not in story
        assert "In a land far away" in story
    
    def test_extract_story_with_special_tokens(self):
        """Test story extraction with special tokens that need cleanup."""
        text = "Title: Token Test\n\nThis is a story with tokens.<|endofresponse|>\nAnd some more content.<|eot_id|>"
        
        story, meta = StoryGenerator.extract_story(text)
        
        assert "<|endofresponse|>" not in story
        assert "<|eot_id|>" not in story
        assert "Title: Token Test" in story
        assert "This is a story with tokens." in story
        assert "And some more content." in story

    def test_extract_story_with_openai_channel_tokens(self):
        """Test story extraction when response includes OpenAI-style channel tokens."""
        text = (
            "<|channel|>analysis<|message|>Plan the story. Begin your reply immediately with <<<BEGIN_STORY>>> and end with <<<END_STORY>>>."
            "<|channel|>final<|message|>"
            "<<<BEGIN_STORY>>>\nTitle: Channel Test\n\nThis is the final story. It has multiple sentences. It ends cleanly.\n<<<END_STORY>>>"
        )

        story, meta = StoryGenerator.extract_story(text)

        assert story.startswith("Title: Channel Test")
        assert "Begin your reply immediately" not in story
        assert meta["has_markers"] is True
        assert meta["ended_cleanly"] is True
        assert meta["removed_channel"] is True

    def test_extract_story_prefers_partial_story_after_late_begin_marker(self):
        """Use the last BEGIN marker when an earlier example block is complete."""
        text = (
            "Planning text.\n"
            "<<<BEGIN_STORY>>>\n"
            "Title: Example\n\n"
            "[Story]\n"
            "<<<END_STORY>>>\n"
            "Actual output starts now.\n"
            "<<<BEGIN_STORY>>>\n"
            "Title: Late Story\n\n"
            "This is the actual story body. It is incomplete but clearly the real content."
        )

        story, meta = StoryGenerator.extract_story(text)

        assert story.startswith("Title: Late Story")
        assert "[Story]" not in story
        assert meta["has_markers"] is True
        assert meta["ended_cleanly"] is False

    def test_extract_story_ignores_instructional_marker_example_and_uses_tail_story(self):
        """Ignore echoed example markers when the real story appears after the example block."""
        text = (
            "Planning text.\n"
            "<<<BEGIN_STORY>>>\n"
            "Title: [actual title]\n\n"
            "Story prose only.\n"
            "<<<END_STORY>>>\n"
            "Title: Real Story\n\n"
            "This is the actual story. It has multiple sentences. It continues with enough detail to be useful."
        )

        story, meta = StoryGenerator.extract_story(text)

        assert story.startswith("Title: Real Story")
        assert "Story prose only." not in story
        assert meta["has_markers"] is False
        assert meta["ended_cleanly"] is False
        assert meta["ignored_marker_example"] is True
    
    def test_extract_story_empty_input(self):
        """Test story extraction with empty input."""
        story, meta = StoryGenerator.extract_story("")
        
        assert story == ""
        assert meta["has_markers"] is False
        assert meta["ended_cleanly"] is False
        assert meta["removed_think"] is False


class TestStoryGeneratorValidationEdgeCases:
    """Test cases for validation method edge cases."""
    
    @pytest.fixture
    def story_generator(self):
        mock_manager = Mock(spec=ModelManager)
        return StoryGenerator(mock_manager)
    
    def test_validate_with_begin_end_markers_complete(self, story_generator):
        """Test validation with proper BEGIN/END markers."""
        story_text = "<<<BEGIN_STORY>>>\nTitle: Test\n\nThis is a complete story with proper structure. It has multiple sentences. The story ends here.\n<<<END_STORY>>>"
        
        result = story_generator.validate_generated_story(story_text)
        
        assert result is True
        assert story_generator._last_story == "Title: Test\n\nThis is a complete story with proper structure. It has multiple sentences. The story ends here."
        assert story_generator._last_story_meta["has_markers"] is True
        assert story_generator._last_story_meta["ended_cleanly"] is True
    
    def test_validate_with_begin_marker_but_no_end(self, story_generator):
        """Test validation with BEGIN marker but missing END marker."""
        story_text = "<<<BEGIN_STORY>>>\nTitle: Incomplete\n\nThis story starts but never ends properly"
        
        result = story_generator.validate_generated_story(story_text)
        
        assert result is False
    
    def test_validate_without_markers_fallback(self, story_generator):
        """Test validation without markers using fallback extraction."""
        story_text = "Title: Fallback Story\n\nThis is a story without markers. It has proper structure and length. Multiple sentences exist here."
        
        result = story_generator.validate_generated_story(story_text)
        
        assert result is True
        assert story_generator._last_story_meta["has_markers"] is False
    
    def test_validate_with_empty_or_none_input(self, story_generator):
        """Test validation with empty or None input."""
        # Test empty string
        result = story_generator.validate_generated_story("")
        assert result is False
        assert story_generator._last_story == ""
        assert story_generator._last_story_meta["error"] == "empty_or_non_string"
        
        # Test None input
        result = story_generator.validate_generated_story(None)
        assert result is False
        assert story_generator._last_story == ""
        assert story_generator._last_story_meta["error"] == "empty_or_non_string"
    
    def test_validate_extracted_story_too_short(self, story_generator):
        """Test validation where extracted story is too short."""
        story_text = "<<<BEGIN_STORY>>>\nShort.\n<<<END_STORY>>>"
        
        result = story_generator.validate_generated_story(story_text)
        
        assert result is False
    
    def test_validate_insufficient_sentence_structure(self, story_generator):
        """Test validation with insufficient sentence structure."""
        story_text = "<<<BEGIN_STORY>>>\nThis is a long story without proper sentence endings and it just goes on and on without any punctuation\n<<<END_STORY>>>"
        
        result = story_generator.validate_generated_story(story_text)
        
        assert result is False

    def test_validate_rejects_instruction_only_false_positive(self, story_generator):
        """Instructional continuation text should not count as a story."""
        story_text = (
            ". Then newline. After story we need\n"
            "OUTPUT CONTRACT (MANDATORY):\n"
            "Continue the remaining story prose.\n"
            "<<<END_STORY>>>\n\n"
            "We need about 1945 words. Let's aim for about 1800-2000 words."
        )

        result = story_generator.validate_generated_story(story_text)

        assert result is False
        assert story_generator._last_story_meta["error_code"] == "meta_contamination"

    def test_validate_trims_complete_story_before_trailing_meta(self, story_generator):
        """A complete story should survive if the model appends tail planning text."""
        story_text = (
            "<<<BEGIN_STORY>>>\n"
            "Title: The Punchline Engine\n\n"
            "Barnaby finally laughed at himself. The workers laughed with him. "
            "The mill ran better after that, and every joke landed cleanly.\n\n"
            "Word Count Check... let me count.\n"
            "Actually, I should expand this further.\n"
            "<<<END_STORY>>>"
        )

        result = story_generator.validate_generated_story(story_text)

        assert result is True
        assert "Word Count Check" not in story_generator._last_story
        assert story_generator._last_story.endswith("every joke landed cleanly.")
        assert story_generator._last_story_meta["cleaned_away_contamination"] is True

    def test_validate_rejects_midstory_reasoning_contamination(self, story_generator):
        """Mid-story reasoning blocks should fail validation if the story is still incomplete."""
        story_text = (
            "<<<BEGIN_STORY>>>\n"
            "Title: The Charleston Conjuring\n\n"
            "Barnaby took a bow and felt the room tilt around him,\n"
            "Here's a thinking process:\n"
            "1. **Analyze User Input:** Continue the story.\n"
            "2. **Review and Refine:** hit the target length.\n"
            "<<<END_STORY>>>"
        )

        result = story_generator.validate_generated_story(story_text)

        assert result is False
        assert story_generator._last_story_meta["error_code"] == "meta_contamination"

    def test_validate_rejects_plain_thinking_process_heading(self, story_generator):
        """Plain thinking-process headings should be treated as meta contamination."""
        story_text = (
            "<<<BEGIN_STORY>>>\n"
            "Title: The Pneumatic Punchline\n\n"
            "Silas finally found the courage to step into the spotlight, "
            "but before he could finish the line,\n"
            "Thinking Process:\n"
            "1. Outline the comic escalation.\n"
            "2. Review and Refine the ending.\n"
            "<<<END_STORY>>>"
        )

        result = story_generator.validate_generated_story(story_text)

        assert result is False
        assert story_generator._last_story_meta["error_code"] == "meta_contamination"

    def test_validate_rejects_outline_only_output(self, story_generator):
        """Outline-heavy bullet output should not count as a story."""
        story_text = (
            "<<<BEGIN_STORY>>>\n"
            "1. **Brainstorming Core Concepts:**\n"
            "    * Magic versus industry.\n"
            "    * A factory fed by trapped spirits.\n"
            "2. **Selected Concept:**\n"
            "    * Elara frees the engine and restores balance.\n"
            "<<<END_STORY>>>"
        )

        result = story_generator.validate_generated_story(story_text)

        assert result is False
        assert story_generator._last_story_meta["error_code"] == "meta_contamination"
        assert "outline_structure" in story_generator._last_story_meta["contamination_flags"]

    def test_validate_rejects_titleless_non_prose_meta_output(self, story_generator):
        """Title-less constraint chatter should not pass as a complete story."""
        story_text = (
            "<<<BEGIN_STORY>>>\n"
            "`. Format includes a title.\n"
            "` This is likely a placeholder or error in the prompt. I should treat it as the starting point, "
            "but since it's just a meta-instruction, I'll need to start the story properly while acknowledging the constraint.\n"
            "- Constraint 2: Return only new story prose.\n"
            "- Constraint 3: Do not restart the story.\n"
            "- Constraint 4: Do not repeat the title.\n"
            "<<<END_STORY>>>"
        )

        result = story_generator.validate_generated_story(story_text)

        assert result is False
        assert story_generator._last_story_meta["error_code"] == "non_narrative_output"
        assert story_generator._last_story_meta["title_present"] is False
        assert story_generator._last_story_meta["prose_paragraph_count"] == 0

    def test_validate_rejects_title_selection_output(self, story_generator):
        """Title-selection brainstorming should not pass as story prose."""
        story_text = (
            "<<<BEGIN_STORY>>>\n"
            "* Title: \"The Masque of Ashes\" or \"The Usurper's Stage\". "
            "Let's use \"The Masque of Truth\".\n"
            "<<<END_STORY>>>"
        )

        result = story_generator.validate_generated_story(story_text)

        assert result is False
        assert story_generator._last_story_meta["error_code"] == "meta_contamination"

    def test_validate_trims_speculative_planning_cluster(self):
        """Speculative planning clusters should be cut off at the first meta paragraph."""
        result = validate_story_candidate(
            "<<<BEGIN_STORY>>>\n"
            "Title: The Ink of Betrayal\n\n"
            "Luca set down the forged seal and listened to the canal water slap the stones. "
            "He knew the count's death had drawn blood into every ledger in Venice. "
            "The wax on the decree was still warm beneath his thumb.\n\n"
            "Or perhaps the death certificate itself was the true target of the conspiracy?\n\n"
            "Wait, let me reconsider. The most compelling angle is a murder cover-up.\n"
            "<<<END_STORY>>>"
        )

        assert result.passed is True
        assert result.error_code is None
        assert result.story.endswith("The wax on the decree was still warm beneath his thumb.")

    def test_validate_story_candidate_reports_truncated_prefix_as_retryable(self):
        """Shared validation should surface retryable contamination when the prefix is incomplete."""
        result = validate_story_candidate(
            "<<<BEGIN_STORY>>>\nTitle: The Half Step\n\n"
            "He reached for the handle,\n"
            "Here's a thinking process:\n"
            "1. **Analyze User Input:** finish the story.\n"
            "<<<END_STORY>>>"
        )

        assert result.passed is False
        assert result.retryable is True
        assert result.error_code == "meta_contamination"
        assert result.story.endswith("He reached for the handle,")

    def test_generation_succeeded_rejects_titleless_non_prose_saved_output(self):
        """Success accounting should reject saved rows that are only meta continuation chatter."""
        story_data = {
            "story": (
                "`. Format includes a title.\n"
                "` This is likely a placeholder or error in the prompt. I should treat it carefully.\n"
                "- Constraint 2: Return only new story prose.\n"
                "- Constraint 3: Do not restart the story.\n"
            ),
            "stats": {
                "stop_reason": "eos",
            },
        }

        assert generation_succeeded(story_data) is False


class TestStoryGeneratorExceptionHandling:
    """Test cases for exception handling scenarios."""
    
    @pytest.fixture
    def mock_model_manager(self):
        return Mock(spec=ModelManager)
    
    @pytest.fixture
    def story_generator(self, mock_model_manager):
        return StoryGenerator(mock_model_manager)
    
    @pytest.fixture
    def sample_config(self):
        return GenerationConfig(
            temperature=0.7,
            max_tokens=1000,
            system_prompt="You are a creative writer."
        )
    
    @pytest.fixture
    def sample_prompt(self):
        return StoryPrompt(prompt="Write a story")
    
    def test_generate_single_story_unexpected_exception_with_debug(self, story_generator, 
                                                                 mock_model_manager, 
                                                                 sample_config, sample_prompt):
        """Test single story generation with unexpected exception and debug logging."""
        # Mock an unexpected exception
        mock_model_manager.query_for_generation.side_effect = RuntimeError("Unexpected error")
        
        # Need to patch the specific logger from the story_generator module
        with patch('pipeline.story_generator.logger') as mock_logger:
            mock_logger.isEnabledFor.return_value = True
            
            with pytest.raises(StoryGenerationError, match="Failed to generate story 1: Unexpected error"):
                story_generator.generate_single_story(sample_prompt, sample_config, "test-model", 1)
            
            # Verify debug traceback was called
            mock_logger.debug.assert_called()
    
    def test_generate_stories_unexpected_exception_in_batch(self, story_generator, 
                                                          mock_model_manager, 
                                                          sample_config):
        """Test batch generation with unexpected exception."""
        prompts = [
            StoryPrompt(prompt="Story 1"),
            StoryPrompt(prompt="Story 2"),  # This will cause unexpected error
        ]
        
        # Mock the generate_single_story method directly to simulate unexpected exception
        def mock_generate_single_story(prompt, config, model_key, story_id):
            if story_id == 1:
                # Return a valid story for the first one
                return GeneratedStory(
                    id=story_id,
                    prompt=prompt.prompt,
                    story="Valid story with proper length and structure. Multiple sentences here.",
                    model=model_key,
                    stats={"completion_tokens": 50}
                )
            elif story_id == 2:
                # Raise an unexpected exception that's not in the known exception list
                raise KeyError("Unexpected key error in generation")
            return GeneratedStory(id=story_id, prompt=prompt.prompt, story="Another valid story.", model=model_key)
        
        # Patch the generate_single_story method instead of the model manager
        story_generator.generate_single_story = mock_generate_single_story
        
        # Enable debug logging
        with patch('pipeline.story_generator.logger') as mock_logger:
            mock_logger.isEnabledFor.return_value = True
            
            results = story_generator.generate_stories(prompts, sample_config, "test-model")
            
            assert len(results) == 2
            assert results[0].story != "[GENERATION FAILED]"
            assert results[1].story == "[GENERATION FAILED]"
            assert results[1].stats["error_type"] == "UnexpectedError"
            assert "Unexpected key error in generation" in results[1].stats["error"]
            
            # Verify debug traceback was called
            mock_logger.debug.assert_called()


class TestStoryGeneratorFileLoadingEdgeCases:
    """Test cases for file loading edge cases."""
    
    @pytest.fixture
    def story_generator(self):
        mock_manager = Mock(spec=ModelManager)
        return StoryGenerator(mock_manager)
    
    def test_load_prompts_empty_lines_handling(self, story_generator):
        """Test loading prompts with empty lines."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"prompt": "Story 1"}\n')
            f.write('\n')  # Empty line
            f.write('   \n')  # Whitespace-only line
            f.write('{"prompt": "Story 2"}\n')
            temp_path = f.name
        
        try:
            results = story_generator.load_prompts_from_file(temp_path)
            
            # Should skip empty lines and load valid ones
            assert len(results) == 2
            assert results[0].prompt == "Story 1"
            assert results[1].prompt == "Story 2"
        finally:
            os.unlink(temp_path)
    
    def test_load_prompts_malformed_prompt_data(self, story_generator):
        """Test loading prompts with malformed prompt data."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"prompt": "Valid story"}\n')
            f.write('{"invalid": "no prompt field"}\n')  # Missing required 'prompt' field
            f.write('{"prompt": "Another valid story"}\n')
            temp_path = f.name
        
        try:
            results = story_generator.load_prompts_from_file(temp_path)
            
            # Should skip malformed prompt and load valid ones
            assert len(results) == 2
            assert results[0].prompt == "Valid story"
            assert results[1].prompt == "Another valid story"
        finally:
            os.unlink(temp_path)
    
    def test_load_prompts_general_file_exception(self, story_generator):
        """Test loading prompts with general file exception."""
        # Mock a file that exists but causes a general exception during reading
        with patch('builtins.open') as mock_open:
            mock_open.side_effect = PermissionError("Permission denied")
            
            with pytest.raises(StoryGenerationError, match="Failed to load prompts from.*Permission denied"):
                story_generator.load_prompts_from_file("/some/file.jsonl")


class TestStoryGeneratorFinalCoverage:
    """Test cases to cover the final missing lines."""
    
    @pytest.fixture
    def story_generator(self):
        mock_manager = Mock(spec=ModelManager)
        return StoryGenerator(mock_manager)
    
    def test_extract_story_incomplete_begin_end_markers(self, story_generator):
        """Test extract_story with BEGIN but incomplete END marker scenario."""
        text = "Some text <<<BEGIN_STORY>>>\nTitle: Test\n\nStory content here but no end marker"
        
        story, meta = StoryGenerator.extract_story(text)
        
        # BEGIN was present, but the story segment is incomplete.
        assert story.startswith("Title: Test")
        assert meta["has_markers"] is True
        assert meta["ended_cleanly"] is False
    
    def test_validate_story_with_incomplete_markers(self, story_generator):
        """Test validation with BEGIN marker but missing END to cover lines 214-215."""
        # Create a story with BEGIN marker but that doesn't have both BEGIN and END
        story_text = "Pre-text <<<BEGIN_STORY>>>\nTitle: Test Story\n\nThis story has begin marker but will be processed as no markers. It has multiple sentences. And proper structure."
        
        result = story_generator.validate_generated_story(story_text)
        
        # Incomplete marker-delimited stories should fail validation and trigger recovery.
        assert result is False
    
    def test_generate_stories_batch_with_many_failures_display_limit(self):
        """Test batch generation with more than 5 failures to cover line 594."""
        mock_manager = Mock(spec=ModelManager)
        story_generator = StoryGenerator(mock_manager)
        
        # Create 7 prompts that will all fail
        prompts = [StoryPrompt(prompt=f"Story {i}") for i in range(1, 8)]
        config = GenerationConfig()
        
        # Mock all calls to fail
        mock_manager.query_for_generation.side_effect = ModelManagerError("All fail")
        
        results = story_generator.generate_stories(prompts, config, "test-model")
        
        # All should be failed stories
        assert len(results) == 7
        assert all(story.story == "[GENERATION FAILED]" for story in results)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
