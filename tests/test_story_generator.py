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
        
        assert "You are a creative writer." in result
        assert "Theme: adventure" in result
        assert "Time Period: medieval" in result
        assert "Write a story about adventure" in result
    
    def test_prepare_generation_prompt_without_context(self, story_generator, sample_config):
        """Test prompt preparation without context metadata."""
        prompt = StoryPrompt(prompt="Write a story")
        result = story_generator._prepare_generation_prompt(prompt, sample_config)
        
        assert "You are a creative writer." in result
        assert "Write a story" in result
        assert "Theme:" not in result
        assert "Time Period:" not in result
    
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
        def mock_query(prompt, model_key, current):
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
        
        # Since BEGIN is present but END is missing, should not set ended_cleanly
        assert meta["has_markers"] is False  # Actually both BEGIN and END need to be present
        assert meta["ended_cleanly"] is False
    
    def test_validate_story_with_incomplete_markers(self, story_generator):
        """Test validation with BEGIN marker but missing END to cover lines 214-215."""
        # Create a story with BEGIN marker but that doesn't have both BEGIN and END
        story_text = "Pre-text <<<BEGIN_STORY>>>\nTitle: Test Story\n\nThis story has begin marker but will be processed as no markers. It has multiple sentences. And proper structure."
        
        result = story_generator.validate_generated_story(story_text)
        
        # Should succeed because fallback extraction works and has enough content/structure
        assert result is True
    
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


class TestStoryGeneratorDeprecatedMethods:
    """Test cases for deprecated methods that might still be used."""
    
    @pytest.fixture
    def story_generator(self):
        mock_manager = Mock(spec=ModelManager)
        return StoryGenerator(mock_manager)
    
    def test_old_validate_generated_story_valid(self, story_generator):
        """Test deprecated validation method with valid story."""
        valid_story = "This is a great story. It has multiple sentences. The plot develops nicely."
        
        assert story_generator.old_validate_generated_story(valid_story) is True
    
    def test_old_validate_generated_story_empty(self, story_generator):
        """Test deprecated validation with empty story."""
        assert story_generator.old_validate_generated_story("") is False
        assert story_generator.old_validate_generated_story(None) is False
    
    def test_old_validate_generated_story_too_short(self, story_generator):
        """Test deprecated validation with too short story."""
        short_story = "Short."
        
        assert story_generator.old_validate_generated_story(short_story) is False
    
    def test_old_validate_generated_story_failure_indicators(self, story_generator):
        """Test deprecated validation with failure indicators."""
        failure_stories = [
            "I cannot write this story because it's inappropriate. It has multiple sentences though.",
            "I can't generate content like this. But this sentence makes it long enough.",
            "As an AI, I'm unable to create this content. Additional content here.",
            "I apologize, but I cannot fulfill this request. More text to make it long."
        ]
        
        for story in failure_stories:
            assert story_generator.old_validate_generated_story(story) is False
    
    def test_old_validate_generated_story_insufficient_structure(self, story_generator):
        """Test deprecated validation with insufficient sentence structure."""
        no_structure = "This is just one long sentence without proper punctuation or structure and it goes on and on"
        
        assert story_generator.old_validate_generated_story(no_structure) is False
    
    def test_old_prepare_generation_prompt_with_context(self, story_generator):
        """Test deprecated prompt preparation with context."""
        config = GenerationConfig(system_prompt="You are a writer.")
        prompt = StoryPrompt(
            prompt="Write a story about dragons",
            theme="fantasy",
            time_period="medieval"
        )
        
        result = story_generator.old_prepare_generation_prompt(prompt, config)
        
        assert "You are a writer." in result
        assert "Theme: fantasy" in result
        assert "Time Period: medieval" in result
        assert "Write a story about dragons" in result
    
    def test_old_prepare_generation_prompt_without_context(self, story_generator):
        """Test deprecated prompt preparation without context."""
        config = GenerationConfig(system_prompt="You are a writer.")
        prompt = StoryPrompt(prompt="Write a story")
        
        result = story_generator.old_prepare_generation_prompt(prompt, config)
        
        assert "You are a writer." in result
        assert "Write a story" in result
        assert "Theme:" not in result
        assert "Time Period:" not in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
