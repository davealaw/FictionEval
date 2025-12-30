"""
Story Generation Engine for Pipeline Integration

This module handles story generation using lmstudio-python, providing both
single and batch generation capabilities with validation and metadata preservation.
"""

import logging
import time
import json
import traceback
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime

from config.pipeline_config import GenerationConfig
from pipeline.model_manager import ModelManager, ModelManagerError

logger = logging.getLogger(__name__)


@dataclass
class StoryPrompt:
    """Represents a story prompt with metadata."""
    prompt: str
    theme: Optional[str] = None
    time_period: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'StoryPrompt':
        """Create StoryPrompt from dictionary."""
        return cls(
            prompt=data['prompt'],
            theme=data.get('theme'),
            time_period=data.get('time_period'),
            metadata=data.get('metadata')
        )


@dataclass
class GeneratedStory:
    """Represents a generated story with all metadata and statistics."""
    id: int
    prompt: str
    story: str
    model: str
    theme: Optional[str] = None
    time_period: Optional[str] = None
    generation_params: Optional[Dict[str, Any]] = None
    stats: Optional[Dict[str, Any]] = None
    timestamp: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return asdict(self)


class StoryGenerationError(Exception):
    """Base exception for story generation errors."""
    pass


class StoryValidationError(StoryGenerationError):
    """Raised when generated story fails validation."""
    pass


BEGIN = "<<<BEGIN_STORY>>>"
END = "<<<END_STORY>>>"

THINK_PATTERNS = [
    (re.compile(r"(?is)<think>.*?</think>"), ""),
    (re.compile(r"(?is)◁think▷.*?◁/think▷"), ""),
    (re.compile(r"(?is)<reasoning>.*?</reasoning>"), ""),
    (re.compile(r"(?is)<analysis>.*?</analysis>"), ""),
    (re.compile(r"(?is)<answer>.*?</answer>"), ""),
    (re.compile(r"(?is)<\|begin_of_thought\|>.*?<\|end_of_thought\|>"), ""),
]

BEGIN_MARKER = "<<<BEGIN_STORY>>>"
END_MARKER   = "<<<END_STORY>>>"

class StoryGenerator:
    """
    Story generation engine that uses lmstudio-python for generating stories
    from prompts with comprehensive error handling and validation.
    
    This class handles all aspects of story generation including prompt preparation,
    model interaction, response validation, and metadata preservation. It supports
    both single story generation and batch processing with detailed error recovery.
    
    Key Features:
    - Single and batch story generation
    - Prompt preprocessing with context integration
    - Story validation and quality checks
    - Comprehensive error handling and recovery
    - Performance metrics and timing statistics
    - Metadata preservation from input prompts
    - Progress tracking for batch operations
    
    The generator integrates with the ModelManager for reliable model operations
    and provides detailed logging and statistics for monitoring generation quality.
    
    Example:
        >>> generator = StoryGenerator(model_manager)
        >>> prompt = StoryPrompt("Write a story about a robot", theme="sci-fi")
        >>> config = GenerationConfig(temperature=0.8, max_tokens=2000)
        >>> story = generator.generate_single_story(prompt, config, "llama-3.2-3b", 1)
    """
    
    def __init__(self, model_manager: ModelManager):
        """
        Initialize the story generator.
        
        Args:
            model_manager: ModelManager instance for handling model operations
        """
        self.model_manager = model_manager
        self._generation_count = 0
    
    def old_validate_generated_story(self, story: str, min_length: int = 50) -> bool:
        """
        Validate that a generated story meets basic quality criteria.
        
        Args:
            story: The generated story text
            min_length: Minimum acceptable story length in characters
            
        Returns:
            True if story passes validation, False otherwise
        """
        if not story or not isinstance(story, str):
            logger.warning("Story validation failed: empty or non-string story")
            return False
        
        # Remove excessive whitespace for length check
        cleaned_story = story.strip()
        
        if len(cleaned_story) < min_length:
            logger.warning(f"Story validation failed: story too short ({len(cleaned_story)} < {min_length} chars)")
            return False
        
        # Check for common generation failures
        failure_indicators = [
            "I cannot", "I can't", "I'm unable to", "I apologize",
            "As an AI", "I'm an AI", "I don't have the ability"
        ]
        
        story_lower = story.lower()
        for indicator in failure_indicators:
            if indicator.lower() in story_lower:
                logger.warning(f"Story validation failed: contains failure indicator '{indicator}'")
                return False
        
        # Check for reasonable sentence structure (basic heuristic)
        sentence_endings = story.count('.') + story.count('!') + story.count('?')
        if sentence_endings < 3:  # Very basic check for narrative structure
            logger.warning("Story validation failed: insufficient sentence structure")
            return False
        
        return True
    
    @staticmethod
    def extract_story(text: str) -> tuple[str, dict]:
        meta = {"has_markers": False, "ended_cleanly": False, "removed_think": False}

        # 1) Contract extraction using correct markers
        if BEGIN_MARKER in text and END_MARKER in text:
            meta["has_markers"] = True
            
            # Find the LAST occurrence of BEGIN_MARKER to avoid analysis text
            begin_idx = text.rfind(BEGIN_MARKER)
            end_idx = text.find(END_MARKER, begin_idx)
            
            if begin_idx != -1 and end_idx != -1:
                story_start = begin_idx + len(BEGIN_MARKER)
                story = text[story_start:end_idx].strip()
                meta["ended_cleanly"] = True
                return story, meta
            else:
                meta["ended_cleanly"] = False

        # 2) Remove common thought wrappers (fallback)
        cleaned = text
        for pat, rep in THINK_PATTERNS:
            cleaned2 = pat.sub(rep, cleaned)
            if cleaned2 != cleaned:
                meta["removed_think"] = True
                cleaned = cleaned2

        # 3) If a Title line exists, slice from there
        m = re.search(r'(?im)^\s*Title\s*:\s*', cleaned)
        if m:
            cleaned = cleaned[m.start():]

        # 4) Strip stray special tokens
        cleaned = re.sub(r"<\|endofresponse\|>|<\|eot_id\|>", "", cleaned).strip()
        return cleaned, meta

    # wherever you keep it:
    # from .sanitizer import extract_story  # and optionally BEGIN/END constants

    def validate_generated_story(self, story: str, min_length: int = 50) -> bool:
        """
        Validate that a generated story meets basic quality criteria.
        Uses extract_story() to strip leaked thinking and enforce the output contract.
        """
        if not story or not isinstance(story, str):
            logger.warning("Story validation failed: empty or non-string story")
            self._last_story = ""
            self._last_story_meta = {"error": "empty_or_non_string"}
            return False

        # 1) Sanitize & extract the story according to the contract
        cleaned_story, meta = self.extract_story(story)
        self._last_story = cleaned_story
        self._last_story_meta = meta

        # 2) Contract compliance (optional but recommended)
        if meta.get("has_markers") and not meta.get("ended_cleanly"):
            logger.warning("Story validation failed: missing END marker (likely truncated).")
            return False
        if not meta.get("has_markers"):
            # Not fatal if you allow fallback, but log it so you can track model behavior
            logger.info("Story did not include required BEGIN/END markers; used fallback extraction.")

        cleaned_story = cleaned_story.strip()

        # 3) Length check on the cleaned text
        if len(cleaned_story) < min_length:
            logger.warning(f"Story validation failed: story too short ({len(cleaned_story)} < {min_length} chars)")
            logger.warning(f"   Original raw response length: {len(story)} chars")
            logger.warning(f"   Cleaned story repr: {repr(cleaned_story)}")
            logger.warning(f"   Extraction metadata: {meta}")
            if len(story) > 0:
                logger.warning(f"   Raw story preview (first 200 chars): {repr(story[:200])}")
            return False

        # 4) Common failure indicators (check the cleaned text, not the raw)
        failure_indicators = [
            "i cannot", "i can't", "i'm unable to", "i apologize",
            "as an ai", "i'm an ai", "i don't have the ability"
        ]
        #story_lower = cleaned_story.lower()
        #for indicator in failure_indicators:
        #    if indicator in story_lower:
        #        logger.warning(f"Story validation failed: contains failure indicator '{indicator}'")
        #        return False

        # 5) Very basic structure heuristic on the cleaned text
        sentence_endings = cleaned_story.count('.') + cleaned_story.count('!') + cleaned_story.count('?')
        if sentence_endings < 3:
            logger.warning("Story validation failed: insufficient sentence structure")
            return False

        return True

    def _prepare_generation_prompt(self, prompt: StoryPrompt, config: GenerationConfig) -> str:
        """
        Prepare the full prompt for generation including system prompt,
        with an explicit output contract so the model prints only the story
        between BEGIN/END markers.
        """
        # Build context from metadata if available
        context_parts = []
        if prompt.theme:
            context_parts.append(f"Theme: {prompt.theme}")
        if prompt.time_period:
            context_parts.append(f"Time Period: {prompt.time_period}")
        context_str = " | ".join(context_parts)

        # Hard rules to suppress chain-of-thought leakage
        # (kept close to the generation request so it's fresh in the model's attention)
        guardrails = (
            "RULES:\n"
            "- Do NOT include analysis, outlines, chain-of-thought, or tags like <think>, <analysis>, <answer>.\n"
            "- Output ONLY the story in the format below. If you need to think, do so silently.\n"
            f"- Your FIRST characters must be {BEGIN_MARKER} and you must end with {END_MARKER}.\n"
        )

        # Output contract the evaluator can parse blindly
        output_contract = (
            "OUTPUT CONTRACT (MANDATORY):\n"
            f"{BEGIN_MARKER}\n"
            "Title: {concise title}\n\n"
            "{full story prose}\n"
            f"{END_MARKER}\n"
        )

        # Compose the final user request with context + guardrails + contract
        if context_str:
            user_block = (
                f"Context: {context_str}\n\n"
                f"User Request: {prompt.prompt}\n\n"
                f"{guardrails}\n{output_contract}\n"
                f"Begin your reply immediately with {BEGIN_MARKER} and end with {END_MARKER}."
            )
        else:
            user_block = (
                f"User Request: {prompt.prompt}\n\n"
                f"{guardrails}\n{output_contract}\n"
                f"Begin your reply immediately with {BEGIN_MARKER} and end with {END_MARKER}."
            )

        # Keep your system prompt at the top; place rules+contract near the end
        full_prompt = f"{config.system_prompt.strip()}\n\n{user_block}"
        return full_prompt


    def old_prepare_generation_prompt(self, prompt: StoryPrompt, config: GenerationConfig) -> str:
        """
        Prepare the full prompt for generation including system prompt.
        
        Args:
            prompt: The story prompt object
            config: Generation configuration
            
        Returns:
            The complete prompt string for the model
        """
        # Build context from metadata if available
        context_parts = []
        if prompt.theme:
            context_parts.append(f"Theme: {prompt.theme}")
        if prompt.time_period:
            context_parts.append(f"Time Period: {prompt.time_period}")
        
        context_str = " | ".join(context_parts)
        
        # Combine system prompt with user prompt
        if context_str:
            full_prompt = f"{config.system_prompt}\n\nContext: {context_str}\n\nUser Request: {prompt.prompt}"
        else:
            full_prompt = f"{config.system_prompt}\n\nUser Request: {prompt.prompt}"
        
        return full_prompt
    
    def generate_single_story(self, prompt: StoryPrompt, config: GenerationConfig, 
                            model_key: str, story_id: int) -> GeneratedStory:
        """
        Generate a single story from a prompt with comprehensive error handling and logging.
        
        Args:
            prompt: The story prompt to generate from
            config: Generation configuration parameters
            model_key: The model to use for generation
            story_id: Unique identifier for this story
            
        Returns:
            GeneratedStory object with the generated content and metadata
            
        Raises:
            StoryGenerationError: If generation fails
            StoryValidationError: If generated story fails validation
        """
        generation_start_time = time.time()
        prompt_length = len(prompt.prompt)
        
        logger.info(f"📝 Generating story {story_id} with model '{model_key}' (prompt: {prompt_length} chars)")
        logger.debug(f"Generation config: temp={config.temperature}, max_tokens={config.max_tokens}, "
                    f"top_p={config.top_p}, top_k={config.top_k}, repeat_penalty={config.repeat_penalty}")
        
        if prompt.theme:
            logger.debug(f"Story theme: {prompt.theme}")
        if prompt.time_period:
            logger.debug(f"Story time period: {prompt.time_period}")
        
        try:
            # Prepare the full prompt
            logger.debug("Preparing generation prompt...")
            full_prompt = self._prepare_generation_prompt(prompt, config)
            full_prompt_length = len(full_prompt)
            logger.debug(f"Full prompt prepared: {full_prompt_length} chars")
            
            # Record generation start time
            model_start_time = time.time()
            
            # Generate the story using model manager
            logger.debug(f"Sending generation request to model '{model_key}'...")
            response, stats = self.model_manager.query_for_generation(
                prompt=full_prompt,
                model_key=model_key,
                config=config,
                current=story_id
            )
            
            # Calculate generation time
            model_duration = time.time() - model_start_time
            response_length = len(response) if response else 0
            
            logger.info(f"📤 Model response received for story {story_id}: {response_length} chars in {model_duration:.2f}s")
            
            # Validate the generated story
            logger.debug(f"Validating generated story {story_id}...")
            validation_start_time = time.time()
            
            if not self.validate_generated_story(response):
                validation_duration = time.time() - validation_start_time
                logger.error(f"💥 Story {story_id} failed validation after {validation_duration:.2f}s")
                logger.debug(f"Failed story preview: {response[:200]}..." if response else "Empty response")
                raise StoryValidationError(f"Generated story {story_id} failed validation")
            
            validation_duration = time.time() - validation_start_time
            logger.debug(f"✅ Story {story_id} passed validation in {validation_duration:.2f}s")
            
            # Prepare generation parameters for metadata
            generation_params = {
                'temperature': config.temperature,
                'max_tokens': config.max_tokens,
                'top_p': config.top_p,
                'top_k': config.top_k,
                'repeat_penalty': config.repeat_penalty,
                'system_prompt': config.system_prompt,
                'prompt_length': prompt_length,
                'full_prompt_length': full_prompt_length
            }
            
            # Enhance stats with generation time and performance metrics
            enhanced_stats = stats.copy() if stats else {}
            total_generation_time = time.time() - generation_start_time
            
            enhanced_stats.update({
                'generation_time': total_generation_time,
                'model_time': model_duration,
                'validation_time': validation_duration,
                'tokens_per_second': enhanced_stats.get('completion_tokens', 0) / model_duration if model_duration > 0 else 0,
                'chars_per_second': response_length / model_duration if model_duration > 0 else 0,
                'prompt_tokens': enhanced_stats.get('prompt_tokens', 0),
                'completion_tokens': enhanced_stats.get('completion_tokens', 0),
                'total_tokens': enhanced_stats.get('total_tokens', 0)
            })
            
            # Create and return the generated story object
            generated_story = GeneratedStory(
                id=story_id,
                prompt=prompt.prompt,
                story=response,
                model=model_key,
                theme=prompt.theme,
                time_period=prompt.time_period,
                generation_params=generation_params,
                stats=enhanced_stats,
                timestamp=datetime.now().isoformat()
            )
            
            self._generation_count += 1
            
            logger.info(f"✅ Successfully generated story {story_id}: {response_length} chars in {total_generation_time:.2f}s "
                       f"({enhanced_stats.get('tokens_per_second', 0):.1f} tok/s)")
            
            return generated_story
            
        except (ModelManagerError, StoryValidationError) as e:
            # Re-raise known exceptions with additional context
            total_duration = time.time() - generation_start_time
            logger.error(f"💥 Story generation failed for story {story_id} after {total_duration:.2f}s: {e}")
            raise
        except Exception as e:
            total_duration = time.time() - generation_start_time
            logger.error(f"💥 Unexpected error generating story {story_id} after {total_duration:.2f}s: {e}")
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"Full traceback:\n{traceback.format_exc()}")
            raise StoryGenerationError(f"Failed to generate story {story_id}: {e}")
    
    def generate_stories(self, prompts: List[StoryPrompt], config: GenerationConfig, 
                        model_key: str) -> List[GeneratedStory]:
        """
        Generate multiple stories from a list of prompts with comprehensive error recovery.
        
        Args:
            prompts: List of story prompts to generate from
            config: Generation configuration parameters
            model_key: The model to use for generation
            
        Returns:
            List of GeneratedStory objects
            
        Raises:
            StoryGenerationError: If batch generation setup fails
        """
        batch_start_time = time.time()
        logger.info(f"🚀 Starting batch generation of {len(prompts)} stories with model '{model_key}'")
        
        # Validate inputs
        if not prompts:
            raise StoryGenerationError("No prompts provided for generation")
        
        if not model_key:
            raise StoryGenerationError("No model key provided for generation")
        
        # Ensure the model is loaded before starting batch generation
        try:
            logger.info(f"🔄 Preparing model '{model_key}' for batch generation...")
            self.model_manager.load_model_if_needed(model_key, backend="generator")
        except Exception as e:
            logger.error(f"💥 Failed to load model '{model_key}' for batch generation: {e}")
            raise StoryGenerationError(f"Failed to load model '{model_key}' for batch generation: {e}")
        
        generated_stories = []
        failed_generations = []
        successful_generations = 0
        total_chars_generated = 0
        total_generation_time = 0
        
        # Track performance metrics
        generation_times = []
        tokens_per_second_values = []
        
        logger.info(f"📝 Beginning generation of {len(prompts)} stories...")
        
        for i, prompt in enumerate(prompts):
            story_id = i + 1
            story_start_time = time.time()
            
            try:
                logger.debug(f"Processing story {story_id}/{len(prompts)}")
                story = self.generate_single_story(prompt, config, model_key, story_id)
                generated_stories.append(story)
                successful_generations += 1
                
                # Track performance metrics
                story_duration = time.time() - story_start_time
                generation_times.append(story_duration)
                total_generation_time += story_duration
                
                if story.story and story.story != "[GENERATION FAILED]":
                    total_chars_generated += len(story.story)
                
                if story.stats and story.stats.get('tokens_per_second'):
                    tokens_per_second_values.append(story.stats['tokens_per_second'])
                
                # Log progress every 10 stories or at milestones
                if story_id % 10 == 0 or story_id in [1, 5, len(prompts)]:
                    avg_time = sum(generation_times) / len(generation_times)
                    success_rate = successful_generations / story_id * 100
                    logger.info(f"📊 Progress: {story_id}/{len(prompts)} ({success_rate:.1f}% success, avg: {avg_time:.1f}s/story)")
                
            except (StoryGenerationError, StoryValidationError, ModelManagerError) as e:
                story_duration = time.time() - story_start_time
                logger.error(f"💥 Failed to generate story {story_id} after {story_duration:.2f}s: {e}")
                failed_generations.append((story_id, str(e), story_duration))
                
                # Create a placeholder story for failed generations to maintain indexing
                failed_story = GeneratedStory(
                    id=story_id,
                    prompt=prompt.prompt,
                    story="[GENERATION FAILED]",
                    model=model_key,
                    theme=prompt.theme,
                    time_period=prompt.time_period,
                    generation_params=None,
                    stats={
                        'error': str(e),
                        'error_type': type(e).__name__,
                        'generation_time': story_duration,
                        'failed': True
                    },
                    timestamp=datetime.now().isoformat()
                )
                generated_stories.append(failed_story)
                
            except Exception as e:
                # Handle unexpected errors
                story_duration = time.time() - story_start_time
                logger.error(f"💥 Unexpected error generating story {story_id} after {story_duration:.2f}s: {e}")
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(f"Full traceback:\n{traceback.format_exc()}")
                
                failed_generations.append((story_id, f"Unexpected error: {e}", story_duration))
                
                # Create placeholder for unexpected errors
                failed_story = GeneratedStory(
                    id=story_id,
                    prompt=prompt.prompt,
                    story="[GENERATION FAILED]",
                    model=model_key,
                    theme=prompt.theme,
                    time_period=prompt.time_period,
                    generation_params=None,
                    stats={
                        'error': str(e),
                        'error_type': 'UnexpectedError',
                        'generation_time': story_duration,
                        'failed': True
                    },
                    timestamp=datetime.now().isoformat()
                )
                generated_stories.append(failed_story)
        
        # Calculate batch statistics
        batch_duration = time.time() - batch_start_time
        success_rate = successful_generations / len(prompts) * 100
        avg_generation_time = sum(generation_times) / len(generation_times) if generation_times else 0
        avg_tokens_per_second = sum(tokens_per_second_values) / len(tokens_per_second_values) if tokens_per_second_values else 0
        
        # Log comprehensive batch summary
        logger.info(f"🎉 Batch generation completed in {batch_duration:.2f}s")
        logger.info(f"📊 Results: {successful_generations}/{len(prompts)} successful ({success_rate:.1f}%)")
        logger.info(f"⚡ Performance: avg {avg_generation_time:.1f}s/story, {avg_tokens_per_second:.1f} tok/s")
        logger.info(f"📝 Generated: {total_chars_generated:,} characters total")
        
        if failed_generations:
            logger.warning(f"⚠️  {len(failed_generations)} failed generations:")
            for story_id, error, duration in failed_generations[:5]:  # Show first 5 failures
                logger.warning(f"  • Story {story_id}: {error} ({duration:.2f}s)")
            if len(failed_generations) > 5:
                logger.warning(f"  ... and {len(failed_generations) - 5} more failures")
        
        return generated_stories
    
    def load_prompts_from_file(self, file_path: str) -> List[StoryPrompt]:
        """
        Load story prompts from a JSONL file.
        
        Args:
            file_path: Path to the JSONL file containing prompts
            
        Returns:
            List of StoryPrompt objects
            
        Raises:
            StoryGenerationError: If file loading fails
        """
        try:
            prompts = []
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    
                    try:
                        data = json.loads(line)
                        prompt = StoryPrompt.from_dict(data)
                        prompts.append(prompt)
                    except json.JSONDecodeError as e:
                        logger.warning(f"Skipping invalid JSON on line {line_num}: {e}")
                    except Exception as e:
                        logger.warning(f"Skipping invalid prompt on line {line_num}: {e}")
            
            logger.info(f"Loaded {len(prompts)} prompts from {file_path}")
            return prompts
            
        except FileNotFoundError:
            raise StoryGenerationError(f"Prompts file not found: {file_path}")
        except Exception as e:
            raise StoryGenerationError(f"Failed to load prompts from {file_path}: {e}")
    
    def get_generation_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the generation process.
        
        Returns:
            Dictionary with generation statistics
        """
        return {
            'total_generations': self._generation_count,
            'model_manager_stats': self.model_manager.get_cache_stats()
        }
