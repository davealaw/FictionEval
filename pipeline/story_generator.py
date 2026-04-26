"""
Story Generation Engine for Pipeline Integration

This module handles story generation using lmstudio-python, providing both
single and batch generation capabilities with validation and metadata preservation.
"""

import logging
import time
import json
import re
import traceback
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict, replace
from datetime import datetime

from config.pipeline_config import GenerationConfig
from pipeline.model_manager import ModelManager, ModelManagerError
from pipeline.story_validation import (
    BEGIN_MARKER,
    END_MARKER,
    StoryValidationResult,
    TRUNCATION_STOP_REASONS,
    extract_story as extract_story_text,
    validate_story_candidate,
)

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


@dataclass
class GenerationPassResult:
    """Result of a single generation pass, including any cap-pressure retry."""

    response: str
    initial_stats: Dict[str, Any]
    final_stats: Dict[str, Any]
    validation_result: StoryValidationResult
    response_length: int
    model_time: float
    effective_config: GenerationConfig
    token_retry_info: Optional[Dict[str, Any]] = None
    token_retry_stats: Optional[Dict[str, Any]] = None


class StoryGenerationError(Exception):
    """Base exception for story generation errors."""
    pass


class StoryValidationError(StoryGenerationError):
    """Raised when generated story fails validation."""
    def __init__(
        self,
        message: str,
        *,
        raw_response: str = "",
        cleaned_story: str = "",
        validation_meta: Optional[Dict[str, Any]] = None,
        stop_reason: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.raw_response = raw_response
        self.cleaned_story = cleaned_story
        self.validation_meta = validation_meta or {}
        self.stop_reason = stop_reason


CONTINUATION_MIN_CHARS = 200
CONTINUATION_CONTEXT_CHARS = 4000
CONTRACT_RETRY_MIN_CHARS = 80
MIN_CONTINUATION_TOKENS = 256
CONTINUATION_TOKEN_BUFFER = 128
MIN_ENDING_REPAIR_TOKENS = 192
MAX_ENDING_REPAIR_TOKENS = 768
ENDING_REPAIR_TOKEN_BUFFER = 96
ESTIMATED_TOKENS_PER_WORD = 1.6
TOKEN_RETRYABLE_ERRORS = {"missing_end_marker", "truncated_story", "incomplete_ending"}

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
    
    @staticmethod
    def extract_story(text: str) -> tuple[str, dict]:
        return extract_story_text(text)

    def _validate_story_candidate(
        self,
        story: str,
        *,
        min_length: int = 50,
        stop_reason: Optional[str] = None,
    ) -> StoryValidationResult:
        result = validate_story_candidate(story, min_length=min_length, stop_reason=stop_reason)
        self._last_story = result.story
        self._last_story_meta = result.to_metadata()
        self._last_validation_result = result
        return result

    def validate_generated_story(
        self,
        story: str,
        min_length: int = 50,
        stop_reason: Optional[str] = None,
    ) -> bool:
        """
        Validate that a generated story meets basic quality criteria.
        Uses shared story validation so the pipeline has a single validity model.
        """
        result = self._validate_story_candidate(
            story,
            min_length=min_length,
            stop_reason=stop_reason,
        )
        if result.passed:
            return True

        logger.warning("Story validation failed: %s", result.error_code)
        if result.story:
            logger.warning("   Cleaned story repr: %r", result.story[:200])
        logger.warning("   Validation metadata: %s", result.to_metadata())
        return False

    def _should_attempt_continuation(
        self,
        validation_result: StoryValidationResult,
        stats: Optional[Dict[str, Any]],
        config: GenerationConfig,
    ) -> tuple[bool, str]:
        if not config.continue_on_missing_end:
            return False, "disabled"
        if not validation_result.raw_response:
            return False, "empty_response"
        if validation_result.passed:
            return False, "already_valid"

        partial_story = validation_result.story.strip()
        if (
            len(validation_result.raw_response.strip()) < CONTINUATION_MIN_CHARS
            and len(partial_story) < CONTINUATION_MIN_CHARS
        ):
            return False, "too_short"

        if not self._has_usable_continuation_prefix(validation_result):
            return False, "non_story_prefix"

        if validation_result.retryable and len(partial_story) >= CONTRACT_RETRY_MIN_CHARS:
            return True, validation_result.error_code or "retryable_validation_error"

        stop_reason = ""
        if stats:
            stop_reason = stats.get("stop_reason") or ""
        stop_reason = stop_reason.lower() if isinstance(stop_reason, str) else ""
        if stop_reason in TRUNCATION_STOP_REASONS:
            if partial_story and len(partial_story) >= CONTRACT_RETRY_MIN_CHARS:
                return True, f"stop_reason:{stop_reason}"
            return True, f"stop_reason:{stop_reason}"

        return False, "no_signal"

    @staticmethod
    def _has_usable_continuation_prefix(validation_result: StoryValidationResult) -> bool:
        partial_story = validation_result.story.strip()
        if not partial_story:
            return False
        if validation_result.outline_like:
            return False
        if (
            validation_result.prose_paragraph_count == 0
            and (
                validation_result.list_line_count > 0
                or validation_result.contamination_flags
                or validation_result.cleaned_away_contamination
            )
        ):
            return False
        return True

    @staticmethod
    def _strip_markers(text: str) -> str:
        return text.replace(BEGIN_MARKER, "").replace(END_MARKER, "")

    def _build_continuation_context(self, story: str) -> str:
        story = story.strip()
        if not story:
            return story

        title_line = ""
        body = story
        lines = story.splitlines()
        if lines and lines[0].lower().startswith("title:"):
            title_line = lines[0].strip()
            body = "\n".join(lines[1:]).strip()

        if len(body) > CONTINUATION_CONTEXT_CHARS:
            body = body[-CONTINUATION_CONTEXT_CHARS:]
            newline_idx = body.find("\n")
            if 0 <= newline_idx < 200:
                body = body[newline_idx + 1:]
            body = body.lstrip()

        if title_line:
            if body:
                return f"{title_line}\n\n{body}".strip()
            return title_line
        return body

    @staticmethod
    def _count_words(text: str) -> int:
        return len(re.findall(r"\b\w+(?:'\w+)?\b", text or ""))

    @staticmethod
    def _extract_requested_word_count(prompt_text: str) -> Optional[int]:
        if not prompt_text:
            return None

        explicit_match = re.search(
            r"(?i)\b(?:approximately|approx\.?|roughly|about)\s+(\d{2,5})\s+words?\b",
            prompt_text,
        )
        if explicit_match:
            return int(explicit_match.group(1))

        generic_match = re.search(r"(?i)\b(\d{2,5})\s+words?\b", prompt_text)
        if generic_match:
            return int(generic_match.group(1))

        return None

    @staticmethod
    def _completion_ratio(stats: Optional[Dict[str, Any]], max_tokens: int) -> float:
        if not stats or max_tokens <= 0:
            return 0.0

        completion_tokens = stats.get("completion_tokens")
        if not isinstance(completion_tokens, (int, float)) or completion_tokens <= 0:
            return 0.0

        return float(completion_tokens) / float(max_tokens)

    def _should_attempt_token_retry(
        self,
        validation_result: StoryValidationResult,
        stats: Optional[Dict[str, Any]],
        config: GenerationConfig,
    ) -> tuple[bool, str]:
        if not config.adaptive_token_retry_enabled:
            return False, "disabled"
        if validation_result.passed or not validation_result.retryable:
            return False, "already_valid"
        if validation_result.error_code not in TOKEN_RETRYABLE_ERRORS:
            return False, validation_result.error_code or "not_retryable"

        stop_reason = ""
        if stats:
            stop_reason = stats.get("stop_reason") or ""
        stop_reason = stop_reason.lower() if isinstance(stop_reason, str) else ""
        completion_ratio = self._completion_ratio(stats, config.max_tokens)

        if stop_reason in TRUNCATION_STOP_REASONS and completion_ratio >= config.adaptive_token_retry_threshold:
            return True, f"cap_pressure:{stop_reason}"

        if (
            validation_result.error_code == "missing_end_marker"
            and completion_ratio >= config.adaptive_token_retry_threshold
        ):
            return True, "cap_pressure:completion_ratio"

        return False, "no_cap_pressure"

    def _adjust_config_for_token_retry(self, config: GenerationConfig) -> GenerationConfig:
        adjusted_max_tokens = int(config.max_tokens * config.adaptive_token_retry_factor)
        if config.adaptive_token_retry_max_tokens is not None:
            adjusted_max_tokens = min(adjusted_max_tokens, config.adaptive_token_retry_max_tokens)
        adjusted_max_tokens = max(config.max_tokens, adjusted_max_tokens)
        return replace(config, max_tokens=adjusted_max_tokens)

    def _resolve_continuation_max_tokens(
        self,
        prompt: StoryPrompt,
        config: GenerationConfig,
        story_so_far: str,
    ) -> int:
        if config.continuation_max_tokens is not None:
            return config.continuation_max_tokens

        target_words = self._extract_requested_word_count(prompt.prompt)
        if target_words:
            current_words = self._count_words(story_so_far)
            remaining_words = max(target_words - current_words, 0)
            estimated_tokens = int(remaining_words * ESTIMATED_TOKENS_PER_WORD) + CONTINUATION_TOKEN_BUFFER
            return min(config.max_tokens, max(MIN_CONTINUATION_TOKENS, estimated_tokens))

        fallback_tokens = max(MIN_CONTINUATION_TOKENS, config.max_tokens // 2)
        return min(config.max_tokens, fallback_tokens)

    def _should_attempt_ending_repair(
        self,
        validation_result: StoryValidationResult,
        stats: Optional[Dict[str, Any]],
        config: GenerationConfig,
    ) -> tuple[bool, str]:
        if not config.ending_repair_enabled:
            return False, "disabled"
        if validation_result.passed or not validation_result.retryable:
            return False, "already_valid"
        if validation_result.complete_ending:
            return False, "already_complete"
        if validation_result.word_count < config.ending_repair_min_words:
            return False, "prefix_too_short"
        if not self._has_usable_continuation_prefix(validation_result):
            return False, "non_story_prefix"

        error_code = validation_result.error_code or ""
        stop_reason = ""
        if stats:
            stop_reason = stats.get("stop_reason") or ""
        stop_reason = stop_reason.lower() if isinstance(stop_reason, str) else ""

        if error_code in {"truncated_story", "missing_end_marker", "incomplete_ending"}:
            return True, error_code

        if (
            error_code == "insufficient_sentence_structure"
            and stop_reason in TRUNCATION_STOP_REASONS
        ):
            return True, f"{error_code}:{stop_reason}"

        if (
            error_code == "meta_contamination"
            and validation_result.cleaned_away_contamination
            and stop_reason in TRUNCATION_STOP_REASONS
        ):
            return True, f"trimmed_{error_code}:{stop_reason}"

        return False, error_code or "not_ending_repairable"

    def _resolve_ending_repair_max_tokens(
        self,
        prompt: StoryPrompt,
        config: GenerationConfig,
        story_so_far: str,
    ) -> int:
        if config.ending_repair_max_tokens is not None:
            return min(config.max_tokens, config.ending_repair_max_tokens)

        target_words = self._extract_requested_word_count(prompt.prompt)
        current_words = self._count_words(story_so_far)
        if target_words:
            remaining_words = max(target_words - current_words, 0)
            target_finish_words = min(max(remaining_words, 80), 220)
        else:
            target_finish_words = 140 if current_words >= config.ending_repair_min_words else 180

        estimated_tokens = int(target_finish_words * ESTIMATED_TOKENS_PER_WORD) + ENDING_REPAIR_TOKEN_BUFFER
        bounded_tokens = min(MAX_ENDING_REPAIR_TOKENS, estimated_tokens)
        return min(config.max_tokens, max(MIN_ENDING_REPAIR_TOKENS, bounded_tokens))

    def _run_generation_pass(
        self,
        *,
        prompt_text: str,
        model_key: str,
        config: GenerationConfig,
        story_id: int,
    ) -> GenerationPassResult:
        pass_start_time = time.time()
        response, stats = self.model_manager.query_for_generation(
            prompt=prompt_text,
            model_key=model_key,
            config=config,
            current=story_id,
        )
        model_time = time.time() - pass_start_time
        initial_stats = stats.copy() if stats else {}
        final_stats = initial_stats.copy()
        response_length = len(response) if response else 0
        validation_result = self._validate_story_candidate(
            response,
            stop_reason=final_stats.get("stop_reason"),
        )
        effective_config = config
        token_retry_info = None
        token_retry_stats = None

        should_retry_with_tokens, retry_reason = self._should_attempt_token_retry(
            validation_result,
            initial_stats,
            config,
        )
        if should_retry_with_tokens:
            retry_config = self._adjust_config_for_token_retry(config)
            if retry_config.max_tokens > config.max_tokens:
                logger.info(
                    "🔁 Story %s hit token cap pressure (%s); retrying with max_tokens=%s.",
                    story_id,
                    retry_reason,
                    retry_config.max_tokens,
                )
                retry_start_time = time.time()
                retry_response, retry_stats = self.model_manager.query_for_generation(
                    prompt=prompt_text,
                    model_key=model_key,
                    config=retry_config,
                    current=story_id,
                )
                retry_duration = time.time() - retry_start_time
                model_time += retry_duration
                response = retry_response
                response_length = len(response) if response else 0
                token_retry_stats = retry_stats.copy() if retry_stats else {}
                final_stats = token_retry_stats.copy() if token_retry_stats else final_stats
                validation_result = self._validate_story_candidate(
                    response,
                    stop_reason=final_stats.get("stop_reason"),
                )
                effective_config = retry_config
                token_retry_info = {
                    "attempted": True,
                    "reason": retry_reason,
                    "from_max_tokens": config.max_tokens,
                    "to_max_tokens": retry_config.max_tokens,
                    "model_time": retry_duration,
                    "response_length": response_length,
                    "initial_stop_reason": initial_stats.get("stop_reason"),
                    "retry_stop_reason": final_stats.get("stop_reason"),
                }

        return GenerationPassResult(
            response=response,
            initial_stats=initial_stats,
            final_stats=final_stats,
            validation_result=validation_result,
            response_length=response_length,
            model_time=model_time,
            effective_config=effective_config,
            token_retry_info=token_retry_info,
            token_retry_stats=token_retry_stats,
        )

    def _prepare_continuation_prompt(
        self, prompt: StoryPrompt, config: GenerationConfig, story_so_far: str
    ) -> str:
        context_parts = []
        if prompt.theme:
            context_parts.append(f"Theme: {prompt.theme}")
        if prompt.time_period:
            context_parts.append(f"Time Period: {prompt.time_period}")
        context_str = " | ".join(context_parts)

        instructions = (
            "Continue this story from its exact last line.\n"
            "Return only new story prose.\n"
            "Do not restart the story.\n"
            "Do not repeat the title.\n"
            "Do not include markers, headings, bullets, notes, or explanation.\n"
            "Finish the story with a natural ending.\n"
        )
        story_block = f"Story so far:\n{story_so_far}\n"

        if context_str:
            user_block = (
                f"Context: {context_str}\n\n"
                f"User Request: {prompt.prompt}\n\n"
                f"{instructions}\n{story_block}"
            )
        else:
            user_block = (
                f"User Request: {prompt.prompt}\n\n"
                f"{instructions}\n{story_block}"
            )

        return user_block

    def _prepare_ending_repair_prompt(
        self, prompt: StoryPrompt, config: GenerationConfig, story_so_far: str
    ) -> str:
        context_parts = []
        if prompt.theme:
            context_parts.append(f"Theme: {prompt.theme}")
        if prompt.time_period:
            context_parts.append(f"Time Period: {prompt.time_period}")
        context_str = " | ".join(context_parts)

        instructions = (
            "Finish only the ending of the story below.\n"
            "Write only 1-2 final paragraphs of new prose.\n"
            "Continue from the exact last line shown below.\n"
            "Do not repeat the title or any earlier text.\n"
            "Do not include markers, headings, bullets, notes, analysis, or explanation.\n"
            "End with a natural final sentence.\n"
        )
        story_block = f"Story so far:\n{story_so_far}\n"

        if context_str:
            return (
                f"Context: {context_str}\n\n"
                f"User Request: {prompt.prompt}\n\n"
                f"{instructions}\n{story_block}"
            )
        return f"User Request: {prompt.prompt}\n\n{instructions}\n{story_block}"

    def _clean_continuation_text(self, continuation: str, has_title: bool) -> str:
        cleaned, _ = self.extract_story(continuation)
        cleaned = self._strip_markers(cleaned).strip()
        if has_title and cleaned.lower().startswith("title:"):
            lines = cleaned.splitlines()
            cleaned = "\n".join(lines[1:]).lstrip()
        return cleaned.strip()

    def _attempt_ending_repair(
        self,
        *,
        prompt: StoryPrompt,
        config: GenerationConfig,
        model_key: str,
        story_id: int,
        validation_result: StoryValidationResult,
        repair_reason: str,
    ) -> tuple[str, Optional[Dict[str, Any]], Dict[str, Any], float, bool]:
        story_prefix = validation_result.story.strip()
        story_context = self._build_continuation_context(story_prefix)
        repair_prompt = self._prepare_ending_repair_prompt(prompt, config, story_context)
        repair_max_tokens = self._resolve_ending_repair_max_tokens(prompt, config, story_prefix)
        repair_config = replace(config, max_tokens=repair_max_tokens)

        repair_start_time = time.time()
        repair_response, repair_stats = self.model_manager.query_for_generation(
            prompt=repair_prompt,
            model_key=model_key,
            config=repair_config,
            current=story_id,
        )
        repair_duration = time.time() - repair_start_time

        repair_clean = self._clean_continuation_text(
            repair_response,
            story_prefix.lstrip().lower().startswith("title:"),
        )
        repair_used = False
        merged_response = validation_result.raw_response
        if repair_clean:
            merged_body = self._merge_story_parts(
                self._strip_markers(story_prefix),
                repair_clean,
            )
            merged_response = f"{BEGIN_MARKER}\n{merged_body.strip()}\n{END_MARKER}"
            repair_used = True

        repair_info = {
            "attempted": True,
            "used": repair_used,
            "reason": repair_reason,
            "prompt_length": len(repair_prompt),
            "context_chars": len(story_context),
            "response_length": len(repair_response or ""),
            "model_time": repair_duration,
            "max_tokens": repair_max_tokens,
            "stop_reason": (repair_stats or {}).get("stop_reason"),
        }
        return merged_response, repair_stats, repair_info, repair_duration, repair_used

    @staticmethod
    def _merge_story_parts(head: str, tail: str) -> str:
        head = head.rstrip()
        tail = tail.lstrip()
        if not head:
            return tail
        if not tail:
            return head

        # If the continuation restarted, drop any repeated tail from the beginning.
        window = min(len(head), 400)
        head_tail = head[-window:]
        idx = tail.find(head_tail)
        if idx != -1:
            tail = tail[idx + len(head_tail):].lstrip()
            if not tail:
                return head

        max_overlap = min(len(head), len(tail), 500)
        overlap = 0
        for i in range(1, max_overlap + 1):
            if head[-i:] == tail[:i]:
                overlap = i
        if overlap >= 20:
            tail = tail[overlap:].lstrip()

        joiner = "\n" if not head.endswith("\n") else ""
        return head + joiner + tail

    def _prepare_generation_prompt(self, prompt: StoryPrompt, config: GenerationConfig) -> str:
        """
        Prepare the user prompt for generation.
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

        # Compose the final user request with context + guardrails + contract.
        # Avoid brace placeholders because some models echo them verbatim.
        if context_str:
            user_block = (
                f"Context: {context_str}\n\n"
                f"User Request: {prompt.prompt}\n\n"
                f"{guardrails}\n"
                "Required format:\n"
                f"{BEGIN_MARKER}\n"
                "Title: An original title\n\n"
                "Write the complete story prose here.\n"
                f"{END_MARKER}\n\n"
                "Do not output placeholder text such as 'Title: ...', brace-delimited placeholders, or '[Story]'."
            )
        else:
            user_block = (
                f"User Request: {prompt.prompt}\n\n"
                f"{guardrails}\n"
                "Required format:\n"
                f"{BEGIN_MARKER}\n"
                "Title: An original title\n\n"
                "Write the complete story prose here.\n"
                f"{END_MARKER}\n\n"
                "Do not output placeholder text such as 'Title: ...', brace-delimited placeholders, or '[Story]'."
            )

        return user_block

    def _should_attempt_contract_retry(
        self,
        response: str,
        validation_meta: Optional[Dict[str, Any]],
    ) -> tuple[bool, str]:
        if not response or len(response.strip()) < CONTRACT_RETRY_MIN_CHARS:
            return False, "too_short_for_retry"

        meta = validation_meta or {}
        validation_error = meta.get("error_code") or meta.get("validation_error")
        if validation_error in {
            "missing_end_marker",
            "truncated_story",
            "incomplete_ending",
            "meta_contamination",
            "non_narrative_output",
            "placeholder_output",
            "too_short",
            "insufficient_sentence_structure",
        }:
            return True, validation_error

        return False, "not_retryable"

    def _prepare_contract_retry_prompt(self, prompt: StoryPrompt, failure_reason: str) -> str:
        context_parts = []
        if prompt.theme:
            context_parts.append(f"Theme: {prompt.theme}")
        if prompt.time_period:
            context_parts.append(f"Time Period: {prompt.time_period}")
        context_str = " | ".join(context_parts)

        retry_block = (
            "Your previous reply for this request was unusable. Answer again from scratch.\n"
            f"Failure mode: {failure_reason}.\n"
            "- Do NOT include analysis, planning, or commentary.\n"
            "- Do NOT include placeholders like 'Title: ...', brace-delimited placeholders, or '[Story]'.\n"
            f"- Start with {BEGIN_MARKER} on its own line.\n"
            "- On the next line, write 'Title: ' followed by an actual title.\n"
            "- Then write the full story prose only.\n"
            f"- End with {END_MARKER} on its own line.\n"
        )

        if context_str:
            return (
                f"Context: {context_str}\n\n"
                f"User Request: {prompt.prompt}\n\n"
                f"{retry_block}"
            )
        return f"User Request: {prompt.prompt}\n\n{retry_block}"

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
            
            logger.debug(f"Sending generation request to model '{model_key}'...")
            initial_pass = self._run_generation_pass(
                prompt_text=full_prompt,
                model_key=model_key,
                config=config,
                story_id=story_id,
            )
            response = initial_pass.response
            response_length = initial_pass.response_length
            initial_stats = initial_pass.initial_stats.copy()
            final_response_stats = initial_pass.final_stats.copy()
            validation_result = initial_pass.validation_result
            active_generation_config = initial_pass.effective_config
            token_retry_info = initial_pass.token_retry_info
            token_retry_stats = initial_pass.token_retry_stats
            continuation_info = None
            continuation_stats = None
            continuation_duration = 0.0
            continuation_used = False
            model_duration_total = initial_pass.model_time
            contract_retry_info = None
            contract_retry_stats = None
            contract_retry_duration = 0.0
            contract_retry_continuation_stats = None
            contract_retry_token_retry_stats = None
            ending_repair_info = None
            ending_repair_stats = None
            ending_repair_duration = 0.0
            ending_repair_used = False

            logger.info(
                f"📤 Model response received for story {story_id}: {response_length} chars in {initial_pass.model_time:.2f}s"
            )

            pre_continuation_response = response
            pre_continuation_stats = final_response_stats.copy()

            should_continue, continue_reason = self._should_attempt_continuation(
                validation_result,
                final_response_stats,
                active_generation_config,
            )
            if should_continue:
                partial_story = validation_result.story
                if partial_story:
                    logger.info(
                        "🔁 Story %s needs continuation (%s).",
                        story_id,
                        continue_reason,
                    )
                    story_context = self._build_continuation_context(partial_story)
                    continuation_prompt = self._prepare_continuation_prompt(
                        prompt,
                        active_generation_config,
                        story_context,
                    )
                    continuation_max_tokens = self._resolve_continuation_max_tokens(
                        prompt,
                        active_generation_config,
                        partial_story,
                    )
                    continuation_config = replace(
                        active_generation_config,
                        max_tokens=continuation_max_tokens,
                    )

                    continuation_start_time = time.time()
                    continuation_response, continuation_stats = self.model_manager.query_for_generation(
                        prompt=continuation_prompt,
                        model_key=model_key,
                        config=continuation_config,
                        current=story_id,
                    )
                    continuation_duration = time.time() - continuation_start_time
                    model_duration_total += continuation_duration

                    continuation_clean = self._clean_continuation_text(
                        continuation_response, partial_story.lstrip().lower().startswith("title:")
                    )
                    if continuation_clean:
                        merged_body = self._merge_story_parts(
                            self._strip_markers(partial_story), continuation_clean
                        )
                        response = f"{BEGIN_MARKER}\n{merged_body.strip()}\n{END_MARKER}"
                        response_length = len(response)
                        continuation_used = True
                        final_response_stats = continuation_stats.copy() if continuation_stats else final_response_stats
                    else:
                        logger.warning(f"Continuation for story {story_id} was empty after cleaning; keeping original response.")

                    continuation_info = {
                        "attempted": True,
                        "used": continuation_used,
                        "reason": continue_reason,
                        "prompt_length": len(continuation_prompt),
                        "context_chars": len(story_context),
                        "response_length": len(continuation_response or ""),
                        "model_time": continuation_duration,
                        "max_tokens": continuation_max_tokens,
                        "stop_reason": (continuation_stats or {}).get("stop_reason"),
                    }
                else:
                    logger.warning(f"Continuation skipped for story {story_id}: no usable story content found.")
            
            # Validate the generated story
            logger.debug(f"Validating generated story {story_id}...")
            validation_start_time = time.time()
            validation_result = self._validate_story_candidate(
                response,
                stop_reason=final_response_stats.get("stop_reason"),
            )

            if not validation_result.passed:
                validation_meta = validation_result.to_metadata()
                cleaned_story = validation_result.story or ""
                should_retry_contract, retry_reason = self._should_attempt_contract_retry(
                    response,
                    validation_meta,
                )

                if continuation_used:
                    original_validation_result = self._validate_story_candidate(
                        pre_continuation_response,
                        stop_reason=pre_continuation_stats.get("stop_reason"),
                    )
                else:
                    original_validation_result = None

                if continuation_used and original_validation_result and original_validation_result.passed:
                    logger.warning(
                        f"Merged continuation failed validation for story {story_id}; "
                        "falling back to original response."
                    )
                    response = pre_continuation_response
                    response_length = len(response) if response else 0
                    continuation_used = False
                    final_response_stats = pre_continuation_stats.copy()
                    validation_result = original_validation_result
                    if continuation_info:
                        continuation_info["used"] = False
                        continuation_info["fallback"] = "merged_failed_validation"
                elif should_retry_contract:
                    logger.warning(
                        "Retrying story %s after validation failure (%s).",
                        story_id,
                        retry_reason,
                    )
                    retry_prompt = self._prepare_contract_retry_prompt(prompt, retry_reason)
                    retry_pass = self._run_generation_pass(
                        prompt_text=retry_prompt,
                        model_key=model_key,
                        config=active_generation_config,
                        story_id=story_id,
                    )
                    contract_retry_duration = retry_pass.model_time
                    model_duration_total += retry_pass.model_time

                    retry_continuation_used = False
                    retry_continuation_info = None
                    retry_continuation_stats = None
                    retry_response = retry_pass.response
                    retry_stats = retry_pass.initial_stats.copy()
                    retry_validation_result = retry_pass.validation_result
                    retry_should_continue, retry_continue_reason = self._should_attempt_continuation(
                        retry_validation_result,
                        retry_pass.final_stats,
                        retry_pass.effective_config,
                    )
                    if retry_should_continue:
                        retry_partial_story = retry_validation_result.story
                        if retry_partial_story:
                            retry_story_context = self._build_continuation_context(retry_partial_story)
                            retry_continuation_prompt = self._prepare_continuation_prompt(
                                prompt,
                                retry_pass.effective_config,
                                retry_story_context,
                            )
                            retry_continuation_max_tokens = self._resolve_continuation_max_tokens(
                                prompt,
                                retry_pass.effective_config,
                                retry_partial_story,
                            )
                            retry_continuation_config = replace(
                                retry_pass.effective_config,
                                max_tokens=retry_continuation_max_tokens,
                            )
                            retry_continuation_start_time = time.time()
                            retry_continuation_response, retry_continuation_stats = self.model_manager.query_for_generation(
                                prompt=retry_continuation_prompt,
                                model_key=model_key,
                                config=retry_continuation_config,
                                current=story_id,
                            )
                            retry_continuation_duration = time.time() - retry_continuation_start_time
                            contract_retry_duration += retry_continuation_duration
                            model_duration_total += retry_continuation_duration
                            retry_continuation_clean = self._clean_continuation_text(
                                retry_continuation_response,
                                retry_partial_story.lstrip().lower().startswith("title:"),
                            )
                            if retry_continuation_clean:
                                retry_merged_body = self._merge_story_parts(
                                    self._strip_markers(retry_partial_story),
                                    retry_continuation_clean,
                                )
                                retry_response = f"{BEGIN_MARKER}\n{retry_merged_body.strip()}\n{END_MARKER}"
                                retry_continuation_used = True
                            retry_continuation_info = {
                                "attempted": True,
                                "used": retry_continuation_used,
                                "reason": retry_continue_reason,
                                "max_tokens": retry_continuation_max_tokens,
                                "stop_reason": (retry_continuation_stats or {}).get("stop_reason"),
                            }

                    response = retry_response
                    response_length = len(response) if response else 0
                    contract_retry_stats = retry_stats.copy() if retry_stats else {}
                    contract_retry_continuation_stats = retry_continuation_stats
                    contract_retry_token_retry_stats = retry_pass.token_retry_stats
                    contract_retry_info = {
                        "attempted": True,
                        "reason": retry_reason,
                        "model_time": contract_retry_duration,
                        "token_retry": retry_pass.token_retry_info,
                        "continuation": retry_continuation_info,
                    }
                    if retry_continuation_used and retry_continuation_stats:
                        final_response_stats = retry_continuation_stats.copy()
                    else:
                        final_response_stats = retry_pass.final_stats.copy()
                    continuation_used = retry_continuation_used
                    active_generation_config = retry_pass.effective_config

                    validation_result = self._validate_story_candidate(
                        response,
                        stop_reason=final_response_stats.get("stop_reason"),
                    )
                if not validation_result.passed:
                    should_repair_ending, ending_repair_reason = self._should_attempt_ending_repair(
                        validation_result,
                        final_response_stats,
                        active_generation_config,
                    )
                    if should_repair_ending:
                        logger.warning(
                            "Repairing ending for story %s after validation failure (%s).",
                            story_id,
                            ending_repair_reason,
                        )
                        response, ending_repair_stats, ending_repair_info, ending_repair_duration, ending_repair_used = (
                            self._attempt_ending_repair(
                                prompt=prompt,
                                config=active_generation_config,
                                model_key=model_key,
                                story_id=story_id,
                                validation_result=validation_result,
                                repair_reason=ending_repair_reason,
                            )
                        )
                        model_duration_total += ending_repair_duration
                        if ending_repair_used and ending_repair_stats:
                            final_response_stats = ending_repair_stats.copy()
                            response_length = len(response) if response else 0
                        validation_result = self._validate_story_candidate(
                            response,
                            stop_reason=final_response_stats.get("stop_reason"),
                        )

                if not validation_result.passed:
                    validation_duration = time.time() - validation_start_time
                    logger.error(f"💥 Story {story_id} failed validation after recovery in {validation_duration:.2f}s")
                    logger.debug(f"Failed story preview: {response[:200]}..." if response else "Empty response")
                    raise StoryValidationError(
                        f"Generated story {story_id} failed validation",
                        raw_response=response,
                        cleaned_story=validation_result.story or cleaned_story,
                        validation_meta=validation_result.to_metadata(),
                        stop_reason=final_response_stats.get("stop_reason"),
                    )
            
            validation_duration = time.time() - validation_start_time
            logger.debug(f"✅ Story {story_id} passed validation in {validation_duration:.2f}s")
            cleaned_story = validation_result.story or response.strip()
            
            # Prepare generation parameters for metadata
            generation_params = {
                'temperature': config.temperature,
                'max_tokens': config.max_tokens,
                'top_p': config.top_p,
                'top_k': config.top_k,
                'repeat_penalty': config.repeat_penalty,
                'system_prompt': config.system_prompt,
                'effective_max_tokens': active_generation_config.max_tokens,
                'prompt_length': prompt_length,
                'full_prompt_length': full_prompt_length,
                'adaptive_token_retry_enabled': config.adaptive_token_retry_enabled,
                'adaptive_token_retry_used': token_retry_info is not None,
                'continuation_enabled': config.continue_on_missing_end,
                'continuation_max_tokens': config.continuation_max_tokens,
                'continuation_used': continuation_used,
                'ending_repair_enabled': config.ending_repair_enabled,
                'ending_repair_used': ending_repair_used,
                'ending_repair_max_tokens': config.ending_repair_max_tokens,
            }
            
            # Enhance stats with generation time and performance metrics
            enhanced_stats = final_response_stats.copy()
            total_generation_time = time.time() - generation_start_time
            prompt_tokens = initial_stats.get('prompt_tokens', 0)
            completion_tokens = initial_stats.get('completion_tokens', 0)
            total_tokens = initial_stats.get('total_tokens', 0)

            if token_retry_stats is not None:
                prompt_tokens += token_retry_stats.get('prompt_tokens', 0)
                completion_tokens += token_retry_stats.get('completion_tokens', 0)
                total_tokens += token_retry_stats.get('total_tokens', 0)
                if token_retry_info is not None:
                    token_retry_info["stats"] = token_retry_stats
                enhanced_stats["token_retry"] = token_retry_info or {"attempted": True}
            elif token_retry_info:
                enhanced_stats["token_retry"] = token_retry_info

            if continuation_stats is not None:
                prompt_tokens += continuation_stats.get('prompt_tokens', 0)
                completion_tokens += continuation_stats.get('completion_tokens', 0)
                total_tokens += continuation_stats.get('total_tokens', 0)
                if continuation_info:
                    continuation_info["stats"] = continuation_stats
                enhanced_stats["continuation"] = continuation_info or {"attempted": True}
            elif continuation_info:
                enhanced_stats["continuation"] = continuation_info

            if contract_retry_stats is not None:
                prompt_tokens += contract_retry_stats.get('prompt_tokens', 0)
                completion_tokens += contract_retry_stats.get('completion_tokens', 0)
                total_tokens += contract_retry_stats.get('total_tokens', 0)
                if contract_retry_token_retry_stats is not None:
                    prompt_tokens += contract_retry_token_retry_stats.get('prompt_tokens', 0)
                    completion_tokens += contract_retry_token_retry_stats.get('completion_tokens', 0)
                    total_tokens += contract_retry_token_retry_stats.get('total_tokens', 0)
                    if contract_retry_info is not None:
                        contract_retry_info["token_retry_stats"] = contract_retry_token_retry_stats
                if contract_retry_continuation_stats is not None:
                    prompt_tokens += contract_retry_continuation_stats.get('prompt_tokens', 0)
                    completion_tokens += contract_retry_continuation_stats.get('completion_tokens', 0)
                    total_tokens += contract_retry_continuation_stats.get('total_tokens', 0)
                    if contract_retry_info is not None:
                        contract_retry_info["continuation_stats"] = contract_retry_continuation_stats
                enhanced_stats["contract_retry"] = contract_retry_info or {"attempted": True}

            if ending_repair_stats is not None:
                prompt_tokens += ending_repair_stats.get('prompt_tokens', 0)
                completion_tokens += ending_repair_stats.get('completion_tokens', 0)
                total_tokens += ending_repair_stats.get('total_tokens', 0)
                if ending_repair_info is not None:
                    ending_repair_info["stats"] = ending_repair_stats
                enhanced_stats["ending_repair"] = ending_repair_info or {"attempted": True}
            elif ending_repair_info:
                enhanced_stats["ending_repair"] = ending_repair_info

            enhanced_stats.update({
                'generation_time': total_generation_time,
                'model_time': model_duration_total,
                'validation_time': validation_duration,
                'tokens_per_second': completion_tokens / model_duration_total if model_duration_total > 0 else 0,
                'chars_per_second': len(cleaned_story) / model_duration_total if model_duration_total > 0 else 0,
                'prompt_tokens': prompt_tokens,
                'completion_tokens': completion_tokens,
                'total_tokens': total_tokens,
                'continuation_used': continuation_used,
                'ending_repair_used': ending_repair_used,
                'raw_response_length': response_length,
                'clean_story_length': len(cleaned_story),
                'story_validation': validation_result.to_metadata(),
                'extraction_meta': dict(validation_result.extraction_meta),
            })
            
            # Create and return the generated story object
            generated_story = GeneratedStory(
                id=story_id,
                prompt=prompt.prompt,
                story=cleaned_story,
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
                failed_stats = {
                    'error': str(e),
                    'error_type': type(e).__name__,
                    'generation_time': story_duration,
                    'failed': True,
                }
                if isinstance(e, StoryValidationError):
                    failed_stats['story_validation'] = e.validation_meta
                
                # Create a placeholder story for failed generations to maintain indexing
                failed_story = GeneratedStory(
                    id=story_id,
                    prompt=prompt.prompt,
                    story="[GENERATION FAILED]",
                    model=model_key,
                    theme=prompt.theme,
                    time_period=prompt.time_period,
                    generation_params=None,
                    stats=failed_stats,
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
