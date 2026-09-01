"""
Story Evaluation Engine for Pipeline Integration

This module handles story evaluation using lmstudio-python, providing comprehensive
evaluation capabilities with JSON response parsing and error handling.
"""

import logging
import time
import json
import re
import traceback
from typing import List, Dict, Any, Optional, Tuple, TYPE_CHECKING
from dataclasses import dataclass, asdict, field
from datetime import datetime

from config.pipeline_config import EvaluationConfig
from pipeline.model_manager import ModelManager, ModelManagerError
from pipeline.quality_control import QualityController, QualityControlConfig, QualityResult
from pipeline.story_validation import generation_failure_reason, generation_succeeded

logger = logging.getLogger(__name__)


@dataclass
class EvaluatedStory:
    """Represents an evaluated story with scores and metadata."""
    id: int
    prompt: str
    story: str
    model: str
    theme: Optional[str] = None
    time_period: Optional[str] = None
    generation_params: Optional[Dict[str, Any]] = None
    stats: Optional[Dict[str, Any]] = None
    timestamp: Optional[str] = None
    scores: Optional[Dict[str, Any]] = None
    evaluator_model: Optional[str] = None
    evaluation_timestamp: Optional[str] = None
    # Quality control metadata fields
    quality_result: Optional[QualityResult] = None
    retry_count: int = 0
    quality_flags: List[str] = field(default_factory=list)
    original_stop_reason: Optional[str] = None
    final_stop_reason: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        result = asdict(self)
        
        # Handle quality_result serialization if present
        if self.quality_result is not None:
            result['quality_result'] = self.quality_result.to_dict()
        
        return result


class StoryEvaluationError(Exception):
    """Base exception for story evaluation errors."""
    pass


class EvaluationParsingError(StoryEvaluationError):
    """Raised when evaluation response cannot be parsed."""
    pass


class StoryEvaluator:
    """
    Story evaluation engine that uses lmstudio-python for evaluating stories
    with comprehensive JSON parsing and error handling.
    
    This class handles all aspects of story evaluation including prompt construction,
    model interaction, response parsing, and score validation. It supports flexible
    evaluation criteria and provides robust error recovery for malformed responses.
    
    Key Features:
    - Configurable evaluation criteria and scoring rubrics
    - Robust JSON response parsing with fallback mechanisms
    - Comprehensive error handling for malformed evaluations
    - Batch evaluation with progress tracking
    - Detailed performance metrics and timing statistics
    - Support for custom evaluation prompts and criteria
    - Graceful handling of evaluation failures
    
    The evaluator uses sophisticated parsing techniques to extract scores from
    model responses, including regex fallback for cases where JSON parsing fails.
    It integrates seamlessly with the ModelManager for reliable model operations.
    
    Example:
        >>> evaluator = StoryEvaluator(model_manager)
        >>> config = EvaluationConfig(criteria=["grammar", "engagement"])
        >>> story_data = {"story": "Once upon a time...", "id": 1}
        >>> result = evaluator.evaluate_single_story(story_data, config, "qwen2.5-7b")
    """
    
    # Default evaluation prompt template
    DEFAULT_EVALUATION_TEMPLATE = """You are an expert editor and story analyst. Evaluate this story on a 1-5 scale for each criterion:

1. Grammar and Spelling (1=many errors, 5=flawless)
2. Engagement and Interest (1=boring, 5=captivating)  
3. Originality and Avoidance of Tropes (1=clichéd, 5=highly original)
4. Character Depth and Consistency (1=flat characters, 5=well-developed)

Respond with valid JSON only:
{{
  "grammar": x,
  "engagement": x,
  "originality": x,
  "character": x,
  "summary": "Brief explanation of scores"
}}

Story to evaluate:
"{story}"
"""
    
    def __init__(self, model_manager: ModelManager, quality_control_config: Optional[QualityControlConfig] = None):
        """
        Initialize the story evaluator.
        
        Args:
            model_manager: ModelManager instance for handling model operations
            quality_control_config: Optional quality control configuration
        """
        self.model_manager = model_manager
        self._evaluation_count = 0
        
        # Initialize quality control if enabled
        if quality_control_config and quality_control_config.enabled:
            self.quality_controller = QualityController(quality_control_config)
        else:
            self.quality_controller = None
    
    def _build_evaluation_prompt(self, story: str, config: EvaluationConfig) -> str:
        """
        Build the evaluation prompt based on configuration criteria.
        
        Args:
            story: The story text to evaluate
            config: Evaluation configuration
            
        Returns:
            The complete evaluation prompt
        """
        # Create criteria descriptions based on config
        criteria_descriptions = {
            "grammar": "Grammar and Spelling (1=many errors, 5=flawless)",
            "engagement": "Engagement and Interest (1=boring, 5=captivating)",
            "originality": "Originality and Avoidance of Tropes (1=clichéd, 5=highly original)",
            "character": "Character Depth and Consistency (1=flat characters, 5=well-developed)",
            "plot": "Plot Structure and Pacing (1=poor structure, 5=excellent pacing)",
            "dialogue": "Dialogue Quality and Realism (1=unrealistic, 5=natural and engaging)",
            "setting": "Setting Description and Atmosphere (1=vague, 5=vivid and immersive)",
            "theme": "Theme Development and Depth (1=shallow, 5=profound and well-developed)"
        }
        
        # Build criteria list from config
        criteria_list = []
        json_fields = []
        
        for i, criterion in enumerate(config.criteria, 1):
            description = criteria_descriptions.get(criterion, f"{criterion.title()} (1=poor, 5=excellent)")
            criteria_list.append(f"{i}. {description}")
            json_fields.append(f'  "{criterion}": x')
        
        criteria_text = "\n".join(criteria_list)
        json_template = "{\n" + ",\n".join(json_fields) + ',\n  "summary": "Brief explanation of scores"\n}'
        
        # Build the complete prompt
        prompt = f"""Evaluate this story on a 1-5 scale for each criterion:

{criteria_text}

Respond with valid JSON only:
{json_template}

Do not include analysis, reasoning, markdown, or any text outside the JSON object.

Story to evaluate:
"{story}"
"""
        
        return prompt
    
    def parse_evaluation_response(self, response: str, expected_criteria: List[str]) -> Dict[str, Any]:
        """
        Parse evaluation response with robust error handling for malformed JSON.
        
        Args:
            response: Raw response from the evaluation model
            expected_criteria: List of criteria that should be in the response
            
        Returns:
            Dictionary with parsed scores and summary
            
        Raises:
            EvaluationParsingError: If response cannot be parsed
        """
        if not response or not isinstance(response, str):
            raise EvaluationParsingError("Empty or invalid response")
        
        # Clean the response - remove common prefixes/suffixes
        cleaned_response = response.strip()
        
        # Remove common model response patterns
        patterns_to_remove = [
            r"^Here's my evaluation:?\s*",
            r"^Based on the story:?\s*",
            r"^My evaluation:?\s*",
            r"^Evaluation:?\s*"
        ]
        
        for pattern in patterns_to_remove:
            cleaned_response = re.sub(pattern, "", cleaned_response, flags=re.IGNORECASE)
        
        # Try to extract JSON from the response
        json_candidates = []
        
        # Look for JSON blocks
        json_block_pattern = r'```(?:json)?\s*(\{.*?\})\s*```'
        json_blocks = re.findall(json_block_pattern, cleaned_response, re.DOTALL | re.IGNORECASE)
        json_candidates.extend(json_blocks)
        
        # Look for standalone JSON objects
        json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
        json_objects = re.findall(json_pattern, cleaned_response, re.DOTALL)
        json_candidates.extend(json_objects)
        
        # If no JSON found, try the entire cleaned response
        if not json_candidates:
            json_candidates = [cleaned_response]
        
        # Try to parse each candidate
        parsing_errors = []
        
        for candidate in json_candidates:
            try:
                # Clean up the candidate
                candidate = candidate.strip()
                
                # Try to parse as JSON
                parsed = json.loads(candidate)
                
                if not isinstance(parsed, dict):
                    continue

                present_criteria = [
                    criterion for criterion in expected_criteria if criterion in parsed
                ]
                if not present_criteria:
                    parsing_errors.append(
                        f"JSON object contains none of the expected criteria: {expected_criteria}"
                    )
                    continue
                
                # Validate that we have the expected criteria
                missing_criteria = []
                scores = {}
                
                for criterion in expected_criteria:
                    if criterion in parsed:
                        score = parsed[criterion]
                        # Validate score is numeric and in range
                        if isinstance(score, (int, float)) and 1 <= score <= 5:
                            scores[criterion] = float(score)
                        else:
                            raise ValueError(f"Invalid score for {criterion}: {score} (must be 1-5)")
                    else:
                        missing_criteria.append(criterion)
                
                # If we're missing criteria, try to extract them with fallback parsing
                if missing_criteria:
                    logger.warning(f"Missing criteria in evaluation: {missing_criteria}")
                    # Add default scores for missing criteria
                    for criterion in missing_criteria:
                        scores[criterion] = 3.0  # Default neutral score
                
                # Extract summary if available
                summary = parsed.get('summary', 'No summary provided')
                
                # Calculate total score
                total_score = sum(scores.values()) / len(scores) if scores else 0.0
                
                result = {
                    **scores,
                    'summary': summary,
                    'total_score': round(total_score, 2)
                }
                
                logger.debug(f"Successfully parsed evaluation: {result}")
                return result
                
            except (json.JSONDecodeError, ValueError, KeyError) as e:
                parsing_errors.append(f"Candidate '{candidate[:50]}...': {e}")
                continue
        
        # If all parsing attempts failed, try regex fallback
        try:
            return self._fallback_score_extraction(cleaned_response, expected_criteria)
        except Exception as e:
            parsing_errors.append(f"Fallback extraction: {e}")
        
        # If everything failed, raise an error with details
        error_msg = f"Failed to parse evaluation response. Errors: {'; '.join(parsing_errors)}"
        logger.error(f"{error_msg}. Original response: {response[:200]}...")
        raise EvaluationParsingError(error_msg)
    
    def _fallback_score_extraction(self, response: str, expected_criteria: List[str]) -> Dict[str, Any]:
        """
        Fallback method to extract scores using regex when JSON parsing fails.
        
        Args:
            response: The response text to parse
            expected_criteria: List of expected criteria
            
        Returns:
            Dictionary with extracted scores
            
        Raises:
            EvaluationParsingError: If fallback extraction fails
        """
        scores = {}
        extracted_count = 0
        
        # Try to extract scores using various patterns
        for criterion in expected_criteria:
            patterns = [
                rf'"{criterion}":\s*(\d+(?:\.\d+)?)',  # JSON-like
                rf'{criterion}:\s*(\d+(?:\.\d+)?)',    # Key-value
                rf'{criterion.title()}:\s*(\d+(?:\.\d+)?)',  # Capitalized
                rf'{criterion}\s*[-:=]\s*(\d+(?:\.\d+)?)',   # Various separators
            ]
            
            score_found = False
            for pattern in patterns:
                matches = re.findall(pattern, response, re.IGNORECASE)
                if matches:
                    try:
                        score = float(matches[0])
                        if 1 <= score <= 5:
                            scores[criterion] = score
                            extracted_count += 1
                            score_found = True
                            break
                    except ValueError:
                        continue
            
            # If no score found, assign default
            if not score_found:
                scores[criterion] = 3.0
                logger.warning(f"Could not extract score for {criterion}, using default 3.0")

        if extracted_count == 0:
            raise EvaluationParsingError(
                "Response contained none of the expected evaluation scores"
            )
        
        # Try to extract summary
        summary_patterns = [
            r'"summary":\s*"([^"]+)"',
            r'summary:\s*"([^"]+)"',
            r'Summary:\s*([^\n]+)',
            r'Explanation:\s*([^\n]+)'
        ]
        
        summary = "No summary extracted"
        for pattern in summary_patterns:
            matches = re.findall(pattern, response, re.IGNORECASE)
            if matches:
                summary = matches[0].strip()
                break
        
        # Calculate total score
        total_score = sum(scores.values()) / len(scores) if scores else 0.0
        
        result = {
            **scores,
            'summary': summary,
            'total_score': round(total_score, 2)
        }
        
        logger.info(f"Fallback extraction successful: {result}")
        return result
    
    def evaluate_single_story(self, story_data: Dict[str, Any], config: EvaluationConfig, 
                            evaluator_model: str) -> EvaluatedStory:
        """
        Evaluate a single story using the specified model with comprehensive error handling and quality control.
        
        Args:
            story_data: Dictionary containing story data (from GeneratedStory)
            config: Evaluation configuration
            evaluator_model: Model to use for evaluation
            
        Returns:
            EvaluatedStory object with evaluation results
            
        Raises:
            StoryEvaluationError: If evaluation fails
        """
        return self._evaluate_single_story_with_retries(story_data, config, evaluator_model, attempt=1)
    
    def _evaluate_single_story_with_retries(self, story_data: Dict[str, Any], config: EvaluationConfig, 
                                          evaluator_model: str, attempt: int = 1) -> EvaluatedStory:
        """
        Internal method to evaluate a single story with retry logic and quality control.
        
        Args:
            story_data: Dictionary containing story data (from GeneratedStory)
            config: Evaluation configuration
            evaluator_model: Model to use for evaluation
            attempt: Current attempt number (1-based)
            
        Returns:
            EvaluatedStory object with evaluation results
        """
        evaluation_start_time = time.time()
        story_id = story_data.get('id', 0)
        story_text = story_data.get('story', '')
        story_length = len(story_text) if story_text else 0
        
        # Adjust config for retry attempts if quality control is enabled
        adjusted_config = self._adjust_config_for_retry(config, attempt) if self.quality_controller else config
        
        logger.info(f"📊 Evaluating story {story_id} with model '{evaluator_model}' (attempt {attempt}, {story_length} chars)")
        logger.debug(f"Evaluation criteria: {adjusted_config.criteria}")
        logger.debug(f"Evaluation config: temp={adjusted_config.temperature}, max_tokens={adjusted_config.max_tokens}")
        
        if not story_text or story_text == "[GENERATION FAILED]" or not generation_succeeded(story_data):
            failure_reason = generation_failure_reason(story_data)
            logger.warning(
                "⚠️  Skipping evaluation of story %s: invalid generation output (%s)",
                story_id,
                failure_reason,
            )
            skip_stats = (story_data.get('stats') or {}).copy()
            skip_stats.update({
                'evaluation_error': 'invalid generation output',
                'failed': True,
                'skip_reason': failure_reason,
            })
            # Return story with default scores for failed generation
            return EvaluatedStory(
                id=story_data.get('id', 0),
                prompt=story_data.get('prompt', ''),
                story=story_data.get('story', ''),
                model=story_data.get('model', 'unknown'),
                theme=story_data.get('theme'),
                time_period=story_data.get('time_period'),
                generation_params=story_data.get('generation_params'),
                stats=skip_stats,
                timestamp=story_data.get('timestamp'),
                scores={criterion: 0.0 for criterion in adjusted_config.criteria},
                evaluator_model=evaluator_model,
                evaluation_timestamp=datetime.now().isoformat()
            )
        
        try:
            # Build evaluation prompt
            logger.debug(f"Building evaluation prompt for story {story_id}...")
            prompt_start_time = time.time()
            evaluation_prompt = self._build_evaluation_prompt(story_text, adjusted_config)
            prompt_duration = time.time() - prompt_start_time
            prompt_length = len(evaluation_prompt)
            
            logger.debug(f"Evaluation prompt built in {prompt_duration:.3f}s ({prompt_length} chars)")
            
            # Record evaluation start time
            model_start_time = time.time()
            
            # Get evaluation from model
            logger.debug(f"Sending evaluation request to model '{evaluator_model}'...")
            response, stats = self.model_manager.query_for_evaluation(
                prompt=evaluation_prompt,
                model_key=evaluator_model,
                config=adjusted_config,
                current=story_id
            )
            
            # Calculate evaluation time
            model_duration = time.time() - model_start_time
            response_length = len(response) if response else 0
            
            logger.info(f"📤 Evaluation response received for story {story_id}: {response_length} chars in {model_duration:.2f}s")
            
            # Quality control validation if enabled
            quality_result = None
            if self.quality_controller:
                evaluation_data = {
                    'response': response,
                    'expected_criteria': adjusted_config.criteria,
                    'story_id': story_id,
                    'attempt': attempt
                }
                quality_result = self.quality_controller.validate_evaluation(response, stats, evaluation_data)
                
                # Record quality metrics only on final attempt or if not retrying
                if not (quality_result.should_retry and self.quality_controller.should_retry(quality_result, attempt - 1)):
                    self.quality_controller.record_quality_metrics(quality_result)
                
                logger.debug(f"Quality assessment for story {story_id}: {quality_result.category.value} "
                           f"(confidence: {quality_result.confidence_score:.2f})")
                
                # Check if retry is needed
                if quality_result.should_retry and self.quality_controller.should_retry(quality_result, attempt - 1):
                    max_retries = self.quality_controller.config.retry_policy.max_retries
                    logger.warning(f"⚠️  Quality issues detected for story {story_id} (attempt {attempt}): "
                                 f"{', '.join(quality_result.issues)}")
                    
                    if attempt <= max_retries:
                        logger.info(f"🔄 Retrying evaluation for story {story_id} (attempt {attempt + 1}/{max_retries + 1})")
                        
                        # Record this failed retry attempt before making the next attempt
                        if attempt > 1:  # Only record for actual retries (not the initial attempt)
                            self.quality_controller.metrics.record_retry(successful=False)
                        
                        # Add retry delay if configured
                        retry_delay = self.quality_controller.config.retry_policy.retry_delay
                        if retry_delay > 0:
                            time.sleep(retry_delay)
                        
                        # Store original stop reason for tracking
                        if attempt == 1:
                            story_data_with_original = story_data.copy()
                            story_data_with_original['original_stop_reason'] = stats.get('stop_reason')
                        else:
                            story_data_with_original = story_data
                        
                        # Recursive retry with incremented attempt
                        return self._evaluate_single_story_with_retries(story_data_with_original, config, evaluator_model, attempt + 1)
                    else:
                        logger.warning(f"⚠️  Max retries ({max_retries}) exceeded for story {story_id}, proceeding with current result")
            
            # Parse the evaluation response
            parsing_start_time = time.time()
            try:
                logger.debug(f"Parsing evaluation response for story {story_id}...")
                scores = self.parse_evaluation_response(response, adjusted_config.criteria)
                parsing_duration = time.time() - parsing_start_time
                
                logger.debug(f"✅ Evaluation parsed successfully in {parsing_duration:.3f}s")
                logger.debug(f"Scores: {scores}")
                
                # If this is a retry attempt, record it based on whether it succeeded (no need for another retry)
                if attempt > 1:
                    is_successful = quality_result and not quality_result.should_retry
                    self.quality_controller.metrics.record_retry(successful=is_successful)
                
            except EvaluationParsingError as e:
                parsing_duration = time.time() - parsing_start_time
                logger.error(f"💥 Failed to parse evaluation for story {story_id} after {parsing_duration:.3f}s: {e}")
                logger.debug(f"Raw response that failed parsing: {response[:500]}..." if response else "Empty response")
                
                # Do not turn a malformed or truncated response into apparently
                # valid neutral scores. Keep the failure visible to reporting.
                scores = {
                    **{criterion: None for criterion in adjusted_config.criteria},
                    'summary': f'Evaluation parsing failed: {str(e)[:100]}',
                    'parsing_error': True
                }
                logger.warning(f"⚠️  Marking story {story_id} evaluation as failed")
            
            # Create evaluated story object
            evaluated_story = EvaluatedStory(
                id=story_data.get('id', 0),
                prompt=story_data.get('prompt', ''),
                story=story_data.get('story', ''),
                model=story_data.get('model', 'unknown'),
                theme=story_data.get('theme'),
                time_period=story_data.get('time_period'),
                generation_params=story_data.get('generation_params'),
                stats=story_data.get('stats'),
                timestamp=story_data.get('timestamp'),
                scores=scores,
                evaluator_model=evaluator_model,
                evaluation_timestamp=datetime.now().isoformat(),
                quality_result=quality_result,
                retry_count=attempt - 1,
                original_stop_reason=stats.get('stop_reason') if attempt == 1 else story_data.get('original_stop_reason'),
                final_stop_reason=stats.get('stop_reason')
            )
            
            # Set quality flags based on quality result and retry history
            if quality_result:
                evaluated_story.quality_flags = quality_result.issues.copy()
                if quality_result.category.value != 'complete':
                    evaluated_story.quality_flags.append(f"quality_{quality_result.category.value}")
                
                # If this was a retry, also add flags for the original quality issues
                if attempt > 1:
                    # Add flag indicating this was retried
                    evaluated_story.quality_flags.append("retried_evaluation")
                    
                    # Add flag for original quality category if it was different
                    original_stop_reason = story_data.get('original_stop_reason')
                    if original_stop_reason:
                        from pipeline.quality_control import StopReasonAnalyzer
                        analyzer = StopReasonAnalyzer()
                        original_category = analyzer.analyze_stop_reason(original_stop_reason)
                        if original_category.value != 'complete':
                            evaluated_story.quality_flags.append(f"original_quality_{original_category.value}")
            
            # Update stats with comprehensive evaluation timing and metrics
            if evaluated_story.stats is None:
                evaluated_story.stats = {}

            if scores.get('parsing_error'):
                evaluated_story.stats['evaluation_error'] = scores['summary']
            
            total_evaluation_time = time.time() - evaluation_start_time
            
            evaluated_story.stats.update({
                'evaluation_time': total_evaluation_time,
                'model_evaluation_time': model_duration,
                'prompt_build_time': prompt_duration,
                'parsing_time': parsing_duration,
                'evaluation_tokens': stats.get('completion_tokens', 0) if stats else 0,
                'evaluation_prompt_tokens': stats.get('prompt_tokens', 0) if stats else 0,
                'evaluation_total_tokens': stats.get('total_tokens', 0) if stats else 0,
                'evaluation_tokens_per_second': stats.get('tokens_per_second', 0) if stats else 0,
                'story_length': story_length,
                'prompt_length': prompt_length,
                'response_length': response_length,
                'stop_reason': stats.get('stop_reason') if stats else None,
                'attempt_number': attempt,
                'config_adjusted': attempt > 1
            })
            
            # Add quality control stats if available
            if quality_result:
                evaluated_story.stats.update({
                    'quality_category': quality_result.category.value,
                    'quality_confidence': quality_result.confidence_score,
                    'quality_issues_count': len(quality_result.issues),
                    'quality_recommendations_count': len(quality_result.recommendations)
                })
            
            self._evaluation_count += 1
            total_score = scores.get('total_score', 0)
            
            quality_info = f" (quality: {quality_result.category.value})" if quality_result else ""
            retry_info = f" (retry {attempt})" if attempt > 1 else ""
            
            logger.info(f"✅ Successfully evaluated story {story_id}: score {total_score:.2f} in {total_evaluation_time:.2f}s "
                       f"({stats.get('tokens_per_second', 0):.1f} tok/s){quality_info}{retry_info}")
            
            return evaluated_story
            
        except ModelManagerError as e:
            # Re-raise model manager errors with additional context
            total_duration = time.time() - evaluation_start_time
            logger.error(f"💥 Model error evaluating story {story_id} after {total_duration:.2f}s: {e}")
            raise
        except Exception as e:
            total_duration = time.time() - evaluation_start_time
            logger.error(f"💥 Unexpected error evaluating story {story_id} after {total_duration:.2f}s: {e}")
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"Full traceback:\n{traceback.format_exc()}")
            raise StoryEvaluationError(f"Failed to evaluate story {story_id}: {e}")
    
    def _adjust_config_for_retry(self, config: EvaluationConfig, attempt: int) -> EvaluationConfig:
        """
        Adjust evaluation configuration for retry attempts based on quality control policy.
        
        Args:
            config: Original evaluation configuration
            attempt: Current attempt number (1-based)
            
        Returns:
            Adjusted evaluation configuration
        """
        if not self.quality_controller or attempt == 1:
            return config
        
        retry_policy = self.quality_controller.config.retry_policy
        
        # Create a copy of the config to avoid modifying the original
        adjusted_config = EvaluationConfig(
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            criteria=config.criteria.copy(),
            system_prompt=config.system_prompt
        )
        
        # Adjust max_tokens if retry_with_increased_tokens is enabled
        if retry_policy.retry_with_increased_tokens:
            token_increase = retry_policy.token_increase_factor ** (attempt - 1)
            adjusted_config.max_tokens = int(config.max_tokens * token_increase)
            logger.debug(f"Increased max_tokens for retry attempt {attempt}: {config.max_tokens} -> {adjusted_config.max_tokens}")
        
        # Adjust temperature if configured
        if retry_policy.temperature_adjustment != 0:
            temp_adjustment = retry_policy.temperature_adjustment * (attempt - 1)
            adjusted_config.temperature = max(0.0, min(2.0, config.temperature + temp_adjustment))
            logger.debug(f"Adjusted temperature for retry attempt {attempt}: {config.temperature} -> {adjusted_config.temperature}")
        
        return adjusted_config
    
    def evaluate_stories(self, stories: List[Dict[str, Any]], config: EvaluationConfig, 
                        evaluator_model: str) -> List[EvaluatedStory]:
        """
        Evaluate multiple stories using the specified model with comprehensive error recovery.
        
        Args:
            stories: List of story dictionaries (from GeneratedStory objects)
            config: Evaluation configuration
            evaluator_model: Model to use for evaluation
            
        Returns:
            List of EvaluatedStory objects
            
        Raises:
            StoryEvaluationError: If batch evaluation setup fails
        """
        batch_start_time = time.time()
        logger.info(f"🚀 Starting batch evaluation of {len(stories)} stories with model '{evaluator_model}'")
        
        # Validate inputs
        if not stories:
            raise StoryEvaluationError("No stories provided for evaluation")
        
        if not evaluator_model:
            raise StoryEvaluationError("No evaluator model specified")
        
        # Count valid stories for evaluation
        valid_stories = [s for s in stories if generation_succeeded(s)]
        logger.info(f"📊 Found {len(valid_stories)}/{len(stories)} valid stories for evaluation")
        
        # Ensure the evaluator model is loaded
        try:
            logger.info(f"🔄 Preparing model '{evaluator_model}' for batch evaluation...")
            self.model_manager.load_model_if_needed(evaluator_model, backend="evaluator")
        except Exception as e:
            logger.error(f"💥 Failed to load evaluator model '{evaluator_model}': {e}")
            raise StoryEvaluationError(f"Failed to load evaluator model '{evaluator_model}': {e}")
        
        evaluated_stories = []
        failed_evaluations = []
        successful_evaluations = 0
        total_evaluation_time = 0
        
        # Track performance metrics
        evaluation_times = []
        scores_by_criterion = {criterion: [] for criterion in config.criteria}
        total_scores = []
        tokens_per_second_values = []
        
        logger.info(f"📊 Beginning evaluation of {len(stories)} stories...")
        
        for i, story_data in enumerate(stories):
            story_id = story_data.get('id', i + 1)
            evaluation_start_time = time.time()
            
            try:
                logger.debug(f"Processing evaluation {story_id}/{len(stories)}")
                evaluated_story = self.evaluate_single_story(story_data, config, evaluator_model)
                evaluated_stories.append(evaluated_story)
                
                # Track performance metrics for successful evaluations
                evaluation_duration = time.time() - evaluation_start_time
                evaluation_times.append(evaluation_duration)
                total_evaluation_time += evaluation_duration
                
                # Collect scores for analysis
                evaluation_error = evaluated_story.stats.get('evaluation_error') if evaluated_story.stats else None
                if evaluated_story.scores and not evaluated_story.scores.get('parsing_error') and not evaluation_error:
                    successful_evaluations += 1
                    
                    for criterion in config.criteria:
                        if criterion in evaluated_story.scores:
                            scores_by_criterion[criterion].append(evaluated_story.scores[criterion])
                    
                    if 'total_score' in evaluated_story.scores:
                        total_scores.append(evaluated_story.scores['total_score'])
                    
                    # Track tokens per second
                    if evaluated_story.stats and evaluated_story.stats.get('evaluation_tokens_per_second'):
                        tokens_per_second_values.append(evaluated_story.stats['evaluation_tokens_per_second'])
                
                # Log progress every 10 evaluations or at milestones
                if story_id % 10 == 0 or story_id in [1, 5, len(stories)]:
                    avg_time = sum(evaluation_times) / len(evaluation_times) if evaluation_times else 0
                    success_rate = successful_evaluations / story_id * 100 if story_id > 0 else 0
                    avg_score = sum(total_scores) / len(total_scores) if total_scores else 0
                    logger.info(f"📊 Progress: {story_id}/{len(stories)} ({success_rate:.1f}% success, "
                               f"avg: {avg_time:.1f}s/eval, avg score: {avg_score:.2f})")
                
            except (StoryEvaluationError, ModelManagerError) as e:
                evaluation_duration = time.time() - evaluation_start_time
                logger.error(f"💥 Failed to evaluate story {story_id} after {evaluation_duration:.2f}s: {e}")
                failed_evaluations.append((story_id, str(e), evaluation_duration))
                
                # Create a placeholder evaluation for failed stories
                failed_evaluation = EvaluatedStory(
                    id=story_data.get('id', 0),
                    prompt=story_data.get('prompt', ''),
                    story=story_data.get('story', ''),
                    model=story_data.get('model', 'unknown'),
                    theme=story_data.get('theme'),
                    time_period=story_data.get('time_period'),
                    generation_params=story_data.get('generation_params'),
                    stats=story_data.get('stats'),
                    timestamp=story_data.get('timestamp'),
                    scores={criterion: 0.0 for criterion in config.criteria},
                    evaluator_model=evaluator_model,
                    evaluation_timestamp=datetime.now().isoformat()
                )
                if failed_evaluation.stats is None:
                    failed_evaluation.stats = {}
                failed_evaluation.stats.update({
                    'evaluation_error': str(e),
                    'error_type': type(e).__name__,
                    'evaluation_time': evaluation_duration,
                    'failed': True
                })
                
                evaluated_stories.append(failed_evaluation)
                
            except Exception as e:
                # Handle unexpected errors
                evaluation_duration = time.time() - evaluation_start_time
                logger.error(f"💥 Unexpected error evaluating story {story_id} after {evaluation_duration:.2f}s: {e}")
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(f"Full traceback:\n{traceback.format_exc()}")
                
                failed_evaluations.append((story_id, f"Unexpected error: {e}", evaluation_duration))
                
                # Create placeholder for unexpected errors
                failed_evaluation = EvaluatedStory(
                    id=story_data.get('id', 0),
                    prompt=story_data.get('prompt', ''),
                    story=story_data.get('story', ''),
                    model=story_data.get('model', 'unknown'),
                    theme=story_data.get('theme'),
                    time_period=story_data.get('time_period'),
                    generation_params=story_data.get('generation_params'),
                    stats=story_data.get('stats'),
                    timestamp=story_data.get('timestamp'),
                    scores={criterion: 0.0 for criterion in config.criteria},
                    evaluator_model=evaluator_model,
                    evaluation_timestamp=datetime.now().isoformat()
                )
                if failed_evaluation.stats is None:
                    failed_evaluation.stats = {}
                failed_evaluation.stats.update({
                    'evaluation_error': str(e),
                    'error_type': 'UnexpectedError',
                    'evaluation_time': evaluation_duration,
                    'failed': True
                })
                
                evaluated_stories.append(failed_evaluation)
        
        # Calculate batch statistics
        batch_duration = time.time() - batch_start_time
        success_rate = successful_evaluations / len(stories) * 100
        avg_evaluation_time = sum(evaluation_times) / len(evaluation_times) if evaluation_times else 0
        avg_total_score = sum(total_scores) / len(total_scores) if total_scores else 0
        avg_tokens_per_second = sum(tokens_per_second_values) / len(tokens_per_second_values) if tokens_per_second_values else 0
        
        # Generate comprehensive batch quality control report
        batch_quality_report = self._generate_batch_quality_report(
            evaluated_stories, batch_duration, successful_evaluations, 
            avg_evaluation_time, avg_tokens_per_second, avg_total_score,
            scores_by_criterion, failed_evaluations
        )
        
        # Log comprehensive batch summary
        logger.info(f"🎉 Batch evaluation completed in {batch_duration:.2f}s")
        logger.info(f"📊 Results: {successful_evaluations}/{len(stories)} successful ({success_rate:.1f}%)")
        logger.info(f"⚡ Performance: avg {avg_evaluation_time:.1f}s/eval, {avg_tokens_per_second:.1f} tok/s")
        logger.info(f"📈 Average total score: {avg_total_score:.2f}")
        
        # Log quality control summary if enabled
        if self.quality_controller:
            self._log_quality_control_summary(batch_quality_report)
        
        # Log score statistics by criterion
        for criterion, scores in scores_by_criterion.items():
            if scores:
                avg_score = sum(scores) / len(scores)
                min_score = min(scores)
                max_score = max(scores)
                logger.info(f"📊 {criterion.title()}: avg {avg_score:.2f} (range: {min_score:.1f}-{max_score:.1f})")
        
        if failed_evaluations:
            logger.warning(f"⚠️  {len(failed_evaluations)} failed evaluations:")
            for story_id, error, duration in failed_evaluations[:5]:  # Show first 5 failures
                logger.warning(f"  • Story {story_id}: {error} ({duration:.2f}s)")
            if len(failed_evaluations) > 5:
                logger.warning(f"  ... and {len(failed_evaluations) - 5} more failures")
        
        return evaluated_stories
    
    def get_evaluation_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the evaluation process.
        
        Returns:
            Dictionary with evaluation statistics
        """
        stats = {
            'total_evaluations': self._evaluation_count,
            'model_manager_stats': self.model_manager.get_cache_stats()
        }
        
        # Add quality control statistics if available
        if self.quality_controller:
            quality_metrics = self.quality_controller.metrics
            stats['quality_control'] = {
                'enabled': True,
                'quality_rate': quality_metrics.get_quality_rate(),
                'total_quality_evaluations': quality_metrics.total_evaluations,
                'complete_evaluations': quality_metrics.complete_evaluations,
                'incomplete_evaluations': quality_metrics.incomplete_evaluations,
                'unreliable_evaluations': quality_metrics.unreliable_evaluations,
                'unknown_evaluations': quality_metrics.unknown_evaluations,
                'retry_attempts': quality_metrics.retry_attempts,
                'successful_retries': quality_metrics.successful_retries,
                'retry_success_rate': quality_metrics.get_retry_success_rate(),
                'stop_reason_distribution': quality_metrics.stop_reason_distribution,
                'quality_trends': quality_metrics.get_quality_trends(),
                'systematic_issues': quality_metrics.detect_systematic_issues()
            }
        else:
            stats['quality_control'] = {'enabled': False}
        
        return stats
    
    def _generate_batch_quality_report(self, evaluated_stories: List[EvaluatedStory], 
                                     batch_duration: float, successful_evaluations: int,
                                     avg_evaluation_time: float, avg_tokens_per_second: float,
                                     avg_total_score: float, scores_by_criterion: Dict[str, List[float]],
                                     failed_evaluations: List[Tuple[int, str, float]]) -> Dict[str, Any]:
        """
        Generate comprehensive batch quality control report.
        
        Args:
            evaluated_stories: List of evaluated stories
            batch_duration: Total batch processing time
            successful_evaluations: Number of successful evaluations
            avg_evaluation_time: Average time per evaluation
            avg_tokens_per_second: Average tokens per second
            avg_total_score: Average total score
            scores_by_criterion: Scores grouped by criterion
            failed_evaluations: List of failed evaluations
            
        Returns:
            Dictionary with comprehensive batch quality report
        """
        total_stories = len(evaluated_stories)
        
        # Basic batch statistics
        batch_stats = {
            'total_stories': total_stories,
            'successful_evaluations': successful_evaluations,
            'failed_evaluations': len(failed_evaluations),
            'success_rate': successful_evaluations / total_stories * 100 if total_stories > 0 else 0,
            'batch_duration': batch_duration,
            'avg_evaluation_time': avg_evaluation_time,
            'avg_tokens_per_second': avg_tokens_per_second,
            'avg_total_score': avg_total_score
        }
        
        # Quality control analysis if enabled
        quality_analysis = {}
        if self.quality_controller:
            quality_metrics = self.quality_controller.metrics
            
            # Basic quality metrics
            quality_analysis['basic_metrics'] = {
                'total_evaluations': quality_metrics.total_evaluations,
                'complete_evaluations': quality_metrics.complete_evaluations,
                'incomplete_evaluations': quality_metrics.incomplete_evaluations,
                'unreliable_evaluations': quality_metrics.unreliable_evaluations,
                'unknown_evaluations': quality_metrics.unknown_evaluations,
                'quality_rate': quality_metrics.get_quality_rate(),
                'retry_attempts': quality_metrics.retry_attempts,
                'successful_retries': quality_metrics.successful_retries,
                'retry_success_rate': quality_metrics.get_retry_success_rate()
            }
            
            # Quality distribution analysis
            quality_analysis['distribution'] = quality_metrics.get_quality_distribution_analysis()
            
            # Quality trends and recommendations
            quality_analysis['trends'] = quality_metrics.get_quality_trends()
            
            # Systematic issues detection
            quality_analysis['systematic_issues'] = quality_metrics.detect_systematic_issues()
            
            # Quality-based filtering analysis
            quality_analysis['filtering'] = self._analyze_quality_based_filtering(evaluated_stories)
            
            # Model-specific quality analysis
            quality_analysis['model_analysis'] = self._analyze_model_quality_patterns(evaluated_stories)
        
        # Score analysis by criterion
        criterion_analysis = {}
        for criterion, scores in scores_by_criterion.items():
            if scores:
                criterion_analysis[criterion] = {
                    'avg_score': sum(scores) / len(scores),
                    'min_score': min(scores),
                    'max_score': max(scores),
                    'std_dev': self._calculate_std_dev(scores),
                    'score_distribution': self._analyze_score_distribution(scores)
                }
        
        # Failed evaluation analysis
        failure_analysis = {
            'total_failures': len(failed_evaluations),
            'failure_rate': len(failed_evaluations) / total_stories * 100 if total_stories > 0 else 0,
            'failure_patterns': self._analyze_failure_patterns(failed_evaluations),
            'avg_failure_time': sum(duration for _, _, duration in failed_evaluations) / len(failed_evaluations) if failed_evaluations else 0
        }
        
        return {
            'batch_stats': batch_stats,
            'quality_analysis': quality_analysis,
            'criterion_analysis': criterion_analysis,
            'failure_analysis': failure_analysis,
            'timestamp': datetime.now().isoformat(),
            'recommendations': self._generate_batch_recommendations(batch_stats, quality_analysis, failure_analysis)
        }
    
    def _log_quality_control_summary(self, batch_report: Dict[str, Any]) -> None:
        """
        Log detailed quality control summary from batch report.
        
        Args:
            batch_report: Comprehensive batch quality report
        """
        if not batch_report.get('quality_analysis'):
            return
        
        quality_analysis = batch_report['quality_analysis']
        basic_metrics = quality_analysis.get('basic_metrics', {})
        
        # Log basic quality metrics
        quality_rate = basic_metrics.get('quality_rate', 0) * 100
        total_evals = basic_metrics.get('total_evaluations', 0)
        complete_evals = basic_metrics.get('complete_evaluations', 0)
        incomplete_evals = basic_metrics.get('incomplete_evaluations', 0)
        unreliable_evals = basic_metrics.get('unreliable_evaluations', 0)
        
        logger.info(f"🔍 Quality Control Summary:")
        logger.info(f"  • Quality rate: {quality_rate:.1f}% ({complete_evals}/{total_evals} complete)")
        
        if total_evals > 0:
            logger.info(f"  • Incomplete: {incomplete_evals} ({incomplete_evals/total_evals*100:.1f}%)")
            logger.info(f"  • Unreliable: {unreliable_evals} ({unreliable_evals/total_evals*100:.1f}%)")
        
        # Log retry information
        retry_count = basic_metrics.get('retry_attempts', 0)
        if retry_count > 0:
            successful_retries = basic_metrics.get('successful_retries', 0)
            retry_success_rate = basic_metrics.get('retry_success_rate', 0) * 100
            logger.info(f"  • Retries: {retry_count} attempts, {successful_retries} successful ({retry_success_rate:.1f}%)")
        
        # Log distribution analysis
        distribution = quality_analysis.get('distribution', {})
        if distribution.get('stop_reason_percentages'):
            top_stop_reasons = sorted(distribution['stop_reason_percentages'].items(), 
                                    key=lambda x: x[1], reverse=True)[:3]
            logger.info(f"  • Top stop reasons: {', '.join([f'{reason}({percentage:.1f}%)' for reason, percentage in top_stop_reasons])}")
        
        # Log systematic issues
        systematic_issues = quality_analysis.get('systematic_issues', [])
        if systematic_issues:
            high_severity_issues = [issue for issue in systematic_issues if issue.get('severity') == 'high']
            if high_severity_issues:
                logger.warning(f"  • High severity issues detected: {len(high_severity_issues)}")
                for issue in high_severity_issues[:2]:  # Show first 2 high severity issues
                    logger.warning(f"    - {issue.get('description', 'Unknown issue')}")
        
        # Log recommendations
        trends = quality_analysis.get('trends', {})
        recommendations = trends.get('recommendations', [])
        if recommendations:
            logger.info(f"  • Recommendations: {'; '.join(recommendations[:2])}")
        
        # Log filtering analysis
        filtering = quality_analysis.get('filtering', {})
        if filtering:
            high_quality_count = filtering.get('high_quality_count', 0)
            total_count = filtering.get('total_count', 0)
            if total_count > 0:
                logger.info(f"  • High quality evaluations: {high_quality_count}/{total_count} ({high_quality_count/total_count*100:.1f}%)")
    
    def _analyze_quality_based_filtering(self, evaluated_stories: List[EvaluatedStory]) -> Dict[str, Any]:
        """
        Analyze quality-based filtering options for the batch.
        
        Args:
            evaluated_stories: List of evaluated stories
            
        Returns:
            Dictionary with filtering analysis
        """
        if not evaluated_stories:
            return {}
        
        # Count stories by quality categories
        quality_counts = {
            'complete': 0,
            'incomplete': 0,
            'unreliable': 0,
            'unknown': 0,
            'no_quality_data': 0
        }
        
        # Count stories by quality flags
        flag_counts = {}
        
        # Count stories by retry status
        retry_counts = {
            'no_retries': 0,
            'retried_once': 0,
            'retried_multiple': 0
        }
        
        # Analyze confidence score distribution
        confidence_scores = []
        
        for story in evaluated_stories:
            # Quality category analysis
            if story.quality_result:
                category = story.quality_result.category.value
                quality_counts[category] = quality_counts.get(category, 0) + 1
                confidence_scores.append(story.quality_result.confidence_score)
                
                # Quality flags analysis
                for flag in story.quality_flags:
                    flag_counts[flag] = flag_counts.get(flag, 0) + 1
            else:
                quality_counts['no_quality_data'] += 1
            
            # Retry analysis
            if story.retry_count == 0:
                retry_counts['no_retries'] += 1
            elif story.retry_count == 1:
                retry_counts['retried_once'] += 1
            else:
                retry_counts['retried_multiple'] += 1
        
        total_stories = len(evaluated_stories)
        
        # Calculate filtering recommendations
        high_quality_threshold = 0.8
        high_quality_count = sum(1 for score in confidence_scores if score >= high_quality_threshold)
        
        medium_quality_threshold = 0.6
        medium_quality_count = sum(1 for score in confidence_scores if score >= medium_quality_threshold)
        
        return {
            'total_count': total_stories,
            'quality_category_counts': quality_counts,
            'quality_flag_counts': flag_counts,
            'retry_counts': retry_counts,
            'confidence_score_stats': {
                'avg_confidence': sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0,
                'min_confidence': min(confidence_scores) if confidence_scores else 0,
                'max_confidence': max(confidence_scores) if confidence_scores else 0,
                'high_quality_count': high_quality_count,
                'medium_quality_count': medium_quality_count,
                'high_quality_percentage': high_quality_count / total_stories * 100 if total_stories > 0 else 0,
                'medium_quality_percentage': medium_quality_count / total_stories * 100 if total_stories > 0 else 0
            },
            'filtering_recommendations': {
                'recommended_high_quality_threshold': high_quality_threshold,
                'recommended_medium_quality_threshold': medium_quality_threshold,
                'stories_above_high_threshold': high_quality_count,
                'stories_above_medium_threshold': medium_quality_count
            }
        }
    
    def _analyze_model_quality_patterns(self, evaluated_stories: List[EvaluatedStory]) -> Dict[str, Any]:
        """
        Analyze quality patterns by model used for evaluation.
        
        Args:
            evaluated_stories: List of evaluated stories
            
        Returns:
            Dictionary with model-specific quality analysis
        """
        model_stats = {}
        
        for story in evaluated_stories:
            model = story.evaluator_model or 'unknown'
            
            if model not in model_stats:
                model_stats[model] = {
                    'total_evaluations': 0,
                    'quality_categories': {'complete': 0, 'incomplete': 0, 'unreliable': 0, 'unknown': 0},
                    'confidence_scores': [],
                    'retry_counts': [],
                    'avg_scores': [],
                    'evaluation_times': []
                }
            
            stats = model_stats[model]
            stats['total_evaluations'] += 1
            
            # Quality analysis
            if story.quality_result:
                category = story.quality_result.category.value
                stats['quality_categories'][category] += 1
                stats['confidence_scores'].append(story.quality_result.confidence_score)
            
            # Retry analysis
            stats['retry_counts'].append(story.retry_count)
            
            # Score analysis
            if story.scores and 'total_score' in story.scores:
                stats['avg_scores'].append(story.scores['total_score'])
            
            # Performance analysis
            if story.stats and 'evaluation_time' in story.stats:
                stats['evaluation_times'].append(story.stats['evaluation_time'])
        
        # Calculate summary statistics for each model
        model_summaries = {}
        for model, stats in model_stats.items():
            total = stats['total_evaluations']
            if total == 0:
                continue
            
            quality_rate = stats['quality_categories']['complete'] / total
            avg_confidence = sum(stats['confidence_scores']) / len(stats['confidence_scores']) if stats['confidence_scores'] else 0
            avg_retry_count = sum(stats['retry_counts']) / len(stats['retry_counts']) if stats['retry_counts'] else 0
            avg_score = sum(stats['avg_scores']) / len(stats['avg_scores']) if stats['avg_scores'] else 0
            avg_eval_time = sum(stats['evaluation_times']) / len(stats['evaluation_times']) if stats['evaluation_times'] else 0
            
            model_summaries[model] = {
                'total_evaluations': total,
                'quality_rate': quality_rate,
                'avg_confidence': avg_confidence,
                'avg_retry_count': avg_retry_count,
                'avg_score': avg_score,
                'avg_evaluation_time': avg_eval_time,
                'quality_distribution': {
                    category: count / total * 100 for category, count in stats['quality_categories'].items()
                }
            }
        
        # Identify best and worst performing models
        if model_summaries:
            sorted_models = sorted(model_summaries.items(), key=lambda x: x[1]['quality_rate'], reverse=True)
            best_model = sorted_models[0] if sorted_models else None
            worst_model = sorted_models[-1] if sorted_models else None
        else:
            best_model = worst_model = None
        
        return {
            'model_summaries': model_summaries,
            'best_performing_model': best_model,
            'worst_performing_model': worst_model,
            'total_models': len(model_summaries)
        }
    
    def _calculate_std_dev(self, values: List[float]) -> float:
        """Calculate standard deviation of a list of values."""
        if len(values) < 2:
            return 0.0
        
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
        return variance ** 0.5
    
    def _analyze_score_distribution(self, scores: List[float]) -> Dict[str, int]:
        """Analyze the distribution of scores into ranges."""
        distribution = {
            '1.0-1.5': 0,
            '1.5-2.0': 0,
            '2.0-2.5': 0,
            '2.5-3.0': 0,
            '3.0-3.5': 0,
            '3.5-4.0': 0,
            '4.0-4.5': 0,
            '4.5-5.0': 0
        }
        
        for score in scores:
            if score < 1.5:
                distribution['1.0-1.5'] += 1
            elif score < 2.0:
                distribution['1.5-2.0'] += 1
            elif score < 2.5:
                distribution['2.0-2.5'] += 1
            elif score < 3.0:
                distribution['2.5-3.0'] += 1
            elif score < 3.5:
                distribution['3.0-3.5'] += 1
            elif score < 4.0:
                distribution['3.5-4.0'] += 1
            elif score < 4.5:
                distribution['4.0-4.5'] += 1
            else:
                distribution['4.5-5.0'] += 1
        
        return distribution
    
    def _analyze_failure_patterns(self, failed_evaluations: List[Tuple[int, str, float]]) -> Dict[str, Any]:
        """Analyze patterns in failed evaluations."""
        if not failed_evaluations:
            return {}
        
        # Group failures by error type
        error_types = {}
        error_durations = []
        
        for story_id, error, duration in failed_evaluations:
            error_durations.append(duration)
            
            # Extract error type from error message
            if 'timeout' in error.lower():
                error_type = 'timeout'
            elif 'connection' in error.lower():
                error_type = 'connection'
            elif 'parsing' in error.lower():
                error_type = 'parsing'
            elif 'model' in error.lower():
                error_type = 'model_error'
            else:
                error_type = 'other'
            
            error_types[error_type] = error_types.get(error_type, 0) + 1
        
        return {
            'error_type_distribution': error_types,
            'avg_failure_duration': sum(error_durations) / len(error_durations),
            'max_failure_duration': max(error_durations),
            'min_failure_duration': min(error_durations),
            'most_common_error_type': max(error_types.items(), key=lambda x: x[1])[0] if error_types else None
        }
    
    def _generate_batch_recommendations(self, batch_stats: Dict[str, Any], 
                                      quality_analysis: Dict[str, Any],
                                      failure_analysis: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on batch analysis."""
        recommendations = []
        
        # Success rate recommendations
        success_rate = batch_stats.get('success_rate', 0)
        if success_rate < 80:
            recommendations.append(f"Low success rate ({success_rate:.1f}%) - investigate model stability and configuration")
        
        # Quality rate recommendations
        if quality_analysis and quality_analysis.get('basic_metrics'):
            quality_rate = quality_analysis['basic_metrics'].get('quality_rate', 0) * 100
            if quality_rate < 70:
                recommendations.append(f"Low quality rate ({quality_rate:.1f}%) - consider adjusting evaluation parameters")
        
        # Performance recommendations
        avg_eval_time = batch_stats.get('avg_evaluation_time', 0)
        if avg_eval_time > 30:  # More than 30 seconds per evaluation
            recommendations.append(f"Slow evaluation performance ({avg_eval_time:.1f}s/eval) - consider optimizing prompts or model selection")
        
        # Failure pattern recommendations
        failure_rate = failure_analysis.get('failure_rate', 0)
        if failure_rate > 10:
            most_common_error = failure_analysis.get('failure_patterns', {}).get('most_common_error_type')
            if most_common_error:
                recommendations.append(f"High failure rate ({failure_rate:.1f}%) due to {most_common_error} - address underlying issues")
        
        # Retry recommendations
        if quality_analysis and quality_analysis.get('basic_metrics'):
            retry_success_rate = quality_analysis['basic_metrics'].get('retry_success_rate', 0) * 100
            retry_attempts = quality_analysis['basic_metrics'].get('retry_attempts', 0)
            if retry_attempts > 0 and retry_success_rate < 50:
                recommendations.append(f"Low retry success rate ({retry_success_rate:.1f}%) - review retry strategies")
        
        return recommendations
    
    def filter_evaluations_by_quality(self, evaluated_stories: List[EvaluatedStory], 
                                    quality_filter: str = 'complete',
                                    min_confidence: float = 0.0,
                                    exclude_retried: bool = False) -> List[EvaluatedStory]:
        """
        Filter evaluated stories based on quality criteria.
        
        Args:
            evaluated_stories: List of evaluated stories to filter
            quality_filter: Quality category to filter by ('complete', 'incomplete', 'unreliable', 'all')
            min_confidence: Minimum confidence score (0.0 to 1.0)
            exclude_retried: Whether to exclude stories that were retried
            
        Returns:
            Filtered list of evaluated stories
        """
        filtered_stories = []
        
        for story in evaluated_stories:
            # Apply quality category filter
            if quality_filter != 'all':
                if not story.quality_result:
                    continue
                if story.quality_result.category.value != quality_filter:
                    continue
            
            # Apply confidence filter
            if story.quality_result and story.quality_result.confidence_score < min_confidence:
                continue
            
            # Apply retry filter
            if exclude_retried and story.retry_count > 0:
                continue
            
            filtered_stories.append(story)
        
        return filtered_stories
    
    def get_quality_summary_for_export(self, evaluated_stories: List[EvaluatedStory]) -> Dict[str, Any]:
        """
        Generate quality summary suitable for export/reporting.
        
        Args:
            evaluated_stories: List of evaluated stories
            
        Returns:
            Dictionary with quality summary for export
        """
        if not evaluated_stories:
            return {}
        
        # Basic counts
        total_stories = len(evaluated_stories)
        stories_with_quality_data = sum(1 for story in evaluated_stories if story.quality_result)
        
        # Quality category distribution
        quality_distribution = {'complete': 0, 'incomplete': 0, 'unreliable': 0, 'unknown': 0}
        confidence_scores = []
        retry_counts = []
        
        for story in evaluated_stories:
            if story.quality_result:
                category = story.quality_result.category.value
                quality_distribution[category] += 1
                confidence_scores.append(story.quality_result.confidence_score)
            
            retry_counts.append(story.retry_count)
        
        # Calculate statistics
        avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0
        total_retries = sum(retry_counts)
        stories_retried = sum(1 for count in retry_counts if count > 0)
        
        return {
            'total_stories': total_stories,
            'stories_with_quality_data': stories_with_quality_data,
            'quality_coverage': stories_with_quality_data / total_stories * 100 if total_stories > 0 else 0,
            'quality_distribution': quality_distribution,
            'quality_percentages': {
                category: count / stories_with_quality_data * 100 if stories_with_quality_data > 0 else 0
                for category, count in quality_distribution.items()
            },
            'confidence_stats': {
                'avg_confidence': avg_confidence,
                'min_confidence': min(confidence_scores) if confidence_scores else 0,
                'max_confidence': max(confidence_scores) if confidence_scores else 0
            },
            'retry_stats': {
                'total_retries': total_retries,
                'stories_retried': stories_retried,
                'retry_rate': stories_retried / total_stories * 100 if total_stories > 0 else 0,
                'avg_retries_per_story': total_retries / total_stories if total_stories > 0 else 0
            }
        }
