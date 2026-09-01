#!/usr/bin/env python3
"""
FictionEval - Main Benchmarking Controller

This module provides the main orchestrator class for benchmarking LLM creative writing
capabilities, coordinating story generation, evaluation, and analysis with comprehensive 
error handling, progress tracking, and logging.
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime

import tqdm

from config.pipeline_config import (
    PipelineConfig,
    GenerationConfig,
    EvaluationConfig,
    DEFAULT_GENERATION_MAX_TOKENS,
    load_default_config,
    merge_configs,
)
from pipeline.model_manager import ModelManager, ModelManagerError
from pipeline.story_generator import (
    StoryGenerator,
    StoryPrompt,
    GeneratedStory,
    StoryGenerationError,
    StoryValidationError,
)
from pipeline.story_evaluator import StoryEvaluator, EvaluatedStory, StoryEvaluationError
from pipeline.quality_control import QualityControlConfig
from pipeline.output_manager import OutputManager
from pipeline.story_validation import generation_succeeded


@dataclass
class PipelineResults:
    """Results from a complete pipeline run with comprehensive statistics."""
    total_stories: int
    successful_generations: int
    successful_evaluations: int
    output_files: Dict[str, str]
    execution_time: float
    error_summary: List[str]
    statistics: Dict[str, Any]
    performance_metrics: Dict[str, Any]
    phase_timings: Dict[str, float]
    error_details: List[Dict[str, Any]]


class PipelineError(Exception):
    """Base exception for pipeline errors."""
    pass


class PipelineValidationError(PipelineError):
    """Raised when pipeline input validation fails."""
    pass


class StoryPipeline:
    """
    Main orchestrator class for FictionEval benchmarking system.
    
    This is the central controller that coordinates all benchmarking phases including
    input validation, model management, story generation, evaluation, and results
    analysis. It provides comprehensive error handling, progress tracking, and
    performance monitoring throughout the entire benchmarking workflow.
    
    Key Features:
    - Complete benchmarking orchestration from prompts to final analysis
    - Comprehensive input validation and error checking
    - Automatic model loading, switching, and cleanup
    - Progress tracking with detailed logging and metrics
    - Graceful error recovery and partial result handling
    - Performance monitoring and timing statistics
    - Configurable retry logic and error handling
    - Multi-format benchmark results with comprehensive analysis
    
    The benchmarking system operates in sequential phases:
    1. Input validation and model availability checking
    2. Prompt loading and preprocessing
    3. Story generation with the specified generator model
    4. Model switching and story evaluation with the evaluator model
    5. Benchmark results export in multiple formats with comprehensive statistics
    6. Resource cleanup and final reporting
    
    Each phase includes comprehensive error handling and the pipeline can recover
    from partial failures, ensuring maximum throughput even when individual
    operations fail.
    
    Example:
        >>> config = PipelineConfig(
        ...     generator_model="llama-3.2-3b",
        ...     evaluator_model="qwen2.5-7b",
        ...     prompts_file="prompts.jsonl"
        ... )
        >>> pipeline = StoryPipeline(config)
        >>> results = pipeline.run_pipeline()
        >>> print(f"Generated {results.successful_generations} stories")
    """
    
    def __init__(self, config: PipelineConfig):
        """
        Initialize the pipeline with configuration.
        
        Args:
            config: Pipeline configuration object
        """
        self.config = config
        self.logger = self._setup_logging()
        
        # Initialize pipeline components with backend-aware configuration
        self.model_manager = ModelManager.from_config(config)
        self.story_generator = StoryGenerator(self.model_manager)
        quality_control_config = None
        raw_quality_config = config.evaluation.quality_control_config
        if isinstance(raw_quality_config, QualityControlConfig):
            quality_control_config = raw_quality_config
        elif isinstance(raw_quality_config, dict):
            quality_control_config = QualityControlConfig.from_dict(raw_quality_config)
        self.story_evaluator = StoryEvaluator(
            self.model_manager,
            quality_control_config=quality_control_config,
        )
        self.output_manager = OutputManager(config.output_dir)
        
        # Pipeline state
        self.start_time: Optional[float] = None
        self.errors: List[str] = []
        
        retry_config = self.model_manager.retry_config
        self.logger.info(
            "🚀 StoryPipeline initialized with config: generator=%s (%s), evaluator=%s (%s)",
            config.generator_model,
            self.model_manager.generator_backend_type,
            config.evaluator_model,
            self.model_manager.evaluator_backend_type,
        )
        self.logger.debug(
            "Pipeline settings: auto_load=%s, cleanup=%s, retries=%s",
            config.auto_load_models,
            config.cleanup_models,
            retry_config.max_attempts,
        )
        
    def _setup_logging(self) -> logging.Logger:
        """
        Configure comprehensive logging based on pipeline configuration.
        
        Returns:
            Configured logger instance
        """
        # Determine log level from config
        log_level_map = {
            'DEBUG': logging.DEBUG,
            'INFO': logging.INFO,
            'WARNING': logging.WARNING,
            'ERROR': logging.ERROR
        }
        
        config_log_level = getattr(self.config, 'log_level', 'INFO')
        console_level = log_level_map.get(config_log_level.upper(), logging.INFO)
        
        # Override with verbose flag if set
        if self.config.verbose:
            console_level = logging.DEBUG
        
        # Create main logger
        logger = logging.getLogger('story_pipeline')
        logger.setLevel(logging.DEBUG)  # Always capture all levels for file logging
        
        # Remove existing handlers to avoid duplicates
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
        
        # Create console handler with appropriate level
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(console_level)
        
        # Create formatters
        if console_level == logging.DEBUG:
            console_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
            )
        else:
            console_formatter = logging.Formatter('%(levelname)s: %(message)s')
        
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)
        
        # Create file handler for detailed logs
        log_dir = Path(self.config.output_dir) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = log_dir / f"pipeline_{timestamp}.log"
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
        
        # Also configure loggers for pipeline components
        component_loggers = [
            'pipeline.model_manager',
            'pipeline.story_generator', 
            'pipeline.story_evaluator',
            'pipeline.output_manager'
        ]
        
        for component_name in component_loggers:
            component_logger = logging.getLogger(component_name)
            component_logger.setLevel(logging.DEBUG)
            component_logger.handlers.clear()
            component_logger.propagate = False
            for handler in logger.handlers:
                component_logger.addHandler(handler)
        
        logger.info(f"🔧 Logging initialized - Console: {logging.getLevelName(console_level)}, File: {log_file}")
        logger.debug(f"Configuration: verbose={self.config.verbose}, log_level={config_log_level}")
        
        return logger
    
    def validate_inputs(self) -> bool:
        """
        Validate pipeline inputs and configuration.
        
        Returns:
            True if validation passes
            
        Raises:
            PipelineValidationError: If validation fails
        """
        self.logger.info("Validating pipeline inputs...")
        
        errors = []
        
        # Validate prompts file
        if not self.config.prompts_file:
            errors.append("No prompts file specified")
        elif not Path(self.config.prompts_file).exists():
            errors.append(f"Prompts file not found: {self.config.prompts_file}")
        
        # Validate model specifications
        if not self.config.generator_model:
            errors.append("No generator model specified")
        
        if not self.config.evaluator_model:
            errors.append("No evaluator model specified")
        
        # Validate output directory
        try:
            Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)
        except Exception as e:
            errors.append(f"Cannot create output directory {self.config.output_dir}: {e}")
        
        # Validate backends (LM Studio availability, cloud credentials)
        backend_errors = self.model_manager.validate_backends(
            self.config.generator_model,
            self.config.evaluator_model,
        )
        for error in backend_errors:
            errors.append(error)
        
        # Validate generation and evaluation criteria
        if not self.config.evaluation.criteria:
            errors.append("No evaluation criteria specified")
        
        if errors:
            error_msg = "Pipeline validation failed:\n" + "\n".join(f"  • {error}" for error in errors)
            self.logger.error(error_msg)
            raise PipelineValidationError(error_msg)
        
        self.logger.info("✅ Pipeline validation completed successfully")
        return True
    
    def _load_prompts(self) -> List[StoryPrompt]:
        """
        Load story prompts from the configured file.
        
        Returns:
            List of StoryPrompt objects
            
        Raises:
            PipelineError: If prompt loading fails
        """
        self.logger.info(f"Loading prompts from {self.config.prompts_file}")
        
        try:
            prompts = self.story_generator.load_prompts_from_file(self.config.prompts_file)
            self.logger.info(f"✅ Loaded {len(prompts)} prompts")
            return prompts
            
        except Exception as e:
            error_msg = f"Failed to load prompts: {e}"
            self.logger.error(error_msg)
            self.errors.append(error_msg)
            raise PipelineError(error_msg)
    
    def _run_generation_phase(self, prompts: List[StoryPrompt]) -> List[GeneratedStory]:
        """
        Execute the story generation phase.
        
        Args:
            prompts: List of story prompts to generate from
            
        Returns:
            List of GeneratedStory objects
            
        Raises:
            PipelineError: If generation phase fails
        """
        self.logger.info(f"🎯 Starting generation phase with {len(prompts)} prompts")
        self.logger.info(f"Generator model: {self.config.generator_model}")
        
        try:
            # Load generator model if needed
            if self.config.auto_load_models:
                self.logger.info("Loading generator model...")
                self.model_manager.load_model_if_needed(
                    self.config.generator_model,
                    backend="generator",
                )
            
            # Generate stories with optional progress tracking
            if getattr(self.config, 'enable_progress_bars', True):
                progress_bar = tqdm.tqdm(total=len(prompts), desc="Generating stories", unit="story")
            else:
                progress_bar = None
            
            try:
                generated_stories = []
                successful_generations = 0
                failed_generations = 0
                
                for i, prompt in enumerate(prompts):
                    try:
                        story = self.story_generator.generate_single_story(
                            prompt=prompt,
                            config=self.config.generation,
                            model_key=self.config.generator_model,
                            story_id=i + 1
                        )
                        generated_stories.append(story)
                        successful_generations += 1
                        
                    except (StoryGenerationError, ModelManagerError) as e:
                        self.logger.error(f"Failed to generate story {i + 1}: {e}")
                        self.errors.append(f"Generation {i + 1}: {e}")

                        failure_stats = {'error': str(e), 'error_type': type(e).__name__}
                        if isinstance(e, StoryValidationError):
                            failure_stats.update({
                                'validation_meta': e.validation_meta,
                                'story_validation': e.validation_meta,
                                'raw_response_length': len(e.raw_response or ''),
                                'clean_story_length': len(e.cleaned_story or ''),
                                'stop_reason': e.stop_reason,
                                'failed': True,
                            })
                            if e.cleaned_story:
                                failure_stats['clean_story_preview'] = e.cleaned_story[:500]
                            if e.raw_response:
                                failure_stats['raw_response_preview'] = e.raw_response[:500]
                        
                        # Create placeholder for failed generation
                        failed_story = GeneratedStory(
                            id=i + 1,
                            prompt=prompt.prompt,
                            story="[GENERATION FAILED]",
                            model=self.config.generator_model,
                            theme=prompt.theme,
                            time_period=prompt.time_period,
                            stats=failure_stats,
                            timestamp=datetime.now().isoformat()
                        )
                        generated_stories.append(failed_story)
                        failed_generations += 1

                    if progress_bar:
                        progress_bar.set_postfix({"Success": successful_generations, "Failed": failed_generations})
                        progress_bar.update(1)
            finally:
                if progress_bar:
                    progress_bar.close()
            
            successful_generations = len([s for s in generated_stories if generation_succeeded(s.to_dict())])
            self.logger.info(f"✅ Generation phase completed: {successful_generations}/{len(prompts)} successful")
            
            return generated_stories
            
        except Exception as e:
            error_msg = f"Generation phase failed: {e}"
            self.logger.error(error_msg)
            self.errors.append(error_msg)
            raise PipelineError(error_msg)
    
    def _run_evaluation_phase(self, stories: List[GeneratedStory]) -> List[EvaluatedStory]:
        """
        Execute the story evaluation phase.
        
        Args:
            stories: List of generated stories to evaluate
            
        Returns:
            List of EvaluatedStory objects
            
        Raises:
            PipelineError: If evaluation phase fails
        """
        self.logger.info(f"📊 Starting evaluation phase with {len(stories)} stories")
        self.logger.info(f"Evaluator model: {self.config.evaluator_model}")
        
        try:
            # Switch to evaluator model if needed
            if self.config.auto_load_models:
                self.logger.info("Switching to evaluator model...")
                self.model_manager.switch_model(
                    from_model=self.config.generator_model,
                    to_model=self.config.evaluator_model,
                    from_backend="generator",
                    to_backend="evaluator",
                )
            
            # Convert GeneratedStory objects to dictionaries for evaluator
            story_dicts = [story.to_dict() for story in stories]
            
            # Evaluate stories with optional progress tracking
            if getattr(self.config, 'enable_progress_bars', True):
                progress_bar = tqdm.tqdm(total=len(stories), desc="Evaluating stories", unit="story")
            else:
                progress_bar = None
            
            try:
                evaluated_stories = []
                
                for i, story_data in enumerate(story_dicts):
                    try:
                        evaluated_story = self.story_evaluator.evaluate_single_story(
                            story_data=story_data,
                            config=self.config.evaluation,
                            evaluator_model=self.config.evaluator_model
                        )
                        evaluated_stories.append(evaluated_story)
                        
                        # Update progress with score info
                        if progress_bar:
                            scores = evaluated_story.scores or {}
                            total_score = scores.get('total_score', 0)
                            progress_bar.set_postfix({"Last Score": f"{total_score:.1f}"})
                            progress_bar.update(1)
                        
                    except (StoryEvaluationError, ModelManagerError) as e:
                        self.logger.error(f"Failed to evaluate story {i + 1}: {e}")
                        self.errors.append(f"Evaluation {i + 1}: {e}")
                        
                        # Create placeholder for failed evaluation
                        failed_evaluation = EvaluatedStory(
                            **story_data,
                            scores={criterion: 0.0 for criterion in self.config.evaluation.criteria},
                            evaluator_model=self.config.evaluator_model,
                            evaluation_timestamp=datetime.now().isoformat()
                        )
                        if failed_evaluation.stats is None:
                            failed_evaluation.stats = {}
                        failed_evaluation.stats['evaluation_error'] = str(e)
                        
                        evaluated_stories.append(failed_evaluation)
                        
                        if progress_bar:
                            progress_bar.update(1)
            finally:
                if progress_bar:
                    progress_bar.close()
            
            successful_evaluations = len([s for s in evaluated_stories if s.scores and 'evaluation_error' not in (s.stats or {})])
            self.logger.info(f"✅ Evaluation phase completed: {successful_evaluations}/{len(stories)} successful")
            
            return evaluated_stories
            
        except Exception as e:
            error_msg = f"Evaluation phase failed: {e}"
            self.logger.error(error_msg)
            self.errors.append(error_msg)
            raise PipelineError(error_msg)
    
    def _run_output_phase(
        self,
        stories: List[EvaluatedStory],
        extra_stats: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """
        Execute the output generation phase.
        
        Args:
            stories: List of evaluated stories to output
            
        Returns:
            Dictionary mapping format names to output file paths
            
        Raises:
            PipelineError: If output phase fails
        """
        self.logger.info(f"💾 Starting output phase with {len(stories)} stories")
        
        try:
            # Generate base filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_filename = f"pipeline_results_{timestamp}"
            
            # Convert stories to dictionaries for output
            story_dicts = [story.to_dict() for story in stories]
            
            # Export in all formats
            output_files = self.output_manager.export_all_formats(
                story_dicts,
                base_filename,
                extra_stats=extra_stats,
            )
            
            self.logger.info(f"✅ Output phase completed. Files generated:")
            for format_name, file_path in output_files.items():
                self.logger.info(f"  • {format_name.upper()}: {file_path}")
            
            return output_files
            
        except Exception as e:
            error_msg = f"Output phase failed: {e}"
            self.logger.error(error_msg)
            self.errors.append(error_msg)
            raise PipelineError(error_msg)
    
    def _calculate_performance_metrics(self, generated_stories: List[GeneratedStory], 
                                     evaluated_stories: List[EvaluatedStory],
                                     total_time: float, phase_timings: Dict[str, float]) -> Dict[str, Any]:
        """
        Calculate comprehensive performance metrics for the pipeline run.
        
        Args:
            generated_stories: List of generated stories
            evaluated_stories: List of evaluated stories  
            total_time: Total execution time
            phase_timings: Timing for each phase
            
        Returns:
            Dictionary with performance metrics
        """
        metrics = {
            'total_execution_time': total_time,
            'stories_per_second': len(generated_stories) / total_time if total_time > 0 else 0,
            'phase_breakdown': phase_timings,
            'generation_metrics': {},
            'evaluation_metrics': {},
            'error_rates': {}
        }
        
        # Generation metrics
        generation_times = []
        generation_tokens_per_second = []
        total_chars_generated = 0
        
        for story in generated_stories:
            if story.stats:
                if story.stats.get('generation_time'):
                    generation_times.append(story.stats['generation_time'])
                if story.stats.get('tokens_per_second'):
                    generation_tokens_per_second.append(story.stats['tokens_per_second'])
            
            if generation_succeeded(story.to_dict()):
                total_chars_generated += len(story.story)
        
        if generation_times:
            metrics['generation_metrics'] = {
                'avg_time_per_story': sum(generation_times) / len(generation_times),
                'min_time': min(generation_times),
                'max_time': max(generation_times),
                'total_generation_time': sum(generation_times),
                'avg_tokens_per_second': sum(generation_tokens_per_second) / len(generation_tokens_per_second) if generation_tokens_per_second else 0,
                'total_chars_generated': total_chars_generated,
                'chars_per_second': total_chars_generated / sum(generation_times) if generation_times else 0
            }
        
        # Evaluation metrics
        evaluation_times = []
        evaluation_tokens_per_second = []
        
        for story in evaluated_stories:
            if story.stats:
                if story.stats.get('evaluation_time'):
                    evaluation_times.append(story.stats['evaluation_time'])
                if story.stats.get('evaluation_tokens_per_second'):
                    evaluation_tokens_per_second.append(story.stats['evaluation_tokens_per_second'])
        
        if evaluation_times:
            metrics['evaluation_metrics'] = {
                'avg_time_per_evaluation': sum(evaluation_times) / len(evaluation_times),
                'min_time': min(evaluation_times),
                'max_time': max(evaluation_times),
                'total_evaluation_time': sum(evaluation_times),
                'avg_tokens_per_second': sum(evaluation_tokens_per_second) / len(evaluation_tokens_per_second) if evaluation_tokens_per_second else 0
            }
        
        # Error rates
        total_stories = len(generated_stories)
        failed_generations = len([s for s in generated_stories if not generation_succeeded(s.to_dict())])
        failed_evaluations = len([s for s in evaluated_stories if s.stats and s.stats.get('evaluation_error')])
        
        metrics['error_rates'] = {
            'generation_failure_rate': failed_generations / total_stories * 100 if total_stories > 0 else 0,
            'evaluation_failure_rate': failed_evaluations / total_stories * 100 if total_stories > 0 else 0,
            'overall_success_rate': (total_stories - failed_generations - failed_evaluations) / total_stories * 100 if total_stories > 0 else 0
        }
        
        return metrics

    def cleanup_resources(self) -> None:
        """Clean up pipeline resources including model unloading."""
        self.logger.info("🧹 Cleaning up pipeline resources...")
        
        try:
            if self.config.cleanup_models:
                models_to_cleanup = [self.config.generator_model, self.config.evaluator_model]
                cleanup_results = self.model_manager.cleanup_models(models_to_cleanup)
                
                for model, success in cleanup_results.items():
                    if success:
                        self.logger.info(f"✅ Unloaded model: {model}")
                    else:
                        self.logger.warning(f"⚠️  Failed to unload model: {model}")
            else:
                self.logger.info("Model cleanup disabled, keeping models loaded")
                
        except Exception as e:
            self.logger.warning(f"Resource cleanup encountered errors: {e}")
    
    def run_pipeline(self) -> PipelineResults:
        """
        Execute the complete pipeline workflow.
        
        Returns:
            PipelineResults object with execution summary
            
        Raises:
            PipelineError: If pipeline execution fails
        """
        self.start_time = time.time()
        self.logger.info("🚀 Starting FictionEval Evaluation")
        self.logger.info(f"Configuration: Generator={self.config.generator_model}, Evaluator={self.config.evaluator_model}")
        
        # Track phase timings
        phase_timings = {}
        error_details = []
        
        try:
            # Phase 1: Validation
            phase_start = time.time()
            self.validate_inputs()
            phase_timings['validation'] = time.time() - phase_start
            
            # Phase 2: Load prompts
            phase_start = time.time()
            prompts = self._load_prompts()
            phase_timings['prompt_loading'] = time.time() - phase_start
            
            # Phase 3: Generation
            phase_start = time.time()
            generated_stories = self._run_generation_phase(prompts)
            phase_timings['generation'] = time.time() - phase_start
            
            # Phase 4: Evaluation
            phase_start = time.time()
            evaluated_stories = self._run_evaluation_phase(generated_stories)
            phase_timings['evaluation'] = time.time() - phase_start
            
            # Phase 5: Output
            phase_start = time.time()
            usage_summary = self.model_manager.get_usage_summary()
            extra_stats = {"cloud_usage": usage_summary} if usage_summary else None
            output_files = self._run_output_phase(evaluated_stories, extra_stats=extra_stats)
            phase_timings['output'] = time.time() - phase_start
            
            # Calculate comprehensive results
            execution_time = time.time() - self.start_time
            successful_generations = len([s for s in generated_stories if generation_succeeded(s.to_dict())])
            successful_evaluations = len([s for s in evaluated_stories if s.scores and 'evaluation_error' not in (s.stats or {})])
            
            # Generate final statistics
            story_dicts = [story.to_dict() for story in evaluated_stories]
            statistics = self.output_manager.generate_summary_statistics(
                story_dicts,
                extra_stats=extra_stats,
            )
            
            # Calculate performance metrics
            performance_metrics = self._calculate_performance_metrics(
                generated_stories, evaluated_stories, execution_time, phase_timings
            )
            
            # Collect detailed error information
            for error in self.errors:
                error_details.append({
                    'message': error,
                    'timestamp': datetime.now().isoformat(),
                    'phase': 'unknown'  # Could be enhanced to track which phase
                })
            
            results = PipelineResults(
                total_stories=len(prompts),
                successful_generations=successful_generations,
                successful_evaluations=successful_evaluations,
                output_files=output_files,
                execution_time=execution_time,
                error_summary=self.errors.copy(),
                statistics=statistics,
                performance_metrics=performance_metrics,
                phase_timings=phase_timings,
                error_details=error_details
            )
            
            # Log final summary
            self.logger.info("🎉 FictionEval evaluation completed successfully!")
            self.logger.info(f"📊 Results: {successful_generations}/{len(prompts)} generated, {successful_evaluations}/{len(prompts)} evaluated")
            self.logger.info(f"⏱️  Total execution time: {execution_time:.1f}s")
            
            if self.errors:
                self.logger.warning(f"⚠️  {len(self.errors)} errors occurred during execution")
            
            return results
            
        except Exception as e:
            execution_time = time.time() - self.start_time if self.start_time else 0
            self.logger.error(f"💥 Pipeline execution failed after {execution_time:.1f}s: {e}")
            raise
            
        finally:
            # Always attempt cleanup
            self.cleanup_resources()


def apply_batch_insights(config: PipelineConfig, insights: Dict[str, Any]) -> PipelineConfig:
    """
    Phase 3: Apply batch insights to dynamically adjust pipeline configuration.
    
    Args:
        config: Current pipeline configuration
        insights: Performance insights from batch processing
        
    Returns:
        Updated configuration with optimized parameters
    """
    if not insights:
        return config
    
    # Create a mutable copy of the config
    config_dict = config.to_dict()
    adjustments = []
    
    # Adjust based on average execution time
    avg_time = insights.get('average_execution_time', 0)
    if avg_time > 300:  # If models are taking > 5 minutes
        if config_dict['generation']['max_tokens'] > 1000:
            old_tokens = config_dict['generation']['max_tokens']
            config_dict['generation']['max_tokens'] = max(1000, int(old_tokens * 0.8))
            adjustments.append(f"Reduced max_tokens from {old_tokens} to {config_dict['generation']['max_tokens']} (slow batch performance)")
    
    # Adjust based on average scores
    avg_score = insights.get('average_score')
    if avg_score and avg_score < 3.0:  # If quality is low
        if config_dict['generation']['temperature'] < 0.9:
            old_temp = config_dict['generation']['temperature']
            config_dict['generation']['temperature'] = min(0.9, old_temp + 0.1)
            adjustments.append(f"Increased temperature from {old_temp} to {config_dict['generation']['temperature']} (low batch scores)")
    
    # Adjust based on completion patterns
    if insights.get('completed_count', 0) >= 2:
        fastest_time = insights.get('fastest_time', 0)
        slowest_time = insights.get('slowest_time', 0)
        if slowest_time > fastest_time * 2 and fastest_time > 0:
            # High variance suggests we should be more conservative
            if config_dict['generation']['top_p'] > 0.8:
                old_top_p = config_dict['generation']['top_p']
                config_dict['generation']['top_p'] = 0.8
                adjustments.append(f"Reduced top_p from {old_top_p} to 0.8 (high execution time variance)")
    
    # Log adjustments
    for adjustment in adjustments:
        print(f"🔧 Dynamic adjustment: {adjustment}")
    
    return PipelineConfig.from_dict(config_dict)


def run_pipeline_with_batch_communication(pipeline: StoryPipeline, batch_comm) -> 'PipelineResults':
    """
    Phase 2: Run pipeline with enhanced batch communication and progress reporting.
    
    Args:
        pipeline: StoryPipeline instance
        batch_comm: BatchCommunicator instance
        
    Returns:
        Pipeline results with enhanced metrics reporting
    """
    # Report generation start
    batch_comm.report_progress("generation_phase_started", {
        "generator_model": pipeline.config.generator_model,
        "expected_stories": "unknown"  # Could be enhanced to count prompts first
    })
    
    try:
        # Run the normal pipeline but with progress hooks
        results = pipeline.run_pipeline()
        
        # Report detailed metrics
        if results.statistics:
            batch_comm.report_metrics({
                "execution_time": results.execution_time,
                "stories_generated": results.successful_generations,
                "stories_evaluated": results.successful_evaluations,
                "mean_total_score": results.statistics.get('mean_total_score', 0),
                "generation_success_rate": results.successful_generations / results.total_stories if results.total_stories > 0 else 0,
                "evaluation_success_rate": results.successful_evaluations / results.total_stories if results.total_stories > 0 else 0
            })
        
        # Report successful completion
        batch_comm.report_progress("pipeline_completed_successfully", {
            "total_stories": results.total_stories,
            "successful_generations": results.successful_generations,
            "successful_evaluations": results.successful_evaluations,
            "execution_time": results.execution_time
        })
        
        return results
        
    except Exception as e:
        # Report pipeline failure with context
        batch_comm.report_progress("pipeline_failed", {
            "error_type": type(e).__name__,
            "error_message": str(e)
        })
        raise


def display_batch_summary(batch_comm) -> None:
    """
    Phase 2: Display comprehensive batch insights and recommendations.
    
    Args:
        batch_comm: BatchCommunicator instance
    """
    print("\n" + "─" * 60)
    print("🎆 BATCH INTELLIGENCE SUMMARY")
    print("─" * 60)
    
    try:
        insights = batch_comm.get_performance_insights()
        
        if insights and 'completed_count' in insights:
            print(f"📊 Batch Performance Insights:")
            print(f"  • Completed models: {insights['completed_count']}")
            
            if insights.get('average_execution_time'):
                print(f"  • Average execution time: {insights['average_execution_time']:.1f}s")
            
            if insights.get('average_score'):
                print(f"  • Average quality score: {insights['average_score']:.2f}")
            
            if insights.get('fastest_time') and insights.get('slowest_time'):
                print(f"  • Performance range: {insights['fastest_time']:.1f}s - {insights['slowest_time']:.1f}s")
            
            # Get optimization suggestions
            suggestions = batch_comm.suggest_optimizations()
            if suggestions:
                print(f"\n💡 Optimization Suggestions:")
                for suggestion in suggestions:
                    print(f"  • {suggestion}")
        else:
            print("🔄 This appears to be the first model in the batch.")
            print("  Insights will be available as more models complete.")
            
    except Exception as e:
        print(f"⚠️  Could not retrieve batch insights: {e}")
    
    print("─" * 60)


def create_argument_parser() -> argparse.ArgumentParser:
    """Create and configure the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="FictionEval - Benchmark LLM creative writing capabilities using LM Studio models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
BENCHMARKING EXAMPLES:

Basic LLM Benchmarking:
  # Minimal command to benchmark LLM story writing capabilities
  python story_pipeline.py --generator-model "llama-3.2-3b" --evaluator-model "qwen2.5-7b" --prompts story_prompts.jsonl

Benchmark Configurations:
  # Use predefined creative writing benchmark
  python story_pipeline.py --config config/creative_writing_config.json --output-dir benchmark_results --verbose
  
  # Academic research benchmark with comprehensive evaluation
  python story_pipeline.py --config config/academic_research_config.json --log-level DEBUG
  
  # Quick model comparison benchmark
  python story_pipeline.py --config config/fast_prototyping_config.json --no-progress

Benchmark Customization:
  # Creative writing capability assessment with high creativity
  python story_pipeline.py --generator-model "llama-3.1-70b" --evaluator-model "qwen2.5-72b" \\
                           --prompts creative_prompts.jsonl --temperature 0.9 --max-tokens 3000 \\
                           --top-p 0.95 --repeat-penalty 1.05

  # Controlled benchmark for research consistency
  python story_pipeline.py --generator-model "qwen2.5-14b" --evaluator-model "llama-3.1-70b" \\
                           --prompts research_prompts.jsonl --temperature 0.3 --top-k 20

Evaluation Criteria:
  # Comprehensive literary capability assessment
  python story_pipeline.py --generator-model "llama-3.1-70b" --evaluator-model "qwen2.5-72b" \\
                           --prompts stories.jsonl --criteria grammar engagement originality character plot dialogue setting theme

  # Basic quality check
  python story_pipeline.py --generator-model "llama-3.2-3b" --evaluator-model "llama-3.2-3b" \\
                           --prompts test_prompts.jsonl --criteria grammar coherence

Model Management:
  # Automatic model loading with cleanup
  python story_pipeline.py --config config/example_config.json --cleanup-models --max-retries 5
  
  # Manual model management (models must be pre-loaded)
  python story_pipeline.py --generator-model "loaded-model" --evaluator-model "loaded-model" \\
                           --prompts prompts.jsonl --no-auto-load

Debugging and Monitoring:
  # Verbose output with detailed logging
  python story_pipeline.py --config config/my_config.json --verbose --log-level DEBUG
  
  # Quiet operation for batch processing
  python story_pipeline.py --config config/batch_config.json --log-level ERROR --no-progress

CONFIGURATION FILES:
  Available example configurations in config/:
  - creative_writing_config.json    : High creativity, artistic evaluation
  - academic_research_config.json   : Rigorous analysis, comprehensive criteria
  - fast_prototyping_config.json    : Quick testing with small models
  - comprehensive_analysis_config.json : Full-scale analysis with large models
  - default_config.json             : Balanced settings for general use
  - example_config.json             : Alternative balanced configuration

PROMPT FILE FORMAT:
  Input prompts should be in JSONL format with optional metadata:
  {"prompt": "Write a story about...", "theme": "sci-fi", "time_period": "future"}
  {"prompt": "Tell me about...", "theme": "fantasy", "time_period": "medieval"}

OUTPUT FILES:
  The pipeline generates multiple output formats:
  - results.jsonl           : Complete story data with metadata
  - results.csv             : Tabular format compatible with analysis tools
  - results_summary.json    : Comprehensive statistics and metrics
  - logs/pipeline_*.log     : Detailed execution logs
        """
    )
    
    # Required arguments (can be provided via config file)
    parser.add_argument('--generator-model', type=str,
                       help='Model key for story generation (e.g., "llama-3.2-3b")')
    parser.add_argument('--evaluator-model', type=str,
                       help='Model key for story evaluation (e.g., "qwen2.5-7b")')
    parser.add_argument('--prompts', type=str,
                       help='Path to JSONL file containing story prompts')
    
    # Configuration file
    parser.add_argument('--config', type=str,
                       help='Path to JSON configuration file')
    
    # Output options
    parser.add_argument('--output-dir', type=str, default='output',
                       help='Output directory for results (default: output)')
    
    # Generation parameters
    gen_group = parser.add_argument_group('Generation Parameters')
    gen_group.add_argument('--temperature', type=float, default=0.75,
                          help='Generation temperature (default: 0.75)')
    gen_group.add_argument('--max-tokens', type=int, default=DEFAULT_GENERATION_MAX_TOKENS,
                          help=f'Maximum tokens for generation (default: {DEFAULT_GENERATION_MAX_TOKENS})')
    gen_group.add_argument('--top-p', type=float, default=1.0,
                          help='Top-p sampling parameter (default: 1.0)')
    gen_group.add_argument('--top-k', type=int, default=0,
                          help='Top-k sampling parameter (default: 0)')
    gen_group.add_argument('--repeat-penalty', type=float, default=1.0,
                          help='Repeat penalty (default: 1.0)')
    
    # Evaluation parameters
    eval_group = parser.add_argument_group('Evaluation Parameters')
    eval_group.add_argument('--criteria', nargs='+', 
                           default=['grammar', 'engagement', 'originality', 'character'],
                           help='Evaluation criteria (default: grammar engagement originality character)')
    eval_group.add_argument('--eval-temperature', type=float, default=0.0,
                           help='Evaluation temperature (default: 0.0)')
    eval_group.add_argument('--eval-max-tokens', type=int, default=512,
                           help='Maximum tokens for evaluation (default: 512)')
    
    # Model management
    model_group = parser.add_argument_group('Model Management')
    model_group.add_argument('--no-auto-load', action='store_true',
                            help='Disable automatic model loading')
    model_group.add_argument('--cleanup-models', action='store_true',
                            help='Unload models after pipeline completion')

    # Backend configuration
    backend_group = parser.add_argument_group('Backend Configuration')
    backend_group.add_argument('--generator-backend',
                              choices=['lmstudio', 'cloud'],
                              default=None,
                              help='Backend for story generation (default: config or lmstudio)')
    backend_group.add_argument('--generator-api-url', type=str, default=None,
                              help='API base URL for generator cloud backend')
    backend_group.add_argument('--generator-api-key', type=str, default=None,
                              help='API key for generator cloud backend (supports ${ENV_VAR})')
    backend_group.add_argument('--evaluator-backend',
                              choices=['lmstudio', 'cloud'],
                              default=None,
                              help='Backend for story evaluation (default: config or lmstudio)')
    backend_group.add_argument('--evaluator-api-url', type=str, default=None,
                              help='API base URL for evaluator cloud backend')
    backend_group.add_argument('--evaluator-api-key', type=str, default=None,
                              help='API key for evaluator cloud backend (supports ${ENV_VAR})')
    backend_group.add_argument('--cloud-timeout', type=int, default=None,
                              help='Timeout for cloud requests in seconds')
    backend_group.add_argument('--cloud-max-retries', type=int, default=None,
                              help='Max retries for cloud requests (rate limit)')
    backend_group.add_argument('--cloud-retry-delay', type=float, default=None,
                              help='Base retry delay for cloud requests in seconds')
    
    # Logging and debugging
    debug_group = parser.add_argument_group('Logging and Debugging')
    debug_group.add_argument('--verbose', '-v', action='store_true',
                            help='Enable verbose logging (sets log level to DEBUG)')
    debug_group.add_argument('--log-level', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                            default='INFO', help='Set logging level (default: INFO)')
    debug_group.add_argument('--no-progress', action='store_true',
                            help='Disable progress bars')
    debug_group.add_argument('--max-retries', type=int, default=3,
                            help='Maximum retry attempts for failed operations (default: 3)')
    debug_group.add_argument('--retry-delay', type=float, default=1.0,
                            help='Base delay between retries in seconds (default: 1.0)')
    
    return parser


def main():
    """Main entry point for the story pipeline."""
    parser = create_argument_parser()
    args = parser.parse_args()
    
    # Phase 2: Setup batch communication for shared state
    try:
        from batch_communication import setup_batch_communication, report_pipeline_progress, get_batch_optimizations
        batch_comm = setup_batch_communication(args)
    except ImportError:
        batch_comm = None  # Graceful fallback if batch_communication not available
    
    try:
        # Load base configuration
        if args.config:
            config = PipelineConfig.from_file(args.config)
        else:
            config = load_default_config()
        
        # Override with command-line arguments
        cli_overrides = {}
        
        # Basic parameters
        if args.generator_model:
            cli_overrides['generator_model'] = args.generator_model
        if args.evaluator_model:
            cli_overrides['evaluator_model'] = args.evaluator_model
        if args.prompts:
            cli_overrides['prompts_file'] = args.prompts
        if args.output_dir:
            cli_overrides['output_dir'] = args.output_dir
        
        # Model management
        if args.no_auto_load:
            cli_overrides['auto_load_models'] = False
        if args.cleanup_models:
            cli_overrides['cleanup_models'] = True

        # Backend configuration
        if args.generator_backend is not None:
            cli_overrides['generator_backend'] = args.generator_backend
        if args.generator_api_url is not None:
            cli_overrides['generator_api_url'] = args.generator_api_url
        if args.generator_api_key is not None:
            cli_overrides['generator_api_key'] = args.generator_api_key
        if args.evaluator_backend is not None:
            cli_overrides['evaluator_backend'] = args.evaluator_backend
        if args.evaluator_api_url is not None:
            cli_overrides['evaluator_api_url'] = args.evaluator_api_url
        if args.evaluator_api_key is not None:
            cli_overrides['evaluator_api_key'] = args.evaluator_api_key
        if args.cloud_timeout is not None:
            cli_overrides['cloud_timeout'] = args.cloud_timeout
        if args.cloud_max_retries is not None:
            cli_overrides['cloud_max_retries'] = args.cloud_max_retries
        if args.cloud_retry_delay is not None:
            cli_overrides['cloud_retry_delay'] = args.cloud_retry_delay
        
        # Logging and debugging
        if args.verbose:
            cli_overrides['verbose'] = True
        if args.log_level != 'INFO':
            cli_overrides['log_level'] = args.log_level
        if args.no_progress:
            cli_overrides['enable_progress_bars'] = False
        if args.max_retries != 3:
            cli_overrides['max_retries'] = args.max_retries
        if args.retry_delay != 1.0:
            cli_overrides['retry_delay'] = args.retry_delay
        
        # Generation parameters
        generation_overrides = {}
        if args.temperature != 0.75:  # Only override if different from default
            generation_overrides['temperature'] = args.temperature
        if args.max_tokens != DEFAULT_GENERATION_MAX_TOKENS:
            generation_overrides['max_tokens'] = args.max_tokens
        if args.top_p != 1.0:
            generation_overrides['top_p'] = args.top_p
        if args.top_k != 0:
            generation_overrides['top_k'] = args.top_k
        if args.repeat_penalty != 1.0:
            generation_overrides['repeat_penalty'] = args.repeat_penalty
        
        if generation_overrides:
            cli_overrides['generation'] = generation_overrides
        
        # Evaluation parameters
        evaluation_overrides = {}
        if args.criteria != ['grammar', 'engagement', 'originality', 'character']:
            evaluation_overrides['criteria'] = args.criteria
        if args.eval_temperature != 0.0:
            evaluation_overrides['temperature'] = args.eval_temperature
        if args.eval_max_tokens != 512:
            evaluation_overrides['max_tokens'] = args.eval_max_tokens
        
        if evaluation_overrides:
            cli_overrides['evaluation'] = evaluation_overrides
        
        # Merge configurations
        if cli_overrides:
            config = merge_configs(config, cli_overrides)
        
        # Phase 2: Apply batch optimization suggestions
        if batch_comm:
            suggestions = get_batch_optimizations(batch_comm)
            for suggestion in suggestions:
                print(f"💡 Batch optimization: {suggestion}")
            
            # Apply dynamic parameter adjustments based on batch insights
            insights = batch_comm.get_performance_insights() if hasattr(batch_comm, 'get_performance_insights') else {}
            config = apply_batch_insights(config, insights)
        
        # Validate required parameters
        if not config.generator_model:
            print("Error: Generator model must be specified (--generator-model or config file)")
            sys.exit(1)
        if not config.evaluator_model:
            print("Error: Evaluator model must be specified (--evaluator-model or config file)")
            sys.exit(1)
        if not config.prompts_file:
            print("Error: Prompts file must be specified (--prompts or config file)")
            sys.exit(1)
        
        # Phase 2: Report pipeline start to batch system
        if batch_comm:
            report_pipeline_progress(batch_comm, "pipeline_started", {
                "generator_model": config.generator_model,
                "evaluator_model": config.evaluator_model,
                "prompts_file": config.prompts_file
            })
        
        # Create and run pipeline
        pipeline = StoryPipeline(config)
        
        # Phase 2: Enhanced pipeline with batch communication
        if batch_comm:
            results = run_pipeline_with_batch_communication(pipeline, batch_comm)
        else:
            results = pipeline.run_pipeline()
        
        # Phase 2: Report completion with comprehensive stats
        if batch_comm:
            batch_comm.report_completion(True, {
                "generated_stories": results.successful_generations,
                "evaluated_stories": results.successful_evaluations,
                "execution_time": results.execution_time,
                "total_score": results.statistics.get('mean_total_score', 0) if results.statistics else 0
            })
        
        # Exit with success
        print(f"\n🎉 Pipeline completed successfully!")
        print(f"📁 Output files: {', '.join(results.output_files.values())}")
        
        # Phase 2: Display batch insights
        if batch_comm:
            display_batch_summary(batch_comm)
        
        sys.exit(0)
        
    except KeyboardInterrupt:
        # Phase 2: Report interruption to batch system
        if 'batch_comm' in locals() and batch_comm:
            batch_comm.log_error(KeyboardInterrupt("User interrupted pipeline"), {"phase": "user_interruption"})
        print("\n⚠️  Pipeline interrupted by user")
        sys.exit(130)
    except Exception as e:
        # Phase 2: Report error with batch context
        if 'batch_comm' in locals() and batch_comm:
            batch_comm.log_error(e, {"phase": "pipeline_execution"})
        print(f"\n💥 Pipeline failed: {e}")
        if hasattr(args, 'verbose') and args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
