#!/usr/bin/env python3
"""
Enhanced Story Pipeline with Multi-Model Support

This version extends the original story_pipeline.py to support both:
1. Single model execution (existing behavior)
2. Multi-model batch execution (new integrated approach)

Usage:
  # Single model (existing)
  python story_pipeline_enhanced.py --generator-model "llama-3.2-3b" --evaluator-model "qwen2.5-7b" --prompts data/prompts.jsonl
  
  # Multiple models (new)
  python story_pipeline_enhanced.py --generator-models "llama-3.2-3b,qwen2.5-7b,phi-4" --evaluator-model "qwen2.5-72b" --prompts data/prompts.jsonl
  
  # From file (new)
  python story_pipeline_enhanced.py --models-file models.txt --evaluator-model "qwen2.5-72b" --prompts data/prompts.jsonl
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

from config.pipeline_config import PipelineConfig, GenerationConfig, EvaluationConfig, load_default_config, merge_configs
from pipeline.model_entry import ModelEntry, load_model_entries, validate_cloud_credentials
from pipeline.story_generator import StoryGenerator, StoryPrompt, GeneratedStory, StoryGenerationError
from pipeline.story_evaluator import StoryEvaluator, EvaluatedStory, StoryEvaluationError
from pipeline.output_manager import OutputManager

# Import existing StoryPipeline class
from story_pipeline import StoryPipeline, PipelineResults, PipelineError


@dataclass
class MultiModelResults:
    """Results from a multi-model pipeline run."""
    total_models: int
    successful_models: int
    failed_models: int
    model_results: Dict[str, PipelineResults]
    execution_time: float
    summary_statistics: Dict[str, Any]
    combined_output_files: Dict[str, str]


class MultiModelPipeline:
    """
    Enhanced pipeline that can run benchmarks across multiple generator models.
    
    This class extends the single-model StoryPipeline to support efficient
    batch processing of multiple models while maintaining process isolation
    benefits through careful resource management.
    """
    
    def __init__(self, base_config: PipelineConfig, models: List[ModelEntry]):
        """
        Initialize multi-model pipeline.
        
        Args:
            base_config: Base configuration (generator_model will be overridden)
            models: List of generator model identifiers
        """
        self.base_config = base_config
        self.models = models
        self.logger = self._setup_logging()
        
        self.logger.info(f"🔄 MultiModelPipeline initialized with {len(models)} models")
        self.logger.debug(f"Models: {', '.join(str(m) for m in models)}")
    
    def _setup_logging(self) -> logging.Logger:
        """Setup logging for multi-model pipeline."""
        logger = logging.getLogger('multi_model_pipeline')
        logger.setLevel(logging.DEBUG)
        
        # Use same logging setup as StoryPipeline but with different name
        if not logger.handlers:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.INFO if not self.base_config.verbose else logging.DEBUG)
            
            if self.base_config.verbose:
                formatter = logging.Formatter(
                    '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
                )
            else:
                formatter = logging.Formatter('%(levelname)s: %(message)s')
            
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)
        
        return logger
    
    def _create_model_config(self, entry: ModelEntry) -> PipelineConfig:
        """Create configuration for a specific model."""
        config_dict = self.base_config.to_dict()
        config_dict['generator_model'] = entry.model_key
        config_dict['generator_backend'] = entry.backend

        # Create unique output directory for each model
        model_safe_name = f"{entry.backend}_{entry.model_key}".replace('/', '_').replace(':', '_')
        config_dict['output_dir'] = f"{self.base_config.output_dir}/model_{model_safe_name}"

        return PipelineConfig.from_dict(config_dict)
    
    def _run_single_model(
        self,
        entry: ModelEntry,
        model_index: int,
    ) -> Tuple[str, Optional[PipelineResults], Optional[Exception]]:
        """
        Run pipeline for a single model with error isolation.
        
        Args:
            entry: Model entry with backend and model key
            model_index: Index for progress tracking
            
        Returns:
            Tuple of (model_name, results_or_none, error_or_none)
        """
        self.logger.info(
            f"🎯 [{model_index + 1}/{len(self.models)}] Starting model: {entry}"
        )
        
        try:
            # Create model-specific configuration
            model_config = self._create_model_config(entry)
            
            # Create and run pipeline for this model
            pipeline = StoryPipeline(model_config)
            results = pipeline.run_pipeline()
            
            self.logger.info(
                f"✅ [{model_index + 1}/{len(self.models)}] Completed model: {entry}"
            )
            self.logger.info(f"   Generated: {results.successful_generations}/{results.total_stories}")
            self.logger.info(f"   Evaluated: {results.successful_evaluations}/{results.total_stories}")
            self.logger.info(f"   Time: {results.execution_time:.1f}s")
            
            return str(entry), results, None
            
        except Exception as e:
            self.logger.error(
                f"❌ [{model_index + 1}/{len(self.models)}] Failed model: {entry}"
            )
            self.logger.error(f"   Error: {e}")
            return str(entry), None, e
    
    def _combine_results(self, model_results: Dict[str, PipelineResults], execution_time: float) -> MultiModelResults:
        """Combine results from multiple models into summary."""
        successful_models = sum(1 for result in model_results.values() if result is not None)
        failed_models = len(self.models) - successful_models
        
        # Combine statistics
        total_stories = 0
        total_generated = 0
        total_evaluated = 0
        all_scores = []
        
        for model, result in model_results.items():
            if result is not None:
                total_stories += result.total_stories
                total_generated += result.successful_generations
                total_evaluated += result.successful_evaluations
                
                # Extract scores if available
                if 'mean_total_score' in result.statistics:
                    all_scores.append(result.statistics['mean_total_score'])
        
        summary_statistics = {
            'total_models': len(self.models),
            'successful_models': successful_models,
            'total_stories_across_models': total_stories,
            'total_generations': total_generated,
            'total_evaluations': total_evaluated,
            'average_score_across_models': sum(all_scores) / len(all_scores) if all_scores else 0,
            'execution_time': execution_time
        }
        
        # Create combined output files
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        combined_output_files = {
            'summary': f"{self.base_config.output_dir}/multi_model_summary_{timestamp}.json"
        }
        
        return MultiModelResults(
            total_models=len(self.models),
            successful_models=successful_models,
            failed_models=failed_models,
            model_results=model_results,
            execution_time=execution_time,
            summary_statistics=summary_statistics,
            combined_output_files=combined_output_files
        )
    
    def run_pipeline(self, continue_on_error: bool = True) -> MultiModelResults:
        """
        Run pipeline across all models.
        
        Args:
            continue_on_error: Whether to continue if a model fails
            
        Returns:
            MultiModelResults with combined statistics
        """
        start_time = time.time()
        self.logger.info(f"🚀 Starting multi-model pipeline with {len(self.models)} models")
        
        model_results = {}
        
        # Progress tracking
        if getattr(self.base_config, 'enable_progress_bars', True):
            progress_bar = tqdm.tqdm(total=len(self.models), desc="Processing models", unit="model")
        else:
            progress_bar = None
        
        try:
            for i, entry in enumerate(self.models):
                model_name, result, error = self._run_single_model(entry, i)
                
                if result is not None:
                    model_results[model_name] = result
                else:
                    model_results[model_name] = None
                    if not continue_on_error:
                        self.logger.error(f"💥 Stopping due to error in model: {model_name}")
                        break
                
                if progress_bar:
                    successful = sum(1 for r in model_results.values() if r is not None)
                    progress_bar.set_postfix({
                        "Success": successful,
                        "Failed": i + 1 - successful,
                        "Current": model_name.split('/')[-1][:20]
                    })
                    progress_bar.update(1)
        
        finally:
            if progress_bar:
                progress_bar.close()
        
        execution_time = time.time() - start_time
        
        # Generate combined results
        combined_results = self._combine_results(model_results, execution_time)
        
        # Save combined summary
        self._save_combined_summary(combined_results)
        
        # Log final summary
        self.logger.info("🎉 Multi-model pipeline completed!")
        self.logger.info(f"📊 Results: {combined_results.successful_models}/{combined_results.total_models} models successful")
        self.logger.info(f"⏱️  Total execution time: {execution_time:.1f}s")
        
        return combined_results
    
    def _save_combined_summary(self, results: MultiModelResults):
        """Save combined results summary to file."""
        import json
        
        summary_data = {
            'pipeline_type': 'multi_model',
            'timestamp': datetime.now().isoformat(),
            'models': [str(entry) for entry in self.models],
            'results': results.summary_statistics,
            'individual_results': {
                model: {
                    'success': result is not None,
                    'stories': result.total_stories if result else 0,
                    'generations': result.successful_generations if result else 0,
                    'evaluations': result.successful_evaluations if result else 0,
                    'execution_time': result.execution_time if result else 0
                }
                for model, result in results.model_results.items()
            }
        }
        
        # Ensure output directory exists
        Path(self.base_config.output_dir).mkdir(parents=True, exist_ok=True)
        
        summary_file = results.combined_output_files['summary']
        with open(summary_file, 'w') as f:
            json.dump(summary_data, f, indent=2)
        
        self.logger.info(f"💾 Combined summary saved to: {summary_file}")


def read_models_from_file(models_file: str, default_backend: str) -> List[ModelEntry]:
    """Read model list from file with backend-aware parsing."""
    return load_model_entries(Path(models_file), default_backend=default_backend)


def create_enhanced_argument_parser() -> argparse.ArgumentParser:
    """Create enhanced argument parser supporting multi-model execution."""
    # Import the existing parser
    from story_pipeline import create_argument_parser
    parser = create_argument_parser()
    
    # Add multi-model specific arguments
    multi_model_group = parser.add_argument_group('Multi-Model Support')
    
    # Make generator-model optional since we might use multi-model options
    for action in parser._actions:
        if action.dest == 'generator_model':
            action.required = False
    
    multi_model_group.add_argument('--generator-models', type=str,
                                  help='Comma-separated list of generator models (alternative to --generator-model)')
    multi_model_group.add_argument('--models-file', type=str,
                                  help='File containing list of generator models, one per line')
    multi_model_group.add_argument('--continue-on-model-error', action='store_true',
                                  help='Continue processing other models if one fails')
    multi_model_group.add_argument('--combine-outputs', action='store_true', default=True,
                                  help='Generate combined output summary (default: True)')
    
    return parser


def main():
    """Enhanced main function supporting both single and multi-model execution."""
    parser = create_enhanced_argument_parser()
    args = parser.parse_args()
    
    try:
        # Load base configuration
        if args.config:
            config = PipelineConfig.from_file(args.config)
        else:
            config = load_default_config()
        
        # Apply CLI overrides (same as original)
        cli_overrides = {}
        
        # Basic parameters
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
        
        # Apply overrides
        if cli_overrides:
            config = merge_configs(config, cli_overrides)
        
        # Determine execution mode
        models: List[ModelEntry] = []
        default_backend = config.generator_backend or "lmstudio"

        if args.models_file:
            # Multi-model from file
            models = read_models_from_file(args.models_file, default_backend)
            print(f"📁 Loaded {len(models)} models from {args.models_file}")
        elif args.generator_models:
            # Multi-model from comma-separated list
            raw_models = [m.strip() for m in args.generator_models.split(',') if m.strip()]
            models = [
                ModelEntry.parse(model, default_backend=default_backend)
                for model in raw_models
            ]
            print(f"📝 Using {len(models)} models from command line")
        elif args.generator_model:
            # Single model (original behavior)
            models = [ModelEntry.parse(args.generator_model, default_backend=default_backend)]
        else:
            # Try to use default from config
            if config.generator_model:
                models = [ModelEntry(model_key=config.generator_model, backend=default_backend)]
            else:
                print("Error: Must specify --generator-model, --generator-models, or --models-file")
                sys.exit(1)

        # Validate cloud credentials if any generator model uses cloud backend
        valid, errors = validate_cloud_credentials(
            models,
            config.generator_api_url,
            config.generator_api_key,
        )
        if not valid:
            for error in errors:
                print(f"Error: {error}")
            sys.exit(1)
        
        # Validate required parameters
        if not config.evaluator_model:
            print("Error: Evaluator model must be specified (--evaluator-model or config file)")
            sys.exit(1)
        if not config.prompts_file:
            print("Error: Prompts file must be specified (--prompts or config file)")
            sys.exit(1)
        
        # Execute pipeline
        if len(models) == 1:
            # Single model execution (original behavior)
            entry = models[0]
            config.generator_model = entry.model_key
            config.generator_backend = entry.backend
            pipeline = StoryPipeline(config)
            results = pipeline.run_pipeline()
            
            print(f"\n🎉 Pipeline completed successfully!")
            print(f"📁 Output files: {', '.join(results.output_files.values())}")
        
        else:
            # Multi-model execution (new behavior)
            multi_pipeline = MultiModelPipeline(config, models)
            results = multi_pipeline.run_pipeline(
                continue_on_error=args.continue_on_model_error
            )
            
            print(f"\n🎉 Multi-model pipeline completed!")
            print(f"📊 Models: {results.successful_models}/{results.total_models} successful")
            print(f"📁 Summary: {results.combined_output_files['summary']}")
        
        sys.exit(0)
        
    except KeyboardInterrupt:
        print("\n⚠️  Pipeline interrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"\n💥 Pipeline failed: {e}")
        if hasattr(args, 'verbose') and args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
