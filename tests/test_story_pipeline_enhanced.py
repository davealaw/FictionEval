#!/usr/bin/env python3
"""
Unit tests for story_pipeline_enhanced.py

Tests the MultiModelPipeline class and enhanced CLI functionality that supports
multi-model batch execution with unified progress tracking and result aggregation.
"""

import sys
import unittest
import tempfile
import shutil
import json
import os
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from typing import Dict, List, Any

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from story_pipeline_enhanced import MultiModelPipeline, MultiModelResults, read_models_from_file, create_enhanced_argument_parser
from story_pipeline import StoryPipeline, PipelineResults
from config.pipeline_config import PipelineConfig, GenerationConfig, EvaluationConfig


class TestMultiModelPipeline(unittest.TestCase):
    """Test the MultiModelPipeline class functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.test_dir = tempfile.mkdtemp()
        self.output_dir = os.path.join(self.test_dir, "output")
        self.prompts_file = os.path.join(self.test_dir, "test_prompts.jsonl")
        
        # Create sample prompt data
        self.sample_prompts = [
            {"prompt": "Write a sci-fi story", "theme": "science fiction"},
            {"prompt": "Write a fantasy tale", "theme": "fantasy"}
        ]
        
        with open(self.prompts_file, 'w') as f:
            for prompt in self.sample_prompts:
                f.write(json.dumps(prompt) + '\n')
        
        # Create base configuration
        self.base_config = PipelineConfig(
            generator_model="test-generator",  # Will be overridden
            evaluator_model="test-evaluator",
            prompts_file=self.prompts_file,
            output_dir=self.output_dir,
            generation=GenerationConfig(temperature=0.7, max_tokens=1000),
            evaluation=EvaluationConfig(criteria=["grammar", "engagement"]),
            auto_load_models=True,
            cleanup_models=False,
            verbose=False,
            enable_progress_bars=False  # Disable for testing
        )
        
        # Test models
        self.test_models = ["model-a", "model-b", "model-c"]
        
        # Mock pipeline results
        self.mock_results = {
            "model-a": PipelineResults(
                total_stories=2,
                successful_generations=2,
                successful_evaluations=2,
                output_files={"jsonl": "model-a/results.jsonl", "csv": "model-a/results.csv"},
                execution_time=5.0,
                error_summary=[],
                statistics={"mean_total_score": 3.5},
                performance_metrics={"avg_generation_time": 2.1},
                phase_timings={"generation": 3.0, "evaluation": 2.0},
                error_details=[]
            ),
            "model-b": PipelineResults(
                total_stories=2,
                successful_generations=2,
                successful_evaluations=2,
                output_files={"jsonl": "model-b/results.jsonl", "csv": "model-b/results.csv"},
                execution_time=4.5,
                error_summary=[],
                statistics={"mean_total_score": 4.0},
                performance_metrics={"avg_generation_time": 1.8},
                phase_timings={"generation": 2.5, "evaluation": 2.0},
                error_details=[]
            ),
            "model-c": None  # Failed model
        }
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.test_dir)
    
    def test_init_multi_model_pipeline(self):
        """Test MultiModelPipeline initialization"""
        pipeline = MultiModelPipeline(self.base_config, self.test_models)
        
        self.assertEqual(pipeline.base_config, self.base_config)
        self.assertEqual(pipeline.models, self.test_models)
        self.assertIsNotNone(pipeline.logger)
        self.assertEqual(len(pipeline.models), 3)
    
    def test_create_model_config(self):
        """Test model-specific configuration creation"""
        pipeline = MultiModelPipeline(self.base_config, self.test_models)
        
        model_config = pipeline._create_model_config("test-model-xyz")
        
        self.assertEqual(model_config.generator_model, "test-model-xyz")
        self.assertEqual(model_config.evaluator_model, "test-evaluator")
        self.assertIn("model_test-model-xyz", model_config.output_dir)
        self.assertEqual(model_config.prompts_file, self.prompts_file)
    
    def test_create_model_config_with_special_chars(self):
        """Test model config creation with special characters in model name"""
        pipeline = MultiModelPipeline(self.base_config, self.test_models)
        
        model_config = pipeline._create_model_config("model/with:special-chars")
        
        # Should sanitize special characters in the model part of path
        self.assertIn("model_with_special-chars", model_config.output_dir)
        # Check that special chars are sanitized in the model name part (not the full path which can have /)
        model_dir_name = model_config.output_dir.split('/')[-1]
        self.assertNotIn(":", model_dir_name)
        self.assertIn("_", model_dir_name)  # Should have replaced / and : with _
    
    @patch('story_pipeline_enhanced.StoryPipeline')
    def test_run_single_model_success(self, mock_story_pipeline_class):
        """Test successful single model execution"""
        # Setup mock
        mock_pipeline = Mock()
        mock_pipeline.run_pipeline.return_value = self.mock_results["model-a"]
        mock_story_pipeline_class.return_value = mock_pipeline
        
        pipeline = MultiModelPipeline(self.base_config, self.test_models)
        
        model_name, result, error = pipeline._run_single_model("model-a", 0)
        
        self.assertEqual(model_name, "model-a")
        self.assertEqual(result, self.mock_results["model-a"])
        self.assertIsNone(error)
        
        # Verify StoryPipeline was created and run
        mock_story_pipeline_class.assert_called_once()
        mock_pipeline.run_pipeline.assert_called_once()
    
    @patch('story_pipeline_enhanced.StoryPipeline')
    def test_run_single_model_failure(self, mock_story_pipeline_class):
        """Test single model execution with failure"""
        # Setup mock to raise exception
        mock_pipeline = Mock()
        test_exception = Exception("Model failed to load")
        mock_pipeline.run_pipeline.side_effect = test_exception
        mock_story_pipeline_class.return_value = mock_pipeline
        
        pipeline = MultiModelPipeline(self.base_config, self.test_models)
        
        model_name, result, error = pipeline._run_single_model("model-c", 2)
        
        self.assertEqual(model_name, "model-c")
        self.assertIsNone(result)
        self.assertEqual(error, test_exception)
    
    def test_combine_results(self):
        """Test result combination across multiple models"""
        pipeline = MultiModelPipeline(self.base_config, self.test_models)
        
        # Mock results excluding the failed model
        model_results = {
            "model-a": self.mock_results["model-a"],
            "model-b": self.mock_results["model-b"],
            "model-c": None  # Failed model
        }
        
        combined = pipeline._combine_results(model_results, 15.0)
        
        self.assertIsInstance(combined, MultiModelResults)
        self.assertEqual(combined.total_models, 3)
        self.assertEqual(combined.successful_models, 2)
        self.assertEqual(combined.failed_models, 1)
        self.assertEqual(combined.execution_time, 15.0)
        
        # Check aggregated statistics
        stats = combined.summary_statistics
        self.assertEqual(stats['total_models'], 3)
        self.assertEqual(stats['successful_models'], 2)
        self.assertEqual(stats['total_stories_across_models'], 4)  # 2 + 2
        self.assertEqual(stats['total_generations'], 4)  # 2 + 2
        self.assertEqual(stats['total_evaluations'], 4)  # 2 + 2
        self.assertEqual(stats['average_score_across_models'], 3.75)  # (3.5 + 4.0) / 2
        self.assertEqual(stats['execution_time'], 15.0)
    
    def test_combine_results_all_failed(self):
        """Test result combination when all models fail"""
        pipeline = MultiModelPipeline(self.base_config, ["failed-model"])
        
        model_results = {"failed-model": None}
        combined = pipeline._combine_results(model_results, 5.0)
        
        self.assertEqual(combined.successful_models, 0)
        self.assertEqual(combined.failed_models, 1)
        self.assertEqual(combined.summary_statistics['average_score_across_models'], 0)
    
    @patch('story_pipeline_enhanced.StoryPipeline')
    def test_run_pipeline_success_all_models(self, mock_story_pipeline_class):
        """Test successful pipeline run with all models succeeding"""
        # Setup mocks for each model
        mock_pipelines = []
        for model in self.test_models[:2]:  # Only successful models
            mock_pipeline = Mock()
            mock_pipeline.run_pipeline.return_value = self.mock_results[model]
            mock_pipelines.append(mock_pipeline)
        
        mock_story_pipeline_class.side_effect = mock_pipelines
        
        pipeline = MultiModelPipeline(self.base_config, self.test_models[:2])
        
        with patch.object(pipeline, '_save_combined_summary') as mock_save:
            results = pipeline.run_pipeline(continue_on_error=True)
        
        self.assertIsInstance(results, MultiModelResults)
        self.assertEqual(results.successful_models, 2)
        self.assertEqual(results.failed_models, 0)
        self.assertGreater(results.execution_time, 0)
        
        # Verify summary was saved
        mock_save.assert_called_once()
    
    @patch('story_pipeline_enhanced.StoryPipeline')
    def test_run_pipeline_with_failures_continue_on_error(self, mock_story_pipeline_class):
        """Test pipeline run with some failures, continuing on error"""
        # Setup mocks - one success, one failure
        mock_success = Mock()
        mock_success.run_pipeline.return_value = self.mock_results["model-a"]
        
        mock_failure = Mock()
        mock_failure.run_pipeline.side_effect = Exception("Model failed")
        
        mock_story_pipeline_class.side_effect = [mock_success, mock_failure]
        
        pipeline = MultiModelPipeline(self.base_config, ["model-a", "model-fail"])
        
        with patch.object(pipeline, '_save_combined_summary'):
            results = pipeline.run_pipeline(continue_on_error=True)
        
        self.assertEqual(results.successful_models, 1)
        self.assertEqual(results.failed_models, 1)
    
    @patch('story_pipeline_enhanced.StoryPipeline')
    def test_run_pipeline_stop_on_first_error(self, mock_story_pipeline_class):
        """Test pipeline run stopping on first error"""
        # Setup mock to fail on first model
        mock_failure = Mock()
        mock_failure.run_pipeline.side_effect = Exception("First model failed")
        
        mock_story_pipeline_class.return_value = mock_failure
        
        pipeline = MultiModelPipeline(self.base_config, ["model-fail", "model-never-reached"])
        
        with patch.object(pipeline, '_save_combined_summary'):
            results = pipeline.run_pipeline(continue_on_error=False)
        
        # Should stop after first failure
        self.assertEqual(results.successful_models, 0)
        # When continue_on_error=False, we still track both models but only process the first
        # The failed_models count includes models that weren't attempted due to early termination
        self.assertEqual(results.total_models, 2)
        self.assertTrue(results.failed_models > 0)
        
        # Only first model should have been attempted
        self.assertEqual(mock_story_pipeline_class.call_count, 1)
    
    def test_save_combined_summary(self):
        """Test saving combined summary to JSON file"""
        pipeline = MultiModelPipeline(self.base_config, self.test_models)
        
        # Create mock results
        model_results = {
            "model-a": self.mock_results["model-a"],
            "model-b": self.mock_results["model-b"],
            "model-c": None
        }
        combined = pipeline._combine_results(model_results, 10.0)
        
        # Ensure output directory exists
        os.makedirs(self.output_dir, exist_ok=True)
        
        pipeline._save_combined_summary(combined)
        
        # Verify file was created
        summary_file = combined.combined_output_files['summary']
        self.assertTrue(Path(summary_file).exists())
        
        # Verify content
        with open(summary_file, 'r') as f:
            data = json.load(f)
        
        self.assertEqual(data['pipeline_type'], 'multi_model')
        self.assertEqual(data['models'], self.test_models)
        self.assertIn('timestamp', data)
        self.assertIn('results', data)
        self.assertIn('individual_results', data)
        
        # Check individual results structure
        individual = data['individual_results']
        self.assertTrue(individual['model-a']['success'])
        self.assertTrue(individual['model-b']['success'])
        self.assertFalse(individual['model-c']['success'])


class TestUtilityFunctions(unittest.TestCase):
    """Test utility functions for enhanced pipeline"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.test_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.test_dir)
    
    def test_read_models_from_file(self):
        """Test reading models from file with comments and empty lines"""
        models_file = os.path.join(self.test_dir, "models.txt")
        
        content = """# This is a comment
model-1
model-2

# Another comment
model-3
  # Indented comment

model-4  
"""
        with open(models_file, 'w') as f:
            f.write(content)
        
        models = read_models_from_file(models_file)
        
        expected = ["model-1", "model-2", "model-3", "model-4"]
        self.assertEqual(models, expected)
    
    def test_read_models_from_empty_file(self):
        """Test reading from empty file"""
        models_file = os.path.join(self.test_dir, "empty.txt")
        
        with open(models_file, 'w') as f:
            f.write("# Only comments\n\n   \n")
        
        models = read_models_from_file(models_file)
        self.assertEqual(models, [])


class TestEnhancedArgumentParser(unittest.TestCase):
    """Test enhanced command line argument parser"""
    
    def test_create_enhanced_argument_parser(self):
        """Test that enhanced parser includes multi-model options"""
        parser = create_enhanced_argument_parser()
        
        # Parse help to verify new arguments are present
        help_text = parser.format_help()
        
        self.assertIn('--generator-models', help_text)
        self.assertIn('--models-file', help_text)
        self.assertIn('--continue-on-model-error', help_text)
        self.assertIn('--combine-outputs', help_text)
    
    def test_enhanced_parser_multi_model_args(self):
        """Test parsing multi-model arguments"""
        parser = create_enhanced_argument_parser()
        
        # Test comma-separated models
        args = parser.parse_args([
            '--generator-models', 'model1,model2,model3',
            '--evaluator-model', 'eval-model',
            '--prompts', 'test.jsonl'
        ])
        
        self.assertEqual(args.generator_models, 'model1,model2,model3')
        self.assertEqual(args.evaluator_model, 'eval-model')
        self.assertEqual(args.prompts, 'test.jsonl')
    
    def test_enhanced_parser_models_file_arg(self):
        """Test parsing models file argument"""
        parser = create_enhanced_argument_parser()
        
        args = parser.parse_args([
            '--models-file', 'models.txt',
            '--evaluator-model', 'eval-model',
            '--prompts', 'test.jsonl',
            '--continue-on-model-error'
        ])
        
        self.assertEqual(args.models_file, 'models.txt')
        self.assertTrue(args.continue_on_model_error)


class TestMultiModelResults(unittest.TestCase):
    """Test MultiModelResults dataclass"""
    
    def test_multi_model_results_creation(self):
        """Test creating MultiModelResults instance"""
        results = MultiModelResults(
            total_models=3,
            successful_models=2,
            failed_models=1,
            model_results={"model1": None, "model2": Mock()},
            execution_time=10.5,
            summary_statistics={"avg_score": 3.8},
            combined_output_files={"summary": "summary.json"}
        )
        
        self.assertEqual(results.total_models, 3)
        self.assertEqual(results.successful_models, 2)
        self.assertEqual(results.failed_models, 1)
        self.assertEqual(results.execution_time, 10.5)
        self.assertEqual(results.summary_statistics["avg_score"], 3.8)
        self.assertIn("summary", results.combined_output_files)


if __name__ == '__main__':
    unittest.main()
