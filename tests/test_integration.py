#!/usr/bin/env python3
"""
Integration tests for the Story Pipeline Integration system.

These tests validate end-to-end functionality, backward compatibility,
and model switching scenarios using sample data and mocked LM Studio calls.
"""

import sys
import unittest
import tempfile
import shutil
import json
import csv
import os
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from typing import Dict, List, Any
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from story_pipeline import StoryPipeline, PipelineResults
from config.pipeline_config import PipelineConfig, GenerationConfig, EvaluationConfig
from pipeline.story_generator import StoryPrompt, GeneratedStory
from pipeline.story_evaluator import EvaluatedStory


class TestPipelineIntegration(unittest.TestCase):
    """Integration tests for the complete pipeline workflow"""
    
    def setUp(self):
        """Set up test fixtures and temporary directories"""
        self.test_dir = tempfile.mkdtemp()
        self.output_dir = os.path.join(self.test_dir, "output")
        self.prompts_file = os.path.join(self.test_dir, "test_prompts.jsonl")
        
        # Create sample prompt data
        self.sample_prompts = [
            {
                "prompt": "Write a story about a robot learning to love.",
                "theme": "science fiction",
                "time_period": "futuristic"
            },
            {
                "prompt": "Tell a tale of a medieval knight's quest.",
                "theme": "fantasy",
                "time_period": "medieval times"
            },
            {
                "prompt": "Write about a detective solving a mystery.",
                "theme": "mystery",
                "time_period": "contemporary"
            }
        ]
        
        # Write sample prompts to file
        with open(self.prompts_file, 'w') as f:
            for prompt in self.sample_prompts:
                f.write(json.dumps(prompt) + '\n')
        
        # Create test configuration
        self.config = PipelineConfig(
            generator_model="test-generator",
            evaluator_model="test-evaluator",
            prompts_file=self.prompts_file,
            output_dir=self.output_dir,
            generation=GenerationConfig(temperature=0.7, max_tokens=1000),
            evaluation=EvaluationConfig(criteria=["grammar", "engagement", "originality", "character"]),
            auto_load_models=True,
            cleanup_models=False,
            verbose=False
        )
        
        # Mock generated stories
        self.mock_generated_stories = [
            GeneratedStory(
                id=1,
                prompt=self.sample_prompts[0]["prompt"],
                story=(
                    "Title: Tin Harbor Heart\n\n"
                    "R2D2 repaired the harbor lights every morning before the ferries arrived. "
                    "When a storm cut the city off from the mainland, he stayed behind to keep the beacons burning. "
                    "By dawn the people understood that love had been in his choices long before he learned the word."
                ),
                model="test-generator",
                theme=self.sample_prompts[0]["theme"],
                time_period=self.sample_prompts[0]["time_period"],
                stats={"generation_time": 2.5, "tokens_per_second": 15.2, "total_tokens": 38},
                timestamp="2024-01-01T12:00:00"
            ),
            GeneratedStory(
                id=2,
                prompt=self.sample_prompts[1]["prompt"],
                story=(
                    "Title: The Last Mile of Snow\n\n"
                    "Sir Galahad crossed the ridge after sunset and saw the ruined chapel below him. "
                    "Inside, he found the relic guarded not by a beast but by the doubts he had carried from home. "
                    "He reached the altar at first light and returned with less pride and more courage."
                ),
                model="test-generator",
                theme=self.sample_prompts[1]["theme"],
                time_period=self.sample_prompts[1]["time_period"],
                stats={"generation_time": 3.1, "tokens_per_second": 12.8, "total_tokens": 40},
                timestamp="2024-01-01T12:01:00"
            ),
            GeneratedStory(
                id=3,
                prompt=self.sample_prompts[2]["prompt"],
                story=(
                    "Title: The Case of the Silent Vault\n\n"
                    "Detective Smith noticed the vault hinge before he listened to the widow's alibi. "
                    "A smear of lampblack on the brass told him the door had been opened from the inside. "
                    "By midnight he had the thief, the diamond, and the motive laid out beneath the station clock."
                ),
                model="test-generator",
                theme=self.sample_prompts[2]["theme"],
                time_period=self.sample_prompts[2]["time_period"],
                stats={"generation_time": 2.8, "tokens_per_second": 14.1, "total_tokens": 39},
                timestamp="2024-01-01T12:02:00"
            )
        ]
        
        # Mock evaluated stories
        self.mock_evaluated_stories = [
            EvaluatedStory(
                **story.to_dict(),
                scores={
                    "grammar": 4.0,
                    "engagement": 3.5,
                    "originality": 4.2,
                    "character": 3.8,
                    "total_score": 15.5
                },
                evaluator_model="test-evaluator",
                evaluation_timestamp="2024-01-01T12:05:00"
            ) for story in self.mock_generated_stories
        ]
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.test_dir)
    
    @patch('pipeline.model_manager.ModelManager.validate_backends')
    @patch('pipeline.model_manager.ModelManager.load_model_if_needed')
    @patch('pipeline.model_manager.ModelManager.switch_model')
    @patch('pipeline.story_generator.StoryGenerator.generate_single_story')
    @patch('pipeline.story_evaluator.StoryEvaluator.evaluate_single_story')
    def test_end_to_end_pipeline_execution(self, mock_evaluate, mock_generate,
                                         mock_switch, mock_load, mock_validate_backends):
        """Test complete end-to-end pipeline execution with mocked LM Studio calls"""
        
        # Setup mocks
        mock_validate_backends.return_value = []
        mock_load.return_value = True
        mock_switch.return_value = True
        
        # Mock story generation
        mock_generate.side_effect = self.mock_generated_stories
        
        # Mock story evaluation
        mock_evaluate.side_effect = self.mock_evaluated_stories
        
        # Create and run pipeline
        pipeline = StoryPipeline(self.config)
        results = pipeline.run_pipeline()
        
        # Verify results
        self.assertIsInstance(results, PipelineResults)
        self.assertEqual(results.total_stories, 3)
        self.assertEqual(results.successful_generations, 3)
        self.assertEqual(results.successful_evaluations, 3)
        self.assertGreater(results.execution_time, 0)
        
        # Verify output files were created
        self.assertIn('jsonl', results.output_files)
        self.assertIn('csv', results.output_files)
        
        # Verify files exist
        for file_path in results.output_files.values():
            self.assertTrue(Path(file_path).exists())
        
        # Verify model operations were called
        mock_validate_backends.assert_called_once()
        mock_load.assert_called()
        mock_switch.assert_called()
        
        # Verify generation and evaluation were called for each story
        self.assertEqual(mock_generate.call_count, 3)
        self.assertEqual(mock_evaluate.call_count, 3)
    
    def test_existing_prompts_file_compatibility(self):
        """Test pipeline with existing merged_story_prompts.jsonl file"""
        
        # Use the actual merged_story_prompts.jsonl file if it exists
        existing_prompts_file = "data/merged_story_prompts.jsonl"
        if not Path(existing_prompts_file).exists():
            self.skipTest("data/merged_story_prompts.jsonl not found")
        
        # Create config using existing file
        config = PipelineConfig(
            generator_model="test-generator",
            evaluator_model="test-evaluator", 
            prompts_file=existing_prompts_file,
            output_dir=self.output_dir,
            auto_load_models=True,
            cleanup_models=False
        )
        
        with patch.multiple(
            'pipeline.model_manager.ModelManager',
            validate_backends=Mock(return_value=[]),
            load_model_if_needed=Mock(return_value=True),
            switch_model=Mock(return_value=True)
        ):
            # Mock story generation and evaluation to avoid actual LM Studio calls
            with patch('pipeline.story_generator.StoryGenerator.generate_single_story') as mock_gen, \
                 patch('pipeline.story_evaluator.StoryEvaluator.evaluate_single_story') as mock_eval:
                
                # Setup mock returns
                mock_gen.side_effect = lambda prompt, config, model_key, story_id: GeneratedStory(
                    id=story_id,
                    prompt=prompt.prompt,
                    story=(
                        f"Title: Generated Story {story_id}\n\n"
                        "A traveler arrived before dawn and found the square already waiting for trouble. "
                        "They followed the sound of bells through empty streets and learned who had sent for them. "
                        "By dusk the town was changed, and so were they."
                    ),
                    model=model_key,
                    theme=prompt.theme,
                    time_period=prompt.time_period,
                    stats={"generation_time": 2.0, "tokens_per_second": 15.0},
                    timestamp="2024-01-01T12:00:00"
                )
                
                mock_eval.side_effect = lambda story_data, config, evaluator_model: EvaluatedStory(
                    **story_data,
                    scores={"grammar": 4.0, "engagement": 3.5, "originality": 4.0, "character": 3.8, "total_score": 15.3},
                    evaluator_model=evaluator_model,
                    evaluation_timestamp="2024-01-01T12:05:00"
                )
                
                # Create and run pipeline
                pipeline = StoryPipeline(config)
                
                # Load prompts to verify format compatibility
                prompts = pipeline._load_prompts()
                
                # Verify prompts were loaded correctly
                self.assertGreater(len(prompts), 0)
                
                # Verify each prompt has required fields
                for prompt in prompts:
                    self.assertIsInstance(prompt, StoryPrompt)
                    self.assertIsNotNone(prompt.prompt)
                    # Theme and time_period may be None for some prompts
    
    @patch('pipeline.model_manager.ModelManager.validate_backends')
    @patch('pipeline.model_manager.ModelManager.load_model_if_needed')
    @patch('pipeline.model_manager.ModelManager.switch_model')
    @patch('pipeline.story_generator.StoryGenerator.generate_single_story')
    @patch('pipeline.story_evaluator.StoryEvaluator.evaluate_single_story')
    def test_csv_output_compatibility(self, mock_evaluate, mock_generate, 
                                    mock_switch, mock_load, mock_validate_backends):
        """Test that CSV output is compatible with existing plot_model_comparisons.py script"""
        
        # Setup mocks
        mock_validate_backends.return_value = []
        mock_load.return_value = True
        mock_switch.return_value = True
        mock_generate.side_effect = self.mock_generated_stories
        mock_evaluate.side_effect = self.mock_evaluated_stories
        
        # Run pipeline
        pipeline = StoryPipeline(self.config)
        results = pipeline.run_pipeline()
        
        # Load the generated CSV
        csv_file = results.output_files['csv']
        df = pd.read_csv(csv_file)
        
        # Verify required columns exist (based on plot_model_comparisons.py expectations)
        required_columns = [
            'id', 'prompt', 'story', 'model', 'theme', 'time_period',
            'grammar', 'engagement', 'originality', 'character', 'total_score'
        ]
        
        for col in required_columns:
            self.assertIn(col, df.columns, f"Required column '{col}' missing from CSV output")
        
        # Verify data types and ranges
        self.assertEqual(len(df), 3)
        
        # Verify score columns are numeric and in valid range
        score_columns = ['grammar', 'engagement', 'originality', 'character', 'total_score']
        for col in score_columns:
            self.assertTrue(pd.api.types.is_numeric_dtype(df[col]), f"Column '{col}' should be numeric")
            if col != 'total_score':
                self.assertTrue(df[col].between(1, 5).all(), f"Column '{col}' should be between 1-5")
        
        # Verify model column contains expected values
        self.assertTrue((df['model'] == 'test-generator').all())
        
        # Verify theme and time_period are preserved
        expected_themes = [p["theme"] for p in self.sample_prompts]
        expected_periods = [p["time_period"] for p in self.sample_prompts]
        
        self.assertEqual(set(df['theme'].tolist()), set(expected_themes))
        self.assertEqual(set(df['time_period'].tolist()), set(expected_periods))
    
    @patch('pipeline.model_manager.ModelManager.validate_backends')
    @patch('pipeline.model_manager.ModelManager.load_model_if_needed')
    @patch('pipeline.model_manager.ModelManager.switch_model')
    @patch('pipeline.model_manager.ModelManager.cleanup_models')
    def test_model_switching_and_cleanup(self, mock_cleanup, mock_switch, mock_load, 
                                       mock_validate_backends):
        """Test model switching scenarios and resource cleanup functionality"""
        
        # Setup mocks
        mock_validate_backends.return_value = []
        mock_load.return_value = True
        mock_switch.return_value = True
        mock_cleanup.return_value = {"test-generator": True, "test-evaluator": True}
        
        # Enable cleanup in config
        self.config.cleanup_models = True
        
        # Mock generation and evaluation to avoid actual calls
        with patch('pipeline.story_generator.StoryGenerator.generate_single_story') as mock_gen, \
             patch('pipeline.story_evaluator.StoryEvaluator.evaluate_single_story') as mock_eval:
            
            mock_gen.side_effect = self.mock_generated_stories
            mock_eval.side_effect = self.mock_evaluated_stories
            
            # Run pipeline
            pipeline = StoryPipeline(self.config)
            results = pipeline.run_pipeline()
            
            # Verify model operations were called in correct sequence
            mock_validate_backends.assert_called_once()
            
            # Verify generator model was loaded
            mock_load.assert_called()
            
            # Verify model switching occurred (generator -> evaluator)
            mock_switch.assert_called_with(
                from_model="test-generator",
                to_model="test-evaluator",
                from_backend="generator",
                to_backend="evaluator"
            )
            
            # Verify cleanup was called
            mock_cleanup.assert_called_once()
            cleanup_call_args = mock_cleanup.call_args[0][0]
            self.assertIn("test-generator", cleanup_call_args)
            self.assertIn("test-evaluator", cleanup_call_args)
    
    @patch('pipeline.model_manager.ModelManager.validate_backends')
    def test_error_handling_and_recovery(self, mock_validate_backends):
        """Test graceful error handling and recovery during pipeline execution"""
        
        # Setup mocks
        mock_validate_backends.return_value = []
        
        # Mock partial failures in generation
        with patch('pipeline.model_manager.ModelManager.load_model_if_needed') as mock_load, \
             patch('pipeline.story_generator.StoryGenerator.generate_single_story') as mock_gen, \
             patch('pipeline.story_evaluator.StoryEvaluator.evaluate_single_story') as mock_eval:
            
            mock_load.return_value = True
            
            # Simulate one generation failure
            def mock_generation_with_failure(prompt, config, model_key, story_id):
                if story_id == 2:  # Fail the second story
                    from pipeline.story_generator import StoryGenerationError
                    raise StoryGenerationError("Simulated generation failure")
                return self.mock_generated_stories[story_id - 1]
            
            mock_gen.side_effect = mock_generation_with_failure
            
            # Mock successful evaluations for generated stories
            mock_eval.side_effect = lambda story_data, config, evaluator_model: EvaluatedStory(
                **story_data,
                scores={"grammar": 4.0, "engagement": 3.5, "originality": 4.0, "character": 3.8, "total_score": 15.3},
                evaluator_model=evaluator_model,
                evaluation_timestamp="2024-01-01T12:05:00"
            )
            
            # Run pipeline
            pipeline = StoryPipeline(self.config)
            results = pipeline.run_pipeline()
            
            # Verify pipeline completed despite errors
            self.assertEqual(results.total_stories, 3)
            self.assertEqual(results.successful_generations, 2)  # One failed
            self.assertGreater(len(results.error_summary), 0)  # Errors were recorded
            
            # Verify output files were still created
            self.assertIn('csv', results.output_files)
            self.assertTrue(Path(results.output_files['csv']).exists())


class TestBackwardCompatibility(unittest.TestCase):
    """Tests for backward compatibility with existing tools and data formats"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.test_dir = tempfile.mkdtemp()
        self.output_dir = os.path.join(self.test_dir, "output")
        
        # Create sample CSV data in the expected format
        self.sample_csv_data = [
            {
                'id': 1,
                'prompt': 'Test prompt 1',
                'story': 'Test story 1',
                'model': 'test-model-1',
                'theme': 'romance',
                'time_period': 'contemporary',
                'grammar': 4.0,
                'engagement': 3.5,
                'originality': 4.2,
                'character': 3.8,
                'total_score': 15.5,
                'summary': 'Good story overall'
            },
            {
                'id': 2,
                'prompt': 'Test prompt 2',
                'story': 'Test story 2',
                'model': 'test-model-2',
                'theme': 'mystery',
                'time_period': 'contemporary',
                'grammar': 3.8,
                'engagement': 4.1,
                'originality': 3.9,
                'character': 4.0,
                'total_score': 15.8,
                'summary': 'Engaging mystery'
            }
        ]
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.test_dir)
    
    def test_csv_format_compatibility_with_plotting_script(self):
        """Test that generated CSV format works with plot_model_comparisons.py"""
        
        # Create test CSV files in the expected format
        csv_files = []
        for i, model_data in enumerate([
            {'model': 'test-model-1', 'data': [self.sample_csv_data[0]]},
            {'model': 'test-model-2', 'data': [self.sample_csv_data[1]]}
        ]):
            csv_file = os.path.join(self.test_dir, f"evaluated_stories_{model_data['model']}.csv")
            
            # Write CSV with expected columns
            with open(csv_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self.sample_csv_data[0].keys())
                writer.writeheader()
                writer.writerows(model_data['data'])
            
            csv_files.append(csv_file)
        
        # Test that pandas can load and process the files (simulating plot_model_comparisons.py)
        try:
            # Load all CSVs (similar to plot_model_comparisons.py load_all_csvs function)
            dfs = []
            for csv_file in csv_files:
                model_name = Path(csv_file).stem.replace("evaluated_stories_", "")
                df = pd.read_csv(csv_file)
                df["model"] = model_name  # This is what the plotting script does
                dfs.append(df)
            
            combined_df = pd.concat(dfs, ignore_index=True)
            
            # Verify expected columns exist
            required_columns = ["grammar", "engagement", "originality", "character", "model"]
            for col in required_columns:
                self.assertIn(col, combined_df.columns)
            
            # Verify we can calculate averages (what the plotting script does)
            metrics = ["grammar", "engagement", "originality", "character"]
            avg_scores = combined_df.groupby("model")[metrics].mean()
            
            self.assertEqual(len(avg_scores), 2)  # Two models
            self.assertTrue(all(col in avg_scores.columns for col in metrics))
            
        except Exception as e:
            self.fail(f"CSV format compatibility test failed: {e}")
    
    def test_jsonl_prompt_format_compatibility(self):
        """Test that various JSONL prompt formats are handled correctly"""
        
        # Test different prompt formats that should be supported
        test_formats = [
            # Standard format with all fields
            {"prompt": "Write a story", "theme": "romance", "time_period": "contemporary"},
            
            # Minimal format (just prompt)
            {"prompt": "Tell a tale"},
            
            # Format with extra metadata
            {"prompt": "Create a story", "theme": "sci-fi", "time_period": "future", "extra_field": "ignored"},
            
            # Format with null/empty optional fields
            {"prompt": "Write something", "theme": None, "time_period": ""}
        ]
        
        # Create test JSONL file
        prompts_file = os.path.join(self.test_dir, "test_formats.jsonl")
        with open(prompts_file, 'w') as f:
            for prompt_data in test_formats:
                f.write(json.dumps(prompt_data) + '\n')
        
        # Test loading with StoryGenerator
        from pipeline.story_generator import StoryGenerator
        from pipeline.model_manager import ModelManager, RetryConfig
        
        retry_config = RetryConfig()
        model_manager = ModelManager(retry_config)
        generator = StoryGenerator(model_manager)
        
        try:
            prompts = generator.load_prompts_from_file(prompts_file)
            
            # Verify all prompts were loaded
            self.assertEqual(len(prompts), 4)
            
            # Verify each prompt has the required prompt field
            for prompt in prompts:
                self.assertIsNotNone(prompt.prompt)
                self.assertIsInstance(prompt.prompt, str)
                self.assertGreater(len(prompt.prompt), 0)
            
            # Verify optional fields are handled correctly
            self.assertEqual(prompts[0].theme, "romance")
            self.assertEqual(prompts[0].time_period, "contemporary")
            
            self.assertIsNone(prompts[1].theme)  # Missing theme
            self.assertIsNone(prompts[1].time_period)  # Missing time_period
            
            self.assertEqual(prompts[2].theme, "sci-fi")
            self.assertEqual(prompts[2].time_period, "future")
            
            # Null/empty fields should be handled gracefully
            self.assertIsNone(prompts[3].theme)
            self.assertEqual(prompts[3].time_period, "")
            
        except Exception as e:
            self.fail(f"JSONL format compatibility test failed: {e}")


if __name__ == '__main__':
    # Run tests with verbose output
    unittest.main(verbosity=2)
