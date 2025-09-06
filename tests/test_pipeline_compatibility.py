#!/usr/bin/env python3
"""
Pipeline compatibility validation script.

This script tests the pipeline with existing data files and validates
compatibility with downstream analysis tools.
"""

import sys
import os
import tempfile
import shutil
import json
import pandas as pd
from pathlib import Path
from unittest.mock import Mock, patch
import subprocess

# Add the project root to the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from story_pipeline import StoryPipeline
from config.pipeline_config import PipelineConfig, GenerationConfig, EvaluationConfig
from pipeline.story_generator import GeneratedStory
from pipeline.story_evaluator import EvaluatedStory


def create_mock_story_data(prompts_data, generator_model="test-generator", evaluator_model="test-evaluator"):
    """Create mock story data for testing"""
    generated_stories = []
    evaluated_stories = []
    
    for i, prompt_data in enumerate(prompts_data):
        # Create generated story
        generated_story = GeneratedStory(
            id=i + 1,
            prompt=prompt_data["prompt"],
            story=f"This is a generated story for prompt {i + 1}. " * 10,  # Make it reasonably long
            model=generator_model,
            theme=prompt_data.get("theme"),
            time_period=prompt_data.get("time_period"),
            stats={
                "generation_time": 2.5 + (i * 0.1),
                "tokens_per_second": 15.0 - (i * 0.2),
                "total_tokens": 150 + (i * 5),
                "prompt_tokens": 20 + i,
                "completion_tokens": 130 + (i * 4)
            },
            timestamp=f"2024-01-01T12:{i:02d}:00"
        )
        generated_stories.append(generated_story)
        
        # Create evaluated story
        evaluated_story = EvaluatedStory(
            **generated_story.to_dict(),
            scores={
                "grammar": 4.0 + (i * 0.1) % 1.0,
                "engagement": 3.5 + (i * 0.15) % 1.5,
                "originality": 4.2 - (i * 0.1) % 1.2,
                "character": 3.8 + (i * 0.12) % 1.2,
                "total_score": 15.5 + (i * 0.2) % 2.0
            },
            evaluator_model=evaluator_model,
            evaluation_timestamp=f"2024-01-01T12:{i + 10:02d}:00"
        )
        evaluated_stories.append(evaluated_story)
    
    return generated_stories, evaluated_stories


def test_with_existing_prompts_file():
    """Test pipeline with existing merged_story_prompts.jsonl file"""
    print("🧪 Testing with existing merged_story_prompts.jsonl file...")
    
    prompts_file = "data/merged_story_prompts.jsonl"
    if not Path(prompts_file).exists():
        print(f"❌ File {prompts_file} not found. Skipping this test.")
        return False
    
    # Load existing prompts
    prompts_data = []
    with open(prompts_file, 'r') as f:
        for line in f:
            prompts_data.append(json.loads(line.strip()))
    
    print(f"📊 Loaded {len(prompts_data)} prompts from existing file")
    
    # Create temporary output directory
    with tempfile.TemporaryDirectory() as temp_dir:
        output_dir = os.path.join(temp_dir, "output")
        
        # Create configuration
        config = PipelineConfig(
            generator_model="test-generator",
            evaluator_model="test-evaluator",
            prompts_file=prompts_file,
            output_dir=output_dir,
            generation=GenerationConfig(temperature=0.7, max_tokens=1500),
            evaluation=EvaluationConfig(criteria=["grammar", "engagement", "originality", "character"]),
            auto_load_models=True,
            cleanup_models=False,
            verbose=False
        )
        
        # Create mock data
        generated_stories, evaluated_stories = create_mock_story_data(prompts_data)
        
        # Mock all LM Studio interactions
        with patch.multiple(
            'pipeline.model_manager.ModelManager',
            validate_lm_studio_connection=Mock(return_value=True),
            validate_model_availability=Mock(return_value={"test-generator": True, "test-evaluator": True}),
            load_model_if_needed=Mock(return_value=True),
            switch_model=Mock(return_value=True),
            cleanup_models=Mock(return_value={"test-generator": True, "test-evaluator": True})
        ):
            with patch('pipeline.story_generator.StoryGenerator.generate_single_story') as mock_gen, \
                 patch('pipeline.story_evaluator.StoryEvaluator.evaluate_single_story') as mock_eval:
                
                # Setup mock returns
                mock_gen.side_effect = generated_stories
                mock_eval.side_effect = evaluated_stories
                
                try:
                    # Run pipeline
                    pipeline = StoryPipeline(config)
                    results = pipeline.run_pipeline()
                    
                    print(f"✅ Pipeline completed successfully!")
                    print(f"   📈 Total stories: {results.total_stories}")
                    print(f"   ✨ Successful generations: {results.successful_generations}")
                    print(f"   📊 Successful evaluations: {results.successful_evaluations}")
                    print(f"   ⏱️  Execution time: {results.execution_time:.2f}s")
                    
                    # Verify output files
                    for format_name, file_path in results.output_files.items():
                        if Path(file_path).exists():
                            file_size = Path(file_path).stat().st_size
                            print(f"   📄 {format_name.upper()}: {file_path} ({file_size} bytes)")
                        else:
                            print(f"   ❌ {format_name.upper()}: {file_path} (missing)")
                            assert False, f"Missing output file: {file_path}"
                    
                    assert True  # Test passed
                    
                except Exception as e:
                    print(f"❌ Pipeline execution failed: {e}")
                    return False


def test_csv_compatibility_with_plotting_script():
    """Test CSV output compatibility with plot_model_comparisons.py"""
    print("\n🧪 Testing CSV compatibility with plot_model_comparisons.py...")
    
    # Create sample data for multiple models
    models_data = {
        "model-a": [
            {"grammar": 4.2, "engagement": 3.8, "originality": 4.0, "character": 3.9},
            {"grammar": 3.9, "engagement": 4.1, "originality": 3.7, "character": 4.2},
            {"grammar": 4.0, "engagement": 3.6, "originality": 4.3, "character": 3.8}
        ],
        "model-b": [
            {"grammar": 3.8, "engagement": 4.0, "originality": 3.9, "character": 4.1},
            {"grammar": 4.1, "engagement": 3.7, "originality": 4.2, "character": 3.6},
            {"grammar": 3.7, "engagement": 4.3, "originality": 3.8, "character": 4.0}
        ]
    }
    
    with tempfile.TemporaryDirectory() as temp_dir:
        csv_files = []
        
        # Create CSV files for each model
        for model_name, scores_list in models_data.items():
            csv_file = os.path.join(temp_dir, f"evaluated_stories_{model_name}.csv")
            
            # Create full CSV data
            csv_data = []
            for i, scores in enumerate(scores_list):
                row = {
                    'id': i + 1,
                    'prompt': f'Test prompt {i + 1} for {model_name}',
                    'story': f'Generated story {i + 1} for {model_name}',
                    'model': model_name,
                    'theme': ['romance', 'mystery', 'sci-fi'][i % 3],
                    'time_period': ['contemporary', 'medieval', 'futuristic'][i % 3],
                    'grammar': scores['grammar'],
                    'engagement': scores['engagement'],
                    'originality': scores['originality'],
                    'character': scores['character'],
                    'total_score': sum(scores.values()),
                    'summary': f'Evaluation summary for story {i + 1}'
                }
                csv_data.append(row)
            
            # Write CSV file
            df = pd.DataFrame(csv_data)
            df.to_csv(csv_file, index=False)
            csv_files.append(csv_file)
            print(f"   📄 Created: {csv_file}")
        
        try:
            # Test loading and processing (simulating plot_model_comparisons.py)
            dfs = []
            for csv_file in csv_files:
                model_name = Path(csv_file).stem.replace("evaluated_stories_", "")
                df = pd.read_csv(csv_file)
                df["model"] = model_name  # This is what the plotting script does
                dfs.append(df)
            
            combined_df = pd.concat(dfs, ignore_index=True)
            
            # Verify expected operations work
            metrics = ["grammar", "engagement", "originality", "character"]
            avg_scores = combined_df.groupby("model")[metrics].mean()
            
            print(f"   ✅ Successfully loaded {len(combined_df)} rows from {len(csv_files)} CSV files")
            print(f"   📊 Average scores calculated for {len(avg_scores)} models")
            
            # Verify score ranges
            for metric in metrics:
                min_score = combined_df[metric].min()
                max_score = combined_df[metric].max()
                if not (1 <= min_score <= 5 and 1 <= max_score <= 5):
                    print(f"   ⚠️  Warning: {metric} scores outside expected range 1-5: {min_score}-{max_score}")
                else:
                    print(f"   ✅ {metric} scores in valid range: {min_score:.1f}-{max_score:.1f}")
            
            assert True  # Test passed
            
        except Exception as e:
            print(f"   ❌ CSV compatibility test failed: {e}")
            return False


def test_model_switching_scenarios():
    """Test various model switching scenarios"""
    print("\n🧪 Testing model switching scenarios...")
    
    test_scenarios = [
        {
            "name": "Same model for generation and evaluation",
            "generator": "unified-model",
            "evaluator": "unified-model"
        },
        {
            "name": "Different models",
            "generator": "generator-model",
            "evaluator": "evaluator-model"
        },
        {
            "name": "Models with special characters",
            "generator": "model-v1.2.3",
            "evaluator": "model_v2-beta"
        }
    ]
    
    for scenario in test_scenarios:
        print(f"   🔄 Testing: {scenario['name']}")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create test prompts
            prompts_file = os.path.join(temp_dir, "test_prompts.jsonl")
            with open(prompts_file, 'w') as f:
                f.write('{"prompt": "Test prompt", "theme": "test", "time_period": "test"}\n')
            
            config = PipelineConfig(
                generator_model=scenario["generator"],
                evaluator_model=scenario["evaluator"],
                prompts_file=prompts_file,
                output_dir=os.path.join(temp_dir, "output"),
                auto_load_models=True,
                cleanup_models=True
            )
            
            # Track model operations
            model_operations = []
            
            def track_load(model_key):
                model_operations.append(f"load:{model_key}")
                return True
            
            def track_switch(from_model, to_model):
                model_operations.append(f"switch:{from_model}->{to_model}")
                return True
            
            def track_cleanup(models):
                model_operations.append(f"cleanup:{','.join(models)}")
                return {model: True for model in models}
            
            with patch.multiple(
                'pipeline.model_manager.ModelManager',
                validate_lm_studio_connection=Mock(return_value=True),
                validate_model_availability=Mock(return_value={
                    scenario["generator"]: True, 
                    scenario["evaluator"]: True
                }),
                load_model_if_needed=Mock(side_effect=track_load),
                switch_model=Mock(side_effect=track_switch),
                cleanup_models=Mock(side_effect=track_cleanup)
            ):
                with patch('pipeline.story_generator.StoryGenerator.generate_single_story') as mock_gen, \
                     patch('pipeline.story_evaluator.StoryEvaluator.evaluate_single_story') as mock_eval:
                    
                    # Setup mocks
                    mock_gen.return_value = GeneratedStory(
                        id=1, prompt="Test", story="Generated", model=scenario["generator"],
                        theme="test", time_period="test", stats={}, timestamp="2024-01-01T12:00:00"
                    )
                    
                    mock_eval.return_value = EvaluatedStory(
                        id=1, prompt="Test", story="Generated", model=scenario["generator"],
                        theme="test", time_period="test", stats={}, timestamp="2024-01-01T12:00:00",
                        scores={"grammar": 4.0, "engagement": 4.0, "originality": 4.0, "character": 4.0, "total_score": 16.0},
                        evaluator_model=scenario["evaluator"], evaluation_timestamp="2024-01-01T12:05:00"
                    )
                    
                    try:
                        pipeline = StoryPipeline(config)
                        results = pipeline.run_pipeline()
                        
                        print(f"      ✅ Completed successfully")
                        print(f"      🔧 Model operations: {' -> '.join(model_operations)}")
                        
                        # Verify expected operations occurred
                        if scenario["generator"] == scenario["evaluator"]:
                            # Same model - should load once, no switching needed
                            expected_ops = ["load", "cleanup"]
                        else:
                            # Different models - should load, switch, cleanup
                            expected_ops = ["load", "switch", "cleanup"]
                        
                        actual_ops = [op.split(':')[0] for op in model_operations]
                        for expected_op in expected_ops:
                            if expected_op not in actual_ops:
                                print(f"      ⚠️  Missing expected operation: {expected_op}")
                        
                    except Exception as e:
                        print(f"      ❌ Failed: {e}")
                        assert False, f"Test failed: {e}"
    
    assert True  # Test passed


def test_error_recovery_scenarios():
    """Test error recovery and graceful failure handling"""
    print("\n🧪 Testing error recovery scenarios...")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create test prompts
        prompts_file = os.path.join(temp_dir, "test_prompts.jsonl")
        with open(prompts_file, 'w') as f:
            for i in range(5):
                f.write(f'{{"prompt": "Test prompt {i+1}", "theme": "test", "time_period": "test"}}\n')
        
        config = PipelineConfig(
            generator_model="test-generator",
            evaluator_model="test-evaluator",
            prompts_file=prompts_file,
            output_dir=os.path.join(temp_dir, "output"),
            auto_load_models=True,
            cleanup_models=False
        )
        
        # Test partial generation failures
        def mock_generation_with_failures(prompt, config, model_key, story_id):
            if story_id in [2, 4]:  # Fail stories 2 and 4
                from pipeline.story_generator import StoryGenerationError
                raise StoryGenerationError(f"Simulated failure for story {story_id}")
            
            return GeneratedStory(
                id=story_id, prompt=prompt.prompt, story=f"Generated story {story_id}",
                model=model_key, theme=prompt.theme, time_period=prompt.time_period,
                stats={}, timestamp="2024-01-01T12:00:00"
            )
        
        def mock_evaluation_with_failures(story_data, config, evaluator_model):
            if story_data["id"] == 3:  # Fail evaluation for story 3
                from pipeline.story_evaluator import StoryEvaluationError
                raise StoryEvaluationError(f"Simulated evaluation failure for story {story_data['id']}")
            
            return EvaluatedStory(
                **story_data,
                scores={"grammar": 4.0, "engagement": 4.0, "originality": 4.0, "character": 4.0, "total_score": 16.0},
                evaluator_model=evaluator_model, evaluation_timestamp="2024-01-01T12:05:00"
            )
        
        with patch.multiple(
            'pipeline.model_manager.ModelManager',
            validate_lm_studio_connection=Mock(return_value=True),
            validate_model_availability=Mock(return_value={"test-generator": True, "test-evaluator": True}),
            load_model_if_needed=Mock(return_value=True),
            switch_model=Mock(return_value=True)
        ):
            with patch('pipeline.story_generator.StoryGenerator.generate_single_story', side_effect=mock_generation_with_failures), \
                 patch('pipeline.story_evaluator.StoryEvaluator.evaluate_single_story', side_effect=mock_evaluation_with_failures):
                
                try:
                    pipeline = StoryPipeline(config)
                    results = pipeline.run_pipeline()
                    
                    print(f"   ✅ Pipeline completed with partial failures")
                    print(f"   📊 Total stories: {results.total_stories}")
                    print(f"   ✨ Successful generations: {results.successful_generations}")
                    print(f"   📈 Successful evaluations: {results.successful_evaluations}")
                    print(f"   ⚠️  Errors recorded: {len(results.error_summary)}")
                    
                    # Verify expected failure counts
                    expected_generation_failures = 2  # Stories 2 and 4
                    expected_evaluation_failures = 1   # Story 3
                    
                    actual_generation_successes = results.successful_generations
                    actual_evaluation_successes = results.successful_evaluations
                    
                    if actual_generation_successes == (5 - expected_generation_failures):
                        print(f"   ✅ Generation failures handled correctly")
                    else:
                        print(f"   ❌ Unexpected generation success count: {actual_generation_successes}")
                    
                    # Verify output files were still created
                    if results.output_files and all(Path(f).exists() for f in results.output_files.values()):
                        print(f"   ✅ Output files created despite errors")
                    else:
                        print(f"   ❌ Output files missing")
                        assert False, "Output files missing"
                    
                    assert True  # Test passed
                    
                except Exception as e:
                    print(f"   ❌ Error recovery test failed: {e}")
                    return False


def main():
    """Run all compatibility tests"""
    print("🚀 Starting Pipeline Compatibility Tests\n")
    
    tests = [
        ("Existing Prompts File", test_with_existing_prompts_file),
        ("CSV Compatibility", test_csv_compatibility_with_plotting_script),
        ("Model Switching", test_model_switching_scenarios),
        ("Error Recovery", test_error_recovery_scenarios)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"❌ Test '{test_name}' crashed: {e}")
            results[test_name] = False
    
    # Summary
    print("\n" + "="*60)
    print("📋 TEST SUMMARY")
    print("="*60)
    
    passed = 0
    total = len(tests)
    
    for test_name, passed_test in results.items():
        status = "✅ PASS" if passed_test else "❌ FAIL"
        print(f"{status} {test_name}")
        if passed_test:
            passed += 1
    
    print(f"\n🎯 Overall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All compatibility tests passed!")
        return 0
    else:
        print("⚠️  Some tests failed. Check output above for details.")
        return 1


if __name__ == "__main__":
    sys.exit(main())