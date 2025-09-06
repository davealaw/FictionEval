#!/usr/bin/env python3
"""
Test script for the Story Pipeline Integration with different model combinations and parameter settings.

This script demonstrates various pipeline configurations and validates that the system
works correctly with different model combinations, parameter settings, and use cases.
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Any

# Add the project root to the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.pipeline_config import PipelineConfig, GenerationConfig, EvaluationConfig
from story_pipeline import StoryPipeline


def create_test_prompts(filename: str = "test_prompts.jsonl", count: int = 5) -> str:
    """
    Create a small set of test prompts for pipeline testing.
    
    Args:
        filename: Name of the output file
        count: Number of test prompts to create
        
    Returns:
        Path to the created prompts file
    """
    test_prompts = [
        {
            "prompt": "Write a short story about a robot who discovers emotions for the first time.",
            "theme": "sci-fi",
            "time_period": "future"
        },
        {
            "prompt": "Tell the story of a young wizard learning their first spell.",
            "theme": "fantasy",
            "time_period": "medieval"
        },
        {
            "prompt": "Write about a detective solving a mysterious case in a small town.",
            "theme": "mystery",
            "time_period": "modern"
        },
        {
            "prompt": "Create a story about two friends who find a treasure map.",
            "theme": "adventure",
            "time_period": "historical"
        },
        {
            "prompt": "Write a tale about a chef who can taste memories in food.",
            "theme": "magical_realism",
            "time_period": "contemporary"
        }
    ]
    
    # Only create the number of prompts requested
    selected_prompts = test_prompts[:count]
    
    with open(filename, 'w', encoding='utf-8') as f:
        for prompt in selected_prompts:
            f.write(json.dumps(prompt, ensure_ascii=False) + '\n')
    
    print(f"✅ Created {len(selected_prompts)} test prompts in {filename}")
    return filename


def run_configuration_test(config: PipelineConfig, test_name: str) -> Dict[str, Any]:
    """
    Test a specific pipeline configuration and return results.
    
    Args:
        config: Pipeline configuration to test
        test_name: Name of the test for logging
        
    Returns:
        Dictionary with test results and metrics
    """
    print(f"\n{'='*60}")
    print(f"🧪 TESTING: {test_name}")
    print(f"{'='*60}")
    print(f"Generator: {config.generator_model}")
    print(f"Evaluator: {config.evaluator_model}")
    print(f"Temperature: {config.generation.temperature}")
    print(f"Max Tokens: {config.generation.max_tokens}")
    print(f"Criteria: {config.evaluation.criteria}")
    print(f"Output Dir: {config.output_dir}")
    
    start_time = time.time()
    
    try:
        # Create pipeline and run
        pipeline = StoryPipeline(config)
        results = pipeline.run_pipeline()
        
        execution_time = time.time() - start_time
        
        # Collect test results
        test_results = {
            "test_name": test_name,
            "success": True,
            "execution_time": execution_time,
            "total_stories": results.total_stories,
            "successful_generations": results.successful_generations,
            "successful_evaluations": results.successful_evaluations,
            "output_files": results.output_files,
            "error_count": len(results.error_summary),
            "performance_metrics": results.performance_metrics,
            "config_summary": {
                "generator_model": config.generator_model,
                "evaluator_model": config.evaluator_model,
                "temperature": config.generation.temperature,
                "max_tokens": config.generation.max_tokens,
                "criteria_count": len(config.evaluation.criteria),
                "auto_load_models": config.auto_load_models,
                "cleanup_models": config.cleanup_models
            }
        }
        
        print(f"✅ Test completed successfully in {execution_time:.2f}s")
        print(f"📊 Results: {results.successful_generations}/{results.total_stories} generated, "
              f"{results.successful_evaluations}/{results.total_stories} evaluated")
        
        if results.error_summary:
            print(f"⚠️  {len(results.error_summary)} errors occurred")
        
        return test_results
        
    except Exception as e:
        execution_time = time.time() - start_time
        print(f"💥 Test failed after {execution_time:.2f}s: {e}")
        
        return {
            "test_name": test_name,
            "success": False,
            "execution_time": execution_time,
            "error": str(e),
            "config_summary": {
                "generator_model": config.generator_model,
                "evaluator_model": config.evaluator_model,
                "temperature": config.generation.temperature,
                "max_tokens": config.generation.max_tokens
            }
        }


def main():
    """Run comprehensive pipeline tests with different configurations."""
    print("🚀 Starting Story Pipeline Configuration Tests")
    print("=" * 80)
    
    # Create test prompts
    test_prompts_file = create_test_prompts("test_prompts.jsonl", count=3)
    
    # Define test configurations
    test_configs = []
    
    # Test 1: Basic Configuration
    test_configs.append({
        "name": "Basic Configuration",
        "config": PipelineConfig(
            generator_model="llama-3.2-3b-instruct",
            evaluator_model="llama-3.2-3b-instruct",
            prompts_file=test_prompts_file,
            output_dir="test_output/basic",
            auto_load_models=True,
            cleanup_models=False,
            verbose=False,
            generation=GenerationConfig(
                temperature=0.7,
                max_tokens=1000,
                system_prompt="You are a helpful storyteller who writes short, engaging stories."
            ),
            evaluation=EvaluationConfig(
                criteria=["grammar", "engagement"],
                system_prompt="You are a basic story evaluator."
            )
        )
    })
    
    # Test 2: Creative Configuration
    test_configs.append({
        "name": "Creative High-Temperature",
        "config": PipelineConfig(
            generator_model="llama-3.2-3b-instruct",
            evaluator_model="qwen2.5-7b-instruct",
            prompts_file=test_prompts_file,
            output_dir="test_output/creative",
            auto_load_models=True,
            cleanup_models=True,
            verbose=True,
            generation=GenerationConfig(
                temperature=0.9,
                max_tokens=1500,
                top_p=0.95,
                repeat_penalty=1.05,
                system_prompt="You are an imaginative storyteller who creates vivid, creative stories with unexpected twists."
            ),
            evaluation=EvaluationConfig(
                criteria=["creativity", "originality", "engagement", "imagery"],
                temperature=0.1,
                system_prompt="You are a creative writing instructor who evaluates stories for artistic merit."
            )
        )
    })
    
    # Test 3: Controlled Academic Configuration
    test_configs.append({
        "name": "Academic Controlled",
        "config": PipelineConfig(
            generator_model="qwen2.5-7b-instruct",
            evaluator_model="llama-3.1-8b-instruct",
            prompts_file=test_prompts_file,
            output_dir="test_output/academic",
            auto_load_models=True,
            cleanup_models=False,
            verbose=True,
            log_level="DEBUG",
            generation=GenerationConfig(
                temperature=0.3,
                max_tokens=2000,
                top_k=20,
                repeat_penalty=1.1,
                system_prompt="You are a precise academic writer who creates well-structured, coherent narratives."
            ),
            evaluation=EvaluationConfig(
                criteria=["grammar", "coherence", "structure", "character_consistency"],
                temperature=0.0,
                max_tokens=800,
                system_prompt="You are a rigorous academic evaluator who assesses technical writing quality."
            )
        )
    })
    
    # Test 4: Comprehensive Analysis
    test_configs.append({
        "name": "Comprehensive Analysis",
        "config": PipelineConfig(
            generator_model="llama-3.1-8b-instruct",
            evaluator_model="qwen2.5-7b-instruct",
            prompts_file=test_prompts_file,
            output_dir="test_output/comprehensive",
            auto_load_models=True,
            cleanup_models=True,
            verbose=False,
            generation=GenerationConfig(
                temperature=0.8,
                max_tokens=2500,
                top_p=0.92,
                system_prompt="You are a master storyteller who creates sophisticated, multi-layered narratives."
            ),
            evaluation=EvaluationConfig(
                criteria=["grammar", "engagement", "originality", "character", "plot", "dialogue", "setting"],
                temperature=0.05,
                max_tokens=1200,
                system_prompt="You are a comprehensive literary analyst who evaluates stories across multiple dimensions."
            )
        )
    })
    
    # Test 5: Fast Prototyping
    test_configs.append({
        "name": "Fast Prototyping",
        "config": PipelineConfig(
            generator_model="llama-3.2-1b-instruct",
            evaluator_model="llama-3.2-3b-instruct",
            prompts_file=test_prompts_file,
            output_dir="test_output/fast",
            auto_load_models=True,
            cleanup_models=True,
            verbose=False,
            log_level="WARNING",
            max_retries=1,
            generation=GenerationConfig(
                temperature=0.7,
                max_tokens=800,
                system_prompt="You are a quick story generator for testing purposes."
            ),
            evaluation=EvaluationConfig(
                criteria=["grammar", "coherence"],
                max_tokens=200,
                system_prompt="You are a basic evaluator for quick assessment."
            )
        )
    })
    
    # Run all tests
    test_results = []
    successful_tests = 0
    
    for test_config in test_configs:
        try:
            result = run_configuration_test(test_config["config"], test_config["name"])
            test_results.append(result)
            
            if result["success"]:
                successful_tests += 1
                
        except KeyboardInterrupt:
            print("\n⚠️  Testing interrupted by user")
            break
        except Exception as e:
            print(f"💥 Unexpected error in test '{test_config['name']}': {e}")
            test_results.append({
                "test_name": test_config["name"],
                "success": False,
                "error": f"Unexpected error: {e}"
            })
    
    # Generate summary report
    print(f"\n{'='*80}")
    print("📊 TEST SUMMARY REPORT")
    print(f"{'='*80}")
    print(f"Total Tests: {len(test_results)}")
    print(f"Successful: {successful_tests}")
    print(f"Failed: {len(test_results) - successful_tests}")
    print(f"Success Rate: {successful_tests / len(test_results) * 100:.1f}%")
    
    # Detailed results
    print(f"\n📋 DETAILED RESULTS:")
    for result in test_results:
        status = "✅ PASS" if result["success"] else "❌ FAIL"
        print(f"\n{status} {result['test_name']}")
        
        if result["success"]:
            print(f"  ⏱️  Execution Time: {result['execution_time']:.2f}s")
            print(f"  📝 Stories Generated: {result['successful_generations']}/{result['total_stories']}")
            print(f"  📊 Stories Evaluated: {result['successful_evaluations']}/{result['total_stories']}")
            print(f"  🤖 Models: {result['config_summary']['generator_model']} → {result['config_summary']['evaluator_model']}")
            print(f"  🌡️  Temperature: {result['config_summary']['temperature']}")
            print(f"  📏 Max Tokens: {result['config_summary']['max_tokens']}")
            
            if result.get("error_count", 0) > 0:
                print(f"  ⚠️  Errors: {result['error_count']}")
        else:
            print(f"  💥 Error: {result.get('error', 'Unknown error')}")
    
    # Performance analysis
    successful_results = [r for r in test_results if r["success"]]
    if successful_results:
        print(f"\n⚡ PERFORMANCE ANALYSIS:")
        execution_times = [r["execution_time"] for r in successful_results]
        print(f"  Average Execution Time: {sum(execution_times) / len(execution_times):.2f}s")
        print(f"  Fastest Test: {min(execution_times):.2f}s")
        print(f"  Slowest Test: {max(execution_times):.2f}s")
        
        # Model performance
        model_combinations = {}
        for result in successful_results:
            combo = f"{result['config_summary']['generator_model']} → {result['config_summary']['evaluator_model']}"
            if combo not in model_combinations:
                model_combinations[combo] = []
            model_combinations[combo].append(result["execution_time"])
        
        print(f"\n🤖 MODEL COMBINATION PERFORMANCE:")
        for combo, times in model_combinations.items():
            avg_time = sum(times) / len(times)
            print(f"  {combo}: {avg_time:.2f}s avg ({len(times)} tests)")
    
    # Save detailed results
    results_file = "test_output/configuration_test_results.json"
    os.makedirs("test_output", exist_ok=True)
    
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump({
            "summary": {
                "total_tests": len(test_results),
                "successful_tests": successful_tests,
                "failed_tests": len(test_results) - successful_tests,
                "success_rate": successful_tests / len(test_results) * 100,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            },
            "detailed_results": test_results
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Detailed results saved to: {results_file}")
    
    # Cleanup test prompts
    if os.path.exists(test_prompts_file):
        os.remove(test_prompts_file)
        print(f"🧹 Cleaned up test prompts file: {test_prompts_file}")
    
    print(f"\n🎉 Configuration testing completed!")
    
    # Exit with appropriate code
    if successful_tests == len(test_results):
        print("✅ All tests passed!")
        sys.exit(0)
    else:
        print(f"⚠️  {len(test_results) - successful_tests} tests failed")
        sys.exit(1)


if __name__ == "__main__":
    main()