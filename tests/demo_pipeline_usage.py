#!/usr/bin/env python3
"""
Demonstration script showing basic usage of FictionEval.

This script provides simple examples of how to use the benchmarking system programmatically
and via command-line interface with different configurations.
"""

import json
import os
import sys
import subprocess
from pathlib import Path

# Add the project root to the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.pipeline_config import PipelineConfig, GenerationConfig, EvaluationConfig


def create_demo_prompts():
    """Create a small set of demo prompts for testing."""
    demo_prompts = [
        {
            "prompt": "Write a short story about a cat who thinks it's a dog.",
            "theme": "humor",
            "time_period": "modern"
        },
        {
            "prompt": "Tell the story of a lighthouse keeper who receives mysterious signals.",
            "theme": "mystery",
            "time_period": "historical"
        }
    ]
    
    with open("demo_prompts.jsonl", 'w', encoding='utf-8') as f:
        for prompt in demo_prompts:
            f.write(json.dumps(prompt, ensure_ascii=False) + '\n')
    
    print("✅ Created demo_prompts.jsonl with 2 sample prompts")


def demo_programmatic_usage():
    """Demonstrate programmatic usage of the pipeline."""
    print("\n" + "="*60)
    print("🐍 PROGRAMMATIC USAGE DEMO")
    print("="*60)
    
    # Create configuration
    config = PipelineConfig(
        generator_model="llama-3.2-3b-instruct",
        evaluator_model="llama-3.2-3b-instruct",
        prompts_file="demo_prompts.jsonl",
        output_dir="demo_output",
        verbose=True,
        generation=GenerationConfig(
            temperature=0.8,
            max_tokens=1200,
            system_prompt="You are a creative storyteller who writes engaging short stories."
        ),
        evaluation=EvaluationConfig(
            criteria=["grammar", "engagement", "originality"],
            system_prompt="You are a story critic who evaluates writing quality."
        )
    )
    
    print("Configuration created:")
    print(f"  Generator: {config.generator_model}")
    print(f"  Evaluator: {config.evaluator_model}")
    print(f"  Temperature: {config.generation.temperature}")
    print(f"  Criteria: {config.evaluation.criteria}")
    
    # Note: We don't actually run the pipeline here to avoid requiring models
    print("\n📝 To run this configuration:")
    print("from story_pipeline import StoryPipeline")
    print("pipeline = StoryPipeline(config)")
    print("results = pipeline.run_pipeline()")


def demo_cli_usage():
    """Demonstrate command-line usage examples."""
    print("\n" + "="*60)
    print("💻 COMMAND-LINE USAGE DEMO")
    print("="*60)
    
    examples = [
        {
            "name": "Basic Usage",
            "command": [
                "python", "story_pipeline.py",
                "--generator-model", "llama-3.2-3b-instruct",
                "--evaluator-model", "llama-3.2-3b-instruct",
                "--prompts", "demo_prompts.jsonl",
                "--output-dir", "demo_results"
            ],
            "description": "Simple pipeline run with minimal parameters"
        },
        {
            "name": "Creative Writing",
            "command": [
                "python", "story_pipeline.py",
                "--generator-model", "llama-3.2-3b-instruct",
                "--evaluator-model", "qwen2.5-7b-instruct",
                "--prompts", "demo_prompts.jsonl",
                "--temperature", "0.9",
                "--max-tokens", "2000",
                "--criteria", "creativity", "originality", "engagement",
                "--verbose"
            ],
            "description": "High creativity setup with custom evaluation criteria"
        },
        {
            "name": "Using Configuration File",
            "command": [
                "python", "story_pipeline.py",
                "--config", "config/creative_writing_config.json",
                "--prompts", "demo_prompts.jsonl",
                "--output-dir", "creative_demo"
            ],
            "description": "Using predefined configuration with overrides"
        },
        {
            "name": "Academic Research",
            "command": [
                "python", "story_pipeline.py",
                "--config", "config/academic_research_config.json",
                "--prompts", "demo_prompts.jsonl",
                "--log-level", "DEBUG",
                "--cleanup-models"
            ],
            "description": "Research setup with comprehensive logging and cleanup"
        }
    ]
    
    for i, example in enumerate(examples, 1):
        print(f"\n{i}. {example['name']}")
        print(f"   {example['description']}")
        print(f"   Command:")
        command_str = " \\\n     ".join(example['command'])
        print(f"     {command_str}")


def demo_configuration_files():
    """Demonstrate different configuration file options."""
    print("\n" + "="*60)
    print("⚙️  CONFIGURATION FILES DEMO")
    print("="*60)
    
    config_files = [
        {
            "file": "config/creative_writing_config.json",
            "description": "High creativity settings for artistic writing",
            "use_case": "Creative writing workshops, artistic projects"
        },
        {
            "file": "config/academic_research_config.json", 
            "description": "Rigorous analysis with comprehensive evaluation",
            "use_case": "Academic research, literary analysis studies"
        },
        {
            "file": "config/fast_prototyping_config.json",
            "description": "Quick testing with minimal resource usage",
            "use_case": "Development testing, proof of concepts"
        },
        {
            "file": "config/comprehensive_analysis_config.json",
            "description": "Full-scale analysis with large models",
            "use_case": "Production analysis, detailed evaluations"
        }
    ]
    
    for config in config_files:
        print(f"\n📄 {config['file']}")
        print(f"   Description: {config['description']}")
        print(f"   Use Case: {config['use_case']}")
        
        if os.path.exists(config['file']):
            print(f"   Status: ✅ Available")
            
            # Show key settings
            try:
                with open(config['file'], 'r') as f:
                    data = json.load(f)
                print(f"   Generator: {data.get('generator_model', 'N/A')}")
                print(f"   Evaluator: {data.get('evaluator_model', 'N/A')}")
                print(f"   Temperature: {data.get('generation', {}).get('temperature', 'N/A')}")
                print(f"   Criteria: {len(data.get('evaluation', {}).get('criteria', []))} criteria")
            except Exception as e:
                print(f"   Error reading config: {e}")
        else:
            print(f"   Status: ❌ Not found")


def demo_output_formats():
    """Demonstrate the different output formats."""
    print("\n" + "="*60)
    print("📊 OUTPUT FORMATS DEMO")
    print("="*60)
    
    formats = [
        {
            "format": "JSONL (.jsonl)",
            "description": "Complete story data with all metadata",
            "use_case": "Data processing, further analysis, archival",
            "example": '{"id": 1, "prompt": "...", "story": "...", "scores": {...}, "stats": {...}}'
        },
        {
            "format": "CSV (.csv)",
            "description": "Tabular format compatible with existing analysis tools",
            "use_case": "Spreadsheet analysis, plotting, statistical analysis",
            "example": "id,prompt,story,model,grammar,engagement,total_score,..."
        },
        {
            "format": "Summary JSON (.json)",
            "description": "Comprehensive statistics and performance metrics",
            "use_case": "Performance monitoring, batch analysis summaries",
            "example": '{"total_stories": 100, "success_rates": {...}, "score_statistics": {...}}'
        },
        {
            "format": "Log Files (.log)",
            "description": "Detailed execution logs with timestamps",
            "use_case": "Debugging, performance analysis, audit trails",
            "example": "2024-01-01 12:00:00 - INFO - Generated story 1 in 2.3s"
        }
    ]
    
    for fmt in formats:
        print(f"\n📄 {fmt['format']}")
        print(f"   Description: {fmt['description']}")
        print(f"   Use Case: {fmt['use_case']}")
        print(f"   Example: {fmt['example']}")


def main():
    """Run the complete demonstration."""
    print("🎭 FictionEval - Usage Demonstration")
    print("=" * 80)
    print("This demo shows various ways to use the FictionEval benchmarking system.")
    print("Note: Actual benchmarking requires LM Studio with loaded models.")
    
    # Create demo files
    create_demo_prompts()
    
    # Run demonstrations
    demo_programmatic_usage()
    demo_cli_usage()
    demo_configuration_files()
    demo_output_formats()
    
    print("\n" + "="*80)
    print("🎉 DEMONSTRATION COMPLETE")
    print("="*80)
    print("Next steps:")
    print("1. Ensure LM Studio is running with your desired models")
    print("2. Try the command-line examples above with your models")
    print("3. Customize configuration files for your specific use case")
    print("4. Run the test script: python test_pipeline_configurations.py")
    print("5. Check the comprehensive help: python story_pipeline.py --help")
    
    # Cleanup
    if os.path.exists("demo_prompts.jsonl"):
        os.remove("demo_prompts.jsonl")
        print("\n🧹 Cleaned up demo files")


if __name__ == "__main__":
    main()