# Story Pipeline Integration - Usage Guide

This guide provides comprehensive examples and documentation for using the Story Pipeline Integration system with different model combinations and parameter settings.

## Quick Start

### Basic Usage

```bash
# Minimal command with required parameters
python story_pipeline.py \
  --generator-model "llama-3.2-3b-instruct" \
  --evaluator-model "qwen2.5-7b-instruct" \
  --prompts story_prompts.jsonl
```

### Using Configuration Files

```bash
# Use predefined configuration
python story_pipeline.py --config config/creative_writing_config.json --prompts my_prompts.jsonl

# Override specific settings
python story_pipeline.py --config config/default_config.json --temperature 0.9 --verbose
```

## Configuration Examples

### 1. Creative Writing Setup

**Use Case**: Artistic writing, creative workshops, experimental fiction

```json
{
  "generator_model": "llama-3.2-3b-instruct",
  "evaluator_model": "qwen2.5-7b-instruct",
  "generation": {
    "temperature": 0.9,
    "max_tokens": 2500,
    "top_p": 0.95,
    "system_prompt": "You are an imaginative storyteller who creates vivid, emotionally engaging stories..."
  },
  "evaluation": {
    "criteria": ["creativity", "emotional_impact", "imagery", "originality"],
    "system_prompt": "You are a creative writing instructor who evaluates artistic merit..."
  }
}
```

**Command Line**:
```bash
python story_pipeline.py --config config/creative_writing_config.json --prompts creative_prompts.jsonl
```

### 2. Academic Research Setup

**Use Case**: Literary analysis, research studies, rigorous evaluation

```json
{
  "generator_model": "qwen2.5-14b-instruct",
  "evaluator_model": "llama-3.1-70b-instruct",
  "generation": {
    "temperature": 0.3,
    "max_tokens": 3000,
    "top_k": 20,
    "system_prompt": "You are a precise academic writer who creates well-structured narratives..."
  },
  "evaluation": {
    "criteria": ["grammar", "coherence", "structure", "character_consistency", "theme_development"],
    "temperature": 0.0,
    "system_prompt": "You are a rigorous academic evaluator who provides objective analysis..."
  }
}
```

**Command Line**:
```bash
python story_pipeline.py --config config/academic_research_config.json --log-level DEBUG --cleanup-models
```

### 3. Fast Prototyping Setup

**Use Case**: Quick testing, development, proof of concepts

```json
{
  "generator_model": "llama-3.2-1b-instruct",
  "evaluator_model": "llama-3.2-3b-instruct",
  "generation": {
    "temperature": 0.7,
    "max_tokens": 800,
    "system_prompt": "You are a quick story generator for testing purposes."
  },
  "evaluation": {
    "criteria": ["grammar", "coherence"],
    "max_tokens": 200,
    "system_prompt": "You are a basic evaluator for quick assessment."
  },
  "max_retries": 1,
  "log_level": "WARNING"
}
```

**Command Line**:
```bash
python story_pipeline.py --config config/fast_prototyping_config.json --no-progress
```

### 4. Comprehensive Analysis Setup

**Use Case**: Production analysis, detailed evaluations, research publications

```json
{
  "generator_model": "llama-3.1-70b-instruct",
  "evaluator_model": "qwen2.5-72b-instruct",
  "generation": {
    "temperature": 0.8,
    "max_tokens": 4000,
    "top_p": 0.92,
    "system_prompt": "You are a master storyteller who creates sophisticated, multi-layered narratives..."
  },
  "evaluation": {
    "criteria": ["grammar", "engagement", "originality", "character", "plot", "dialogue", "setting", "theme", "style", "pacing"],
    "temperature": 0.05,
    "max_tokens": 1500,
    "system_prompt": "You are a comprehensive literary analyst who evaluates across multiple dimensions..."
  }
}
```

**Command Line**:
```bash
python story_pipeline.py --config config/comprehensive_analysis_config.json --verbose
```

## Model Combinations

### Recommended Combinations

| Use Case | Generator | Evaluator | Notes |
|----------|-----------|-----------|-------|
| **Creative Writing** | llama-3.2-3b | qwen2.5-7b | Good balance of creativity and evaluation quality |
| **Academic Research** | qwen2.5-14b | llama-3.1-70b | Precise generation with rigorous evaluation |
| **Fast Prototyping** | llama-3.2-1b | llama-3.2-3b | Minimal resource usage for testing |
| **Production Analysis** | llama-3.1-70b | qwen2.5-72b | High-quality generation and comprehensive evaluation |
| **Balanced General Use** | llama-3.1-8b | llama-3.1-8b | Same model for consistency |

### Performance Considerations

- **Small Models (1B-3B)**: Fast, lower quality, good for testing
- **Medium Models (7B-14B)**: Balanced performance and quality
- **Large Models (70B+)**: High quality, slower, resource intensive

## Parameter Tuning Guide

### Generation Parameters

| Parameter | Low Value | High Value | Effect |
|-----------|-----------|------------|--------|
| **temperature** | 0.1-0.3 | 0.8-1.2 | Creativity vs consistency |
| **max_tokens** | 500-1000 | 3000-5000 | Story length |
| **top_p** | 0.7-0.8 | 0.95-1.0 | Vocabulary diversity |
| **top_k** | 10-30 | 50-100 | Token selection breadth |
| **repeat_penalty** | 1.0-1.05 | 1.1-1.2 | Repetition avoidance |

### Evaluation Parameters

| Parameter | Recommended | Notes |
|-----------|-------------|-------|
| **temperature** | 0.0-0.1 | Keep low for consistent scoring |
| **max_tokens** | 500-1500 | Depends on criteria complexity |
| **criteria** | 2-4 basic, 6-10 comprehensive | More criteria = longer evaluation time |

## Command Line Examples

### Basic Operations

```bash
# Simple generation and evaluation
python story_pipeline.py \
  --generator-model "llama-3.2-3b" \
  --evaluator-model "qwen2.5-7b" \
  --prompts prompts.jsonl

# With custom output directory
python story_pipeline.py \
  --config config/default_config.json \
  --prompts prompts.jsonl \
  --output-dir results/experiment_1
```

### Generation Customization

```bash
# High creativity settings
python story_pipeline.py \
  --generator-model "llama-3.1-8b" \
  --evaluator-model "qwen2.5-7b" \
  --prompts creative_prompts.jsonl \
  --temperature 0.9 \
  --max-tokens 2500 \
  --top-p 0.95 \
  --repeat-penalty 1.05

# Controlled, academic style
python story_pipeline.py \
  --generator-model "qwen2.5-14b" \
  --evaluator-model "llama-3.1-70b" \
  --prompts research_prompts.jsonl \
  --temperature 0.3 \
  --top-k 20 \
  --max-tokens 3000
```

### Evaluation Customization

```bash
# Basic quality check
python story_pipeline.py \
  --generator-model "llama-3.2-3b" \
  --evaluator-model "llama-3.2-3b" \
  --prompts test_prompts.jsonl \
  --criteria grammar coherence

# Comprehensive literary analysis
python story_pipeline.py \
  --generator-model "llama-3.1-70b" \
  --evaluator-model "qwen2.5-72b" \
  --prompts stories.jsonl \
  --criteria grammar engagement originality character plot dialogue setting theme style pacing
```

### Model Management

```bash
# Automatic model loading with cleanup
python story_pipeline.py \
  --config config/example_config.json \
  --cleanup-models \
  --max-retries 5

# Manual model management (models must be pre-loaded)
python story_pipeline.py \
  --generator-model "loaded-model" \
  --evaluator-model "loaded-model" \
  --prompts prompts.jsonl \
  --no-auto-load
```

### Debugging and Monitoring

```bash
# Verbose output with detailed logging
python story_pipeline.py \
  --config config/my_config.json \
  --verbose \
  --log-level DEBUG

# Quiet operation for batch processing
python story_pipeline.py \
  --config config/batch_config.json \
  --log-level ERROR \
  --no-progress
```

## Input Format

### Prompt File Format (JSONL)

```jsonl
{"prompt": "Write a story about a robot discovering emotions", "theme": "sci-fi", "time_period": "future"}
{"prompt": "Tell the tale of a young wizard's first spell", "theme": "fantasy", "time_period": "medieval"}
{"prompt": "A detective solves a mysterious case", "theme": "mystery", "time_period": "modern"}
```

### Required Fields
- `prompt`: The story prompt text (required)

### Optional Fields
- `theme`: Story theme/genre
- `time_period`: Historical setting
- `metadata`: Additional custom metadata

## Output Formats

### 1. JSONL Output (.jsonl)
Complete story data with all metadata:
```json
{
  "id": 1,
  "prompt": "Write a story about...",
  "story": "Once upon a time...",
  "model": "llama-3.2-3b",
  "theme": "fantasy",
  "scores": {
    "grammar": 4.2,
    "engagement": 3.8,
    "total_score": 4.0
  },
  "stats": {
    "generation_time": 2.3,
    "tokens_per_second": 45.2
  }
}
```

### 2. CSV Output (.csv)
Tabular format compatible with analysis tools:
```csv
id,prompt,story,model,theme,grammar,engagement,originality,character,total_score,summary,generation_time,tokens_per_second
1,"Write a story...","Once upon a time...","llama-3.2-3b","fantasy",4.2,3.8,4.1,3.9,4.0,"Well-written story with...",2.3,45.2
```

### 3. Summary Statistics (.json)
Comprehensive metrics and analysis:
```json
{
  "total_stories": 100,
  "successful_generations": 98,
  "successful_evaluations": 96,
  "success_rates": {
    "generation": 98.0,
    "evaluation": 96.0
  },
  "score_statistics": {
    "grammar": {"mean": 4.1, "std_dev": 0.3},
    "engagement": {"mean": 3.8, "std_dev": 0.5}
  },
  "generation_statistics": {
    "time": {"mean": 2.1, "total": 210.5},
    "tokens_per_second": {"mean": 42.3}
  }
}
```

## Testing and Validation

### Run Configuration Tests

```bash
# Test different model combinations and settings
python test_pipeline_configurations.py

# Run usage demonstration
python demo_pipeline_usage.py
```

### Validate Setup

```bash
# Check help and available options
python story_pipeline.py --help

# Test with minimal configuration
python story_pipeline.py \
  --generator-model "your-model" \
  --evaluator-model "your-model" \
  --prompts test_prompts.jsonl \
  --output-dir test_output \
  --verbose
```

## Quality Control Integration

The pipeline includes intelligent quality control that monitors evaluation reliability and automatically retries problematic evaluations.

### Basic Quality Control Setup

```bash
# Enable quality control with default settings
python story_pipeline.py \
  --config config/quality_control_examples.json \
  --config-key basic_quality_control \
  --prompts prompts.jsonl
```

### Quality Control Configuration Examples

#### Research-Grade Quality Control

For academic research requiring high reliability:

```json
{
  "evaluation": {
    "quality_control_config": {
      "enabled": true,
      "auto_adjust_parameters": true,
      "retry_policy": {
        "max_retries": 5,
        "retry_with_increased_tokens": true,
        "token_increase_factor": 2.0,
        "retry_delay": 2.0
      },
      "min_confidence_threshold": 0.85,
      "quality_reporting": true
    }
  }
}
```

#### Fast Prototyping Quality Control

For quick testing with minimal retries:

```json
{
  "evaluation": {
    "quality_control_config": {
      "enabled": true,
      "retry_policy": {
        "max_retries": 1,
        "retry_on_incomplete": true,
        "retry_on_unreliable": false
      },
      "min_confidence_threshold": 0.6,
      "quality_reporting": false
    }
  }
}
```

### Quality Control Command Line Usage

```bash
# Use predefined quality control configurations
python story_pipeline.py --config config/quality_control_examples.json --config-key advanced_quality_control

# Override quality control settings
python story_pipeline.py \
  --generator-model "llama-3.2-3b" \
  --evaluator-model "qwen2.5-7b" \
  --prompts prompts.jsonl \
  --evaluation-config '{"quality_control_config": {"enabled": true, "retry_policy": {"max_retries": 3}}}'

# Disable quality control for maximum speed
python story_pipeline.py \
  --config config/quality_control_examples.json \
  --config-key disabled_quality_control \
  --prompts prompts.jsonl
```

### Quality Monitoring and Reporting

Quality control provides detailed metrics about evaluation reliability:

```python
from pipeline.story_evaluator import StoryEvaluator

# After evaluation, access quality metrics
evaluator = StoryEvaluator(model_manager, eval_config)
results = evaluator.evaluate_stories(stories)

# Get quality statistics
quality_metrics = evaluator.quality_controller.metrics
print(f"Overall quality rate: {quality_metrics.get_quality_rate():.2%}")
print(f"Retry success rate: {quality_metrics.get_retry_success_rate():.2%}")

# Analyze quality trends
trends = quality_metrics.get_quality_trends()
print(f"Best performing models: {trends['best_performing_models']}")
print(f"Recommendations: {trends['recommendations']}")
```

### Quality Control Best Practices

1. **Start with Default Settings**: Use basic quality control initially
2. **Monitor Quality Reports**: Review quality metrics to identify issues
3. **Adjust Gradually**: Make incremental changes based on observed behavior
4. **Model-Specific Tuning**: Different models may need different settings
5. **Balance Speed vs Quality**: More retries improve quality but slow evaluation

### Quality Control Troubleshooting

**High Incomplete Rates**: Increase `max_tokens` or enable `retry_with_increased_tokens`
**Slow Performance**: Reduce `max_retries` or increase `min_confidence_threshold`
**Low Retry Success**: Review retry strategies and parameter adjustments

See [Quality Control Configuration Guide](QUALITY_CONTROL_CONFIGURATION.md) and [Quality Control Troubleshooting Guide](QUALITY_CONTROL_TROUBLESHOOTING.md) for detailed setup and troubleshooting.

## Troubleshooting

### Common Issues

1. **Model Not Found**
   - Ensure models are available in LM Studio
   - Check model names match exactly
   - Use `--verbose` for detailed error messages

2. **Connection Errors**
   - Verify LM Studio is running
   - Check LM Studio server is accessible
   - Try `--max-retries 5` for unstable connections

3. **Memory Issues**
   - Use smaller models for testing
   - Enable `--cleanup-models`
   - Reduce `--max-tokens`

4. **Slow Performance**
   - Use smaller models
   - Reduce evaluation criteria
   - Disable progress bars with `--no-progress`

### Performance Optimization

1. **For Speed**:
   - Use 1B-3B models
   - Reduce max_tokens
   - Minimize evaluation criteria
   - Set `max_retries=1`

2. **For Quality**:
   - Use 70B+ models
   - Increase max_tokens
   - Use comprehensive criteria
   - Set `temperature=0.0` for evaluation

3. **For Resource Management**:
   - Enable `cleanup_models`
   - Use `auto_load_models=false` if managing manually
   - Monitor with `verbose=true`

## Advanced Usage

### Programmatic Usage

```python
from config.pipeline_config import PipelineConfig, GenerationConfig, EvaluationConfig
from story_pipeline import StoryPipeline

# Create configuration
config = PipelineConfig(
    generator_model="llama-3.2-3b",
    evaluator_model="qwen2.5-7b",
    prompts_file="prompts.jsonl",
    generation=GenerationConfig(temperature=0.8),
    evaluation=EvaluationConfig(criteria=["grammar", "engagement"])
)

# Run pipeline
pipeline = StoryPipeline(config)
results = pipeline.run_pipeline()

# Access results
print(f"Generated {results.successful_generations} stories")
print(f"Average score: {results.statistics['score_statistics']['total']['mean']}")
```

### Batch Processing

```bash
# Process multiple prompt files
for file in prompts/*.jsonl; do
    python story_pipeline.py \
        --config config/batch_config.json \
        --prompts "$file" \
        --output-dir "results/$(basename "$file" .jsonl)" \
        --log-level WARNING
done
```

### Integration with Analysis Tools

The CSV output is compatible with existing analysis scripts:

```bash
# Generate results
python story_pipeline.py --config config/my_config.json --prompts prompts.jsonl

# Analyze with existing tools
python plot_model_comparisons.py output/results.csv
```

## Best Practices

1. **Start Small**: Test with 2-3 prompts before running large batches
2. **Use Configuration Files**: Easier to manage and reproduce experiments
3. **Monitor Resources**: Use `--verbose` and `--cleanup-models` for resource management
4. **Version Control**: Save configurations and track experiment parameters
5. **Validate Models**: Ensure models are loaded and accessible before large runs
6. **Backup Results**: Pipeline generates comprehensive logs and statistics

## Support

For issues and questions:
1. Check the troubleshooting section above
2. Run with `--verbose --log-level DEBUG` for detailed diagnostics
3. Review log files in the output directory
4. Test with minimal configurations first