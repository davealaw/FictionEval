# Quality Control Configuration Guide

This guide explains how to configure quality control settings in the FictionEval evaluation system.

## Overview

Quality control enhances evaluation reliability by analyzing `stop_reason` information from model responses to detect incomplete or unreliable evaluations and implement automatic retry logic.

## Configuration Structure

Quality control is configured through the `quality_control_config` field in `EvaluationConfig`:

```json
{
  "evaluation": {
    "temperature": 0.0,
    "max_tokens": 512,
    "criteria": ["grammar", "engagement", "originality"],
    "quality_control_config": {
      "enabled": true,
      "stop_reason_thresholds": {
        "length": 0.8,
        "error": 0.9,
        "stop": 0.1
      },
      "retry_policy": {
        "max_retries": 2,
        "retry_on_incomplete": true,
        "retry_on_unreliable": true,
        "retry_with_increased_tokens": true,
        "token_increase_factor": 1.5,
        "retry_delay": 1.0,
        "temperature_adjustment": -0.1
      },
      "auto_adjust_parameters": false,
      "quality_reporting": true,
      "min_confidence_threshold": 0.7
    }
  }
}
```

## Configuration Options

### Main Settings

- **`enabled`** (bool): Enable/disable quality control system
- **`auto_adjust_parameters`** (bool): Automatically adjust parameters based on quality issues
- **`quality_reporting`** (bool): Include quality metrics in evaluation reports
- **`min_confidence_threshold`** (float, 0.0-1.0): Minimum confidence score for accepting evaluations

### Stop Reason Thresholds

Configure concern levels for different stop reasons:

- **`length`/`max_tokens`**: Evaluation truncated due to token limits (default: 0.8)
- **`error`/`timeout`**: Evaluation failed due to errors (default: 0.9)
- **`stop`/`eos`**: Natural completion (default: 0.1)

Higher values indicate higher concern levels.

### Retry Policy

- **`max_retries`** (int): Maximum number of retry attempts (default: 2)
- **`retry_on_incomplete`** (bool): Retry evaluations flagged as incomplete (default: true)
- **`retry_on_unreliable`** (bool): Retry evaluations flagged as unreliable (default: true)
- **`retry_with_increased_tokens`** (bool): Increase token limit on retry (default: true)
- **`token_increase_factor`** (float): Factor to multiply max_tokens on retry (default: 1.5)
- **`retry_delay`** (float): Delay between retry attempts in seconds (default: 1.0)
- **`temperature_adjustment`** (float): Temperature adjustment for retries (default: -0.1)

## Configuration Examples

### Basic Quality Control

Minimal configuration with sensible defaults:

```json
{
  "evaluation": {
    "quality_control_config": {
      "enabled": true,
      "min_confidence_threshold": 0.7,
      "retry_policy": {
        "max_retries": 2
      }
    }
  }
}
```

### Conservative Configuration

Minimal retries, high confidence requirements:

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
      "min_confidence_threshold": 0.9
    }
  }
}
```

### Aggressive Configuration

Maximum retries with parameter auto-adjustment:

```json
{
  "evaluation": {
    "quality_control_config": {
      "enabled": true,
      "auto_adjust_parameters": true,
      "retry_policy": {
        "max_retries": 5,
        "token_increase_factor": 2.0,
        "temperature_adjustment": -0.2
      },
      "min_confidence_threshold": 0.6
    }
  }
}
```

### Disabled Quality Control

Completely disable quality control:

```json
{
  "evaluation": {
    "quality_control_config": false
  }
}
```

## Using Quality Control

### Command Line Usage

```bash
# Use predefined quality control configuration
python story_pipeline.py --config config/quality_control_examples.json --prompts data/story_prompts.jsonl

# Use specific quality control preset
python story_pipeline.py \
  --config config/quality_control_examples.json \
  --config-key advanced_quality_control \
  --prompts data/story_prompts.jsonl

# Override quality control settings via CLI
python story_pipeline.py \
  --generator-model "llama-3.2-3b" \
  --evaluator-model "qwen2.5-7b" \
  --prompts data/story_prompts.jsonl \
  --evaluation-config '{"quality_control_config": {"enabled": true, "retry_policy": {"max_retries": 3}}}'
```

### In Python Code

```python
from config.pipeline_config import EvaluationConfig, PipelineConfig
from pipeline.quality_control import QualityControlConfig, RetryPolicy

# Create detailed quality control configuration
retry_policy = RetryPolicy(
    max_retries=3,
    retry_on_incomplete=True,
    retry_on_unreliable=True,
    retry_with_increased_tokens=True,
    token_increase_factor=1.5,
    retry_delay=1.0
)

quality_config = QualityControlConfig(
    enabled=True,
    retry_policy=retry_policy,
    min_confidence_threshold=0.8,
    auto_adjust_parameters=True
)

# Create evaluation config with quality control
eval_config = EvaluationConfig(
    temperature=0.0,
    max_tokens=512,
    criteria=["grammar", "engagement", "originality"],
    quality_control_config=quality_config.to_dict()
)

# Use in pipeline config
pipeline_config = PipelineConfig(
    generator_model="llama-3.2-3b",
    evaluator_model="qwen2.5-7b",
    prompts_file="prompts.jsonl",
    evaluation=eval_config
)
```

### From Configuration Files

Load configuration from JSON file:

```python
from config.pipeline_config import PipelineConfig

# Load configuration with quality control
config = PipelineConfig.from_file("config/quality_control_examples.json")
print(f"Quality control enabled: {config.evaluation.quality_control_config is not False}")

# Access quality control settings
qc_config = config.evaluation.quality_control_config
if qc_config:
    print(f"Max retries: {qc_config.get('retry_policy', {}).get('max_retries', 0)}")
    print(f"Min confidence: {qc_config.get('min_confidence_threshold', 0.7)}")
```

### Monitoring Quality During Evaluation

```python
from pipeline.story_evaluator import StoryEvaluator
from pipeline.quality_control import QualityController

# Create evaluator with quality control
evaluator = StoryEvaluator(model_manager, eval_config)

# Access quality controller for monitoring
quality_controller = evaluator.quality_controller

# Evaluate stories and monitor quality
results = evaluator.evaluate_stories(stories)

# Get quality metrics
metrics = quality_controller.metrics
print(f"Overall quality rate: {metrics.get_quality_rate():.2%}")
print(f"Retry success rate: {metrics.get_retry_success_rate():.2%}")

# Get detailed quality analysis
quality_trends = metrics.get_quality_trends()
print(f"Best performing models: {quality_trends['best_performing_models']}")
print(f"Common issues: {quality_trends['common_issues']}")
```

### Custom Quality Analysis

```python
from pipeline.quality_control import StopReasonAnalyzer, QualityMetrics

# Create custom analyzer with additional stop reason mappings
custom_mappings = {
    'complete': ['custom_stop', 'model_finished'],
    'incomplete': ['custom_limit', 'model_truncated']
}

analyzer = StopReasonAnalyzer(custom_mappings)

# Analyze individual responses
quality_result = analyzer.create_quality_result(
    stop_reason="length",
    response="{'grammar': 4.2, 'engagement':",  # Truncated response
    expected_criteria=["grammar", "engagement", "originality"],
    config=quality_config
)

print(f"Quality category: {quality_result.category}")
print(f"Confidence: {quality_result.confidence_score:.2f}")
print(f"Issues: {quality_result.issues}")
print(f"Recommendations: {quality_result.recommendations}")
```

## Quality Control Behavior

### Stop Reason Categories

- **Complete**: `stop`, `eos`, `end_of_text` - Natural completion
- **Incomplete**: `length`, `max_tokens` - Truncated due to limits
- **Unreliable**: `error`, `timeout`, `interrupted` - Failed evaluation
- **Unknown**: Unrecognized stop reasons

### Retry Logic

1. Evaluation completes with stop reason
2. Quality controller analyzes stop reason and response content
3. If quality issues detected and retries available:
   - Adjust parameters (increase tokens, modify temperature)
   - Wait for retry delay
   - Retry evaluation with adjusted parameters
4. Continue until quality acceptable or max retries reached

### Quality Metrics

Quality control tracks:
- Stop reason distribution
- Quality category percentages
- Retry success rates
- Model-specific quality statistics
- Systematic quality issues

## Validation

The configuration system validates all quality control parameters:

- Thresholds must be between 0.0 and 1.0
- Retry counts must be non-negative integers
- Token increase factors must be positive
- Boolean flags must be actual booleans

Invalid configurations will raise `ValueError` with descriptive messages.

## Best Practices

1. **Start with defaults**: Use default quality control settings initially
2. **Monitor metrics**: Review quality reports to identify issues
3. **Adjust gradually**: Make incremental changes based on observed behavior
4. **Model-specific tuning**: Different models may need different settings
5. **Balance retries**: Too many retries can slow evaluation significantly
6. **Test configurations**: Validate settings with small batches first

## Troubleshooting

### High Incomplete Rates

**Symptoms**: Many evaluations flagged as incomplete, frequent "length" or "max_tokens" stop reasons

**Solutions**:
- Increase `max_tokens` in evaluation config (try doubling the current value)
- Lower `stop_reason_thresholds.length` to be less sensitive (e.g., from 0.8 to 0.6)
- Enable `retry_with_increased_tokens` with higher `token_increase_factor`
- Simplify evaluation prompts to require shorter responses
- Consider using models with larger context windows

**Example Fix**:
```json
{
  "evaluation": {
    "max_tokens": 1024,  // Increased from 512
    "quality_control_config": {
      "stop_reason_thresholds": {
        "length": 0.6  // Reduced sensitivity
      },
      "retry_policy": {
        "token_increase_factor": 2.0  // More aggressive increase
      }
    }
  }
}
```

### High Unreliable Rates

**Symptoms**: Many evaluations flagged as unreliable, frequent "error" or "timeout" stop reasons

**Solutions**:
- Check model stability and LM Studio connection
- Increase `retry_delay` to allow model recovery time
- Review model-specific issues in quality reports
- Verify model is properly loaded and not overloaded
- Check system resources (CPU, memory, GPU)
- Consider using more stable models for evaluation

**Example Fix**:
```json
{
  "quality_control_config": {
    "retry_policy": {
      "retry_delay": 3.0,  // Increased delay
      "max_retries": 1,    // Fewer retries for errors
      "retry_on_unreliable": false  // Skip retries for errors
    }
  }
}
```

### Slow Evaluation Performance

**Symptoms**: Evaluations taking much longer than expected due to retries

**Solutions**:
- Reduce `max_retries` to limit retry attempts
- Increase `min_confidence_threshold` to accept more evaluations
- Disable retries for certain categories that are less critical
- Use faster models for evaluation
- Optimize retry strategies to be less aggressive

**Example Fix**:
```json
{
  "quality_control_config": {
    "retry_policy": {
      "max_retries": 1,  // Reduced retries
      "retry_on_incomplete": true,
      "retry_on_unreliable": false  // Skip unreliable retries
    },
    "min_confidence_threshold": 0.6  // Lower threshold
  }
}
```

### No Quality Improvement from Retries

**Symptoms**: Retries not improving evaluation quality, low retry success rate

**Solutions**:
- Review retry strategies and parameter adjustments
- Check if parameter adjustments are effective for your models
- Consider model-specific configurations
- Analyze quality reports to identify systematic issues
- Adjust retry strategies based on specific failure patterns

**Diagnostic Steps**:
1. Check retry success rate in quality reports
2. Analyze which parameter adjustments are most effective
3. Review model-specific quality statistics
4. Consider disabling ineffective retry strategies

**Example Analysis**:
```python
# Review quality metrics to understand retry effectiveness
from pipeline.quality_control import QualityController

controller = QualityController(config)
metrics = controller.metrics
print(f"Retry success rate: {metrics.get_retry_success_rate():.2%}")
print(f"Quality trends: {metrics.get_quality_trends()}")
```

### Model-Specific Quality Issues

**Symptoms**: Certain models consistently produce low-quality evaluations

**Solutions**:
- Create model-specific quality control configurations
- Adjust thresholds based on model characteristics
- Use different retry strategies for different models
- Consider alternative models for problematic cases

**Example Model-Specific Config**:
```json
{
  "model_specific_configs": {
    "small_models": {
      "quality_control_config": {
        "retry_policy": {
          "max_retries": 3,
          "token_increase_factor": 2.0
        }
      }
    },
    "large_models": {
      "quality_control_config": {
        "retry_policy": {
          "max_retries": 1,
          "token_increase_factor": 1.2
        }
      }
    }
  }
}
```

### Quality Control Overhead

**Symptoms**: Quality control adding significant processing time

**Solutions**:
- Disable quality control for non-critical evaluations
- Use lighter quality control configurations
- Optimize quality analysis algorithms
- Consider quality control only for final evaluations

**Lightweight Config**:
```json
{
  "quality_control_config": {
    "enabled": true,
    "retry_policy": {
      "max_retries": 0  // No retries, just monitoring
    },
    "quality_reporting": false  // Minimal reporting
  }
}
```

### Unknown Stop Reasons

**Symptoms**: Many evaluations categorized as "unknown" quality

**Solutions**:
- Update stop reason mappings for your specific models
- Add custom stop reason categories
- Review model documentation for stop reason meanings
- Log unknown stop reasons for analysis

**Custom Mappings Example**:
```python
from pipeline.quality_control import StopReasonAnalyzer

# Add custom stop reason mappings
custom_mappings = {
    'complete': ['model_specific_stop', 'custom_end'],
    'incomplete': ['model_specific_limit']
}

analyzer = StopReasonAnalyzer(custom_mappings)
```