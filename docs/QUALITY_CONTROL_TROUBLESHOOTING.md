# Quality Control Troubleshooting Guide

This guide provides detailed troubleshooting steps for common quality control issues in FictionEval.

## Quick Diagnosis

### Check Quality Control Status

```python
from pipeline.story_evaluator import StoryEvaluator

# Check if quality control is enabled
evaluator = StoryEvaluator(model_manager, eval_config)
if hasattr(evaluator, 'quality_controller'):
    print(f"Quality control enabled: {evaluator.quality_controller.config.enabled}")
    print(f"Min confidence threshold: {evaluator.quality_controller.config.min_confidence_threshold}")
else:
    print("Quality control not initialized")
```

### Get Quality Metrics

```python
# After running evaluations
metrics = evaluator.quality_controller.metrics
print(f"Total evaluations: {metrics.total_evaluations}")
print(f"Quality rate: {metrics.get_quality_rate():.2%}")
print(f"Retry success rate: {metrics.get_retry_success_rate():.2%}")
```

## Common Issues and Solutions

### Issue 1: High Incomplete Rate

**Symptoms:**
- Many evaluations flagged as "incomplete"
- Frequent "length" or "max_tokens" stop reasons
- Quality rate below 70%

**Diagnosis:**
```python
# Check stop reason distribution
stop_reasons = metrics.stop_reason_distribution
incomplete_reasons = ['length', 'max_tokens', 'truncated']
incomplete_count = sum(stop_reasons.get(reason, 0) for reason in incomplete_reasons)
incomplete_rate = incomplete_count / metrics.total_evaluations
print(f"Incomplete rate: {incomplete_rate:.2%}")
```

**Solutions:**

1. **Increase Token Limits**
   ```json
   {
     "evaluation": {
       "max_tokens": 1024,  // Double from 512
       "quality_control_config": {
         "retry_policy": {
           "token_increase_factor": 2.0  // More aggressive increase
         }
       }
     }
   }
   ```

2. **Simplify Evaluation Criteria**
   ```json
   {
     "evaluation": {
       "criteria": ["grammar", "engagement"],  // Reduce from 4+ criteria
       "max_tokens": 512
     }
   }
   ```

3. **Adjust Quality Thresholds**
   ```json
   {
     "quality_control_config": {
       "stop_reason_thresholds": {
         "length": 0.6,  // Less sensitive to length issues
         "max_tokens": 0.6
       }
     }
   }
   ```

### Issue 2: High Unreliable Rate

**Symptoms:**
- Many evaluations flagged as "unreliable"
- Frequent "error", "timeout", or "interrupted" stop reasons
- Low retry success rate

**Diagnosis:**
```python
# Check for error patterns
error_reasons = ['error', 'timeout', 'interrupted', 'connection_error']
error_count = sum(stop_reasons.get(reason, 0) for reason in error_reasons)
error_rate = error_count / metrics.total_evaluations
print(f"Error rate: {error_rate:.2%}")

# Check model-specific issues
for model, stats in metrics.model_quality_stats.items():
    model_error_rate = stats['unreliable'] / stats['total']
    print(f"{model}: {model_error_rate:.2%} unreliable")
```

**Solutions:**

1. **Check Model Stability**
   - Verify model is properly loaded in LM Studio
   - Check system resources (CPU, memory, GPU)
   - Restart LM Studio if necessary

2. **Increase Retry Delays**
   ```json
   {
     "quality_control_config": {
       "retry_policy": {
         "retry_delay": 3.0,  // Increased from 1.0
         "max_retries": 2,    // Reduce retries for errors
         "retry_on_unreliable": false  // Skip error retries
       }
     }
   }
   ```

3. **Use More Stable Models**
   ```bash
   # Switch to known stable models
   python story_pipeline.py \
     --evaluator-model "qwen2.5-7b-instruct" \
     --prompts prompts.jsonl
   ```

### Issue 3: Slow Performance

**Symptoms:**
- Evaluations taking much longer than expected
- High retry attempt count
- System appears to hang during evaluation

**Diagnosis:**
```python
# Check retry statistics
print(f"Total retry attempts: {metrics.retry_attempts}")
print(f"Retry success rate: {metrics.get_retry_success_rate():.2%}")
print(f"Average retries per evaluation: {metrics.retry_attempts / max(1, metrics.total_evaluations):.1f}")
```

**Solutions:**

1. **Reduce Retry Attempts**
   ```json
   {
     "quality_control_config": {
       "retry_policy": {
         "max_retries": 1,  // Reduced from 2-3
         "retry_on_incomplete": true,
         "retry_on_unreliable": false  // Skip unreliable retries
       }
     }
   }
   ```

2. **Increase Confidence Threshold**
   ```json
   {
     "quality_control_config": {
       "min_confidence_threshold": 0.5  // Lower from 0.7-0.8
     }
   }
   ```

3. **Disable Quality Control for Testing**
   ```json
   {
     "evaluation": {
       "quality_control_config": false
     }
   }
   ```

### Issue 4: Low Retry Success Rate

**Symptoms:**
- Retries not improving evaluation quality
- Retry success rate below 30%
- Same issues recurring after retries

**Diagnosis:**
```python
# Analyze retry effectiveness
retry_stats = evaluator.quality_controller.retry_manager.get_retry_statistics()
print(f"Retry statistics: {retry_stats}")

# Check systematic issues
issues = metrics.detect_systematic_issues()
for issue in issues:
    if issue['type'] == 'ineffective_retries':
        print(f"Ineffective retries detected: {issue['description']}")
```

**Solutions:**

1. **Review Parameter Adjustments**
   ```python
   # Test different retry strategies
   from pipeline.quality_control import RetryPolicy
   
   # More aggressive token increases
   retry_policy = RetryPolicy(
       max_retries=2,
       token_increase_factor=2.5,  # Increased from 1.5
       temperature_adjustment=-0.2  # Larger temperature change
   )
   ```

2. **Model-Specific Configurations**
   ```json
   {
     "small_models": {
       "quality_control_config": {
         "retry_policy": {
           "token_increase_factor": 3.0,
           "max_retries": 3
         }
       }
     },
     "large_models": {
       "quality_control_config": {
         "retry_policy": {
           "token_increase_factor": 1.2,
           "max_retries": 1
         }
       }
     }
   }
   ```

3. **Analyze Failure Patterns**
   ```python
   # Check which retry strategies work best
   for model_key in metrics.model_quality_stats.keys():
       model_summary = metrics.get_model_quality_summary(model_key)
       print(f"{model_key}: {model_summary['issues']}")
   ```

### Issue 5: Unknown Stop Reasons

**Symptoms:**
- Many evaluations categorized as "unknown"
- Unrecognized stop reason values in logs
- Quality analysis less accurate

**Diagnosis:**
```python
# Check unknown stop reasons
unknown_reasons = []
for reason, count in stop_reasons.items():
    if reason not in ['stop', 'eos', 'length', 'max_tokens', 'error', 'timeout']:
        unknown_reasons.append((reason, count))

print("Unknown stop reasons:")
for reason, count in sorted(unknown_reasons, key=lambda x: x[1], reverse=True):
    print(f"  {reason}: {count} occurrences")
```

**Solutions:**

1. **Add Custom Stop Reason Mappings**
   ```python
   from pipeline.quality_control import StopReasonAnalyzer
   
   # Add custom mappings for your models
   custom_mappings = {
       'complete': ['model_finished', 'natural_end', 'custom_stop'],
       'incomplete': ['model_limit', 'context_overflow'],
       'unreliable': ['model_error', 'connection_lost']
   }
   
   analyzer = StopReasonAnalyzer(custom_mappings)
   ```

2. **Update Configuration**
   ```json
   {
     "quality_control_config": {
       "stop_reason_thresholds": {
         "custom_stop_reason": 0.1,
         "model_specific_end": 0.2
       }
     }
   }
   ```

3. **Log Unknown Reasons for Analysis**
   ```python
   import logging
   
   # Enable debug logging to capture unknown stop reasons
   logging.getLogger('pipeline.quality_control').setLevel(logging.DEBUG)
   ```

## Advanced Troubleshooting

### Memory and Performance Issues

**Check System Resources:**
```bash
# Monitor system resources during evaluation
top -p $(pgrep -f "python.*story_pipeline")

# Check GPU usage if applicable
nvidia-smi
```

**Optimize Configuration:**
```json
{
  "evaluation": {
    "max_tokens": 512,  // Reduce if memory constrained
    "quality_control_config": {
      "retry_policy": {
        "max_retries": 1,  // Reduce for faster processing
        "retry_delay": 0.5  // Shorter delays
      },
      "quality_reporting": false  // Disable detailed reporting
    }
  }
}
```

### Model-Specific Issues

**Identify Problematic Models:**
```python
# Find models with consistent issues
for model_key, stats in metrics.model_quality_stats.items():
    if stats['total'] >= 5:  # Sufficient data
        quality_rate = stats['complete'] / stats['total']
        if quality_rate < 0.5:
            print(f"Problematic model: {model_key} ({quality_rate:.2%} quality)")
```

**Create Model-Specific Configs:**
```python
# Different configs for different model sizes
def get_quality_config_for_model(model_name):
    if 'large' in model_name or '70b' in model_name:
        return {
            "retry_policy": {"max_retries": 1, "token_increase_factor": 1.2}
        }
    elif 'small' in model_name or '3b' in model_name:
        return {
            "retry_policy": {"max_retries": 3, "token_increase_factor": 2.0}
        }
    else:
        return {}  # Use defaults
```

### Configuration Validation

**Validate Quality Control Settings:**
```python
from pipeline.quality_control import QualityControlConfig

try:
    config = QualityControlConfig(
        min_confidence_threshold=0.8,
        stop_reason_thresholds={'length': 0.9}
    )
    print("Configuration valid")
except ValueError as e:
    print(f"Configuration error: {e}")
```

**Test Configuration Before Full Run:**
```bash
# Test with small batch first
python story_pipeline.py \
  --config your_config.json \
  --prompts test_prompts.jsonl \
  --max-stories 5 \
  --verbose
```

## Getting Help

### Enable Debug Logging

```python
import logging

# Enable detailed quality control logging
logging.getLogger('pipeline.quality_control').setLevel(logging.DEBUG)
logging.getLogger('pipeline.story_evaluator').setLevel(logging.DEBUG)

# Run evaluation with detailed logs
evaluator.evaluate_stories(stories)
```

### Generate Diagnostic Report

```python
from pipeline.quality_control import QualityReporter

# Generate comprehensive diagnostic report
reporter = QualityReporter(metrics)
diagnostic_report = reporter.export_detailed_report(format_type="json")

# Save for analysis
import json
with open('quality_diagnostic.json', 'w') as f:
    json.dump(diagnostic_report, f, indent=2)
```

### Contact Information

For additional support:
1. Check the [Quality Control Configuration Guide](QUALITY_CONTROL_CONFIGURATION.md)
2. Review the [Pipeline Usage Guide](PIPELINE_USAGE_GUIDE.md)
3. Enable debug logging and analyze the output
4. Generate a diagnostic report for detailed analysis

## Prevention Best Practices

1. **Start Small**: Test configurations with 2-3 prompts before large batches
2. **Monitor Metrics**: Regularly check quality rates and retry statistics
3. **Gradual Adjustments**: Make incremental configuration changes
4. **Model Testing**: Validate new models with quality control before production use
5. **Regular Reviews**: Periodically review quality reports for systematic issues