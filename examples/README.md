# Examples

This directory contains example files and sample configurations for using fictionEval.

## Model Lists

- **test_models.txt** - Single model for quick testing
- **test_models_multi.txt** - Multiple models for batch testing
- **single_model_test.txt** - Example single model configuration

## Usage

These files can be used as templates or for quick testing:

```bash
# Single model test
python story_pipeline.py \
  --generator-model $(cat examples/single_model_test.txt) \
  --evaluator-model "qwen2.5-7b-instruct" \
  --prompts data/story_prompts.jsonl

# Multi-model batch test
python batch_story_runner.py \
  --models-file examples/test_models_multi.txt \
  --evaluator-model "qwen2.5-7b-instruct" \
  --prompts data/story_prompts.jsonl
```

## Note

These are example files for testing and demonstration. Modify them according to your specific models and requirements.

Replace the model names with models you have available in your LM Studio installation.
