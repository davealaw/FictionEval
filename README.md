# 📚 FictionEval - LM Studio Story Evaluation Benchmark

A comprehensive benchmarking tool for evaluating the creative writing capabilities of local LLMs through **LM Studio**. FictionEval provides automated story generation, multi-criteria evaluation, and detailed analysis to assess how well language models can craft engaging fiction.

Originally adapted from [story-evaluation-llm](https://github.com/lars76/story-evaluation-llm) and evolved into a production-ready benchmarking system.

---

## 🚀 Quick Start

### Single Model Benchmarking

```bash
# Benchmark single LLM story writing capabilities
python story_pipeline.py \
  --generator-model "llama-3.2-3b-instruct" \
  --evaluator-model "qwen2.5-7b-instruct" \
  --prompts data/story_prompts.jsonl
```

### Multi-Model Batch Processing

```bash
# Enhanced pipeline: Multiple models with unified progress
python story_pipeline_enhanced.py \
  --generator-models "llama-3.2-3b,qwen2.5-7b,phi-4" \
  --evaluator-model "qwen2.5-72b-instruct" \
  --prompts data/story_prompts.jsonl

# Enhanced pipeline: From model file
python story_pipeline_enhanced.py \
  --models-file models.txt \
  --evaluator-model "qwen2.5-72b-instruct" \
  --prompts data/story_prompts.jsonl

# Advanced batch runner: Maximum features with shared state
python batch_story_runner.py \
  --models-file models.txt \
  --evaluator-model "qwen2.5-72b-instruct" \
  --continue-on-error
```

### Predefined Benchmark Configurations

```bash
# Creative writing capability assessment
python story_pipeline.py --config config/creative_writing_config.json --prompts data/story_prompts.jsonl

# Academic research benchmark with comprehensive evaluation
python story_pipeline.py --config config/academic_research_config.json --prompts data/story_prompts.jsonl
```

---

## ☁️ Cloud Model Support (OpenAI/OpenRouter)

FictionEval supports cloud-based LLMs via **OpenAI or OpenRouter-compatible** endpoints. You can mix local and cloud backends (e.g., local generation + cloud evaluation).

### Local Generation + Cloud Evaluation

```bash
python story_pipeline.py \
  --generator-model "llama-3.1-8b-instruct" \
  --generator-backend lmstudio \
  --evaluator-model "anthropic/claude-3.5-sonnet" \
  --evaluator-backend cloud \
  --evaluator-api-url "https://openrouter.ai/api/v1" \
  --evaluator-api-key "${OPENROUTER_API_KEY}" \
  --prompts data/story_prompts.jsonl
```

### Full Cloud Pipeline

```bash
python story_pipeline.py \
  --generator-model "gpt-4o" \
  --generator-backend cloud \
  --generator-api-url openai \
  --generator-api-key "${OPENAI_API_KEY}" \
  --evaluator-model "gpt-4o" \
  --evaluator-backend cloud \
  --evaluator-api-url openai \
  --evaluator-api-key "${OPENAI_API_KEY}" \
  --prompts data/story_prompts.jsonl
```

### Batch Runner with Cloud Backends

```bash
# models.txt (prefix with cloud: or lmstudio: to mix backends)
# cloud:gpt-4o-mini
# cloud:openai/gpt-4.1-mini
# lmstudio:llama-3.1-8b-instruct

python batch_story_runner.py \
  --models-file models.txt \
  --generator-backend cloud \
  --generator-api-url openai \
  --generator-api-key "${OPENAI_API_KEY}" \
  --evaluator-model "gpt-4o-mini" \
  --evaluator-backend cloud \
  --evaluator-api-url "https://openrouter.ai/api/v1" \
  --evaluator-api-key "${OPENROUTER_API_KEY}" \
  --prompts data/story_prompts.jsonl \
  --continue-on-error
```

### Environment Variables

```bash
export OPENAI_API_KEY="sk-..."
export OPENROUTER_API_KEY="sk-or-..."
```

> Other providers (Anthropic, Azure OpenAI, Gemini, etc.) are future enhancements and will require provider-specific adapters or an OpenAI-compatible gateway.

## 🏗️ Benchmarking Architecture

FictionEval consists of integrated modules that work together to assess LLM creative writing capabilities:

- **Story Generator**: Creates stories from standardized prompts with shared validation, recovery, and metadata
- **Story Validation**: Extracts clean story text, rejects placeholders/meta output, and tracks validation metadata
- **Story Evaluator**: Evaluates stories against multiple criteria with robust parsing
- **Model Manager**: Handles model loading, switching, and error recovery
- **Output Manager**: Exports benchmark results in multiple formats with comprehensive statistics

### Key Features

- **Automated Benchmarking**: Single command for generation → evaluation → analysis
- **Generation Recovery**: Adaptive token retries, continuation, and ending repair for truncated stories
- **Robust Error Handling**: Comprehensive retry logic and graceful failure recovery
- **Flexible Evaluation**: Multiple benchmark configurations for different research needs
- **Progress Tracking**: Real-time progress bars and detailed logging
- **Multiple Output Formats**: JSONL, CSV, and summary statistics for analysis
- **Research Ready**: Compatible with existing analysis and plotting tools

---

## 📁 Project Structure

```
├── story_pipeline.py              # Single-model benchmarking CLI
├── story_pipeline_enhanced.py     # Enhanced CLI with multi-model support
├── batch_story_runner.py          # Advanced batch runner with shared state
├── config/                        # Benchmark configurations and presets
├── pipeline/                      # Core benchmarking modules and backends
│   ├── backends/                  # LM Studio and cloud backend adapters
│   ├── model_handling.py          # LM Studio utility functions
│   └── story_validation.py        # Shared story extraction and validation
├── tests/                         # Comprehensive test suite
├── data/                          # Story prompts and benchmark datasets
├── scripts/                       # Analysis and utility scripts
├── docs/                          # Documentation
└── dev-tools/                     # Development and integration utilities
```

See [Project Structure](docs/PROJECT_STRUCTURE.md) and [Pipeline Usage Guide](docs/PIPELINE_USAGE_GUIDE.md) for deeper layout and usage details.

---

## 📦 Batch Processing Approaches

FictionEval provides **two complementary approaches** for multi-model benchmarking, each optimized for different use cases:

### 🔄 Enhanced Pipeline (Recommended)

**Best for**: Development, testing, small-to-medium batches (2-10 models)

```bash
# Multiple models from command line
python story_pipeline_enhanced.py \
  --generator-models "llama-3.2-3b,qwen2.5-7b,phi-4" \
  --evaluator-model "qwen2.5-72b-instruct" \
  --prompts data/story_prompts.jsonl \
  --continue-on-model-error

# Multiple models from file
python story_pipeline_enhanced.py \
  --models-file models.txt \
  --evaluator-model "qwen2.5-72b-instruct" \
  --prompts data/story_prompts.jsonl

# Single model (backward compatible)
python story_pipeline_enhanced.py \
  --generator-model "llama-3.2-3b" \
  --evaluator-model "qwen2.5-7b" \
  --prompts data/story_prompts.jsonl
```

**Features**:
- ✅ **Unified Progress Tracking**: Real-time progress across all models
- ✅ **Performance Optimized**: No subprocess overhead (~2s startup vs 2s per model)
- ✅ **Resource Efficient**: Shared memory and connections
- ✅ **Comprehensive Logging**: Single log stream with structured output
- ✅ **Backward Compatible**: Drop-in replacement for single-model workflows

### 🛡️ Batch Runner (Maximum Isolation)

**Best for**: Research, production, large batches (10+ models), unstable models

```bash
# Maximum isolation for research reliability
python batch_story_runner.py \
  --models-file models.txt \
  --evaluator-model "qwen2.5-72b-instruct" \
  --prompts data/story_prompts.jsonl \
  --continue-on-error

# Custom script and working directory
python batch_story_runner.py \
  --models-file research_models.txt \
  --script story_pipeline.py \
  --evaluator-model "qwen2.5-72b-instruct" \
  --workdir /path/to/experiment \
  --log-dir experiment_logs
```

**Features**:
- ✅ **Process Isolation**: Each model runs in separate Python process
- ✅ **Crash Resilience**: One model failure doesn't affect others
- ✅ **Individual Logging**: Separate log file per model for detailed analysis
- ✅ **Memory Safety**: Fresh memory allocation prevents leaks
- ✅ **Resource Cleanup**: Complete model unloading between runs

### 🎯 Decision Guide

| Scenario | Recommended Approach | Reason |
|----------|---------------------|--------|
| **Development/Testing** | Enhanced Pipeline | Faster iteration, unified feedback |
| **Small batches (2-5 models)** | Enhanced Pipeline | Efficiency over isolation |
| **Research/Academic work** | Batch Runner | Individual logs for analysis |
| **Large batches (10+ models)** | Batch Runner | Memory safety critical |
| **Unstable/experimental models** | Batch Runner | Crash isolation |
| **CI/CD automation** | Enhanced Pipeline | Simpler orchestration |
| **Production benchmarking** | Batch Runner | Maximum reliability |

### 📊 Performance Comparison

| Metric | Enhanced Pipeline | Batch Runner |
|--------|------------------|-------------|
| **Startup Overhead** | ~2s total | ~2s per model |
| **Memory Usage** | 1.5-2GB peak | 2-3GB per process |
| **Progress Tracking** | ✅ Real-time unified | ❌ Limited |
| **Failure Isolation** | ⚠️ Shared process | ✅ Complete |
| **Log Management** | ✅ Unified stream | ✅ Individual files |
| **Resource Cleanup** | ✅ Managed | ✅ Guaranteed |

---

## 🧪 Benchmarking Examples

### Creative Writing Assessment

```bash
# Single model creative assessment
python story_pipeline.py \
  --generator-model "llama-3.1-8b-instruct" \
  --evaluator-model "qwen2.5-7b-instruct" \
  --prompts data/story_prompts.jsonl \
  --temperature 0.9 \
  --criteria creativity emotional_impact imagery originality \
  --verbose

# Multi-model creative comparison (Enhanced Pipeline)
python story_pipeline_enhanced.py \
  --generator-models "llama-3.1-8b,qwen2.5-7b,phi-4" \
  --evaluator-model "qwen2.5-72b-instruct" \
  --prompts data/creative_prompts.jsonl \
  --temperature 0.9 \
  --criteria creativity emotional_impact imagery originality
```

### Academic Research Benchmark

```bash
# Single model research setup
python story_pipeline.py \
  --config config/academic_research_config.json \
  --prompts data/story_prompts.jsonl \
  --log-level DEBUG \
  --cleanup-models

# Multi-model research with maximum isolation (Batch Runner)
python batch_story_runner.py \
  --models-file research_models.txt \
  --evaluator-model "qwen2.5-72b-instruct" \
  --prompts data/research_prompts.jsonl \
  --continue-on-error \
  --log-dir research_logs
```

### Quick Model Comparison

```bash
# Fast prototyping single model
python story_pipeline.py \
  --config config/fast_prototyping_config.json \
  --prompts data/story_prompts.jsonl \
  --no-progress

# Quick comparison of multiple models (Enhanced Pipeline)
python story_pipeline_enhanced.py \
  --generator-models "llama-3.2-1b,llama-3.2-3b,qwen2.5-3b" \
  --evaluator-model "qwen2.5-7b-instruct" \
  --prompts data/test_prompts.jsonl \
  --criteria grammar coherence
```

### Large-Scale Benchmarking

```bash
# Comprehensive model evaluation (Batch Runner for safety)
python batch_story_runner.py \
  --models-file models.txt \
  --evaluator-model "qwen2.5-72b-instruct" \
  --prompts data/comprehensive_prompts.jsonl \
  --continue-on-error \
  --log-dir comprehensive_logs

# Development batch testing (Enhanced Pipeline for speed)
python story_pipeline_enhanced.py \
  --models-file dev_models.txt \
  --evaluator-model "qwen2.5-7b-instruct" \
  --prompts data/dev_prompts.jsonl \
  --continue-on-model-error
```

---

## 🗺️ CLI Options & Usage

### Enhanced Pipeline Options

```bash
# Multi-model specific options
--generator-models MODELS     # Comma-separated list: "model1,model2,model3"
--models-file FILE            # File with one model per line
--continue-on-model-error     # Continue if one model fails
--combine-outputs             # Generate combined summary (default: true)

# All standard pipeline options also supported:
--evaluator-model MODEL       # Evaluator model for all runs
--prompts FILE               # Input prompts file
--output-dir DIR             # Base output directory (per-model subdirs created)
--config FILE                # Configuration file
--temperature FLOAT          # Generation temperature
--criteria LIST              # Evaluation criteria
--verbose                    # Enable detailed logging
--log-level LEVEL            # DEBUG, INFO, WARNING, ERROR
--cleanup-models             # Unload models after completion
```

### Batch Runner Options

```bash
# Required
--models-file FILE           # Text file with generator models (one per line)

# Optional
--script PATH                # Path to story_pipeline.py (default: story_pipeline.py)
--python PATH                # Python executable (default: current interpreter)
--evaluator-model MODEL      # Evaluator model (default: qwen2.5-72b-instruct-awq)
--prompts FILE               # Prompts file (default: data/story_prompts.jsonl)
--log-dir DIR                # Per-model log directory (default: logs)
--workdir DIR                # Working directory for execution
--continue-on-error          # Keep going if a model fails
--generator-backend BACKEND  # lmstudio or cloud (default: lmstudio)
--generator-api-url URL      # Cloud API base URL (openai/openrouter or full URL)
--generator-api-key KEY      # Cloud API key (supports ${ENV_VAR})
--evaluator-backend BACKEND  # lmstudio or cloud
--evaluator-api-url URL      # Cloud API base URL (openai/openrouter or full URL)
--evaluator-api-key KEY      # Cloud API key (supports ${ENV_VAR})
--cloud-timeout SECONDS      # Cloud request timeout
--cloud-max-retries COUNT    # Cloud retry attempts for rate limits
--cloud-retry-delay SECONDS  # Base delay between cloud retries

# Pass-through options (after --)
python batch_story_runner.py [options] -- --temperature 0.9 --verbose
```

### Model File Format

```bash
# models.txt example
llama-3.2-3b-instruct
qwen2.5-7b-instruct
phi-4
# Comments start with #
serpents-tongue-l3.3-70b-0.3
qwen2.5-72b-instruct-awq
```

You can also prefix entries to mix backends:

```bash
cloud:gpt-4o-mini
cloud:openai/gpt-4.1-mini
lmstudio:llama-3.1-8b-instruct
```

If no prefix is provided, the default is `--generator-backend` (or `lmstudio` if not set).

---

## Generation Validation & Recovery

FictionEval validates generated stories before evaluation so failed generations do not inflate success or scoring metrics. The shared validator:

- Extracts clean story text from `<<<BEGIN_STORY>>>` / `<<<END_STORY>>>` responses
- Removes common thinking/channel wrappers and ignores echoed contract examples
- Rejects placeholder templates, refusal messages, outlines, meta commentary, incomplete endings, and truncated stories
- Records validation metadata in `stats.story_validation`

The default generation token cap is `5000`. If a response appears token-capped or incomplete, the generator can retry with a larger budget, request a continuation, or repair only the ending of a long usable prefix.

```json
{
  "generation": {
    "max_tokens": 5000,
    "adaptive_token_retry_enabled": true,
    "adaptive_token_retry_factor": 1.5,
    "continue_on_missing_end": true,
    "continuation_max_tokens": null,
    "ending_repair_enabled": true,
    "ending_repair_min_words": 500,
    "ending_repair_max_tokens": null
  }
}
```

---

## 📊 Benchmark Configurations

| Configuration | Use Case | Models | Features |
|---------------|----------|---------|----------|
| `creative_writing_config.json` | Creative capability assessment | 3B → 7B | High creativity, artistic evaluation |
| `academic_research_config.json` | Research benchmarking | 14B → 70B | Rigorous evaluation, comprehensive criteria |
| `fast_prototyping_config.json` | Quick model comparison | 1B → 3B | Rapid testing, minimal resources |
| `comprehensive_analysis_config.json` | Full capability analysis | 70B → 72B | Complete evaluation, all criteria |

---

## 🗺️ File Formats

### Input: Prompt File (JSONL)
```json
{"prompt": "Write a story about...", "theme": "sci-fi", "time_period": "future"}
{"prompt": "Tell a tale of...", "theme": "fantasy", "time_period": "medieval"}
```

### Single Model Output: Complete Results (JSONL)
```json
{
  "id": 1,
  "prompt": "Write a story about...",
  "story": "Title: The Signal\n\nOnce upon a time...",
  "model": "llama-3.2-3b",
  "scores": {"grammar": 4.2, "engagement": 3.8, "total_score": 4.0},
  "stats": {
    "generation_time": 2.3,
    "tokens_per_second": 45.2,
    "story_validation": {"passed": true, "word_count": 742, "complete_ending": true},
    "continuation_used": false,
    "ending_repair_used": false
  }
}
```

### Multi-Model Output: Enhanced Pipeline
```json
{
  "pipeline_type": "multi_model",
  "timestamp": "2025-09-05T16:22:14Z",
  "models": ["llama-3.2-3b", "qwen2.5-7b", "phi-4"],
  "results": {
    "total_models": 3,
    "successful_models": 3,
    "total_stories_across_models": 6,
    "average_score_across_models": 3.85,
    "execution_time": 45.2
  },
  "individual_results": {
    "llama-3.2-3b": {"success": true, "stories": 2, "avg_score": 3.7},
    "qwen2.5-7b": {"success": true, "stories": 2, "avg_score": 4.0},
    "phi-4": {"success": true, "stories": 2, "avg_score": 3.9}
  }
}
```

### Multi-Model Output: Batch Runner
```bash
# Individual log files per model
logs/llama-3.2-3b_20250905_162214.log
logs/qwen2.5-7b_20250905_162245.log
logs/phi-4_20250905_162318.log

# Individual output directories
output/model_llama-3.2-3b/pipeline_results_20250905_162214.jsonl
output/model_qwen2.5-7b/pipeline_results_20250905_162245.jsonl
output/model_phi-4/pipeline_results_20250905_162318.jsonl
```

### Analysis Ready (CSV)
```csv
id,prompt,story,model,grammar,engagement,originality,character,total_score,generation_time
1,"Write a story...","Once upon a time...","llama-3.2-3b",4.2,3.8,4.1,3.9,4.0,2.3
2,"Tell a tale...","In a kingdom far away...","llama-3.2-3b",3.9,4.2,3.8,4.1,3.8,1.8
```

---

## 🧪 Testing & Validation

```bash
# Run comprehensive test suite
python tests/run_integration_tests.py

# Test different configurations
python tests/test_pipeline_configurations.py

# Demo usage examples
python tests/demo_pipeline_usage.py

# Run specific test modules
python -m pytest tests/test_model_manager.py
```

---

## 🎯 Quality Control

FictionEval includes intelligent quality control that monitors evaluation reliability by analyzing `stop_reason` information from model responses:

### Automatic Quality Detection

```bash
# Enable quality control with retry logic
python story_pipeline.py \
  --config config/default_config.json \
  --prompts data/story_prompts.jsonl
```

### Quality Control Features

- **Stop Reason Analysis**: Detects incomplete (truncated) and unreliable (error) evaluations
- **Automatic Retries**: Intelligently retries problematic evaluations with adjusted parameters
- **Quality Metrics**: Tracks evaluation reliability and provides detailed quality reports
- **Parameter Adjustment**: Automatically increases token limits or adjusts temperature for retries

### Configuration Examples

```json
{
  "evaluation": {
    "quality_control_config": {
      "enabled": true,
      "retry_policy": {
        "max_retries": 2,
        "retry_with_increased_tokens": true,
        "token_increase_factor": 1.5
      },
      "min_confidence_threshold": 0.7
    }
  }
}
```

See [Quality Control Configuration Guide](docs/QUALITY_CONTROL_CONFIGURATION.md) for detailed setup.
See `config/quality_control_examples.json` for reusable quality-control presets.

---

## 📚 Documentation

### 📝 Core Documentation
- **[Project Structure](docs/PROJECT_STRUCTURE.md)**: Repository layout and module overview
- **[Usage Guide](docs/PIPELINE_USAGE_GUIDE.md)**: Comprehensive examples and configuration
- **[Quality Control Guide](docs/QUALITY_CONTROL_CONFIGURATION.md)**: Quality control setup and configuration
- **[Quality Control Troubleshooting](docs/QUALITY_CONTROL_TROUBLESHOOTING.md)**: Detailed troubleshooting guide

### 💻 CLI Help
```bash
# Single model pipeline
python story_pipeline.py --help

# Enhanced multi-model pipeline
python story_pipeline_enhanced.py --help

# Batch runner
python batch_story_runner.py --help
```

---

## ⚙️ Requirements

```bash
pip install -r requirements.txt
```

**Dependencies**: `lmstudio`, `openai`, `tqdm`, `pandas`, `matplotlib`, `seaborn`, `datasets` (see requirements.txt)

**System Requirements**:
- Python 3.8+
- LM Studio running locally for the `lmstudio` backend
- OpenAI/OpenRouter-compatible endpoint and API key for the `cloud` backend
- Generator and evaluator models available in the selected backend

---

## 💡 Key Features

- **🔄 Automated Benchmarking**: Single command for complete LLM assessment
- **🧹 Generation Validation**: Clean story extraction, contamination detection, and recovery metadata
- **📦 Multi-Model Processing**: Two approaches for batch benchmarking (integrated + isolated)
- **🛡️ Robust Error Handling**: Retry logic and graceful failure recovery  
- **☁️ Cloud Backend Support**: OpenAI/OpenRouter-compatible generator and evaluator backends
- **📊 Multi-Criteria Evaluation**: Configurable criteria and detailed scoring
- **⚡ Performance Monitoring**: Timing statistics and throughput metrics
- **🔧 Flexible Configuration**: Multiple benchmark presets and CLI overrides
- **📈 Rich Analysis Output**: Multiple formats with comprehensive statistics
- **🎯 Quality Control**: Intelligent evaluation quality monitoring and retry logic
- **📊 Progress Tracking**: Unified progress bars and real-time status updates
- **🛡️ Process Isolation**: Maximum safety with separate process execution option
- **🧪 Extensive Testing**: Comprehensive test suite with mocking
- **📏 Research Documentation**: Usage guides and benchmarking methodology

---

## 🤝 Contributing

1. **Development**: Modify core modules in `pipeline/` and `config/`
2. **Testing**: Add tests in `tests/` following existing patterns
3. **Documentation**: Update guides in `docs/` as needed
4. **Configuration**: Add new presets in `config/` for specific use cases

---

## 📍 Credits

Evolved from [story-evaluation-llm](https://github.com/lars76/story-evaluation-llm) into a comprehensive benchmarking system with production-ready features, extensive testing, and flexible evaluation configurations.
