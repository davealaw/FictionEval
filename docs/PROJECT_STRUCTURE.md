# Project Structure

This document describes the organization of the FictionEval project.

## Directory Structure

```
fictioneval/
├── README.md                          # Main project documentation
├── requirements.txt                   # Python dependencies
├── story_pipeline.py                  # Main CLI entry point
├── model_handling.py                  # Core model interface
│
├── docs/                              # Documentation
│   ├── PIPELINE_USAGE_GUIDE.md       # Comprehensive usage guide
│   └── PROJECT_STRUCTURE.md          # This file
│
├── config/                            # Configuration files
│   ├── __init__.py
│   ├── pipeline_config.py             # Configuration classes
│   ├── default_config.json            # Default settings
│   ├── example_config.json            # Example configuration
│   ├── creative_writing_config.json   # Creative writing setup
│   ├── academic_research_config.json  # Academic research setup
│   ├── fast_prototyping_config.json   # Fast testing setup
│   └── comprehensive_analysis_config.json # Full analysis setup
│
├── pipeline/                          # Core pipeline modules
│   ├── __init__.py
│   ├── model_manager.py               # Model management and retry logic
│   ├── story_generator.py             # Story generation engine
│   ├── story_evaluator.py             # Story evaluation engine
│   └── output_manager.py              # Output formatting and export
│
├── tests/                             # All test files
│   ├── __init__.py
│   ├── test_model_manager.py          # Model manager unit tests
│   ├── test_story_generator.py        # Story generator unit tests
│   ├── test_story_evaluator.py        # Story evaluator unit tests
│   ├── test_output_manager.py         # Output manager unit tests
│   ├── test_integration.py            # End-to-end integration tests
│   ├── test_pipeline_compatibility.py # Backward compatibility tests
│   ├── test_csv_structure_compatibility.py # CSV format tests
│   ├── run_integration_tests.py       # Test runner script
│   ├── test_pipeline_configurations.py # Configuration testing
│   └── demo_pipeline_usage.py         # Usage demonstration
│
├── data/                              # Data files
│   ├── __init__.py
│   ├── story_prompts.jsonl            # Basic story prompts
│   ├── extended_story_prompts.jsonl   # Extended prompt set
│   ├── merged_story_prompts.jsonl     # Combined prompts
│   └── story_prompt_analysis.jsonl    # Prompt analysis data
│
├── scripts/                           # Utility and analysis scripts
│   ├── __init__.py
│   ├── analyze_story_ids.py           # Story ID analysis
│   ├── extract_story_prompts.py       # Prompt extraction from datasets
│   ├── plot_model_comparisons.py      # Model comparison plotting
│   └── read_story_csv.py              # CSV reading utilities
│
├── output/                            # Generated outputs (gitignored)
    └── logs/                          # Log files
```

## Module Descriptions

### Core Modules

- **`story_pipeline.py`**: Main CLI entry point and benchmarking orchestrator
- **`model_handling.py`**: Low-level model interface functions for LM Studio

### Benchmarking Package (`pipeline/`)

- **`model_manager.py`**: High-level model management with retry logic and error handling
- **`story_generator.py`**: Story generation engine for benchmarking with validation and metadata
- **`story_evaluator.py`**: Story evaluation engine with JSON parsing and multi-criteria scoring
- **`output_manager.py`**: Benchmark results formatting, export, and statistics generation

### Configuration Package (`config/`)

- **`pipeline_config.py`**: Configuration dataclasses and loading utilities
- **`*.json`**: Various benchmark configuration presets for different research needs

### Testing (`tests/`)

- **Unit Tests**: Individual module testing with mocking
- **Integration Tests**: End-to-end pipeline testing
- **Compatibility Tests**: Backward compatibility validation
- **Demo Scripts**: Usage examples and demonstrations

### Data (`data/`)

- **Prompt Files**: JSONL files containing story prompts with metadata
- **Analysis Data**: Processed prompt analysis and statistics

### Scripts (`scripts/`)

- **Analysis Tools**: Scripts for analyzing results and generating reports
- **Utilities**: Helper scripts for data processing and visualization

### Archive (`archive/`)

- **Legacy Scripts**: Older implementations replaced by the integrated pipeline
- **Deprecated Files**: Files no longer used but kept for reference

## File Naming Conventions

### Test Files
- `test_*.py`: Unit tests for specific modules
- `*_compatibility.py`: Compatibility validation tests
- `run_*.py`: Test runner scripts
- `demo_*.py`: Demonstration and example scripts

### Configuration Files
- `*_config.json`: Configuration presets for specific use cases
- `default_config.json`: Default configuration settings
- `example_config.json`: Example configuration with comments

### Data Files
- `*_prompts.jsonl`: Story prompt datasets
- `*_analysis.jsonl`: Analysis results and statistics
- `*.jsonl`: JSONL format for structured data

### Script Files
- `analyze_*.py`: Analysis and reporting scripts
- `extract_*.py`: Data extraction utilities
- `plot_*.py`: Visualization and plotting scripts
- `read_*.py`: Data reading utilities

## Import Paths

Due to the reorganization, import paths in test files include:

```python
# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Then import normally
from pipeline.model_manager import ModelManager
from config.pipeline_config import PipelineConfig
```

## Running Tests

From the project root:

```bash
# Run all tests
python -m pytest tests/

# Run specific test modules
python -m pytest tests/test_model_manager.py
python -m pytest tests/test_integration.py

# Run integration test suite
python tests/run_integration_tests.py

# Run configuration tests
python tests/test_pipeline_configurations.py

# Run usage demonstration
python tests/demo_pipeline_usage.py
```

## Development Workflow

1. **Core Development**: Modify files in `pipeline/` and `config/`
2. **Testing**: Add tests in `tests/` with appropriate naming
3. **Documentation**: Update files in `docs/` as needed
4. **Configuration**: Add new presets in `config/` for different use cases
5. **Scripts**: Add utilities in `scripts/` for analysis and processing

## Migration Notes

### Moved Files

- All test files moved from root to `tests/`
- Documentation moved to `docs/`
- Data files moved to `data/`
- Utility scripts moved to `scripts/`
- Legacy files moved to `archive/`

### Updated Paths

- Test imports now use `sys.path.insert(0, str(Path(__file__).parent.parent))`
- Data file references updated to `data/filename.jsonl`
- Configuration references remain the same (`config/filename.json`)

### Backward Compatibility

- Main CLI (`story_pipeline.py`) remains in root for easy access
- Configuration files remain in `config/` for existing scripts
- Output directory structure unchanged
- CSV output format maintained for existing analysis tools

This structure provides better organization while maintaining compatibility with existing workflows and external tools.