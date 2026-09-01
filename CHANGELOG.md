# Changelog

All notable changes to FictionEval will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Future enhancements will be listed here

---

## [1.2.1] - 2026-09-01

### Changed
- **LM Studio evaluation requests** now use a required JSON Schema and consume the SDK's validated structured response when available
- **Evaluation quality control** is now wired into the standard story pipeline so truncated responses retry with increased token limits
- **LM Studio runtime requirement** is raised to 1.5.0 for the structured-response API used by evaluations

### Fixed
- **Neutral-score regression** no longer converts malformed, truncated, or analysis-only evaluator responses into apparently valid `3.0` scores
- **Evaluation failure accounting** now marks responses with no extractable rubric scores as failed instead of including them in benchmark averages
- **Evaluator prompts** explicitly require immediate JSON without reasoning, markdown, or surrounding prose

### Tests
- Added regression coverage for structured LM Studio responses, required evaluation schemas, unrelated JSON objects, and scoreless parsing failures
- All 456 tests pass

---

## [1.2.0] - 2026-04-26

### Added
- **Shared story validation module** for consistent extraction, validation, success accounting, and failure reasons across generation, evaluation, and reporting
- **Generation recovery flow** with adaptive token-budget retries, continuation requests for missing endings, and ending-only repair for long usable story prefixes
- **Story validation metadata** in generation stats, including validation pass/fail state, word/sentence counts, contamination flags, completion status, and recovery details
- **Configuration controls** for adaptive token retry, continuation, and ending repair behavior

### Changed
- **Generated story output** now stores cleaned story text instead of raw model responses with contract markers or leaked reasoning wrappers
- **Default generation token cap** is centralized at 5000 tokens across config and CLI defaults, with adaptive retry handling token pressure
- **Generation/evaluation success metrics** now count only stories that pass shared validation
- **Invalid generation outputs** are skipped before evaluation with structured skip reasons
- **LM Studio stop reasons** are normalized for more reliable truncation and completion handling
- **Generator and evaluator system prompts** are passed through backend system-prompt handling instead of being embedded directly in user prompts

### Fixed
- **Placeholder, outline, meta-contaminated, refusal, and incomplete outputs** no longer count as successful generations
- **Summary statistics** no longer include invalid generations or evaluations derived from invalid stories
- **Logging setup** now attaches configured handlers directly to component loggers to keep debug/file logging consistent
- **Runtime requirements** now include the dataset dependency used by prompt extraction and analysis utilities

### Documentation
- **README** updated for generation validation and recovery behavior, current project structure, valid documentation links, cloud/local requirements, and current output metadata

---

## [1.1.1] - 2025-12-29

### Changed
- **Default generation max_tokens** increased to 6000 to reduce truncation with longer/thinker models
- **Evaluation progress label** now shows "Last Score" to avoid implying a running average
- **Batch runner progress parser** now accepts the "Last Score" label

### Fixed
- **Generation progress counters** now reflect actual success/failure counts
- **Evaluation success metrics** now exclude skipped evaluations and record skip errors for reporting

---

## [1.1.0] - 2025-12-29

### Added
- **Cloud backend support** via OpenAI/OpenRouter-compatible APIs with per-backend CLI configuration
- **Backend-aware model entries** in `models.txt` (`cloud:`/`lmstudio:` prefixes) for batch and enhanced pipelines
- **Cloud usage metrics** aggregated into summary outputs

### Changed
- **Model manager backend abstraction** for generator/evaluator roles while preserving defaults and behavior
- **Batch runner cloud passthrough** for generator/evaluator credentials and retry settings
- **Output summary support** for extra stats (including cloud usage)

### Fixed
- **Compatibility test reporting** now correctly returns pass/fail status

### Documentation
- **README updates** for cloud batch runner usage and backend-prefixed model files

---

## [1.0.2] - 2025-09-18

### Fixed
- **Batch runner table formatting** - Fixed duplicate "Total" columns and clarified "Average" calculation in model comparison table
  - Eliminated confusing duplicate "Total" columns showing different values (17.86 and 35.72)
  - "Average" is now correctly calculated as the arithmetic mean of the 4 base evaluation criteria
  - "Total" is now clearly the sum of individual criterion scores (Character + Engagement + Grammar + Originality)
  - Improved table readability with proper column alignment and meaningful labels

### Technical Details
- **Root Cause**: Table logic was including aggregate score types ("total", "average") as individual columns
- **Solution**: Filter out aggregate keys and compute Total/Average from base metrics only
- **Impact**: Clean, intuitive model comparison tables with correct arithmetic
- **Example**: Character(3.86) + Engagement(3.86) + Grammar(4.71) + Originality(3.57) = Total(16.00), Average(4.00)

---

## [1.0.1] - 2025-09-08

### Fixed
- **Critical story extraction bug** - Fixed parsing issue with models that include analysis/thinking in responses
  - Models like `gpt-oss-120b` were failing with "story too short (12 < 50 chars)" due to incorrect marker detection
  - Updated `extract_story()` method to use `rfind()` to find the **last** occurrence of `<<<BEGIN_STORY>>>` markers
  - Resolves issue where models include analysis text mentioning the required markers before the actual story
- **Enhanced token limit support** - Better support for longer, detailed stories from large thinking models
  - Recommended token limits increased to 5000+ for models that generate comprehensive stories
  - Prevents truncation issues with models that produce detailed narrative content

### Improved
- **Model compatibility** - Enhanced support for chat-style response formats with channel tags
- **Extraction robustness** - Better handling of complex model response structures
- **Documentation** - Added troubleshooting guidance for model-specific token requirements

### Technical Details
- **Root Cause**: Multiple `<<<BEGIN_STORY>>>` markers in response (analysis + actual story)
- **Solution**: Use `text.rfind(BEGIN_MARKER)` instead of `text.split(BEGIN_MARKER, 1)[1]`
- **Impact**: Fixes 0% → 100% success rate for affected models
- **Test Coverage**: All 419 tests pass, confirming no regression

### Models Affected
This fix specifically improves compatibility with:
- `gpt-oss-120b` - Now working correctly with detailed story generation
- Other models that include analysis or thinking sections in responses
- Chat-style models that use structured response formats

---

## [1.0.0] - 2025-09-06

### Added
- **Complete rebranding** from LMStoryBench to FictionEval
- **Comprehensive test suite** with 48 tests covering all pipeline scripts
- **Code coverage reporting** with pytest-cov integration (61% overall coverage)
- **Enhanced multi-model pipeline** (`story_pipeline_enhanced.py`) with unified progress tracking
- **Advanced batch runner** (`batch_story_runner.py`) with SQLite shared state management
- **Project organization improvements** - moved `model_handling.py` to proper `pipeline/` package
- **Pytest configuration** (`pytest.ini`) for standardized testing
- **Complete documentation** across all major components

### Changed
- **Project name** from LMStoryBench to FictionEval for brand consistency with StudioEval
- **Module structure** - relocated `model_handling.py` from root to `pipeline/` directory
- **Import paths** - updated all imports to reflect new package structure
- **CLI descriptions** - updated all command-line help text to use FictionEval branding
- **Documentation** - comprehensive update of all guides and references

### Fixed
- **Critical import issue** - resolved broken imports caused by misplaced `model_handling.py`
- **Test coverage gaps** - added comprehensive tests for previously untested components
- **Package structure** - proper Python package organization following best practices

### Technical Details
- **Test Coverage**: 61% overall (story_pipeline.py: 58%, story_pipeline_enhanced.py: 65%, batch_story_runner.py: 62%)
- **Test Count**: 48 comprehensive tests across all major components
- **Files Updated**: 11 files updated during rebranding process
- **Zero Breaking Changes**: All existing functionality preserved

---

## [0.9.0] - 2025-09-05 (Pre-Release)

### Added
- **Story Pipeline Enhanced** - Multi-model batch execution with unified progress tracking
  - Support for comma-separated model lists (`--generator-models`)
  - Support for model files (`--models-file`)
  - Combined result aggregation and summary statistics
  - Error resilience with continue-on-error functionality
- **Advanced Batch Runner** - Process-isolated batch execution
  - SQLite-based shared state management
  - Real-time progress monitoring across processes
  - Performance insights and optimization suggestions
  - Comprehensive output parsing and metrics extraction
- **Quality Control System** - Intelligent evaluation quality monitoring
  - Stop reason analysis for evaluation reliability detection  
  - Automatic retry logic with parameter adjustment
  - Quality metrics tracking and reporting
  - Configurable confidence thresholds

### Enhanced
- **Model Management** - Enhanced model loading and switching capabilities
- **Output Formats** - Multiple export formats (JSONL, CSV, summary JSON)
- **Progress Tracking** - Real-time progress bars and detailed logging
- **Error Handling** - Comprehensive retry logic and graceful failure recovery

---

## [0.8.0] - 2025-08-20

### Added
- **Core Pipeline Architecture**
  - `StoryPipeline` main orchestrator class
  - `ModelManager` for LM Studio integration  
  - `StoryGenerator` for automated story creation
  - `StoryEvaluator` for multi-criteria assessment
  - `OutputManager` for results export and analysis
- **Configuration System** - Flexible JSON-based configuration
  - `PipelineConfig`, `GenerationConfig`, `EvaluationConfig` classes
  - Predefined benchmark configurations for different use cases
  - Command-line argument parsing with configuration file support
- **LM Studio Integration** - Complete LM Studio Python SDK integration
  - Automatic model loading and switching
  - Connection validation and health monitoring
  - Model availability checking and error recovery

### Technical Architecture
- **Modular Design** - Separation of concerns across pipeline components
- **Error Recovery** - Comprehensive error handling and retry mechanisms  
- **Performance Monitoring** - Detailed timing statistics and throughput metrics
- **Logging System** - Structured logging with multiple output levels

---

## [0.7.0] - 2025-08-16

### Added
- **Initial Project Structure**
  - Core pipeline modules in `pipeline/` directory
  - Configuration system in `config/` directory
  - Comprehensive test suite in `tests/` directory
  - Documentation in `docs/` directory
- **Story Generation Pipeline** - Basic story generation and evaluation workflow
- **Multi-Criteria Evaluation** - Support for grammar, engagement, originality, character assessment
- **LM Studio Backend** - Integration with LM Studio for local LLM management

### Project Foundation
- **Based on** [story-evaluation-llm](https://github.com/lars76/story-evaluation-llm)
- **Enhanced for** production use with comprehensive error handling
- **Designed for** academic research and creative writing assessment

---

## [0.1.0] - 2025-08-01

### Added
- **Initial Release** - Basic story evaluation functionality
- **Proof of Concept** - LM Studio integration and evaluation pipeline
- **Core Features** - Story generation, evaluation, and basic output formatting

---

## Release Notes

### Version 1.0.0 Highlights

**FictionEval 1.0.0** represents the first stable release of our LLM story evaluation benchmark. This release focuses on:

1. **Production Readiness** - Comprehensive test coverage and error handling
2. **Multi-Model Support** - Three different approaches for benchmarking multiple models
3. **Professional Branding** - Consistent naming and documentation
4. **Developer Experience** - Proper package structure and testing infrastructure

### Upgrade Path

This is the initial stable release. Future versions will maintain backward compatibility for:
- Configuration file formats
- CLI argument structure  
- Output file formats
- Python API interfaces

### Support

- **Documentation**: See `docs/` directory for comprehensive guides
- **Testing**: Run `python3 -m pytest` for full test suite
- **Issues**: Report via project issue tracker
- **Coverage**: View `htmlcov/index.html` for detailed coverage reports

---

## Contributing

When contributing to this project, please:

1. Add changelog entries for all user-facing changes
2. Follow [Conventional Commits](https://www.conventionalcommits.org/) for commit messages
3. Update version numbers according to [Semantic Versioning](https://semver.org/)
4. Include tests for new features and bug fixes
5. Update documentation as needed

### Changelog Categories

- **Added** - New features
- **Changed** - Changes in existing functionality  
- **Deprecated** - Soon-to-be removed features
- **Removed** - Removed features
- **Fixed** - Bug fixes
- **Security** - Security improvements

---

*This changelog is automatically updated with each release and manually curated for clarity and completeness.*
