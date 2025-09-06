# Contributing to fictionEval

Thank you for your interest in contributing to fictionEval! This document provides guidelines for contributing to the project.

## 🚀 Quick Start for Contributors

1. **Fork the repository** and clone your fork locally
2. **Set up development environment**:
   ```bash
   cd fictionEval
   pip install -e .[dev,test]
   ```
3. **Run tests** to ensure everything works:
   ```bash
   pytest tests/ --cov=pipeline --cov=config
   ```

## 🛠 Development Setup

### Prerequisites
- Python 3.8 or higher
- LM Studio installed and configured
- Git for version control

### Installation for Development
```bash
# Clone your fork
git clone https://github.com/yourusername/fictioneval.git
cd fictioneval

# Install in development mode with all extras
pip install -e .[dev,test]

# Verify installation
python -m pytest tests/ -v
```

## 🧪 Testing

We maintain high code quality with comprehensive testing:

### Running Tests
```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=pipeline --cov=config --cov-report=html

# Run specific test categories
pytest tests/test_quality_control.py -v
pytest tests/test_story_generator.py -k "test_generation"
```

### Test Requirements
- **All new code must have tests** with minimum 90% coverage
- **Integration tests** for new pipeline components
- **Performance tests** for optimization changes
- **Edge case testing** for error handling

Current test coverage: **93%** (376 tests passing)

### Test Structure
- `tests/test_*.py` - Unit and integration tests
- `tests/conftest.py` - Shared test fixtures
- `tests/data/` - Test data files

## 📝 Code Style

We follow Python best practices and maintain consistency:

### Formatting
```bash
# Format code with Black
black pipeline/ tests/ *.py

# Check style with flake8
flake8 pipeline/ tests/

# Type checking with mypy
mypy pipeline/
```

### Style Guidelines
- **PEP 8** compliance with 100-character line limit
- **Type hints** for all public functions
- **Comprehensive docstrings** with examples
- **Meaningful variable names** and clear logic flow

## 🔧 Development Guidelines

### Code Organization
- **Modular design**: Each module has single responsibility
- **Clear interfaces**: Well-defined APIs between components
- **Error handling**: Comprehensive error recovery and logging
- **Performance**: Optimize for both speed and memory usage

### Adding Features
1. **Create issue** describing the feature/bug
2. **Design discussion** in issue comments
3. **Implementation** in feature branch
4. **Tests** with good coverage
5. **Documentation** updates
6. **Pull request** with clear description

### Pipeline Architecture
```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  Story          │    │  Story           │    │  Output         │
│  Generator      │────▶  Evaluator      │────▶  Manager        │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  Model          │    │  Quality         │    │  Export         │
│  Manager        │    │  Control         │    │  Formats        │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

## 📋 Pull Request Process

### Before Submitting
- [ ] Tests pass locally: `pytest tests/`
- [ ] Code coverage maintained: `pytest --cov=pipeline --cov=config`
- [ ] Code formatted: `black .`
- [ ] No linting errors: `flake8`
- [ ] Documentation updated
- [ ] Changelog entry added (if applicable)

### PR Description Template
```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix (non-breaking change)
- [ ] New feature (non-breaking change)
- [ ] Breaking change
- [ ] Documentation update

## Testing
- [ ] Unit tests added/updated
- [ ] Integration tests pass
- [ ] Manual testing completed

## Checklist
- [ ] Code follows style guidelines
- [ ] Self-review completed
- [ ] Documentation updated
- [ ] Tests added for new functionality
```

## 🐛 Bug Reports

### Creating Issues
Please include:
- **Clear description** of the problem
- **Steps to reproduce** the issue
- **Expected vs actual behavior**
- **Environment details** (Python version, OS, LM Studio version)
- **Log outputs** (with sensitive data removed)
- **Minimal code example** if applicable

### Issue Labels
- `bug` - Something isn't working
- `enhancement` - New feature request
- `documentation` - Documentation improvements
- `good-first-issue` - Good for newcomers
- `help-wanted` - Community assistance needed

## 🏗 Architecture Contributions

### Core Components
- **Story Generator**: Handles prompt processing and story creation
- **Story Evaluator**: Multi-criteria evaluation with quality control
- **Model Manager**: LM Studio integration and model lifecycle
- **Quality Control**: Comprehensive validation and retry logic
- **Output Manager**: Export formats and statistical analysis

### Performance Considerations
- **Memory efficiency**: Proper resource management
- **Batch processing**: Optimized for multiple models/stories
- **Error resilience**: Graceful failure handling
- **Progress tracking**: Real-time feedback for long operations

## 🤝 Community Guidelines

### Communication
- **Be respectful** and constructive in all interactions
- **Ask questions** if anything is unclear
- **Share knowledge** and help other contributors
- **Provide feedback** on pull requests and issues

### Recognition
Contributors are recognized in:
- `README.md` acknowledgments section
- Release notes for significant contributions
- GitHub contributor statistics

## 📚 Resources

### Documentation
- [README.md](README.md) - Main project documentation
- [Architecture Decision Records](BATCH_ARCHITECTURE_DECISION.md)
- [Test Coverage Report](TESTING_COVERAGE_REPORT.md)
- [Project Index](WARP_PROJECT_INDEX.md)

### Getting Help
- **GitHub Issues** for bugs and feature requests
- **GitHub Discussions** for questions and ideas
- **Code review** feedback on pull requests

---

Thank you for contributing to fictionEval! Your efforts help make LLM benchmarking more accessible and reliable for the research community.
