# Development Tools

This directory contains development utilities and testing scripts that are used for project maintenance but are not part of the core package.

## Files

- **aliases.sh** - Shell aliases for development convenience
- **project_manager.sh** - Project management and health check script
- **batch_communication.py** - Batch processing communication interface (experimental)
- **test_enhanced_batch_output.py** - Test script for batch output parsing
- **test_shared_state_integration.py** - Integration test for shared state functionality

## Usage

These tools are primarily for developers working on the fictionEval project itself:

```bash
# Load development aliases
source dev-tools/aliases.sh

# Run project health check
./dev-tools/project_manager.sh health

# Test output parsing
python dev-tools/test_enhanced_batch_output.py
```

## Note

These files are development utilities and not installed with the main package. They are excluded from the main package installation via `setup.py` and may have additional dependencies not listed in the main `requirements.txt`.
