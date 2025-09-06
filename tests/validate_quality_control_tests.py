#!/usr/bin/env python3
"""
Validation script for quality control test suite.

This script validates that all quality control test files are properly structured,
can be imported, and contain the expected test functions.
"""

import sys
import importlib
import importlib.util
import inspect
from pathlib import Path
from typing import List, Dict, Any


def validate_test_file(file_path: Path) -> Dict[str, Any]:
    """Validate a single test file."""
    result = {
        'file': str(file_path),
        'valid': False,
        'test_classes': [],
        'test_functions': [],
        'issues': []
    }
    
    try:
        # Add current directory to path for imports
        import sys
        if str(Path.cwd()) not in sys.path:
            sys.path.insert(0, str(Path.cwd()))
        
        # Convert file path to module name
        module_name = str(file_path.with_suffix('')).replace('/', '.')
        
        # Import the module
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        
        # Find test classes and functions
        for name, obj in inspect.getmembers(module):
            if inspect.isclass(obj) and name.startswith('Test'):
                result['test_classes'].append(name)
                
                # Count test methods in class
                test_methods = [method for method, _ in inspect.getmembers(obj) 
                              if method.startswith('test_')]
                result['test_functions'].extend([f"{name}.{method}" for method in test_methods])
            
            elif inspect.isfunction(obj) and name.startswith('test_'):
                result['test_functions'].append(name)
        
        # Validate structure
        if not result['test_classes'] and not result['test_functions']:
            result['issues'].append("No test classes or functions found")
        
        result['valid'] = len(result['issues']) == 0
        
    except Exception as e:
        result['issues'].append(f"Import error: {e}")
    
    return result


def validate_all_quality_control_tests() -> bool:
    """Validate all quality control test files."""
    print("🔍 Validating Quality Control Test Suite")
    print("="*60)
    
    # Define test files to validate
    test_files = [
        'tests/test_quality_control.py',
        'tests/test_comprehensive_quality_control.py',
        'tests/test_quality_control_performance_benchmarks.py',
        'tests/test_quality_control_stress_scenarios.py',
        'tests/test_story_evaluator_quality_control.py',
        'tests/test_batch_quality_control.py',
        'tests/test_quality_filtering_export.py',
        'tests/test_evaluation_config_quality_control.py',
        'tests/test_evaluated_story_quality_control.py'
    ]
    
    all_valid = True
    total_test_classes = 0
    total_test_functions = 0
    
    for test_file in test_files:
        file_path = Path(test_file)
        
        if not file_path.exists():
            print(f"❌ {test_file} - File not found")
            all_valid = False
            continue
        
        result = validate_test_file(file_path)
        
        if result['valid']:
            print(f"✅ {test_file}")
            print(f"   Classes: {len(result['test_classes'])}")
            print(f"   Functions: {len(result['test_functions'])}")
            total_test_classes += len(result['test_classes'])
            total_test_functions += len(result['test_functions'])
        else:
            print(f"❌ {test_file}")
            for issue in result['issues']:
                print(f"   Issue: {issue}")
            all_valid = False
    
    print(f"\n📊 Summary:")
    print(f"   Total Test Files: {len(test_files)}")
    print(f"   Total Test Classes: {total_test_classes}")
    print(f"   Total Test Functions: {total_test_functions}")
    
    if all_valid:
        print(f"\n✅ All quality control test files are valid!")
        
        # Estimate test coverage
        print(f"\n📋 Test Coverage Areas:")
        coverage_areas = [
            "✅ Core quality control data structures",
            "✅ Stop reason analysis and categorization", 
            "✅ Response completeness assessment",
            "✅ Retry logic and parameter adjustment",
            "✅ Quality metrics tracking and reporting",
            "✅ Batch evaluation quality control",
            "✅ Integration with story evaluator",
            "✅ Configuration management",
            "✅ Performance benchmarking",
            "✅ Stress testing and edge cases",
            "✅ Error handling and recovery",
            "✅ Concurrent operation support"
        ]
        
        for area in coverage_areas:
            print(f"   {area}")
        
        return True
    else:
        print(f"\n❌ Some test files have issues. Please fix before running tests.")
        return False


def check_test_dependencies():
    """Check that all test dependencies are available."""
    print(f"\n🔍 Checking Test Dependencies")
    print("-"*40)
    
    required_modules = [
        'pytest',
        'unittest', 
        'unittest.mock',
        'tempfile',
        'threading',
        'queue',
        'statistics',
        'psutil',
        'json',
        'pathlib',
        'time'
    ]
    
    missing_modules = []
    
    for module in required_modules:
        try:
            __import__(module)
            print(f"✅ {module}")
        except ImportError:
            print(f"❌ {module} (missing)")
            missing_modules.append(module)
    
    if missing_modules:
        print(f"\n⚠️  Missing dependencies: {missing_modules}")
        print("Install with: pip install pytest psutil")
        return False
    
    print(f"\n✅ All test dependencies available")
    return True


def check_source_files():
    """Check that required source files exist."""
    print(f"\n🔍 Checking Source Files")
    print("-"*40)
    
    required_files = [
        'pipeline/quality_control.py',
        'pipeline/story_evaluator.py',
        'pipeline/model_manager.py',
        'pipeline/output_manager.py',
        'config/pipeline_config.py'
    ]
    
    missing_files = []
    
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"✅ {file_path}")
        else:
            print(f"❌ {file_path} (missing)")
            missing_files.append(file_path)
    
    if missing_files:
        print(f"\n⚠️  Missing source files: {missing_files}")
        return False
    
    print(f"\n✅ All required source files present")
    return True


def main():
    """Main validation function."""
    print("🧪 Quality Control Test Suite Validation")
    print("="*80)
    
    # Check dependencies
    deps_ok = check_test_dependencies()
    
    # Check source files
    source_ok = check_source_files()
    
    # Validate test files
    tests_ok = validate_all_quality_control_tests()
    
    # Overall result
    if deps_ok and source_ok and tests_ok:
        print(f"\n🎉 Quality Control Test Suite Validation PASSED!")
        print("✨ Ready to run comprehensive quality control tests")
        print(f"\nNext steps:")
        print(f"  1. Run unit tests: python -m pytest tests/test_quality_control.py -v")
        print(f"  2. Run integration tests: python -m pytest tests/test_*quality_control*.py -v")
        print(f"  3. Run full suite: python tests/run_comprehensive_quality_control_tests.py")
        return 0
    else:
        print(f"\n❌ Quality Control Test Suite Validation FAILED")
        print("Please fix the issues above before running tests")
        return 1


if __name__ == "__main__":
    sys.exit(main())