#!/usr/bin/env python3
"""
Comprehensive integration test runner for Story Pipeline Integration.

This script runs all integration tests including:
- Unit-style integration tests (test_integration.py)
- Pipeline compatibility tests (test_pipeline_compatibility.py)
- CSV structure compatibility tests (test_csv_structure_compatibility.py)
"""

import subprocess
import sys
import os
from pathlib import Path


def run_command(command, description):
    """Run a command and return success status"""
    print(f"\n{'='*60}")
    print(f"🧪 {description}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(command)}")
    print()
    
    try:
        result = subprocess.run(command, capture_output=False, text=True)
        success = result.returncode == 0
        
        if success:
            print(f"\n✅ {description} - PASSED")
        else:
            print(f"\n❌ {description} - FAILED (exit code: {result.returncode})")
        
        return success
        
    except Exception as e:
        print(f"\n💥 {description} - CRASHED: {e}")
        return False


def check_dependencies():
    """Check that required dependencies are available"""
    print("🔍 Checking dependencies...")
    
    required_modules = [
        'pandas',
        'tqdm',
        'unittest',
        'tempfile',
        'json',
        'pathlib'
    ]
    
    missing_modules = []
    
    for module in required_modules:
        try:
            __import__(module)
            print(f"  ✅ {module}")
        except ImportError:
            print(f"  ❌ {module} (missing)")
            missing_modules.append(module)
    
    if missing_modules:
        print(f"\n⚠️  Missing required modules: {missing_modules}")
        print("Please install missing dependencies before running tests.")
        return False
    
    print("✅ All required dependencies are available")
    return True


def check_test_files():
    """Check that all test files exist"""
    print("\n🔍 Checking test files...")
    
    required_files = [
        'tests/test_integration.py',
        'tests/test_pipeline_compatibility.py', 
        'tests/test_csv_structure_compatibility.py',
        'story_pipeline.py',
        'config/pipeline_config.py',
        'pipeline/model_manager.py',
        'pipeline/story_generator.py',
        'pipeline/story_evaluator.py',
        'pipeline/output_manager.py'
    ]
    
    missing_files = []
    
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"  ✅ {file_path}")
        else:
            print(f"  ❌ {file_path} (missing)")
            missing_files.append(file_path)
    
    if missing_files:
        print(f"\n⚠️  Missing required files: {missing_files}")
        return False
    
    print("✅ All required test files are present")
    return True


def main():
    """Run all integration tests"""
    print("🚀 Story Pipeline Integration - Comprehensive Test Suite")
    print("="*60)
    
    # Check prerequisites
    if not check_dependencies():
        return 1
    
    if not check_test_files():
        return 1
    
    # Define test suites
    test_suites = [
        {
            'command': [sys.executable, '-m', 'pytest', 'tests/test_integration.py', '-v'],
            'description': 'Unit-style Integration Tests (pytest)',
            'required': True
        },
        {
            'command': [sys.executable, 'tests/test_pipeline_compatibility.py'],
            'description': 'Pipeline Compatibility Tests',
            'required': True
        },
        {
            'command': [sys.executable, 'tests/test_csv_structure_compatibility.py'],
            'description': 'CSV Structure Compatibility Tests',
            'required': True
        }
    ]
    
    # Run all test suites
    results = {}
    
    for test_suite in test_suites:
        success = run_command(test_suite['command'], test_suite['description'])
        results[test_suite['description']] = success
    
    # Summary
    print("\n" + "="*60)
    print("📋 COMPREHENSIVE TEST SUMMARY")
    print("="*60)
    
    passed = 0
    total = len(test_suites)
    
    for description, success in results.items():
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} {description}")
        if success:
            passed += 1
    
    print(f"\n🎯 Overall Results: {passed}/{total} test suites passed")
    
    if passed == total:
        print("\n🎉 ALL INTEGRATION TESTS PASSED!")
        print("✨ The Story Pipeline Integration is ready for production use")
        print("\n📋 Validated Features:")
        print("  ✅ End-to-end pipeline execution")
        print("  ✅ Backward compatibility with existing prompt files")
        print("  ✅ CSV output compatibility with plot_model_comparisons.py")
        print("  ✅ Model switching and resource cleanup")
        print("  ✅ Error handling and graceful recovery")
        print("  ✅ Multiple prompt format support")
        print("  ✅ Output format validation")
        
        return 0
    else:
        print(f"\n⚠️  {total - passed} test suite(s) failed")
        print("Please review the test output above for details.")
        return 1


if __name__ == "__main__":
    sys.exit(main())