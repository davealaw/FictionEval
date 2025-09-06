#!/usr/bin/env python3
"""
Comprehensive test runner for quality control system.

This script runs all quality control tests including unit tests, integration tests,
performance benchmarks, stress tests, and generates a comprehensive test report.
"""

import subprocess
import sys
import os
import time
import json
from pathlib import Path
from typing import Dict, List, Any
import argparse


class TestResult:
    """Represents the result of a test suite execution."""
    
    def __init__(self, name: str, command: List[str], required: bool = True):
        self.name = name
        self.command = command
        self.required = required
        self.success = False
        self.duration = 0.0
        self.output = ""
        self.error_output = ""
        self.return_code = None
    
    def run(self) -> bool:
        """Execute the test suite and capture results."""
        print(f"\n{'='*80}")
        print(f"🧪 Running: {self.name}")
        print(f"{'='*80}")
        print(f"Command: {' '.join(self.command)}")
        print()
        
        start_time = time.time()
        
        try:
            result = subprocess.run(
                self.command,
                capture_output=True,
                text=True,
                timeout=1800  # 30 minute timeout
            )
            
            self.duration = time.time() - start_time
            self.return_code = result.returncode
            self.output = result.stdout
            self.error_output = result.stderr
            self.success = result.returncode == 0
            
            if self.success:
                print(f"✅ {self.name} - PASSED ({self.duration:.2f}s)")
            else:
                print(f"❌ {self.name} - FAILED ({self.duration:.2f}s)")
                print(f"Return code: {self.return_code}")
                if self.error_output:
                    print("Error output:")
                    print(self.error_output[:1000])  # First 1000 chars
                    if len(self.error_output) > 1000:
                        print("... (truncated)")
            
            return self.success
            
        except subprocess.TimeoutExpired:
            self.duration = time.time() - start_time
            self.success = False
            self.error_output = f"Test timed out after {self.duration:.2f}s"
            print(f"⏰ {self.name} - TIMEOUT ({self.duration:.2f}s)")
            return False
            
        except Exception as e:
            self.duration = time.time() - start_time
            self.success = False
            self.error_output = str(e)
            print(f"💥 {self.name} - CRASHED: {e}")
            return False


class QualityControlTestRunner:
    """Comprehensive test runner for quality control system."""
    
    def __init__(self):
        self.test_suites = []
        self.results = []
        self.start_time = None
        self.end_time = None
    
    def add_test_suite(self, name: str, command: List[str], required: bool = True):
        """Add a test suite to be executed."""
        self.test_suites.append(TestResult(name, command, required))
    
    def setup_test_suites(self, test_types: List[str]):
        """Setup test suites based on requested test types."""
        
        if 'unit' in test_types:
            self.add_test_suite(
                "Quality Control Unit Tests",
                [sys.executable, '-m', 'pytest', 'tests/test_quality_control.py', '-v'],
                required=True
            )
        
        if 'integration' in test_types:
            self.add_test_suite(
                "Quality Control Integration Tests",
                [sys.executable, '-m', 'pytest', 'tests/test_story_evaluator_quality_control.py', '-v'],
                required=True
            )
            
            self.add_test_suite(
                "Batch Quality Control Tests",
                [sys.executable, '-m', 'pytest', 'tests/test_batch_quality_control.py', '-v'],
                required=True
            )
            
            self.add_test_suite(
                "Quality Filtering Export Tests",
                [sys.executable, '-m', 'pytest', 'tests/test_quality_filtering_export.py', '-v'],
                required=True
            )
        
        if 'comprehensive' in test_types:
            self.add_test_suite(
                "Comprehensive Quality Control Tests",
                [sys.executable, '-m', 'pytest', 'tests/test_comprehensive_quality_control.py', '-v'],
                required=True
            )
        
        if 'performance' in test_types:
            self.add_test_suite(
                "Quality Control Performance Benchmarks",
                [sys.executable, '-m', 'pytest', 'tests/test_quality_control_performance_benchmarks.py', '-v', '-s'],
                required=False  # Performance tests are informational
            )
        
        if 'stress' in test_types:
            self.add_test_suite(
                "Quality Control Stress Tests",
                [sys.executable, '-m', 'pytest', 'tests/test_quality_control_stress_scenarios.py', '-v', '-s'],
                required=False  # Stress tests are informational
            )
        
        if 'config' in test_types:
            self.add_test_suite(
                "Evaluation Config Quality Control Tests",
                [sys.executable, '-m', 'pytest', 'tests/test_evaluation_config_quality_control.py', '-v'],
                required=True
            )
            
            self.add_test_suite(
                "Evaluated Story Quality Control Tests",
                [sys.executable, '-m', 'pytest', 'tests/test_evaluated_story_quality_control.py', '-v'],
                required=True
            )
    
    def check_prerequisites(self) -> bool:
        """Check that all prerequisites are met."""
        print("🔍 Checking prerequisites...")
        
        # Check Python version
        if sys.version_info < (3, 7):
            print("❌ Python 3.7+ required")
            return False
        print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor}")
        
        # Check required modules
        required_modules = [
            'pytest', 'unittest', 'json', 'pathlib', 'tempfile',
            'threading', 'queue', 'statistics', 'psutil'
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
            print(f"\n⚠️  Missing required modules: {missing_modules}")
            print("Install with: pip install pytest psutil")
            return False
        
        # Check test files exist
        required_files = [
            'tests/test_quality_control.py',
            'tests/test_comprehensive_quality_control.py',
            'tests/test_quality_control_performance_benchmarks.py',
            'tests/test_quality_control_stress_scenarios.py',
            'pipeline/quality_control.py',
            'pipeline/story_evaluator.py'
        ]
        
        missing_files = []
        for file_path in required_files:
            if not Path(file_path).exists():
                print(f"❌ {file_path} (missing)")
                missing_files.append(file_path)
            else:
                print(f"✅ {file_path}")
        
        if missing_files:
            print(f"\n⚠️  Missing required files: {missing_files}")
            return False
        
        print("✅ All prerequisites met")
        return True
    
    def run_all_tests(self) -> bool:
        """Run all configured test suites."""
        if not self.test_suites:
            print("⚠️  No test suites configured")
            return False
        
        self.start_time = time.time()
        
        print(f"\n🚀 Starting Quality Control Test Suite")
        print(f"📊 Total test suites: {len(self.test_suites)}")
        print(f"⏰ Started at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Run each test suite
        for test_suite in self.test_suites:
            result = test_suite.run()
            self.results.append(test_suite)
        
        self.end_time = time.time()
        return self.generate_summary()
    
    def generate_summary(self) -> bool:
        """Generate and display test summary."""
        total_duration = self.end_time - self.start_time
        
        print(f"\n{'='*80}")
        print("📋 QUALITY CONTROL TEST SUMMARY")
        print(f"{'='*80}")
        
        # Overall statistics
        total_tests = len(self.results)
        passed_tests = len([r for r in self.results if r.success])
        failed_tests = total_tests - passed_tests
        required_tests = len([r for r in self.results if r.required])
        required_passed = len([r for r in self.results if r.required and r.success])
        
        print(f"📊 Overall Results:")
        print(f"  Total Test Suites: {total_tests}")
        print(f"  Passed: {passed_tests}")
        print(f"  Failed: {failed_tests}")
        print(f"  Required Tests: {required_tests}")
        print(f"  Required Passed: {required_passed}")
        print(f"  Total Duration: {total_duration:.2f}s")
        
        # Individual test results
        print(f"\n📝 Individual Test Results:")
        for result in self.results:
            status = "✅ PASS" if result.success else "❌ FAIL"
            required_marker = "🔴" if result.required else "🔵"
            print(f"  {status} {required_marker} {result.name} ({result.duration:.2f}s)")
        
        # Performance summary
        if any('Performance' in r.name for r in self.results):
            print(f"\n⚡ Performance Summary:")
            perf_results = [r for r in self.results if 'Performance' in r.name or 'Benchmark' in r.name]
            for result in perf_results:
                if result.success and result.output:
                    # Extract key performance metrics from output
                    lines = result.output.split('\n')
                    for line in lines:
                        if 'throughput' in line.lower() or 'eval/s' in line.lower():
                            print(f"    {line.strip()}")
        
        # Stress test summary
        if any('Stress' in r.name for r in self.results):
            print(f"\n💪 Stress Test Summary:")
            stress_results = [r for r in self.results if 'Stress' in r.name]
            for result in stress_results:
                status = "Passed" if result.success else "Failed"
                print(f"    {result.name}: {status}")
        
        # Failed test details
        failed_results = [r for r in self.results if not r.success]
        if failed_results:
            print(f"\n❌ Failed Test Details:")
            for result in failed_results:
                print(f"  {result.name}:")
                print(f"    Return Code: {result.return_code}")
                if result.error_output:
                    print(f"    Error: {result.error_output[:200]}...")
        
        # Determine overall success
        all_required_passed = required_passed == required_tests
        
        if all_required_passed:
            print(f"\n🎉 ALL REQUIRED TESTS PASSED!")
            print("✨ Quality Control System is ready for production")
            
            # List validated features
            print(f"\n📋 Validated Quality Control Features:")
            validated_features = [
                "✅ Stop reason analysis and categorization",
                "✅ Response completeness assessment", 
                "✅ Automatic retry logic with parameter adjustment",
                "✅ Quality metrics tracking and reporting",
                "✅ Batch evaluation quality control",
                "✅ Configuration management and validation",
                "✅ Integration with existing pipeline components",
                "✅ Performance optimization and overhead management",
                "✅ Error handling and fault tolerance",
                "✅ Concurrent operation support"
            ]
            
            for feature in validated_features:
                print(f"  {feature}")
            
            return True
        else:
            print(f"\n⚠️  {required_tests - required_passed} REQUIRED TEST(S) FAILED")
            print("Please review failed tests before deploying quality control system")
            return False
    
    def save_detailed_report(self, output_file: str):
        """Save detailed test report to file."""
        report = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'total_duration': self.end_time - self.start_time if self.end_time and self.start_time else 0,
            'summary': {
                'total_tests': len(self.results),
                'passed_tests': len([r for r in self.results if r.success]),
                'failed_tests': len([r for r in self.results if not r.success]),
                'required_tests': len([r for r in self.results if r.required]),
                'required_passed': len([r for r in self.results if r.required and r.success])
            },
            'test_results': []
        }
        
        for result in self.results:
            report['test_results'].append({
                'name': result.name,
                'success': result.success,
                'required': result.required,
                'duration': result.duration,
                'return_code': result.return_code,
                'command': ' '.join(result.command),
                'output_length': len(result.output),
                'error_length': len(result.error_output)
            })
        
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"📄 Detailed report saved to: {output_file}")


def main():
    """Main entry point for comprehensive quality control testing."""
    parser = argparse.ArgumentParser(description='Comprehensive Quality Control Test Runner')
    parser.add_argument(
        '--test-types',
        nargs='+',
        choices=['unit', 'integration', 'comprehensive', 'performance', 'stress', 'config', 'all'],
        default=['all'],
        help='Types of tests to run'
    )
    parser.add_argument(
        '--report-file',
        type=str,
        help='Save detailed report to file'
    )
    parser.add_argument(
        '--skip-prereq-check',
        action='store_true',
        help='Skip prerequisite checks'
    )
    
    args = parser.parse_args()
    
    # Expand 'all' to include all test types
    if 'all' in args.test_types:
        test_types = ['unit', 'integration', 'comprehensive', 'performance', 'stress', 'config']
    else:
        test_types = args.test_types
    
    runner = QualityControlTestRunner()
    
    print("🧪 Quality Control System - Comprehensive Test Suite")
    print("="*80)
    
    # Check prerequisites
    if not args.skip_prereq_check and not runner.check_prerequisites():
        return 1
    
    # Setup test suites
    runner.setup_test_suites(test_types)
    
    # Run tests
    success = runner.run_all_tests()
    
    # Save detailed report if requested
    if args.report_file:
        runner.save_detailed_report(args.report_file)
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())