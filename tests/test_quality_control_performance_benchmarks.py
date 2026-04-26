"""
Performance benchmarks for quality control system.

This module provides detailed performance tests and benchmarks to measure
the impact of quality control on evaluation throughput and resource usage.
"""

import pytest
import time
import statistics
import threading
import queue
from unittest.mock import Mock
from typing import List, Dict, Any
import psutil
import os

from pipeline.quality_control import (
    QualityController, QualityControlConfig, QualityResult, 
    QualityCategory, RetryPolicy, QualityMetrics, StopReasonAnalyzer
)
from pipeline.story_evaluator import StoryEvaluator
from config.pipeline_config import EvaluationConfig


def valid_story(title: str) -> str:
    return (
        f"Title: {title}\n\n"
        "The train arrived before dawn, and Mara stepped onto the platform with only a canvas bag and a sealed letter. "
        "She followed the empty street to the harbor, where the tide was already pulling hard against the docks. "
        "By sunrise she understood why the town had asked for her and why she could not leave unchanged."
    )


class PerformanceBenchmark:
    """Helper class for performance benchmarking."""
    
    def __init__(self, name: str):
        self.name = name
        self.start_time = None
        self.end_time = None
        self.memory_start = None
        self.memory_end = None
    
    def __enter__(self):
        process = psutil.Process(os.getpid())
        self.memory_start = process.memory_info().rss / 1024 / 1024  # MB
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        process = psutil.Process(os.getpid())
        self.memory_end = process.memory_info().rss / 1024 / 1024  # MB
    
    @property
    def duration(self) -> float:
        return self.end_time - self.start_time if self.end_time and self.start_time else 0
    
    @property
    def memory_delta(self) -> float:
        return self.memory_end - self.memory_start if self.memory_end and self.memory_start else 0
    
    def print_results(self):
        print(f"{self.name}:")
        print(f"  Duration: {self.duration:.4f}s")
        print(f"  Memory Delta: {self.memory_delta:.2f}MB")


class TestQualityControlPerformanceBenchmarks:
    """Comprehensive performance benchmarks for quality control system."""
    
    @pytest.fixture
    def mock_model_manager_fast(self):
        """Create a fast mock ModelManager for performance testing."""
        manager = Mock()
        manager.query_for_evaluation.return_value = (
            '{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good"}',
            {'stop_reason': 'stop', 'completion_tokens': 40, 'tokens_per_second': 50.0}
        )
        return manager
    
    @pytest.fixture
    def mock_model_manager_with_retries(self):
        """Create a mock ModelManager that simulates retry scenarios."""
        manager = Mock()
        
        def side_effect(*args, **kwargs):
            # 30% chance of incomplete response requiring retry
            import random
            if random.random() < 0.3:
                return ('{"grammar": 4, "engagement":', {'stop_reason': 'length', 'completion_tokens': 15})
            else:
                return ('{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good"}',
                       {'stop_reason': 'stop', 'completion_tokens': 40})
        
        manager.query_for_evaluation.side_effect = side_effect
        return manager
    
    def test_baseline_evaluation_performance(self, mock_model_manager_fast):
        """Benchmark baseline evaluation performance without quality control."""
        evaluator = StoryEvaluator(mock_model_manager_fast)
        evaluation_config = EvaluationConfig()
        
        stories = [
            {'id': i, 'story': valid_story(f'Story {i}'), 'prompt': f'Prompt {i}', 'model': 'test-model'}
            for i in range(1000)
        ]
        
        with PerformanceBenchmark("Baseline Evaluation (1000 stories, no QC)") as benchmark:
            results = evaluator.evaluate_stories(stories, evaluation_config, "test-model")
        
        benchmark.print_results()
        
        # Performance assertions
        assert len(results) == 1000
        assert benchmark.duration < 10.0, f"Baseline too slow: {benchmark.duration:.2f}s"
        assert benchmark.memory_delta < 50, f"Baseline memory usage too high: {benchmark.memory_delta:.2f}MB"
        
        # Calculate throughput
        throughput = len(stories) / benchmark.duration
        print(f"  Throughput: {throughput:.1f} evaluations/second")
        
        return benchmark.duration, benchmark.memory_delta, throughput
    
    def test_quality_control_evaluation_performance(self, mock_model_manager_fast):
        """Benchmark evaluation performance with quality control enabled."""
        quality_config = QualityControlConfig(enabled=True)
        evaluator = StoryEvaluator(mock_model_manager_fast, quality_config)
        evaluation_config = EvaluationConfig()
        
        stories = [
            {'id': i, 'story': valid_story(f'Story {i}'), 'prompt': f'Prompt {i}', 'model': 'test-model'}
            for i in range(1000)
        ]
        
        with PerformanceBenchmark("Quality Control Evaluation (1000 stories)") as benchmark:
            results = evaluator.evaluate_stories(stories, evaluation_config, "test-model")
        
        benchmark.print_results()
        
        # Performance assertions
        assert len(results) == 1000
        assert benchmark.duration < 12.0, f"QC evaluation too slow: {benchmark.duration:.2f}s"
        assert benchmark.memory_delta < 60, f"QC memory usage too high: {benchmark.memory_delta:.2f}MB"
        
        # Verify quality control was applied
        assert all(result.quality_result is not None for result in results)
        
        # Calculate throughput
        throughput = len(stories) / benchmark.duration
        print(f"  Throughput: {throughput:.1f} evaluations/second")
        
        return benchmark.duration, benchmark.memory_delta, throughput
    
    def test_quality_control_overhead_comparison(self, mock_model_manager_fast):
        """Compare performance overhead of quality control vs baseline."""
        baseline_duration, baseline_memory, baseline_throughput = \
            self.test_baseline_evaluation_performance(mock_model_manager_fast)
        
        qc_duration, qc_memory, qc_throughput = \
            self.test_quality_control_evaluation_performance(mock_model_manager_fast)
        
        # Calculate overhead percentages
        duration_overhead = ((qc_duration - baseline_duration) / baseline_duration) * 100
        memory_overhead = ((qc_memory - baseline_memory) / baseline_memory) * 100 if baseline_memory > 0 else 0
        throughput_reduction = ((baseline_throughput - qc_throughput) / baseline_throughput) * 100
        
        print(f"\nQuality Control Overhead Analysis:")
        print(f"  Duration Overhead: {duration_overhead:.2f}%")
        print(f"  Memory Overhead: {memory_overhead:.2f}%")
        print(f"  Throughput Reduction: {throughput_reduction:.2f}%")
        
        # Overhead should be acceptable
        assert duration_overhead < 25, f"Duration overhead too high: {duration_overhead:.2f}%"
        assert memory_overhead < 500, f"Memory overhead too high: {memory_overhead:.2f}%"
        assert throughput_reduction < 25, f"Throughput reduction too high: {throughput_reduction:.2f}%"
    
    def test_retry_performance_impact(self, mock_model_manager_with_retries):
        """Benchmark performance impact of retry operations."""
        quality_config = QualityControlConfig(
            enabled=True,
            retry_policy=RetryPolicy(
                max_retries=2,
                retry_delay=0.01,  # Minimal delay for testing
                retry_on_incomplete=True
            )
        )
        evaluator = StoryEvaluator(mock_model_manager_with_retries, quality_config)
        evaluation_config = EvaluationConfig()
        
        stories = [
            {'id': i, 'story': valid_story(f'Story {i}'), 'prompt': f'Prompt {i}', 'model': 'test-model'}
            for i in range(500)  # Smaller set due to retries
        ]
        
        with PerformanceBenchmark("Evaluation with Retries (500 stories)") as benchmark:
            results = evaluator.evaluate_stories(stories, evaluation_config, "test-model")
        
        benchmark.print_results()
        
        # Analyze retry statistics
        retry_counts = [result.retry_count for result in results]
        total_retries = sum(retry_counts)
        retry_rate = (len([c for c in retry_counts if c > 0]) / len(retry_counts)) * 100
        
        print(f"  Total Retries: {total_retries}")
        print(f"  Retry Rate: {retry_rate:.1f}%")
        print(f"  Average Retries per Story: {statistics.mean(retry_counts):.2f}")
        
        # Performance with retries should still be reasonable
        throughput = len(stories) / benchmark.duration
        print(f"  Throughput with Retries: {throughput:.1f} evaluations/second")
        
        assert benchmark.duration < 15.0, f"Retry performance too slow: {benchmark.duration:.2f}s"
        assert throughput > 30, f"Retry throughput too low: {throughput:.1f} eval/s"
    
    def test_concurrent_evaluation_performance(self, mock_model_manager_fast):
        """Benchmark concurrent evaluation performance with quality control."""
        quality_config = QualityControlConfig(enabled=True)
        evaluation_config = EvaluationConfig()
        
        def worker(stories_batch, results_queue, errors_queue):
            try:
                evaluator = StoryEvaluator(mock_model_manager_fast, quality_config)
                results = evaluator.evaluate_stories(stories_batch, evaluation_config, "test-model")
                results_queue.put(results)
            except Exception as e:
                errors_queue.put(e)
        
        # Create batches for concurrent processing
        total_stories = 1000
        num_threads = 4
        batch_size = total_stories // num_threads
        
        story_batches = []
        for i in range(num_threads):
            start_idx = i * batch_size
            end_idx = start_idx + batch_size if i < num_threads - 1 else total_stories
            batch = [
                {'id': j, 'story': valid_story(f'Story {j}'), 'prompt': f'Prompt {j}', 'model': 'test-model'}
                for j in range(start_idx, end_idx)
            ]
            story_batches.append(batch)
        
        results_queue = queue.Queue()
        errors_queue = queue.Queue()
        
        with PerformanceBenchmark(f"Concurrent Evaluation ({num_threads} threads, {total_stories} stories)") as benchmark:
            threads = []
            for batch in story_batches:
                thread = threading.Thread(target=worker, args=(batch, results_queue, errors_queue))
                threads.append(thread)
                thread.start()
            
            for thread in threads:
                thread.join()
        
        benchmark.print_results()
        
        # Verify results
        assert errors_queue.empty(), f"Concurrent evaluation errors: {list(errors_queue.queue)}"
        assert results_queue.qsize() == num_threads
        
        # Collect all results
        all_results = []
        while not results_queue.empty():
            batch_results = results_queue.get()
            all_results.extend(batch_results)
        
        assert len(all_results) == total_stories
        
        # Calculate concurrent throughput
        concurrent_throughput = total_stories / benchmark.duration
        print(f"  Concurrent Throughput: {concurrent_throughput:.1f} evaluations/second")
        
        # Concurrent processing should be faster than sequential
        assert concurrent_throughput > 200, f"Concurrent throughput too low: {concurrent_throughput:.1f} eval/s"
    
    def test_quality_metrics_performance_at_scale(self):
        """Benchmark quality metrics performance with large datasets."""
        metrics = QualityMetrics()
        
        # Test recording performance
        num_evaluations = 10000
        
        with PerformanceBenchmark(f"Quality Metrics Recording ({num_evaluations} evaluations)") as record_benchmark:
            for i in range(num_evaluations):
                category = [QualityCategory.COMPLETE, QualityCategory.INCOMPLETE, 
                           QualityCategory.UNRELIABLE, QualityCategory.UNKNOWN][i % 4]
                stop_reason = ['stop', 'length', 'error', 'unknown'][i % 4]
                
                result = QualityResult(
                    category=category,
                    stop_reason=stop_reason,
                    confidence_score=0.8,
                    issues=['test issue'] if i % 3 == 0 else [],
                    recommendations=['test rec'] if i % 5 == 0 else []
                )
                
                model_key = f"model-{i % 50}"  # 50 different models
                metrics.record_evaluation(result, model_key)
        
        record_benchmark.print_results()
        
        # Test reporting performance
        with PerformanceBenchmark("Quality Metrics Reporting") as report_benchmark:
            quality_rate = metrics.get_quality_rate()
            trends = metrics.get_quality_trends()
            issues = metrics.detect_systematic_issues()
            distribution = metrics.get_quality_distribution_analysis()
            
            # Generate model summaries
            model_summaries = []
            for model_key in list(metrics.model_quality_stats.keys())[:10]:  # Test first 10 models
                summary = metrics.get_model_quality_summary(model_key)
                model_summaries.append(summary)
        
        report_benchmark.print_results()
        
        # Performance assertions
        recording_rate = num_evaluations / record_benchmark.duration
        print(f"  Recording Rate: {recording_rate:.0f} evaluations/second")
        
        assert record_benchmark.duration < 5.0, f"Metrics recording too slow: {record_benchmark.duration:.2f}s"
        assert report_benchmark.duration < 1.0, f"Metrics reporting too slow: {report_benchmark.duration:.2f}s"
        assert recording_rate > 2000, f"Recording rate too low: {recording_rate:.0f} eval/s"
        
        # Verify correctness
        assert metrics.total_evaluations == num_evaluations
        assert len(metrics.model_quality_stats) == 50
        assert 0.0 <= quality_rate <= 1.0
    
    def test_stop_reason_analyzer_performance(self):
        """Benchmark StopReasonAnalyzer performance."""
        analyzer = StopReasonAnalyzer()
        
        # Test stop reason analysis performance
        stop_reasons = ['stop', 'length', 'error', 'timeout', 'eos', 'unknown'] * 1000
        
        with PerformanceBenchmark("Stop Reason Analysis (6000 analyses)") as benchmark:
            results = []
            for stop_reason in stop_reasons:
                category = analyzer.analyze_stop_reason(stop_reason)
                results.append(category)
        
        benchmark.print_results()
        
        analysis_rate = len(stop_reasons) / benchmark.duration
        print(f"  Analysis Rate: {analysis_rate:.0f} analyses/second")
        
        assert benchmark.duration < 0.5, f"Stop reason analysis too slow: {benchmark.duration:.2f}s"
        assert analysis_rate > 10000, f"Analysis rate too low: {analysis_rate:.0f} analyses/s"
        
        # Test response completeness assessment performance
        responses = [
            '{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good"}',
            '{"grammar": 4, "engagement":',
            'Error occurred',
            '{"grammar": 4, "engagement": 3}',
            ''
        ] * 200
        
        criteria = ['grammar', 'engagement', 'originality', 'character']
        
        with PerformanceBenchmark("Response Completeness Assessment (1000 assessments)") as benchmark:
            completeness_results = []
            for response in responses:
                completeness = analyzer.assess_response_completeness(response, criteria)
                completeness_results.append(completeness)
        
        benchmark.print_results()
        
        assessment_rate = len(responses) / benchmark.duration
        print(f"  Assessment Rate: {assessment_rate:.0f} assessments/second")
        
        assert benchmark.duration < 2.0, f"Completeness assessment too slow: {benchmark.duration:.2f}s"
        assert assessment_rate > 500, f"Assessment rate too low: {assessment_rate:.0f} assess/s"
    
    def test_memory_efficiency_with_large_batches(self, mock_model_manager_fast):
        """Test memory efficiency with very large evaluation batches."""
        quality_config = QualityControlConfig(enabled=True)
        evaluator = StoryEvaluator(mock_model_manager_fast, quality_config)
        evaluation_config = EvaluationConfig()
        
        # Test with increasingly large batches
        batch_sizes = [100, 500, 1000, 2000, 5000]
        memory_usage = []
        
        for batch_size in batch_sizes:
            stories = [
                {'id': i, 'story': valid_story(f'Story {i}'), 'prompt': f'Prompt {i}', 'model': 'test-model'}
                for i in range(batch_size)
            ]
            
            process = psutil.Process(os.getpid())
            memory_before = process.memory_info().rss / 1024 / 1024  # MB
            
            results = evaluator.evaluate_stories(stories, evaluation_config, "test-model")
            
            memory_after = process.memory_info().rss / 1024 / 1024  # MB
            memory_delta = memory_after - memory_before
            memory_per_story = memory_delta / batch_size
            
            memory_usage.append({
                'batch_size': batch_size,
                'memory_delta': memory_delta,
                'memory_per_story': memory_per_story
            })
            
            print(f"Batch size {batch_size}: {memory_delta:.2f}MB total, {memory_per_story:.4f}MB per story")
            
            # Memory per story should remain relatively constant (good scaling)
            assert memory_per_story < 0.1, f"Memory per story too high: {memory_per_story:.4f}MB"
            
            # Clean up results to free memory
            del results
            del stories
        
        # Verify memory scaling is reasonable
        memory_per_story_values = [usage['memory_per_story'] for usage in memory_usage]
        memory_variance = statistics.variance(memory_per_story_values)
        
        print(f"Memory per story variance: {memory_variance:.6f}")
        assert memory_variance < 0.001, f"Memory scaling variance too high: {memory_variance:.6f}"
    
    def test_quality_control_configuration_performance(self):
        """Test performance impact of different quality control configurations."""
        configurations = [
            ("Minimal QC", QualityControlConfig(
                enabled=True,
                retry_policy=RetryPolicy(max_retries=1),
                quality_reporting=False
            )),
            ("Standard QC", QualityControlConfig(
                enabled=True,
                retry_policy=RetryPolicy(max_retries=2),
                quality_reporting=True
            )),
            ("Aggressive QC", QualityControlConfig(
                enabled=True,
                retry_policy=RetryPolicy(max_retries=3, retry_delay=0.1),
                quality_reporting=True,
                auto_adjust_parameters=True
            ))
        ]
        
        mock_manager = Mock()
        mock_manager.query_for_evaluation.return_value = (
            '{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good"}',
            {'stop_reason': 'stop', 'completion_tokens': 40}
        )
        
        stories = [
            {'id': i, 'story': valid_story(f'Story {i}'), 'prompt': f'Prompt {i}', 'model': 'test-model'}
            for i in range(500)
        ]
        evaluation_config = EvaluationConfig()
        
        performance_results = []
        
        for config_name, quality_config in configurations:
            evaluator = StoryEvaluator(mock_manager, quality_config)
            
            with PerformanceBenchmark(f"{config_name} Configuration (500 stories)") as benchmark:
                results = evaluator.evaluate_stories(stories, evaluation_config, "test-model")
            
            benchmark.print_results()
            
            throughput = len(stories) / benchmark.duration
            performance_results.append({
                'config': config_name,
                'duration': benchmark.duration,
                'memory': benchmark.memory_delta,
                'throughput': throughput
            })
            
            # Reset mock for next test
            mock_manager.reset_mock()
            mock_manager.query_for_evaluation.return_value = (
                '{"grammar": 4, "engagement": 3, "originality": 5, "character": 4, "summary": "Good"}',
                {'stop_reason': 'stop', 'completion_tokens': 40}
            )
        
        # Compare performance across configurations
        print("\nConfiguration Performance Comparison:")
        for result in performance_results:
            print(f"  {result['config']}: {result['throughput']:.1f} eval/s, "
                  f"{result['duration']:.2f}s, {result['memory']:.1f}MB")
        
        # All configurations should maintain reasonable performance
        for result in performance_results:
            assert result['throughput'] > 50, f"{result['config']} throughput too low: {result['throughput']:.1f}"
            assert result['duration'] < 15, f"{result['config']} duration too high: {result['duration']:.2f}s"


if __name__ == "__main__":
    # Run performance benchmarks
    pytest.main([__file__, "-v", "-s"])  # -s to show print output
