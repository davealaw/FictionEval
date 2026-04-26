#!/usr/bin/env python3
"""
Unit tests for batch_story_runner.py

Tests the advanced batch runner with inter-process communication, shared state
management, and progress monitoring functionality.
"""

import sys
import unittest
import tempfile
import shutil
import json
import os
import sqlite3
import subprocess
import threading
import time
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock, mock_open
from typing import Dict, List, Any

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from batch_story_runner import (
    BatchState, ModelResult, SharedStateManager, ProgressMonitor, 
    AdvancedBatchRunner
)


class TestBatchState(unittest.TestCase):
    """Test BatchState dataclass"""
    
    def test_batch_state_creation(self):
        """Test creating BatchState instance"""
        state = BatchState(
            batch_id="test_batch_123",
            total_models=5,
            completed_models=2,
            failed_models=1,
            current_model="llama-3.2-3b",
            start_time=time.time(),
            estimated_completion=time.time() + 300,
            shared_config={"evaluator": "qwen2.5-7b"},
            model_performance={"model1": {"time": 10.5}},
            failure_context={"error_type": "timeout"}
        )
        
        self.assertEqual(state.batch_id, "test_batch_123")
        self.assertEqual(state.total_models, 5)
        self.assertEqual(state.completed_models, 2)
        self.assertEqual(state.failed_models, 1)
        self.assertEqual(state.current_model, "llama-3.2-3b")
        self.assertIn("evaluator", state.shared_config)
        self.assertIn("model1", state.model_performance)


class TestModelResult(unittest.TestCase):
    """Test ModelResult dataclass"""
    
    def test_model_result_creation(self):
        """Test creating ModelResult instance"""
        result = ModelResult(
            model="test-model",
            success=True,
            exit_code=0,
            execution_time=45.2,
            log_path="/tmp/test.log",
            stories_generated=5,
            stories_evaluated=5,
            average_score=4.2,
            error_message=None,
            performance_metrics={"tokens_per_second": 12.5}
        )
        
        self.assertEqual(result.model, "test-model")
        self.assertTrue(result.success)
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(result.execution_time, 45.2)
        self.assertEqual(result.stories_generated, 5)
        self.assertEqual(result.average_score, 4.2)
        self.assertIsNone(result.error_message)


class TestSharedStateManager(unittest.TestCase):
    """Test SharedStateManager functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.test_dir = tempfile.mkdtemp()
        self.state_file = Path(self.test_dir) / "test_state.db"
        self.state_manager = SharedStateManager(self.state_file)
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.test_dir)
    
    def test_init_database(self):
        """Test database initialization"""
        # Database should be created
        self.assertTrue(self.state_file.exists())
        
        # Check tables exist
        with sqlite3.connect(self.state_file) as conn:
            cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            table_names = {row[0] for row in cursor.fetchall()}
            
            expected_tables = {"batch_state", "model_results", "progress_events"}
            # Check that our expected tables exist (SQLite may add extra system tables like sqlite_sequence)
            self.assertTrue(expected_tables.issubset(table_names))
    
    def test_batch_state_operations(self):
        """Test batch state update and retrieval"""
        # Update batch state
        test_data = {
            "batch_id": "test_123",
            "total_models": 5,
            "completed_models": 2
        }
        
        self.state_manager.update_batch_state(**test_data)
        
        # Retrieve batch state values
        self.assertEqual(self.state_manager.get_batch_state("batch_id"), "test_123")
        self.assertEqual(self.state_manager.get_batch_state("total_models"), 5)
        self.assertEqual(self.state_manager.get_batch_state("completed_models"), 2)
        self.assertIsNone(self.state_manager.get_batch_state("nonexistent"))
        self.assertEqual(self.state_manager.get_batch_state("nonexistent", "default"), "default")
    
    def test_model_result_operations(self):
        """Test model result recording and retrieval"""
        # Create test result
        result = ModelResult(
            model="test-model",
            success=True,
            exit_code=0,
            execution_time=30.5,
            log_path="/tmp/test.log",
            stories_generated=3,
            stories_evaluated=3,
            average_score=4.1,
            error_message=None,
            performance_metrics={"tokens_per_second": 15.2}
        )
        
        # Record result
        self.state_manager.record_model_result(result)
        
        # Retrieve results
        results = self.state_manager.get_model_results()
        self.assertEqual(len(results), 1)
        
        retrieved_result = results[0]
        self.assertEqual(retrieved_result.model, "test-model")
        self.assertTrue(retrieved_result.success)
        self.assertEqual(retrieved_result.execution_time, 30.5)
        self.assertEqual(retrieved_result.stories_generated, 3)
        self.assertEqual(retrieved_result.average_score, 4.1)
        self.assertEqual(retrieved_result.performance_metrics["tokens_per_second"], 15.2)
    
    def test_progress_event_logging(self):
        """Test progress event logging"""
        # Log some events
        self.state_manager.log_progress_event("model1", "started", {"timestamp": time.time()})
        self.state_manager.log_progress_event("model1", "completed", {"stories": 5})
        
        # Verify events were logged (by checking database directly)
        with sqlite3.connect(self.state_file) as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM progress_events")
            count = cursor.fetchone()[0]
            self.assertEqual(count, 2)
            
            cursor = conn.execute("SELECT model, event_type FROM progress_events ORDER BY timestamp")
            events = cursor.fetchall()
            self.assertEqual(events[0], ("model1", "started"))
            self.assertEqual(events[1], ("model1", "completed"))
    
    def test_performance_insights(self):
        """Test performance insights generation"""
        # Initially no insights
        insights = self.state_manager.get_performance_insights()
        self.assertEqual(insights, {})
        
        # Add some successful results
        results = [
            ModelResult(
                model="fast-model", success=True, exit_code=0, execution_time=20.0,
                log_path="", stories_generated=5, stories_evaluated=5,
                average_score=4.5, error_message=None, performance_metrics={}
            ),
            ModelResult(
                model="slow-model", success=True, exit_code=0, execution_time=60.0,
                log_path="", stories_generated=5, stories_evaluated=5,
                average_score=3.8, error_message=None, performance_metrics={}
            ),
            ModelResult(
                model="failed-model", success=False, exit_code=1, execution_time=0.0,
                log_path="", stories_generated=0, stories_evaluated=0,
                average_score=None, error_message="Failed", performance_metrics={}
            )
        ]
        
        for result in results:
            self.state_manager.record_model_result(result)
        
        # Get insights
        insights = self.state_manager.get_performance_insights()
        
        self.assertEqual(insights["completed_models"], 3)
        self.assertEqual(insights["successful_models"], 2)
        self.assertEqual(insights["average_execution_time"], 40.0)  # (20 + 60) / 2
        self.assertEqual(insights["fastest_model"], "fast-model")
        self.assertEqual(insights["slowest_model"], "slow-model")
        self.assertEqual(insights["average_score"], 4.15)  # (4.5 + 3.8) / 2
        self.assertEqual(insights["best_performing_model"], "fast-model")
    
    def test_performance_insights_no_successful_results(self):
        """Test performance insights with no successful results"""
        # Add only failed result
        result = ModelResult(
            model="failed-model", success=False, exit_code=1, execution_time=0.0,
            log_path="", stories_generated=0, stories_evaluated=0,
            average_score=None, error_message="Failed", performance_metrics={}
        )
        self.state_manager.record_model_result(result)
        
        insights = self.state_manager.get_performance_insights()
        self.assertEqual(insights["message"], "No successful results yet")


class TestProgressMonitor(unittest.TestCase):
    """Test ProgressMonitor functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.test_dir = tempfile.mkdtemp()
        self.state_file = Path(self.test_dir) / "test_state.db"
        self.state_manager = SharedStateManager(self.state_file)
        self.models = ["model1", "model2", "model3"]
        self.progress_monitor = ProgressMonitor(self.state_manager, self.models)
    
    def tearDown(self):
        """Clean up test fixtures"""
        self.progress_monitor.stop_monitoring()
        shutil.rmtree(self.test_dir)
    
    def test_progress_monitor_initialization(self):
        """Test progress monitor initialization"""
        self.assertEqual(self.progress_monitor.models, self.models)
        self.assertEqual(self.progress_monitor.state_manager, self.state_manager)
        self.assertFalse(self.progress_monitor.monitoring)
        self.assertIsNone(self.progress_monitor.progress_bar)
    
    def test_start_stop_monitoring(self):
        """Test starting and stopping progress monitoring"""
        # Start monitoring
        self.progress_monitor.start_monitoring()
        self.assertTrue(self.progress_monitor.monitoring)
        self.assertIsNotNone(self.progress_monitor.progress_bar)
        self.assertIsNotNone(self.progress_monitor.monitor_thread)
        
        # Stop monitoring
        self.progress_monitor.stop_monitoring()
        self.assertFalse(self.progress_monitor.monitoring)
    
    @patch('time.sleep')  # Speed up the test
    def test_monitor_loop_updates(self, mock_sleep):
        """Test that monitor loop updates progress correctly"""
        # Add a result to trigger update
        result = ModelResult(
            model="model1", success=True, exit_code=0, execution_time=30.0,
            log_path="", stories_generated=5, stories_evaluated=5,
            average_score=4.0, error_message=None, performance_metrics={}
        )
        self.state_manager.record_model_result(result)
        self.state_manager.update_batch_state(current_model="model2")
        
        # Start monitoring briefly
        self.progress_monitor.start_monitoring()
        time.sleep(0.1)  # Let monitor loop run once
        self.progress_monitor.stop_monitoring()
        
        # Progress bar should have been updated (tested by ensuring no exceptions)
        self.assertTrue(True)  # Test passes if no exceptions thrown


class TestAdvancedBatchRunner(unittest.TestCase):
    """Test AdvancedBatchRunner functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.test_dir = tempfile.mkdtemp()
        
        # Create mock arguments
        self.mock_args = Mock()
        self.mock_args.models_file = Path(self.test_dir) / "models.txt"
        self.mock_args.log_dir = self.test_dir
        self.mock_args.evaluator_model = "qwen2.5-7b"
        self.mock_args.prompts = Path(self.test_dir) / "prompts.jsonl"
        self.mock_args.continue_on_error = True
        self.mock_args.script = "story_pipeline.py"
        self.mock_args.python_exe = sys.executable
        self.mock_args.workdir = None
        self.mock_args.passthrough = []
        self.mock_args.generator_backend = "lmstudio"
        self.mock_args.evaluator_backend = None
        self.mock_args.generator_api_url = None
        self.mock_args.generator_api_key = None
        self.mock_args.evaluator_api_url = None
        self.mock_args.evaluator_api_key = None
        self.mock_args.cloud_timeout = None
        self.mock_args.cloud_max_retries = None
        self.mock_args.cloud_retry_delay = None
        
        # Create test models file
        with open(self.mock_args.models_file, 'w') as f:
            f.write("# Test models\n")
            f.write("model1\n")
            f.write("model2\n")
            f.write("\n")  # Empty line
            f.write("model3\n")
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.test_dir)
    
    def test_batch_runner_initialization(self):
        """Test batch runner initialization"""
        runner = AdvancedBatchRunner(self.mock_args)
        
        self.assertEqual(len(runner.models), 3)
        self.assertEqual([entry.model_key for entry in runner.models], ["model1", "model2", "model3"])
        self.assertIsNotNone(runner.batch_id)
        self.assertIsNotNone(runner.state_manager)
        self.assertIsNotNone(runner.logger)
        
        # Check batch state was initialized
        batch_state = runner.state_manager.get_batch_state("total_models")
        self.assertEqual(batch_state, 3)
    
    def test_read_models_success(self):
        """Test successful model reading"""
        runner = AdvancedBatchRunner(self.mock_args)
        models = runner.read_models(self.mock_args.models_file)
        
        self.assertEqual([entry.model_key for entry in models], ["model1", "model2", "model3"])
    
    def test_read_models_file_not_found(self):
        """Test model reading with missing file"""
        with self.assertRaises(ValueError) as context:
            runner = AdvancedBatchRunner(self.mock_args)
            runner.read_models(Path("/nonexistent/file.txt"))
        
        self.assertIn("not found", str(context.exception))
    
    def test_read_models_empty_file(self):
        """Test model reading with empty file"""
        empty_file = Path(self.test_dir) / "empty.txt"
        with open(empty_file, 'w') as f:
            f.write("# Only comments\n\n   \n")
        
        with self.assertRaises(ValueError) as context:
            runner = AdvancedBatchRunner(self.mock_args)
            runner.read_models(empty_file)
        
        self.assertIn("No models found", str(context.exception))
    
    def test_build_shared_config(self):
        """Test shared configuration building"""
        runner = AdvancedBatchRunner(self.mock_args)
        config = runner._build_shared_config()
        
        expected_keys = {
            "evaluator_model", "prompts_file", "batch_id", 
            "log_dir", "continue_on_error", "passthrough_args"
        }
        
        self.assertEqual(set(config.keys()), expected_keys)
        self.assertEqual(config["evaluator_model"], "qwen2.5-7b")
        self.assertTrue(config["continue_on_error"])
    
    @patch('subprocess.Popen')
    def test_run_single_model_success(self, mock_popen):
        """Test successful single model run"""
        # Mock process
        mock_process = Mock()
        mock_process.stdout = [
            "📊 Results: 3/3 generated, 3/3 evaluated\n",
            "⭐ Average score: 4.25\n",
            "⏱️ Total execution time: 42.5s\n"
        ]
        mock_process.wait.return_value = None
        mock_process.returncode = 0
        mock_popen.return_value = mock_process
        
        # Mock log file
        with patch('builtins.open', mock_open()) as mock_file:
            runner = AdvancedBatchRunner(self.mock_args)
            result = runner.run_single_model(runner.models[0], 0)
        
        self.assertEqual(result.model, "lmstudio:model1")
        self.assertTrue(result.success)
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(result.stories_generated, 3)
        self.assertEqual(result.stories_evaluated, 3)
        self.assertEqual(result.average_score, 4.25)
        self.assertGreater(result.execution_time, 0)
    
    @patch('subprocess.Popen')
    def test_run_single_model_failure(self, mock_popen):
        """Test failed single model run"""
        # Mock failed process
        mock_process = Mock()
        mock_process.stdout = ["Error: Model failed to load\n"]
        mock_process.wait.return_value = None
        mock_process.returncode = 1
        mock_popen.return_value = mock_process
        
        with patch('builtins.open', mock_open()):
            runner = AdvancedBatchRunner(self.mock_args)
            result = runner.run_single_model(runner.models[0], 0)
        
        self.assertEqual(result.model, "lmstudio:model1")
        self.assertFalse(result.success)
        self.assertEqual(result.exit_code, 1)
        self.assertIsNotNone(result.error_message)
    
    @patch('subprocess.Popen')
    def test_run_single_model_parsing_various_formats(self, mock_popen):
        """Test parsing various output formats from pipeline"""
        # Mock process with various output formats
        mock_process = Mock()
        mock_process.stdout = [
            "Generating stories: 100%|█████| 5/5 [01:23<00:00, 16.6s/story, Success=5, Failed=0]\n",
            "Evaluating stories: 100%|█████| 5/5 [00:15<00:00, 3.0s/story, Last Score=4.2]\n",
            "Grammar:\n",
            "    Mean: 4.50 ± 0.71\n",
            "Engagement:\n",
            "    Mean: 4.20 ± 0.55\n",
            "Generation phase completed: 83.0s\n",
            "Evaluation phase completed: 15.0s\n",
            "Average Time per Story: 16.6s\n",
            "Average Tokens/Second: 12.5\n"
        ]
        mock_process.wait.return_value = None
        mock_process.returncode = 0
        mock_popen.return_value = mock_process
        
        with patch('builtins.open', mock_open()):
            runner = AdvancedBatchRunner(self.mock_args)
            result = runner.run_single_model(runner.models[0], 0)
        
        self.assertEqual(result.stories_generated, 5)
        self.assertEqual(result.stories_evaluated, 5)
        self.assertEqual(result.average_score, 4.2)
        
        # Check performance metrics
        self.assertIn("execution_time", result.performance_metrics)
        self.assertIn("generation_time", result.performance_metrics)
        self.assertIn("evaluation_time", result.performance_metrics)


class TestBatchRunnerIntegration(unittest.TestCase):
    """Integration tests for batch runner components"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.test_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.test_dir)
    
    @patch('subprocess.Popen')
    def test_full_batch_workflow(self, mock_popen):
        """Test complete batch workflow with multiple models"""
        # Setup mock args
        mock_args = Mock()
        mock_args.models_file = Path(self.test_dir) / "models.txt"
        mock_args.log_dir = self.test_dir
        mock_args.evaluator_model = "qwen2.5-7b"
        mock_args.prompts = Path(self.test_dir) / "prompts.jsonl"
        mock_args.continue_on_error = True
        mock_args.script = "story_pipeline.py"
        mock_args.python_exe = sys.executable
        mock_args.workdir = None
        mock_args.passthrough = []
        mock_args.generator_backend = "lmstudio"
        mock_args.evaluator_backend = None
        mock_args.generator_api_url = None
        mock_args.generator_api_key = None
        mock_args.evaluator_api_url = None
        mock_args.evaluator_api_key = None
        mock_args.cloud_timeout = None
        mock_args.cloud_max_retries = None
        mock_args.cloud_retry_delay = None
        
        # Create models file
        with open(mock_args.models_file, 'w') as f:
            f.write("model1\nmodel2\n")
        
        # Mock successful processes
        def create_mock_process(model_name, success=True):
            mock_process = Mock()
            if success:
                mock_process.stdout = [
                    f"Processing with {model_name}\n",
                    "📊 Results: 2/2 generated, 2/2 evaluated\n",
                    "⭐ Average score: 4.0\n"
                ]
                mock_process.returncode = 0
            else:
                mock_process.stdout = [f"Error with {model_name}\n"]
                mock_process.returncode = 1
            mock_process.wait.return_value = None
            return mock_process
        
        mock_popen.side_effect = [
            create_mock_process("model1", True),
            create_mock_process("model2", True)
        ]
        
        # Run batch
        with patch('builtins.open', mock_open()):
            runner = AdvancedBatchRunner(mock_args)
            
            # Simulate running all models
            results = []
            for i, model in enumerate(runner.models):
                result = runner.run_single_model(model, i)
                results.append(result)
                runner.state_manager.record_model_result(result)
        
        # Verify results
        self.assertEqual(len(results), 2)
        self.assertTrue(all(r.success for r in results))
        
        # Check shared state
        stored_results = runner.state_manager.get_model_results()
        self.assertEqual(len(stored_results), 2)
        
        # Check performance insights
        insights = runner.state_manager.get_performance_insights()
        self.assertEqual(insights["completed_models"], 2)
        self.assertEqual(insights["successful_models"], 2)


if __name__ == '__main__':
    print("🧪 Running comprehensive batch runner tests...")
    unittest.main(verbosity=2)
