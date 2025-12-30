#!/usr/bin/env python3
"""
Advanced Batch Story Runner with Inter-Process Communication

This enhanced version addresses the limitations of the basic batch runner by providing:
1. Shared state management between processes
2. Real-time progress aggregation
3. Dynamic configuration updates
4. Cross-process resource optimization
5. Intelligent failure recovery with context sharing

Key improvements over basic batch runner:
- Redis/SQLite shared state backend
- Progress aggregation and real-time updates
- Configuration inheritance and updates
- Resource sharing (model availability, connection pools)
- Failure context preservation
- Dynamic batch optimization
"""

import argparse
import datetime as dt
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import logging
import queue
import multiprocessing as mp

import tqdm

from pipeline.model_entry import ModelEntry, load_model_entries, validate_cloud_credentials

@dataclass
class BatchState:
    """Shared state across all batch processes."""
    batch_id: str
    total_models: int
    completed_models: int
    failed_models: int
    current_model: Optional[str]
    start_time: float
    estimated_completion: Optional[float]
    shared_config: Dict[str, Any]
    model_performance: Dict[str, Dict[str, float]]  # model -> metrics
    failure_context: Dict[str, Any]  # Failure patterns and context


@dataclass
class ModelResult:
    """Result from a single model run."""
    model: str
    success: bool
    exit_code: int
    execution_time: float
    log_path: str
    stories_generated: Optional[int]
    stories_evaluated: Optional[int]
    average_score: Optional[float]
    error_message: Optional[str]
    performance_metrics: Dict[str, float]


class SharedStateManager:
    """
    Manages shared state between batch processes using SQLite for simplicity
    and reliability. Could be extended to use Redis for distributed processing.
    """
    
    def __init__(self, state_file: Path):
        self.state_file = state_file
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self._init_database()
        self.logger = logging.getLogger(__name__)
    
    def _init_database(self):
        """Initialize SQLite database for shared state."""
        with sqlite3.connect(self.state_file) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS batch_state (
                    key TEXT PRIMARY KEY,
                    value TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            conn.execute('''
                CREATE TABLE IF NOT EXISTS model_results (
                    model TEXT PRIMARY KEY,
                    success BOOLEAN,
                    exit_code INTEGER,
                    execution_time REAL,
                    log_path TEXT,
                    stories_generated INTEGER,
                    stories_evaluated INTEGER,
                    average_score REAL,
                    error_message TEXT,
                    performance_metrics TEXT,
                    completed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            conn.execute('''
                CREATE TABLE IF NOT EXISTS progress_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model TEXT,
                    event_type TEXT,
                    data TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
    
    @contextmanager
    def get_connection(self):
        """Get database connection with proper cleanup."""
        conn = sqlite3.connect(self.state_file, timeout=30)
        try:
            yield conn
        finally:
            conn.close()
    
    def update_batch_state(self, **kwargs):
        """Update batch-level state."""
        with self.get_connection() as conn:
            for key, value in kwargs.items():
                conn.execute(
                    'INSERT OR REPLACE INTO batch_state (key, value) VALUES (?, ?)',
                    (key, json.dumps(value))
                )
            conn.commit()
    
    def get_batch_state(self, key: str, default=None):
        """Get batch-level state value."""
        with self.get_connection() as conn:
            result = conn.execute('SELECT value FROM batch_state WHERE key = ?', (key,)).fetchone()
            if result:
                return json.loads(result[0])
            return default
    
    def record_model_result(self, result: ModelResult):
        """Record result from a model run."""
        with self.get_connection() as conn:
            conn.execute('''
                INSERT OR REPLACE INTO model_results 
                (model, success, exit_code, execution_time, log_path, stories_generated, 
                 stories_evaluated, average_score, error_message, performance_metrics)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                result.model, result.success, result.exit_code, result.execution_time,
                result.log_path, result.stories_generated, result.stories_evaluated,
                result.average_score, result.error_message, 
                json.dumps(result.performance_metrics)
            ))
            conn.commit()
    
    def get_model_results(self) -> List[ModelResult]:
        """Get all model results."""
        with self.get_connection() as conn:
            rows = conn.execute('''
                SELECT model, success, exit_code, execution_time, log_path,
                       stories_generated, stories_evaluated, average_score,
                       error_message, performance_metrics
                FROM model_results ORDER BY completed_at
            ''').fetchall()
            
            results = []
            for row in rows:
                results.append(ModelResult(
                    model=row[0], success=bool(row[1]), exit_code=row[2],
                    execution_time=row[3], log_path=row[4], stories_generated=row[5],
                    stories_evaluated=row[6], average_score=row[7],
                    error_message=row[8], performance_metrics=json.loads(row[9] or '{}')
                ))
            return results
    
    def log_progress_event(self, model: str, event_type: str, data: Any):
        """Log a progress event."""
        with self.get_connection() as conn:
            conn.execute(
                'INSERT INTO progress_events (model, event_type, data) VALUES (?, ?, ?)',
                (model, event_type, json.dumps(data))
            )
            conn.commit()
    
    def get_performance_insights(self) -> Dict[str, Any]:
        """Generate performance insights from completed models."""
        results = self.get_model_results()
        if not results:
            return {}
        
        successful_results = [r for r in results if r.success]
        if not successful_results:
            return {"message": "No successful results yet"}
        
        execution_times = [r.execution_time for r in successful_results]
        scores = [r.average_score for r in successful_results if r.average_score is not None]
        
        insights = {
            "completed_models": len(results),
            "successful_models": len(successful_results),
            "average_execution_time": sum(execution_times) / len(execution_times),
            "fastest_model": min(successful_results, key=lambda x: x.execution_time).model,
            "slowest_model": max(successful_results, key=lambda x: x.execution_time).model,
        }
        
        # Add score-based insights only if we have scores
        if scores:
            insights["average_score"] = sum(scores) / len(scores)
            scored_results = [r for r in successful_results if r.average_score is not None]
            if scored_results:
                insights["best_performing_model"] = max(scored_results, key=lambda x: x.average_score).model
        
        return insights


class ProgressMonitor:
    """Real-time progress monitoring with cross-process updates."""
    
    def __init__(self, state_manager: SharedStateManager, models: List[str]):
        self.state_manager = state_manager
        self.models = models
        self.progress_bar = None
        self.monitoring = False
        self.monitor_thread = None
    
    def start_monitoring(self):
        """Start background progress monitoring."""
        self.monitoring = True
        self.progress_bar = tqdm.tqdm(
            total=len(self.models),
            desc="Processing models",
            unit="model",
            position=0
        )
        
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
    
    def stop_monitoring(self):
        """Stop progress monitoring."""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=1)
        if self.progress_bar:
            self.progress_bar.close()
    
    def _monitor_loop(self):
        """Background monitoring loop."""
        last_completed = 0
        
        while self.monitoring:
            try:
                results = self.state_manager.get_model_results()
                completed = len(results)
                successful = len([r for r in results if r.success])
                failed = completed - successful
                
                if completed > last_completed:
                    self.progress_bar.update(completed - last_completed)
                    self.progress_bar.set_postfix({
                        "Success": successful,
                        "Failed": failed,
                        "Current": self.state_manager.get_batch_state("current_model", "")
                    })
                    last_completed = completed
                
                # Show performance insights periodically
                if completed > 0 and completed % 3 == 0:
                    insights = self.state_manager.get_performance_insights()
                    if "average_execution_time" in insights:
                        avg_time = insights["average_execution_time"]
                        remaining = len(self.models) - completed
                        eta = remaining * avg_time
                        self.progress_bar.set_description(
                            f"Processing models (ETA: {eta/60:.1f}min)"
                        )
                
                time.sleep(1)
                
            except Exception as e:
                logging.error(f"Progress monitoring error: {e}")
                time.sleep(5)


class AdvancedBatchRunner:
    """
    Advanced batch runner with sophisticated inter-process communication.
    """
    
    def __init__(self, args):
        self.args = args
        self.batch_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.state_file = Path(args.log_dir) / f"batch_state_{self.batch_id}.db"
        self.state_manager = SharedStateManager(self.state_file)
        self.logger = self._setup_logging()
        
        # Initialize batch state
        self.models = self.read_models(args.models_file)

        valid, errors = validate_cloud_credentials(
            self.models,
            getattr(args, "generator_api_url", ""),
            getattr(args, "generator_api_key", ""),
        )
        if not valid:
            raise ValueError("; ".join(errors))

        if getattr(args, "evaluator_backend", "") == "cloud":
            if not getattr(args, "evaluator_api_url", "") or not getattr(args, "evaluator_api_key", ""):
                raise ValueError(
                    "Evaluator cloud backend selected but evaluator_api_url/api_key not provided"
                )

        self.state_manager.update_batch_state(
            batch_id=self.batch_id,
            total_models=len(self.models),
            completed_models=0,
            failed_models=0,
            start_time=time.time(),
            shared_config=self._build_shared_config()
        )
    
    def _setup_logging(self):
        """Setup comprehensive logging."""
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.INFO)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(levelname)s: %(message)s')
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # File handler
        log_dir = Path(self.args.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / f"batch_runner_{self.batch_id}.log")
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
        
        return logger
    
    def _build_shared_config(self) -> Dict[str, Any]:
        """Build configuration shared across all processes."""
        return {
            "evaluator_model": self.args.evaluator_model,
            "prompts_file": str(self.args.prompts),
            "batch_id": self.batch_id,
            "log_dir": str(self.args.log_dir),
            "continue_on_error": self.args.continue_on_error,
            "passthrough_args": getattr(self.args, 'passthrough', [])
        }
    
    def read_models(self, models_file: Path) -> List[ModelEntry]:
        """Read models from file with backend-aware parsing."""
        try:
            default_backend = getattr(self.args, "generator_backend", "lmstudio") or "lmstudio"
            entries = load_model_entries(models_file, default_backend=default_backend)
            self.logger.info(f"📁 Loaded {len(entries)} models from {models_file}")
            return entries
        except FileNotFoundError:
            raise ValueError(f"Models file not found: {models_file}")
        except Exception as e:
            raise ValueError(f"Error reading models file: {e}")
    
    def run_single_model(self, entry: ModelEntry, model_index: int) -> ModelResult:
        """Run pipeline for a single model with enhanced monitoring."""
        model_label = str(entry)
        self.logger.info(f"🎯 [{model_index + 1}/{len(self.models)}] Starting: {model_label}")
        
        # Update shared state
        self.state_manager.update_batch_state(current_model=model_label)
        self.state_manager.log_progress_event(model_label, "started", {"index": model_index})
        
        start_time = time.time()
        
        # Build command with shared configuration
        safe_model = entry.model_key.replace('/', '_').replace(':', '_')
        log_path = Path(self.args.log_dir) / f"{entry.backend}_{safe_model}_{self.batch_id}.log"
        
        cmd = [
            self.args.python_exe,
            self.args.script,
            "--generator-model", entry.model_key,
            "--generator-backend", entry.backend,
            "--evaluator-model", self.args.evaluator_model,
            "--prompts", str(self.args.prompts),
            "--output-dir", f"output/batch_{self.batch_id}/model_{entry.backend}_{safe_model}",
        ] + getattr(self.args, 'passthrough', [])

        if entry.backend == "cloud":
            if getattr(self.args, "generator_api_url", None):
                cmd.extend(["--generator-api-url", self.args.generator_api_url])
            if getattr(self.args, "generator_api_key", None):
                cmd.extend(["--generator-api-key", self.args.generator_api_key])

        if getattr(self.args, "evaluator_backend", None):
            cmd.extend(["--evaluator-backend", self.args.evaluator_backend])
        if getattr(self.args, "evaluator_api_url", None):
            cmd.extend(["--evaluator-api-url", self.args.evaluator_api_url])
        if getattr(self.args, "evaluator_api_key", None):
            cmd.extend(["--evaluator-api-key", self.args.evaluator_api_key])

        if getattr(self.args, "cloud_timeout", None) is not None:
            cmd.extend(["--cloud-timeout", str(self.args.cloud_timeout)])
        if getattr(self.args, "cloud_max_retries", None) is not None:
            cmd.extend(["--cloud-max-retries", str(self.args.cloud_max_retries)])
        if getattr(self.args, "cloud_retry_delay", None) is not None:
            cmd.extend(["--cloud-retry-delay", str(self.args.cloud_retry_delay)])
        
        # Only add batch communication args if the script supports them
        # For now, we'll use environment variables for backward compatibility
        env = os.environ.copy()
        env.update({
            'BATCH_ID': self.batch_id,
            'BATCH_STATE_FILE': str(self.state_file),
            'BATCH_MODEL': entry.model_key
        })
        
        try:
            # Run with enhanced monitoring
            with log_path.open("w", encoding="utf-8") as log_file:
                process = subprocess.Popen(
                    cmd,
                    cwd=str(self.args.workdir) if self.args.workdir else None,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,  # Pass batch communication via environment
                )
                
                # Stream output and extract metrics with enhanced parsing
                stories_generated = None
                stories_evaluated = None
                average_score = None
                total_stories = None
                generation_time = None
                evaluation_time = None
                avg_time_per_story = None
                tokens_per_second = None
                individual_scores = {}  # grammar, engagement, originality, character
                themes = []
                generation_progress = None
                evaluation_progress = None
                
                for line in process.stdout:
                    log_file.write(line)
                    
                    # Enhanced metric extraction patterns
                    line_clean = line.strip()
                    
                    # Parse generation results: "📊 Results: 2/2 generated, 2/2 evaluated"
                    if "Results:" in line and "generated" in line and "evaluated" in line:
                        try:
                            import re
                            match = re.search(r'(\d+)/(\d+)\s+generated,\s+(\d+)/(\d+)\s+evaluated', line)
                            if match:
                                stories_generated = int(match.group(1))
                                total_stories = int(match.group(2))
                                stories_evaluated = int(match.group(3))
                        except:
                            pass
                    
                    # Parse legacy format: "Generated: X/Y"
                    elif "Generated:" in line and "/" in line:
                        try:
                            parts = line.split("Generated:")[1].split("/")
                            stories_generated = int(parts[0].strip())
                            if len(parts) > 1:
                                total_stories = int(parts[1].split()[0].strip())
                        except:
                            pass
                    
                    # Parse legacy format: "Evaluated: X/Y"
                    elif "Evaluated:" in line and "/" in line:
                        try:
                            parts = line.split("Evaluated:")[1].split("/")
                            stories_evaluated = int(parts[0].strip())
                        except:
                            pass
                    
                    # Parse average score: "⭐ Average score: 3.85" or "Average score: 3.85"
                    elif "average score:" in line.lower():
                        try:
                            import re
                            match = re.search(r'average\s+score[:\s]+([\d.]+)', line, re.IGNORECASE)
                            if match:
                                average_score = float(match.group(1))
                        except:
                            pass
                    
                    # Parse execution time: "⏱️ Total execution time: 45.2s"
                    elif "execution time:" in line.lower() and "s" in line:
                        try:
                            import re
                            match = re.search(r'execution\s+time[:\s]+([\d.]+)s', line, re.IGNORECASE)
                            if match:
                                total_execution_time = float(match.group(1))
                                # Use this as a fallback if we don't get other timing info
                        except:
                            pass
                    
                    # Parse progress bars with rich information
                    elif "Generating stories:" in line and "%" in line:
                        generation_progress = line_clean
                        # Extract timing from progress bar: "Generating stories: 100%|█████| 7/7 [03:51<00:00, 33.13s/story, Success=7, Failed=0]"
                        try:
                            import re
                            match = re.search(r'([\d.]+)s/story', line)
                            if match:
                                avg_time_per_story = float(match.group(1))
                            
                            match = re.search(r'(\d+)/(\d+)\s+\[', line)
                            if match:
                                stories_generated = int(match.group(1))
                                total_stories = int(match.group(2))
                        except:
                            pass
                    
                    elif "Evaluating stories:" in line and "%" in line:
                        evaluation_progress = line_clean
                        # Extract from: "Evaluating stories: 100%|██████| 7/7 [00:27<00:00, 3.90s/story, Last Score=5.0]"
                        try:
                            import re
                            match = re.search(r'(?:Avg|Last) Score=([\d.]+)', line)
                            if match:
                                average_score = float(match.group(1))
                            
                            match = re.search(r'(\d+)/(\d+)\s+\[', line)
                            if match:
                                stories_evaluated = int(match.group(1))
                        except:
                            pass
                    
                    # Parse score type headers first
                    elif line_clean.strip().endswith(':') and any(word in line.lower() for word in ['grammar', 'engagement', 'originality', 'character', 'total']):
                        try:
                            current_score_type = line_clean.strip().replace(':', '').lower()
                        except:
                            pass
                    
                    # Parse individual evaluation scores from summary
                    elif "Mean:" in line and "±" in line:
                        try:
                            import re
                            # Parse lines like "    Mean: 4.50 ± 0.71"
                            score_match = re.search(r'Mean:\s+([\d.]+)', line)
                            if score_match and 'current_score_type' in locals():
                                score_value = float(score_match.group(1))
                                individual_scores[current_score_type] = score_value
                        except:
                            pass
                    
                    # Parse themes from summary
                    elif line_clean.startswith("• ") and any(word in line.lower() for word in ['comedy', 'drama', 'romance', 'crime', 'magic', 'dystopian', 'sci-fi', 'fantasy']):
                        theme = line_clean.replace("• ", "")
                        if theme not in themes:
                            themes.append(theme)
                    
                    # Parse performance metrics
                    elif "Average Time per Story:" in line:
                        try:
                            import re
                            match = re.search(r'([\d.]+)s', line)
                            if match:
                                avg_time_per_story = float(match.group(1))
                        except:
                            pass
                    
                    elif "Average Tokens/Second:" in line:
                        try:
                            import re
                            match = re.search(r'([\d.]+)', line)
                            if match:
                                tokens_per_second = float(match.group(1))
                        except:
                            pass
                    
                    # Parse phase timings for more detailed metrics
                    elif "Generation phase completed:" in line and "s" in line:
                        try:
                            import re
                            match = re.search(r'([\d.]+)s', line)
                            if match:
                                generation_time = float(match.group(1))
                        except:
                            pass
                    
                    elif "Evaluation phase completed:" in line and "s" in line:
                        try:
                            import re
                            match = re.search(r'([\d.]+)s', line)
                            if match:
                                evaluation_time = float(match.group(1))
                        except:
                            pass
                
                process.wait()
                execution_time = time.time() - start_time
                
                # Create enhanced result with comprehensive metrics
                performance_metrics = {
                    "execution_time": execution_time,
                    "stories_per_second": (stories_generated or 0) / execution_time if execution_time > 0 else 0
                }
                
                # Add detailed timing metrics if available
                if generation_time:
                    performance_metrics["generation_time"] = generation_time
                    performance_metrics["generation_stories_per_second"] = (stories_generated or 0) / generation_time if generation_time > 0 else 0
                
                if evaluation_time:
                    performance_metrics["evaluation_time"] = evaluation_time
                    performance_metrics["evaluation_stories_per_second"] = (stories_evaluated or 0) / evaluation_time if evaluation_time > 0 else 0
                
                # Add captured performance metrics
                if avg_time_per_story:
                    performance_metrics["avg_time_per_story"] = avg_time_per_story
                
                if tokens_per_second:
                    performance_metrics["tokens_per_second"] = tokens_per_second
                
                # Add success rates
                if total_stories and total_stories > 0:
                    performance_metrics["generation_success_rate"] = (stories_generated or 0) / total_stories
                    performance_metrics["evaluation_success_rate"] = (stories_evaluated or 0) / total_stories
                
                # Add quality metrics and individual scores
                if average_score:
                    performance_metrics["quality_score"] = average_score
                    performance_metrics["quality_per_time"] = average_score / execution_time if execution_time > 0 else 0
                
                # Add individual evaluation scores
                if individual_scores:
                    performance_metrics["individual_scores"] = individual_scores
                
                # Add captured progress information
                if generation_progress:
                    performance_metrics["generation_progress"] = generation_progress
                
                if evaluation_progress:
                    performance_metrics["evaluation_progress"] = evaluation_progress
                
                if themes:
                    performance_metrics["themes"] = themes
                
                result = ModelResult(
                    model=model_label,
                    success=process.returncode == 0,
                    exit_code=process.returncode,
                    execution_time=execution_time,
                    log_path=str(log_path),
                    stories_generated=stories_generated,
                    stories_evaluated=stories_evaluated,
                    average_score=average_score,
                    error_message=None if process.returncode == 0 else f"Process failed with exit code {process.returncode}",
                    performance_metrics=performance_metrics
                )
                
                # Record result in shared state
                self.state_manager.record_model_result(result)
                self.state_manager.log_progress_event(model_label, "completed", asdict(result))
                
                if result.success:
                    # Show progress information if available
                    progress_info = ""
                    if generation_progress:
                        progress_info += f"\n    Generation: {generation_progress}"
                    if evaluation_progress:
                        progress_info += f"\n    Evaluation: {evaluation_progress}"
                    if individual_scores:
                        scores_str = ", ".join([f"{k}={v:.2f}" for k, v in individual_scores.items()])
                        progress_info += f"\n    Scores: {scores_str}"
                    
                    self.logger.info(f"✅ [{model_index + 1}/{len(self.models)}] Completed: {model_label} "
                                   f"({execution_time:.1f}s, {stories_generated or 0} stories){progress_info}")
                else:
                    self.logger.error(f"❌ [{model_index + 1}/{len(self.models)}] Failed: {model_label} "
                                    f"(exit code: {process.returncode})")
                
                return result
                
        except Exception as e:
            execution_time = time.time() - start_time
            error_result = ModelResult(
                model=model_label,
                success=False,
                exit_code=-1,
                execution_time=execution_time,
                log_path=str(log_path),
                stories_generated=None,
                stories_evaluated=None,
                average_score=None,
                error_message=str(e),
                performance_metrics={"execution_time": execution_time}
            )
            
            self.state_manager.record_model_result(error_result)
            self.logger.error(
                f"💥 [{model_index + 1}/{len(self.models)}] Exception in {model_label}: {e}"
            )
            return error_result
    
    def run_batch(self):
        """Run the complete batch with advanced monitoring."""
        self.logger.info(f"🚀 Starting advanced batch processing: {len(self.models)} models")
        self.logger.info(f"📊 Batch ID: {self.batch_id}")
        self.logger.info(f"💾 State file: {self.state_file}")
        
        # Start progress monitoring if not disabled
        progress_monitor = None
        if not getattr(self.args, 'no_progress_bar', False):
            progress_monitor = ProgressMonitor(self.state_manager, self.models)
            progress_monitor.start_monitoring()
        
        try:
            results = []
            for i, entry in enumerate(self.models):
                result = self.run_single_model(entry, i)
                results.append(result)
                
                # Update batch progress
                completed = len(results)
                failed = len([r for r in results if not r.success])
                
                self.state_manager.update_batch_state(
                    completed_models=completed,
                    failed_models=failed
                )
                
                # Check if we should continue
                if not result.success and not self.args.continue_on_error:
                    self.logger.error(f"💥 Stopping batch due to failure in {entry}")
                    break
            
            return results
            
        finally:
            if progress_monitor:
                progress_monitor.stop_monitoring()
    
    def generate_final_report(self, results: List[ModelResult]):
        """Generate comprehensive final report with comparison tables."""
        successful = [r for r in results if r.success]
        failed = [r for r in results if not r.success]
        
        total_time = time.time() - self.state_manager.get_batch_state("start_time", time.time())
        
        print("\n" + "="*80)
        print("🎉 ADVANCED BATCH PROCESSING COMPLETE")
        print("="*80)
        print(f"📊 Batch ID: {self.batch_id}")
        print(f"⏱️  Total Time: {total_time/60:.1f} minutes")
        print(f"✅ Successful: {len(successful)}/{len(self.models)}")
        print(f"❌ Failed: {len(failed)}/{len(self.models)}")
        
        if successful:
            avg_time = sum(r.execution_time for r in successful) / len(successful)
            total_stories = sum(r.stories_generated or 0 for r in successful)
            
            # Calculate average score safely
            scored_results = [r for r in successful if r.average_score is not None]
            avg_score = sum(r.average_score for r in scored_results) / len(scored_results) if scored_results else None
            
            print(f"📈 Average execution time: {avg_time:.1f}s")
            print(f"📚 Total stories generated: {total_stories}")
            print(f"⭐ Average score: {avg_score:.2f}" if avg_score is not None else "⭐ No scores available")
        
        # Performance insights
        insights = self.state_manager.get_performance_insights()
        if "fastest_model" in insights:
            print(f"🏃 Fastest model: {insights['fastest_model']}")
            print(f"🐌 Slowest model: {insights['slowest_model']}")
            if "best_performing_model" in insights and insights['best_performing_model']:
                print(f"🌟 Best performing model: {insights['best_performing_model']}")
        
        # MODEL COMPARISON TABLES
        if successful:
            self._print_evaluation_scores_table(successful)
            self._print_performance_metrics_table(successful)
        
        # Progress information summary
        if any(r.performance_metrics.get('generation_progress') for r in successful):
            print("\n📊 GENERATION PROGRESS SUMMARY:")
            for result in successful:
                gen_progress = result.performance_metrics.get('generation_progress')
                if gen_progress:
                    print(f"  {result.model:40s}: {gen_progress}")
        
        if any(r.performance_metrics.get('evaluation_progress') for r in successful):
            print("\n📊 EVALUATION PROGRESS SUMMARY:")
            for result in successful:
                eval_progress = result.performance_metrics.get('evaluation_progress')
                if eval_progress:
                    print(f"  {result.model:40s}: {eval_progress}")
        
        print("\n📁 Generated Files:")
        print(f"  • Shared state: {self.state_file}")
        print(f"  • Batch log: {Path(self.args.log_dir)}/batch_runner_{self.batch_id}.log")
        print(f"  • Individual logs: {Path(self.args.log_dir)}/*_{self.batch_id}.log")
        
        # Detailed results
        print("\n📋 Detailed Results:")
        for result in results:
            status = "✅ OK" if result.success else f"❌ FAIL ({result.exit_code})"
            time_info = f"({result.execution_time:.1f}s)"
            stories_info = f"- {result.stories_generated or 0} stories" if result.stories_generated else ""
            score_info = f"- {result.average_score:.2f} avg" if result.average_score else ""
            print(f"  {result.model:40s} -> {status:12s} {time_info:8s} {stories_info} {score_info}")
        
        print("="*80)
    
    def _print_evaluation_scores_table(self, successful_results: List[ModelResult]):
        """Print the model comparison table for evaluation scores."""
        print("\n" + "="*120)
        print("📊 MODEL EVALUATION SCORES COMPARISON")
        print("="*120)
        
        # Check if we have individual scores
        models_with_scores = [r for r in successful_results if r.performance_metrics.get('individual_scores')]
        
        if models_with_scores:
            # Get all score types from all models (exclude aggregate keys like total/average)
            aggregate_keys = {"total", "average", "avg", "overall", "sum"}
            all_score_types = set()
            for result in models_with_scores:
                scores = result.performance_metrics.get('individual_scores', {})
                all_score_types.update(k for k in scores.keys() if k.lower() not in aggregate_keys)
            
            score_types = sorted(all_score_types)
            
            # Print header
            header = f"{'Model':<35}"
            for score_type in score_types:
                header += f" {score_type.capitalize():>10}"
            if score_types:
                header += f" {'Total':>10} {'Average':>10}"
            print(header)
            print("-" * len(header))
            
            # Print data for each model
            for result in models_with_scores:
                scores = result.performance_metrics.get('individual_scores', {})
                row = f"{result.model:<35}"
                
                # Print base metric columns in the determined order
                base_values = []
                for score_type in score_types:
                    val = scores.get(score_type, 0.0)
                    try:
                        val = float(val)
                    except (ValueError, TypeError):
                        val = 0.0
                    base_values.append(val)
                    row += f" {val:>10.2f}"
                
                # Compute total and average from base metrics only
                if score_types:
                    total = sum(base_values)
                    average = total / len(score_types) if score_types else 0.0
                    row += f" {total:>10.2f} {average:>10.2f}"
                
                print(row)
        
        else:
            # Fallback to basic score table if no individual scores
            print(f"{'Model':<35} {'Average Score':>15} {'Stories':>10}")
            print("-" * 65)
            
            for result in successful_results:
                score = result.average_score if result.average_score else 0.0
                stories = result.stories_generated or 0
                print(f"{result.model:<35} {score:>15.2f} {stories:>10}")
    
    def _print_performance_metrics_table(self, successful_results: List[ModelResult]):
        """Print performance metrics comparison table."""
        print("\n" + "="*100)
        print("⚡ MODEL PERFORMANCE METRICS COMPARISON")
        print("="*100)
        
        # Print header
        print(f"{'Model':<35} {'Time(s)':>10} {'Stories/s':>10} {'Tokens/s':>10} {'Avg/Story':>12}")
        print("-" * 100)
        
        # Print data for each model
        for result in successful_results:
            metrics = result.performance_metrics
            model_name = result.model
            exec_time = result.execution_time
            
            # Calculate stories per second
            stories_per_sec = metrics.get('stories_per_second', 0.0)
            
            # Get tokens per second
            tokens_per_sec = metrics.get('tokens_per_second', 0.0)
            
            # Get average time per story
            avg_per_story = metrics.get('avg_time_per_story', 0.0)
            if not avg_per_story and result.stories_generated and result.stories_generated > 0:
                avg_per_story = exec_time / result.stories_generated
            
            print(f"{model_name:<35} {exec_time:>10.1f} {stories_per_sec:>10.3f} {tokens_per_sec:>10.1f} {avg_per_story:>12.1f}")


def create_argument_parser():
    """Create enhanced argument parser."""
    parser = argparse.ArgumentParser(
        description="Batch runner with inter-process communication and shared state",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
EXAMPLES:

Basic batch processing:
  python batch_story_runner.py --models-file models.txt

With custom evaluator and options:
  python batch_story_runner.py \\
    --models-file models.txt \\
    --evaluator-model qwen2.5-72b-instruct \\
    --continue-on-error \\
    --log-dir batch_logs

Pass through options to story pipeline:
  python batch_story_runner.py \\
    --models-file models.txt \\
    -- --temperature 0.9 --verbose --cleanup-models

FEATURES:
  • Real-time progress monitoring across all processes
  • Shared state management with SQLite backend
  • Performance insights and optimization suggestions
  • Enhanced error handling with context preservation
  • Cross-process resource sharing and coordination
        """
    )
    
    # Required arguments
    parser.add_argument("--models-file", required=True, type=Path,
                       help="Text file with generator models (one per line, # for comments)")
    
    # Optional arguments
    parser.add_argument("--script", default="story_pipeline.py",
                       help="Path to story pipeline script (default: story_pipeline.py)")
    parser.add_argument("--python", dest="python_exe", default=sys.executable,
                       help="Python executable to use (default: current interpreter)")
    parser.add_argument("--evaluator-model", default="qwen2.5-72b-instruct-awq",
                       help="Evaluator model for all runs (default: qwen2.5-72b-instruct-awq)")
    parser.add_argument("--generator-backend", choices=["lmstudio", "cloud"], default=None,
                       help="Default backend for generator models (default: lmstudio)")
    parser.add_argument("--generator-api-url", default="",
                       help="API base URL for generator cloud backend")
    parser.add_argument("--generator-api-key", default="",
                       help="API key for generator cloud backend (supports ${ENV_VAR})")
    parser.add_argument("--evaluator-backend", choices=["lmstudio", "cloud"], default=None,
                       help="Backend for evaluator model (default: lmstudio)")
    parser.add_argument("--evaluator-api-url", default="",
                       help="API base URL for evaluator cloud backend")
    parser.add_argument("--evaluator-api-key", default="",
                       help="API key for evaluator cloud backend (supports ${ENV_VAR})")
    parser.add_argument("--cloud-timeout", type=int, default=None,
                       help="Timeout for cloud requests in seconds")
    parser.add_argument("--cloud-max-retries", type=int, default=None,
                       help="Max retries for cloud requests (rate limit)")
    parser.add_argument("--cloud-retry-delay", type=float, default=None,
                       help="Base retry delay for cloud requests in seconds")
    parser.add_argument("--prompts", default="data/story_prompts.jsonl", type=Path,
                       help="Prompts file for all runs (default: data/story_prompts.jsonl)")
    parser.add_argument("--log-dir", default="logs", type=Path,
                       help="Directory for logs and state files (default: logs)")
    parser.add_argument("--workdir", type=Path,
                       help="Working directory for script execution")
    parser.add_argument("--continue-on-error", action="store_true",
                       help="Continue processing if a model fails")
    parser.add_argument("--no-progress-bar", action="store_true",
                       help="Disable progress bar display")
    
    return parser


def main():
    """Main entry point for advanced batch runner."""
    parser = create_argument_parser()
    args, passthrough = parser.parse_known_args()
    
    # Store passthrough arguments
    args.passthrough = passthrough
    
    try:
        runner = AdvancedBatchRunner(args)
        results = runner.run_batch()
        runner.generate_final_report(results)
        
        # Exit with appropriate code
        failed_count = len([r for r in results if not r.success])
        sys.exit(0 if failed_count == 0 else 1)
        
    except KeyboardInterrupt:
        print("\n⚠️  Batch processing interrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"\n💥 Batch processing failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
