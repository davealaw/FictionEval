#!/usr/bin/env python3
"""
Batch Communication Interface

This module provides communication interfaces for individual pipeline processes
to interact with the batch runner's shared state system. It enables:

1. Progress reporting from individual processes
2. Shared configuration retrieval
3. Performance metrics sharing
4. Resource optimization hints
5. Failure context preservation

Usage in story_pipeline.py:
    from batch_communication import BatchCommunicator
    
    communicator = BatchCommunicator.from_args(args)
    if communicator:
        communicator.report_progress("generation_started", {"stories": 10})
        shared_config = communicator.get_shared_config()
        communicator.report_metrics({"avg_generation_time": 2.3})
"""

import json
import logging
import sqlite3
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional, List


@dataclass
class BatchContext:
    """Context information from batch runner."""
    batch_id: str
    model_index: int
    total_models: int
    shared_config: Dict[str, Any]
    start_time: float


class BatchCommunicator:
    """
    Interface for individual pipeline processes to communicate with batch runner.
    
    This class provides a lightweight interface for story_pipeline.py processes
    to report progress, retrieve shared configuration, and contribute to
    batch-level optimization without tight coupling.
    """
    
    def __init__(self, state_file: Path, model_name: str, batch_id: str):
        """
        Initialize batch communicator.
        
        Args:
            state_file: Path to shared state database
            model_name: Name of the current model
            batch_id: Batch identifier
        """
        self.state_file = state_file
        self.model_name = model_name
        self.batch_id = batch_id
        self.logger = logging.getLogger(__name__)
        self._context_cache: Optional[BatchContext] = None
    
    @classmethod
    def from_args(cls, args) -> Optional['BatchCommunicator']:
        """
        Create BatchCommunicator from command-line arguments if batch mode is active.
        
        Args:
            args: Parsed command-line arguments
            
        Returns:
            BatchCommunicator if batch mode is detected, None otherwise
        """
        if hasattr(args, 'batch_id') and hasattr(args, 'batch_state_file'):
            if args.batch_id and args.batch_state_file:
                try:
                    state_file = Path(args.batch_state_file)
                    if state_file.exists():
                        model_name = getattr(args, 'generator_model', 'unknown')
                        return cls(state_file, model_name, args.batch_id)
                except Exception as e:
                    logging.warning(f"Failed to initialize batch communication: {e}")
        
        return None
    
    @classmethod 
    def from_environment(cls) -> Optional['BatchCommunicator']:
        """
        Create BatchCommunicator from environment variables.
        
        Environment variables:
            BATCH_STATE_FILE: Path to shared state database
            BATCH_ID: Batch identifier
            BATCH_MODEL: Current model name
        
        Returns:
            BatchCommunicator if environment is configured, None otherwise
        """
        import os
        
        state_file_env = os.getenv('BATCH_STATE_FILE')
        batch_id_env = os.getenv('BATCH_ID')
        model_name_env = os.getenv('BATCH_MODEL', 'unknown')
        
        if state_file_env and batch_id_env:
            try:
                state_file = Path(state_file_env)
                if state_file.exists():
                    return cls(state_file, model_name_env, batch_id_env)
            except Exception as e:
                logging.warning(f"Failed to initialize batch communication from environment: {e}")
        
        return None
    
    @contextmanager
    def get_connection(self):
        """Get database connection with proper cleanup."""
        conn = sqlite3.connect(self.state_file, timeout=10)
        try:
            yield conn
        finally:
            conn.close()
    
    def is_active(self) -> bool:
        """Check if batch communication is active and accessible."""
        try:
            return self.state_file.exists()
        except Exception:
            return False
    
    def get_batch_context(self) -> Optional[BatchContext]:
        """
        Get batch context information.
        
        Returns:
            BatchContext with batch information, or None if unavailable
        """
        if self._context_cache:
            return self._context_cache
        
        try:
            with self.get_connection() as conn:
                # Get batch-level information
                batch_data = {}
                rows = conn.execute('SELECT key, value FROM batch_state').fetchall()
                for key, value in rows:
                    batch_data[key] = json.loads(value)
                
                if 'batch_id' in batch_data:
                    context = BatchContext(
                        batch_id=batch_data['batch_id'],
                        model_index=0,  # Could be enhanced to track model position
                        total_models=batch_data.get('total_models', 0),
                        shared_config=batch_data.get('shared_config', {}),
                        start_time=batch_data.get('start_time', time.time())
                    )
                    self._context_cache = context
                    return context
        
        except Exception as e:
            self.logger.warning(f"Failed to get batch context: {e}")
        
        return None
    
    def get_shared_config(self, key: Optional[str] = None, default: Any = None) -> Any:
        """
        Get shared configuration from batch runner.
        
        Args:
            key: Specific config key to retrieve (None for all config)
            default: Default value if key is not found
            
        Returns:
            Configuration value or dictionary
        """
        context = self.get_batch_context()
        if not context:
            return default
        
        if key is None:
            return context.shared_config
        
        return context.shared_config.get(key, default)
    
    def report_progress(self, event_type: str, data: Dict[str, Any] = None):
        """
        Report progress event to batch runner.
        
        Args:
            event_type: Type of progress event (e.g., 'generation_started', 'evaluation_completed')
            data: Additional event data
        """
        if not self.is_active():
            return
        
        try:
            event_data = data or {}
            event_data.update({
                'model': self.model_name,
                'timestamp': time.time(),
                'batch_id': self.batch_id
            })
            
            with self.get_connection() as conn:
                conn.execute(
                    'INSERT INTO progress_events (model, event_type, data) VALUES (?, ?, ?)',
                    (self.model_name, event_type, json.dumps(event_data))
                )
                conn.commit()
                
        except Exception as e:
            self.logger.warning(f"Failed to report progress: {e}")
    
    def report_metrics(self, metrics: Dict[str, float]):
        """
        Report performance metrics to shared state.
        
        Args:
            metrics: Dictionary of metric name -> value
        """
        if not self.is_active():
            return
        
        try:
            # Update model-specific metrics in shared state
            with self.get_connection() as conn:
                # Store as a batch state entry for real-time access
                metrics_key = f"model_metrics_{self.model_name.replace('/', '_')}"
                conn.execute(
                    'INSERT OR REPLACE INTO batch_state (key, value) VALUES (?, ?)',
                    (metrics_key, json.dumps(metrics))
                )
                conn.commit()
                
        except Exception as e:
            self.logger.warning(f"Failed to report metrics: {e}")
    
    def get_performance_insights(self) -> Dict[str, Any]:
        """
        Get performance insights from other completed models.
        
        Returns:
            Dictionary with performance insights from batch
        """
        if not self.is_active():
            return {}
        
        try:
            with self.get_connection() as conn:
                # Get completed model results for insights
                rows = conn.execute(
                    'SELECT model, execution_time, average_score FROM model_results WHERE success = 1'
                ).fetchall()
                
                if not rows:
                    return {"message": "No completed models yet"}
                
                completed_models = [(row[0], row[1], row[2]) for row in rows]
                execution_times = [row[1] for row in completed_models]
                scores = [row[2] for row in completed_models if row[2] is not None]
                
                insights = {
                    "completed_count": len(completed_models),
                    "average_execution_time": sum(execution_times) / len(execution_times) if execution_times else 0,
                    "fastest_time": min(execution_times) if execution_times else 0,
                    "slowest_time": max(execution_times) if execution_times else 0,
                }
                
                if scores:
                    insights["average_score"] = sum(scores) / len(scores)
                    insights["best_score"] = max(scores)
                    insights["worst_score"] = min(scores)
                
                return insights
                
        except Exception as e:
            self.logger.warning(f"Failed to get performance insights: {e}")
            return {}
    
    def suggest_optimizations(self) -> List[str]:
        """
        Get optimization suggestions based on batch performance so far.
        
        Returns:
            List of optimization suggestions
        """
        insights = self.get_performance_insights()
        suggestions = []
        
        if not insights or "completed_count" not in insights:
            return suggestions
        
        # Predict and suggest based on execution time patterns
        avg_time = insights.get("average_execution_time", 0)
        if avg_time > 300:  # 5 minutes
            suggestions.append("Consider reducing max_tokens or using faster models for remaining runs")
        elif avg_time > 180:  # 3 minutes
            suggestions.append("Moderate execution times detected - consider optimizing generation parameters")
        
        # Quality-based suggestions
        avg_score = insights.get("average_score")
        if avg_score and avg_score < 3.0:
            suggestions.append("Low average scores detected - consider increasing generation temperature")
        elif avg_score and avg_score > 4.5:
            suggestions.append("High scores achieved - consider using current parameters as baseline")
        
        # Variance-based suggestions
        if insights["completed_count"] >= 2:
            fastest_time = insights.get("fastest_time", 0)
            slowest_time = insights.get("slowest_time", 0)
            if slowest_time > fastest_time * 3 and fastest_time > 0:
                suggestions.append("High variance in execution times - consider model-specific configurations")
        
        # Predictive failure analysis
        failure_predictions = self._predict_potential_failures(insights)
        suggestions.extend(failure_predictions)
        
        # Resource optimization suggestions
        resource_suggestions = self._suggest_resource_optimizations(insights)
        suggestions.extend(resource_suggestions)
        
        return suggestions
    
    def _predict_potential_failures(self, insights: Dict[str, Any]) -> List[str]:
        """
        Predict potential failures based on batch patterns.
        
        Args:
            insights: Performance insights from completed models
            
        Returns:
            List of failure prediction warnings
        """
        predictions = []
        
        completed_count = insights.get("completed_count", 0)
        if completed_count < 2:
            return predictions
        
        # Predict memory issues
        avg_time = insights.get("average_execution_time", 0)
        if avg_time > 600:  # 10 minutes
            predictions.append("⚠️  Long execution times may indicate memory pressure - monitor system resources")
        
        # Predict quality degradation
        avg_score = insights.get("average_score")
        best_score = insights.get("best_score")
        if avg_score and best_score and (best_score - avg_score) > 1.0:
            predictions.append("⚠️  High score variance detected - some models may be underperforming")
        
        # Predict timeout issues
        slowest_time = insights.get("slowest_time", 0)
        if slowest_time > 1200:  # 20 minutes
            predictions.append("⚠️  Very slow models detected - consider timeout settings for remaining runs")
        
        return predictions
    
    def _suggest_resource_optimizations(self, insights: Dict[str, Any]) -> List[str]:
        """
        Suggest resource optimization based on batch performance.
        
        Args:
            insights: Performance insights from completed models
            
        Returns:
            List of resource optimization suggestions
        """
        suggestions = []
        
        completed_count = insights.get("completed_count", 0)
        if completed_count < 2:
            return suggestions
        
        # Memory optimization
        avg_time = insights.get("average_execution_time", 0)
        if avg_time > 300:
            suggestions.append("💾 Consider model cleanup between runs to free memory")
        
        # Batch sizing optimization
        if completed_count >= 3:
            fastest_time = insights.get("fastest_time", 0)
            avg_time = insights.get("average_execution_time", 0)
            if avg_time < fastest_time * 1.2:  # Very consistent times
                suggestions.append("🚀 Consistent performance - consider increasing batch concurrency")
        
        # Quality vs speed trade-offs
        avg_score = insights.get("average_score")
        if avg_score and avg_score > 4.0 and avg_time < 120:
            suggestions.append("⚡ Good quality with fast execution - optimal configuration detected")
        
        return suggestions
    
    def report_completion(self, success: bool, summary_stats: Dict[str, Any] = None):
        """
        Report completion of this model's processing.
        
        Args:
            success: Whether processing completed successfully
            summary_stats: Summary statistics from the run
        """
        if not self.is_active():
            return
        
        completion_data = {
            "model": self.model_name,
            "success": success,
            "completion_time": time.time(),
            "batch_id": self.batch_id
        }
        
        if summary_stats:
            completion_data["summary"] = summary_stats
        
        self.report_progress("model_completed", completion_data)
    
    def log_error(self, error: Exception, context: Dict[str, Any] = None):
        """
        Log error with batch context for failure analysis.
        
        Args:
            error: Exception that occurred
            context: Additional context about the error
        """
        if not self.is_active():
            return
        
        error_data = {
            "model": self.model_name,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "batch_id": self.batch_id,
            "timestamp": time.time()
        }
        
        if context:
            error_data["context"] = context
        
        self.report_progress("model_error", error_data)


# Integration helper functions for easy use in story_pipeline.py
def setup_batch_communication(args) -> Optional[BatchCommunicator]:
    """
    Setup batch communication if running in batch mode.
    
    This function should be called early in story_pipeline.py to establish
    communication with the batch runner if available.
    
    Args:
        args: Parsed command-line arguments
        
    Returns:
        BatchCommunicator if batch mode is active, None otherwise
    """
    # Try command-line arguments first
    communicator = BatchCommunicator.from_args(args)
    if communicator:
        return communicator
    
    # Fall back to environment variables
    return BatchCommunicator.from_environment()


def report_pipeline_progress(communicator: Optional[BatchCommunicator], 
                           event_type: str, 
                           data: Dict[str, Any] = None):
    """
    Safely report progress if batch communication is available.
    
    Args:
        communicator: BatchCommunicator instance or None
        event_type: Type of progress event
        data: Event data
    """
    if communicator and communicator.is_active():
        communicator.report_progress(event_type, data)


def get_batch_optimizations(communicator: Optional[BatchCommunicator]) -> List[str]:
    """
    Get optimization suggestions if batch communication is available.
    
    Args:
        communicator: BatchCommunicator instance or None
        
    Returns:
        List of optimization suggestions
    """
    if communicator and communicator.is_active():
        return communicator.suggest_optimizations()
    return []


# Example integration with story_pipeline.py:
"""
def main():
    parser = create_argument_parser()
    args = parser.parse_args()
    
    # Setup batch communication
    batch_comm = setup_batch_communication(args)
    
    try:
        # ... existing pipeline setup ...
        
        # Report start of processing
        report_pipeline_progress(batch_comm, "pipeline_started", {
            "generator_model": args.generator_model,
            "evaluator_model": args.evaluator_model
        })
        
        # Get optimization suggestions
        suggestions = get_batch_optimizations(batch_comm)
        for suggestion in suggestions:
            logger.info(f"💡 Batch suggestion: {suggestion}")
        
        # ... run pipeline ...
        pipeline = StoryPipeline(config)
        results = pipeline.run_pipeline()
        
        # Report completion with stats
        if batch_comm:
            batch_comm.report_completion(True, {
                "generated_stories": results.successful_generations,
                "evaluated_stories": results.successful_evaluations,
                "execution_time": results.execution_time
            })
        
    except Exception as e:
        if batch_comm:
            batch_comm.log_error(e, {"phase": "pipeline_execution"})
        raise
"""
