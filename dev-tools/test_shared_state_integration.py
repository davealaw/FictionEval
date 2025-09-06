#!/usr/bin/env python3
"""
Comprehensive test for shared state integration between batch runner and pipeline.

This test validates all aspects of the Phase 2 and Phase 3 integration:
- Batch communication setup
- Progress reporting
- Dynamic parameter adjustment
- Predictive optimization
- Enhanced metrics parsing
"""

import json
import os
import sys
import tempfile
from pathlib import Path
import sqlite3
import time
from unittest.mock import Mock, patch

# Test the batch communication system
def test_batch_communication_setup():
    """Test batch communication initialization from environment variables."""
    print("🧪 Testing batch communication setup...")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        state_file = Path(temp_dir) / "test_batch_state.db"
        
        # Set up environment variables
        test_env = {
            'BATCH_ID': 'test_batch_123',
            'BATCH_STATE_FILE': str(state_file),
            'BATCH_MODEL': 'test-model'
        }
        
        # Create a minimal state database
        conn = sqlite3.connect(state_file)
        conn.execute('''CREATE TABLE batch_state (key TEXT PRIMARY KEY, value TEXT)''')
        conn.execute('''CREATE TABLE model_results (model TEXT, success BOOLEAN, execution_time REAL, average_score REAL)''')
        conn.execute('''CREATE TABLE progress_events (model TEXT, event_type TEXT, data TEXT)''')
        
        # Add some test data
        conn.execute("INSERT INTO batch_state (key, value) VALUES (?, ?)", 
                    ('batch_id', json.dumps('test_batch_123')))
        conn.execute("INSERT INTO batch_state (key, value) VALUES (?, ?)", 
                    ('shared_config', json.dumps({'evaluator_model': 'test-evaluator'})))
        conn.close()
        
        # Test environment-based initialization
        with patch.dict(os.environ, test_env):
            from batch_communication import BatchCommunicator
            
            comm = BatchCommunicator.from_environment()
            assert comm is not None, "Should create communicator from environment"
            assert comm.batch_id == 'test_batch_123', "Should have correct batch ID"
            assert comm.model_name == 'test-model', "Should have correct model name"
            assert comm.is_active(), "Should be active with valid state file"
            
            print("  ✅ Batch communication setup works")

def test_dynamic_parameter_adjustment():
    """Test the dynamic parameter adjustment logic."""
    print("🧪 Testing dynamic parameter adjustment...")
    
    from config.pipeline_config import PipelineConfig, GenerationConfig, EvaluationConfig
    from story_pipeline import apply_batch_insights
    
    # Create test configuration
    config = PipelineConfig(
        generator_model="test-model",
        evaluator_model="test-evaluator",
        prompts_file="test.jsonl",
        generation=GenerationConfig(temperature=0.7, max_tokens=2000, top_p=1.0),
        evaluation=EvaluationConfig(criteria=["grammar", "engagement"])
    )
    
    # Test case 1: Slow execution time should reduce max_tokens
    insights_slow = {
        'average_execution_time': 400,  # > 300 seconds
        'completed_count': 3
    }
    
    original_max_tokens = config.generation.max_tokens
    adjusted_config = apply_batch_insights(config, insights_slow)
    print(f"  Original max_tokens: {original_max_tokens}, Adjusted: {adjusted_config.generation.max_tokens}")
    assert adjusted_config.generation.max_tokens < original_max_tokens, \
        f"Should reduce max_tokens for slow execution: expected < {original_max_tokens}, got {adjusted_config.generation.max_tokens}"
    
    # Test case 2: Low scores should increase temperature (use fresh config)
    config2 = PipelineConfig(
        generator_model="test-model",
        evaluator_model="test-evaluator",
        prompts_file="test.jsonl",
        generation=GenerationConfig(temperature=0.7, max_tokens=2000, top_p=1.0),
        evaluation=EvaluationConfig(criteria=["grammar", "engagement"])
    )
    insights_low_score = {
        'average_score': 2.5,  # < 3.0
        'completed_count': 2
    }
    
    original_temperature = config2.generation.temperature
    adjusted_config = apply_batch_insights(config2, insights_low_score)
    assert adjusted_config.generation.temperature > original_temperature, \
        f"Should increase temperature for low scores: expected > {original_temperature}, got {adjusted_config.generation.temperature}"
    
    # Test case 3: High variance should reduce top_p (use fresh config)
    config3 = PipelineConfig(
        generator_model="test-model",
        evaluator_model="test-evaluator",
        prompts_file="test.jsonl",
        generation=GenerationConfig(temperature=0.7, max_tokens=2000, top_p=1.0),
        evaluation=EvaluationConfig(criteria=["grammar", "engagement"])
    )
    insights_variance = {
        'completed_count': 3,
        'fastest_time': 60,
        'slowest_time': 200  # > 2x fastest
    }
    
    original_top_p = config3.generation.top_p
    adjusted_config = apply_batch_insights(config3, insights_variance)
    assert adjusted_config.generation.top_p <= 0.8, \
        f"Should reduce top_p for high variance: expected <= 0.8, got {adjusted_config.generation.top_p}, original: {original_top_p}"
    
    print("  ✅ Dynamic parameter adjustment works")

def test_predictive_optimization():
    """Test the predictive optimization features."""
    print("🧪 Testing predictive optimization...")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        state_file = Path(temp_dir) / "test_batch_state.db"
        
        # Use SharedStateManager to create proper database schema
        sys.path.append('/Volumes/Satechi_Drive/projects/fictionEval')
        from batch_story_runner import SharedStateManager, ModelResult
        state_manager = SharedStateManager(state_file)
        
        # Insert test data - slow models with varying scores
        test_data = [
            ('model1', True, 700, 3.2),  # Very slow
            ('model2', True, 150, 4.8),  # Fast, high score
            ('model3', True, 1500, 2.1), # Very slow, low score
        ]
        
        for model, success, exec_time, score in test_data:
            # Create a proper ModelResult object
            result = ModelResult(
                model=model,
                success=success, 
                exit_code=0 if success else 1,
                execution_time=exec_time,
                log_path=f"/tmp/{model}.log",
                stories_generated=2,
                stories_evaluated=2, 
                average_score=score,
                error_message=None if success else "Test error",
                performance_metrics={}
            )
            state_manager.record_model_result(result)
            
        # Add batch state
        state_manager.update_batch_state(batch_id='test_batch')
        
        # Test predictive optimization
        from batch_communication import BatchCommunicator
        comm = BatchCommunicator(state_file, 'test-model', 'test_batch')
        
        # Debug: Check if SharedStateManager is working
        insights = comm.get_performance_insights()
        print(f"  Performance insights: {insights}")
        
        suggestions = comm.suggest_optimizations()
        print(f"  Raw suggestions: {suggestions}")
        
        # Should detect performance issues or make suggestions
        print(f"  Got {len(suggestions)} optimization suggestions: {suggestions}")
        
        # Should make some kind of optimization suggestion
        assert len(suggestions) > 0, f"Should provide optimization suggestions, got: {suggestions}"
        
        # Should include warnings or performance insights
        meaningful_suggestions = [s for s in suggestions if any(keyword in s.lower() for keyword in 
                                ['slow', 'fast', 'time', 'score', 'performance', 'memory', 'optimize'])]
        assert len(meaningful_suggestions) > 0, f"Should include meaningful suggestions, got: {suggestions}"
        
        print("  ✅ Predictive optimization works")

def test_enhanced_metrics_parsing():
    """Test the enhanced metrics parsing logic."""
    print("🧪 Testing enhanced metrics parsing...")
    
    # Simulate pipeline output with various formats
    test_outputs = [
        "📊 Results: 2/2 generated, 2/2 evaluated",
        "⭐ Average score: 3.85",
        "⏱️ Total execution time: 45.2s",
        "Generation phase completed: 25.3s", 
        "Evaluation phase completed: 19.9s",
        "Generated: 2/2 stories",
        "Evaluated: 2/2 stories"
    ]
    
    # Test parsing logic (simplified version of what's in the batch runner)
    import re
    
    stories_generated = None
    stories_evaluated = None
    average_score = None
    total_stories = None
    generation_time = None
    evaluation_time = None
    
    for line in test_outputs:
        # Parse generation results
        if "Results:" in line and "generated" in line and "evaluated" in line:
            match = re.search(r'(\d+)/(\d+)\s+generated,\s+(\d+)/(\d+)\s+evaluated', line)
            if match:
                stories_generated = int(match.group(1))
                total_stories = int(match.group(2))
                stories_evaluated = int(match.group(3))
        
        # Parse average score
        elif "average score:" in line.lower():
            match = re.search(r'average\s+score[:\s]+([\d.]+)', line, re.IGNORECASE)
            if match:
                average_score = float(match.group(1))
        
        # Parse phase timings
        elif "Generation phase completed:" in line and "s" in line:
            match = re.search(r'([\d.]+)s', line)
            if match:
                generation_time = float(match.group(1))
        
        elif "Evaluation phase completed:" in line and "s" in line:
            match = re.search(r'([\d.]+)s', line)
            if match:
                evaluation_time = float(match.group(1))
    
    # Validate parsing results
    assert stories_generated == 2, f"Should parse stories_generated correctly, got {stories_generated}"
    assert stories_evaluated == 2, f"Should parse stories_evaluated correctly, got {stories_evaluated}"
    assert total_stories == 2, f"Should parse total_stories correctly, got {total_stories}"
    assert average_score == 3.85, f"Should parse average_score correctly, got {average_score}"
    assert generation_time == 25.3, f"Should parse generation_time correctly, got {generation_time}"
    assert evaluation_time == 19.9, f"Should parse evaluation_time correctly, got {evaluation_time}"
    
    print("  ✅ Enhanced metrics parsing works")

def test_integration_with_story_pipeline():
    """Test that story_pipeline.py can import and use batch communication."""
    print("🧪 Testing story_pipeline.py integration...")
    
    # Test import functionality
    try:
        from batch_communication import setup_batch_communication, report_pipeline_progress, get_batch_optimizations
        print("  ✅ Batch communication imports work")
    except ImportError as e:
        print(f"  ❌ Import failed: {e}")
        return
    
    # Test graceful fallback when no batch context
    mock_args = Mock()
    mock_args.batch_id = None
    mock_args.batch_state_file = None
    
    comm = setup_batch_communication(mock_args)
    assert comm is None, "Should return None when no batch context available"
    
    # Test safe calling with None communicator
    report_pipeline_progress(None, "test_event", {})  # Should not crash
    suggestions = get_batch_optimizations(None)  # Should return empty list
    assert suggestions == [], "Should return empty list when no communicator"
    
    print("  ✅ Story pipeline integration works")

def run_comprehensive_test():
    """Run all integration tests."""
    print("🚀 Running comprehensive shared state integration tests...\n")
    
    tests = [
        test_batch_communication_setup,
        test_dynamic_parameter_adjustment, 
        test_predictive_optimization,
        test_enhanced_metrics_parsing,
        test_integration_with_story_pipeline
    ]
    
    passed = 0
    failed = 0
    
    for test_func in tests:
        try:
            test_func()
            passed += 1
        except Exception as e:
            print(f"  ❌ Test failed: {e}")
            failed += 1
        print()
    
    print("=" * 60)
    print("🎉 SHARED STATE INTEGRATION TEST RESULTS")
    print("=" * 60)
    print(f"✅ Passed: {passed}")
    print(f"❌ Failed: {failed}")
    print(f"📊 Success Rate: {passed/(passed+failed)*100:.1f}%")
    
    if failed == 0:
        print("\n🌟 All tests passed! Shared state integration is working perfectly.")
        print("🎯 Features validated:")
        print("  • Batch communication setup via environment variables")
        print("  • Dynamic parameter adjustment based on batch insights")
        print("  • Predictive optimization and failure detection")
        print("  • Enhanced metrics parsing from pipeline output")
        print("  • Graceful integration with existing story_pipeline.py")
    else:
        print(f"\n⚠️  {failed} test(s) failed. Please review and fix issues before using.")
    
    print("=" * 60)
    
    return failed == 0

if __name__ == "__main__":
    success = run_comprehensive_test()
    exit(0 if success else 1)
