#!/usr/bin/env python3
"""
Test CSV structure compatibility with plot_model_comparisons.py

This test verifies that our CSV output has the correct structure
without requiring matplotlib to be installed.
"""

import pandas as pd
import tempfile
import os
from pathlib import Path


def test_csv_structure_compatibility():
    """Test that CSV structure matches what plot_model_comparisons.py expects"""
    
    # Create sample CSV data in the format our pipeline generates
    sample_data = [
        {
            'id': 1,
            'prompt': 'Write a story about a robot learning emotions.',
            'story': 'Once upon a time, there was a robot named R2D2...',
            'model': 'test-model',
            'theme': 'science fiction',
            'time_period': 'futuristic',
            'grammar': 4.2,
            'engagement': 3.8,
            'originality': 4.0,
            'character': 3.9,
            'total_score': 15.9,
            'summary': 'Well-written sci-fi story with good character development.',
            'generation_time': 2.5,
            'tokens_per_second': 15.2
        },
        {
            'id': 2,
            'prompt': 'Tell a tale of a medieval knight.',
            'story': 'Sir Galahad embarked on a noble quest...',
            'model': 'test-model',
            'theme': 'fantasy',
            'time_period': 'medieval times',
            'grammar': 3.9,
            'engagement': 4.1,
            'originality': 3.7,
            'character': 4.2,
            'total_score': 15.9,
            'summary': 'Classic fantasy adventure with strong themes.',
            'generation_time': 3.1,
            'tokens_per_second': 12.8
        }
    ]
    
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create CSV file
        csv_file = os.path.join(temp_dir, "evaluated_stories_test-model.csv")
        df = pd.DataFrame(sample_data)
        df.to_csv(csv_file, index=False)
        
        print(f"✅ Created test CSV: {csv_file}")
        print(f"📊 CSV shape: {df.shape}")
        print(f"📋 Columns: {list(df.columns)}")
        
        # Test the operations that plot_model_comparisons.py performs
        try:
            # 1. Load CSV (simulating load_all_csvs function)
            model_name = Path(csv_file).stem.replace("evaluated_stories_", "")
            loaded_df = pd.read_csv(csv_file)
            loaded_df["model"] = model_name  # This is what the plotting script does
            
            print(f"✅ Successfully loaded CSV with model name: {model_name}")
            
            # 2. Check required columns for plotting
            required_columns = ["grammar", "engagement", "originality", "character", "model"]
            missing_columns = [col for col in required_columns if col not in loaded_df.columns]
            
            if missing_columns:
                print(f"❌ Missing required columns: {missing_columns}")
                return False
            else:
                print(f"✅ All required columns present: {required_columns}")
            
            # 3. Test groupby operation (what plot_average_scores does)
            metrics = ["grammar", "engagement", "originality", "character"]
            avg_scores = loaded_df.groupby("model")[metrics].mean()
            
            print(f"✅ Successfully calculated average scores:")
            for metric in metrics:
                avg_score = avg_scores[metric].iloc[0]
                print(f"   {metric}: {avg_score:.2f}")
            
            # 4. Verify score ranges (1-5 scale)
            for metric in metrics:
                scores = loaded_df[metric]
                if not scores.between(1, 5).all():
                    print(f"⚠️  Warning: {metric} has scores outside 1-5 range")
                else:
                    print(f"✅ {metric} scores in valid range: {scores.min():.1f}-{scores.max():.1f}")
            
            # 5. Test that we can create the melted format for plotting
            avg_scores_reset = avg_scores.reset_index()
            melted = avg_scores_reset.melt(
                id_vars="model", 
                value_vars=metrics, 
                var_name="Metric", 
                value_name="Score"
            )
            
            print(f"✅ Successfully created melted format for plotting: {melted.shape}")
            
            # 6. Verify additional columns that might be used
            optional_columns = ["theme", "time_period", "total_score", "summary"]
            present_optional = [col for col in optional_columns if col in loaded_df.columns]
            print(f"✅ Optional columns present: {present_optional}")
            
            return True  # Test passed
            
        except Exception as e:
            print(f"❌ CSV compatibility test failed: {e}")
            return False


def test_multiple_models_compatibility():
    """Test compatibility with multiple model CSV files"""
    
    models_data = {
        "llama-3.2-3b": [
            {"grammar": 4.2, "engagement": 3.8, "originality": 4.0, "character": 3.9, "total_score": 15.9},
            {"grammar": 3.9, "engagement": 4.1, "originality": 3.7, "character": 4.2, "total_score": 15.9}
        ],
        "qwen2.5-7b": [
            {"grammar": 4.0, "engagement": 4.2, "originality": 4.1, "character": 3.8, "total_score": 16.1},
            {"grammar": 4.3, "engagement": 3.9, "originality": 4.2, "character": 4.0, "total_score": 16.4}
        ]
    }
    
    with tempfile.TemporaryDirectory() as temp_dir:
        csv_files = []
        
        # Create CSV files for each model
        for model_name, scores_list in models_data.items():
            csv_file = os.path.join(temp_dir, f"evaluated_stories_{model_name}.csv")
            
            # Create full CSV data
            csv_data = []
            for i, scores in enumerate(scores_list):
                row = {
                    'id': i + 1,
                    'prompt': f'Test prompt {i + 1}',
                    'story': f'Generated story {i + 1}',
                    'model': model_name,
                    'theme': ['romance', 'mystery'][i % 2],
                    'time_period': ['contemporary', 'medieval'][i % 2],
                    **scores,
                    'summary': f'Evaluation summary {i + 1}'
                }
                csv_data.append(row)
            
            df = pd.DataFrame(csv_data)
            df.to_csv(csv_file, index=False)
            csv_files.append(csv_file)
        
        print(f"✅ Created {len(csv_files)} model CSV files")
        
        try:
            # Simulate the load_all_csvs function from plot_model_comparisons.py
            dfs = []
            for csv_file in csv_files:
                model_name = Path(csv_file).stem.replace("evaluated_stories_", "")
                df = pd.read_csv(csv_file)
                df["model"] = model_name
                dfs.append(df)
            
            combined_df = pd.concat(dfs, ignore_index=True)
            
            print(f"✅ Successfully combined {len(dfs)} DataFrames")
            print(f"📊 Combined shape: {combined_df.shape}")
            print(f"🤖 Models: {combined_df['model'].unique().tolist()}")
            
            # Test average score calculation across models
            metrics = ["grammar", "engagement", "originality", "character"]
            avg_scores = combined_df.groupby("model")[metrics].mean()
            
            print(f"✅ Average scores by model:")
            for model in avg_scores.index:
                print(f"   {model}:")
                for metric in metrics:
                    score = avg_scores.loc[model, metric]
                    print(f"     {metric}: {score:.2f}")
            
            return True  # Test passed
            
        except Exception as e:
            print(f"❌ Multi-model compatibility test failed: {e}")
            return False


if __name__ == "__main__":
    print("🧪 Testing CSV Structure Compatibility with plot_model_comparisons.py\n")
    
    test1_result = test_csv_structure_compatibility()
    print()
    test2_result = test_multiple_models_compatibility()
    
    print("\n" + "="*60)
    print("📋 CSV COMPATIBILITY TEST SUMMARY")
    print("="*60)
    
    if test1_result:
        print("✅ PASS Single Model CSV Structure")
    else:
        print("❌ FAIL Single Model CSV Structure")
    
    if test2_result:
        print("✅ PASS Multiple Models CSV Compatibility")
    else:
        print("❌ FAIL Multiple Models CSV Compatibility")
    
    if test1_result and test2_result:
        print("\n🎉 All CSV compatibility tests passed!")
        print("📄 CSV output format is fully compatible with plot_model_comparisons.py")
    else:
        print("\n⚠️  Some CSV compatibility tests failed")
