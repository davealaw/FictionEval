#!/usr/bin/env python3
"""
Demo script for quality control filtering and export capabilities.

This script demonstrates the new quality control filtering and export features
added to the OutputManager, showing how to filter evaluation results by quality
criteria and export them with quality metadata.
"""

import json
import tempfile
import shutil
import sys
from pathlib import Path
from typing import List, Dict, Any

# Add the parent directory to the Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.output_manager import OutputManager
from pipeline.quality_control import QualityCategory


def create_demo_stories() -> List[Dict[str, Any]]:
    """Create sample stories with various quality control scenarios."""
    return [
        {
            'id': 1,
            'prompt': 'Write an adventure story about a treasure hunt',
            'story': 'Captain Sarah navigated through the treacherous waters...',
            'model': 'gpt-4-turbo',
            'theme': 'adventure',
            'time_period': 'modern',
            'scores': {
                'grammar': 9.2,
                'engagement': 8.8,
                'originality': 8.5,
                'character': 9.0,
                'summary': 'Excellent adventure story with strong character development'
            },
            'stats': {
                'generation_time': 3.2,
                'tokens_per_second': 42.5,
                'stop_reason': 'stop'
            },
            'quality_result': {
                'category': 'complete',
                'stop_reason': 'stop',
                'confidence_score': 0.95,
                'issues': [],
                'recommendations': [],
                'should_retry': False
            },
            'retry_count': 0,
            'quality_flags': [],
            'final_stop_reason': 'stop'
        },
        {
            'id': 2,
            'prompt': 'Write a mystery story set in Victorian London',
            'story': 'Inspector Holmes examined the crime scene carefully...',
            'model': 'claude-3-sonnet',
            'theme': 'mystery',
            'time_period': 'victorian',
            'scores': {
                'grammar': 7.5,
                'engagement': 6.8,
                'originality': None,  # Missing due to truncation
                'character': None,    # Missing due to truncation
                'summary': 'Evaluation incomplete due to response truncation'
            },
            'stats': {
                'generation_time': 2.1,
                'tokens_per_second': 35.7,
                'stop_reason': 'length'
            },
            'quality_result': {
                'category': 'incomplete',
                'stop_reason': 'length',
                'confidence_score': 0.35,
                'issues': ['Response truncated due to stop reason: length', 'Missing criteria: originality, character'],
                'recommendations': ['Increase max_tokens parameter'],
                'should_retry': True
            },
            'retry_count': 2,
            'quality_flags': ['truncated', 'incomplete_criteria'],
            'original_stop_reason': 'length',
            'final_stop_reason': 'length'
        },
        {
            'id': 3,
            'prompt': 'Write a science fiction story about time travel',
            'story': 'Dr. Martinez stepped into the temporal displacement chamber...',
            'model': 'llama-3-70b',
            'theme': 'sci-fi',
            'time_period': 'future',
            'scores': {
                'grammar': None,
                'engagement': None,
                'originality': None,
                'character': None,
                'summary': 'Evaluation failed due to model error'
            },
            'stats': {
                'generation_time': 0.8,
                'tokens_per_second': 0.0,
                'stop_reason': 'error'
            },
            'quality_result': {
                'category': 'unreliable',
                'stop_reason': 'error',
                'confidence_score': 0.05,
                'issues': ['Unreliable response due to: error', 'Response is not valid JSON'],
                'recommendations': ['Retry evaluation with same parameters', 'Check model stability'],
                'should_retry': True
            },
            'retry_count': 3,
            'quality_flags': ['evaluation_failed', 'model_error', 'json_parse_error'],
            'original_stop_reason': 'error',
            'final_stop_reason': 'error'
        },
        {
            'id': 4,
            'prompt': 'Write a romance story about second chances',
            'story': 'Emma walked into the coffee shop where she first met David...',
            'model': 'gpt-4-turbo',
            'theme': 'romance',
            'time_period': 'modern',
            'scores': {
                'grammar': 8.0,
                'engagement': 7.5,
                'originality': 6.8,
                'character': 7.2,
                'summary': 'Solid romance story with good emotional depth'
            },
            'stats': {
                'generation_time': 2.8,
                'tokens_per_second': 38.9,
                'stop_reason': 'stop'
            },
            'quality_result': {
                'category': 'complete',
                'stop_reason': 'stop',
                'confidence_score': 0.88,
                'issues': [],
                'recommendations': [],
                'should_retry': False
            },
            'retry_count': 0,
            'quality_flags': [],
            'final_stop_reason': 'stop'
        },
        {
            'id': 5,
            'prompt': 'Write a horror story about an abandoned house',
            'story': 'The old Victorian mansion stood silently in the moonlight...',
            'model': 'claude-3-sonnet',
            'theme': 'horror',
            'time_period': 'modern',
            'scores': {
                'grammar': 6.5,
                'engagement': 8.2,
                'originality': 7.8,
                'character': 6.0,
                'summary': 'Atmospheric horror story with some pacing issues'
            },
            'stats': {
                'generation_time': 4.1,
                'tokens_per_second': 28.3,
                'stop_reason': 'stop'
            },
            'quality_result': {
                'category': 'complete',
                'stop_reason': 'stop',
                'confidence_score': 0.42,  # Low confidence despite completion
                'issues': ['Low confidence in evaluation quality'],
                'recommendations': ['Review evaluation criteria', 'Consider manual review'],
                'should_retry': False
            },
            'retry_count': 0,
            'quality_flags': ['low_confidence', 'manual_review_suggested'],
            'final_stop_reason': 'stop'
        },
        {
            'id': 6,
            'prompt': 'Write a fantasy story about a magical kingdom',
            'story': 'In the realm of Eldoria, where magic flowed like rivers...',
            'model': 'llama-3-70b',
            'theme': 'fantasy',
            'time_period': 'medieval',
            'scores': {
                'grammar': 9.5,
                'engagement': 9.2,
                'originality': 8.8,
                'character': 9.1,
                'summary': 'Outstanding fantasy story with rich world-building'
            },
            'stats': {
                'generation_time': 3.5,
                'tokens_per_second': 41.2,
                'stop_reason': 'stop'
            },
            # No quality_result - legacy story before quality control was implemented
            'retry_count': 0,
            'quality_flags': []
        }
    ]


def demo_basic_filtering():
    """Demonstrate basic quality filtering capabilities."""
    print("\n" + "="*80)
    print("DEMO: Basic Quality Filtering")
    print("="*80)
    
    # Create temporary directory for demo
    temp_dir = tempfile.mkdtemp()
    output_manager = OutputManager(temp_dir)
    
    try:
        stories = create_demo_stories()
        print(f"📚 Created {len(stories)} demo stories")
        
        # Filter by quality category
        print("\n🎯 Filtering by Quality Category:")
        
        complete_stories = output_manager.filter_by_quality_category(
            stories, [QualityCategory.COMPLETE]
        )
        print(f"  Complete stories: {len(complete_stories)} (IDs: {[s['id'] for s in complete_stories]})")
        
        incomplete_stories = output_manager.filter_by_quality_category(
            stories, [QualityCategory.INCOMPLETE]
        )
        print(f"  Incomplete stories: {len(incomplete_stories)} (IDs: {[s['id'] for s in incomplete_stories]})")
        
        unreliable_stories = output_manager.filter_by_quality_category(
            stories, [QualityCategory.UNRELIABLE]
        )
        print(f"  Unreliable stories: {len(unreliable_stories)} (IDs: {[s['id'] for s in unreliable_stories]})")
        
        # Filter by stop reason
        print("\n🛑 Filtering by Stop Reason:")
        
        natural_stop_stories = output_manager.filter_by_stop_reason(stories, ['stop'])
        print(f"  Natural stop ('stop'): {len(natural_stop_stories)} stories")
        
        truncated_stories = output_manager.filter_by_stop_reason(stories, ['length'])
        print(f"  Truncated ('length'): {len(truncated_stories)} stories")
        
        error_stories = output_manager.filter_by_stop_reason(stories, ['error'])
        print(f"  Error ('error'): {len(error_stories)} stories")
        
        # Filter by confidence threshold
        print("\n📊 Filtering by Confidence Threshold:")
        
        high_confidence = output_manager.filter_by_confidence_threshold(
            stories, min_confidence=0.8
        )
        print(f"  High confidence (≥0.8): {len(high_confidence)} stories")
        
        low_confidence = output_manager.filter_by_confidence_threshold(
            stories, max_confidence=0.5
        )
        print(f"  Low confidence (≤0.5): {len(low_confidence)} stories")
        
        # Filter by quality flags
        print("\n🏷️  Filtering by Quality Flags:")
        
        flagged_stories = output_manager.filter_by_quality_flags(
            stories, ['truncated', 'evaluation_failed', 'low_confidence'], match_any=True
        )
        print(f"  Stories with quality issues: {len(flagged_stories)} stories")
        
        manual_review_stories = output_manager.filter_by_quality_flags(
            stories, ['manual_review_suggested']
        )
        print(f"  Stories needing manual review: {len(manual_review_stories)} stories")
        
    finally:
        shutil.rmtree(temp_dir)


def demo_advanced_filtering():
    """Demonstrate advanced multi-criteria filtering."""
    print("\n" + "="*80)
    print("DEMO: Advanced Multi-Criteria Filtering")
    print("="*80)
    
    temp_dir = tempfile.mkdtemp()
    output_manager = OutputManager(temp_dir)
    
    try:
        stories = create_demo_stories()
        
        # Complex filter 1: High-quality complete stories
        print("\n🌟 High-Quality Complete Stories:")
        quality_filters = {
            'categories': [QualityCategory.COMPLETE],
            'min_confidence': 0.8,
            'stop_reasons': ['stop']
        }
        
        high_quality_stories = output_manager.apply_quality_filters(stories, quality_filters)
        print(f"  Found {len(high_quality_stories)} high-quality complete stories")
        for story in high_quality_stories:
            confidence = story['quality_result']['confidence_score']
            print(f"    Story {story['id']}: {story['theme']} (confidence: {confidence:.2f})")
        
        # Complex filter 2: Stories needing attention
        print("\n⚠️  Stories Needing Attention:")
        attention_filters = {
            'categories': [QualityCategory.INCOMPLETE, QualityCategory.UNRELIABLE],
            'flags': ['truncated', 'evaluation_failed', 'low_confidence'],
            'match_any_flag': True
        }
        
        attention_stories = output_manager.apply_quality_filters(stories, attention_filters)
        print(f"  Found {len(attention_stories)} stories needing attention")
        for story in attention_stories:
            quality_result = story.get('quality_result', {})
            category = quality_result.get('category', 'unknown')
            issues = quality_result.get('issues', [])
            print(f"    Story {story['id']}: {category} - {len(issues)} issues")
        
        # Complex filter 3: Model-specific quality analysis
        print("\n🤖 Model-Specific Quality Analysis:")
        
        for model in ['gpt-4-turbo', 'claude-3-sonnet', 'llama-3-70b']:
            model_stories = [s for s in stories if s.get('model') == model]
            if model_stories:
                complete_count = len(output_manager.filter_by_quality_category(
                    model_stories, [QualityCategory.COMPLETE]
                ))
                total_with_quality = len([s for s in model_stories if s.get('quality_result')])
                
                if total_with_quality > 0:
                    quality_rate = complete_count / total_with_quality * 100
                    print(f"    {model}: {quality_rate:.1f}% quality rate ({complete_count}/{total_with_quality})")
                else:
                    print(f"    {model}: No quality data available")
        
    finally:
        shutil.rmtree(temp_dir)


def demo_export_capabilities():
    """Demonstrate enhanced export capabilities with quality metadata."""
    print("\n" + "="*80)
    print("DEMO: Enhanced Export Capabilities")
    print("="*80)
    
    temp_dir = tempfile.mkdtemp()
    output_manager = OutputManager(temp_dir)
    
    try:
        stories = create_demo_stories()
        
        # Export all stories with quality metadata
        print("\n📤 Exporting All Stories with Quality Metadata:")
        all_files = output_manager.export_all_formats(stories, "demo_all_stories")
        
        print("  Exported files:")
        for format_name, file_path in all_files.items():
            file_size = Path(file_path).stat().st_size
            print(f"    {format_name.upper()}: {Path(file_path).name} ({file_size} bytes)")
        
        # Export filtered stories
        print("\n🎯 Exporting Filtered Stories:")
        
        # Export only high-quality stories
        quality_filters = {
            'categories': [QualityCategory.COMPLETE],
            'min_confidence': 0.8
        }
        
        filtered_files = output_manager.export_quality_filtered_formats(
            stories, "demo_high_quality", quality_filters
        )
        
        print("  High-quality stories exported:")
        for format_name, file_path in filtered_files.items():
            print(f"    {format_name.upper()}: {Path(file_path).name}")
        
        # Export quality summary report
        print("\n📊 Exporting Quality Summary Report:")
        report_path = output_manager.export_quality_summary_report(
            stories, "demo_quality_report.json"
        )
        
        # Read and display key metrics from the report
        with open(report_path, 'r') as f:
            report = json.load(f)
        
        print("  Quality Summary:")
        cat_analysis = report.get('category_analysis', {})
        if 'quality_rate' in cat_analysis:
            print(f"    Overall Quality Rate: {cat_analysis['quality_rate']:.1f}%")
        
        if 'category_distribution' in cat_analysis:
            print("    Category Distribution:")
            for category, data in cat_analysis['category_distribution'].items():
                print(f"      {category.title()}: {data['count']} ({data['percentage']:.1f}%)")
        
        retry_analysis = report.get('retry_analysis', {})
        if 'retry_rate' in retry_analysis:
            print(f"    Retry Rate: {retry_analysis['retry_rate']:.1f}%")
        
        recommendations = report.get('recommendations', [])
        if recommendations:
            print("    Recommendations:")
            for i, rec in enumerate(recommendations[:3], 1):  # Show first 3
                print(f"      {i}. {rec}")
        
        # Demonstrate CSV with quality columns
        print("\n📋 CSV Export with Quality Columns:")
        csv_path = Path(temp_dir) / "demo_all_stories.csv"
        
        # Read first few rows to show quality columns
        import csv as csv_module
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv_module.DictReader(f)
            headers = reader.fieldnames
            
            quality_columns = [col for col in headers if 'quality' in col.lower() or col in ['stop_reason', 'retry_count']]
            print(f"    Quality-related columns: {', '.join(quality_columns)}")
            
            # Show sample data
            rows = list(reader)
            if rows:
                sample_row = rows[0]  # First story
                print(f"    Sample data (Story {sample_row['id']}):")
                for col in quality_columns:
                    value = sample_row.get(col, 'N/A')
                    print(f"      {col}: {value}")
        
    finally:
        shutil.rmtree(temp_dir)


def demo_quality_statistics():
    """Demonstrate quality control statistics generation."""
    print("\n" + "="*80)
    print("DEMO: Quality Control Statistics")
    print("="*80)
    
    temp_dir = tempfile.mkdtemp()
    output_manager = OutputManager(temp_dir)
    
    try:
        stories = create_demo_stories()
        
        # Generate comprehensive statistics
        stats = output_manager.generate_summary_statistics(stories)
        
        # Display quality control statistics
        qc_stats = stats.get('quality_control_statistics', {})
        
        print(f"\n📈 Quality Control Statistics:")
        print(f"  Total Stories: {stats['total_stories']}")
        print(f"  Stories with Quality Data: {qc_stats.get('total_with_quality_data', 0)}")
        
        # Category distribution
        if 'category_distribution' in qc_stats:
            print("\n  Quality Category Distribution:")
            for category, data in qc_stats['category_distribution'].items():
                print(f"    {category.title()}: {data['count']} ({data['percentage']:.1f}%)")
        
        # Confidence statistics
        if 'confidence_statistics' in qc_stats:
            conf_stats = qc_stats['confidence_statistics']
            print(f"\n  Confidence Statistics:")
            print(f"    Mean: {conf_stats['mean']:.3f}")
            print(f"    Range: {conf_stats['min']:.3f} - {conf_stats['max']:.3f}")
            print(f"    Standard Deviation: {conf_stats['std_dev']:.3f}")
        
        # Retry statistics
        if 'retry_statistics' in qc_stats:
            retry_stats = qc_stats['retry_statistics']
            print(f"\n  Retry Statistics:")
            print(f"    Total Retries: {retry_stats['total_retries']}")
            print(f"    Stories with Retries: {retry_stats['stories_with_retries']}")
            print(f"    Retry Rate: {retry_stats['retry_rate']:.1f}%")
            print(f"    Average Retries per Story: {retry_stats['average_retries_per_story']:.2f}")
        
        # Stop reason distribution
        if 'stop_reason_distribution' in qc_stats:
            print(f"\n  Stop Reason Distribution:")
            for reason, count in qc_stats['stop_reason_distribution'].items():
                print(f"    {reason}: {count}")
        
        # Quality flags distribution
        if 'quality_flags_distribution' in qc_stats:
            print(f"\n  Quality Flags Distribution:")
            for flag, count in qc_stats['quality_flags_distribution'].items():
                print(f"    {flag}: {count}")
        
        # Print formatted summary report
        print("\n" + "="*60)
        print("FORMATTED SUMMARY REPORT")
        print("="*60)
        output_manager.print_summary_report(stats)
        
    finally:
        shutil.rmtree(temp_dir)


def main():
    """Run all quality control filtering and export demos."""
    print("🎯 Quality Control Filtering and Export Demo")
    print("=" * 80)
    print("This demo showcases the new quality control filtering and export")
    print("capabilities added to the OutputManager class.")
    
    try:
        demo_basic_filtering()
        demo_advanced_filtering()
        demo_export_capabilities()
        demo_quality_statistics()
        
        print("\n" + "="*80)
        print("✅ Demo completed successfully!")
        print("="*80)
        print("\nKey Features Demonstrated:")
        print("• Filter stories by quality categories (complete, incomplete, unreliable)")
        print("• Filter by stop reasons and confidence thresholds")
        print("• Filter by quality flags with flexible matching")
        print("• Apply multiple filters simultaneously")
        print("• Export with quality metadata in CSV and JSONL formats")
        print("• Generate detailed quality summary reports")
        print("• Enhanced statistics with quality control metrics")
        print("• Backward compatibility with existing data")
        
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()