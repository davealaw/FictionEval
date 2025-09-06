"""
Integration tests for quality control filtering and export capabilities.

Tests the OutputManager's quality control filtering methods and enhanced export
functionality to ensure proper handling of quality metadata in exports.
"""

import json
import csv
import tempfile
import shutil
from pathlib import Path
from typing import List, Dict, Any
import pytest

from pipeline.output_manager import OutputManager
from pipeline.quality_control import QualityCategory, QualityResult


class TestQualityFilteringExport:
    """Test suite for quality control filtering and export functionality."""
    
    def setup_method(self):
        """Set up test environment with temporary directory."""
        self.temp_dir = tempfile.mkdtemp()
        self.output_manager = OutputManager(self.temp_dir)
        
        # Create sample stories with quality control metadata
        self.sample_stories = self._create_sample_stories()
    
    def teardown_method(self):
        """Clean up temporary directory."""
        shutil.rmtree(self.temp_dir)
    
    def _create_sample_stories(self) -> List[Dict[str, Any]]:
        """Create sample stories with various quality control metadata."""
        stories = []
        
        # Story 1: Complete evaluation
        stories.append({
            'id': 1,
            'prompt': 'Write a story about adventure',
            'story': 'Once upon a time, there was a brave explorer...',
            'model': 'test-model-1',
            'theme': 'adventure',
            'time_period': 'modern',
            'scores': {
                'grammar': 8.5,
                'engagement': 9.0,
                'originality': 7.5,
                'character': 8.0,
                'summary': 'Well-written adventure story'
            },
            'stats': {
                'generation_time': 2.5,
                'tokens_per_second': 45.2,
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
        })
        
        # Story 2: Incomplete evaluation (truncated)
        stories.append({
            'id': 2,
            'prompt': 'Write a mystery story',
            'story': 'The detective walked into the room and saw...',
            'model': 'test-model-1',
            'theme': 'mystery',
            'time_period': 'modern',
            'scores': {
                'grammar': 7.0,
                'engagement': 6.5,
                'originality': None,  # Missing due to truncation
                'character': None,    # Missing due to truncation
                'summary': 'Incomplete evaluation'
            },
            'stats': {
                'generation_time': 1.8,
                'tokens_per_second': 38.7,
                'stop_reason': 'length'
            },
            'quality_result': {
                'category': 'incomplete',
                'stop_reason': 'length',
                'confidence_score': 0.3,
                'issues': ['Response truncated due to stop reason: length'],
                'recommendations': ['Increase max_tokens parameter'],
                'should_retry': True
            },
            'retry_count': 2,
            'quality_flags': ['truncated', 'incomplete_criteria'],
            'original_stop_reason': 'length',
            'final_stop_reason': 'length'
        })
        
        # Story 3: Unreliable evaluation (error)
        stories.append({
            'id': 3,
            'prompt': 'Write a sci-fi story',
            'story': 'In the year 2150, humanity had colonized Mars...',
            'model': 'test-model-2',
            'theme': 'sci-fi',
            'time_period': 'future',
            'scores': {
                'grammar': None,
                'engagement': None,
                'originality': None,
                'character': None,
                'summary': 'Evaluation failed'
            },
            'stats': {
                'generation_time': 0.5,
                'tokens_per_second': 0.0,
                'stop_reason': 'error'
            },
            'quality_result': {
                'category': 'unreliable',
                'stop_reason': 'error',
                'confidence_score': 0.1,
                'issues': ['Unreliable response due to: error'],
                'recommendations': ['Retry evaluation with same parameters'],
                'should_retry': True
            },
            'retry_count': 1,
            'quality_flags': ['evaluation_failed', 'model_error'],
            'original_stop_reason': 'error',
            'final_stop_reason': 'error'
        })
        
        # Story 4: Complete but low confidence
        stories.append({
            'id': 4,
            'prompt': 'Write a romance story',
            'story': 'Sarah met John at the coffee shop...',
            'model': 'test-model-2',
            'theme': 'romance',
            'time_period': 'modern',
            'scores': {
                'grammar': 6.0,
                'engagement': 7.0,
                'originality': 5.5,
                'character': 6.5,
                'summary': 'Average romance story'
            },
            'stats': {
                'generation_time': 3.2,
                'tokens_per_second': 32.1,
                'stop_reason': 'stop'
            },
            'quality_result': {
                'category': 'complete',
                'stop_reason': 'stop',
                'confidence_score': 0.45,
                'issues': ['Low confidence in evaluation quality'],
                'recommendations': ['Review evaluation criteria'],
                'should_retry': False
            },
            'retry_count': 0,
            'quality_flags': ['low_confidence'],
            'final_stop_reason': 'stop'
        })
        
        # Story 5: No quality data (legacy story)
        stories.append({
            'id': 5,
            'prompt': 'Write a fantasy story',
            'story': 'The wizard cast a powerful spell...',
            'model': 'test-model-1',
            'theme': 'fantasy',
            'time_period': 'medieval',
            'scores': {
                'grammar': 9.0,
                'engagement': 8.5,
                'originality': 8.0,
                'character': 9.5,
                'summary': 'Excellent fantasy story'
            },
            'stats': {
                'generation_time': 2.8,
                'tokens_per_second': 42.3,
                'stop_reason': 'stop'
            },
            # No quality_result - legacy story
            'retry_count': 0,
            'quality_flags': []
        })
        
        return stories
    
    def test_filter_by_quality_category(self):
        """Test filtering stories by quality categories."""
        # Test filtering for complete stories
        complete_stories = self.output_manager.filter_by_quality_category(
            self.sample_stories, [QualityCategory.COMPLETE]
        )
        assert len(complete_stories) == 2  # Stories 1 and 4
        assert all(story['id'] in [1, 4] for story in complete_stories)
        
        # Test filtering for incomplete stories
        incomplete_stories = self.output_manager.filter_by_quality_category(
            self.sample_stories, [QualityCategory.INCOMPLETE]
        )
        assert len(incomplete_stories) == 1  # Story 2
        assert incomplete_stories[0]['id'] == 2
        
        # Test filtering for unreliable stories
        unreliable_stories = self.output_manager.filter_by_quality_category(
            self.sample_stories, [QualityCategory.UNRELIABLE]
        )
        assert len(unreliable_stories) == 1  # Story 3
        assert unreliable_stories[0]['id'] == 3
        
        # Test filtering for multiple categories
        multi_category_stories = self.output_manager.filter_by_quality_category(
            self.sample_stories, [QualityCategory.COMPLETE, QualityCategory.INCOMPLETE]
        )
        assert len(multi_category_stories) == 3  # Stories 1, 2, and 4
        
        # Test filtering for unknown (should include story without quality data)
        unknown_stories = self.output_manager.filter_by_quality_category(
            self.sample_stories, [QualityCategory.UNKNOWN]
        )
        assert len(unknown_stories) == 1  # Story 5
        assert unknown_stories[0]['id'] == 5
    
    def test_filter_by_stop_reason(self):
        """Test filtering stories by stop reasons."""
        # Test filtering for 'stop' reason
        stop_stories = self.output_manager.filter_by_stop_reason(
            self.sample_stories, ['stop']
        )
        assert len(stop_stories) == 3  # Stories 1, 4, and 5
        
        # Test filtering for 'length' reason
        length_stories = self.output_manager.filter_by_stop_reason(
            self.sample_stories, ['length']
        )
        assert len(length_stories) == 1  # Story 2
        assert length_stories[0]['id'] == 2
        
        # Test filtering for 'error' reason
        error_stories = self.output_manager.filter_by_stop_reason(
            self.sample_stories, ['error']
        )
        assert len(error_stories) == 1  # Story 3
        assert error_stories[0]['id'] == 3
        
        # Test filtering for multiple stop reasons
        multi_reason_stories = self.output_manager.filter_by_stop_reason(
            self.sample_stories, ['stop', 'length']
        )
        assert len(multi_reason_stories) == 4  # Stories 1, 2, 4, and 5
    
    def test_filter_by_quality_flags(self):
        """Test filtering stories by quality flags."""
        # Test filtering for 'truncated' flag
        truncated_stories = self.output_manager.filter_by_quality_flags(
            self.sample_stories, ['truncated']
        )
        assert len(truncated_stories) == 1  # Story 2
        assert truncated_stories[0]['id'] == 2
        
        # Test filtering for 'evaluation_failed' flag
        failed_stories = self.output_manager.filter_by_quality_flags(
            self.sample_stories, ['evaluation_failed']
        )
        assert len(failed_stories) == 1  # Story 3
        assert failed_stories[0]['id'] == 3
        
        # Test filtering for multiple flags with match_any=True
        multi_flag_stories = self.output_manager.filter_by_quality_flags(
            self.sample_stories, ['truncated', 'low_confidence'], match_any=True
        )
        assert len(multi_flag_stories) == 2  # Stories 2 and 4
        
        # Test filtering for multiple flags with match_any=False
        all_flag_stories = self.output_manager.filter_by_quality_flags(
            self.sample_stories, ['truncated', 'incomplete_criteria'], match_any=False
        )
        assert len(all_flag_stories) == 1  # Story 2 (has both flags)
        assert all_flag_stories[0]['id'] == 2
    
    def test_filter_by_confidence_threshold(self):
        """Test filtering stories by confidence thresholds."""
        # Test filtering for high confidence (>= 0.8)
        high_confidence_stories = self.output_manager.filter_by_confidence_threshold(
            self.sample_stories, min_confidence=0.8
        )
        assert len(high_confidence_stories) == 1  # Story 1
        assert high_confidence_stories[0]['id'] == 1
        
        # Test filtering for low confidence (<= 0.5)
        low_confidence_stories = self.output_manager.filter_by_confidence_threshold(
            self.sample_stories, max_confidence=0.5
        )
        assert len(low_confidence_stories) == 3  # Stories 2, 3, and 4 (story 5 excluded as it has no confidence)
        
        # Test filtering for medium confidence (0.3 to 0.7)
        medium_confidence_stories = self.output_manager.filter_by_confidence_threshold(
            self.sample_stories, min_confidence=0.3, max_confidence=0.7
        )
        assert len(medium_confidence_stories) == 2  # Stories 2 and 4
    
    def test_apply_quality_filters(self):
        """Test applying multiple quality filters together."""
        # Test complex filter: complete stories with high confidence
        filters = {
            'categories': [QualityCategory.COMPLETE],
            'min_confidence': 0.8
        }
        filtered_stories = self.output_manager.apply_quality_filters(
            self.sample_stories, filters
        )
        assert len(filtered_stories) == 1  # Story 1
        assert filtered_stories[0]['id'] == 1
        
        # Test complex filter: stories with retries and specific stop reasons
        filters = {
            'stop_reasons': ['length', 'error'],
            'flags': ['truncated', 'evaluation_failed'],
            'match_any_flag': True
        }
        filtered_stories = self.output_manager.apply_quality_filters(
            self.sample_stories, filters
        )
        assert len(filtered_stories) == 2  # Stories 2 and 3
        
        # Test filter that should return no results
        filters = {
            'categories': [QualityCategory.COMPLETE],
            'flags': ['evaluation_failed']
        }
        filtered_stories = self.output_manager.apply_quality_filters(
            self.sample_stories, filters
        )
        assert len(filtered_stories) == 0
    
    def test_export_to_csv_with_quality_metadata(self):
        """Test CSV export includes quality control metadata."""
        csv_filename = "test_quality_export.csv"
        self.output_manager.export_to_csv(self.sample_stories, csv_filename)
        
        csv_path = Path(self.temp_dir) / csv_filename
        assert csv_path.exists()
        
        # Read and verify CSV content
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        
        assert len(rows) == 5
        
        # Check that quality control columns are present
        expected_quality_columns = [
            'quality_category', 'quality_confidence', 'stop_reason',
            'retry_count', 'quality_flags', 'quality_issues'
        ]
        
        for column in expected_quality_columns:
            assert column in rows[0].keys()
        
        # Verify specific quality data
        story_1_row = next(row for row in rows if row['id'] == '1')
        assert story_1_row['quality_category'] == 'complete'
        assert float(story_1_row['quality_confidence']) == 0.95
        assert story_1_row['stop_reason'] == 'stop'
        assert int(story_1_row['retry_count']) == 0
        
        story_2_row = next(row for row in rows if row['id'] == '2')
        assert story_2_row['quality_category'] == 'incomplete'
        assert float(story_2_row['quality_confidence']) == 0.3
        assert story_2_row['stop_reason'] == 'length'
        assert int(story_2_row['retry_count']) == 2
        assert 'truncated' in story_2_row['quality_flags']
    
    def test_export_to_jsonl_with_quality_metadata(self):
        """Test JSONL export preserves quality control metadata."""
        jsonl_filename = "test_quality_export.jsonl"
        self.output_manager.export_to_jsonl(self.sample_stories, jsonl_filename)
        
        jsonl_path = Path(self.temp_dir) / jsonl_filename
        assert jsonl_path.exists()
        
        # Read and verify JSONL content
        exported_stories = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                exported_stories.append(json.loads(line))
        
        assert len(exported_stories) == 5
        
        # Verify quality metadata is preserved
        story_1 = next(story for story in exported_stories if story['id'] == 1)
        assert 'quality_result' in story_1
        assert story_1['quality_result']['category'] == 'complete'
        assert story_1['quality_result']['confidence_score'] == 0.95
        assert story_1['retry_count'] == 0
        
        story_2 = next(story for story in exported_stories if story['id'] == 2)
        assert story_2['quality_result']['category'] == 'incomplete'
        assert story_2['retry_count'] == 2
        assert 'truncated' in story_2['quality_flags']
    
    def test_generate_summary_statistics_with_quality_data(self):
        """Test summary statistics include quality control metrics."""
        stats = self.output_manager.generate_summary_statistics(self.sample_stories)
        
        # Check that quality control statistics are included
        assert 'quality_control_statistics' in stats
        qc_stats = stats['quality_control_statistics']
        
        # Verify basic quality statistics
        assert qc_stats['total_with_quality_data'] == 4  # Stories 1-4 have quality data
        
        # Check category distribution
        assert 'category_distribution' in qc_stats
        cat_dist = qc_stats['category_distribution']
        assert 'complete' in cat_dist
        assert cat_dist['complete']['count'] == 2  # Stories 1 and 4
        assert cat_dist['incomplete']['count'] == 1  # Story 2
        assert cat_dist['unreliable']['count'] == 1  # Story 3
        
        # Check confidence statistics
        assert 'confidence_statistics' in qc_stats
        conf_stats = qc_stats['confidence_statistics']
        assert conf_stats['count'] == 4
        assert conf_stats['min'] == 0.1  # Story 3
        assert conf_stats['max'] == 0.95  # Story 1
        
        # Check retry statistics
        assert 'retry_statistics' in qc_stats
        retry_stats = qc_stats['retry_statistics']
        assert retry_stats['total_retries'] == 3  # 2 + 1 + 0 + 0 + 0
        assert retry_stats['stories_with_retries'] == 2  # Stories 2 and 3
        
        # Check stop reason distribution
        assert 'stop_reason_distribution' in qc_stats
        stop_dist = qc_stats['stop_reason_distribution']
        assert stop_dist['stop'] == 2  # Stories 1 and 4
        assert stop_dist['length'] == 1  # Story 2
        assert stop_dist['error'] == 1  # Story 3
    
    def test_export_quality_filtered_formats(self):
        """Test exporting with quality filters applied."""
        # Test exporting only complete stories
        quality_filters = {
            'categories': [QualityCategory.COMPLETE]
        }
        
        output_files = self.output_manager.export_quality_filtered_formats(
            self.sample_stories, "complete_stories", quality_filters
        )
        
        # Verify files were created with appropriate names
        assert 'jsonl' in output_files
        assert 'csv' in output_files
        assert 'summary' in output_files
        
        # Check that filename includes filter description
        jsonl_path = Path(output_files['jsonl'])
        assert 'complete_stories_filtered_cat-complete' in jsonl_path.name
        
        # Verify filtered content
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            exported_stories = [json.loads(line) for line in f]
        
        assert len(exported_stories) == 2  # Only stories 1 and 4
        assert all(story['id'] in [1, 4] for story in exported_stories)
    
    def test_export_quality_summary_report(self):
        """Test exporting detailed quality summary report."""
        report_path = self.output_manager.export_quality_summary_report(
            self.sample_stories, "test_quality_report.json"
        )
        
        assert Path(report_path).exists()
        
        # Read and verify report content
        with open(report_path, 'r', encoding='utf-8') as f:
            report = json.load(f)
        
        # Check report structure
        assert 'report_metadata' in report
        assert 'category_analysis' in report
        assert 'stop_reason_analysis' in report
        assert 'confidence_analysis' in report
        assert 'retry_analysis' in report
        assert 'model_quality_breakdown' in report
        assert 'recommendations' in report
        
        # Verify metadata
        assert report['report_metadata']['total_stories'] == 5
        assert report['report_metadata']['report_type'] == 'quality_control_summary'
        
        # Verify category analysis
        cat_analysis = report['category_analysis']
        assert cat_analysis['quality_rate'] == 50.0  # 2 complete out of 4 with quality data
        assert 'complete' in cat_analysis['distribution']
        assert cat_analysis['distribution']['complete']['count'] == 2
        
        # Verify model breakdown
        model_breakdown = report['model_quality_breakdown']
        assert 'test-model-1' in model_breakdown
        assert 'test-model-2' in model_breakdown
        
        # Verify recommendations are generated
        assert len(report['recommendations']) > 0
        assert any('quality rate is low' in rec.lower() for rec in report['recommendations'])
    
    def test_print_summary_report_with_quality_data(self, capsys):
        """Test that summary report includes quality control information."""
        stats = self.output_manager.generate_summary_statistics(self.sample_stories)
        self.output_manager.print_summary_report(stats)
        
        captured = capsys.readouterr()
        output = captured.out
        
        # Check that quality control section is included
        assert "QUALITY CONTROL METRICS" in output
        assert "Stories with Quality Data: 4" in output
        assert "Quality Categories:" in output
        assert "Complete:" in output
        assert "Incomplete:" in output
        assert "Unreliable:" in output
        assert "Confidence Score:" in output
        assert "Retry Rate:" in output
        assert "Top Stop Reasons:" in output
    
    def test_empty_stories_handling(self):
        """Test handling of empty story lists."""
        empty_stories = []
        
        # Test filtering methods with empty list
        filtered = self.output_manager.filter_by_quality_category(
            empty_stories, [QualityCategory.COMPLETE]
        )
        assert len(filtered) == 0
        
        filtered = self.output_manager.filter_by_stop_reason(empty_stories, ['stop'])
        assert len(filtered) == 0
        
        filtered = self.output_manager.filter_by_quality_flags(empty_stories, ['test'])
        assert len(filtered) == 0
        
        # Test statistics generation with empty list
        stats = self.output_manager.generate_summary_statistics(empty_stories)
        assert stats['total_stories'] == 0
        assert stats['quality_control_statistics']['total_with_quality_data'] == 0
    
    def test_stories_without_quality_data(self):
        """Test handling of stories without quality control metadata."""
        legacy_stories = [
            {
                'id': 1,
                'prompt': 'Test prompt',
                'story': 'Test story',
                'model': 'test-model',
                'scores': {'grammar': 8.0},
                'stats': {'generation_time': 2.0}
                # No quality_result, quality_flags, etc.
            }
        ]
        
        # Test filtering - should handle gracefully
        filtered = self.output_manager.filter_by_quality_category(
            legacy_stories, [QualityCategory.UNKNOWN]
        )
        assert len(filtered) == 1  # Should include story without quality data
        
        # Test export - should not fail
        self.output_manager.export_to_csv(legacy_stories, "legacy_test.csv")
        csv_path = Path(self.temp_dir) / "legacy_test.csv"
        assert csv_path.exists()
        
        # Verify CSV has quality columns but with empty/null values
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            row = next(reader)
            assert row['quality_category'] == ''
            assert row['quality_confidence'] == ''
            assert row['retry_count'] == '0'


if __name__ == '__main__':
    pytest.main([__file__])