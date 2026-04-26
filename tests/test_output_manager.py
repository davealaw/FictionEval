"""
Unit tests for the output manager module.

Tests output formatting, file generation, summary statistics,
and backward compatibility with existing CSV structure.
"""

import sys
import unittest
import tempfile
import json
import csv
import os
from pathlib import Path
from unittest.mock import patch, mock_open

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.output_manager import OutputManager


class TestOutputManager(unittest.TestCase):
    """Test cases for OutputManager class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.output_manager = OutputManager(self.temp_dir)
        
        # Sample story data for testing
        self.sample_stories = [
            {
                "id": 1,
                "prompt": "Write a story about a robot",
                "story": (
                    "Title: Beep at Dawn\n\n"
                    "Beep woke before the city and listened to the tram wires sing in the fog. "
                    "He spent each morning repairing clocks for neighbors who trusted his careful hands. "
                    "When the mayor's tower stopped at sunrise, Beep climbed it alone and set the whole street moving again."
                ),
                "model": "test-model-1",
                "theme": "sci-fi",
                "time_period": "future",
                "scores": {
                    "grammar": 4.5,
                    "engagement": 4.0,
                    "originality": 3.5,
                    "character": 4.2,
                    "summary": "Well-written story with good character development"
                },
                "stats": {
                    "generation_time": 2.5,
                    "tokens_per_second": 15.2,
                    "prompt_tokens": 10,
                    "completion_tokens": 50,
                    "total_tokens": 60
                }
            },
            {
                "id": 2,
                "prompt": "Write a story about magic",
                "story": (
                    "Title: The Last Ember\n\n"
                    "Mara found the ember buried beneath the old chapel stones and felt it answer her touch. "
                    "She carried it through the storm while the village bells rang behind her. "
                    "By midnight the ruined fields were glowing again, and the people finally understood what she had protected."
                ),
                "model": "test-model-2",
                "theme": "fantasy",
                "time_period": "medieval",
                "scores": {
                    "grammar": 3.8,
                    "engagement": 4.5,
                    "originality": 4.8,
                    "character": 3.2,
                    "summary": "Creative and engaging fantasy story"
                },
                "stats": {
                    "generation_time": 1.8,
                    "tokens_per_second": 18.7,
                    "prompt_tokens": 8,
                    "completion_tokens": 35,
                    "total_tokens": 43
                }
            }
        ]
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_create_output_directory(self):
        """Test output directory creation."""
        # Test with new directory
        new_dir = os.path.join(self.temp_dir, "new_output")
        manager = OutputManager(new_dir)
        
        self.assertTrue(os.path.exists(new_dir))
        self.assertEqual(manager.create_output_directory(), new_dir)
    
    def test_export_to_jsonl(self):
        """Test JSONL export functionality."""
        filename = "test_stories.jsonl"
        self.output_manager.export_to_jsonl(self.sample_stories, filename)
        
        # Check file exists
        output_path = Path(self.temp_dir) / filename
        self.assertTrue(output_path.exists())
        
        # Check content
        with open(output_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        self.assertEqual(len(lines), 2)
        
        # Parse and verify first story
        story1 = json.loads(lines[0])
        self.assertEqual(story1['id'], 1)
        self.assertEqual(story1['prompt'], "Write a story about a robot")
        self.assertEqual(story1['scores']['grammar'], 4.5)
    
    def test_export_to_jsonl_adds_extension(self):
        """Test that JSONL export adds .jsonl extension if missing."""
        filename = "test_stories"
        self.output_manager.export_to_jsonl(self.sample_stories, filename)
        
        output_path = Path(self.temp_dir) / "test_stories.jsonl"
        self.assertTrue(output_path.exists())
    
    def test_export_to_csv(self):
        """Test CSV export functionality and backward compatibility."""
        filename = "test_stories.csv"
        self.output_manager.export_to_csv(self.sample_stories, filename)
        
        # Check file exists
        output_path = Path(self.temp_dir) / filename
        self.assertTrue(output_path.exists())
        
        # Check content and structure
        with open(output_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        
        self.assertEqual(len(rows), 2)
        
        # Check backward compatibility columns + quality control fields
        expected_columns = [
            'id', 'prompt', 'story', 'model', 'theme', 'time_period',
            'grammar', 'engagement', 'originality', 'character', 
            'total_score', 'summary', 'generation_time', 'tokens_per_second',
            # Quality control fields
            'quality_category', 'quality_confidence', 'stop_reason', 
            'retry_count', 'quality_flags', 'quality_issues',
            'original_stop_reason', 'final_stop_reason'
        ]
        
        self.assertEqual(list(rows[0].keys()), expected_columns)
        
        # Check first row data
        row1 = rows[0]
        self.assertEqual(row1['id'], '1')
        self.assertEqual(row1['model'], 'test-model-1')
        self.assertEqual(row1['theme'], 'sci-fi')
        self.assertEqual(float(row1['grammar']), 4.5)
        self.assertEqual(float(row1['total_score']), 16.2)  # 4.5+4.0+3.5+4.2
    
    def test_export_to_csv_adds_extension(self):
        """Test that CSV export adds .csv extension if missing."""
        filename = "test_stories"
        self.output_manager.export_to_csv(self.sample_stories, filename)
        
        output_path = Path(self.temp_dir) / "test_stories.csv"
        self.assertTrue(output_path.exists())
    
    def test_export_to_csv_empty_stories(self):
        """Test CSV export with empty stories list."""
        with patch('builtins.print') as mock_print:
            self.output_manager.export_to_csv([], "empty.csv")
            mock_print.assert_called_with("⚠️  No stories to export to CSV")
    
    def test_export_to_csv_missing_scores(self):
        """Test CSV export with stories missing scores."""
        stories_no_scores = [
            {
                "id": 1,
                "prompt": "Test prompt",
                "story": (
                    "Title: A Small Test\n\n"
                    "Jon crossed the bridge before dawn and counted the lights below. "
                    "He almost turned back when the wind rose, but the letter in his pocket kept him moving. "
                    "At the far gate he learned the journey had changed him more than the message ever could."
                ),
                "model": "test-model"
            }
        ]
        
        self.output_manager.export_to_csv(stories_no_scores, "no_scores.csv")
        
        output_path = Path(self.temp_dir) / "no_scores.csv"
        with open(output_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            row = next(reader)
        
        # Should handle missing scores gracefully
        self.assertEqual(row['grammar'], '')
        self.assertEqual(row['total_score'], '')
    
    def test_generate_summary_statistics(self):
        """Test summary statistics generation."""
        stats = self.output_manager.generate_summary_statistics(self.sample_stories)
        
        # Basic counts
        self.assertEqual(stats['total_stories'], 2)
        self.assertEqual(stats['successful_generations'], 2)
        self.assertEqual(stats['successful_evaluations'], 2)
        
        # Models and metadata
        self.assertEqual(set(stats['models_used']), {'test-model-1', 'test-model-2'})
        self.assertEqual(set(stats['themes']), {'sci-fi', 'fantasy'})
        self.assertEqual(set(stats['time_periods']), {'future', 'medieval'})
        
        # Score statistics
        self.assertIn('grammar', stats['score_statistics'])
        grammar_stats = stats['score_statistics']['grammar']
        self.assertAlmostEqual(grammar_stats['mean'], 4.15, places=2)  # (4.5+3.8)/2
        self.assertEqual(grammar_stats['count'], 2)
        
        # Total score statistics
        self.assertIn('total', stats['score_statistics'])
        total_stats = stats['score_statistics']['total']
        expected_total_mean = (16.2 + 16.3) / 2  # Sum of individual scores
        self.assertAlmostEqual(total_stats['mean'], expected_total_mean, places=1)
        
        # Success rates
        self.assertEqual(stats['success_rates']['generation'], 100.0)
        self.assertEqual(stats['success_rates']['evaluation'], 100.0)
    
    def test_generate_summary_statistics_empty(self):
        """Test summary statistics with empty stories list."""
        stats = self.output_manager.generate_summary_statistics([])
        self.assertEqual(stats['total_stories'], 0)
        self.assertEqual(stats['successful_generations'], 0)
        self.assertEqual(stats['successful_evaluations'], 0)
        self.assertEqual(stats['models_used'], [])
        self.assertEqual(stats['success_rates']['generation'], 0)
        self.assertEqual(stats['success_rates']['evaluation'], 0)
    
    def test_generate_summary_statistics_partial_data(self):
        """Test summary statistics with partial data."""
        partial_stories = [
            {
                "id": 1,
                "story": (
                    "Title: Partial Credit\n\n"
                    "Nora waited beside the dry fountain until the market emptied around her. "
                    "She heard her brother's whistle from the alley and knew the plan had worked. "
                    "When the city watch arrived, she was already gone."
                ),
                "scores": {"grammar": 4.0}  # Only one score
            },
            {
                "id": 2,
                "prompt": "Test prompt"  # No story or scores
            }
        ]
        
        stats = self.output_manager.generate_summary_statistics(partial_stories)
        
        self.assertEqual(stats['total_stories'], 2)
        self.assertEqual(stats['successful_generations'], 1)
        self.assertEqual(stats['successful_evaluations'], 1)
        self.assertEqual(stats['success_rates']['generation'], 50.0)

    def test_generate_summary_statistics_excludes_generation_failed_placeholder(self):
        """Failed-generation placeholders should not count as successful outputs."""
        stories = [
            {
                "id": 1,
                "story": "[GENERATION FAILED]",
                "stats": {"error": "validation failed"},
            },
            {
                "id": 2,
                "story": (
                    "Title: A Valid Story\n\n"
                    "The train reached the coast at dusk and left Mara standing in salt wind for the first time in years. "
                    "She laughed when the gulls stole her lunch from the railing. "
                    "By the time the tide turned, she had decided to stay."
                ),
                "scores": {
                    "grammar": 4.0,
                    "engagement": 4.0,
                    "originality": 4.0,
                    "character": 4.0,
                },
            },
        ]

        stats = self.output_manager.generate_summary_statistics(stories)

        self.assertEqual(stats["total_stories"], 2)
        self.assertEqual(stats["successful_generations"], 1)
        self.assertEqual(stats["success_rates"]["generation"], 50.0)

    def test_generate_summary_statistics_excludes_invalid_generation_metadata(self):
        """Stories with failed validation metadata should not count as successful."""
        stories = [
            {
                "id": 1,
                "story": "Title: Contaminated\n\nThis should not count.",
                "scores": {
                    "grammar": 4.0,
                    "engagement": 4.0,
                    "originality": 4.0,
                    "character": 4.0,
                },
                "stats": {
                    "story_validation": {
                        "passed": False,
                        "error_code": "meta_contamination",
                    }
                },
            },
            {
                "id": 2,
                "story": (
                    "Title: A Valid Story\n\n"
                    "The train reached the coast at dusk and left Mara standing in salt wind for the first time in years. "
                    "She laughed when the gulls stole her lunch from the railing. "
                    "By the time the tide turned, she had decided to stay."
                ),
                "scores": {
                    "grammar": 4.0,
                    "engagement": 4.0,
                    "originality": 4.0,
                    "character": 4.0,
                },
                "stats": {
                    "story_validation": {
                        "passed": True,
                    }
                },
            },
        ]

        stats = self.output_manager.generate_summary_statistics(stories)

        self.assertEqual(stats["successful_generations"], 1)
        self.assertEqual(stats["successful_evaluations"], 1)
        self.assertEqual(stats["success_rates"]["generation"], 50.0)

    def test_generate_summary_statistics_revalidates_stale_positive_metadata(self):
        """Current validation should override stale passed=true metadata on dirty rows."""
        stories = [
            {
                "id": 1,
                "story": (
                    "Title: The Masque of Truth\n\n"
                    "Thinking Process:\n"
                    "1. Pick the best title.\n"
                    "2. Draft the story later."
                ),
                "scores": {
                    "grammar": 4.0,
                    "engagement": 4.0,
                    "originality": 4.0,
                    "character": 4.0,
                },
                "stats": {
                    "story_validation": {
                        "passed": True,
                        "error_code": None,
                    }
                },
            }
        ]

        stats = self.output_manager.generate_summary_statistics(stories)

        self.assertEqual(stats["successful_generations"], 0)
        self.assertEqual(stats["successful_evaluations"], 0)
        self.assertEqual(stats["success_rates"]["generation"], 0.0)
    
    def test_save_summary_statistics(self):
        """Test saving summary statistics to JSON file."""
        stats = self.output_manager.generate_summary_statistics(self.sample_stories)
        filename = "test_summary.json"
        
        self.output_manager.save_summary_statistics(stats, filename)
        
        # Check file exists and content
        output_path = Path(self.temp_dir) / filename
        self.assertTrue(output_path.exists())
        
        with open(output_path, 'r', encoding='utf-8') as f:
            loaded_stats = json.load(f)
        
        self.assertEqual(loaded_stats['total_stories'], 2)
        self.assertEqual(sorted(loaded_stats['models_used']), ['test-model-1', 'test-model-2'])
    
    def test_print_summary_report(self):
        """Test printing summary report to console."""
        stats = self.output_manager.generate_summary_statistics(self.sample_stories)
        
        with patch('builtins.print') as mock_print:
            self.output_manager.print_summary_report(stats)
            
            # Check that report sections are printed
            print_calls = [call[0][0] for call in mock_print.call_args_list]
            report_text = '\n'.join(print_calls)
            
            self.assertIn('STORY PIPELINE SUMMARY REPORT', report_text)
            self.assertIn('BASIC STATISTICS', report_text)
            self.assertIn('Total Stories: 2', report_text)
            self.assertIn('MODELS USED', report_text)
            self.assertIn('test-model-1', report_text)
            self.assertIn('EVALUATION SCORES', report_text)
    
    def test_export_all_formats(self):
        """Test exporting all formats at once."""
        base_filename = "complete_export"
        
        with patch.object(self.output_manager, 'print_summary_report') as mock_print:
            output_files = self.output_manager.export_all_formats(
                self.sample_stories, base_filename
            )
        
        # Check all expected files are created
        expected_files = ['jsonl', 'csv', 'summary']
        self.assertEqual(set(output_files.keys()), set(expected_files))
        
        # Check files exist
        for file_type, file_path in output_files.items():
            self.assertTrue(os.path.exists(file_path))
        
        # Check JSONL content
        with open(output_files['jsonl'], 'r') as f:
            jsonl_lines = f.readlines()
        self.assertEqual(len(jsonl_lines), 2)
        
        # Check CSV content
        with open(output_files['csv'], 'r') as f:
            csv_reader = csv.DictReader(f)
            csv_rows = list(csv_reader)
        self.assertEqual(len(csv_rows), 2)
        
        # Check summary content
        with open(output_files['summary'], 'r') as f:
            summary_data = json.load(f)
        self.assertEqual(summary_data['total_stories'], 2)
        
        # Verify print_summary_report was called
        mock_print.assert_called_once()


class TestOutputManagerEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions for OutputManager."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.output_manager = OutputManager(self.temp_dir)
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_malformed_scores(self):
        """Test handling of malformed score data."""
        malformed_stories = [
            {
                "id": 1,
                "scores": {
                    "grammar": "invalid",  # Non-numeric score
                    "engagement": None,    # None value
                    "originality": 4.5,
                    "character": 3.0
                }
            }
        ]
        
        # Should not crash
        stats = self.output_manager.generate_summary_statistics(malformed_stories)
        self.assertEqual(stats['total_stories'], 1)
    
    def test_unicode_content(self):
        """Test handling of Unicode content in stories."""
        unicode_stories = [
            {
                "id": 1,
                "prompt": "Write about 日本",
                "story": (
                    "Title: 日本の朝\n\n"
                    "これは日本の小さな町で始まる物語です。"
                    "海からの風が商店街を抜け、古い時計台の鐘を揺らしました。"
                    "主人公はその音を合図に家を出て、新しい一日へ歩き出しました。"
                ),
                "scores": {"grammar": 4.0, "engagement": 4.0, "originality": 4.0, "character": 4.0},
                "model": "test-model"
            }
        ]
        
        # Test JSONL export
        self.output_manager.export_to_jsonl(unicode_stories, "unicode_test.jsonl")
        
        output_path = Path(self.temp_dir) / "unicode_test.jsonl"
        with open(output_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        self.assertIn("日本", content)
        
        # Test CSV export
        self.output_manager.export_to_csv(unicode_stories, "unicode_test.csv")
        
        csv_path = Path(self.temp_dir) / "unicode_test.csv"
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            row = next(reader)
        
        self.assertIn("日本", row['prompt'])
    
    def test_large_dataset_statistics(self):
        """Test statistics generation with larger dataset."""
        # Generate 100 stories with varying scores
        large_dataset = []
        for i in range(100):
            story = {
                "id": i,
                "prompt": f"Prompt {i}",
                "story": (
                    f"Title: Story {i}\n\n"
                    f"Story {i} opens with a traveler arriving before sunrise. "
                    f"They notice the square, the bells, and the anxious crowd waiting for news. "
                    f"Before nightfall, they make a choice that changes the town."
                ),
                "model": f"model-{i % 3}",  # 3 different models
                "scores": {
                    "grammar": 3.0 + (i % 3),
                    "engagement": 2.5 + (i % 4) * 0.5,
                    "originality": 3.5 + (i % 2) * 0.5,
                    "character": 3.0 + (i % 5) * 0.4
                }
            }
            large_dataset.append(story)
        
        stats = self.output_manager.generate_summary_statistics(large_dataset)
        
        self.assertEqual(stats['total_stories'], 100)
        self.assertEqual(len(stats['models_used']), 3)
        
        # Check that statistics are reasonable
        for metric in ['grammar', 'engagement', 'originality', 'character']:
            metric_stats = stats['score_statistics'][metric]
            self.assertGreater(metric_stats['mean'], 0)
            self.assertGreaterEqual(metric_stats['std_dev'], 0)
            self.assertEqual(metric_stats['count'], 100)


if __name__ == '__main__':
    unittest.main()
