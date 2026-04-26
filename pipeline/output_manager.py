"""
Output management system for the story pipeline.

Handles JSONL and CSV export functionality with backward compatibility,
summary statistics generation, and comprehensive result reporting.
"""

import json
import csv
import os
import logging
import traceback
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
import statistics

from .quality_control import QualityCategory, QualityResult
from .story_validation import generation_succeeded

logger = logging.getLogger(__name__)


class OutputManager:
    """
    Manages all output formatting and file generation for the story pipeline.
    
    This class handles the export of pipeline results to multiple formats including
    JSONL, CSV, and summary statistics. It maintains backward compatibility with
    existing analysis tools while providing comprehensive reporting capabilities.
    
    Key Features:
    - Multi-format export (JSONL, CSV, JSON statistics)
    - Backward compatibility with existing CSV column structure
    - Comprehensive summary statistics generation
    - Error handling for malformed data during export
    - Progress tracking for large exports
    - Automatic file organization and timestamping
    - Console reporting with formatted summaries
    
    The OutputManager ensures that all pipeline results are properly formatted
    and exported in a way that's compatible with downstream analysis tools like
    plot_model_comparisons.py while providing rich metadata and statistics.
    
    Example:
        >>> output_manager = OutputManager("results")
        >>> stories = [{"id": 1, "story": "...", "scores": {...}}]
        >>> files = output_manager.export_all_formats(stories, "experiment_1")
        >>> stats = output_manager.generate_summary_statistics(stories)
    """
    
    def __init__(self, output_dir: str = "output"):
        """
        Initialize the output manager.
        
        Args:
            output_dir: Base directory for output files
        """
        self.output_dir = Path(output_dir)
        self.create_output_directory()
    
    def create_output_directory(self) -> str:
        """
        Create the output directory if it doesn't exist.
        
        Returns:
            str: Path to the created output directory
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return str(self.output_dir)
    
    def export_to_jsonl(self, stories: List[Dict[str, Any]], filepath: str) -> None:
        """
        Export stories to JSONL format with comprehensive error handling.
        
        Args:
            stories: List of story dictionaries
            filepath: Output file path
        """
        export_start_time = time.time()
        
        if not filepath.endswith('.jsonl'):
            filepath += '.jsonl'
        
        output_path = self.output_dir / filepath
        logger.info(f"💾 Exporting {len(stories)} stories to JSONL: {output_path}")
        
        try:
            exported_count = 0
            total_size = 0
            
            with open(output_path, 'w', encoding='utf-8') as f:
                for i, story in enumerate(stories):
                    try:
                        # Convert objects to dictionaries if needed
                        if hasattr(story, 'to_dict') and callable(getattr(story, 'to_dict')):
                            story_dict = story.to_dict()
                        elif hasattr(story, '__dict__'):
                            story_dict = story.__dict__.copy()
                        else:
                            story_dict = story
                        
                        json_line = json.dumps(story_dict, ensure_ascii=False)
                        f.write(json_line + '\n')
                        exported_count += 1
                        total_size += len(json_line)
                        
                        # Log progress for large exports
                        if len(stories) > 100 and (i + 1) % 50 == 0:
                            logger.debug(f"JSONL export progress: {i + 1}/{len(stories)}")
                            
                    except (TypeError, ValueError) as e:
                        # Get story ID safely
                        story_id = getattr(story, 'id', None) if hasattr(story, 'id') else (story.get('id', i) if isinstance(story, dict) else i)
                        logger.error(f"💥 Failed to serialize story {story_id}: {e}")
                        # Write error placeholder
                        error_story = {
                            'id': story_id,
                            'error': f'Serialization failed: {e}',
                            'original_type': type(story).__name__
                        }
                        f.write(json.dumps(error_story, ensure_ascii=False) + '\n')
                        exported_count += 1
            
            export_duration = time.time() - export_start_time
            size_mb = total_size / (1024 * 1024)
            
            logger.info(f"✅ JSONL export completed: {exported_count}/{len(stories)} stories "
                       f"({size_mb:.2f} MB) in {export_duration:.2f}s")
            print(f"✅ Exported {exported_count} stories to {output_path}")
            
        except Exception as e:
            export_duration = time.time() - export_start_time
            logger.error(f"💥 JSONL export failed after {export_duration:.2f}s: {e}")
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"Full traceback:\n{traceback.format_exc()}")
            raise
    
    def export_to_csv(self, stories: List[Dict[str, Any]], filepath: str) -> None:
        """
        Export stories to CSV format with backward compatibility and comprehensive error handling.
        
        Maintains compatibility with existing column structure:
        id, prompt, story, model, theme, time_period, grammar, engagement, 
        originality, character, total_score, summary, generation_time, tokens_per_second
        
        Args:
            stories: List of story dictionaries with evaluation scores
            filepath: Output file path
        """
        export_start_time = time.time()
        
        if not filepath.endswith('.csv'):
            filepath += '.csv'
        
        output_path = self.output_dir / filepath
        
        if not stories:
            logger.warning("⚠️  No stories to export to CSV")
            print("⚠️  No stories to export to CSV")
            return
        
        logger.info(f"📊 Exporting {len(stories)} stories to CSV: {output_path}")
        
        # Define CSV columns for backward compatibility and quality control
        fieldnames = [
            'id', 'prompt', 'story', 'model', 'theme', 'time_period',
            'grammar', 'engagement', 'originality', 'character', 
            'total_score', 'summary', 'generation_time', 'tokens_per_second',
            # Quality control fields
            'quality_category', 'quality_confidence', 'stop_reason', 
            'retry_count', 'quality_flags', 'quality_issues',
            'original_stop_reason', 'final_stop_reason'
        ]
        
        try:
            exported_count = 0
            error_count = 0
            
            with open(output_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                
                for i, story in enumerate(stories):
                    try:
                        # Convert to dict if needed for uniform access
                        if hasattr(story, 'to_dict') and callable(getattr(story, 'to_dict')):
                            story_dict = story.to_dict()
                        elif hasattr(story, '__dict__'):
                            story_dict = story.__dict__.copy()
                        else:
                            story_dict = story
                        
                        # Extract scores if available
                        scores = story_dict.get('scores', {})
                        stats = story_dict.get('stats', {})
                        
                        # Calculate total score
                        score_values = []
                        for metric in ['grammar', 'engagement', 'originality', 'character']:
                            if metric in scores and scores[metric] is not None:
                                try:
                                    score_value = float(scores[metric])
                                    score_values.append(score_value)
                                except (ValueError, TypeError):
                                    # Skip non-numeric scores - safely get story ID
                                    story_id = story_dict.get('id', i)
                                    logger.debug(f"Skipping non-numeric score for {metric} in story {story_id}: {scores[metric]}")
                                    continue
                        
                        total_score = sum(score_values) if score_values else None
                        
                        # Extract quality control metadata
                        quality_result = story_dict.get('quality_result')
                        quality_category = None
                        quality_confidence = None
                        quality_issues = None
                        
                        if quality_result:
                            if isinstance(quality_result, dict):
                                quality_category = quality_result.get('category')
                                quality_confidence = quality_result.get('confidence_score')
                                quality_issues = '; '.join(quality_result.get('issues', []))
                            else:
                                quality_category = quality_result.category.value if hasattr(quality_result, 'category') else None
                                quality_confidence = quality_result.confidence_score if hasattr(quality_result, 'confidence_score') else None
                                quality_issues = '; '.join(quality_result.issues) if hasattr(quality_result, 'issues') else None
                        
                        # Get stop reason from quality result or stats
                        stop_reason = None
                        if quality_result:
                            if isinstance(quality_result, dict):
                                stop_reason = quality_result.get('stop_reason')
                            else:
                                stop_reason = quality_result.stop_reason if hasattr(quality_result, 'stop_reason') else None
                        
                        if not stop_reason:
                            stop_reason = stats.get('stop_reason') or story_dict.get('final_stop_reason')
                        
                        # Format quality flags
                        quality_flags = story_dict.get('quality_flags', [])
                        quality_flags_str = '; '.join(quality_flags) if quality_flags else None
                        
                        # Prepare row data with safe string conversion
                        row = {
                            'id': story_dict.get('id'),
                            'prompt': str(story_dict.get('prompt', ''))[:1000],  # Truncate very long prompts
                            'story': str(story_dict.get('story', ''))[:5000],    # Truncate very long stories
                            'model': str(story_dict.get('model', '')),
                            'theme': str(story_dict.get('theme', '')),
                            'time_period': str(story_dict.get('time_period', '')),
                            'grammar': scores.get('grammar'),
                            'engagement': scores.get('engagement'),
                            'originality': scores.get('originality'),
                            'character': scores.get('character'),
                            'total_score': total_score,
                            'summary': str(scores.get('summary', ''))[:500],  # Truncate long summaries
                            'generation_time': stats.get('generation_time'),
                            'tokens_per_second': stats.get('tokens_per_second'),
                            # Quality control fields
                            'quality_category': quality_category,
                            'quality_confidence': quality_confidence,
                            'stop_reason': stop_reason,
                            'retry_count': story_dict.get('retry_count', 0),
                            'quality_flags': quality_flags_str,
                            'quality_issues': quality_issues,
                            'original_stop_reason': story_dict.get('original_stop_reason'),
                            'final_stop_reason': story_dict.get('final_stop_reason')
                        }
                        
                        writer.writerow(row)
                        exported_count += 1
                        
                        # Log progress for large exports
                        if len(stories) > 100 and (i + 1) % 50 == 0:
                            logger.debug(f"CSV export progress: {i + 1}/{len(stories)}")
                        
                    except Exception as e:
                        error_count += 1
                        # Get story ID safely
                        story_id = getattr(story, 'id', None) if hasattr(story, 'id') else (story.get('id', i) if isinstance(story, dict) else i)
                        story_model = getattr(story, 'model', '') if hasattr(story, 'model') else (story.get('model', '') if isinstance(story, dict) else '')
                        
                        logger.error(f"💥 Failed to export story {story_id} to CSV: {e}")
                        
                        # Write error row
                        error_row = {field: '' for field in fieldnames}
                        error_row.update({
                            'id': story_id,
                            'prompt': f'[EXPORT ERROR: {e}]',
                            'story': '[EXPORT FAILED]',
                            'model': story_model,
                            'total_score': 0
                        })
                        writer.writerow(error_row)
                        exported_count += 1
            
            export_duration = time.time() - export_start_time
            file_size = output_path.stat().st_size / 1024  # KB
            
            logger.info(f"✅ CSV export completed: {exported_count}/{len(stories)} stories "
                       f"({file_size:.1f} KB) in {export_duration:.2f}s")
            
            if error_count > 0:
                logger.warning(f"⚠️  {error_count} stories had export errors")
            
            print(f"✅ Exported {exported_count} stories to {output_path}")
            
        except Exception as e:
            export_duration = time.time() - export_start_time
            logger.error(f"💥 CSV export failed after {export_duration:.2f}s: {e}")
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"Full traceback:\n{traceback.format_exc()}")
            raise
    
    def generate_summary_statistics(
        self,
        stories: List[Dict[str, Any]],
        extra_stats: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Generate comprehensive summary statistics for the stories.
        
        Args:
            stories: List of story dictionaries with evaluation scores
            
        Returns:
            Dict containing summary statistics
        """
        if not stories:
            stats = {
                "total_stories": 0,
                "successful_generations": 0,
                "successful_evaluations": 0,
                "models_used": [],
                "themes": [],
                "time_periods": [],
                "score_statistics": {},
                "generation_statistics": {},
                "quality_control_statistics": {
                    "total_with_quality_data": 0,
                    "category_distribution": {},
                    "stop_reason_distribution": {},
                    "confidence_statistics": {},
                    "retry_statistics": {},
                    "quality_flags_distribution": {}
                },
                "success_rates": {
                    "generation": 0,
                    "evaluation": 0
                },
                "timestamp": datetime.now().isoformat()
            }
            if extra_stats:
                stats.update(extra_stats)
            return stats
        
        # Initialize statistics
        stats = {
            "total_stories": len(stories),
            "successful_generations": 0,
            "successful_evaluations": 0,
            "models_used": set(),
            "themes": set(),
            "time_periods": set(),
            "score_statistics": {},
            "generation_statistics": {},
            "quality_control_statistics": {
                "total_with_quality_data": 0,
                "category_distribution": {},
                "stop_reason_distribution": {},
                "confidence_statistics": {},
                "retry_statistics": {},
                "quality_flags_distribution": {}
            },
            "timestamp": datetime.now().isoformat()
        }
        
        # Collect data for analysis
        all_scores = {'grammar': [], 'engagement': [], 'originality': [], 'character': []}
        generation_times = []
        tokens_per_second = []
        total_scores = []
        
        # Quality control data collection
        quality_categories = []
        confidence_scores = []
        stop_reasons = []
        retry_counts = []
        all_quality_flags = []
        
        for story in stories:
            story_stats = story.get('stats', {})
            # Count successful operations
            if generation_succeeded(story):
                stats["successful_generations"] += 1
            
            evaluation_error = story_stats.get('evaluation_error')
            if generation_succeeded(story) and story.get('scores') and not evaluation_error:
                stats["successful_evaluations"] += 1
                
                # Collect scores
                scores = story['scores']
                for metric in all_scores.keys():
                    if metric in scores and scores[metric] is not None:
                        # Only add numeric scores
                        try:
                            score_value = float(scores[metric])
                            all_scores[metric].append(score_value)
                        except (ValueError, TypeError):
                            # Skip non-numeric scores
                            continue
                
                # Calculate total score for this story
                score_values = []
                for metric in all_scores.keys():
                    if metric in scores and scores[metric] is not None:
                        try:
                            score_value = float(scores[metric])
                            score_values.append(score_value)
                        except (ValueError, TypeError):
                            continue
                
                if score_values:
                    total_scores.append(sum(score_values))
            
            # Collect metadata
            if story.get('model'):
                stats["models_used"].add(story['model'])
            if story.get('theme'):
                stats["themes"].add(story['theme'])
            if story.get('time_period'):
                stats["time_periods"].add(story['time_period'])
            
            # Collect generation statistics
            if story_stats.get('generation_time'):
                generation_times.append(story_stats['generation_time'])
            if story_stats.get('tokens_per_second'):
                tokens_per_second.append(story_stats['tokens_per_second'])
            
            # Collect quality control statistics
            quality_result = story.get('quality_result')
            if quality_result:
                stats["quality_control_statistics"]["total_with_quality_data"] += 1
                
                # Extract quality category
                if isinstance(quality_result, dict):
                    category = quality_result.get('category')
                    confidence = quality_result.get('confidence_score')
                    stop_reason = quality_result.get('stop_reason')
                else:
                    category = quality_result.category.value if hasattr(quality_result, 'category') else None
                    confidence = quality_result.confidence_score if hasattr(quality_result, 'confidence_score') else None
                    stop_reason = quality_result.stop_reason if hasattr(quality_result, 'stop_reason') else None
                
                if category:
                    quality_categories.append(category)
                if confidence is not None:
                    confidence_scores.append(confidence)
                if stop_reason:
                    stop_reasons.append(stop_reason)
            
            # Collect retry statistics
            retry_count = story.get('retry_count', 0)
            retry_counts.append(retry_count)
            
            # Collect quality flags
            quality_flags = story.get('quality_flags', [])
            all_quality_flags.extend(quality_flags)
        
        # Calculate score statistics
        for metric, values in all_scores.items():
            if values:
                stats["score_statistics"][metric] = {
                    "mean": statistics.mean(values),
                    "median": statistics.median(values),
                    "min": min(values),
                    "max": max(values),
                    "std_dev": statistics.stdev(values) if len(values) > 1 else 0,
                    "count": len(values)
                }
        
        # Add total score statistics
        if total_scores:
            stats["score_statistics"]["total"] = {
                "mean": statistics.mean(total_scores),
                "median": statistics.median(total_scores),
                "min": min(total_scores),
                "max": max(total_scores),
                "std_dev": statistics.stdev(total_scores) if len(total_scores) > 1 else 0,
                "count": len(total_scores)
            }
        
        # Calculate generation statistics
        if generation_times:
            stats["generation_statistics"]["time"] = {
                "mean": statistics.mean(generation_times),
                "median": statistics.median(generation_times),
                "min": min(generation_times),
                "max": max(generation_times),
                "total": sum(generation_times)
            }
        
        if tokens_per_second:
            stats["generation_statistics"]["tokens_per_second"] = {
                "mean": statistics.mean(tokens_per_second),
                "median": statistics.median(tokens_per_second),
                "min": min(tokens_per_second),
                "max": max(tokens_per_second)
            }
        
        # Convert sets to lists for JSON serialization
        stats["models_used"] = list(stats["models_used"])
        stats["themes"] = list(stats["themes"])
        stats["time_periods"] = list(stats["time_periods"])
        
        # Calculate success rates
        stats["success_rates"] = {
            "generation": stats["successful_generations"] / stats["total_stories"] * 100,
            "evaluation": stats["successful_evaluations"] / stats["total_stories"] * 100
        }
        
        # Calculate quality control statistics
        qc_stats = stats["quality_control_statistics"]
        
        # Category distribution
        if quality_categories:
            category_counts = {}
            for category in quality_categories:
                category_counts[category] = category_counts.get(category, 0) + 1
            
            total_with_quality = len(quality_categories)
            qc_stats["category_distribution"] = {
                category: {
                    "count": count,
                    "percentage": count / total_with_quality * 100
                }
                for category, count in category_counts.items()
            }
        
        # Stop reason distribution
        if stop_reasons:
            stop_reason_counts = {}
            for stop_reason in stop_reasons:
                stop_reason_counts[stop_reason] = stop_reason_counts.get(stop_reason, 0) + 1
            
            qc_stats["stop_reason_distribution"] = stop_reason_counts
        
        # Confidence statistics
        if confidence_scores:
            qc_stats["confidence_statistics"] = {
                "mean": statistics.mean(confidence_scores),
                "median": statistics.median(confidence_scores),
                "min": min(confidence_scores),
                "max": max(confidence_scores),
                "std_dev": statistics.stdev(confidence_scores) if len(confidence_scores) > 1 else 0,
                "count": len(confidence_scores)
            }
        
        # Retry statistics
        if retry_counts:
            total_retries = sum(retry_counts)
            stories_with_retries = sum(1 for count in retry_counts if count > 0)
            
            qc_stats["retry_statistics"] = {
                "total_retries": total_retries,
                "stories_with_retries": stories_with_retries,
                "retry_rate": stories_with_retries / len(retry_counts) * 100 if retry_counts else 0,
                "average_retries_per_story": total_retries / len(retry_counts) if retry_counts else 0,
                "max_retries_for_single_story": max(retry_counts) if retry_counts else 0
            }
        
        # Quality flags distribution
        if all_quality_flags:
            flag_counts = {}
            for flag in all_quality_flags:
                flag_counts[flag] = flag_counts.get(flag, 0) + 1
            
            qc_stats["quality_flags_distribution"] = flag_counts
        
        if extra_stats:
            stats.update(extra_stats)

        return stats
    
    def save_stories_jsonl(self, stories: List[Dict[str, Any]], model_name: str) -> str:
        """
        Convenience method to save stories to JSONL format with automatic filename.
        
        Args:
            stories: List of story dictionaries
            model_name: Model name to include in filename
            
        Returns:
            str: Path to the saved file
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{model_name}_stories_{timestamp}.jsonl"
        self.export_to_jsonl(stories, filename)
        return str(self.output_dir / filename)
    
    def save_stories_csv(self, stories: List[Dict[str, Any]], model_name: str) -> str:
        """
        Convenience method to save stories to CSV format with automatic filename.
        
        Args:
            stories: List of story dictionaries
            model_name: Model name to include in filename
            
        Returns:
            str: Path to the saved file
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{model_name}_stories_{timestamp}.csv"
        self.export_to_csv(stories, filename)
        return str(self.output_dir / filename)
    
    def save_summary_statistics(self, stats: Dict[str, Any], filename: str = "summary_statistics.json") -> None:
        """
        Save summary statistics to a JSON file.
        
        Args:
            stats: Statistics dictionary from generate_summary_statistics
            filename: Output filename
        """
        output_path = self.output_dir / filename
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Saved summary statistics to {output_path}")
    
    def print_summary_report(self, stats: Dict[str, Any]) -> None:
        """
        Print a comprehensive summary report to console.
        
        Args:
            stats: Statistics dictionary from generate_summary_statistics
        """
        print("\n" + "="*80)
        print("STORY PIPELINE SUMMARY REPORT")
        print("="*80)
        
        # Basic statistics
        print(f"\n📊 BASIC STATISTICS")
        print(f"Total Stories: {stats['total_stories']}")
        print(f"Successful Generations: {stats['successful_generations']} ({stats['success_rates']['generation']:.1f}%)")
        print(f"Successful Evaluations: {stats['successful_evaluations']} ({stats['success_rates']['evaluation']:.1f}%)")
        
        # Models and metadata
        if stats['models_used']:
            print(f"\n🤖 MODELS USED")
            for model in stats['models_used']:
                print(f"  • {model}")
        
        if stats['themes']:
            print(f"\n🎭 THEMES ({len(stats['themes'])})")
            for theme in sorted(stats['themes'])[:10]:  # Show first 10
                print(f"  • {theme}")
            if len(stats['themes']) > 10:
                print(f"  ... and {len(stats['themes']) - 10} more")
        
        # Score statistics
        if stats['score_statistics']:
            print(f"\n📈 EVALUATION SCORES")
            for metric, metric_stats in stats['score_statistics'].items():
                if metric_stats:
                    print(f"  {metric.title()}:")
                    print(f"    Mean: {metric_stats['mean']:.2f} ± {metric_stats['std_dev']:.2f}")
                    print(f"    Range: {metric_stats['min']:.1f} - {metric_stats['max']:.1f}")
                    print(f"    Count: {metric_stats['count']}")
        
        # Generation statistics
        if stats['generation_statistics']:
            print(f"\n⚡ GENERATION PERFORMANCE")
            if 'time' in stats['generation_statistics']:
                time_stats = stats['generation_statistics']['time']
                print(f"  Total Time: {time_stats['total']:.1f}s")
                print(f"  Average Time per Story: {time_stats['mean']:.1f}s")
            
            if 'tokens_per_second' in stats['generation_statistics']:
                tps_stats = stats['generation_statistics']['tokens_per_second']
                print(f"  Average Tokens/Second: {tps_stats['mean']:.1f}")
        
        # Quality control statistics
        qc_stats = stats.get('quality_control_statistics', {})
        if qc_stats.get('total_with_quality_data', 0) > 0:
            print(f"\n🎯 QUALITY CONTROL METRICS")
            print(f"  Stories with Quality Data: {qc_stats['total_with_quality_data']}")
            
            # Category distribution
            if qc_stats.get('category_distribution'):
                print(f"  Quality Categories:")
                for category, data in qc_stats['category_distribution'].items():
                    print(f"    {category.title()}: {data['count']} ({data['percentage']:.1f}%)")
            
            # Confidence statistics
            if qc_stats.get('confidence_statistics'):
                conf_stats = qc_stats['confidence_statistics']
                print(f"  Confidence Score: {conf_stats['mean']:.2f} ± {conf_stats['std_dev']:.2f}")
                print(f"    Range: {conf_stats['min']:.2f} - {conf_stats['max']:.2f}")
            
            # Retry statistics
            if qc_stats.get('retry_statistics'):
                retry_stats = qc_stats['retry_statistics']
                print(f"  Retry Rate: {retry_stats['retry_rate']:.1f}% ({retry_stats['stories_with_retries']} stories)")
                print(f"  Total Retries: {retry_stats['total_retries']}")
            
            # Top stop reasons
            if qc_stats.get('stop_reason_distribution'):
                stop_reasons = qc_stats['stop_reason_distribution']
                top_reasons = sorted(stop_reasons.items(), key=lambda x: x[1], reverse=True)[:3]
                print(f"  Top Stop Reasons:")
                for reason, count in top_reasons:
                    print(f"    {reason}: {count}")
        
        print(f"\n🕒 Report Generated: {stats['timestamp']}")
        print("="*80)
    
    def filter_by_quality_category(self, stories: List[Dict[str, Any]], 
                                  categories: List[QualityCategory]) -> List[Dict[str, Any]]:
        """
        Filter stories by quality categories.
        
        Args:
            stories: List of story dictionaries
            categories: List of quality categories to include
            
        Returns:
            Filtered list of stories
        """
        if not categories:
            return stories
        
        category_values = [cat.value for cat in categories]
        filtered_stories = []
        
        for story in stories:
            quality_result = story.get('quality_result')
            if quality_result:
                # Handle both dict and QualityResult object
                if isinstance(quality_result, dict):
                    story_category = quality_result.get('category')
                else:
                    story_category = quality_result.category.value if hasattr(quality_result, 'category') else None
                
                if story_category in category_values:
                    filtered_stories.append(story)
            elif QualityCategory.UNKNOWN.value in category_values:
                # Include stories without quality data if UNKNOWN is requested
                filtered_stories.append(story)
        
        logger.info(f"🔍 Filtered {len(stories)} stories to {len(filtered_stories)} "
                   f"matching categories: {[cat.value for cat in categories]}")
        
        return filtered_stories
    
    def filter_by_stop_reason(self, stories: List[Dict[str, Any]], 
                             stop_reasons: List[str]) -> List[Dict[str, Any]]:
        """
        Filter stories by stop reasons.
        
        Args:
            stories: List of story dictionaries
            stop_reasons: List of stop reasons to include
            
        Returns:
            Filtered list of stories
        """
        if not stop_reasons:
            return stories
        
        filtered_stories = []
        
        for story in stories:
            # Check quality_result first
            quality_result = story.get('quality_result')
            story_stop_reason = None
            
            if quality_result:
                if isinstance(quality_result, dict):
                    story_stop_reason = quality_result.get('stop_reason')
                else:
                    story_stop_reason = quality_result.stop_reason if hasattr(quality_result, 'stop_reason') else None
            
            # Fallback to stats if no quality_result
            if not story_stop_reason:
                stats = story.get('stats', {})
                story_stop_reason = stats.get('stop_reason')
            
            # Fallback to final_stop_reason
            if not story_stop_reason:
                story_stop_reason = story.get('final_stop_reason')
            
            if story_stop_reason in stop_reasons:
                filtered_stories.append(story)
        
        logger.info(f"🔍 Filtered {len(stories)} stories to {len(filtered_stories)} "
                   f"matching stop reasons: {stop_reasons}")
        
        return filtered_stories
    
    def filter_by_quality_flags(self, stories: List[Dict[str, Any]], 
                               flags: List[str], 
                               match_any: bool = True) -> List[Dict[str, Any]]:
        """
        Filter stories by quality flags.
        
        Args:
            stories: List of story dictionaries
            flags: List of quality flags to match
            match_any: If True, match any flag; if False, match all flags
            
        Returns:
            Filtered list of stories
        """
        if not flags:
            return stories
        
        filtered_stories = []
        
        for story in stories:
            story_flags = story.get('quality_flags', [])
            
            if match_any:
                # Include if story has any of the specified flags
                if any(flag in story_flags for flag in flags):
                    filtered_stories.append(story)
            else:
                # Include if story has all of the specified flags
                if all(flag in story_flags for flag in flags):
                    filtered_stories.append(story)
        
        match_type = "any" if match_any else "all"
        logger.info(f"🔍 Filtered {len(stories)} stories to {len(filtered_stories)} "
                   f"matching {match_type} flags: {flags}")
        
        return filtered_stories
    
    def filter_by_confidence_threshold(self, stories: List[Dict[str, Any]], 
                                     min_confidence: float = 0.0,
                                     max_confidence: float = 1.0) -> List[Dict[str, Any]]:
        """
        Filter stories by quality confidence score.
        
        Args:
            stories: List of story dictionaries
            min_confidence: Minimum confidence score (inclusive)
            max_confidence: Maximum confidence score (inclusive)
            
        Returns:
            Filtered list of stories
        """
        filtered_stories = []
        
        for story in stories:
            quality_result = story.get('quality_result')
            confidence = None
            
            if quality_result:
                if isinstance(quality_result, dict):
                    confidence = quality_result.get('confidence_score')
                else:
                    confidence = quality_result.confidence_score if hasattr(quality_result, 'confidence_score') else None
            
            if confidence is not None:
                if min_confidence <= confidence <= max_confidence:
                    filtered_stories.append(story)
            elif min_confidence <= 0.0 and max_confidence >= 1.0:
                # Only include stories without confidence if the range includes the full spectrum
                filtered_stories.append(story)
        
        logger.info(f"🔍 Filtered {len(stories)} stories to {len(filtered_stories)} "
                   f"with confidence between {min_confidence:.2f} and {max_confidence:.2f}")
        
        return filtered_stories
    
    def apply_quality_filters(self, stories: List[Dict[str, Any]], 
                             quality_filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Apply multiple quality filters to stories.
        
        Args:
            stories: List of story dictionaries
            quality_filters: Dictionary with filter criteria:
                - categories: List of QualityCategory values to include
                - stop_reasons: List of stop reasons to include
                - flags: List of quality flags to match
                - match_any_flag: Whether to match any flag (default True)
                - min_confidence: Minimum confidence threshold
                - max_confidence: Maximum confidence threshold
                
        Returns:
            Filtered list of stories
        """
        filtered_stories = stories
        
        # Apply category filter
        if 'categories' in quality_filters and quality_filters['categories']:
            categories = []
            for cat in quality_filters['categories']:
                if isinstance(cat, str):
                    categories.append(QualityCategory(cat))
                elif isinstance(cat, QualityCategory):
                    categories.append(cat)
            filtered_stories = self.filter_by_quality_category(filtered_stories, categories)
        
        # Apply stop reason filter
        if 'stop_reasons' in quality_filters and quality_filters['stop_reasons']:
            filtered_stories = self.filter_by_stop_reason(filtered_stories, quality_filters['stop_reasons'])
        
        # Apply quality flags filter
        if 'flags' in quality_filters and quality_filters['flags']:
            match_any = quality_filters.get('match_any_flag', True)
            filtered_stories = self.filter_by_quality_flags(filtered_stories, quality_filters['flags'], match_any)
        
        # Apply confidence threshold filter
        min_conf = quality_filters.get('min_confidence', 0.0)
        max_conf = quality_filters.get('max_confidence', 1.0)
        if min_conf > 0.0 or max_conf < 1.0:
            filtered_stories = self.filter_by_confidence_threshold(filtered_stories, min_conf, max_conf)
        
        return filtered_stories
    
    def export_quality_filtered_formats(self, stories: List[Dict[str, Any]], 
                                       base_filename: str,
                                       quality_filters: Dict[str, Any]) -> Dict[str, str]:
        """
        Export stories with quality filters applied and add filter info to filenames.
        
        Args:
            stories: List of story dictionaries
            base_filename: Base filename (without extension)
            quality_filters: Quality filters to apply
            
        Returns:
            Dict mapping format names to output file paths
        """
        # Apply filters
        filtered_stories = self.apply_quality_filters(stories, quality_filters)
        
        # Create descriptive filename suffix based on filters
        filter_parts = []
        
        if quality_filters.get('categories'):
            categories = [cat.value if hasattr(cat, 'value') else str(cat) 
                         for cat in quality_filters['categories']]
            filter_parts.append(f"cat-{'-'.join(categories)}")
        
        if quality_filters.get('stop_reasons'):
            reasons = quality_filters['stop_reasons'][:3]  # Limit to first 3 for filename
            filter_parts.append(f"stop-{'-'.join(reasons)}")
        
        if quality_filters.get('min_confidence', 0) > 0:
            filter_parts.append(f"minconf-{quality_filters['min_confidence']:.2f}")
        
        if quality_filters.get('max_confidence', 1) < 1:
            filter_parts.append(f"maxconf-{quality_filters['max_confidence']:.2f}")
        
        if quality_filters.get('flags'):
            flags = quality_filters['flags'][:2]  # Limit to first 2 for filename
            filter_parts.append(f"flags-{'-'.join(flags)}")
        
        # Create filtered filename
        if filter_parts:
            filtered_filename = f"{base_filename}_filtered_{'_'.join(filter_parts)}"
        else:
            filtered_filename = f"{base_filename}_filtered"
        
        # Export with filtered data
        return self.export_all_formats(filtered_stories, filtered_filename)
    
    def export_quality_summary_report(self, stories: List[Dict[str, Any]], 
                                    filename: str = "quality_summary_report.json") -> str:
        """
        Export a detailed quality control summary report.
        
        Args:
            stories: List of story dictionaries
            filename: Output filename
            
        Returns:
            Path to the exported report
        """
        output_path = self.output_dir / filename
        
        # Generate comprehensive quality statistics
        quality_report = {
            "report_metadata": {
                "total_stories": len(stories),
                "timestamp": datetime.now().isoformat(),
                "report_type": "quality_control_summary"
            },
            "category_analysis": {},
            "stop_reason_analysis": {},
            "confidence_analysis": {},
            "retry_analysis": {},
            "quality_flags_analysis": {},
            "model_quality_breakdown": {},
            "recommendations": []
        }
        
        # Collect quality data
        stories_with_quality = []
        for story in stories:
            if story.get('quality_result'):
                stories_with_quality.append(story)
        
        if not stories_with_quality:
            quality_report["error"] = "No stories with quality control data found"
        else:
            # Category analysis
            categories = {}
            confidences = []
            stop_reasons = {}
            retries = []
            flags = {}
            model_quality = {}
            
            for story in stories_with_quality:
                quality_result = story.get('quality_result')
                model = story.get('model', 'unknown')
                
                # Extract quality data
                if isinstance(quality_result, dict):
                    category = quality_result.get('category')
                    confidence = quality_result.get('confidence_score')
                    stop_reason = quality_result.get('stop_reason')
                else:
                    category = quality_result.category.value if hasattr(quality_result, 'category') else None
                    confidence = quality_result.confidence_score if hasattr(quality_result, 'confidence_score') else None
                    stop_reason = quality_result.stop_reason if hasattr(quality_result, 'stop_reason') else None
                
                # Collect data
                if category:
                    categories[category] = categories.get(category, 0) + 1
                    
                    # Model-specific quality tracking
                    if model not in model_quality:
                        model_quality[model] = {}
                    model_quality[model][category] = model_quality[model].get(category, 0) + 1
                
                if confidence is not None:
                    confidences.append(confidence)
                
                if stop_reason:
                    stop_reasons[stop_reason] = stop_reasons.get(stop_reason, 0) + 1
                
                retry_count = story.get('retry_count', 0)
                retries.append(retry_count)
                
                story_flags = story.get('quality_flags', [])
                for flag in story_flags:
                    flags[flag] = flags.get(flag, 0) + 1
            
            # Generate analysis
            total_quality_stories = len(stories_with_quality)
            
            # Category analysis
            quality_report["category_analysis"] = {
                "distribution": {
                    category: {
                        "count": count,
                        "percentage": count / total_quality_stories * 100
                    }
                    for category, count in categories.items()
                },
                "quality_rate": categories.get('complete', 0) / total_quality_stories * 100
            }
            
            # Stop reason analysis
            quality_report["stop_reason_analysis"] = {
                "distribution": stop_reasons,
                "most_common": max(stop_reasons.items(), key=lambda x: x[1]) if stop_reasons else None,
                "problematic_reasons": {
                    reason: count for reason, count in stop_reasons.items()
                    if reason in ['length', 'max_tokens', 'error', 'timeout', 'interrupted']
                }
            }
            
            # Confidence analysis
            if confidences:
                quality_report["confidence_analysis"] = {
                    "mean": statistics.mean(confidences),
                    "median": statistics.median(confidences),
                    "min": min(confidences),
                    "max": max(confidences),
                    "std_dev": statistics.stdev(confidences) if len(confidences) > 1 else 0,
                    "low_confidence_count": sum(1 for c in confidences if c < 0.5),
                    "high_confidence_count": sum(1 for c in confidences if c > 0.8)
                }
            
            # Retry analysis
            if retries:
                total_retries = sum(retries)
                stories_with_retries = sum(1 for r in retries if r > 0)
                
                quality_report["retry_analysis"] = {
                    "total_retries": total_retries,
                    "stories_with_retries": stories_with_retries,
                    "retry_rate": stories_with_retries / len(retries) * 100,
                    "average_retries": total_retries / len(retries),
                    "max_retries": max(retries),
                    "retry_effectiveness": "Unknown"  # Would need success data
                }
            
            # Quality flags analysis
            quality_report["quality_flags_analysis"] = {
                "distribution": flags,
                "most_common_flag": max(flags.items(), key=lambda x: x[1]) if flags else None,
                "total_flagged_stories": len([s for s in stories_with_quality if s.get('quality_flags')])
            }
            
            # Model quality breakdown
            for model, model_cats in model_quality.items():
                total_model_stories = sum(model_cats.values())
                quality_report["model_quality_breakdown"][model] = {
                    "total_stories": total_model_stories,
                    "category_distribution": {
                        cat: {
                            "count": count,
                            "percentage": count / total_model_stories * 100
                        }
                        for cat, count in model_cats.items()
                    },
                    "quality_rate": model_cats.get('complete', 0) / total_model_stories * 100
                }
            
            # Generate recommendations
            recommendations = []
            
            # Check overall quality rate
            overall_quality_rate = quality_report["category_analysis"]["quality_rate"]
            if overall_quality_rate < 70:
                recommendations.append(f"Overall quality rate is low ({overall_quality_rate:.1f}%). Consider reviewing evaluation prompts and model parameters.")
            
            # Check for problematic stop reasons
            problematic = quality_report["stop_reason_analysis"]["problematic_reasons"]
            if problematic:
                most_problematic = max(problematic.items(), key=lambda x: x[1])
                recommendations.append(f"High occurrence of '{most_problematic[0]}' stop reason ({most_problematic[1]} times). Consider increasing max_tokens or reviewing model stability.")
            
            # Check retry rate
            if quality_report.get("retry_analysis", {}).get("retry_rate", 0) > 20:
                recommendations.append("High retry rate detected. Review quality thresholds and retry policies.")
            
            # Check confidence scores
            if quality_report.get("confidence_analysis", {}).get("mean", 1.0) < 0.6:
                recommendations.append("Low average confidence scores. Consider reviewing evaluation criteria and model performance.")
            
            quality_report["recommendations"] = recommendations
        
        # Save report
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(quality_report, f, indent=2, ensure_ascii=False)
        
        logger.info(f"📊 Quality summary report exported to {output_path}")
        print(f"✅ Quality summary report saved to {output_path}")
        
        return str(output_path)

    def export_all_formats(
        self,
        stories: List[Dict[str, Any]],
        base_filename: str,
        quality_filters: Optional[Dict[str, Any]] = None,
        extra_stats: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """
        Export stories in all supported formats and generate summary statistics.
        
        Args:
            stories: List of story dictionaries
            base_filename: Base filename (without extension)
            quality_filters: Optional quality filters to apply before export
            
        Returns:
            Dict mapping format names to output file paths
        """
        # Apply quality filters if provided
        if quality_filters:
            stories = self.apply_quality_filters(stories, quality_filters)
            logger.info(f"📊 Applied quality filters, exporting {len(stories)} stories")
        
        output_files = {}
        
        # Export JSONL
        jsonl_path = f"{base_filename}.jsonl"
        self.export_to_jsonl(stories, jsonl_path)
        output_files['jsonl'] = str(self.output_dir / jsonl_path)
        
        # Export CSV
        csv_path = f"{base_filename}.csv"
        self.export_to_csv(stories, csv_path)
        output_files['csv'] = str(self.output_dir / csv_path)
        
        # Generate and save statistics
        stats = self.generate_summary_statistics(stories, extra_stats=extra_stats)
        stats_path = f"{base_filename}_summary.json"
        self.save_summary_statistics(stats, stats_path)
        output_files['summary'] = str(self.output_dir / stats_path)
        
        # Print summary report
        self.print_summary_report(stats)
        
        return output_files
