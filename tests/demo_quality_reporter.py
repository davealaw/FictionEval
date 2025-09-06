#!/usr/bin/env python3
"""
Demo script for QualityReporter functionality.

This script demonstrates the key features of the QualityReporter class
including quality summary generation, model analysis, trend analysis,
and issue detection.
"""

import json
from pipeline.quality_control import (
    QualityMetrics, QualityReporter, QualityControlConfig,
    QualityResult, QualityCategory
)


def create_sample_metrics():
    """Create sample quality metrics for demonstration."""
    metrics = QualityMetrics()
    
    # Simulate 200 evaluations across 3 models
    metrics.total_evaluations = 200
    metrics.complete_evaluations = 140
    metrics.incomplete_evaluations = 35
    metrics.unreliable_evaluations = 20
    metrics.unknown_evaluations = 5
    metrics.retry_attempts = 25
    metrics.successful_retries = 18
    
    # Stop reason distribution
    metrics.stop_reason_distribution = {
        'eos': 130,
        'length': 30,
        'max_tokens': 15,
        'error': 12,
        'timeout': 8,
        'unknown': 5
    }
    
    # Model-specific statistics
    metrics.model_quality_stats = {
        'gpt-4': {
            'total': 80,
            'complete': 70,
            'incomplete': 8,
            'unreliable': 2,
            'unknown': 0,
            'stop_reasons': {'eos': 65, 'length': 8, 'error': 5, 'timeout': 2}
        },
        'gpt-3.5-turbo': {
            'total': 70,
            'complete': 50,
            'incomplete': 15,
            'unreliable': 4,
            'unknown': 1,
            'stop_reasons': {'eos': 45, 'length': 15, 'error': 4, 'timeout': 4, 'unknown': 2}
        },
        'claude-3': {
            'total': 50,
            'complete': 20,
            'incomplete': 12,
            'unreliable': 14,
            'unknown': 4,
            'stop_reasons': {'eos': 20, 'length': 7, 'max_tokens': 15, 'error': 3, 'timeout': 2, 'unknown': 3}
        }
    }
    
    return metrics


def demo_quality_summary(reporter):
    """Demonstrate quality summary generation."""
    print("=" * 60)
    print("QUALITY SUMMARY REPORT")
    print("=" * 60)
    
    summary = reporter.generate_quality_summary()
    
    print(f"📊 {summary['summary']}")
    print(f"📈 Overall Quality Rate: {summary['quality_metrics']['overall_quality_rate']:.1%}")
    print(f"🎯 Quality Status: {summary['quality_metrics']['quality_status']}")
    
    print("\n📋 Category Distribution:")
    for category, percentage in summary['quality_metrics']['category_distribution'].items():
        print(f"  • {category.title()}: {percentage:.1%}")
    
    print("\n🔄 Retry Statistics:")
    retry_stats = summary['quality_metrics']['retry_statistics']
    print(f"  • Total Attempts: {retry_stats['total_retry_attempts']}")
    print(f"  • Success Rate: {retry_stats['retry_success_rate']:.1%}")
    
    print("\n🚫 Top Stop Reasons:")
    for reason_info in summary['stop_reason_analysis']['top_stop_reasons'][:3]:
        print(f"  • {reason_info['reason']}: {reason_info['count']} ({reason_info['percentage']:.1f}%)")
    
    print("\n💡 Recommendations:")
    for i, rec in enumerate(summary['recommendations'][:3], 1):
        print(f"  {i}. {rec}")


def demo_model_analysis(reporter):
    """Demonstrate model-specific analysis."""
    print("\n" + "=" * 60)
    print("MODEL ANALYSIS REPORTS")
    print("=" * 60)
    
    models = ['gpt-4', 'gpt-3.5-turbo', 'claude-3']
    
    for model in models:
        print(f"\n🤖 Model: {model}")
        print("-" * 40)
        
        analysis = reporter.generate_model_analysis(model)
        
        eval_stats = analysis['evaluation_statistics']
        print(f"📊 Total Evaluations: {eval_stats['total_evaluations']}")
        print(f"✅ Quality Rate: {eval_stats['quality_rate']:.1%}")
        print(f"📈 vs Average: {eval_stats['performance_vs_average']:+.1%} ({eval_stats['performance_status']})")
        
        quality_assessment = analysis['quality_assessment']
        print(f"🔍 Issue Severity: {quality_assessment['issue_severity']}")
        print(f"🎯 Analysis Confidence: {quality_assessment['confidence_in_analysis']:.1%}")
        
        if quality_assessment['identified_issues']:
            print("⚠️  Issues:")
            for issue in quality_assessment['identified_issues'][:2]:
                print(f"  • {issue}")
        
        if analysis.get('recommendations'):
            print("💡 Top Recommendations:")
            for rec in analysis['recommendations'][:2]:
                print(f"  • {rec}")


def demo_trend_analysis(reporter):
    """Demonstrate quality trend analysis."""
    print("\n" + "=" * 60)
    print("QUALITY TREND ANALYSIS")
    print("=" * 60)
    
    trends = reporter.analyze_quality_trends()
    
    overall_trends = trends['overall_trends']
    print(f"📈 Overall Quality Rate: {overall_trends['overall_quality_rate']:.1%}")
    
    print("\n🏆 Best Performing Models:")
    for model in overall_trends['best_performing_models'][:3]:
        print(f"  • {model['model']}: {model['quality_rate']:.1%} ({model['total_evaluations']} evals)")
    
    print("\n📉 Worst Performing Models:")
    for model in overall_trends['worst_performing_models'][:3]:
        print(f"  • {model['model']}: {model['quality_rate']:.1%} ({model['total_evaluations']} evals)")
    
    if overall_trends.get('common_issues'):
        print("\n⚠️  Common Issues:")
        for issue in overall_trends['common_issues'][:3]:
            print(f"  • {issue}")
    
    if overall_trends.get('recommendations'):
        print("\n💡 Trend Recommendations:")
        for rec in overall_trends['recommendations'][:3]:
            print(f"  • {rec}")
    
    print("\n🔍 Trend Insights:")
    for insight in trends['trend_insights'][:3]:
        print(f"  • {insight}")


def demo_issue_detection(reporter):
    """Demonstrate quality issue detection."""
    print("\n" + "=" * 60)
    print("QUALITY ISSUE DETECTION")
    print("=" * 60)
    
    issues = reporter.detect_quality_issues(severity_threshold="medium")
    
    if not issues:
        print("✅ No significant quality issues detected!")
        return
    
    print(f"🚨 Detected {len(issues)} quality issues:")
    
    for i, issue in enumerate(issues[:5], 1):
        print(f"\n{i}. {issue['type'].replace('_', ' ').title()}")
        print(f"   Severity: {issue['severity'].upper()}")
        print(f"   Description: {issue['description']}")
        print(f"   Impact: {issue['impact_assessment']}")
        print(f"   Recommendation: {issue['recommendation']}")
        if 'affected_evaluations' in issue:
            print(f"   Affected Evaluations: {issue['affected_evaluations']}")


def demo_executive_summary(reporter):
    """Demonstrate executive summary generation."""
    print("\n" + "=" * 60)
    print("EXECUTIVE SUMMARY")
    print("=" * 60)
    
    summary = reporter.generate_executive_summary()
    
    print(f"🏥 System Health: {summary['system_health'].upper()}")
    
    print("\n📊 Key Performance Indicators:")
    kpis = summary['key_performance_indicators']
    print(f"  • Success Rate: {kpis['evaluation_success_rate']:.1%}")
    print(f"  • Total Evaluations: {kpis['total_evaluations_processed']:,}")
    print(f"  • Models in Use: {kpis['models_in_use']}")
    print(f"  • Critical Issues: {kpis['critical_issues_detected']}")
    
    if summary.get('top_performing_models'):
        print("\n🏆 Top Performing Models:")
        for model in summary['top_performing_models']:
            print(f"  • {model['model']}: {model['quality_rate']:.1%}")
    
    if summary.get('action_items'):
        print("\n🎯 Action Items:")
        for item in summary['action_items']:
            priority_emoji = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(item['priority'], "⚪")
            print(f"  {priority_emoji} {item['action']} ({item['timeline']})")
            print(f"     {item['description']}")


def demo_detailed_report_export(reporter):
    """Demonstrate detailed report export."""
    print("\n" + "=" * 60)
    print("DETAILED REPORT EXPORT")
    print("=" * 60)
    
    # Export summary format
    summary_report = reporter.export_detailed_report(format_type="summary")
    
    print("📄 Summary Report Generated:")
    print(f"  • Format: {summary_report['report_metadata']['format']}")
    print(f"  • Total Evaluations: {summary_report['report_metadata']['total_evaluations']}")
    print(f"  • Generated At: {summary_report['report_metadata']['generated_at']}")
    
    print(f"\n📋 Report Sections:")
    sections = [key for key in summary_report.keys() if key != 'report_metadata']
    for section in sections:
        print(f"  • {section.replace('_', ' ').title()}")
    
    print(f"\n🤖 Model Analyses Included: {len(summary_report['model_analyses'])}")
    for model in summary_report['model_analyses'].keys():
        print(f"  • {model}")


def main():
    """Run the QualityReporter demonstration."""
    print("🎯 QualityReporter Demonstration")
    print("This demo shows the comprehensive quality analysis capabilities")
    print("of the QualityReporter class for story evaluation quality control.\n")
    
    # Create sample data and reporter
    metrics = create_sample_metrics()
    config = QualityControlConfig()
    reporter = QualityReporter(metrics, config)
    
    # Run demonstrations
    demo_quality_summary(reporter)
    demo_model_analysis(reporter)
    demo_trend_analysis(reporter)
    demo_issue_detection(reporter)
    demo_executive_summary(reporter)
    demo_detailed_report_export(reporter)
    
    print("\n" + "=" * 60)
    print("✅ QualityReporter demonstration completed!")
    print("The QualityReporter provides comprehensive insights into")
    print("evaluation quality, helping identify issues and optimize")
    print("the story evaluation pipeline for better results.")
    print("=" * 60)


if __name__ == "__main__":
    main()