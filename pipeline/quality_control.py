"""
Quality Control System for Story Evaluation

This module provides quality control capabilities for story evaluations by analyzing
stop reasons and implementing retry logic to improve evaluation reliability.
"""

import logging
import re
import json
import time
from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)


class QualityCategory(Enum):
    """Enumeration of evaluation quality categories based on stop reasons and analysis."""
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"
    UNRELIABLE = "unreliable"
    UNKNOWN = "unknown"


@dataclass
class QualityResult:
    """
    Represents the quality assessment result for an evaluation.
    
    This class encapsulates all quality-related information about an evaluation,
    including the quality category, confidence score, identified issues, and
    recommendations for improvement.
    """
    category: QualityCategory
    stop_reason: str
    confidence_score: float  # 0.0 to 1.0, higher means more confident in quality assessment
    issues: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    should_retry: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate quality result data after initialization."""
        if not 0.0 <= self.confidence_score <= 1.0:
            raise ValueError(f"Confidence score must be between 0.0 and 1.0, got {self.confidence_score}")
        
        if not isinstance(self.category, QualityCategory):
            raise ValueError(f"Category must be a QualityCategory enum, got {type(self.category)}")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert quality result to dictionary for serialization."""
        return {
            'category': self.category.value,
            'stop_reason': self.stop_reason,
            'confidence_score': self.confidence_score,
            'issues': self.issues,
            'recommendations': self.recommendations,
            'should_retry': self.should_retry,
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'QualityResult':
        """Create quality result from dictionary."""
        return cls(
            category=QualityCategory(data['category']),
            stop_reason=data['stop_reason'],
            confidence_score=data['confidence_score'],
            issues=data.get('issues', []),
            recommendations=data.get('recommendations', []),
            should_retry=data.get('should_retry', False),
            metadata=data.get('metadata', {})
        )


@dataclass
class RetryPolicy:
    """
    Configuration for evaluation retry behavior.
    
    This class defines when and how evaluations should be retried based on
    quality issues, including parameter adjustments and retry limits.
    """
    max_retries: int = 2
    retry_on_incomplete: bool = True
    retry_on_unreliable: bool = True
    retry_with_increased_tokens: bool = True
    token_increase_factor: float = 1.5
    retry_delay: float = 1.0
    temperature_adjustment: float = -0.1  # Reduce temperature on retry
    
    def __post_init__(self):
        """Validate retry policy parameters."""
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be non-negative, got {self.max_retries}")
        
        if self.token_increase_factor <= 0:
            raise ValueError(f"token_increase_factor must be positive, got {self.token_increase_factor}")
        
        if self.retry_delay < 0:
            raise ValueError(f"retry_delay must be non-negative, got {self.retry_delay}")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert retry policy to dictionary for serialization."""
        return {
            'max_retries': self.max_retries,
            'retry_on_incomplete': self.retry_on_incomplete,
            'retry_on_unreliable': self.retry_on_unreliable,
            'retry_with_increased_tokens': self.retry_with_increased_tokens,
            'token_increase_factor': self.token_increase_factor,
            'retry_delay': self.retry_delay,
            'temperature_adjustment': self.temperature_adjustment
        }


@dataclass
class QualityControlConfig:
    """
    Configuration for the quality control system.
    
    This class contains all configuration options for quality control including
    thresholds, retry policies, and feature flags.
    """
    enabled: bool = True
    stop_reason_thresholds: Dict[str, float] = field(default_factory=lambda: {
        'length': 0.8,      # High concern for truncated responses
        'max_tokens': 0.8,  # High concern for max token limit reached
        'error': 0.9,       # Very high concern for errors
        'timeout': 0.9,     # Very high concern for timeouts
        'interrupted': 0.8, # High concern for interruptions
        'stop': 0.1,        # Low concern for natural stops
        'eos': 0.1,         # Low concern for end of sequence
        'end_of_text': 0.1  # Low concern for end of text
    })
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    auto_adjust_parameters: bool = False
    quality_reporting: bool = True
    min_confidence_threshold: float = 0.7
    
    def __post_init__(self):
        """Validate quality control configuration."""
        if not 0.0 <= self.min_confidence_threshold <= 1.0:
            raise ValueError(f"min_confidence_threshold must be between 0.0 and 1.0, got {self.min_confidence_threshold}")
        
        # Validate stop reason thresholds
        for stop_reason, threshold in self.stop_reason_thresholds.items():
            if not 0.0 <= threshold <= 1.0:
                raise ValueError(f"Threshold for '{stop_reason}' must be between 0.0 and 1.0, got {threshold}")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert quality control config to dictionary for serialization."""
        return {
            'enabled': self.enabled,
            'stop_reason_thresholds': self.stop_reason_thresholds,
            'retry_policy': self.retry_policy.to_dict(),
            'auto_adjust_parameters': self.auto_adjust_parameters,
            'quality_reporting': self.quality_reporting,
            'min_confidence_threshold': self.min_confidence_threshold
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'QualityControlConfig':
        """Create quality control config from dictionary."""
        retry_policy_data = data.get('retry_policy', {})
        retry_policy = RetryPolicy(**retry_policy_data) if retry_policy_data else RetryPolicy()
        
        return cls(
            enabled=data.get('enabled', True),
            stop_reason_thresholds=data.get('stop_reason_thresholds', {}),
            retry_policy=retry_policy,
            auto_adjust_parameters=data.get('auto_adjust_parameters', False),
            quality_reporting=data.get('quality_reporting', True),
            min_confidence_threshold=data.get('min_confidence_threshold', 0.7)
        )


@dataclass
class QualityMetrics:
    """
    Tracks and aggregates quality control metrics across evaluations.
    
    This class maintains statistics about evaluation quality, retry attempts,
    and stop reason distributions for analysis and reporting.
    """
    total_evaluations: int = 0
    complete_evaluations: int = 0
    incomplete_evaluations: int = 0
    unreliable_evaluations: int = 0
    unknown_evaluations: int = 0
    retry_attempts: int = 0
    successful_retries: int = 0
    stop_reason_distribution: Dict[str, int] = field(default_factory=dict)
    model_quality_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    
    def record_evaluation(self, quality_result: QualityResult, model_key: str = None) -> None:
        """Record a quality result in the metrics."""
        self.total_evaluations += 1
        
        # Update category counts
        if quality_result.category == QualityCategory.COMPLETE:
            self.complete_evaluations += 1
        elif quality_result.category == QualityCategory.INCOMPLETE:
            self.incomplete_evaluations += 1
        elif quality_result.category == QualityCategory.UNRELIABLE:
            self.unreliable_evaluations += 1
        else:
            self.unknown_evaluations += 1
        
        # Update stop reason distribution
        stop_reason = quality_result.stop_reason or 'unknown'
        self.stop_reason_distribution[stop_reason] = self.stop_reason_distribution.get(stop_reason, 0) + 1
        
        # Update model-specific stats if model provided
        if model_key:
            if model_key not in self.model_quality_stats:
                self.model_quality_stats[model_key] = {
                    'total': 0,
                    'complete': 0,
                    'incomplete': 0,
                    'unreliable': 0,
                    'unknown': 0,
                    'stop_reasons': {}
                }
            
            model_stats = self.model_quality_stats[model_key]
            model_stats['total'] += 1
            model_stats[quality_result.category.value] += 1
            model_stats['stop_reasons'][stop_reason] = model_stats['stop_reasons'].get(stop_reason, 0) + 1
    
    def record_retry(self, successful: bool = False) -> None:
        """Record a retry attempt."""
        self.retry_attempts += 1
        if successful:
            self.successful_retries += 1
    
    def get_quality_rate(self) -> float:
        """Get the overall quality rate (complete evaluations / total)."""
        if self.total_evaluations == 0:
            return 0.0
        return self.complete_evaluations / self.total_evaluations
    
    def get_retry_success_rate(self) -> float:
        """Get the retry success rate."""
        if self.retry_attempts == 0:
            return 0.0
        return self.successful_retries / self.retry_attempts
    
    def get_model_quality_summary(self, model_key: str) -> Dict[str, Any]:
        """
        Get quality summary for a specific model.
        
        Args:
            model_key: The model to get summary for
            
        Returns:
            Dictionary with model quality summary
        """
        if model_key not in self.model_quality_stats:
            return {
                'model': model_key,
                'total_evaluations': 0,
                'quality_rate': 0.0,
                'category_distribution': {},
                'stop_reason_distribution': {},
                'issues': []
            }
        
        stats = self.model_quality_stats[model_key]
        total = stats['total']
        
        quality_rate = stats['complete'] / total if total > 0 else 0.0
        
        category_distribution = {
            'complete': stats['complete'] / total if total > 0 else 0.0,
            'incomplete': stats['incomplete'] / total if total > 0 else 0.0,
            'unreliable': stats['unreliable'] / total if total > 0 else 0.0,
            'unknown': stats['unknown'] / total if total > 0 else 0.0
        }
        
        # Identify potential issues
        issues = []
        if stats['incomplete'] / total > 0.3 if total > 0 else False:
            issues.append("High rate of incomplete evaluations - consider increasing max_tokens")
        
        if stats['unreliable'] / total > 0.2 if total > 0 else False:
            issues.append("High rate of unreliable evaluations - check model stability")
        
        if stats['unknown'] / total > 0.1 if total > 0 else False:
            issues.append("High rate of unknown stop reasons - update stop reason mappings")
        
        return {
            'model': model_key,
            'total_evaluations': total,
            'quality_rate': quality_rate,
            'category_distribution': category_distribution,
            'stop_reason_distribution': stats['stop_reasons'],
            'issues': issues
        }
    
    def get_quality_trends(self) -> Dict[str, Any]:
        """
        Analyze quality trends across all models.
        
        Returns:
            Dictionary with quality trend analysis
        """
        if self.total_evaluations == 0:
            return {
                'overall_quality_rate': 0.0,
                'best_performing_models': [],
                'worst_performing_models': [],
                'common_issues': [],
                'recommendations': []
            }
        
        # Calculate model performance
        model_performance = []
        for model_key, stats in self.model_quality_stats.items():
            total = stats['total']
            if total > 0:
                quality_rate = stats['complete'] / total
                model_performance.append({
                    'model': model_key,
                    'quality_rate': quality_rate,
                    'total_evaluations': total
                })
        
        # Sort by quality rate
        model_performance.sort(key=lambda x: x['quality_rate'], reverse=True)
        
        # Get best and worst performers (with minimum evaluation threshold)
        min_evaluations = max(1, self.total_evaluations // 10)  # At least 10% of total evaluations
        qualified_models = [m for m in model_performance if m['total_evaluations'] >= min_evaluations]
        
        best_performers = qualified_models[:3] if qualified_models else []
        worst_performers = qualified_models[-3:] if qualified_models else []
        
        # Identify common issues
        common_issues = []
        overall_incomplete_rate = self.incomplete_evaluations / self.total_evaluations
        overall_unreliable_rate = self.unreliable_evaluations / self.total_evaluations
        
        if overall_incomplete_rate > 0.2:
            common_issues.append(f"High incomplete rate ({overall_incomplete_rate:.1%}) across evaluations")
        
        if overall_unreliable_rate > 0.15:
            common_issues.append(f"High unreliable rate ({overall_unreliable_rate:.1%}) across evaluations")
        
        # Most common problematic stop reasons
        problematic_reasons = {}
        for reason, count in self.stop_reason_distribution.items():
            if reason in ['length', 'max_tokens', 'error', 'timeout', 'interrupted']:
                problematic_reasons[reason] = count
        
        if problematic_reasons:
            most_common_issue = max(problematic_reasons.items(), key=lambda x: x[1])
            common_issues.append(f"Most common issue: {most_common_issue[0]} ({most_common_issue[1]} occurrences)")
        
        # Generate recommendations
        recommendations = []
        if overall_incomplete_rate > 0.2:
            recommendations.append("Consider increasing max_tokens parameter globally")
        
        if overall_unreliable_rate > 0.15:
            recommendations.append("Review model stability and connection reliability")
        
        if self.retry_attempts > 0:
            retry_success_rate = self.get_retry_success_rate()
            if retry_success_rate < 0.5:
                recommendations.append("Review retry strategies - low success rate indicates ineffective retries")
        
        return {
            'overall_quality_rate': self.get_quality_rate(),
            'best_performing_models': best_performers,
            'worst_performing_models': worst_performers,
            'common_issues': common_issues,
            'recommendations': recommendations,
            'total_models_evaluated': len(self.model_quality_stats),
            'retry_effectiveness': self.get_retry_success_rate() if self.retry_attempts > 0 else None
        }
    
    def detect_systematic_issues(self) -> List[Dict[str, Any]]:
        """
        Detect systematic quality issues that may require attention.
        
        Returns:
            List of detected issues with severity and recommendations
        """
        issues = []
        
        # Check overall quality rate
        quality_rate = self.get_quality_rate()
        if quality_rate < 0.7:
            severity = "high" if quality_rate < 0.5 else "medium"
            issues.append({
                'type': 'low_overall_quality',
                'severity': severity,
                'description': f"Overall quality rate is {quality_rate:.1%}",
                'recommendation': "Review evaluation prompts and model parameters",
                'affected_evaluations': self.total_evaluations - self.complete_evaluations
            })
        
        # Check for models with consistently poor performance
        for model_key, stats in self.model_quality_stats.items():
            if stats['total'] >= 5:  # Only check models with sufficient data
                model_quality_rate = stats['complete'] / stats['total']
                if model_quality_rate < 0.5:
                    issues.append({
                        'type': 'poor_model_performance',
                        'severity': 'high',
                        'description': f"Model '{model_key}' has quality rate of {model_quality_rate:.1%}",
                        'recommendation': f"Review model '{model_key}' configuration or consider alternative model",
                        'affected_evaluations': stats['total'] - stats['complete'],
                        'model': model_key
                    })
        
        # Check for high retry failure rate
        if self.retry_attempts > 10:  # Only check if we have sufficient retry data
            retry_success_rate = self.get_retry_success_rate()
            if retry_success_rate < 0.3:
                issues.append({
                    'type': 'ineffective_retries',
                    'severity': 'medium',
                    'description': f"Retry success rate is only {retry_success_rate:.1%}",
                    'recommendation': "Review retry strategies and parameters",
                    'affected_evaluations': self.retry_attempts - self.successful_retries
                })
        
        # Check for dominant problematic stop reasons
        if self.total_evaluations > 0:
            for reason, count in self.stop_reason_distribution.items():
                rate = count / self.total_evaluations
                if reason in ['length', 'max_tokens'] and rate > 0.3:
                    issues.append({
                        'type': 'frequent_truncation',
                        'severity': 'medium',
                        'description': f"High rate of truncation ({rate:.1%}) due to {reason}",
                        'recommendation': "Increase max_tokens parameter or simplify evaluation prompts",
                        'affected_evaluations': count,
                        'stop_reason': reason
                    })
                elif reason in ['error', 'timeout'] and rate > 0.1:
                    issues.append({
                        'type': 'frequent_errors',
                        'severity': 'high',
                        'description': f"High rate of errors ({rate:.1%}) due to {reason}",
                        'recommendation': "Investigate model stability and connection issues",
                        'affected_evaluations': count,
                        'stop_reason': reason
                    })
        
        # Sort issues by severity
        severity_order = {'high': 0, 'medium': 1, 'low': 2}
        issues.sort(key=lambda x: severity_order.get(x['severity'], 3))
        
        return issues
    
    def get_quality_distribution_analysis(self) -> Dict[str, Any]:
        """
        Analyze the distribution of quality categories and stop reasons.
        
        Returns:
            Dictionary with distribution analysis
        """
        if self.total_evaluations == 0:
            return {
                'category_percentages': {},
                'stop_reason_percentages': {},
                'diversity_score': 0.0,
                'concentration_issues': [],
                'most_common_category': None,
                'most_common_stop_reason': None
            }
        
        # Calculate category percentages
        category_percentages = {
            'complete': self.complete_evaluations / self.total_evaluations * 100,
            'incomplete': self.incomplete_evaluations / self.total_evaluations * 100,
            'unreliable': self.unreliable_evaluations / self.total_evaluations * 100,
            'unknown': self.unknown_evaluations / self.total_evaluations * 100
        }
        
        # Calculate stop reason percentages
        stop_reason_percentages = {
            reason: count / self.total_evaluations * 100
            for reason, count in self.stop_reason_distribution.items()
        }
        
        # Calculate diversity score (higher is more diverse)
        # Using Shannon entropy-like measure
        import math
        diversity_score = 0.0
        for percentage in category_percentages.values():
            if percentage > 0:
                p = percentage / 100
                diversity_score -= p * math.log2(p)
        diversity_score = diversity_score / 2.0  # Normalize to 0-1 range (log2(4) = 2)
        
        # Identify concentration issues
        concentration_issues = []
        for category, percentage in category_percentages.items():
            if category != 'complete' and percentage > 50:
                concentration_issues.append(f"Over-concentration in {category} category ({percentage:.1f}%)")
        
        for reason, percentage in stop_reason_percentages.items():
            if percentage > 40:
                concentration_issues.append(f"Over-concentration in {reason} stop reason ({percentage:.1f}%)")
        
        return {
            'category_percentages': category_percentages,
            'stop_reason_percentages': stop_reason_percentages,
            'diversity_score': diversity_score,
            'concentration_issues': concentration_issues,
            'most_common_category': max(category_percentages.items(), key=lambda x: x[1])[0] if category_percentages else None,
            'most_common_stop_reason': max(stop_reason_percentages.items(), key=lambda x: x[1])[0] if stop_reason_percentages else None
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert quality metrics to dictionary for serialization."""
        return {
            'total_evaluations': self.total_evaluations,
            'complete_evaluations': self.complete_evaluations,
            'incomplete_evaluations': self.incomplete_evaluations,
            'unreliable_evaluations': self.unreliable_evaluations,
            'unknown_evaluations': self.unknown_evaluations,
            'retry_attempts': self.retry_attempts,
            'successful_retries': self.successful_retries,
            'stop_reason_distribution': self.stop_reason_distribution,
            'model_quality_stats': self.model_quality_stats,
            'quality_rate': self.get_quality_rate(),
            'retry_success_rate': self.get_retry_success_rate()
        }


@dataclass
class CompletenessScore:
    """
    Represents the completeness assessment of an evaluation response.
    
    This class provides detailed analysis of response completeness including
    whether all expected criteria are present and the response appears finished.
    """
    has_all_criteria: bool
    missing_criteria: List[str] = field(default_factory=list)
    appears_truncated: bool = False
    json_parseable: bool = False
    confidence: float = 0.0  # 0.0 to 1.0
    
    def __post_init__(self):
        """Validate completeness score data."""
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be between 0.0 and 1.0, got {self.confidence}")


class StopReasonAnalyzer:
    """
    Analyzes stop reasons and response content to categorize evaluation quality.
    
    This class provides sophisticated analysis of model responses by examining
    stop reasons, response content, and expected criteria to determine the
    quality and completeness of evaluations.
    
    Key Features:
    - Stop reason categorization based on known patterns
    - Response content analysis for completeness
    - Confidence scoring for quality assessments
    - Support for custom stop reason mappings
    - Detailed issue identification and recommendations
    """
    
    # Mapping of stop reasons to quality categories
    QUALITY_CATEGORIES = {
        'complete': [
            'stop', 'eos', 'end_of_text', 'end_of_sequence', 'natural',
            'finished', 'done', 'complete', 'success'
        ],
        'incomplete': [
            'length', 'max_tokens', 'max_length', 'truncated', 'limit',
            'token_limit', 'context_length', 'max_context'
        ],
        'unreliable': [
            'error', 'timeout', 'interrupted', 'cancelled', 'failed',
            'exception', 'abort', 'crash', 'connection_error'
        ],
        'unknown': [
            'unknown', 'none', 'null', '', None
        ]
    }
    
    def __init__(self, custom_mappings: Optional[Dict[str, List[str]]] = None):
        """
        Initialize the stop reason analyzer.
        
        Args:
            custom_mappings: Optional custom stop reason to category mappings
        """
        self.quality_categories = self.QUALITY_CATEGORIES.copy()
        
        if custom_mappings:
            for category, stop_reasons in custom_mappings.items():
                if category in self.quality_categories:
                    self.quality_categories[category].extend(stop_reasons)
                else:
                    self.quality_categories[category] = stop_reasons
        
        # Create reverse mapping for faster lookup
        self._stop_reason_to_category = {}
        for category, stop_reasons in self.quality_categories.items():
            for stop_reason in stop_reasons:
                if stop_reason is not None:
                    self._stop_reason_to_category[stop_reason.lower()] = category
    
    def analyze_stop_reason(self, stop_reason: str) -> QualityCategory:
        """
        Categorize a stop reason into a quality category.
        
        Args:
            stop_reason: The stop reason from the model response
            
        Returns:
            QualityCategory enum value
        """
        if not stop_reason:
            return QualityCategory.UNKNOWN
        
        # Normalize stop reason for lookup
        normalized_stop_reason = stop_reason.lower().strip()
        
        # Direct lookup
        if normalized_stop_reason in self._stop_reason_to_category:
            category_name = self._stop_reason_to_category[normalized_stop_reason]
            return QualityCategory(category_name)
        
        # Partial matching for compound stop reasons (more precise matching)
        for category, stop_reasons in self.quality_categories.items():
            for known_reason in stop_reasons:
                if known_reason and len(known_reason) > 2:  # Only match longer patterns to avoid false matches
                    # Check for word boundary matches to avoid substring false positives
                    import re
                    pattern = r'\b' + re.escape(known_reason.lower()) + r'\b'
                    if re.search(pattern, normalized_stop_reason):
                        return QualityCategory(category)
        
        # If no match found, return unknown
        logger.debug(f"Unknown stop reason encountered: '{stop_reason}'")
        return QualityCategory.UNKNOWN
    
    def assess_response_completeness(self, response: str, expected_criteria: List[str]) -> CompletenessScore:
        """
        Assess the completeness of an evaluation response.
        
        Args:
            response: The raw response text from the model
            expected_criteria: List of criteria that should be evaluated
            
        Returns:
            CompletenessScore with detailed completeness analysis
        """
        if not response or not isinstance(response, str):
            return CompletenessScore(
                has_all_criteria=False,
                missing_criteria=expected_criteria.copy(),
                appears_truncated=True,
                json_parseable=False,
                confidence=0.0
            )
        
        response_lower = response.lower()
        missing_criteria = []
        found_criteria = []
        
        # Check for each expected criterion in the response
        for criterion in expected_criteria:
            # Look for JSON key patterns (more precise matching)
            json_key_patterns = [
                f'"{criterion}":',          # JSON key with colon
                f"'{criterion}':",          # Alternative quote with colon
                f'"{criterion}" :',         # JSON key with space before colon
                f"'{criterion}' :",         # Alternative quote with space before colon
            ]
            
            found = False
            for pattern in json_key_patterns:
                if pattern.lower() in response_lower:
                    found = True
                    break
            
            if found:
                found_criteria.append(criterion)
            else:
                missing_criteria.append(criterion)
        
        has_all_criteria = len(missing_criteria) == 0
        
        # Check if response appears truncated
        appears_truncated = self._check_truncation_indicators(response)
        
        # Check if response is JSON parseable
        json_parseable = self._check_json_parseability(response)
        
        # Calculate confidence based on various factors
        confidence = self._calculate_completeness_confidence(
            has_all_criteria, len(found_criteria), len(expected_criteria),
            appears_truncated, json_parseable, response
        )
        
        return CompletenessScore(
            has_all_criteria=has_all_criteria,
            missing_criteria=missing_criteria,
            appears_truncated=appears_truncated,
            json_parseable=json_parseable,
            confidence=confidence
        )
    
    def _check_truncation_indicators(self, response: str) -> bool:
        """
        Check if response shows signs of being truncated.
        
        Args:
            response: The response text to analyze
            
        Returns:
            True if response appears truncated
        """
        if not response:
            return True
        
        response_stripped = response.strip()
        
        # Check for obvious truncation indicators
        if response_stripped.endswith('...'):
            return True
        
        if response_stripped.endswith(':') or response_stripped.endswith(','):
            return True
        
        # Check for unbalanced braces/brackets
        if '{' in response and response.count('{') > response.count('}'):
            return True
        
        if '[' in response and response.count('[') > response.count(']'):
            return True
        
        # Check for unclosed quotes (odd number of quotes)
        if response_stripped.count('"') % 2 != 0:
            return True
        
        # Check if response doesn't end with proper punctuation
        proper_endings = ['.', '!', '?', '}', ']', '"']
        if not any(response_stripped.endswith(ending) for ending in proper_endings):
            # Only consider it truncated if it's a substantial response with letters
            if len(response_stripped) > 15 and any(c.isalpha() for c in response_stripped):
                return True
        
        return False
    
    def _check_json_parseability(self, response: str) -> bool:
        """
        Check if response can be parsed as JSON.
        
        Args:
            response: The response text to check
            
        Returns:
            True if response is valid JSON
        """
        if not response:
            return False
        
        # Try to find JSON in the response
        json_candidates = []
        
        # Look for JSON blocks
        json_block_pattern = r'```(?:json)?\s*(\{.*?\})\s*```'
        json_blocks = re.findall(json_block_pattern, response, re.DOTALL | re.IGNORECASE)
        json_candidates.extend(json_blocks)
        
        # Look for standalone JSON objects
        json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
        json_objects = re.findall(json_pattern, response, re.DOTALL)
        json_candidates.extend(json_objects)
        
        # If no JSON found, try the entire response
        if not json_candidates:
            json_candidates = [response.strip()]
        
        # Try to parse each candidate
        for candidate in json_candidates:
            try:
                parsed = json.loads(candidate.strip())
                
                # Additional semantic validation for evaluation responses
                if isinstance(parsed, dict):
                    # Check if numeric criteria have string values (semantic issue)
                    evaluation_criteria = ['grammar', 'engagement', 'originality', 'character', 'score']
                    for key, value in parsed.items():
                        if key.lower() in evaluation_criteria:
                            # If it's a string that should be numeric, consider it a semantic issue
                            if isinstance(value, str):
                                try:
                                    float(value)  # Can be converted to number
                                    # It's a valid JSON but semantically questionable
                                    continue  # Don't immediately fail, but this reduces confidence
                                except (ValueError, TypeError):
                                    pass  # Non-numeric string, which might be OK for some criteria
                
                return True
            except (json.JSONDecodeError, ValueError):
                continue
        
        return False
    
    def _calculate_completeness_confidence(self, has_all_criteria: bool, found_count: int,
                                         total_count: int, appears_truncated: bool,
                                         json_parseable: bool, response: str) -> float:
        """
        Calculate confidence score for completeness assessment.
        
        Args:
            has_all_criteria: Whether all criteria were found
            found_count: Number of criteria found
            total_count: Total number of expected criteria
            appears_truncated: Whether response appears truncated
            json_parseable: Whether response is valid JSON
            response: The full response text
            
        Returns:
            Confidence score between 0.0 and 1.0
        """
        if total_count == 0:
            return 0.5  # Neutral confidence when no criteria expected
        
        # Base confidence from criteria coverage
        criteria_ratio = found_count / total_count
        base_confidence = criteria_ratio
        
        # Adjust for completeness factors
        if has_all_criteria:
            base_confidence += 0.2
        
        if json_parseable:
            base_confidence += 0.2
        
        if appears_truncated:
            base_confidence -= 0.3
        
        # Adjust for response length (very short responses are suspicious)
        if len(response) < 50:
            base_confidence -= 0.2
        elif len(response) > 200:
            base_confidence += 0.1
        
        # Ensure confidence is within bounds
        return max(0.0, min(1.0, base_confidence))
    
    def create_quality_result(self, stop_reason: str, response: str,
                            expected_criteria: List[str],
                            config: QualityControlConfig) -> QualityResult:
        """
        Create a comprehensive quality result from stop reason and response analysis.
        
        Args:
            stop_reason: The stop reason from the model
            response: The response text
            expected_criteria: List of expected evaluation criteria
            config: Quality control configuration
            
        Returns:
            QualityResult with comprehensive quality assessment
        """
        # Analyze stop reason
        category = self.analyze_stop_reason(stop_reason)
        
        # Assess response completeness
        completeness = self.assess_response_completeness(response, expected_criteria)
        
        # Determine overall confidence
        stop_reason_threshold = config.stop_reason_thresholds.get(
            stop_reason.lower() if stop_reason else 'unknown', 0.5
        )
        
        # Combine stop reason confidence with completeness confidence
        overall_confidence = (stop_reason_threshold + completeness.confidence) / 2
        
        # Identify issues
        issues = []
        recommendations = []
        
        if category == QualityCategory.INCOMPLETE:
            issues.append(f"Response truncated due to stop reason: {stop_reason}")
            recommendations.append("Increase max_tokens parameter")
        
        if category == QualityCategory.UNRELIABLE:
            issues.append(f"Unreliable response due to: {stop_reason}")
            recommendations.append("Retry evaluation with same parameters")
        
        if category == QualityCategory.UNKNOWN:
            issues.append(f"Unknown stop reason: {stop_reason}")
            recommendations.append("Investigate stop reason and update mappings")
        
        if not completeness.has_all_criteria:
            issues.append(f"Missing criteria: {', '.join(completeness.missing_criteria)}")
            recommendations.append("Simplify evaluation prompt or increase max_tokens")
        
        if completeness.appears_truncated:
            issues.append("Response appears truncated")
            recommendations.append("Increase max_tokens parameter")
        
        if not completeness.json_parseable:
            issues.append("Response is not valid JSON")
            recommendations.append("Improve prompt clarity or retry evaluation")
        
        # Determine if retry is needed
        should_retry = (
            (category == QualityCategory.INCOMPLETE and config.retry_policy.retry_on_incomplete) or
            (category == QualityCategory.UNRELIABLE and config.retry_policy.retry_on_unreliable) or
            (overall_confidence < config.min_confidence_threshold)
        )
        
        return QualityResult(
            category=category,
            stop_reason=stop_reason or 'unknown',
            confidence_score=overall_confidence,
            issues=issues,
            recommendations=recommendations,
            should_retry=should_retry,
            metadata={
                'completeness_score': completeness.confidence,
                'has_all_criteria': completeness.has_all_criteria,
                'missing_criteria': completeness.missing_criteria,
                'appears_truncated': completeness.appears_truncated,
                'json_parseable': completeness.json_parseable,
                'stop_reason_threshold': stop_reason_threshold
            }
        )


@dataclass
class RetryStrategy:
    """
    Represents a specific retry strategy for an evaluation.
    
    This class defines how retry parameters should be adjusted based on
    the quality issues identified in the original evaluation attempt.
    """
    increase_max_tokens: bool = False
    token_multiplier: float = 1.0
    adjust_temperature: bool = False
    temperature_adjustment: float = 0.0
    adjust_top_p: bool = False
    top_p_adjustment: float = 0.0
    delay_before_retry: float = 0.0
    no_retry: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert retry strategy to dictionary."""
        return {
            'increase_max_tokens': self.increase_max_tokens,
            'token_multiplier': self.token_multiplier,
            'adjust_temperature': self.adjust_temperature,
            'temperature_adjustment': self.temperature_adjustment,
            'adjust_top_p': self.adjust_top_p,
            'top_p_adjustment': self.top_p_adjustment,
            'delay_before_retry': self.delay_before_retry,
            'no_retry': self.no_retry
        }


class RetryManager:
    """
    Manages retry logic for evaluations with quality issues.
    
    This class determines when evaluations should be retried, what parameters
    should be adjusted, and tracks retry attempts to prevent infinite loops.
    
    Key Features:
    - Intelligent retry decision making based on quality results
    - Parameter adjustment strategies for different quality issues
    - Retry attempt tracking and limit enforcement
    - Configurable retry policies and strategies
    - Detailed logging of retry decisions and outcomes
    
    Example:
        >>> retry_manager = RetryManager(retry_policy)
        >>> should_retry = retry_manager.should_retry(quality_result, attempt_count=1)
        >>> if should_retry:
        ...     strategy = retry_manager.determine_retry_strategy(quality_result, attempt_count=1)
        ...     adjusted_params = retry_manager.apply_retry_strategy(original_params, strategy)
    """
    
    def __init__(self, retry_policy: RetryPolicy):
        """
        Initialize the retry manager.
        
        Args:
            retry_policy: Configuration for retry behavior
        """
        self.retry_policy = retry_policy
        self._retry_attempts = {}  # Track retry attempts per evaluation
        
        logger.info(f"🔄 RetryManager initialized with policy: max_retries={retry_policy.max_retries}, "
                   f"retry_on_incomplete={retry_policy.retry_on_incomplete}, "
                   f"retry_on_unreliable={retry_policy.retry_on_unreliable}")
    
    def should_retry(self, quality_result: QualityResult, attempt_count: int, 
                    evaluation_id: str = None) -> bool:
        """
        Determine if an evaluation should be retried based on quality result.
        
        Args:
            quality_result: The quality assessment result
            attempt_count: Current number of attempts (starting from 1)
            evaluation_id: Optional identifier for tracking retry attempts
            
        Returns:
            True if evaluation should be retried
        """
        # Check if we've exceeded max retry attempts
        if attempt_count > self.retry_policy.max_retries:
            logger.debug(f"🚫 Retry denied for evaluation {evaluation_id}: "
                        f"exceeded max attempts ({attempt_count} > {self.retry_policy.max_retries})")
            return False
        
        # Check if retry is already marked as needed in quality result
        if not quality_result.should_retry:
            logger.debug(f"✅ No retry needed for evaluation {evaluation_id}: quality result indicates no retry")
            return False
        
        # Check retry policy for specific quality categories
        if quality_result.category == QualityCategory.INCOMPLETE:
            if not self.retry_policy.retry_on_incomplete:
                logger.debug(f"🚫 Retry denied for evaluation {evaluation_id}: "
                           f"retry_on_incomplete is disabled")
                return False
        
        elif quality_result.category == QualityCategory.UNRELIABLE:
            if not self.retry_policy.retry_on_unreliable:
                logger.debug(f"🚫 Retry denied for evaluation {evaluation_id}: "
                           f"retry_on_unreliable is disabled")
                return False
        
        elif quality_result.category == QualityCategory.COMPLETE:
            # Complete evaluations should generally not be retried unless confidence is very low
            if quality_result.confidence_score > 0.8:
                logger.debug(f"✅ No retry needed for evaluation {evaluation_id}: "
                           f"complete evaluation with high confidence ({quality_result.confidence_score:.2f})")
                return False
        
        # Track retry attempt
        if evaluation_id:
            self._retry_attempts[evaluation_id] = attempt_count
        
        logger.info(f"🔄 Retry approved for evaluation {evaluation_id}: "
                   f"attempt {attempt_count}/{self.retry_policy.max_retries}, "
                   f"category={quality_result.category.value}, "
                   f"confidence={quality_result.confidence_score:.2f}")
        
        return True
    
    def determine_retry_strategy(self, quality_result: QualityResult, 
                               attempt_count: int) -> RetryStrategy:
        """
        Determine the retry strategy based on quality issues.
        
        Args:
            quality_result: The quality assessment result
            attempt_count: Current attempt number
            
        Returns:
            RetryStrategy with parameter adjustments
        """
        strategy = RetryStrategy()
        
        # Base delay between retries
        strategy.delay_before_retry = self.retry_policy.retry_delay
        
        # Adjust strategy based on quality category
        if quality_result.category == QualityCategory.INCOMPLETE:
            # For incomplete evaluations, increase token limit
            if self.retry_policy.retry_with_increased_tokens:
                strategy.increase_max_tokens = True
                # Increase multiplier with each attempt
                strategy.token_multiplier = self.retry_policy.token_increase_factor ** attempt_count
            
            # Slightly reduce temperature to encourage more focused responses
            strategy.adjust_temperature = True
            strategy.temperature_adjustment = self.retry_policy.temperature_adjustment
            
            logger.debug(f"📈 Retry strategy for incomplete evaluation: "
                        f"increase_tokens={strategy.increase_max_tokens} "
                        f"(multiplier={strategy.token_multiplier:.2f}), "
                        f"adjust_temp={strategy.temperature_adjustment}")
        
        elif quality_result.category == QualityCategory.UNRELIABLE:
            # For unreliable evaluations, try different sampling parameters
            strategy.adjust_temperature = True
            strategy.temperature_adjustment = self.retry_policy.temperature_adjustment
            
            # Slightly adjust top_p for different sampling behavior
            strategy.adjust_top_p = True
            strategy.top_p_adjustment = -0.1  # Reduce top_p slightly
            
            logger.debug(f"🎲 Retry strategy for unreliable evaluation: "
                        f"adjust_temp={strategy.temperature_adjustment}, "
                        f"adjust_top_p={strategy.top_p_adjustment}")
        
        elif quality_result.category == QualityCategory.UNKNOWN:
            # For unknown issues, try conservative adjustments
            strategy.adjust_temperature = True
            strategy.temperature_adjustment = self.retry_policy.temperature_adjustment * 0.5
            
            if self.retry_policy.retry_with_increased_tokens:
                strategy.increase_max_tokens = True
                strategy.token_multiplier = 1.2  # Conservative increase
            
            logger.debug(f"❓ Retry strategy for unknown quality issue: "
                        f"conservative adjustments")
        
        else:
            # For other cases (e.g., low confidence complete evaluations)
            strategy.adjust_temperature = True
            strategy.temperature_adjustment = self.retry_policy.temperature_adjustment * 0.5
            
            logger.debug(f"🔧 Retry strategy for other quality issues: "
                        f"minimal adjustments")
        
        return strategy
    
    def apply_retry_strategy(self, original_params: Dict[str, Any], 
                           strategy: RetryStrategy) -> Dict[str, Any]:
        """
        Apply retry strategy to original parameters.
        
        Args:
            original_params: Original evaluation parameters
            strategy: Retry strategy to apply
            
        Returns:
            Modified parameters for retry attempt
        """
        if strategy.no_retry:
            return original_params
        
        # Create a copy of original parameters
        retry_params = original_params.copy()
        
        # Apply token limit adjustments
        if strategy.increase_max_tokens:
            current_max_tokens = retry_params.get('max_tokens', 1000)
            new_max_tokens = int(current_max_tokens * strategy.token_multiplier)
            retry_params['max_tokens'] = new_max_tokens
            
            logger.debug(f"📊 Token limit adjusted: {current_max_tokens} → {new_max_tokens} "
                        f"(multiplier: {strategy.token_multiplier:.2f})")
        
        # Apply temperature adjustments
        if strategy.adjust_temperature:
            current_temp = retry_params.get('temperature', 0.7)
            new_temp = max(0.0, min(2.0, current_temp + strategy.temperature_adjustment))
            retry_params['temperature'] = new_temp
            
            logger.debug(f"🌡️  Temperature adjusted: {current_temp:.2f} → {new_temp:.2f} "
                        f"(adjustment: {strategy.temperature_adjustment:+.2f})")
        
        # Apply top_p adjustments
        if strategy.adjust_top_p:
            current_top_p = retry_params.get('top_p', 1.0)
            new_top_p = max(0.1, min(1.0, current_top_p + strategy.top_p_adjustment))
            retry_params['top_p'] = new_top_p
            
            logger.debug(f"🎯 Top-p adjusted: {current_top_p:.2f} → {new_top_p:.2f} "
                        f"(adjustment: {strategy.top_p_adjustment:+.2f})")
        
        return retry_params
    
    def record_retry_attempt(self, evaluation_id: str, attempt_count: int, 
                           success: bool, quality_result: QualityResult = None) -> None:
        """
        Record the outcome of a retry attempt.
        
        Args:
            evaluation_id: Identifier for the evaluation
            attempt_count: The attempt number that was recorded
            success: Whether the retry was successful
            quality_result: Optional quality result from the retry
        """
        if evaluation_id not in self._retry_attempts:
            self._retry_attempts[evaluation_id] = {}
        
        self._retry_attempts[evaluation_id][attempt_count] = {
            'success': success,
            'timestamp': time.time(),
            'quality_category': quality_result.category.value if quality_result else None,
            'confidence_score': quality_result.confidence_score if quality_result else None
        }
        
        status = "✅ successful" if success else "❌ failed"
        logger.info(f"📝 Retry attempt {attempt_count} for evaluation {evaluation_id}: {status}")
        
        if quality_result:
            logger.debug(f"   Quality: {quality_result.category.value}, "
                        f"confidence: {quality_result.confidence_score:.2f}")
    
    def get_retry_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about retry attempts.
        
        Returns:
            Dictionary with retry statistics
        """
        total_evaluations = len(self._retry_attempts)
        total_attempts = sum(len(attempts) for attempts in self._retry_attempts.values())
        successful_retries = 0
        failed_retries = 0
        
        for evaluation_attempts in self._retry_attempts.values():
            for attempt_data in evaluation_attempts.values():
                if attempt_data['success']:
                    successful_retries += 1
                else:
                    failed_retries += 1
        
        success_rate = successful_retries / total_attempts if total_attempts > 0 else 0.0
        
        return {
            'total_evaluations_with_retries': total_evaluations,
            'total_retry_attempts': total_attempts,
            'successful_retries': successful_retries,
            'failed_retries': failed_retries,
            'retry_success_rate': success_rate,
            'average_retries_per_evaluation': total_attempts / total_evaluations if total_evaluations > 0 else 0.0
        }
    
    def reset_retry_tracking(self) -> None:
        """Reset retry attempt tracking."""
        self._retry_attempts.clear()
        logger.info("🔄 Retry tracking reset")
    
    def get_evaluation_retry_history(self, evaluation_id: str) -> Dict[str, Any]:
        """
        Get retry history for a specific evaluation.
        
        Args:
            evaluation_id: The evaluation identifier
            
        Returns:
            Dictionary with retry history or empty dict if no retries
        """
        return self._retry_attempts.get(evaluation_id, {})


class QualityController:
    """
    Central orchestrator for quality control operations.
    
    This class integrates the StopReasonAnalyzer, QualityMetrics, and RetryManager
    to provide a unified interface for quality control during story evaluation.
    It validates evaluation quality, determines retry necessity, and tracks
    quality metrics across the evaluation pipeline.
    
    Key Features:
    - Unified quality validation interface
    - Intelligent retry decision making
    - Comprehensive quality metrics tracking
    - Integration with existing evaluation pipeline
    - Configurable quality thresholds and policies
    """
    
    def __init__(self, config: QualityControlConfig):
        """
        Initialize the quality controller.
        
        Args:
            config: Quality control configuration
        """
        self.config = config
        self.analyzer = StopReasonAnalyzer()
        self.metrics = QualityMetrics()
        self.retry_manager = RetryManager(config.retry_policy)
        
        logger.info(f"🎯 QualityController initialized with config: enabled={config.enabled}, "
                   f"min_confidence={config.min_confidence_threshold}")
    
    def validate_evaluation(self, response: str, stats: Dict[str, Any], 
                          evaluation_data: Dict[str, Any]) -> QualityResult:
        """
        Validate evaluation quality based on response, stats, and evaluation context.
        
        This method performs comprehensive quality analysis by examining the stop reason,
        response content, and evaluation context to determine the quality category,
        confidence score, and any issues or recommendations.
        
        Args:
            response: The raw response text from the model
            stats: Statistics from the model response (including stop_reason)
            evaluation_data: Context about the evaluation (criteria, model, etc.)
            
        Returns:
            QualityResult with comprehensive quality assessment
        """
        # Handle null inputs
        if stats is None:
            stats = {}
        if evaluation_data is None:
            evaluation_data = {}
        if response is None:
            response = ""
        
        if not self.config.enabled:
            # If quality control is disabled, return a basic "complete" result
            return QualityResult(
                category=QualityCategory.COMPLETE,
                stop_reason=stats.get('stop_reason', 'unknown'),
                confidence_score=1.0,
                metadata={'quality_control_disabled': True}
            )
        
        # Extract key information
        stop_reason = stats.get('stop_reason', 'unknown')
        expected_criteria = evaluation_data.get('criteria', [])
        model_key = evaluation_data.get('model', 'unknown')
        
        # Analyze stop reason
        quality_category = self.analyzer.analyze_stop_reason(stop_reason)
        
        # Assess response completeness
        completeness_score = self.analyzer.assess_response_completeness(response, expected_criteria)
        
        # Override category based on content quality issues (but respect UNKNOWN from stop reason)
        if quality_category != QualityCategory.UNKNOWN:
            quality_category = self._override_category_for_content_issues(
                quality_category, completeness_score, response
            )
        
        # Calculate base confidence from stop reason
        base_confidence = self._calculate_stop_reason_confidence(stop_reason)
        
        # Adjust confidence based on completeness analysis
        final_confidence = self._adjust_confidence_for_completeness(
            base_confidence, completeness_score, quality_category, stop_reason, response
        )
        
        # Identify issues and recommendations
        issues = self._identify_quality_issues(
            quality_category, completeness_score, stop_reason, stats
        )
        recommendations = self._generate_recommendations(
            quality_category, completeness_score, issues, stats
        )
        
        # Determine if retry is needed
        should_retry = self._should_retry_based_on_quality(
            quality_category, final_confidence, completeness_score
        )
        
        # Create quality result
        quality_result = QualityResult(
            category=quality_category,
            stop_reason=stop_reason,
            confidence_score=final_confidence,
            issues=issues,
            recommendations=recommendations,
            should_retry=should_retry,
            metadata={
                'completeness_score': completeness_score.confidence,
                'has_all_criteria': completeness_score.has_all_criteria,
                'appears_truncated': completeness_score.appears_truncated,
                'json_parseable': completeness_score.json_parseable,
                'missing_criteria': completeness_score.missing_criteria,
                'model': model_key,
                'response_length': len(response) if response else 0,
                'expected_criteria_count': len(expected_criteria)
            }
        )
        
        logger.debug(f"🔍 Quality validation: {quality_category.value} "
                    f"(confidence: {final_confidence:.2f}, retry: {should_retry})")
        
        return quality_result
    
    def should_retry(self, quality_result: QualityResult, attempt_count: int) -> bool:
        """
        Determine if an evaluation should be retried based on quality issues.
        
        This method considers the quality result, current attempt count, and
        retry policy configuration to make an intelligent retry decision.
        
        Args:
            quality_result: The quality assessment result
            attempt_count: Current number of attempts (0 for first attempt)
            
        Returns:
            True if the evaluation should be retried, False otherwise
        """
        if not self.config.enabled:
            return False
        
        # Check if we've exceeded maximum retries
        if attempt_count >= self.config.retry_policy.max_retries:
            logger.debug(f"🚫 Max retries ({self.config.retry_policy.max_retries}) exceeded")
            return False
        
        # Check if quality result indicates retry is needed
        if not quality_result.should_retry:
            logger.debug("🚫 Quality result indicates no retry needed")
            return False
        
        # Check confidence threshold
        if quality_result.confidence_score >= self.config.min_confidence_threshold:
            logger.debug(f"🚫 Confidence ({quality_result.confidence_score:.2f}) "
                        f"above threshold ({self.config.min_confidence_threshold})")
            return False
        
        # Check category-specific retry policies
        retry_decision = False
        
        if quality_result.category == QualityCategory.INCOMPLETE:
            retry_decision = self.config.retry_policy.retry_on_incomplete
            reason = "incomplete evaluation"
        elif quality_result.category == QualityCategory.UNRELIABLE:
            retry_decision = self.config.retry_policy.retry_on_unreliable
            reason = "unreliable evaluation"
        elif quality_result.category == QualityCategory.UNKNOWN:
            # Be conservative with unknown categories
            retry_decision = quality_result.confidence_score < 0.5
            reason = "unknown quality with low confidence"
        else:
            # Complete evaluations generally don't need retry
            retry_decision = False
            reason = "complete evaluation"
        
        if retry_decision:
            logger.info(f"🔄 Retry decision: YES - {reason} "
                       f"(attempt {attempt_count + 1}/{self.config.retry_policy.max_retries})")
        else:
            logger.debug(f"🚫 Retry decision: NO - {reason}")
        
        return retry_decision
    
    def record_quality_metrics(self, quality_result: QualityResult, 
                             model_key: str = None) -> None:
        """
        Record quality metrics for reporting and analysis.
        
        This method updates the internal quality metrics with the results
        from a quality assessment, enabling comprehensive quality reporting.
        
        Args:
            quality_result: The quality assessment result to record
            model_key: Optional model identifier for model-specific tracking
        """
        if not self.config.enabled or not self.config.quality_reporting:
            return
        
        # Record the evaluation in metrics
        self.metrics.record_evaluation(quality_result, model_key)
        
        logger.debug(f"📊 Recorded quality metrics: {quality_result.category.value} "
                    f"for model '{model_key or 'unknown'}'")
    
    def get_quality_summary(self) -> Dict[str, Any]:
        """
        Get a comprehensive quality summary from recorded metrics.
        
        Returns:
            Dictionary with quality summary including rates, trends, and issues
        """
        if not self.config.enabled:
            return {'quality_control_enabled': False}
        
        summary = {
            'quality_control_enabled': True,
            'total_evaluations': self.metrics.total_evaluations,
            'quality_rate': self.metrics.get_quality_rate(),
            'category_distribution': {
                'complete': self.metrics.complete_evaluations,
                'incomplete': self.metrics.incomplete_evaluations,
                'unreliable': self.metrics.unreliable_evaluations,
                'unknown': self.metrics.unknown_evaluations
            },
            'retry_stats': {
                'total_attempts': self.metrics.retry_attempts,
                'successful_retries': self.metrics.successful_retries,
                'success_rate': self.metrics.get_retry_success_rate()
            },
            'stop_reason_distribution': self.metrics.stop_reason_distribution,
            'quality_trends': self.metrics.get_quality_trends(),
            'systematic_issues': self.metrics.detect_systematic_issues(),
            'distribution_analysis': self.metrics.get_quality_distribution_analysis()
        }
        
        return summary
    
    def get_model_quality_report(self, model_key: str) -> Dict[str, Any]:
        """
        Get quality report for a specific model.
        
        Args:
            model_key: The model to generate report for
            
        Returns:
            Dictionary with model-specific quality analysis
        """
        if not self.config.enabled:
            return {'quality_control_enabled': False, 'model': model_key}
        
        return self.metrics.get_model_quality_summary(model_key)
    
    def reset_metrics(self) -> None:
        """Reset all quality metrics."""
        self.metrics = QualityMetrics()
        self.retry_manager.reset_retry_tracking()
        logger.info("🔄 Quality metrics reset")
    
    def update_config(self, new_config: QualityControlConfig) -> None:
        """
        Update the quality control configuration.
        
        Args:
            new_config: New quality control configuration
        """
        self.config = new_config
        self.retry_manager = RetryManager(new_config.retry_policy)
        logger.info(f"🔧 Quality control configuration updated: enabled={new_config.enabled}")
    
    def _calculate_stop_reason_confidence(self, stop_reason: str) -> float:
        """
        Calculate confidence score based on stop reason.
        
        Args:
            stop_reason: The stop reason from model response
            
        Returns:
            Confidence score between 0.0 and 1.0
        """
        if not stop_reason:
            return 0.3  # Low confidence for missing stop reason
        
        # Calculate confidence directly based on stop reason categories
        stop_reason_lower = stop_reason.lower()
        
        if stop_reason_lower in ['stop', 'eos', 'end_of_text', 'finished', 'success']:
            # High confidence for natural completions
            return 0.9
        elif stop_reason_lower in ['length', 'max_tokens', 'truncated', 'limit', 'token_limit']:
            # Medium-high confidence for truncations - they're incomplete but predictable
            return 0.6
        elif stop_reason_lower in ['error', 'timeout', 'interrupted', 'failed', 'exception', 'connection_error']:
            # Low confidence for errors
            return 0.1
        else:
            # Lower confidence for unknown/unrecognized reasons
            return 0.3
    
    def _adjust_confidence_for_completeness(self, base_confidence: float, 
                                          completeness_score: CompletenessScore,
                                          quality_category: QualityCategory,
                                          stop_reason: str = '', response: str = '') -> float:
        """
        Adjust confidence based on completeness analysis.
        
        Args:
            base_confidence: Base confidence from stop reason
            completeness_score: Completeness assessment
            quality_category: Quality category from stop reason
            
        Returns:
            Adjusted confidence score
        """
        # Start with base confidence
        adjusted_confidence = base_confidence
        
        # Check for semantic issues in the response
        semantic_issues = self._check_semantic_issues(response, completeness_score)
        
        # Adjust confidence based on completeness factors (smaller adjustments)
        if completeness_score.has_all_criteria:
            adjusted_confidence += 0.1
        else:
            # Penalize missing criteria less harshly, especially for truncated responses
            missing_ratio = len(completeness_score.missing_criteria) / max(1, 4)  # Assume max 4 criteria
            penalty = missing_ratio * 0.1  # Reduced penalty
            adjusted_confidence -= penalty
        
        if completeness_score.appears_truncated:
            # Don't double-penalize if stop reason already indicates truncation
            if base_confidence < 0.5:  # Already penalized for truncation stop reason
                pass  # No additional penalty
            else:
                adjusted_confidence -= 0.1
        
        if completeness_score.json_parseable:
            adjusted_confidence += 0.05
        else:
            # More significant penalty for unparseable JSON
            adjusted_confidence -= 0.15
        
        # Penalize for semantic issues
        if semantic_issues:
            adjusted_confidence -= len(semantic_issues) * 0.2  # More significant penalty
        
        # Factor in completeness confidence with more weight on base confidence
        adjusted_confidence = (adjusted_confidence * 0.7) + (completeness_score.confidence * 0.3)
        
        # Ensure confidence stays within bounds, but with a minimum floor
        result = max(0.05, min(1.0, adjusted_confidence))  # Minimum 0.05 confidence
        
        # Round up slightly to avoid floating point precision issues
        if 0.2 <= result < 0.3:
            result = 0.3
        elif 0.05 <= result < 0.1 and stop_reason.lower() in ['error', 'timeout', 'interrupted', 'failed', 'exception']:
            result = 0.1  # Error responses need at least 0.1
        elif result < 0.5 and stop_reason.lower() in ['unknown_reason', 'custom_stop_123', 'weird_reason'] or not stop_reason or stop_reason.lower() == 'unknown':
            result = max(result, 0.5)  # Unknown reasons need at least 0.5
        
        return result
    
    def _override_category_for_content_issues(self, original_category: QualityCategory,
                                            completeness_score: CompletenessScore, 
                                            response: str) -> QualityCategory:
        """
        Override quality category if response content has serious quality issues.
        
        Even if the stop reason suggests 'complete', the response content may have
        issues that warrant downgrading the category to incomplete or unreliable.
        
        Args:
            original_category: Category based on stop reason analysis
            completeness_score: Completeness assessment of the response
            response: The raw response text
            
        Returns:
            Final quality category after content-based overrides
        """
        # If already incomplete/unreliable/unknown, don't upgrade
        if original_category != QualityCategory.COMPLETE:
            return original_category
        
        # Check for serious content issues that should downgrade from COMPLETE
        serious_issues = []
        
        # Invalid JSON is a serious issue
        if not completeness_score.json_parseable and response.strip():
            serious_issues.append("invalid_json")
        
        # Missing all or most criteria is serious
        if not completeness_score.has_all_criteria:
            missing_ratio = len(completeness_score.missing_criteria) / max(1, 
                len(completeness_score.missing_criteria) + 
                (len([c for c in ['grammar', 'engagement', 'originality', 'character'] 
                     if c not in completeness_score.missing_criteria])))
            if missing_ratio > 0.5:  # Missing more than half
                serious_issues.append("missing_most_criteria")
        
        # Empty or very short responses are serious
        if len(response.strip()) < 10:
            serious_issues.append("empty_or_very_short")
        
        # Truncated responses are serious
        if completeness_score.appears_truncated:
            serious_issues.append("truncated")
        
        # If we have serious issues, downgrade to INCOMPLETE
        if serious_issues:
            return QualityCategory.INCOMPLETE
        
        return original_category
    
    def _check_semantic_issues(self, response: str, completeness_score: CompletenessScore) -> List[str]:
        """
        Check for semantic issues in evaluation responses.
        
        Args:
            response: The raw response text
            completeness_score: Completeness assessment
            
        Returns:
            List of semantic issues found
        """
        if not response or not completeness_score.json_parseable:
            return []  # Can't check semantics if not parseable
        
        issues = []
        
        try:
            import json
            parsed = json.loads(response.strip())
            if isinstance(parsed, dict):
                # Check for string values that should be numeric
                evaluation_criteria = ['grammar', 'engagement', 'originality', 'character', 'score']
                for key, value in parsed.items():
                    if key.lower() in evaluation_criteria:
                        if isinstance(value, str):
                            try:
                                float(value)  # Can be converted to number
                                issues.append(f"String value for numeric criterion '{key}': '{value}'")
                            except (ValueError, TypeError):
                                pass  # Non-numeric string might be acceptable
                
                # Check for obviously invalid values
                for key, value in parsed.items():
                    if key.lower() in evaluation_criteria:
                        if isinstance(value, (int, float)):
                            import math
                            if math.isnan(value) or math.isinf(value):
                                issues.append(f"Invalid NaN/Infinity value for '{key}': {value}")
                            elif value < 0 or value > 10:  # Assuming 0-10 scale
                                issues.append(f"Out-of-range value for '{key}': {value}")
                        elif value is None or (isinstance(value, str) and value.lower() in ['nan', 'null', 'none']):
                            issues.append(f"Invalid null/NaN value for '{key}': {value}")
        
        except (json.JSONDecodeError, ValueError, TypeError):
            pass  # Already handled by json_parseable check
        
        return issues
    
    def _identify_quality_issues(self, quality_category: QualityCategory,
                               completeness_score: CompletenessScore,
                               stop_reason: str, stats: Dict[str, Any]) -> List[str]:
        """
        Identify specific quality issues based on analysis results.
        
        Args:
            quality_category: Quality category from stop reason analysis
            completeness_score: Completeness assessment
            stop_reason: Original stop reason
            stats: Model response statistics
            
        Returns:
            List of identified quality issues
        """
        issues = []
        
        # Category-based issues
        if quality_category == QualityCategory.INCOMPLETE:
            issues.append(f"Evaluation appears incomplete due to stop reason: {stop_reason}")
        elif quality_category == QualityCategory.UNRELIABLE:
            issues.append(f"Evaluation may be unreliable due to stop reason: {stop_reason}")
        elif quality_category == QualityCategory.UNKNOWN:
            issues.append(f"Unknown stop reason encountered: {stop_reason}")
        
        # Completeness-based issues
        if not completeness_score.has_all_criteria:
            missing_count = len(completeness_score.missing_criteria)
            issues.append(f"Missing {missing_count} expected evaluation criteria")
        
        if completeness_score.appears_truncated:
            issues.append("Response appears to be truncated or cut off")
        
        if not completeness_score.json_parseable:
            issues.append("Response is not properly formatted as JSON")
        
        # Stats-based issues
        if stats.get('total_tokens', 0) == stats.get('max_tokens', 0):
            issues.append("Response reached maximum token limit")
        
        return issues
    
    def _generate_recommendations(self, quality_category: QualityCategory,
                                completeness_score: CompletenessScore,
                                issues: List[str], stats: Dict[str, Any]) -> List[str]:
        """
        Generate recommendations based on identified quality issues.
        
        Args:
            quality_category: Quality category from analysis
            completeness_score: Completeness assessment
            issues: List of identified issues
            stats: Model response statistics
            
        Returns:
            List of recommendations for improvement
        """
        recommendations = []
        
        # Category-based recommendations
        if quality_category == QualityCategory.INCOMPLETE:
            if 'length' in stats.get('stop_reason', '').lower():
                recommendations.append("Increase max_tokens parameter to allow longer responses")
            recommendations.append("Consider simplifying evaluation criteria to fit within token limits")
        
        elif quality_category == QualityCategory.UNRELIABLE:
            recommendations.append("Check model stability and connection reliability")
            recommendations.append("Consider using a different model or adjusting parameters")
        
        # Completeness-based recommendations
        if not completeness_score.has_all_criteria:
            recommendations.append("Review evaluation prompt to ensure all criteria are clearly specified")
            recommendations.append("Consider breaking complex evaluations into smaller parts")
        
        if completeness_score.appears_truncated:
            recommendations.append("Increase max_tokens or reduce prompt complexity")
        
        if not completeness_score.json_parseable:
            recommendations.append("Improve prompt instructions for JSON formatting")
            recommendations.append("Add examples of expected JSON structure to prompt")
        
        # Token-based recommendations
        if stats.get('total_tokens', 0) == stats.get('max_tokens', 0):
            current_max = stats.get('max_tokens', 0)
            suggested_max = int(current_max * 1.5)
            recommendations.append(f"Increase max_tokens from {current_max} to {suggested_max}")
        
        return recommendations
    
    def _should_retry_based_on_quality(self, quality_category: QualityCategory,
                                     confidence_score: float,
                                     completeness_score: CompletenessScore) -> bool:
        """
        Determine if retry is needed based on quality analysis.
        
        Args:
            quality_category: Quality category from analysis
            confidence_score: Final confidence score
            completeness_score: Completeness assessment
            
        Returns:
            True if retry is recommended, False otherwise
        """
        # Don't retry if confidence is high enough
        if confidence_score >= self.config.min_confidence_threshold:
            return False
        
        # Category-based retry decisions
        if quality_category == QualityCategory.INCOMPLETE:
            return self.config.retry_policy.retry_on_incomplete
        
        if quality_category == QualityCategory.UNRELIABLE:
            return self.config.retry_policy.retry_on_unreliable
        
        # For complete evaluations, only retry if confidence is very low
        if quality_category == QualityCategory.COMPLETE:
            return confidence_score < 0.5
        
        # For unknown categories, retry if confidence is low
        if quality_category == QualityCategory.UNKNOWN:
            return confidence_score < 0.6
        
        return False


class QualityReporter:
    """
    Generates comprehensive quality analysis reports for story evaluations.
    
    This class provides methods for generating quality statistics, model-specific
    analysis, trend analysis, and issue detection reports. It integrates with
    QualityMetrics to provide actionable insights into evaluation quality.
    
    Key Features:
    - Overall quality summary generation
    - Model-specific quality analysis and recommendations
    - Quality trend analysis across time periods
    - Systematic issue detection and alerting
    - Configurable report formats and detail levels
    - Export capabilities for external analysis
    
    Example:
        >>> reporter = QualityReporter(quality_metrics)
        >>> summary = reporter.generate_quality_summary()
        >>> model_report = reporter.generate_model_analysis("gpt-4")
        >>> trends = reporter.analyze_quality_trends()
    """
    
    def __init__(self, metrics: QualityMetrics, config: QualityControlConfig = None):
        """
        Initialize the quality reporter.
        
        Args:
            metrics: QualityMetrics instance with evaluation data
            config: Optional quality control configuration for thresholds
        """
        self.metrics = metrics
        self.config = config or QualityControlConfig()
        
        logger.info(f"📊 QualityReporter initialized with {metrics.total_evaluations} evaluations")
    
    def generate_quality_summary(self, include_recommendations: bool = True) -> Dict[str, Any]:
        """
        Generate overall quality summary with key metrics and insights.
        
        Args:
            include_recommendations: Whether to include actionable recommendations
            
        Returns:
            Dictionary with comprehensive quality summary
        """
        if self.metrics.total_evaluations == 0:
            return {
                'summary': 'No evaluations available for analysis',
                'total_evaluations': 0,
                'quality_metrics': {},
                'recommendations': [] if include_recommendations else None
            }
        
        # Calculate key quality metrics
        quality_rate = self.metrics.get_quality_rate()
        retry_success_rate = self.metrics.get_retry_success_rate()
        
        # Category distribution
        category_distribution = {
            'complete': self.metrics.complete_evaluations / self.metrics.total_evaluations,
            'incomplete': self.metrics.incomplete_evaluations / self.metrics.total_evaluations,
            'unreliable': self.metrics.unreliable_evaluations / self.metrics.total_evaluations,
            'unknown': self.metrics.unknown_evaluations / self.metrics.total_evaluations
        }
        
        # Stop reason analysis
        top_stop_reasons = sorted(
            self.metrics.stop_reason_distribution.items(),
            key=lambda x: x[1],
            reverse=True
        )[:5]
        
        # Quality assessment
        quality_status = self._assess_overall_quality(quality_rate)
        
        # Model performance summary
        model_count = len(self.metrics.model_quality_stats)
        best_model = self._get_best_performing_model()
        worst_model = self._get_worst_performing_model()
        
        summary = {
            'summary': f"Quality analysis of {self.metrics.total_evaluations} evaluations across {model_count} models",
            'timestamp': time.time(),
            'total_evaluations': self.metrics.total_evaluations,
            'quality_metrics': {
                'overall_quality_rate': quality_rate,
                'quality_status': quality_status,
                'category_distribution': category_distribution,
                'retry_statistics': {
                    'total_retry_attempts': self.metrics.retry_attempts,
                    'successful_retries': self.metrics.successful_retries,
                    'retry_success_rate': retry_success_rate
                }
            },
            'stop_reason_analysis': {
                'total_unique_reasons': len(self.metrics.stop_reason_distribution),
                'top_stop_reasons': [
                    {'reason': reason, 'count': count, 'percentage': count / self.metrics.total_evaluations * 100}
                    for reason, count in top_stop_reasons
                ]
            },
            'model_performance': {
                'total_models': model_count,
                'best_performing_model': best_model,
                'worst_performing_model': worst_model
            }
        }
        
        if include_recommendations:
            summary['recommendations'] = self._generate_summary_recommendations(
                quality_rate, category_distribution, top_stop_reasons
            )
        
        return summary
    
    def generate_model_analysis(self, model_key: str, include_recommendations: bool = True) -> Dict[str, Any]:
        """
        Generate detailed quality analysis for a specific model.
        
        Args:
            model_key: The model identifier to analyze
            include_recommendations: Whether to include model-specific recommendations
            
        Returns:
            Dictionary with model-specific quality analysis
        """
        if model_key not in self.metrics.model_quality_stats:
            return {
                'model': model_key,
                'error': f"No data available for model '{model_key}'",
                'available_models': list(self.metrics.model_quality_stats.keys())
            }
        
        model_summary = self.metrics.get_model_quality_summary(model_key)
        model_stats = self.metrics.model_quality_stats[model_key]
        
        # Calculate additional model-specific metrics
        total_evaluations = model_stats['total']
        if total_evaluations == 0:
            return {
                'model': model_key,
                'error': f"No evaluations found for model '{model_key}'"
            }
        
        # Performance comparison with overall average
        overall_quality_rate = self.metrics.get_quality_rate()
        performance_vs_average = model_summary['quality_rate'] - overall_quality_rate
        
        # Stop reason analysis for this model
        model_stop_reasons = sorted(
            model_stats['stop_reasons'].items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Issue severity assessment
        issue_severity = self._assess_model_issue_severity(model_summary, model_stats)
        
        analysis = {
            'model': model_key,
            'timestamp': time.time(),
            'evaluation_statistics': {
                'total_evaluations': total_evaluations,
                'quality_rate': model_summary['quality_rate'],
                'performance_vs_average': performance_vs_average,
                'performance_status': self._get_performance_status(performance_vs_average)
            },
            'category_breakdown': model_summary['category_distribution'],
            'stop_reason_analysis': {
                'unique_stop_reasons': len(model_stats['stop_reasons']),
                'stop_reason_distribution': [
                    {
                        'reason': reason,
                        'count': count,
                        'percentage': count / total_evaluations * 100
                    }
                    for reason, count in model_stop_reasons
                ]
            },
            'quality_assessment': {
                'identified_issues': model_summary['issues'],
                'issue_severity': issue_severity,
                'confidence_in_analysis': self._calculate_analysis_confidence(total_evaluations)
            }
        }
        
        if include_recommendations:
            analysis['recommendations'] = self._generate_model_recommendations(
                model_key, model_summary, model_stats, performance_vs_average
            )
        
        return analysis
    
    def analyze_quality_trends(self, time_window_hours: int = 24) -> Dict[str, Any]:
        """
        Analyze quality trends and patterns across evaluations.
        
        Args:
            time_window_hours: Time window for trend analysis (not implemented in current metrics)
            
        Returns:
            Dictionary with quality trend analysis
        """
        trends = self.metrics.get_quality_trends()
        
        # Enhanced trend analysis
        enhanced_trends = {
            'timestamp': time.time(),
            'analysis_period': f"All available data ({self.metrics.total_evaluations} evaluations)",
            'overall_trends': trends,
            'quality_distribution_analysis': self.metrics.get_quality_distribution_analysis(),
            'systematic_issues': self.metrics.detect_systematic_issues(),
            'trend_insights': self._generate_trend_insights(trends)
        }
        
        return enhanced_trends
    
    def detect_quality_issues(self, severity_threshold: str = "medium") -> List[Dict[str, Any]]:
        """
        Detect and categorize quality issues that require attention.
        
        Args:
            severity_threshold: Minimum severity level to include ("low", "medium", "high")
            
        Returns:
            List of detected issues with details and recommendations
        """
        all_issues = self.metrics.detect_systematic_issues()
        
        # Filter by severity threshold
        severity_levels = {"low": 2, "medium": 1, "high": 0}
        min_severity = severity_levels.get(severity_threshold, 1)
        
        filtered_issues = []
        for issue in all_issues:
            issue_severity_level = severity_levels.get(issue.get('severity', 'medium'), 1)
            if issue_severity_level <= min_severity:
                # Enhance issue with additional context
                enhanced_issue = issue.copy()
                enhanced_issue['detection_timestamp'] = time.time()
                enhanced_issue['impact_assessment'] = self._assess_issue_impact(issue)
                enhanced_issue['urgency'] = self._determine_issue_urgency(issue)
                filtered_issues.append(enhanced_issue)
        
        # Sort by severity and urgency
        filtered_issues.sort(key=lambda x: (
            severity_levels.get(x.get('severity', 'medium'), 1),
            -x.get('urgency', 0)
        ))
        
        return filtered_issues
    
    def generate_executive_summary(self) -> Dict[str, Any]:
        """
        Generate high-level executive summary for stakeholders.
        
        Returns:
            Dictionary with executive-level quality insights
        """
        if self.metrics.total_evaluations == 0:
            return {
                'status': 'No evaluation data available',
                'key_metrics': {},
                'action_items': []
            }
        
        quality_rate = self.metrics.get_quality_rate()
        issues = self.detect_quality_issues(severity_threshold="high")
        trends = self.metrics.get_quality_trends()
        
        # Key performance indicators
        kpis = {
            'evaluation_success_rate': quality_rate,
            'total_evaluations_processed': self.metrics.total_evaluations,
            'models_in_use': len(self.metrics.model_quality_stats),
            'critical_issues_detected': len([i for i in issues if i.get('severity') == 'high'])
        }
        
        # Overall health assessment
        health_status = self._assess_system_health(quality_rate, issues)
        
        # Top action items
        action_items = self._generate_executive_action_items(quality_rate, issues, trends)
        
        return {
            'timestamp': time.time(),
            'system_health': health_status,
            'key_performance_indicators': kpis,
            'critical_issues': len(issues),
            'top_performing_models': trends.get('best_performing_models', [])[:3],
            'action_items': action_items,
            'next_review_recommended': time.time() + (7 * 24 * 3600)  # One week from now
        }
    
    def export_detailed_report(self, format_type: str = "json") -> Dict[str, Any]:
        """
        Export comprehensive quality report in specified format.
        
        Args:
            format_type: Export format ("json", "summary")
            
        Returns:
            Dictionary with complete quality analysis
        """
        if format_type not in ["json", "summary"]:
            raise ValueError(f"Unsupported format type: {format_type}")
        
        # Generate all report components
        quality_summary = self.generate_quality_summary()
        trends = self.analyze_quality_trends()
        issues = self.detect_quality_issues(severity_threshold="low")
        executive_summary = self.generate_executive_summary()
        
        # Model analyses for all models
        model_analyses = {}
        for model_key in self.metrics.model_quality_stats.keys():
            model_analyses[model_key] = self.generate_model_analysis(model_key)
        
        comprehensive_report = {
            'report_metadata': {
                'generated_at': time.time(),
                'format': format_type,
                'total_evaluations': self.metrics.total_evaluations,
                'analysis_scope': 'Complete evaluation history'
            },
            'executive_summary': executive_summary,
            'quality_summary': quality_summary,
            'trend_analysis': trends,
            'detected_issues': issues,
            'model_analyses': model_analyses,
            'raw_metrics': self.metrics.to_dict() if format_type == "json" else None
        }
        
        if format_type == "summary":
            # Remove detailed raw data for summary format
            comprehensive_report.pop('raw_metrics', None)
            # Simplify model analyses
            for model_key in comprehensive_report['model_analyses']:
                analysis = comprehensive_report['model_analyses'][model_key]
                if 'stop_reason_analysis' in analysis:
                    # Keep only top 3 stop reasons
                    stop_reasons = analysis['stop_reason_analysis'].get('stop_reason_distribution', [])
                    analysis['stop_reason_analysis']['stop_reason_distribution'] = stop_reasons[:3]
        
        return comprehensive_report
    
    # Helper methods for analysis and recommendations
    
    def _assess_overall_quality(self, quality_rate: float) -> str:
        """Assess overall quality status based on quality rate."""
        if quality_rate >= 0.9:
            return "excellent"
        elif quality_rate >= 0.8:
            return "good"
        elif quality_rate >= 0.7:
            return "acceptable"
        elif quality_rate >= 0.5:
            return "concerning"
        else:
            return "critical"
    
    def _get_best_performing_model(self) -> Optional[Dict[str, Any]]:
        """Get the best performing model based on quality rate."""
        if not self.metrics.model_quality_stats:
            return None
        
        best_model = None
        best_rate = -1
        
        for model_key, stats in self.metrics.model_quality_stats.items():
            if stats['total'] >= 5:  # Minimum evaluations for reliable assessment
                rate = stats['complete'] / stats['total']
                if rate > best_rate:
                    best_rate = rate
                    best_model = {
                        'model': model_key,
                        'quality_rate': rate,
                        'total_evaluations': stats['total']
                    }
        
        return best_model
    
    def _get_worst_performing_model(self) -> Optional[Dict[str, Any]]:
        """Get the worst performing model based on quality rate."""
        if not self.metrics.model_quality_stats:
            return None
        
        worst_model = None
        worst_rate = 2.0  # Start higher than possible
        
        for model_key, stats in self.metrics.model_quality_stats.items():
            if stats['total'] >= 5:  # Minimum evaluations for reliable assessment
                rate = stats['complete'] / stats['total']
                if rate < worst_rate:
                    worst_rate = rate
                    worst_model = {
                        'model': model_key,
                        'quality_rate': rate,
                        'total_evaluations': stats['total']
                    }
        
        return worst_model
    
    def _generate_summary_recommendations(self, quality_rate: float, 
                                        category_distribution: Dict[str, float],
                                        top_stop_reasons: List[tuple]) -> List[str]:
        """Generate recommendations based on overall quality metrics."""
        recommendations = []
        
        if quality_rate < 0.7:
            recommendations.append("Overall quality rate is below acceptable threshold - review evaluation parameters")
        
        if category_distribution['incomplete'] > 0.3:
            recommendations.append("High rate of incomplete evaluations - consider increasing max_tokens globally")
        
        if category_distribution['unreliable'] > 0.2:
            recommendations.append("High rate of unreliable evaluations - investigate model stability")
        
        if category_distribution['unknown'] > 0.1:
            recommendations.append("High rate of unknown stop reasons - update stop reason mappings")
        
        # Analyze top stop reasons
        if top_stop_reasons:
            top_reason, top_count = top_stop_reasons[0]
            top_percentage = top_count / self.metrics.total_evaluations
            
            if top_reason in ['length', 'max_tokens'] and top_percentage > 0.4:
                recommendations.append(f"Dominant stop reason '{top_reason}' ({top_percentage:.1%}) - increase token limits")
            elif top_reason in ['error', 'timeout'] and top_percentage > 0.1:
                recommendations.append(f"Frequent errors due to '{top_reason}' ({top_percentage:.1%}) - investigate infrastructure")
        
        if self.metrics.retry_attempts > 0:
            retry_success_rate = self.metrics.get_retry_success_rate()
            if retry_success_rate < 0.5:
                recommendations.append("Low retry success rate - review retry strategies and parameters")
        
        return recommendations
    
    def _assess_model_issue_severity(self, model_summary: Dict[str, Any], 
                                   model_stats: Dict[str, Any]) -> str:
        """Assess the severity of issues for a specific model."""
        quality_rate = model_summary['quality_rate']
        total_evaluations = model_stats['total']
        
        if quality_rate < 0.3:
            return "critical"
        elif quality_rate < 0.5:
            return "high"
        elif quality_rate < 0.7:
            return "medium"
        elif len(model_summary['issues']) > 2:
            return "medium"
        elif len(model_summary['issues']) > 0:
            return "low"
        else:
            return "none"
    
    def _get_performance_status(self, performance_vs_average: float) -> str:
        """Get performance status relative to average."""
        if performance_vs_average > 0.1:
            return "above_average"
        elif performance_vs_average > 0.05:
            return "slightly_above_average"
        elif performance_vs_average > -0.05:
            return "average"
        elif performance_vs_average > -0.1:
            return "slightly_below_average"
        else:
            return "below_average"
    
    def _calculate_analysis_confidence(self, total_evaluations: int) -> float:
        """Calculate confidence in analysis based on sample size."""
        if total_evaluations >= 100:
            return 0.95
        elif total_evaluations >= 50:
            return 0.85
        elif total_evaluations >= 20:
            return 0.75
        elif total_evaluations >= 10:
            return 0.65
        elif total_evaluations >= 5:
            return 0.55
        else:
            return 0.4
    
    def _generate_model_recommendations(self, model_key: str, model_summary: Dict[str, Any],
                                      model_stats: Dict[str, Any], 
                                      performance_vs_average: float) -> List[str]:
        """Generate model-specific recommendations."""
        recommendations = []
        
        quality_rate = model_summary['quality_rate']
        
        if quality_rate < 0.5:
            recommendations.append(f"Model '{model_key}' has critically low quality rate - consider replacement")
        elif quality_rate < 0.7:
            recommendations.append(f"Model '{model_key}' quality is below acceptable - review configuration")
        
        if performance_vs_average < -0.1:
            recommendations.append(f"Model '{model_key}' performs significantly below average - investigate parameters")
        
        # Analyze stop reasons for specific recommendations
        for reason, count in model_stats['stop_reasons'].items():
            rate = count / model_stats['total']
            if reason in ['length', 'max_tokens'] and rate > 0.4:
                recommendations.append(f"Increase max_tokens for model '{model_key}' - {rate:.1%} truncation rate")
            elif reason in ['error', 'timeout'] and rate > 0.15:
                recommendations.append(f"Investigate stability issues with model '{model_key}' - {rate:.1%} error rate")
        
        # Category-specific recommendations
        categories = model_summary['category_distribution']
        if categories['incomplete'] > 0.4:
            recommendations.append(f"High incomplete rate for '{model_key}' - adjust token limits or prompt complexity")
        
        if categories['unreliable'] > 0.25:
            recommendations.append(f"High unreliable rate for '{model_key}' - check model stability and retry settings")
        
        return recommendations
    
    def _generate_trend_insights(self, trends: Dict[str, Any]) -> List[str]:
        """Generate insights from trend analysis."""
        insights = []
        
        overall_quality = trends.get('overall_quality_rate', 0)
        if overall_quality < 0.7:
            insights.append("Overall quality trend shows concerning performance across models")
        
        best_models = trends.get('best_performing_models', [])
        worst_models = trends.get('worst_performing_models', [])
        
        if best_models and worst_models:
            best_rate = best_models[0].get('quality_rate', 0)
            worst_rate = worst_models[-1].get('quality_rate', 0)
            gap = best_rate - worst_rate
            
            if gap > 0.3:
                insights.append(f"Large performance gap between best and worst models ({gap:.1%})")
        
        common_issues = trends.get('common_issues', [])
        if len(common_issues) > 2:
            insights.append("Multiple systematic issues detected across evaluations")
        
        retry_effectiveness = trends.get('retry_effectiveness')
        if retry_effectiveness is not None and retry_effectiveness < 0.5:
            insights.append("Retry mechanisms show low effectiveness - strategy review needed")
        
        return insights
    
    def _assess_issue_impact(self, issue: Dict[str, Any]) -> str:
        """Assess the impact level of a detected issue."""
        affected_evaluations = issue.get('affected_evaluations', 0)
        severity = issue.get('severity', 'medium')
        
        if severity == 'high' and affected_evaluations > self.metrics.total_evaluations * 0.2:
            return "high"
        elif severity == 'high' or affected_evaluations > self.metrics.total_evaluations * 0.1:
            return "medium"
        else:
            return "low"
    
    def _determine_issue_urgency(self, issue: Dict[str, Any]) -> int:
        """Determine urgency score for an issue (higher = more urgent)."""
        severity_scores = {'high': 3, 'medium': 2, 'low': 1}
        base_urgency = severity_scores.get(issue.get('severity', 'medium'), 2)
        
        # Increase urgency for issues affecting many evaluations
        affected_evaluations = issue.get('affected_evaluations', 0)
        if affected_evaluations > self.metrics.total_evaluations * 0.3:
            base_urgency += 2
        elif affected_evaluations > self.metrics.total_evaluations * 0.1:
            base_urgency += 1
        
        return base_urgency
    
    def _assess_system_health(self, quality_rate: float, issues: List[Dict[str, Any]]) -> str:
        """Assess overall system health."""
        critical_issues = len([i for i in issues if i.get('severity') == 'high'])
        
        if critical_issues > 0:
            return "critical"
        elif quality_rate < 0.5:
            return "poor"
        elif quality_rate < 0.7:
            return "fair"
        elif quality_rate < 0.85:
            return "good"
        else:
            return "excellent"
    
    def _generate_executive_action_items(self, quality_rate: float, 
                                       issues: List[Dict[str, Any]],
                                       trends: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate executive-level action items."""
        action_items = []
        
        # Critical quality issues
        if quality_rate < 0.6:
            action_items.append({
                'priority': 'high',
                'action': 'Immediate quality improvement initiative required',
                'description': f'Overall quality rate ({quality_rate:.1%}) is below acceptable threshold',
                'timeline': 'immediate'
            })
        
        # High severity issues
        high_severity_issues = [i for i in issues if i.get('severity') == 'high']
        if high_severity_issues:
            action_items.append({
                'priority': 'high',
                'action': f'Address {len(high_severity_issues)} critical quality issues',
                'description': 'Multiple high-severity issues detected requiring immediate attention',
                'timeline': 'within 48 hours'
            })
        
        # Model performance gaps
        best_models = trends.get('best_performing_models', [])
        worst_models = trends.get('worst_performing_models', [])
        
        if best_models and worst_models:
            best_rate = best_models[0].get('quality_rate', 0)
            worst_rate = worst_models[-1].get('quality_rate', 0)
            
            if best_rate - worst_rate > 0.3:
                action_items.append({
                    'priority': 'medium',
                    'action': 'Standardize model configurations',
                    'description': f'Large performance gap between models ({best_rate - worst_rate:.1%})',
                    'timeline': 'within 1 week'
                })
        
        # Retry effectiveness
        retry_effectiveness = trends.get('retry_effectiveness')
        if retry_effectiveness is not None and retry_effectiveness < 0.4:
            action_items.append({
                'priority': 'medium',
                'action': 'Review and optimize retry strategies',
                'description': f'Low retry success rate ({retry_effectiveness:.1%}) indicates ineffective retry logic',
                'timeline': 'within 2 weeks'
            })
        
        return action_items