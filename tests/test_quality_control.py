"""
Unit tests for quality control data structures and functionality.
"""

import pytest
from pipeline.quality_control import (
    QualityCategory,
    QualityResult,
    RetryPolicy,
    QualityControlConfig,
    QualityMetrics,
    CompletenessScore,
    StopReasonAnalyzer,
    RetryStrategy,
    RetryManager,
    QualityReporter
)


class TestQualityCategory:
    """Test QualityCategory enum."""
    
    def test_quality_category_values(self):
        """Test that quality category enum has expected values."""
        assert QualityCategory.COMPLETE.value == "complete"
        assert QualityCategory.INCOMPLETE.value == "incomplete"
        assert QualityCategory.UNRELIABLE.value == "unreliable"
        assert QualityCategory.UNKNOWN.value == "unknown"


class TestQualityResult:
    """Test QualityResult dataclass."""
    
    def test_quality_result_creation(self):
        """Test creating a valid quality result."""
        result = QualityResult(
            category=QualityCategory.COMPLETE,
            stop_reason="eos",
            confidence_score=0.9,
            issues=["minor issue"],
            recommendations=["suggestion"],
            should_retry=False,
            metadata={"test": "data"}
        )
        
        assert result.category == QualityCategory.COMPLETE
        assert result.stop_reason == "eos"
        assert result.confidence_score == 0.9
        assert result.issues == ["minor issue"]
        assert result.recommendations == ["suggestion"]
        assert result.should_retry is False
        assert result.metadata == {"test": "data"}
    
    def test_quality_result_defaults(self):
        """Test quality result with default values."""
        result = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason="length",
            confidence_score=0.8
        )
        
        assert result.issues == []
        assert result.recommendations == []
        assert result.should_retry is False
        assert result.metadata == {}
    
    def test_quality_result_validation_confidence_score(self):
        """Test validation of confidence score."""
        # Valid confidence scores
        QualityResult(QualityCategory.COMPLETE, "eos", 0.0)
        QualityResult(QualityCategory.COMPLETE, "eos", 0.5)
        QualityResult(QualityCategory.COMPLETE, "eos", 1.0)
        
        # Invalid confidence scores
        with pytest.raises(ValueError, match="Confidence score must be between 0.0 and 1.0"):
            QualityResult(QualityCategory.COMPLETE, "eos", -0.1)
        
        with pytest.raises(ValueError, match="Confidence score must be between 0.0 and 1.0"):
            QualityResult(QualityCategory.COMPLETE, "eos", 1.1)
    
    def test_quality_result_validation_category(self):
        """Test validation of category type."""
        with pytest.raises(ValueError, match="Category must be a QualityCategory enum"):
            QualityResult("invalid", "eos", 0.8)
    
    def test_quality_result_to_dict(self):
        """Test converting quality result to dictionary."""
        result = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason="length",
            confidence_score=0.7,
            issues=["truncated"],
            recommendations=["increase tokens"],
            should_retry=True,
            metadata={"tokens": 1000}
        )
        
        expected = {
            'category': 'incomplete',
            'stop_reason': 'length',
            'confidence_score': 0.7,
            'issues': ['truncated'],
            'recommendations': ['increase tokens'],
            'should_retry': True,
            'metadata': {'tokens': 1000}
        }
        
        assert result.to_dict() == expected
    
    def test_quality_result_from_dict(self):
        """Test creating quality result from dictionary."""
        data = {
            'category': 'unreliable',
            'stop_reason': 'error',
            'confidence_score': 0.9,
            'issues': ['model error'],
            'recommendations': ['retry'],
            'should_retry': True,
            'metadata': {'error_type': 'timeout'}
        }
        
        result = QualityResult.from_dict(data)
        
        assert result.category == QualityCategory.UNRELIABLE
        assert result.stop_reason == "error"
        assert result.confidence_score == 0.9
        assert result.issues == ["model error"]
        assert result.recommendations == ["retry"]
        assert result.should_retry is True
        assert result.metadata == {"error_type": "timeout"}
    
    def test_quality_result_from_dict_minimal(self):
        """Test creating quality result from minimal dictionary."""
        data = {
            'category': 'complete',
            'stop_reason': 'eos',
            'confidence_score': 0.8
        }
        
        result = QualityResult.from_dict(data)
        
        assert result.category == QualityCategory.COMPLETE
        assert result.stop_reason == "eos"
        assert result.confidence_score == 0.8
        assert result.issues == []
        assert result.recommendations == []
        assert result.should_retry is False
        assert result.metadata == {}


class TestRetryPolicy:
    """Test RetryPolicy dataclass."""
    
    def test_retry_policy_defaults(self):
        """Test retry policy with default values."""
        policy = RetryPolicy()
        
        assert policy.max_retries == 2
        assert policy.retry_on_incomplete is True
        assert policy.retry_on_unreliable is True
        assert policy.retry_with_increased_tokens is True
        assert policy.token_increase_factor == 1.5
        assert policy.retry_delay == 1.0
        assert policy.temperature_adjustment == -0.1
    
    def test_retry_policy_custom_values(self):
        """Test retry policy with custom values."""
        policy = RetryPolicy(
            max_retries=3,
            retry_on_incomplete=False,
            retry_on_unreliable=True,
            retry_with_increased_tokens=False,
            token_increase_factor=2.0,
            retry_delay=0.5,
            temperature_adjustment=-0.2
        )
        
        assert policy.max_retries == 3
        assert policy.retry_on_incomplete is False
        assert policy.retry_on_unreliable is True
        assert policy.retry_with_increased_tokens is False
        assert policy.token_increase_factor == 2.0
        assert policy.retry_delay == 0.5
        assert policy.temperature_adjustment == -0.2
    
    def test_retry_policy_validation(self):
        """Test retry policy validation."""
        # Valid values
        RetryPolicy(max_retries=0)
        RetryPolicy(token_increase_factor=0.1)
        RetryPolicy(retry_delay=0.0)
        
        # Invalid values
        with pytest.raises(ValueError, match="max_retries must be non-negative"):
            RetryPolicy(max_retries=-1)
        
        with pytest.raises(ValueError, match="token_increase_factor must be positive"):
            RetryPolicy(token_increase_factor=0)
        
        with pytest.raises(ValueError, match="token_increase_factor must be positive"):
            RetryPolicy(token_increase_factor=-1)
        
        with pytest.raises(ValueError, match="retry_delay must be non-negative"):
            RetryPolicy(retry_delay=-1)
    
    def test_retry_policy_to_dict(self):
        """Test converting retry policy to dictionary."""
        policy = RetryPolicy(
            max_retries=1,
            retry_on_incomplete=False,
            token_increase_factor=2.0
        )
        
        expected = {
            'max_retries': 1,
            'retry_on_incomplete': False,
            'retry_on_unreliable': True,
            'retry_with_increased_tokens': True,
            'token_increase_factor': 2.0,
            'retry_delay': 1.0,
            'temperature_adjustment': -0.1
        }
        
        assert policy.to_dict() == expected


class TestQualityControlConfig:
    """Test QualityControlConfig dataclass."""
    
    def test_quality_control_config_defaults(self):
        """Test quality control config with default values."""
        config = QualityControlConfig()
        
        assert config.enabled is True
        assert config.auto_adjust_parameters is False
        assert config.quality_reporting is True
        assert config.min_confidence_threshold == 0.7
        assert isinstance(config.retry_policy, RetryPolicy)
        
        # Check default thresholds
        expected_thresholds = {
            'length': 0.8,
            'max_tokens': 0.8,
            'error': 0.9,
            'timeout': 0.9,
            'interrupted': 0.8,
            'stop': 0.1,
            'eos': 0.1,
            'end_of_text': 0.1
        }
        assert config.stop_reason_thresholds == expected_thresholds
    
    def test_quality_control_config_custom_values(self):
        """Test quality control config with custom values."""
        custom_thresholds = {'error': 0.95, 'length': 0.7}
        custom_retry_policy = RetryPolicy(max_retries=1)
        
        config = QualityControlConfig(
            enabled=False,
            stop_reason_thresholds=custom_thresholds,
            retry_policy=custom_retry_policy,
            auto_adjust_parameters=True,
            quality_reporting=False,
            min_confidence_threshold=0.8
        )
        
        assert config.enabled is False
        assert config.stop_reason_thresholds == custom_thresholds
        assert config.retry_policy == custom_retry_policy
        assert config.auto_adjust_parameters is True
        assert config.quality_reporting is False
        assert config.min_confidence_threshold == 0.8
    
    def test_quality_control_config_validation(self):
        """Test quality control config validation."""
        # Valid confidence thresholds
        QualityControlConfig(min_confidence_threshold=0.0)
        QualityControlConfig(min_confidence_threshold=0.5)
        QualityControlConfig(min_confidence_threshold=1.0)
        
        # Invalid confidence thresholds
        with pytest.raises(ValueError, match="min_confidence_threshold must be between 0.0 and 1.0"):
            QualityControlConfig(min_confidence_threshold=-0.1)
        
        with pytest.raises(ValueError, match="min_confidence_threshold must be between 0.0 and 1.0"):
            QualityControlConfig(min_confidence_threshold=1.1)
        
        # Invalid stop reason thresholds
        with pytest.raises(ValueError, match="Threshold for 'error' must be between 0.0 and 1.0"):
            QualityControlConfig(stop_reason_thresholds={'error': -0.1})
        
        with pytest.raises(ValueError, match="Threshold for 'length' must be between 0.0 and 1.0"):
            QualityControlConfig(stop_reason_thresholds={'length': 1.1})
    
    def test_quality_control_config_to_dict(self):
        """Test converting quality control config to dictionary."""
        config = QualityControlConfig(
            enabled=False,
            stop_reason_thresholds={'error': 0.8},
            auto_adjust_parameters=True
        )
        
        result = config.to_dict()
        
        assert result['enabled'] is False
        assert result['stop_reason_thresholds'] == {'error': 0.8}
        assert result['auto_adjust_parameters'] is True
        assert 'retry_policy' in result
        assert isinstance(result['retry_policy'], dict)
    
    def test_quality_control_config_from_dict(self):
        """Test creating quality control config from dictionary."""
        data = {
            'enabled': False,
            'stop_reason_thresholds': {'error': 0.95},
            'retry_policy': {'max_retries': 1, 'retry_on_incomplete': False},
            'auto_adjust_parameters': True,
            'quality_reporting': False,
            'min_confidence_threshold': 0.8
        }
        
        config = QualityControlConfig.from_dict(data)
        
        assert config.enabled is False
        assert config.stop_reason_thresholds == {'error': 0.95}
        assert config.retry_policy.max_retries == 1
        assert config.retry_policy.retry_on_incomplete is False
        assert config.auto_adjust_parameters is True
        assert config.quality_reporting is False
        assert config.min_confidence_threshold == 0.8
    
    def test_quality_control_config_from_dict_minimal(self):
        """Test creating quality control config from minimal dictionary."""
        data = {'enabled': False}
        
        config = QualityControlConfig.from_dict(data)
        
        assert config.enabled is False
        assert config.auto_adjust_parameters is False  # Default
        assert isinstance(config.retry_policy, RetryPolicy)  # Default


class TestQualityMetrics:
    """Test QualityMetrics dataclass."""
    
    def test_quality_metrics_defaults(self):
        """Test quality metrics with default values."""
        metrics = QualityMetrics()
        
        assert metrics.total_evaluations == 0
        assert metrics.complete_evaluations == 0
        assert metrics.incomplete_evaluations == 0
        assert metrics.unreliable_evaluations == 0
        assert metrics.unknown_evaluations == 0
        assert metrics.retry_attempts == 0
        assert metrics.successful_retries == 0
        assert metrics.stop_reason_distribution == {}
        assert metrics.model_quality_stats == {}
    
    def test_record_evaluation_complete(self):
        """Test recording a complete evaluation."""
        metrics = QualityMetrics()
        quality_result = QualityResult(
            category=QualityCategory.COMPLETE,
            stop_reason="eos",
            confidence_score=0.9
        )
        
        metrics.record_evaluation(quality_result, "test-model")
        
        assert metrics.total_evaluations == 1
        assert metrics.complete_evaluations == 1
        assert metrics.incomplete_evaluations == 0
        assert metrics.unreliable_evaluations == 0
        assert metrics.unknown_evaluations == 0
        assert metrics.stop_reason_distribution == {"eos": 1}
        
        # Check model stats
        assert "test-model" in metrics.model_quality_stats
        model_stats = metrics.model_quality_stats["test-model"]
        assert model_stats["total"] == 1
        assert model_stats["complete"] == 1
        assert model_stats["stop_reasons"] == {"eos": 1}
    
    def test_record_evaluation_incomplete(self):
        """Test recording an incomplete evaluation."""
        metrics = QualityMetrics()
        quality_result = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason="length",
            confidence_score=0.8
        )
        
        metrics.record_evaluation(quality_result)
        
        assert metrics.total_evaluations == 1
        assert metrics.complete_evaluations == 0
        assert metrics.incomplete_evaluations == 1
        assert metrics.stop_reason_distribution == {"length": 1}
    
    def test_record_evaluation_unreliable(self):
        """Test recording an unreliable evaluation."""
        metrics = QualityMetrics()
        quality_result = QualityResult(
            category=QualityCategory.UNRELIABLE,
            stop_reason="error",
            confidence_score=0.9
        )
        
        metrics.record_evaluation(quality_result)
        
        assert metrics.total_evaluations == 1
        assert metrics.unreliable_evaluations == 1
        assert metrics.stop_reason_distribution == {"error": 1}
    
    def test_record_evaluation_unknown(self):
        """Test recording an unknown quality evaluation."""
        metrics = QualityMetrics()
        quality_result = QualityResult(
            category=QualityCategory.UNKNOWN,
            stop_reason="unknown_reason",
            confidence_score=0.5
        )
        
        metrics.record_evaluation(quality_result)
        
        assert metrics.total_evaluations == 1
        assert metrics.unknown_evaluations == 1
        assert metrics.stop_reason_distribution == {"unknown_reason": 1}
    
    def test_record_evaluation_no_stop_reason(self):
        """Test recording evaluation with None stop reason."""
        metrics = QualityMetrics()
        quality_result = QualityResult(
            category=QualityCategory.COMPLETE,
            stop_reason=None,
            confidence_score=0.8
        )
        
        metrics.record_evaluation(quality_result)
        
        assert metrics.stop_reason_distribution == {"unknown": 1}
    
    def test_record_retry(self):
        """Test recording retry attempts."""
        metrics = QualityMetrics()
        
        # Record failed retry
        metrics.record_retry(successful=False)
        assert metrics.retry_attempts == 1
        assert metrics.successful_retries == 0
        
        # Record successful retry
        metrics.record_retry(successful=True)
        assert metrics.retry_attempts == 2
        assert metrics.successful_retries == 1
    
    def test_get_quality_rate(self):
        """Test calculating quality rate."""
        metrics = QualityMetrics()
        
        # No evaluations
        assert metrics.get_quality_rate() == 0.0
        
        # Add some evaluations
        complete_result = QualityResult(QualityCategory.COMPLETE, "eos", 0.9)
        incomplete_result = QualityResult(QualityCategory.INCOMPLETE, "length", 0.8)
        
        metrics.record_evaluation(complete_result)
        metrics.record_evaluation(complete_result)
        metrics.record_evaluation(incomplete_result)
        
        # 2 complete out of 3 total = 0.667
        assert abs(metrics.get_quality_rate() - 0.6666666666666666) < 1e-10
    
    def test_get_retry_success_rate(self):
        """Test calculating retry success rate."""
        metrics = QualityMetrics()
        
        # No retries
        assert metrics.get_retry_success_rate() == 0.0
        
        # Add some retries
        metrics.record_retry(successful=False)
        metrics.record_retry(successful=True)
        metrics.record_retry(successful=True)
        
        # 2 successful out of 3 total = 0.667
        assert abs(metrics.get_retry_success_rate() - 0.6666666666666666) < 1e-10
    
    def test_to_dict(self):
        """Test converting quality metrics to dictionary."""
        metrics = QualityMetrics()
        
        # Add some data
        complete_result = QualityResult(QualityCategory.COMPLETE, "eos", 0.9)
        metrics.record_evaluation(complete_result, "test-model")
        metrics.record_retry(successful=True)
        
        result = metrics.to_dict()
        
        expected_keys = [
            'total_evaluations', 'complete_evaluations', 'incomplete_evaluations',
            'unreliable_evaluations', 'unknown_evaluations', 'retry_attempts',
            'successful_retries', 'stop_reason_distribution', 'model_quality_stats',
            'quality_rate', 'retry_success_rate'
        ]
        
        for key in expected_keys:
            assert key in result
        
        assert result['total_evaluations'] == 1
        assert result['complete_evaluations'] == 1
        assert result['retry_attempts'] == 1
        assert result['successful_retries'] == 1
        assert result['quality_rate'] == 1.0
        assert result['retry_success_rate'] == 1.0


class TestCompletenessScore:
    """Test CompletenessScore dataclass."""
    
    def test_completeness_score_creation(self):
        """Test creating a completeness score."""
        score = CompletenessScore(
            has_all_criteria=True,
            missing_criteria=[],
            appears_truncated=False,
            json_parseable=True,
            confidence=0.9
        )
        
        assert score.has_all_criteria is True
        assert score.missing_criteria == []
        assert score.appears_truncated is False
        assert score.json_parseable is True
        assert score.confidence == 0.9
    
    def test_completeness_score_defaults(self):
        """Test completeness score with defaults."""
        score = CompletenessScore(has_all_criteria=False)
        
        assert score.has_all_criteria is False
        assert score.missing_criteria == []
        assert score.appears_truncated is False
        assert score.json_parseable is False
        assert score.confidence == 0.0
    
    def test_completeness_score_validation(self):
        """Test completeness score validation."""
        # Valid confidence values
        CompletenessScore(has_all_criteria=True, confidence=0.0)
        CompletenessScore(has_all_criteria=True, confidence=0.5)
        CompletenessScore(has_all_criteria=True, confidence=1.0)
        
        # Invalid confidence values
        with pytest.raises(ValueError, match="Confidence must be between 0.0 and 1.0"):
            CompletenessScore(has_all_criteria=True, confidence=-0.1)
        
        with pytest.raises(ValueError, match="Confidence must be between 0.0 and 1.0"):
            CompletenessScore(has_all_criteria=True, confidence=1.1)


class TestStopReasonAnalyzer:
    """Test StopReasonAnalyzer class."""
    
    def test_analyzer_initialization(self):
        """Test analyzer initialization with defaults."""
        analyzer = StopReasonAnalyzer()
        
        assert 'complete' in analyzer.quality_categories
        assert 'incomplete' in analyzer.quality_categories
        assert 'unreliable' in analyzer.quality_categories
        assert 'unknown' in analyzer.quality_categories
        
        # Check some expected mappings
        assert 'stop' in analyzer._stop_reason_to_category
        assert analyzer._stop_reason_to_category['stop'] == 'complete'
        assert analyzer._stop_reason_to_category['length'] == 'incomplete'
        assert analyzer._stop_reason_to_category['error'] == 'unreliable'
    
    def test_analyzer_custom_mappings(self):
        """Test analyzer with custom stop reason mappings."""
        custom_mappings = {
            'complete': ['custom_stop'],
            'new_category': ['special_reason']
        }
        
        analyzer = StopReasonAnalyzer(custom_mappings)
        
        # Check that custom mapping was added
        assert 'custom_stop' in analyzer._stop_reason_to_category
        assert analyzer._stop_reason_to_category['custom_stop'] == 'complete'
        
        # Check that new category was added
        assert 'new_category' in analyzer.quality_categories
        assert 'special_reason' in analyzer.quality_categories['new_category']
    
    def test_analyze_stop_reason_complete(self):
        """Test analyzing complete stop reasons."""
        analyzer = StopReasonAnalyzer()
        
        complete_reasons = ['stop', 'eos', 'end_of_text', 'finished', 'success']
        
        for reason in complete_reasons:
            result = analyzer.analyze_stop_reason(reason)
            assert result == QualityCategory.COMPLETE
    
    def test_analyze_stop_reason_incomplete(self):
        """Test analyzing incomplete stop reasons."""
        analyzer = StopReasonAnalyzer()
        
        incomplete_reasons = ['length', 'max_tokens', 'truncated', 'limit']
        
        for reason in incomplete_reasons:
            result = analyzer.analyze_stop_reason(reason)
            assert result == QualityCategory.INCOMPLETE
    
    def test_analyze_stop_reason_unreliable(self):
        """Test analyzing unreliable stop reasons."""
        analyzer = StopReasonAnalyzer()
        
        unreliable_reasons = ['error', 'timeout', 'interrupted', 'failed', 'crash']
        
        for reason in unreliable_reasons:
            result = analyzer.analyze_stop_reason(reason)
            assert result == QualityCategory.UNRELIABLE
    
    def test_analyze_stop_reason_unknown(self):
        """Test analyzing unknown stop reasons."""
        analyzer = StopReasonAnalyzer()
        
        unknown_reasons = ['unknown', 'weird_reason', '', None]
        
        for reason in unknown_reasons:
            result = analyzer.analyze_stop_reason(reason)
            assert result == QualityCategory.UNKNOWN
    
    def test_analyze_stop_reason_case_insensitive(self):
        """Test that stop reason analysis is case insensitive."""
        analyzer = StopReasonAnalyzer()
        
        # Test various cases
        assert analyzer.analyze_stop_reason('STOP') == QualityCategory.COMPLETE
        assert analyzer.analyze_stop_reason('Stop') == QualityCategory.COMPLETE
        assert analyzer.analyze_stop_reason('LENGTH') == QualityCategory.INCOMPLETE
        assert analyzer.analyze_stop_reason('Error') == QualityCategory.UNRELIABLE
    
    def test_analyze_stop_reason_partial_matching(self):
        """Test partial matching for compound stop reasons with word boundaries."""
        analyzer = StopReasonAnalyzer()
        
        # Test that longer patterns (>2 chars) use word boundary matching
        # These should work because the known patterns are embedded as complete words
        assert analyzer.analyze_stop_reason('reached length limit') == QualityCategory.INCOMPLETE  # Contains 'length'
        assert analyzer.analyze_stop_reason('hit the limit') == QualityCategory.INCOMPLETE  # Contains 'limit'
        assert analyzer.analyze_stop_reason('got error condition') == QualityCategory.UNRELIABLE  # Contains 'error'
        assert analyzer.analyze_stop_reason('natural stop now') == QualityCategory.COMPLETE  # Contains 'stop'
        
        # These won't match because they don't contain the patterns as complete words
        assert analyzer.analyze_stop_reason('max_tokens_reached') == QualityCategory.UNKNOWN  # No word boundary match
        assert analyzer.analyze_stop_reason('connection_error_timeout') == QualityCategory.UNKNOWN  # No word boundary match
    
    def test_assess_response_completeness_empty_response(self):
        """Test completeness assessment with empty response."""
        analyzer = StopReasonAnalyzer()
        expected_criteria = ['grammar', 'engagement']
        
        # Test empty response
        result = analyzer.assess_response_completeness('', expected_criteria)
        
        assert result.has_all_criteria is False
        assert result.missing_criteria == expected_criteria
        assert result.appears_truncated is True
        assert result.json_parseable is False
        assert result.confidence == 0.0
        
        # Test None response
        result = analyzer.assess_response_completeness(None, expected_criteria)
        
        assert result.has_all_criteria is False
        assert result.missing_criteria == expected_criteria
        assert result.appears_truncated is True
        assert result.json_parseable is False
        assert result.confidence == 0.0
    
    def test_assess_response_completeness_all_criteria_found(self):
        """Test completeness assessment when all criteria are found."""
        analyzer = StopReasonAnalyzer()
        expected_criteria = ['grammar', 'engagement']
        
        response = '''
        {
            "grammar": 4,
            "engagement": 5,
            "summary": "Good story"
        }
        '''
        
        result = analyzer.assess_response_completeness(response, expected_criteria)
        
        assert result.has_all_criteria is True
        assert result.missing_criteria == []
        assert result.json_parseable is True
        assert result.confidence > 0.5
    
    def test_assess_response_completeness_missing_criteria(self):
        """Test completeness assessment with missing criteria."""
        analyzer = StopReasonAnalyzer()
        expected_criteria = ['grammar', 'engagement', 'originality']
        
        response = '''
        {
            "grammar": 4,
            "summary": "Missing engagement and originality"
        }
        '''
        
        result = analyzer.assess_response_completeness(response, expected_criteria)
        
        assert result.has_all_criteria is False
        assert 'engagement' in result.missing_criteria
        assert 'originality' in result.missing_criteria
        assert 'grammar' not in result.missing_criteria
        assert result.json_parseable is True
    
    def test_check_truncation_indicators(self):
        """Test truncation detection."""
        analyzer = StopReasonAnalyzer()
        
        # Test truncated responses
        truncated_responses = [
            'This is a response...',
            'Incomplete response without proper ending',
            '{"grammar": 4, "engagement":',
            '{"grammar": 4,',
            'Response with "unclosed quote',
            '{"incomplete": "json"'
        ]
        
        for response in truncated_responses:
            assert analyzer._check_truncation_indicators(response) is True
        
        # Test complete responses
        complete_responses = [
            'This is a complete response.',
            'Complete response with proper ending!',
            '{"grammar": 4, "engagement": 5}',
            'Response with proper "quoted text" inside.'
        ]
        
        for response in complete_responses:
            assert analyzer._check_truncation_indicators(response) is False
    
    def test_check_json_parseability(self):
        """Test JSON parseability detection."""
        analyzer = StopReasonAnalyzer()
        
        # Test valid JSON
        valid_json_responses = [
            '{"grammar": 4, "engagement": 5}',
            '''```json
            {"grammar": 4, "engagement": 5}
            ```''',
            'Some text before {"grammar": 4} and after',
            '{"nested": {"grammar": 4}}'
        ]
        
        for response in valid_json_responses:
            assert analyzer._check_json_parseability(response) is True
        
        # Test invalid JSON
        invalid_json_responses = [
            'No JSON here',
            '{"invalid": json}',
            '{"unclosed": "json"',
            '{grammar: 4}',  # Missing quotes
            ''
        ]
        
        for response in invalid_json_responses:
            assert analyzer._check_json_parseability(response) is False
    
    def test_calculate_completeness_confidence(self):
        """Test completeness confidence calculation."""
        analyzer = StopReasonAnalyzer()
        
        # Test perfect case
        confidence = analyzer._calculate_completeness_confidence(
            has_all_criteria=True,
            found_count=3,
            total_count=3,
            appears_truncated=False,
            json_parseable=True,
            response="A nice long response with proper content and structure."
        )
        assert confidence > 0.8
        
        # Test poor case
        confidence = analyzer._calculate_completeness_confidence(
            has_all_criteria=False,
            found_count=1,
            total_count=3,
            appears_truncated=True,
            json_parseable=False,
            response="Short"
        )
        assert confidence < 0.5
        
        # Test edge case with no criteria
        confidence = analyzer._calculate_completeness_confidence(
            has_all_criteria=True,
            found_count=0,
            total_count=0,
            appears_truncated=False,
            json_parseable=True,
            response="Some response"
        )
        assert confidence == 0.5
    
    def test_create_quality_result_complete(self):
        """Test creating quality result for complete evaluation."""
        analyzer = StopReasonAnalyzer()
        # Use a lower confidence threshold so complete evaluations don't trigger retry
        config = QualityControlConfig(min_confidence_threshold=0.5)
        
        response = '{"grammar": 4, "engagement": 5, "summary": "Good story"}'
        expected_criteria = ['grammar', 'engagement']
        
        result = analyzer.create_quality_result('eos', response, expected_criteria, config)
        
        assert result.category == QualityCategory.COMPLETE
        assert result.stop_reason == 'eos'
        assert result.confidence_score > 0.5
        assert result.should_retry is False
        assert len(result.issues) == 0
        assert 'has_all_criteria' in result.metadata
        assert result.metadata['has_all_criteria'] is True
    
    def test_create_quality_result_incomplete(self):
        """Test creating quality result for incomplete evaluation."""
        analyzer = StopReasonAnalyzer()
        config = QualityControlConfig()
        
        response = '{"grammar": 4, "engagement":'  # Truncated
        expected_criteria = ['grammar', 'engagement']
        
        result = analyzer.create_quality_result('length', response, expected_criteria, config)
        
        assert result.category == QualityCategory.INCOMPLETE
        assert result.stop_reason == 'length'
        assert result.should_retry is True  # Should retry incomplete by default
        assert any('truncated' in issue.lower() for issue in result.issues)
        assert any('max_tokens' in rec.lower() for rec in result.recommendations)
    
    def test_create_quality_result_unreliable(self):
        """Test creating quality result for unreliable evaluation."""
        analyzer = StopReasonAnalyzer()
        config = QualityControlConfig()
        
        response = ''  # Empty due to error
        expected_criteria = ['grammar', 'engagement']
        
        result = analyzer.create_quality_result('error', response, expected_criteria, config)
        
        assert result.category == QualityCategory.UNRELIABLE
        assert result.stop_reason == 'error'
        assert result.should_retry is True  # Should retry unreliable by default
        assert any('unreliable' in issue.lower() for issue in result.issues)
        assert any('retry' in rec.lower() for rec in result.recommendations)
    
    def test_create_quality_result_unknown(self):
        """Test creating quality result for unknown stop reason."""
        analyzer = StopReasonAnalyzer()
        config = QualityControlConfig()
        
        response = '{"grammar": 4, "engagement": 5}'
        expected_criteria = ['grammar', 'engagement']
        
        result = analyzer.create_quality_result('weird_reason', response, expected_criteria, config)
        
        assert result.category == QualityCategory.UNKNOWN
        assert result.stop_reason == 'weird_reason'
        assert any('unknown' in issue.lower() for issue in result.issues)
        assert any('investigate' in rec.lower() for rec in result.recommendations)
    
    def test_create_quality_result_low_confidence_retry(self):
        """Test that low confidence triggers retry."""
        analyzer = StopReasonAnalyzer()
        config = QualityControlConfig(min_confidence_threshold=0.9)  # High threshold
        
        response = 'Poor quality response'  # Will have low confidence
        expected_criteria = ['grammar', 'engagement']
        
        result = analyzer.create_quality_result('eos', response, expected_criteria, config)
        
        # Even though stop reason is complete, low confidence should trigger retry
        assert result.should_retry is True
    
    def test_create_quality_result_retry_policy_disabled(self):
        """Test quality result when retry policies are disabled."""
        analyzer = StopReasonAnalyzer()
        config = QualityControlConfig(
            retry_policy=RetryPolicy(
                retry_on_incomplete=False,
                retry_on_unreliable=False
            )
        )
        
        response = '{"grammar": 4, "engagement":'  # Truncated
        expected_criteria = ['grammar', 'engagement']
        
        result = analyzer.create_quality_result('length', response, expected_criteria, config)
        
        assert result.category == QualityCategory.INCOMPLETE
        assert result.should_retry is False  # Retry disabled for incomplete


class TestRetryStrategy:
    """Test RetryStrategy dataclass."""
    
    def test_retry_strategy_defaults(self):
        """Test retry strategy with default values."""
        strategy = RetryStrategy()
        
        assert strategy.increase_max_tokens is False
        assert strategy.token_multiplier == 1.0
        assert strategy.adjust_temperature is False
        assert strategy.temperature_adjustment == 0.0
        assert strategy.adjust_top_p is False
        assert strategy.top_p_adjustment == 0.0
        assert strategy.delay_before_retry == 0.0
        assert strategy.no_retry is False
    
    def test_retry_strategy_custom_values(self):
        """Test retry strategy with custom values."""
        strategy = RetryStrategy(
            increase_max_tokens=True,
            token_multiplier=1.5,
            adjust_temperature=True,
            temperature_adjustment=-0.1,
            adjust_top_p=True,
            top_p_adjustment=-0.2,
            delay_before_retry=2.0,
            no_retry=False
        )
        
        assert strategy.increase_max_tokens is True
        assert strategy.token_multiplier == 1.5
        assert strategy.adjust_temperature is True
        assert strategy.temperature_adjustment == -0.1
        assert strategy.adjust_top_p is True
        assert strategy.top_p_adjustment == -0.2
        assert strategy.delay_before_retry == 2.0
        assert strategy.no_retry is False
    
    def test_retry_strategy_to_dict(self):
        """Test converting retry strategy to dictionary."""
        strategy = RetryStrategy(
            increase_max_tokens=True,
            token_multiplier=2.0,
            adjust_temperature=True,
            temperature_adjustment=-0.1
        )
        
        expected = {
            'increase_max_tokens': True,
            'token_multiplier': 2.0,
            'adjust_temperature': True,
            'temperature_adjustment': -0.1,
            'adjust_top_p': False,
            'top_p_adjustment': 0.0,
            'delay_before_retry': 0.0,
            'no_retry': False
        }
        
        assert strategy.to_dict() == expected


class TestRetryManager:
    """Test RetryManager class."""
    
    def test_retry_manager_initialization(self):
        """Test retry manager initialization."""
        retry_policy = RetryPolicy(max_retries=3, retry_on_incomplete=True)
        manager = RetryManager(retry_policy)
        
        assert manager.retry_policy == retry_policy
        assert manager._retry_attempts == {}
    
    def test_should_retry_within_limits(self):
        """Test retry decision within attempt limits."""
        retry_policy = RetryPolicy(max_retries=2, retry_on_incomplete=True)
        manager = RetryManager(retry_policy)
        
        quality_result = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason="length",
            confidence_score=0.6,
            should_retry=True
        )
        
        # First attempt should allow retry
        assert manager.should_retry(quality_result, attempt_count=1, evaluation_id="test1") is True
        
        # Second attempt should allow retry
        assert manager.should_retry(quality_result, attempt_count=2, evaluation_id="test1") is True
        
        # Third attempt should deny retry (exceeds max_retries=2)
        assert manager.should_retry(quality_result, attempt_count=3, evaluation_id="test1") is False
    
    def test_should_retry_policy_disabled(self):
        """Test retry decision when policy is disabled."""
        retry_policy = RetryPolicy(max_retries=2, retry_on_incomplete=False)
        manager = RetryManager(retry_policy)
        
        quality_result = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason="length",
            confidence_score=0.6,
            should_retry=True
        )
        
        # Should deny retry because retry_on_incomplete is False
        assert manager.should_retry(quality_result, attempt_count=1, evaluation_id="test1") is False
    
    def test_should_retry_unreliable_policy_disabled(self):
        """Test retry decision for unreliable when policy is disabled."""
        retry_policy = RetryPolicy(max_retries=2, retry_on_unreliable=False)
        manager = RetryManager(retry_policy)
        
        quality_result = QualityResult(
            category=QualityCategory.UNRELIABLE,
            stop_reason="error",
            confidence_score=0.9,
            should_retry=True
        )
        
        # Should deny retry because retry_on_unreliable is False
        assert manager.should_retry(quality_result, attempt_count=1, evaluation_id="test1") is False
    
    def test_should_retry_quality_result_says_no(self):
        """Test retry decision when quality result says no retry needed."""
        retry_policy = RetryPolicy(max_retries=2, retry_on_incomplete=True)
        manager = RetryManager(retry_policy)
        
        quality_result = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason="length",
            confidence_score=0.6,
            should_retry=False  # Quality result says no retry
        )
        
        # Should deny retry because quality result says no retry needed
        assert manager.should_retry(quality_result, attempt_count=1, evaluation_id="test1") is False
    
    def test_should_retry_complete_high_confidence(self):
        """Test retry decision for complete evaluation with high confidence."""
        retry_policy = RetryPolicy(max_retries=2)
        manager = RetryManager(retry_policy)
        
        quality_result = QualityResult(
            category=QualityCategory.COMPLETE,
            stop_reason="eos",
            confidence_score=0.9,  # High confidence
            should_retry=True
        )
        
        # Should deny retry because complete evaluation has high confidence
        assert manager.should_retry(quality_result, attempt_count=1, evaluation_id="test1") is False
    
    def test_should_retry_complete_low_confidence(self):
        """Test retry decision for complete evaluation with low confidence."""
        retry_policy = RetryPolicy(max_retries=2)
        manager = RetryManager(retry_policy)
        
        quality_result = QualityResult(
            category=QualityCategory.COMPLETE,
            stop_reason="eos",
            confidence_score=0.5,  # Low confidence
            should_retry=True
        )
        
        # Should allow retry because complete evaluation has low confidence
        assert manager.should_retry(quality_result, attempt_count=1, evaluation_id="test1") is True
    
    def test_determine_retry_strategy_incomplete(self):
        """Test retry strategy for incomplete evaluations."""
        retry_policy = RetryPolicy(
            retry_with_increased_tokens=True,
            token_increase_factor=1.5,
            temperature_adjustment=-0.1,
            retry_delay=1.0
        )
        manager = RetryManager(retry_policy)
        
        quality_result = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason="length",
            confidence_score=0.6
        )
        
        strategy = manager.determine_retry_strategy(quality_result, attempt_count=1)
        
        assert strategy.increase_max_tokens is True
        assert strategy.token_multiplier == 1.5  # token_increase_factor ^ 1
        assert strategy.adjust_temperature is True
        assert strategy.temperature_adjustment == -0.1
        assert strategy.delay_before_retry == 1.0
    
    def test_determine_retry_strategy_incomplete_multiple_attempts(self):
        """Test retry strategy for incomplete evaluations with multiple attempts."""
        retry_policy = RetryPolicy(
            retry_with_increased_tokens=True,
            token_increase_factor=1.5,
            temperature_adjustment=-0.1
        )
        manager = RetryManager(retry_policy)
        
        quality_result = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason="length",
            confidence_score=0.6
        )
        
        # Second attempt should have higher multiplier
        strategy = manager.determine_retry_strategy(quality_result, attempt_count=2)
        
        assert strategy.increase_max_tokens is True
        assert strategy.token_multiplier == 2.25  # 1.5 ^ 2
        assert strategy.adjust_temperature is True
        assert strategy.temperature_adjustment == -0.1
    
    def test_determine_retry_strategy_unreliable(self):
        """Test retry strategy for unreliable evaluations."""
        retry_policy = RetryPolicy(temperature_adjustment=-0.1, retry_delay=1.0)
        manager = RetryManager(retry_policy)
        
        quality_result = QualityResult(
            category=QualityCategory.UNRELIABLE,
            stop_reason="error",
            confidence_score=0.9
        )
        
        strategy = manager.determine_retry_strategy(quality_result, attempt_count=1)
        
        assert strategy.increase_max_tokens is False
        assert strategy.adjust_temperature is True
        assert strategy.temperature_adjustment == -0.1
        assert strategy.adjust_top_p is True
        assert strategy.top_p_adjustment == -0.1
        assert strategy.delay_before_retry == 1.0
    
    def test_determine_retry_strategy_unknown(self):
        """Test retry strategy for unknown quality issues."""
        retry_policy = RetryPolicy(
            retry_with_increased_tokens=True,
            temperature_adjustment=-0.2,
            retry_delay=1.0
        )
        manager = RetryManager(retry_policy)
        
        quality_result = QualityResult(
            category=QualityCategory.UNKNOWN,
            stop_reason="weird_reason",
            confidence_score=0.5
        )
        
        strategy = manager.determine_retry_strategy(quality_result, attempt_count=1)
        
        assert strategy.increase_max_tokens is True
        assert strategy.token_multiplier == 1.2  # Conservative increase
        assert strategy.adjust_temperature is True
        assert strategy.temperature_adjustment == -0.1  # Half of policy adjustment
        assert strategy.delay_before_retry == 1.0
    
    def test_apply_retry_strategy_increase_tokens(self):
        """Test applying retry strategy with token increase."""
        retry_policy = RetryPolicy()
        manager = RetryManager(retry_policy)
        
        original_params = {
            'max_tokens': 1000,
            'temperature': 0.7,
            'top_p': 1.0
        }
        
        strategy = RetryStrategy(
            increase_max_tokens=True,
            token_multiplier=1.5
        )
        
        retry_params = manager.apply_retry_strategy(original_params, strategy)
        
        assert retry_params['max_tokens'] == 1500  # 1000 * 1.5
        assert retry_params['temperature'] == 0.7  # Unchanged
        assert retry_params['top_p'] == 1.0  # Unchanged
    
    def test_apply_retry_strategy_adjust_temperature(self):
        """Test applying retry strategy with temperature adjustment."""
        retry_policy = RetryPolicy()
        manager = RetryManager(retry_policy)
        
        original_params = {
            'max_tokens': 1000,
            'temperature': 0.7,
            'top_p': 1.0
        }
        
        strategy = RetryStrategy(
            adjust_temperature=True,
            temperature_adjustment=-0.2
        )
        
        retry_params = manager.apply_retry_strategy(original_params, strategy)
        
        assert retry_params['max_tokens'] == 1000  # Unchanged
        assert abs(retry_params['temperature'] - 0.5) < 1e-10  # 0.7 - 0.2
        assert retry_params['top_p'] == 1.0  # Unchanged
    
    def test_apply_retry_strategy_adjust_top_p(self):
        """Test applying retry strategy with top_p adjustment."""
        retry_policy = RetryPolicy()
        manager = RetryManager(retry_policy)
        
        original_params = {
            'max_tokens': 1000,
            'temperature': 0.7,
            'top_p': 1.0
        }
        
        strategy = RetryStrategy(
            adjust_top_p=True,
            top_p_adjustment=-0.3
        )
        
        retry_params = manager.apply_retry_strategy(original_params, strategy)
        
        assert retry_params['max_tokens'] == 1000  # Unchanged
        assert retry_params['temperature'] == 0.7  # Unchanged
        assert retry_params['top_p'] == 0.7  # 1.0 - 0.3
    
    def test_apply_retry_strategy_bounds_checking(self):
        """Test that retry strategy respects parameter bounds."""
        retry_policy = RetryPolicy()
        manager = RetryManager(retry_policy)
        
        original_params = {
            'temperature': 0.1,
            'top_p': 0.2
        }
        
        strategy = RetryStrategy(
            adjust_temperature=True,
            temperature_adjustment=-0.5,  # Would go below 0
            adjust_top_p=True,
            top_p_adjustment=-0.5  # Would go below 0.1
        )
        
        retry_params = manager.apply_retry_strategy(original_params, strategy)
        
        assert retry_params['temperature'] == 0.0  # Clamped to minimum
        assert retry_params['top_p'] == 0.1  # Clamped to minimum
    
    def test_apply_retry_strategy_no_retry(self):
        """Test applying retry strategy with no_retry flag."""
        retry_policy = RetryPolicy()
        manager = RetryManager(retry_policy)
        
        original_params = {
            'max_tokens': 1000,
            'temperature': 0.7
        }
        
        strategy = RetryStrategy(
            no_retry=True,
            increase_max_tokens=True,  # Should be ignored
            token_multiplier=2.0  # Should be ignored
        )
        
        retry_params = manager.apply_retry_strategy(original_params, strategy)
        
        # Should return original params unchanged
        assert retry_params == original_params
    
    def test_record_retry_attempt(self):
        """Test recording retry attempts."""
        retry_policy = RetryPolicy()
        manager = RetryManager(retry_policy)
        
        quality_result = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason="length",
            confidence_score=0.6
        )
        
        # Record successful retry
        manager.record_retry_attempt("test1", 1, True, quality_result)
        
        # Record failed retry
        manager.record_retry_attempt("test1", 2, False, quality_result)
        
        # Check tracking
        assert "test1" in manager._retry_attempts
        assert 1 in manager._retry_attempts["test1"]
        assert 2 in manager._retry_attempts["test1"]
        
        assert manager._retry_attempts["test1"][1]["success"] is True
        assert manager._retry_attempts["test1"][2]["success"] is False
        assert manager._retry_attempts["test1"][1]["quality_category"] == "incomplete"
        assert manager._retry_attempts["test1"][1]["confidence_score"] == 0.6
    
    def test_get_retry_statistics(self):
        """Test getting retry statistics."""
        retry_policy = RetryPolicy()
        manager = RetryManager(retry_policy)
        
        # Record some retry attempts
        quality_result = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason="length",
            confidence_score=0.6
        )
        
        manager.record_retry_attempt("eval1", 1, True, quality_result)
        manager.record_retry_attempt("eval1", 2, False, quality_result)
        manager.record_retry_attempt("eval2", 1, True, quality_result)
        
        stats = manager.get_retry_statistics()
        
        assert stats['total_evaluations_with_retries'] == 2
        assert stats['total_retry_attempts'] == 3
        assert stats['successful_retries'] == 2
        assert stats['failed_retries'] == 1
        assert stats['retry_success_rate'] == 2/3
        assert stats['average_retries_per_evaluation'] == 1.5  # 3 attempts / 2 evaluations
    
    def test_get_retry_statistics_empty(self):
        """Test getting retry statistics when no retries recorded."""
        retry_policy = RetryPolicy()
        manager = RetryManager(retry_policy)
        
        stats = manager.get_retry_statistics()
        
        assert stats['total_evaluations_with_retries'] == 0
        assert stats['total_retry_attempts'] == 0
        assert stats['successful_retries'] == 0
        assert stats['failed_retries'] == 0
        assert stats['retry_success_rate'] == 0.0
        assert stats['average_retries_per_evaluation'] == 0.0
    
    def test_reset_retry_tracking(self):
        """Test resetting retry tracking."""
        retry_policy = RetryPolicy()
        manager = RetryManager(retry_policy)
        
        # Record some attempts
        quality_result = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason="length",
            confidence_score=0.6
        )
        
        manager.record_retry_attempt("test1", 1, True, quality_result)
        assert len(manager._retry_attempts) == 1
        
        # Reset tracking
        manager.reset_retry_tracking()
        assert len(manager._retry_attempts) == 0
    
    def test_get_evaluation_retry_history(self):
        """Test getting retry history for specific evaluation."""
        retry_policy = RetryPolicy()
        manager = RetryManager(retry_policy)
        
        quality_result = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason="length",
            confidence_score=0.6
        )
        
        # Record attempts for one evaluation
        manager.record_retry_attempt("eval1", 1, True, quality_result)
        manager.record_retry_attempt("eval1", 2, False, quality_result)
        
        # Record attempts for another evaluation
        manager.record_retry_attempt("eval2", 1, True, quality_result)
        
        # Get history for eval1
        history = manager.get_evaluation_retry_history("eval1")
        assert len(history) == 2
        assert 1 in history
        assert 2 in history
        assert history[1]["success"] is True
        assert history[2]["success"] is False
        
        # Get history for eval2
        history = manager.get_evaluation_retry_history("eval2")
        assert len(history) == 1
        assert 1 in history
        assert history[1]["success"] is True
        
        # Get history for non-existent evaluation
        history = manager.get_evaluation_retry_history("nonexistent")
        assert history == {}


class TestQualityMetricsAdvanced:
    """Test advanced QualityMetrics functionality."""
    
    def setup_method(self):
        """Set up test data."""
        self.metrics = QualityMetrics()
        
        # Add some test data
        complete_result = QualityResult(QualityCategory.COMPLETE, "eos", 0.9)
        incomplete_result = QualityResult(QualityCategory.INCOMPLETE, "length", 0.6)
        unreliable_result = QualityResult(QualityCategory.UNRELIABLE, "error", 0.8)
        
        # Record evaluations for different models
        self.metrics.record_evaluation(complete_result, "model1")
        self.metrics.record_evaluation(complete_result, "model1")
        self.metrics.record_evaluation(incomplete_result, "model1")
        
        self.metrics.record_evaluation(complete_result, "model2")
        self.metrics.record_evaluation(unreliable_result, "model2")
        self.metrics.record_evaluation(unreliable_result, "model2")
        
        # Record some retries
        self.metrics.record_retry(successful=True)
        self.metrics.record_retry(successful=False)
        self.metrics.record_retry(successful=True)
    
    def test_get_model_quality_summary_existing_model(self):
        """Test getting quality summary for existing model."""
        summary = self.metrics.get_model_quality_summary("model1")
        
        assert summary['model'] == "model1"
        assert summary['total_evaluations'] == 3
        assert summary['quality_rate'] == 2/3  # 2 complete out of 3 total
        
        expected_distribution = {
            'complete': 2/3,
            'incomplete': 1/3,
            'unreliable': 0.0,
            'unknown': 0.0
        }
        
        for category, expected_rate in expected_distribution.items():
            assert abs(summary['category_distribution'][category] - expected_rate) < 1e-10
        
        assert 'eos' in summary['stop_reason_distribution']
        assert 'length' in summary['stop_reason_distribution']
        assert summary['stop_reason_distribution']['eos'] == 2
        assert summary['stop_reason_distribution']['length'] == 1
    
    def test_get_model_quality_summary_nonexistent_model(self):
        """Test getting quality summary for non-existent model."""
        summary = self.metrics.get_model_quality_summary("nonexistent")
        
        assert summary['model'] == "nonexistent"
        assert summary['total_evaluations'] == 0
        assert summary['quality_rate'] == 0.0
        assert summary['category_distribution'] == {}
        assert summary['stop_reason_distribution'] == {}
        assert summary['issues'] == []
    
    def test_get_model_quality_summary_with_issues(self):
        """Test quality summary identifies issues correctly."""
        # Create a model with high incomplete rate
        metrics = QualityMetrics()
        incomplete_result = QualityResult(QualityCategory.INCOMPLETE, "length", 0.6)
        
        # Add many incomplete evaluations
        for _ in range(8):
            metrics.record_evaluation(incomplete_result, "problematic_model")
        
        # Add few complete evaluations
        complete_result = QualityResult(QualityCategory.COMPLETE, "eos", 0.9)
        for _ in range(2):
            metrics.record_evaluation(complete_result, "problematic_model")
        
        summary = metrics.get_model_quality_summary("problematic_model")
        
        assert len(summary['issues']) > 0
        assert any("incomplete" in issue.lower() for issue in summary['issues'])
    
    def test_get_quality_trends(self):
        """Test quality trends analysis."""
        trends = self.metrics.get_quality_trends()
        
        assert 'overall_quality_rate' in trends
        assert 'best_performing_models' in trends
        assert 'worst_performing_models' in trends
        assert 'common_issues' in trends
        assert 'recommendations' in trends
        
        # Check that overall quality rate is calculated correctly
        expected_rate = 3 / 6  # 3 complete out of 6 total evaluations
        assert abs(trends['overall_quality_rate'] - expected_rate) < 1e-10
        
        assert trends['total_models_evaluated'] == 2
        assert trends['retry_effectiveness'] is not None
    
    def test_get_quality_trends_empty_metrics(self):
        """Test quality trends with empty metrics."""
        empty_metrics = QualityMetrics()
        trends = empty_metrics.get_quality_trends()
        
        assert trends['overall_quality_rate'] == 0.0
        assert trends['best_performing_models'] == []
        assert trends['worst_performing_models'] == []
        assert trends['common_issues'] == []
        assert trends['recommendations'] == []
    
    def test_detect_systematic_issues_low_quality(self):
        """Test detection of low overall quality issues."""
        # Create metrics with low quality rate
        metrics = QualityMetrics()
        incomplete_result = QualityResult(QualityCategory.INCOMPLETE, "length", 0.6)
        complete_result = QualityResult(QualityCategory.COMPLETE, "eos", 0.9)
        
        # Add mostly incomplete evaluations (low quality)
        for _ in range(8):
            metrics.record_evaluation(incomplete_result, "model1")
        for _ in range(2):
            metrics.record_evaluation(complete_result, "model1")
        
        issues = metrics.detect_systematic_issues()
        
        assert len(issues) > 0
        low_quality_issues = [issue for issue in issues if issue['type'] == 'low_overall_quality']
        assert len(low_quality_issues) > 0
        
        issue = low_quality_issues[0]
        assert issue['severity'] in ['high', 'medium']
        assert 'recommendation' in issue
        assert issue['affected_evaluations'] == 8
    
    def test_detect_systematic_issues_poor_model(self):
        """Test detection of poor model performance."""
        # Create metrics with one good model and one poor model
        metrics = QualityMetrics()
        complete_result = QualityResult(QualityCategory.COMPLETE, "eos", 0.9)
        incomplete_result = QualityResult(QualityCategory.INCOMPLETE, "length", 0.6)
        
        # Good model
        for _ in range(5):
            metrics.record_evaluation(complete_result, "good_model")
        
        # Poor model (mostly incomplete)
        for _ in range(8):
            metrics.record_evaluation(incomplete_result, "poor_model")
        for _ in range(2):
            metrics.record_evaluation(complete_result, "poor_model")
        
        issues = metrics.detect_systematic_issues()
        
        poor_model_issues = [issue for issue in issues if issue['type'] == 'poor_model_performance']
        assert len(poor_model_issues) > 0
        
        issue = poor_model_issues[0]
        assert issue['severity'] == 'high'
        assert issue['model'] == 'poor_model'
        assert issue['affected_evaluations'] == 8
    
    def test_detect_systematic_issues_ineffective_retries(self):
        """Test detection of ineffective retry issues."""
        metrics = QualityMetrics()
        
        # Add many failed retries
        for _ in range(15):
            metrics.record_retry(successful=False)
        for _ in range(5):
            metrics.record_retry(successful=True)
        
        issues = metrics.detect_systematic_issues()
        
        retry_issues = [issue for issue in issues if issue['type'] == 'ineffective_retries']
        assert len(retry_issues) > 0
        
        issue = retry_issues[0]
        assert issue['severity'] == 'medium'
        assert issue['affected_evaluations'] == 15
    
    def test_detect_systematic_issues_frequent_truncation(self):
        """Test detection of frequent truncation issues."""
        metrics = QualityMetrics()
        
        # Add many length-related issues
        for _ in range(8):
            result = QualityResult(QualityCategory.INCOMPLETE, "length", 0.6)
            metrics.record_evaluation(result, "model1")
        
        # Add some complete evaluations
        for _ in range(2):
            result = QualityResult(QualityCategory.COMPLETE, "eos", 0.9)
            metrics.record_evaluation(result, "model1")
        
        issues = metrics.detect_systematic_issues()
        
        truncation_issues = [issue for issue in issues if issue['type'] == 'frequent_truncation']
        assert len(truncation_issues) > 0
        
        issue = truncation_issues[0]
        assert issue['severity'] == 'medium'
        assert issue['stop_reason'] == 'length'
        assert issue['affected_evaluations'] == 8
    
    def test_detect_systematic_issues_frequent_errors(self):
        """Test detection of frequent error issues."""
        metrics = QualityMetrics()
        
        # Add many error-related issues
        for _ in range(3):
            result = QualityResult(QualityCategory.UNRELIABLE, "error", 0.8)
            metrics.record_evaluation(result, "model1")
        
        # Add some complete evaluations
        for _ in range(7):
            result = QualityResult(QualityCategory.COMPLETE, "eos", 0.9)
            metrics.record_evaluation(result, "model1")
        
        issues = metrics.detect_systematic_issues()
        
        error_issues = [issue for issue in issues if issue['type'] == 'frequent_errors']
        assert len(error_issues) > 0
        
        issue = error_issues[0]
        assert issue['severity'] == 'high'
        assert issue['stop_reason'] == 'error'
        assert issue['affected_evaluations'] == 3
    
    def test_get_quality_distribution_analysis(self):
        """Test quality distribution analysis."""
        analysis = self.metrics.get_quality_distribution_analysis()
        
        assert 'category_percentages' in analysis
        assert 'stop_reason_percentages' in analysis
        assert 'diversity_score' in analysis
        assert 'concentration_issues' in analysis
        assert 'most_common_category' in analysis
        assert 'most_common_stop_reason' in analysis
        
        # Check category percentages
        expected_complete_pct = 3 / 6 * 100  # 3 complete out of 6 total
        expected_incomplete_pct = 1 / 6 * 100  # 1 incomplete out of 6 total
        expected_unreliable_pct = 2 / 6 * 100  # 2 unreliable out of 6 total
        
        assert abs(analysis['category_percentages']['complete'] - expected_complete_pct) < 1e-10
        assert abs(analysis['category_percentages']['incomplete'] - expected_incomplete_pct) < 1e-10
        assert abs(analysis['category_percentages']['unreliable'] - expected_unreliable_pct) < 1e-10
        assert analysis['category_percentages']['unknown'] == 0.0
        
        # Check diversity score is reasonable (0-1 range)
        assert 0.0 <= analysis['diversity_score'] <= 1.0
        
        # Check most common category
        assert analysis['most_common_category'] == 'complete'
    
    def test_get_quality_distribution_analysis_empty(self):
        """Test quality distribution analysis with empty metrics."""
        empty_metrics = QualityMetrics()
        analysis = empty_metrics.get_quality_distribution_analysis()
        
        assert analysis['category_percentages'] == {}
        assert analysis['stop_reason_percentages'] == {}
        assert analysis['diversity_score'] == 0.0
        assert analysis['concentration_issues'] == []
        assert analysis['most_common_category'] is None
        assert analysis['most_common_stop_reason'] is None
    
    def test_get_quality_distribution_analysis_concentration_issues(self):
        """Test detection of concentration issues in distribution."""
        metrics = QualityMetrics()
        
        # Create over-concentration in incomplete category
        incomplete_result = QualityResult(QualityCategory.INCOMPLETE, "length", 0.6)
        for _ in range(8):
            metrics.record_evaluation(incomplete_result, "model1")
        
        complete_result = QualityResult(QualityCategory.COMPLETE, "eos", 0.9)
        for _ in range(2):
            metrics.record_evaluation(complete_result, "model1")
        
        analysis = metrics.get_quality_distribution_analysis()
        
        assert len(analysis['concentration_issues']) > 0
        assert any("incomplete" in issue.lower() for issue in analysis['concentration_issues'])
    
    def test_quality_metrics_integration(self):
        """Test integration of all quality metrics features."""
        # This test verifies that all the enhanced features work together
        
        # Get model summaries
        model1_summary = self.metrics.get_model_quality_summary("model1")
        model2_summary = self.metrics.get_model_quality_summary("model2")
        
        assert model1_summary['quality_rate'] > model2_summary['quality_rate']
        
        # Get trends
        trends = self.metrics.get_quality_trends()
        assert trends['total_models_evaluated'] == 2
        
        # Detect issues
        issues = self.metrics.detect_systematic_issues()
        # With our test data, we shouldn't have major systematic issues
        
        # Get distribution analysis
        analysis = self.metrics.get_quality_distribution_analysis()
        assert analysis['most_common_category'] == 'complete'
        
        # Verify all methods return valid data structures
        assert isinstance(model1_summary, dict)
        assert isinstance(trends, dict)
        assert isinstance(issues, list)
        assert isinstance(analysis, dict)


class TestQualityController:
    """Test QualityController integration and orchestration."""
    
    def test_quality_controller_initialization(self):
        """Test QualityController initialization."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig()
        controller = QualityController(config)
        
        assert controller.config == config
        assert isinstance(controller.analyzer, StopReasonAnalyzer)
        assert isinstance(controller.metrics, QualityMetrics)
        assert isinstance(controller.retry_manager, RetryManager)
    
    def test_validate_evaluation_disabled(self):
        """Test evaluation validation when quality control is disabled."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig(enabled=False)
        controller = QualityController(config)
        
        response = "Test response"
        stats = {'stop_reason': 'eos', 'total_tokens': 100}
        evaluation_data = {'criteria': ['grammar'], 'model': 'test-model'}
        
        result = controller.validate_evaluation(response, stats, evaluation_data)
        
        assert result.category == QualityCategory.COMPLETE
        assert result.confidence_score == 1.0
        assert result.metadata['quality_control_disabled'] is True
    
    def test_validate_evaluation_complete(self):
        """Test evaluation validation for complete evaluation."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig()
        controller = QualityController(config)
        
        response = '{"grammar": 4, "engagement": 5}'
        stats = {'stop_reason': 'eos', 'total_tokens': 50, 'max_tokens': 100}
        evaluation_data = {'criteria': ['grammar', 'engagement'], 'model': 'test-model'}
        
        result = controller.validate_evaluation(response, stats, evaluation_data)
        
        assert result.category == QualityCategory.COMPLETE
        assert result.stop_reason == 'eos'
        assert result.confidence_score > 0.7
        assert result.should_retry is False
        assert result.metadata['has_all_criteria'] is True
        assert result.metadata['json_parseable'] is True
        assert result.metadata['model'] == 'test-model'
    
    def test_validate_evaluation_incomplete(self):
        """Test evaluation validation for incomplete evaluation."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig()
        controller = QualityController(config)
        
        response = '{"grammar": 4, "engagement":'  # Truncated JSON
        stats = {'stop_reason': 'length', 'total_tokens': 100, 'max_tokens': 100}
        evaluation_data = {'criteria': ['grammar', 'engagement'], 'model': 'test-model'}
        
        result = controller.validate_evaluation(response, stats, evaluation_data)
        
        assert result.category == QualityCategory.INCOMPLETE
        assert result.stop_reason == 'length'
        assert result.confidence_score < 0.7
        assert result.should_retry is True
        assert 'incomplete' in ' '.join(result.issues).lower()
        assert 'increase max_tokens' in ' '.join(result.recommendations).lower()
        assert result.metadata['appears_truncated'] is True
    
    def test_validate_evaluation_unreliable(self):
        """Test evaluation validation for unreliable evaluation."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig()
        controller = QualityController(config)
        
        response = "Error occurred during evaluation"
        stats = {'stop_reason': 'error', 'total_tokens': 10}
        evaluation_data = {'criteria': ['grammar'], 'model': 'test-model'}
        
        result = controller.validate_evaluation(response, stats, evaluation_data)
        
        assert result.category == QualityCategory.UNRELIABLE
        assert result.stop_reason == 'error'
        assert result.confidence_score < 0.5
        assert result.should_retry is True
        assert 'unreliable' in ' '.join(result.issues).lower()
        assert 'model stability' in ' '.join(result.recommendations).lower()
    
    def test_validate_evaluation_missing_criteria(self):
        """Test evaluation validation with missing criteria."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig()
        controller = QualityController(config)
        
        response = '{"grammar": 4}'  # Missing engagement
        stats = {'stop_reason': 'eos', 'total_tokens': 50}
        evaluation_data = {'criteria': ['grammar', 'engagement'], 'model': 'test-model'}
        
        result = controller.validate_evaluation(response, stats, evaluation_data)
        
        assert result.category == QualityCategory.COMPLETE  # Stop reason is good
        assert result.confidence_score < 0.8  # But confidence reduced due to missing criteria
        assert 'missing' in ' '.join(result.issues).lower()
        assert result.metadata['has_all_criteria'] is False
        assert 'engagement' in result.metadata['missing_criteria']
    
    def test_should_retry_disabled(self):
        """Test retry decision when quality control is disabled."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig(enabled=False)
        controller = QualityController(config)
        
        quality_result = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason='length',
            confidence_score=0.3,
            should_retry=True
        )
        
        assert controller.should_retry(quality_result, 0) is False
    
    def test_should_retry_max_attempts_exceeded(self):
        """Test retry decision when max attempts exceeded."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig(retry_policy=RetryPolicy(max_retries=2))
        controller = QualityController(config)
        
        quality_result = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason='length',
            confidence_score=0.3,
            should_retry=True
        )
        
        # Should retry on first and second attempt
        assert controller.should_retry(quality_result, 0) is True
        assert controller.should_retry(quality_result, 1) is True
        
        # Should not retry on third attempt (exceeds max_retries=2)
        assert controller.should_retry(quality_result, 2) is False
    
    def test_should_retry_high_confidence(self):
        """Test retry decision with high confidence score."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig(min_confidence_threshold=0.7)
        controller = QualityController(config)
        
        quality_result = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason='length',
            confidence_score=0.8,  # Above threshold
            should_retry=True
        )
        
        assert controller.should_retry(quality_result, 0) is False
    
    def test_should_retry_incomplete_category(self):
        """Test retry decision for incomplete category."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig(
            retry_policy=RetryPolicy(retry_on_incomplete=True),
            min_confidence_threshold=0.7
        )
        controller = QualityController(config)
        
        quality_result = QualityResult(
            category=QualityCategory.INCOMPLETE,
            stop_reason='length',
            confidence_score=0.5,
            should_retry=True
        )
        
        assert controller.should_retry(quality_result, 0) is True
        
        # Test with retry_on_incomplete=False
        config.retry_policy.retry_on_incomplete = False
        controller.update_config(config)
        
        assert controller.should_retry(quality_result, 0) is False
    
    def test_should_retry_unreliable_category(self):
        """Test retry decision for unreliable category."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig(
            retry_policy=RetryPolicy(retry_on_unreliable=True),
            min_confidence_threshold=0.7
        )
        controller = QualityController(config)
        
        quality_result = QualityResult(
            category=QualityCategory.UNRELIABLE,
            stop_reason='error',
            confidence_score=0.4,
            should_retry=True
        )
        
        assert controller.should_retry(quality_result, 0) is True
        
        # Test with retry_on_unreliable=False
        config.retry_policy.retry_on_unreliable = False
        controller.update_config(config)
        
        assert controller.should_retry(quality_result, 0) is False
    
    def test_should_retry_complete_category(self):
        """Test retry decision for complete category."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig(min_confidence_threshold=0.7)
        controller = QualityController(config)
        
        # High confidence complete - no retry
        quality_result = QualityResult(
            category=QualityCategory.COMPLETE,
            stop_reason='eos',
            confidence_score=0.8,
            should_retry=False
        )
        
        assert controller.should_retry(quality_result, 0) is False
        
        # Low confidence complete - still no retry (complete evaluations are conservative)
        quality_result.confidence_score = 0.3
        quality_result.should_retry = True
        
        # Complete evaluations generally don't retry even with low confidence
        # This is by design to avoid unnecessary retries for naturally complete responses
        assert controller.should_retry(quality_result, 0) is False
    
    def test_should_retry_unknown_category(self):
        """Test retry decision for unknown category."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig(min_confidence_threshold=0.7)
        controller = QualityController(config)
        
        # Low confidence unknown - should retry
        quality_result = QualityResult(
            category=QualityCategory.UNKNOWN,
            stop_reason='weird_reason',
            confidence_score=0.4,
            should_retry=True
        )
        
        assert controller.should_retry(quality_result, 0) is True
        
        # High confidence unknown - no retry
        quality_result.confidence_score = 0.8
        
        assert controller.should_retry(quality_result, 0) is False
    
    def test_record_quality_metrics(self):
        """Test recording quality metrics."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig()
        controller = QualityController(config)
        
        quality_result = QualityResult(
            category=QualityCategory.COMPLETE,
            stop_reason='eos',
            confidence_score=0.9
        )
        
        controller.record_quality_metrics(quality_result, 'test-model')
        
        assert controller.metrics.total_evaluations == 1
        assert controller.metrics.complete_evaluations == 1
        assert 'test-model' in controller.metrics.model_quality_stats
    
    def test_record_quality_metrics_disabled(self):
        """Test recording quality metrics when disabled."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig(quality_reporting=False)
        controller = QualityController(config)
        
        quality_result = QualityResult(
            category=QualityCategory.COMPLETE,
            stop_reason='eos',
            confidence_score=0.9
        )
        
        controller.record_quality_metrics(quality_result, 'test-model')
        
        # Should not record anything
        assert controller.metrics.total_evaluations == 0
    
    def test_get_quality_summary(self):
        """Test getting quality summary."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig()
        controller = QualityController(config)
        
        # Add some test data
        complete_result = QualityResult(QualityCategory.COMPLETE, 'eos', 0.9)
        incomplete_result = QualityResult(QualityCategory.INCOMPLETE, 'length', 0.6)
        
        controller.record_quality_metrics(complete_result, 'model1')
        controller.record_quality_metrics(incomplete_result, 'model2')
        controller.metrics.record_retry(successful=True)
        
        summary = controller.get_quality_summary()
        
        assert summary['quality_control_enabled'] is True
        assert summary['total_evaluations'] == 2
        assert summary['quality_rate'] == 0.5  # 1 complete out of 2
        assert summary['category_distribution']['complete'] == 1
        assert summary['category_distribution']['incomplete'] == 1
        assert summary['retry_stats']['total_attempts'] == 1
        assert summary['retry_stats']['successful_retries'] == 1
        assert 'quality_trends' in summary
        assert 'systematic_issues' in summary
    
    def test_get_quality_summary_disabled(self):
        """Test getting quality summary when disabled."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig(enabled=False)
        controller = QualityController(config)
        
        summary = controller.get_quality_summary()
        
        assert summary['quality_control_enabled'] is False
        assert len(summary) == 1  # Only the enabled flag
    
    def test_get_model_quality_report(self):
        """Test getting model-specific quality report."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig()
        controller = QualityController(config)
        
        # Add test data for specific model
        complete_result = QualityResult(QualityCategory.COMPLETE, 'eos', 0.9)
        incomplete_result = QualityResult(QualityCategory.INCOMPLETE, 'length', 0.6)
        
        controller.record_quality_metrics(complete_result, 'test-model')
        controller.record_quality_metrics(incomplete_result, 'test-model')
        
        report = controller.get_model_quality_report('test-model')
        
        assert report['model'] == 'test-model'
        assert report['total_evaluations'] == 2
        assert report['quality_rate'] == 0.5
        assert report['category_distribution']['complete'] == 0.5
        assert report['category_distribution']['incomplete'] == 0.5
    
    def test_reset_metrics(self):
        """Test resetting quality metrics."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig()
        controller = QualityController(config)
        
        # Add some data
        quality_result = QualityResult(QualityCategory.COMPLETE, 'eos', 0.9)
        controller.record_quality_metrics(quality_result, 'test-model')
        
        assert controller.metrics.total_evaluations == 1
        
        # Reset metrics
        controller.reset_metrics()
        
        assert controller.metrics.total_evaluations == 0
        assert controller.metrics.model_quality_stats == {}
    
    def test_update_config(self):
        """Test updating quality control configuration."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig(enabled=True)
        controller = QualityController(config)
        
        assert controller.config.enabled is True
        
        # Update config
        new_config = QualityControlConfig(enabled=False, min_confidence_threshold=0.8)
        controller.update_config(new_config)
        
        assert controller.config.enabled is False
        assert controller.config.min_confidence_threshold == 0.8
    
    def test_end_to_end_quality_control_workflow(self):
        """Test complete end-to-end quality control workflow."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig(
            retry_policy=RetryPolicy(max_retries=2, retry_on_incomplete=True),
            min_confidence_threshold=0.7
        )
        controller = QualityController(config)
        
        # Simulate first evaluation - incomplete
        response1 = '{"grammar": 4, "engagement":'  # Truncated
        stats1 = {'stop_reason': 'length', 'total_tokens': 100, 'max_tokens': 100}
        evaluation_data = {'criteria': ['grammar', 'engagement'], 'model': 'test-model'}
        
        result1 = controller.validate_evaluation(response1, stats1, evaluation_data)
        
        assert result1.category == QualityCategory.INCOMPLETE
        assert result1.should_retry is True
        
        # Check retry decision
        should_retry_1 = controller.should_retry(result1, 0)
        assert should_retry_1 is True
        
        # Record metrics for first attempt
        controller.record_quality_metrics(result1, 'test-model')
        
        # Simulate retry - now complete
        response2 = '{"grammar": 4, "engagement": 5}'
        stats2 = {'stop_reason': 'eos', 'total_tokens': 80, 'max_tokens': 150}
        
        result2 = controller.validate_evaluation(response2, stats2, evaluation_data)
        
        assert result2.category == QualityCategory.COMPLETE
        assert result2.should_retry is False
        
        # Check retry decision for second attempt
        should_retry_2 = controller.should_retry(result2, 1)
        assert should_retry_2 is False
        
        # Record metrics for successful retry
        controller.record_quality_metrics(result2, 'test-model')
        controller.metrics.record_retry(successful=True)
        
        # Check final metrics
        summary = controller.get_quality_summary()
        
        assert summary['total_evaluations'] == 2
        assert summary['category_distribution']['complete'] == 1
        assert summary['category_distribution']['incomplete'] == 1
        assert summary['retry_stats']['total_attempts'] == 1
        assert summary['retry_stats']['successful_retries'] == 1
        assert summary['retry_stats']['success_rate'] == 1.0
    
    def test_quality_controller_with_multiple_models(self):
        """Test quality controller tracking multiple models."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig()
        controller = QualityController(config)
        
        # Add evaluations for different models
        models_and_results = [
            ('model-a', QualityResult(QualityCategory.COMPLETE, 'eos', 0.9)),
            ('model-a', QualityResult(QualityCategory.COMPLETE, 'eos', 0.8)),
            ('model-b', QualityResult(QualityCategory.INCOMPLETE, 'length', 0.6)),
            ('model-b', QualityResult(QualityCategory.UNRELIABLE, 'error', 0.3)),
            ('model-c', QualityResult(QualityCategory.COMPLETE, 'eos', 0.95))
        ]
        
        for model, result in models_and_results:
            controller.record_quality_metrics(result, model)
        
        # Check overall summary
        summary = controller.get_quality_summary()
        assert summary['total_evaluations'] == 5
        assert summary['category_distribution']['complete'] == 3
        
        # Check model-specific reports
        model_a_report = controller.get_model_quality_report('model-a')
        assert model_a_report['total_evaluations'] == 2
        assert model_a_report['quality_rate'] == 1.0  # Both complete
        
        model_b_report = controller.get_model_quality_report('model-b')
        assert model_b_report['total_evaluations'] == 2
        assert model_b_report['quality_rate'] == 0.0  # None complete
        
        model_c_report = controller.get_model_quality_report('model-c')
        assert model_c_report['total_evaluations'] == 1
        assert model_c_report['quality_rate'] == 1.0  # One complete
    
    def test_quality_controller_confidence_calculation(self):
        """Test quality controller confidence calculation logic."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig(
            stop_reason_thresholds={
                'eos': 0.1,      # Low threshold for good stop reason
                'length': 0.8,   # High threshold for problematic stop reason
                'error': 0.9     # Very high threshold for error
            }
        )
        controller = QualityController(config)
        
        # Test confidence calculation for different stop reasons
        test_cases = [
            {
                'response': '{"grammar": 4, "engagement": 5}',
                'stats': {'stop_reason': 'eos'},
                'evaluation_data': {'criteria': ['grammar', 'engagement']},
                'expected_high_confidence': True
            },
            {
                'response': '{"grammar": 4, "engagement":',  # Truncated
                'stats': {'stop_reason': 'length'},
                'evaluation_data': {'criteria': ['grammar', 'engagement']},
                'expected_high_confidence': False
            },
            {
                'response': 'Error occurred',
                'stats': {'stop_reason': 'error'},
                'evaluation_data': {'criteria': ['grammar']},
                'expected_high_confidence': False
            }
        ]
        
        for case in test_cases:
            result = controller.validate_evaluation(
                case['response'], 
                case['stats'], 
                case['evaluation_data']
            )
            
            if case['expected_high_confidence']:
                assert result.confidence_score > 0.7, f"Expected high confidence for {case['stats']['stop_reason']}"
            else:
                assert result.confidence_score < 0.7, f"Expected low confidence for {case['stats']['stop_reason']}"
    
    def test_quality_controller_issue_identification(self):
        """Test quality controller issue identification."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig()
        controller = QualityController(config)
        
        # Test various issue scenarios
        test_cases = [
            {
                'response': '{"grammar": 4, "engagement":',
                'stats': {'stop_reason': 'length', 'total_tokens': 100, 'max_tokens': 100},
                'evaluation_data': {'criteria': ['grammar', 'engagement']},
                'expected_issues': ['incomplete', 'truncated', 'maximum token limit']
            },
            {
                'response': '{"grammar": 4}',
                'stats': {'stop_reason': 'eos'},
                'evaluation_data': {'criteria': ['grammar', 'engagement']},
                'expected_issues': ['missing', 'criteria']
            },
            {
                'response': 'Not JSON format',
                'stats': {'stop_reason': 'eos'},
                'evaluation_data': {'criteria': ['grammar']},
                'expected_issues': ['not properly formatted', 'json']
            },
            {
                'response': 'Error message',
                'stats': {'stop_reason': 'error'},
                'evaluation_data': {'criteria': ['grammar']},
                'expected_issues': ['unreliable', 'error']
            }
        ]
        
        for case in test_cases:
            result = controller.validate_evaluation(
                case['response'],
                case['stats'],
                case['evaluation_data']
            )
            
            issues_text = ' '.join(result.issues).lower()
            for expected_issue in case['expected_issues']:
                assert expected_issue.lower() in issues_text, \
                    f"Expected issue '{expected_issue}' not found in: {result.issues}"
    
    def test_quality_controller_recommendation_generation(self):
        """Test quality controller recommendation generation."""
        from pipeline.quality_control import QualityController
        
        config = QualityControlConfig()
        controller = QualityController(config)
        
        # Test recommendation scenarios
        test_cases = [
            {
                'response': '{"grammar": 4, "engagement":',
                'stats': {'stop_reason': 'length', 'total_tokens': 100, 'max_tokens': 100},
                'evaluation_data': {'criteria': ['grammar', 'engagement']},
                'expected_recommendations': ['increase max_tokens', 'from 100 to 150']
            },
            {
                'response': 'Error occurred',
                'stats': {'stop_reason': 'error'},
                'evaluation_data': {'criteria': ['grammar']},
                'expected_recommendations': ['model stability', 'connection reliability']
            },
            {
                'response': 'Not JSON',
                'stats': {'stop_reason': 'eos'},
                'evaluation_data': {'criteria': ['grammar']},
                'expected_recommendations': ['json formatting', 'examples']
            }
        ]
        
        for case in test_cases:
            result = controller.validate_evaluation(
                case['response'],
                case['stats'],
                case['evaluation_data']
            )
            
            recommendations_text = ' '.join(result.recommendations).lower()
            for expected_rec in case['expected_recommendations']:
                assert expected_rec.lower() in recommendations_text, \
                    f"Expected recommendation '{expected_rec}' not found in: {result.recommendations}"


class TestQualityReporter:
    """Test QualityReporter class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.metrics = QualityMetrics()
        self.config = QualityControlConfig()
        
        # Add some test data
        self.metrics.total_evaluations = 100
        self.metrics.complete_evaluations = 70
        self.metrics.incomplete_evaluations = 20
        self.metrics.unreliable_evaluations = 8
        self.metrics.unknown_evaluations = 2
        self.metrics.retry_attempts = 15
        self.metrics.successful_retries = 10
        
        # Add stop reason distribution
        self.metrics.stop_reason_distribution = {
            'eos': 65,
            'length': 18,
            'error': 8,
            'timeout': 5,
            'unknown': 4
        }
        
        # Add model quality stats
        self.metrics.model_quality_stats = {
            'gpt-4': {
                'total': 50,
                'complete': 40,
                'incomplete': 8,
                'unreliable': 2,
                'unknown': 0,
                'stop_reasons': {'eos': 35, 'length': 8, 'error': 5, 'timeout': 2}
            },
            'gpt-3.5': {
                'total': 30,
                'complete': 20,
                'incomplete': 7,
                'unreliable': 3,
                'unknown': 0,
                'stop_reasons': {'eos': 18, 'length': 7, 'error': 3, 'timeout': 2}
            },
            'claude': {
                'total': 20,
                'complete': 10,
                'incomplete': 5,
                'unreliable': 3,
                'unknown': 2,
                'stop_reasons': {'eos': 12, 'length': 3, 'error': 0, 'timeout': 1, 'unknown': 4}
            }
        }
        
        self.reporter = QualityReporter(self.metrics, self.config)
    
    def test_quality_reporter_initialization(self):
        """Test QualityReporter initialization."""
        reporter = QualityReporter(self.metrics)
        assert reporter.metrics == self.metrics
        assert reporter.config is not None
        
        # Test with custom config
        custom_config = QualityControlConfig(min_confidence_threshold=0.8)
        reporter_with_config = QualityReporter(self.metrics, custom_config)
        assert reporter_with_config.config.min_confidence_threshold == 0.8
    
    def test_generate_quality_summary_with_data(self):
        """Test generating quality summary with evaluation data."""
        summary = self.reporter.generate_quality_summary()
        
        assert 'summary' in summary
        assert 'total_evaluations' in summary
        assert summary['total_evaluations'] == 100
        
        # Check quality metrics
        quality_metrics = summary['quality_metrics']
        assert 'overall_quality_rate' in quality_metrics
        assert quality_metrics['overall_quality_rate'] == 0.7  # 70/100
        
        # Check category distribution
        category_dist = quality_metrics['category_distribution']
        assert category_dist['complete'] == 0.7
        assert category_dist['incomplete'] == 0.2
        assert category_dist['unreliable'] == 0.08
        assert category_dist['unknown'] == 0.02
        
        # Check retry statistics
        retry_stats = quality_metrics['retry_statistics']
        assert retry_stats['total_retry_attempts'] == 15
        assert retry_stats['successful_retries'] == 10
        assert retry_stats['retry_success_rate'] == 10/15
        
        # Check stop reason analysis
        stop_analysis = summary['stop_reason_analysis']
        assert 'top_stop_reasons' in stop_analysis
        assert len(stop_analysis['top_stop_reasons']) <= 5
        
        # Check model performance
        model_perf = summary['model_performance']
        assert 'total_models' in model_perf
        assert model_perf['total_models'] == 3
        
        # Check recommendations are included by default
        assert 'recommendations' in summary
        assert isinstance(summary['recommendations'], list)
    
    def test_generate_quality_summary_no_data(self):
        """Test generating quality summary with no evaluation data."""
        empty_metrics = QualityMetrics()
        empty_reporter = QualityReporter(empty_metrics)
        
        summary = empty_reporter.generate_quality_summary()
        
        assert summary['total_evaluations'] == 0
        assert 'No evaluations available' in summary['summary']
        assert summary['quality_metrics'] == {}
    
    def test_generate_quality_summary_without_recommendations(self):
        """Test generating quality summary without recommendations."""
        summary = self.reporter.generate_quality_summary(include_recommendations=False)
        
        assert 'recommendations' not in summary or summary['recommendations'] is None
    
    def test_generate_model_analysis_existing_model(self):
        """Test generating model analysis for existing model."""
        analysis = self.reporter.generate_model_analysis('gpt-4')
        
        assert analysis['model'] == 'gpt-4'
        assert 'evaluation_statistics' in analysis
        
        eval_stats = analysis['evaluation_statistics']
        assert eval_stats['total_evaluations'] == 50
        assert eval_stats['quality_rate'] == 0.8  # 40/50
        
        # Check category breakdown
        assert 'category_breakdown' in analysis
        
        # Check stop reason analysis
        stop_analysis = analysis['stop_reason_analysis']
        assert 'stop_reason_distribution' in stop_analysis
        assert len(stop_analysis['stop_reason_distribution']) > 0
        
        # Check quality assessment
        quality_assessment = analysis['quality_assessment']
        assert 'identified_issues' in quality_assessment
        assert 'issue_severity' in quality_assessment
        assert 'confidence_in_analysis' in quality_assessment
        
        # Check recommendations are included by default
        assert 'recommendations' in analysis
    
    def test_generate_model_analysis_nonexistent_model(self):
        """Test generating model analysis for non-existent model."""
        analysis = self.reporter.generate_model_analysis('nonexistent-model')
        
        assert analysis['model'] == 'nonexistent-model'
        assert 'error' in analysis
        assert 'available_models' in analysis
        assert 'gpt-4' in analysis['available_models']
    
    def test_generate_model_analysis_without_recommendations(self):
        """Test generating model analysis without recommendations."""
        analysis = self.reporter.generate_model_analysis('gpt-4', include_recommendations=False)
        
        assert 'recommendations' not in analysis or analysis['recommendations'] is None
    
    def test_analyze_quality_trends(self):
        """Test quality trend analysis."""
        trends = self.reporter.analyze_quality_trends()
        
        assert 'timestamp' in trends
        assert 'analysis_period' in trends
        assert 'overall_trends' in trends
        assert 'quality_distribution_analysis' in trends
        assert 'systematic_issues' in trends
        assert 'trend_insights' in trends
        
        # Check overall trends structure
        overall_trends = trends['overall_trends']
        assert 'overall_quality_rate' in overall_trends
        assert 'best_performing_models' in overall_trends
        assert 'worst_performing_models' in overall_trends
    
    def test_detect_quality_issues_default_threshold(self):
        """Test detecting quality issues with default threshold."""
        issues = self.reporter.detect_quality_issues()
        
        assert isinstance(issues, list)
        
        # Check issue structure if any issues found
        if issues:
            issue = issues[0]
            assert 'type' in issue
            assert 'severity' in issue
            assert 'description' in issue
            assert 'recommendation' in issue
            assert 'detection_timestamp' in issue
            assert 'impact_assessment' in issue
            assert 'urgency' in issue
    
    def test_detect_quality_issues_high_threshold(self):
        """Test detecting quality issues with high severity threshold."""
        issues = self.reporter.detect_quality_issues(severity_threshold="high")
        
        # Should only include high severity issues
        for issue in issues:
            assert issue.get('severity') == 'high'
    
    def test_detect_quality_issues_invalid_threshold(self):
        """Test detecting quality issues with invalid threshold."""
        # Should default to medium threshold for invalid input
        issues = self.reporter.detect_quality_issues(severity_threshold="invalid")
        
        # Should still return a list (may be empty)
        assert isinstance(issues, list)
    
    def test_generate_executive_summary_with_data(self):
        """Test generating executive summary with data."""
        summary = self.reporter.generate_executive_summary()
        
        assert 'timestamp' in summary
        assert 'system_health' in summary
        assert 'key_performance_indicators' in summary
        assert 'critical_issues' in summary
        assert 'action_items' in summary
        assert 'next_review_recommended' in summary
        
        # Check KPIs
        kpis = summary['key_performance_indicators']
        assert 'evaluation_success_rate' in kpis
        assert 'total_evaluations_processed' in kpis
        assert 'models_in_use' in kpis
        assert 'critical_issues_detected' in kpis
        
        assert kpis['evaluation_success_rate'] == 0.7
        assert kpis['total_evaluations_processed'] == 100
        assert kpis['models_in_use'] == 3
    
    def test_generate_executive_summary_no_data(self):
        """Test generating executive summary with no data."""
        empty_metrics = QualityMetrics()
        empty_reporter = QualityReporter(empty_metrics)
        
        summary = empty_reporter.generate_executive_summary()
        
        assert summary['status'] == 'No evaluation data available'
        assert summary['key_metrics'] == {}
        assert summary['action_items'] == []
    
    def test_export_detailed_report_json_format(self):
        """Test exporting detailed report in JSON format."""
        report = self.reporter.export_detailed_report(format_type="json")
        
        assert 'report_metadata' in report
        assert 'executive_summary' in report
        assert 'quality_summary' in report
        assert 'trend_analysis' in report
        assert 'detected_issues' in report
        assert 'model_analyses' in report
        assert 'raw_metrics' in report
        
        # Check metadata
        metadata = report['report_metadata']
        assert metadata['format'] == 'json'
        assert metadata['total_evaluations'] == 100
        
        # Check model analyses for all models
        model_analyses = report['model_analyses']
        assert 'gpt-4' in model_analyses
        assert 'gpt-3.5' in model_analyses
        assert 'claude' in model_analyses
    
    def test_export_detailed_report_summary_format(self):
        """Test exporting detailed report in summary format."""
        report = self.reporter.export_detailed_report(format_type="summary")
        
        assert 'report_metadata' in report
        assert 'executive_summary' in report
        assert 'quality_summary' in report
        assert 'trend_analysis' in report
        assert 'detected_issues' in report
        assert 'model_analyses' in report
        
        # Raw metrics should not be included in summary format
        assert 'raw_metrics' not in report or report['raw_metrics'] is None
        
        # Check metadata
        metadata = report['report_metadata']
        assert metadata['format'] == 'summary'
    
    def test_export_detailed_report_invalid_format(self):
        """Test exporting detailed report with invalid format."""
        with pytest.raises(ValueError, match="Unsupported format type"):
            self.reporter.export_detailed_report(format_type="invalid")
    
    def test_assess_overall_quality_helper(self):
        """Test _assess_overall_quality helper method."""
        # Test different quality rates
        assert self.reporter._assess_overall_quality(0.95) == "excellent"
        assert self.reporter._assess_overall_quality(0.85) == "good"
        assert self.reporter._assess_overall_quality(0.75) == "acceptable"
        assert self.reporter._assess_overall_quality(0.65) == "concerning"
        assert self.reporter._assess_overall_quality(0.45) == "critical"
    
    def test_get_best_performing_model_helper(self):
        """Test _get_best_performing_model helper method."""
        best_model = self.reporter._get_best_performing_model()
        
        # Should be gpt-4 with highest quality rate (40/50 = 0.8)
        assert best_model is not None
        assert best_model['model'] == 'gpt-4'
        assert best_model['quality_rate'] == 0.8
        assert best_model['total_evaluations'] == 50
    
    def test_get_worst_performing_model_helper(self):
        """Test _get_worst_performing_model helper method."""
        worst_model = self.reporter._get_worst_performing_model()
        
        # Should be claude with lowest quality rate (10/20 = 0.5)
        assert worst_model is not None
        assert worst_model['model'] == 'claude'
        assert worst_model['quality_rate'] == 0.5
        assert worst_model['total_evaluations'] == 20
    
    def test_get_performance_status_helper(self):
        """Test _get_performance_status helper method."""
        assert self.reporter._get_performance_status(0.15) == "above_average"
        assert self.reporter._get_performance_status(0.07) == "slightly_above_average"
        assert self.reporter._get_performance_status(0.02) == "average"
        assert self.reporter._get_performance_status(-0.07) == "slightly_below_average"
        assert self.reporter._get_performance_status(-0.15) == "below_average"
    
    def test_calculate_analysis_confidence_helper(self):
        """Test _calculate_analysis_confidence helper method."""
        assert self.reporter._calculate_analysis_confidence(150) == 0.95
        assert self.reporter._calculate_analysis_confidence(75) == 0.85
        assert self.reporter._calculate_analysis_confidence(35) == 0.75
        assert self.reporter._calculate_analysis_confidence(15) == 0.65
        assert self.reporter._calculate_analysis_confidence(8) == 0.55
        assert self.reporter._calculate_analysis_confidence(3) == 0.4
    
    def test_assess_system_health_helper(self):
        """Test _assess_system_health helper method."""
        # Test with no critical issues
        no_critical_issues = []
        assert self.reporter._assess_system_health(0.9, no_critical_issues) == "excellent"
        assert self.reporter._assess_system_health(0.8, no_critical_issues) == "good"
        assert self.reporter._assess_system_health(0.65, no_critical_issues) == "fair"
        assert self.reporter._assess_system_health(0.45, no_critical_issues) == "poor"
        
        # Test with critical issues
        critical_issues = [{'severity': 'high'}]
        assert self.reporter._assess_system_health(0.9, critical_issues) == "critical"
    
    def test_reporter_with_minimal_model_data(self):
        """Test reporter behavior with models having insufficient data."""
        # Create metrics with models having very few evaluations
        minimal_metrics = QualityMetrics()
        minimal_metrics.total_evaluations = 10
        minimal_metrics.complete_evaluations = 7
        minimal_metrics.incomplete_evaluations = 3
        
        minimal_metrics.model_quality_stats = {
            'model_with_few_evals': {
                'total': 3,  # Below minimum threshold of 5
                'complete': 2,
                'incomplete': 1,
                'unreliable': 0,
                'unknown': 0,
                'stop_reasons': {'eos': 2, 'length': 1}
            }
        }
        
        minimal_reporter = QualityReporter(minimal_metrics)
        
        # Best/worst model methods should return None for insufficient data
        assert minimal_reporter._get_best_performing_model() is None
        assert minimal_reporter._get_worst_performing_model() is None
        
        # Model analysis should still work
        analysis = minimal_reporter.generate_model_analysis('model_with_few_evals')
        assert analysis['model'] == 'model_with_few_evals'
        assert 'evaluation_statistics' in analysis
    
    def test_generate_summary_recommendations(self):
        """Test _generate_summary_recommendations helper method."""
        # Test with poor quality metrics
        poor_quality_rate = 0.6
        poor_distribution = {
            'complete': 0.6,
            'incomplete': 0.35,  # High incomplete rate
            'unreliable': 0.05,
            'unknown': 0.0
        }
        poor_stop_reasons = [('length', 35), ('eos', 60)]
        
        recommendations = self.reporter._generate_summary_recommendations(
            poor_quality_rate, poor_distribution, poor_stop_reasons
        )
        
        assert len(recommendations) > 0
        # Should recommend quality improvement and token increase
        rec_text = ' '.join(recommendations)
        assert 'quality rate' in rec_text.lower()
        assert 'incomplete' in rec_text.lower()
    
    def test_generate_model_recommendations(self):
        """Test _generate_model_recommendations helper method."""
        model_summary = {
            'quality_rate': 0.4,  # Poor quality
            'category_distribution': {
                'complete': 0.4,
                'incomplete': 0.45,  # High incomplete
                'unreliable': 0.1,
                'unknown': 0.05
            },
            'issues': ['High incomplete rate']
        }
        
        model_stats = {
            'total': 50,
            'stop_reasons': {
                'length': 22,  # High truncation rate
                'eos': 20,
                'error': 5,
                'timeout': 3
            }
        }
        
        recommendations = self.reporter._generate_model_recommendations(
            'test-model', model_summary, model_stats, -0.15
        )
        
        assert len(recommendations) > 0
        rec_text = ' '.join(recommendations)
        assert 'test-model' in rec_text
        # Should mention quality issues and token adjustments
        assert any('quality' in rec.lower() for rec in recommendations)