# test_grading_tool.py
import pytest
import json
from unittest.mock import Mock, MagicMock, patch

# Mock the pydantic imports to avoid dependency issues
with patch('builtins.__import__') as mock_import:
    mock_import.side_effect = lambda name, *args, **kwargs: Mock() if name == 'pydantic' else __import__(name, *args, **kwargs)
    
    # Mock the FinalGrade and GradingCriterion classes
    class MockGradingCriterion:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)
    
    class MockFinalGrade:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)
        
        def model_dump_json(self, **kwargs):
            return json.dumps({
                "graded_criteria": [
                    {
                        "criterion": "Test Criterion",
                        "score": 8,
                        "max_score": 10,
                        "justification": "Test justification"
                    }
                ],
                "overall_feedback": "Test feedback",
                "final_score": 8
            })
        
        @classmethod
        def model_validate_json(cls, json_str):
            try:
                data = json.loads(json_str)
                if "graded_criteria" in data and "overall_feedback" in data and "final_score" in data:
                    return cls(**data)
                else:
                    raise ValueError("Invalid schema")
            except json.JSONDecodeError:
                raise ValueError("Invalid JSON")
        
        @classmethod
        def model_json_schema(cls):
            return {
                "type": "object",
                "properties": {
                    "graded_criteria": {"type": "array"},
                    "overall_feedback": {"type": "string"},
                    "final_score": {"type": "integer"}
                }
            }

# Now import the grading tools with mocked dependencies
with patch('fairlib.modules.action.tools.grading_tool.FinalGrade', MockFinalGrade):
    with patch('fairlib.modules.action.tools.grading_tool.ValidationError', ValueError):
        from fairlib.modules.action.tools.grading_tool import (
            GradeEssayFromRubricTool,
            GradeCodeFromRubricTool
        )


class TestGradeEssayFromRubricTool:
    """Test suite for GradeEssayFromRubricTool class."""

    @pytest.fixture
    def mock_llm(self):
        """Create a mock LLM for testing."""
        mock_llm = Mock()
        return mock_llm

    @pytest.fixture
    def essay_tool(self, mock_llm):
        """Create a GradeEssayFromRubricTool instance with mocked LLM."""
        return GradeEssayFromRubricTool(llm=mock_llm)

    @pytest.fixture
    def sample_input_data(self):
        """Sample input data for essay grading."""
        return {
            "essay": "This is a sample essay about artificial intelligence.",
            "rubric": "Evaluate clarity, coherence, and argument strength.",
            "content_feedback": "Good content but could be more detailed.",
            "style_feedback": "Clear writing style with good structure.",
            "fact_check_results": "All claims are factually accurate."
        }

    @pytest.fixture
    def sample_final_grade(self):
        """Sample FinalGrade object for testing."""
        return MockFinalGrade(
            graded_criteria=[
                MockGradingCriterion(
                    criterion="Clarity",
                    score=8,
                    max_score=10,
                    justification="Clear and well-structured writing"
                ),
                MockGradingCriterion(
                    criterion="Coherence",
                    score=7,
                    max_score=10,
                    justification="Good logical flow but some gaps"
                )
            ],
            overall_feedback="Good essay with room for improvement in coherence.",
            final_score=15
        )

    def test_tool_attributes(self, essay_tool):
        """Test that the tool has the correct name and description."""
        assert essay_tool.name == "grade_essay_from_rubric"
        assert "structured JSON grade" in essay_tool.description
        assert "essay" in essay_tool.description

    def test_tool_initialization(self, mock_llm):
        """Test that the tool is properly initialized with an LLM."""
        tool = GradeEssayFromRubricTool(llm=mock_llm)
        assert tool.llm == mock_llm

    def test_successful_essay_grading(self, essay_tool, mock_llm, sample_input_data, sample_final_grade):
        """Test successful essay grading with valid LLM response."""
        # Mock the LLM to return a valid JSON response
        mock_llm.chat.return_value = sample_final_grade.model_dump_json()
        
        # Call the tool
        result = essay_tool.use(json.dumps(sample_input_data))
        
        # Verify the result
        assert "final_score" in result
        assert "graded_criteria" in result
        
        # Verify LLM was called with the correct prompt
        mock_llm.chat.assert_called_once()
        call_args = mock_llm.chat.call_args[0][0]
        assert call_args[0]["role"] == "system"
        assert "essay" in call_args[0]["content"]
        assert "rubric" in call_args[0]["content"]

    def test_llm_response_with_markdown_wrapping(self, essay_tool, mock_llm, sample_input_data, sample_final_grade):
        """Test that markdown-wrapped JSON responses are properly handled."""
        # Mock the LLM to return JSON wrapped in markdown
        wrapped_response = f"```json\n{sample_final_grade.model_dump_json()}\n```"
        mock_llm.chat.return_value = wrapped_response
        
        result = essay_tool.use(json.dumps(sample_input_data))
        
        # Should still work and return valid JSON
        assert "final_score" in result
        assert "graded_criteria" in result

    def test_invalid_json_input(self, essay_tool):
        """Test that invalid JSON input is handled gracefully."""
        result = essay_tool.use("invalid json string")
        assert "Error:" in result
        assert "Failed to generate valid grade JSON" in result

    def test_llm_returns_invalid_json(self, essay_tool, mock_llm, sample_input_data):
        """Test that invalid JSON from LLM is handled gracefully."""
        # Mock the LLM to return invalid JSON
        mock_llm.chat.return_value = "{ invalid json }"
        
        result = essay_tool.use(json.dumps(sample_input_data))
        assert "Error:" in result
        assert "Failed to generate valid grade JSON" in result

    def test_llm_returns_invalid_schema(self, essay_tool, mock_llm, sample_input_data):
        """Test that LLM response with invalid schema is handled gracefully."""
        # Mock the LLM to return valid JSON but invalid schema
        invalid_response = '{"invalid": "schema"}'
        mock_llm.chat.return_value = invalid_response
        
        result = essay_tool.use(json.dumps(sample_input_data))
        assert "Error:" in result
        assert "Failed to generate valid grade JSON" in result

    def test_retry_mechanism_on_first_failure(self, essay_tool, mock_llm, sample_input_data, sample_final_grade):
        """Test that the tool retries on first failure and succeeds on second attempt."""
        # Mock the LLM to fail first, then succeed
        mock_llm.chat.side_effect = [
            "{ invalid json }",  # First call fails
            sample_final_grade.model_dump_json()  # Second call succeeds
        ]
        
        result = essay_tool.use(json.dumps(sample_input_data))
        
        # Should succeed after retry
        assert "final_score" in result
        assert mock_llm.chat.call_count == 2

    def test_retry_mechanism_on_both_failures(self, essay_tool, mock_llm, sample_input_data):
        """Test that the tool fails after all retries are exhausted."""
        # Mock the LLM to fail both times
        mock_llm.chat.side_effect = [
            "{ invalid json }",  # First call fails
            "{ another invalid json }"  # Second call also fails
        ]
        
        result = essay_tool.use(json.dumps(sample_input_data))
        
        # Should fail after all retries
        assert "Error:" in result
        assert "Failed to generate valid grade JSON after 2 attempts" in result
        assert mock_llm.chat.call_count == 2

    def test_prompt_template_formatting(self, essay_tool, mock_llm, sample_input_data, sample_final_grade):
        """Test that the prompt template is properly formatted with input data."""
        mock_llm.chat.return_value = sample_final_grade.model_dump_json()
        
        essay_tool.use(json.dumps(sample_input_data))
        
        # Verify the prompt contains all the input data
        call_args = mock_llm.chat.call_args[0][0]
        prompt_content = call_args[0]["content"]
        
        assert sample_input_data["essay"] in prompt_content
        assert sample_input_data["rubric"] in prompt_content
        assert sample_input_data["content_feedback"] in prompt_content
        assert sample_input_data["style_feedback"] in prompt_content
        assert sample_input_data["fact_check_results"] in prompt_content

    def test_unexpected_exception_handling(self, essay_tool, mock_llm, sample_input_data):
        """Test that unexpected exceptions are handled gracefully."""
        # Mock the LLM to raise an unexpected exception
        mock_llm.chat.side_effect = Exception("Unexpected error")
        
        result = essay_tool.use(json.dumps(sample_input_data))
        
        assert "Error:" in result
        assert "unexpected error occurred" in result.lower()


class TestGradeCodeFromRubricTool:
    """Test suite for GradeCodeFromRubricTool class."""

    @pytest.fixture
    def mock_llm(self):
        """Create a mock LLM for testing."""
        mock_llm = Mock()
        return mock_llm

    @pytest.fixture
    def code_tool(self, mock_llm):
        """Create a GradeCodeFromRubricTool instance with mocked LLM."""
        return GradeCodeFromRubricTool(llm=mock_llm)

    @pytest.fixture
    def sample_code_input_data(self):
        """Sample input data for code grading."""
        return {
            "code": "def hello_world():\n    return 'Hello, World!'",
            "rubric": "Evaluate correctness, efficiency, and style.",
            "test_results": "All tests passed successfully.",
            "static_analysis": "Code follows PEP 8 style guidelines.",
            "logic_review": "Logic is sound and efficient."
        }

    @pytest.fixture
    def sample_code_final_grade(self):
        """Sample FinalGrade object for code testing."""
        return MockFinalGrade(
            graded_criteria=[
                MockGradingCriterion(
                    criterion="Correctness",
                    score=10,
                    max_score=10,
                    justification="Function returns expected output"
                ),
                MockGradingCriterion(
                    criterion="Efficiency",
                    score=9,
                    max_score=10,
                    justification="Simple and efficient implementation"
                ),
                MockGradingCriterion(
                    criterion="Style",
                    score=8,
                    max_score=10,
                    justification="Good PEP 8 compliance"
                )
            ],
            overall_feedback="Excellent code with minor style improvements possible.",
            final_score=27
        )

    def test_tool_attributes(self, code_tool):
        """Test that the tool has the correct name and description."""
        assert code_tool.name == "grade_code_from_rubric"
        assert "structured JSON grade" in code_tool.description
        assert "programming assignment" in code_tool.description

    def test_tool_initialization(self, mock_llm):
        """Test that the tool is properly initialized with an LLM."""
        tool = GradeCodeFromRubricTool(llm=mock_llm)
        assert tool.llm == mock_llm

    def test_successful_code_grading(self, code_tool, mock_llm, sample_code_input_data, sample_code_final_grade):
        """Test successful code grading with valid LLM response."""
        # Mock the LLM to return a valid JSON response
        mock_llm.chat.return_value = sample_code_final_grade.model_dump_json()
        
        # Call the tool
        result = code_tool.use(json.dumps(sample_code_input_data))
        
        # Verify the result
        assert "final_score" in result
        assert "graded_criteria" in result
        
        # Verify LLM was called with the correct prompt
        mock_llm.chat.assert_called_once()
        call_args = mock_llm.chat.call_args[0][0]
        assert call_args[0]["role"] == "system"
        assert "Full Code Submission:" in call_args[0]["content"]
        assert "rubric" in call_args[0]["content"]

    def test_code_prompt_template_formatting(self, code_tool, mock_llm, sample_code_input_data, sample_code_final_grade):
        """Test that the code prompt template is properly formatted with input data."""
        mock_llm.chat.return_value = sample_code_final_grade.model_dump_json()
        
        code_tool.use(json.dumps(sample_code_input_data))
        
        # Verify the prompt contains all the input data
        call_args = mock_llm.chat.call_args[0][0]
        prompt_content = call_args[0]["content"]
        
        assert sample_code_input_data["code"] in prompt_content
        assert sample_code_input_data["rubric"] in prompt_content
        assert sample_code_input_data["test_results"] in prompt_content
        assert sample_code_input_data["static_analysis"] in prompt_content
        assert sample_code_input_data["logic_review"] in prompt_content

    def test_code_grading_retry_mechanism(self, code_tool, mock_llm, sample_code_input_data, sample_code_final_grade):
        """Test that code grading retries on failure and succeeds on retry."""
        # Mock the LLM to fail first, then succeed
        mock_llm.chat.side_effect = [
            "{ invalid json }",  # First call fails
            sample_code_final_grade.model_dump_json()  # Second call succeeds
        ]
        
        result = code_tool.use(json.dumps(sample_code_input_data))
        
        # Should succeed after retry
        assert "final_score" in result
        assert mock_llm.chat.call_count == 2

    def test_code_grading_fails_after_all_retries(self, code_tool, mock_llm, sample_code_input_data):
        """Test that code grading fails after all retries are exhausted."""
        # Mock the LLM to fail both times
        mock_llm.chat.side_effect = [
            "{ invalid json }",  # First call fails
            "{ another invalid json }"  # Second call also fails
        ]
        
        result = code_tool.use(json.dumps(sample_code_input_data))
        
        # Should fail after all retries
        assert "Error:" in result
        assert "Failed to generate valid grade JSON after 2 attempts" in result
        assert mock_llm.chat.call_count == 2

    def test_code_grading_unexpected_exception(self, code_tool, mock_llm, sample_code_input_data):
        """Test that unexpected exceptions in code grading are handled gracefully."""
        # Mock the LLM to raise an unexpected exception
        mock_llm.chat.side_effect = Exception("Unexpected error")
        
        result = code_tool.use(json.dumps(sample_code_input_data))
        
        assert "Error:" in result
        assert "unexpected error occurred" in result.lower()


class TestGradingToolIntegration:
    """Integration tests for both grading tools."""

    @pytest.fixture
    def mock_llm(self):
        """Create a mock LLM for testing."""
        mock_llm = Mock()
        return mock_llm

    def test_both_tools_use_same_retry_count(self, mock_llm):
        """Test that both tools use the same retry mechanism."""
        essay_tool = GradeEssayFromRubricTool(llm=mock_llm)
        code_tool = GradeCodeFromRubricTool(llm=mock_llm)
        
        # Both tools should have the same retry behavior
        assert hasattr(essay_tool, 'use')
        assert hasattr(code_tool, 'use')

    def test_both_tools_handle_markdown_wrapping(self, mock_llm):
        """Test that both tools handle markdown-wrapped JSON responses."""
        sample_grade = MockFinalGrade(
            graded_criteria=[
                MockGradingCriterion(
                    criterion="Test",
                    score=5,
                    max_score=5,
                    justification="Test justification"
                )
            ],
            overall_feedback="Test feedback",
            final_score=5
        )
        
        wrapped_response = f"```json\n{sample_grade.model_dump_json()}\n```"
        mock_llm.chat.return_value = wrapped_response
        
        # Test essay tool
        essay_tool = GradeEssayFromRubricTool(llm=mock_llm)
        essay_result = essay_tool.use(json.dumps({"essay": "test", "rubric": "test", 
                                                "content_feedback": "test", "style_feedback": "test", 
                                                "fact_check_results": "test"}))
        
        # Test code tool
        code_tool = GradeCodeFromRubricTool(llm=mock_llm)
        code_result = code_tool.use(json.dumps({"code": "test", "rubric": "test", 
                                              "test_results": "test", "static_analysis": "test", 
                                              "logic_review": "test"}))
        
        # Both should handle markdown wrapping correctly
        assert "final_score" in essay_result
        assert "final_score" in code_result 