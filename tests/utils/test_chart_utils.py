#!/usr/bin/env python3
"""
Unit tests for chart_utils.py
"""

import unittest
import json
import tempfile
import os
import sys
from unittest.mock import patch, MagicMock, mock_open
import subprocess

# Add the fairlib/utils directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'fairlib', 'utils'))

# Simple mock functions
def mock_call_llm(agent, prompt):
    """Mock LLM call that returns appropriate responses based on the prompt"""
    if "bar chart" in prompt.lower():
        return """```python
import matplotlib.pyplot as plt
plt.bar(labels_data, values_data)
plt.title('Bar Chart')
plt.xlabel('Categories')
plt.ylabel('Values')
plt.savefig('test_chart.png', bbox_inches='tight', dpi=150)
```"""
    elif "pie chart" in prompt.lower():
        return """```python
import matplotlib.pyplot as plt
plt.pie(values_data, labels=labels_data, autopct='%1.1f%%')
plt.title('Pie Chart')
plt.savefig('test_chart.png', bbox_inches='tight', dpi=150)
```"""
    elif "line chart" in prompt.lower():
        return """```python
import matplotlib.pyplot as plt
plt.plot(x_data, y_data)
plt.title('Line Chart')
plt.xlabel('X Axis')
plt.ylabel('Y Axis')
plt.savefig('test_chart.png', bbox_inches='tight', dpi=150)
```"""
    else:
        return """```python
import matplotlib.pyplot as plt
plt.bar(labels_data, values_data)
plt.title('Chart')
plt.savefig('test_chart.png', bbox_inches='tight', dpi=150)
```"""

def mock_log_message(*args, **kwargs):
    """Mock log message function"""
    pass

# Simple logger mock
class MockLogger:
    def error(self, *args, **kwargs):
        pass
    
    def warning(self, *args, **kwargs):
        pass
    
    def info(self, *args, **kwargs):
        pass

# Mock configuration
class MockLLMConfig:
    FINAL_MODEL_ASSISTANT = "mock_final_model"
    JSON_AGENT = "mock_json_agent"
    DEEPSEEK_32B_MODEL = "mock_deepseek_model"
    EXTRACT_AGENT = "mock_extract_agent"
    CHART_IMAGE_OUTPUT_FILENAME = "test_chart.png"
    CHART_SCRIPT_FILENAME = "test_da.py"
    MAX_ANSWER_CONTEXT_FOR_CHART_CODE_GEN = 1000
    MAX_EDA_SUMMARY_FOR_CHART_CODE_GEN = 500

# Create mock modules
class MockLLMUtilsModule:
    def __init__(self):
        self.call_llm = mock_call_llm
        self.log_message = mock_log_message
        self.logger = MockLogger()

# Mock the imports before importing chart_utils
mock_llm_utils = MockLLMUtilsModule()
sys.modules['llm_utils'] = mock_llm_utils
sys.modules['llm_config'] = MockLLMConfig()

# Import chart_utils after mocking
from chart_utils import (
    extract_structured_data,
    extract_json_from_final_answer,
    perform_chart_focused_eda,
    infer_chart_type,
    clean_llm_code,
    validate_chart_code,
    write_da_script,
    run_da_script_capture_error,
    generate_chart,
    generate_code_for_chart_visualization,
    fix_chart_code_llm
)


class TestChartUtils(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.temp_dir = tempfile.mkdtemp()
        self.original_cwd = os.getcwd()
        os.chdir(self.temp_dir)
    
    def tearDown(self):
        """Clean up after each test method."""
        os.chdir(self.original_cwd)
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_extract_structured_data_valid_json(self):
        """Test extracting structured data from valid JSON."""
        test_answer = 'Here is the data: {"x": [1, 2, 3], "y": [4, 5, 6], "chart_type": "line"}'
        result = extract_structured_data(test_answer, attempt_llm_fix=False)
        expected = {"x": [1, 2, 3], "y": [4, 5, 6], "chart_type": "line"}
        self.assertEqual(result, expected)
    
    def test_extract_structured_data_invalid_json(self):
        """Test extracting structured data from invalid JSON."""
        test_answer = 'Here is the data: {"x": [1, 2, 3], "y": [4, 5, 6], "chart_type": "line"'
        result = extract_structured_data(test_answer, attempt_llm_fix=False)
        self.assertEqual(result, {})
    
    def test_extract_structured_data_no_json(self):
        """Test extracting structured data when no JSON is present."""
        test_answer = 'This is just plain text with no JSON'
        result = extract_structured_data(test_answer, attempt_llm_fix=False)
        self.assertEqual(result, {})
    
    def test_extract_json_from_final_answer(self):
        """Test extracting JSON from final answer."""
        test_answer = 'Final result: {"labels": ["A", "B"], "values": [10, 20]}'
        with patch('chart_utils.extract_structured_data') as mock_extract:
            mock_extract.return_value = {"labels": ["A", "B"], "values": [10, 20]}
            result = extract_json_from_final_answer(test_answer)
            mock_extract.assert_called_once_with(test_answer, attempt_llm_fix=True)
            self.assertEqual(result, {"labels": ["A", "B"], "values": [10, 20]})
    
    def test_perform_chart_focused_eda_with_documents(self):
        """Test performing chart-focused EDA with documents."""
        documents = ["Document 1 with data: apples=10, bananas=20", "Document 2 with data: oranges=15"]
        query = "Show me a bar chart of fruit sales"
        
        with patch('chart_utils.call_llm') as mock_call_llm:
            mock_call_llm.return_value = "EDA summary with chart data"
            result = perform_chart_focused_eda(documents, query)
            
            self.assertIn("EDA summary", result)
            mock_call_llm.assert_called_once()
    
    def test_perform_chart_focused_eda_no_documents(self):
        """Test performing chart-focused EDA with no documents."""
        documents = []
        query = "Show me a chart"
        
        result = perform_chart_focused_eda(documents, query)
        self.assertIn("No documents were available", result)
    
    def test_infer_chart_type_from_query(self):
        """Test inferring chart type from query keywords."""
        query = "Create a pie chart of sales data"
        answer = "Some answer text"
        
        result = infer_chart_type(query, answer)
        self.assertEqual(result, "pie")
    
    def test_infer_chart_type_from_answer(self):
        """Test inferring chart type from answer text."""
        query = "Show me the data"
        answer = "Here is a bar chart showing the results"
        
        result = infer_chart_type(query, answer)
        self.assertEqual(result, "bar")
    
    def test_infer_chart_type_default(self):
        """Test inferring chart type when no keywords found."""
        query = "Show me some data"
        answer = "Here is some data"
        
        result = infer_chart_type(query, answer)
        self.assertEqual(result, "bar")  # Default chart type
    
    def test_clean_llm_code_basic(self):
        """Test basic LLM code cleaning."""
        raw_code = "```python\nimport matplotlib.pyplot as plt\nplt.plot([1,2,3])\n```"
        result = clean_llm_code(raw_code)
        self.assertIn("import matplotlib.pyplot as plt", result)
        self.assertIn("plt.plot([1,2,3])", result)
        self.assertNotIn("```python", result)
        self.assertNotIn("```", result)
    
    def test_clean_llm_code_with_explanation(self):
        """Test cleaning LLM code with explanatory text."""
        raw_code = "Here's the code:\n```python\nimport matplotlib.pyplot as plt\nplt.plot([1,2,3])\n```\nThis will create a line chart."
        result = clean_llm_code(raw_code)
        self.assertIn("This will create a line chart.", result)
    
    def test_validate_chart_code_valid(self):
        """Test validating valid chart code."""
        valid_code = "import matplotlib.pyplot as plt\nplt.plot([1,2,3])\nplt.savefig('test.png')"
        result = validate_chart_code(valid_code)
        self.assertTrue(result)
    
    def test_validate_chart_code_invalid_syntax(self):
        """Test validating invalid chart code."""
        invalid_code = "import matplotlib.pyplot as plt\nplt.plot([1,2,3\nplt.savefig('test.png')"  # Missing closing bracket
        result = validate_chart_code(invalid_code)
        self.assertFalse(result)
    
    @patch('builtins.open', new_callable=mock_open)
    def test_write_da_script(self, mock_file):
        """Test writing DA script."""
        data = {"chart_type": "bar", "labels": ["A", "B"], "values": [10, 20]}
        chart_code = "import matplotlib.pyplot as plt\nplt.bar(labels_data, values_data)\nplt.savefig('test.png')"
        
        write_da_script(data, chart_code)
        
        mock_file.assert_called_once_with("test_da.py", "w", encoding='utf-8')
        mock_file().write.assert_called()
    
    @patch('subprocess.run')
    def test_run_da_script_capture_error_success(self, mock_run):
        """Test running DA script successfully."""
        mock_process = MagicMock()
        mock_process.returncode = 0
        mock_process.stdout = "Script executed successfully"
        mock_run.return_value = mock_process
        
        success, output = run_da_script_capture_error()
        
        self.assertTrue(success)
        self.assertIn("Script executed successfully", output)
        mock_run.assert_called_once()
    
    @patch('subprocess.run')
    def test_run_da_script_capture_error_failure(self, mock_run):
        """Test running DA script with failure."""
        mock_run.side_effect = subprocess.CalledProcessError(1, "python test_da.py")
        
        success, output = run_da_script_capture_error()
        
        self.assertFalse(success)
        self.assertIn("Script Execution Error", output)
    
    @patch('chart_utils.write_da_script')
    @patch('chart_utils.run_da_script_capture_error')
    @patch('os.path.exists')
    @patch('os.path.getsize')
    def test_generate_chart_success(self, mock_getsize, mock_exists, mock_run_script, mock_write_script):
        """Test generating chart successfully."""
        mock_exists.return_value = True
        mock_getsize.return_value = 1024  # Valid image size
        mock_run_script.return_value = (True, "Success")
        
        chart_code = "import matplotlib.pyplot as plt\nplt.plot([1,2,3])"
        data = {"chart_type": "line"}
        
        success, output = generate_chart(chart_code, data)
        
        self.assertTrue(success)
        mock_write_script.assert_called_once_with(data, chart_code)
        mock_run_script.assert_called_once()
    
    @patch('chart_utils.write_da_script')
    @patch('chart_utils.run_da_script_capture_error')
    @patch('os.path.exists')
    def test_generate_chart_no_image(self, mock_exists, mock_run_script, mock_write_script):
        """Test generating chart when no image is created."""
        mock_exists.return_value = False
        mock_run_script.return_value = (True, "Success")
        
        chart_code = "import matplotlib.pyplot as plt\nplt.plot([1,2,3])"
        data = {"chart_type": "line"}
        
        success, output = generate_chart(chart_code, data)
        
        self.assertFalse(success)
        self.assertIn("not saved correctly", output)
    
    @patch('chart_utils.call_llm')
    def test_generate_code_for_chart_visualization(self, mock_call_llm):
        """Test generating code for chart visualization."""
        mock_call_llm.return_value = "import matplotlib.pyplot as plt\nplt.bar(labels_data, values_data)\nplt.savefig('test.png')"
        
        final_answer_text = "The sales data shows..."
        chart_eda_summary = "EDA shows bar chart data"
        data_vars_info = "Data variables info"
        user_query = "Show me a bar chart"
        actual_chart_type = "bar"
        json_extracted_data_is_sufficient = True
        
        result = generate_code_for_chart_visualization(
            final_answer_text, chart_eda_summary, data_vars_info,
            user_query, actual_chart_type, json_extracted_data_is_sufficient
        )
        
        self.assertIn("import matplotlib.pyplot as plt", result)
        mock_call_llm.assert_called()
    
    @patch('chart_utils.call_llm')
    def test_fix_chart_code_llm(self, mock_call_llm):
        """Test fixing chart code using LLM."""
        mock_call_llm.return_value = "import matplotlib.pyplot as plt\nplt.bar(labels_data, values_data)\nplt.savefig('test.png')"
        
        original_code = "import matplotlib.pyplot as plt\nplt.bar(labels_data, values_data)"
        error_message = "NameError: name 'labels_data' is not defined"
        user_query = "Show me a bar chart"
        chart_type = "bar"
        data_vars_info_str = "Data variables info"
        json_extracted_data_is_sufficient = True
        
        result = fix_chart_code_llm(
            original_code, error_message, user_query, chart_type,
            data_vars_info_str, json_extracted_data_is_sufficient
        )
        
        self.assertIn("import matplotlib.pyplot as plt", result)
        mock_call_llm.assert_called()
    
    def test_infer_chart_type_distribution(self):
        """Test inferring histogram chart type."""
        query = "Show me some data"
        answer = "The distribution of data shows..."
        
        result = infer_chart_type(query, answer)
        self.assertEqual(result, "histogram")
    
    def test_infer_chart_type_correlation(self):
        """Test inferring scatter plot chart type."""
        query = "Show me some data"
        answer = "The correlation between variables shows..."
        
        result = infer_chart_type(query, answer)
        self.assertEqual(result, "scatter")
    
    def test_infer_chart_type_trend(self):
        """Test inferring line chart type for time series."""
        query = "Show me the trend over time"
        answer = "The time series data shows..."
        
        result = infer_chart_type(query, answer)
        self.assertEqual(result, "line")


if __name__ == '__main__':
    unittest.main()
