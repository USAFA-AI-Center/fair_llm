#!/usr/bin/env python3
"""
Integration tests for chart_utils.py that test the full pipeline from data extraction to chart creation.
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

# Mock nuextract functions
class MockNuExtract:
    @staticmethod
    def extract(text, schema, examples=None, **kwargs):
        """Mock nuextract.extract function that returns structured data based on input."""
        if "sales" in text.lower() and "fruit" in text.lower():
            return {
                "chart_type": "bar",
                "labels": ["Apples", "Bananas", "Oranges", "Grapes"],
                "values": [120, 85, 95, 60],
                "x_axis_label": "Fruit Type",
                "y_axis_label": "Sales (units)"
            }
        elif "revenue" in text.lower() and "quarter" in text.lower():
            return {
                "chart_type": "line",
                "labels": ["Q1", "Q2", "Q3", "Q4"],
                "values": [100, 120, 110, 140],
                "x_axis_label": "Quarter",
                "y_axis_label": "Revenue ($K)"
            }
        else:
            return {
                "chart_type": "bar",
                "labels": ["Category A", "Category B", "Category C"],
                "values": [10, 20, 30],
                "x_axis_label": "Categories",
                "y_axis_label": "Values"
            }


class TestChartUtilsIntegration(unittest.TestCase):
    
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
    
    def test_json_extraction_pipeline(self):
        """Test the complete JSON extraction pipeline."""
        # Test data extraction from text
        test_text = "Sales data shows: Apples 120 units, Bananas 85 units, Oranges 95 units, Grapes 60 units"
        
        # Simulate JSON extraction
        extracted_data = {
            "chart_type": "bar",
            "labels": ["Apples", "Bananas", "Oranges", "Grapes"],
            "values": [120, 85, 95, 60],
            "x_axis_label": "Fruit Type",
            "y_axis_label": "Sales (units)"
        }
        
        # Test structured data extraction
        test_answer = f'Here is the extracted data: {json.dumps(extracted_data)}'
        result = extract_structured_data(test_answer, attempt_llm_fix=False)
        
        self.assertEqual(result, extracted_data)
        self.assertIn("chart_type", result)
        self.assertIn("labels", result)
        self.assertIn("values", result)
    
    def test_chart_type_inference_from_nuextract_data(self):
        """Test chart type inference from nuextract data."""
        # Test different chart types
        test_cases = [
            ("Create a pie chart of sales data", "pie"),
            ("Show me a bar chart of revenue", "bar"),
            ("Display a line chart of trends", "line"),
            ("Generate a scatter plot", "scatter"),
            ("Create a histogram", "histogram")
        ]
        
        for query, expected_type in test_cases:
            answer = f"The data shows {expected_type} chart information"
            result = infer_chart_type(query, answer)
            self.assertEqual(result, expected_type)
    
    def test_different_chart_types_with_nuextract_data(self):
        """Test different chart types with nuextract data."""
        test_cases = [
            ("Create a bar chart", "bar"),
            ("Create a pie chart", "pie"),
            ("Create a line chart", "line"),
            ("Create a scatter plot", "scatter"),
            ("Create a histogram", "histogram")
        ]
        
        for query, expected_type in test_cases:
            # Simulate extracted data
            extracted_data = {
                "chart_type": expected_type,
                "labels": ["A", "B", "C"],
                "values": [10, 20, 30]
            }
            
            # Test chart type inference
            answer = f"Here is the {expected_type} chart data"
            inferred_type = infer_chart_type(query, answer)
            
            self.assertEqual(inferred_type, expected_type)
    
    def test_error_handling_in_pipeline(self):
        """Test error handling throughout the pipeline."""
        # Test with invalid JSON
        invalid_json_text = "Here is some data: {invalid json"
        result = extract_structured_data(invalid_json_text, attempt_llm_fix=False)
        self.assertEqual(result, {})
        
        # Test with invalid chart code
        invalid_code = "import matplotlib.pyplot as plt\nplt.plot([1,2,3\nplt.savefig('test.png')"
        result = validate_chart_code(invalid_code)
        self.assertFalse(result)
        
        # Test script execution failure
        with patch('subprocess.run') as mock_run:
            mock_run.side_effect = subprocess.CalledProcessError(1, "python test_da.py")
            success, output = run_da_script_capture_error()
            self.assertFalse(success)
            self.assertIn("Script Execution Error", output)
    
    @patch('chart_utils.call_llm')
    def test_full_chart_generation_pipeline(self, mock_call_llm):
        """Test the complete pipeline from JSON extraction to chart generation."""
        # Set up the mock to return proper chart code
        mock_call_llm.return_value = """```python
import matplotlib.pyplot as plt
plt.bar(labels_data, values_data)
plt.title('Bar Chart')
plt.xlabel('Categories')
plt.ylabel('Values')
plt.savefig('test_chart.png', bbox_inches='tight', dpi=150)
```"""
        
        # Simulate extracted data from nuextract
        extracted_data = {
            "chart_type": "bar",
            "labels": ["Apples", "Bananas", "Oranges", "Grapes"],
            "values": [120, 85, 95, 60],
            "x_axis_label": "Fruit Type",
            "y_axis_label": "Sales (units)"
        }
        
        # Test the full pipeline
        user_query = "Create a bar chart of fruit sales"
        final_answer_text = "The sales data shows various fruit sales figures."
        chart_eda_summary = "EDA shows bar chart data with fruit categories and sales values."
        data_vars_info = "Data variables: labels_data, values_data"
        actual_chart_type = "bar"
        json_extracted_data_is_sufficient = True
        
        # Generate chart code (this will use the mocked call_llm)
        chart_code = generate_code_for_chart_visualization(
            final_answer_text, chart_eda_summary, data_vars_info,
            user_query, actual_chart_type, json_extracted_data_is_sufficient
        )
        
        # Verify the chart code was generated
        self.assertIsInstance(chart_code, str)
        self.assertIn("import matplotlib.pyplot as plt", chart_code)
        self.assertIn("plt.savefig", chart_code)
        
        # Test chart generation with mocked file operations
        with patch('chart_utils.write_da_script') as mock_write, \
             patch('chart_utils.run_da_script_capture_error') as mock_run, \
             patch('os.path.exists') as mock_exists, \
             patch('os.path.getsize') as mock_getsize:
            
            mock_exists.return_value = True
            mock_getsize.return_value = 1024
            mock_run.return_value = (True, "Chart generated successfully")
            
            # Generate the actual chart
            success, output = generate_chart(chart_code, extracted_data)
            
            # Verify the pipeline worked
            self.assertTrue(success)
            self.assertIsInstance(output, str)
            
            # Verify the mocks were called correctly
            mock_write.assert_called_once()
            mock_run.assert_called_once()
    
    def test_nuextract_to_chart_utils_integration(self):
        """Test integration between nuextract output and chart_utils processing."""
        # Simulate nuextract output
        nuextract_schema = {
            "type": "object",
            "properties": {
                "chart_type": {"type": "string"},
                "labels": {"type": "array", "items": {"type": "string"}},
                "values": {"type": "array", "items": {"type": "number"}},
                "x_axis_label": {"type": "string"},
                "y_axis_label": {"type": "string"}
            }
        }
        
        # Mock nuextract extraction
        with patch('nuextract.extract', side_effect=MockNuExtract.extract):
            # Simulate extracting data from a text file
            text_content = "Sales data shows: Apples 120 units, Bananas 85 units, Oranges 95 units, Grapes 60 units"
            
            # This would be the nuextract call
            extracted_data = MockNuExtract.extract(text_content, nuextract_schema)
            
            # Now test chart_utils processing
            self.assertIsInstance(extracted_data, dict)
            self.assertIn("chart_type", extracted_data)
            self.assertIn("labels", extracted_data)
            self.assertIn("values", extracted_data)
            
            # Test chart type inference
            query = "Show me the sales data"
            answer = f"The extracted data: {json.dumps(extracted_data)}"
            chart_type = infer_chart_type(query, answer)
            
            # Should infer the correct chart type
            self.assertEqual(chart_type, extracted_data["chart_type"])
    
    @patch('chart_utils.write_da_script')
    @patch('chart_utils.run_da_script_capture_error')
    @patch('os.path.exists')
    @patch('os.path.getsize')
    def test_chart_creation_with_nuextract_data(self, mock_getsize, mock_exists, mock_run_script, mock_write_script):
        """Test actual chart creation using data extracted by nuextract."""
        # Mock successful script execution
        mock_exists.return_value = True
        mock_getsize.return_value = 1024
        mock_run_script.return_value = (True, "Chart created successfully")
        
        # Simulate nuextract extracted data
        nuextract_data = {
            "chart_type": "bar",
            "labels": ["Q1", "Q2", "Q3", "Q4"],
            "values": [100, 120, 110, 140],
            "x_axis_label": "Quarter",
            "y_axis_label": "Revenue ($K)"
        }
        
        # Generate chart code
        chart_code = """import matplotlib.pyplot as plt
plt.bar(labels_data, values_data)
plt.title('Quarterly Revenue')
plt.xlabel('Quarter')
plt.ylabel('Revenue ($K)')
plt.savefig('test_chart.png', bbox_inches='tight', dpi=150)"""
        
        # Test chart generation
        success, output = generate_chart(chart_code, nuextract_data)
        
        # Verify success
        self.assertTrue(success)
        self.assertIsInstance(output, str)
        
        # Verify mocks were called
        mock_write_script.assert_called_once_with(nuextract_data, chart_code)
        mock_run_script.assert_called_once()


if __name__ == '__main__':
    unittest.main()
