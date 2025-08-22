#!/usr/bin/env python3
"""
Integration tests for chart_utils.py that test the full pipeline from nuextract JSON extraction to chart creation.
"""

import unittest
import json
import tempfile
import os
import sys
from unittest.mock import patch, MagicMock, mock_open
import subprocess

# Add the fairlib/utils directory to the path so we can import chart_utils and nuextract
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'fairlib', 'utils'))

# Mock the dependencies that might not be available
def mock_call_llm(*args, **kwargs):
    # Return realistic chart code based on the prompt
    prompt = args[1] if len(args) > 1 else kwargs.get('prompt', '')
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
    pass

# Create a proper logger mock
logger = MagicMock()
logger.error = MagicMock(side_effect=lambda x: None)
logger.warning = MagicMock(side_effect=lambda x: None)
logger.info = MagicMock(side_effect=lambda x: None)

class MockLLMConfig:
    FINAL_MODEL_ASSISTANT = "mock_final_model"
    JSON_AGENT = "mock_json_agent"
    DEEPSEEK_32B_MODEL = "mock_deepseek_model"
    EXTRACT_AGENT = "mock_extract_agent"
    CHART_IMAGE_OUTPUT_FILENAME = "test_chart.png"
    CHART_SCRIPT_FILENAME = "test_da.py"
    MAX_ANSWER_CONTEXT_FOR_CHART_CODE_GEN = 1000
    MAX_EDA_SUMMARY_FOR_CHART_CODE_GEN = 500

# Mock the imports
mock_llm_utils = type('MockLLMUtilsModule', (), {
    'call_llm': mock_call_llm,
    'log_message': mock_log_message,
    'logger': logger
})()
sys.modules['llm_utils'] = mock_llm_utils
sys.modules['llm_config'] = MockLLMConfig()

# Now import the modules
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
                "x": ["Q1", "Q2", "Q3", "Q4"],
                "y": [100000, 120000, 110000, 140000],
                "x_axis_label": "Quarter",
                "y_axis_label": "Revenue ($)"
            }
        elif "market share" in text.lower():
            return {
                "chart_type": "pie",
                "labels": ["Company A", "Company B", "Company C", "Others"],
                "values": [35, 25, 20, 20],
                "title": "Market Share Distribution"
            }
        else:
            return {
                "chart_type": "bar",
                "labels": ["Category 1", "Category 2", "Category 3"],
                "values": [10, 20, 15],
                "x_axis_label": "Categories",
                "y_axis_label": "Values"
            }
    
    @staticmethod
    def extract_from_file(file_path, schema, examples=None, **kwargs):
        """Mock nuextract.extract_from_file function."""
        # Read mock content based on file extension
        if file_path.endswith('.txt'):
            content = "Sales data shows: Apples 120 units, Bananas 85 units, Oranges 95 units, Grapes 60 units"
        elif file_path.endswith('.json'):
            content = '{"data": "Revenue by quarter: Q1 $100k, Q2 $120k, Q3 $110k, Q4 $140k"}'
        else:
            content = "Market share data: Company A 35%, Company B 25%, Company C 20%, Others 20%"
        
        return MockNuExtract.extract(content, schema, examples, **kwargs)


class TestChartUtilsIntegration(unittest.TestCase):
    """Integration tests for the complete chart generation pipeline."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.temp_dir = tempfile.mkdtemp()
        self.original_cwd = os.getcwd()
        os.chdir(self.temp_dir)
        
        # Create mock data files for testing
        self.create_mock_data_files()
    
    def tearDown(self):
        """Clean up after each test method."""
        os.chdir(self.original_cwd)
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def create_mock_data_files(self):
        """Create mock data files for testing."""
        # Create a mock text file with sales data
        with open("sales_data.txt", "w") as f:
            f.write("Fruit Sales Report:\n")
            f.write("Apples: 120 units sold\n")
            f.write("Bananas: 85 units sold\n")
            f.write("Oranges: 95 units sold\n")
            f.write("Grapes: 60 units sold\n")
        
        # Create a mock JSON file with revenue data
        with open("revenue_data.json", "w") as f:
            json.dump({
                "revenue_data": {
                    "Q1": 100000,
                    "Q2": 120000,
                    "Q3": 110000,
                    "Q4": 140000
                }
            }, f)
        
        # Create a mock CSV-like file with market share data
        with open("market_share.csv", "w") as f:
            f.write("Company,Market Share\n")
            f.write("Company A,35\n")
            f.write("Company B,25\n")
            f.write("Company C,20\n")
            f.write("Others,20\n")
    
    @patch('chart_utils.extract_structured_data')
    def test_json_extraction_pipeline(self, mock_extract):
        """Test the JSON extraction pipeline from nuextract to chart_utils."""
        # Mock the extract_structured_data to simulate nuextract output
        mock_extract.return_value = {
            "chart_type": "bar",
            "labels": ["Apples", "Bananas", "Oranges", "Grapes"],
            "values": [120, 85, 95, 60],
            "x_axis_label": "Fruit Type",
            "y_axis_label": "Sales (units)"
        }
        
        # Simulate text that would come from nuextract
        nuextract_output = "Here is the extracted data: {\"chart_type\": \"bar\", \"labels\": [\"Apples\", \"Bananas\", \"Oranges\", \"Grapes\"], \"values\": [120, 85, 95, 60]}"
        
        # Test the extraction pipeline
        extracted_data = extract_json_from_final_answer(nuextract_output)
        
        # Verify the extraction worked
        self.assertIsInstance(extracted_data, dict)
        self.assertEqual(extracted_data["chart_type"], "bar")
        self.assertEqual(extracted_data["labels"], ["Apples", "Bananas", "Oranges", "Grapes"])
        self.assertEqual(extracted_data["values"], [120, 85, 95, 60])
        
        # Verify the mock was called
        mock_extract.assert_called_once()
    
    def test_chart_type_inference_from_nuextract_data(self):
        """Test chart type inference based on nuextract extracted data."""
        # Test with bar chart data
        bar_data = {
            "chart_type": "bar",
            "labels": ["A", "B", "C"],
            "values": [10, 20, 15]
        }
        
        query = "Show me the sales data"
        answer = f"The data shows: {json.dumps(bar_data)}"
        
        chart_type = infer_chart_type(query, answer)
        self.assertEqual(chart_type, "bar")
        
        # Test with pie chart data - need to include "pie chart" in the text
        pie_data = {
            "chart_type": "pie",
            "labels": ["A", "B", "C"],
            "values": [30, 40, 30]
        }
        
        query = "Show me the market share"
        answer = f"The market share data shows a pie chart: {json.dumps(pie_data)}"
        
        chart_type = infer_chart_type(query, answer)
        self.assertEqual(chart_type, "pie")
    
    def test_full_chart_generation_pipeline(self):
        """Test the complete pipeline from JSON extraction to chart generation."""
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
        self.assertIn("Chart created successfully", output)
        
        # Verify the script was written and executed
        mock_write_script.assert_called_once_with(nuextract_data, chart_code)
        mock_run_script.assert_called_once()
    
    def test_error_handling_in_pipeline(self):
        """Test error handling in the JSON extraction and chart generation pipeline."""
        # Test with invalid JSON from nuextract
        invalid_json_text = "Here is some text with invalid JSON: {chart_type: bar, labels: [A, B, C]}"
        
        # Test extraction with invalid JSON
        extracted_data = extract_structured_data(invalid_json_text, attempt_llm_fix=False)
        self.assertEqual(extracted_data, {})
        
        # Test with insufficient data
        insufficient_data = {
            "chart_type": "bar",
            "labels": ["A", "B"],  # Only 2 labels
            "values": [10]  # Only 1 value - mismatch
        }
        
        # This should still work but with warnings
        query = "Show me the data"
        answer = f"The data: {json.dumps(insufficient_data)}"
        chart_type = infer_chart_type(query, answer)
        self.assertEqual(chart_type, "bar")  # Should still infer bar chart
    
    def test_different_chart_types_with_nuextract_data(self):
        """Test different chart types with data extracted by nuextract."""
        test_cases = [
            {
                "data": {"chart_type": "pie", "labels": ["A", "B", "C"], "values": [30, 40, 30]},
                "query": "Show me the market share",
                "expected_type": "pie"
            },
            {
                "data": {"chart_type": "line", "x": ["Jan", "Feb", "Mar"], "y": [10, 15, 12]},
                "query": "Show me the trend",
                "expected_type": "line"
            },
            {
                "data": {"chart_type": "scatter", "x": [1, 2, 3, 4], "y": [2, 4, 1, 5]},
                "query": "Show me the correlation",
                "expected_type": "scatter"
            }
        ]
        
        for test_case in test_cases:
            with self.subTest(chart_type=test_case["data"]["chart_type"]):
                query = test_case["query"]
                # Include chart type keywords in the answer for proper inference
                if test_case["expected_type"] == "pie":
                    answer = f"The data shows a pie chart: {json.dumps(test_case['data'])}"
                elif test_case["expected_type"] == "line":
                    answer = f"The data shows a line chart: {json.dumps(test_case['data'])}"
                elif test_case["expected_type"] == "scatter":
                    answer = f"The data shows a scatter plot: {json.dumps(test_case['data'])}"
                else:
                    answer = f"The data shows: {json.dumps(test_case['data'])}"
                
                chart_type = infer_chart_type(query, answer)
                self.assertEqual(chart_type, test_case["expected_type"])


if __name__ == '__main__':
    unittest.main()
