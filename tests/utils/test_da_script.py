#!/usr/bin/env python3
"""
Simple test script for DA script functionality
"""

import unittest
import tempfile
import os
import sys
from unittest.mock import patch, mock_open
import subprocess
from unittest.mock import MagicMock

# Add the fairlib/utils directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'fairlib', 'utils'))

# Simple mock functions
def mock_call_llm(agent, prompt):
    """Simple mock LLM call"""
    return "Mock LLM response"

def mock_log_message(*args, **kwargs):
    """Simple mock log message"""
    pass

# Simple logger mock
class MockLogger:
    def error(self, message, *args, **kwargs):
        pass
    def warning(self, message, *args, **kwargs):
        pass
    def info(self, message, *args, **kwargs):
        pass

# Create logger instance
mock_logger = MockLogger()

# Simple config mock
class MockConfig:
    FINAL_MODEL_ASSISTANT = "mock_model"
    JSON_AGENT = "mock_agent"
    DEEPSEEK_32B_MODEL = "mock_deepseek"
    EXTRACT_AGENT = "mock_extract"
    CHART_IMAGE_OUTPUT_FILENAME = "test_chart.png"
    CHART_SCRIPT_FILENAME = "test_da.py"
    MAX_ANSWER_CONTEXT_FOR_CHART_CODE_GEN = 1000
    MAX_EDA_SUMMARY_FOR_CHART_CODE_GEN = 500

# Mock the modules
sys.modules['llm_utils'] = type('MockLLMUtils', (), {
    'call_llm': mock_call_llm,
    'log_message': mock_log_message,
    'logger': mock_logger
})()
sys.modules['llm_config'] = MockConfig()

# Import chart_utils after mocking
from chart_utils import write_da_script, run_da_script_capture_error


class TestDAScript(unittest.TestCase):
    """Tests for DA script functionality"""
    
    def setUp(self):
        """Set up test environment"""
        self.temp_dir = tempfile.mkdtemp()
        self.original_cwd = os.getcwd()
        os.chdir(self.temp_dir)
    
    def tearDown(self):
        """Clean up after tests"""
        os.chdir(self.original_cwd)
        import shutil
        shutil.rmtree(self.temp_dir)
    
    @patch('builtins.open', new_callable=mock_open)
    def test_write_da_script_basic(self, mock_file):
        """Test writing basic DA script"""
        data = {"chart_type": "bar", "labels": ["A", "B"], "values": [10, 20]}
        chart_code = "import matplotlib.pyplot as plt\nplt.bar(labels_data, values_data)\nplt.savefig('test.png')"
        
        write_da_script(data, chart_code)
        
        mock_file.assert_called_once_with("test_da.py", "w", encoding='utf-8')
        mock_file().write.assert_called()
    
    @patch('builtins.open', new_callable=mock_open)
    def test_write_da_script_with_data(self, mock_file):
        """Test writing DA script with data variables"""
        data = {
            "chart_type": "pie",
            "labels": ["Red", "Blue", "Green"],
            "values": [30, 25, 45]
        }
        chart_code = """import matplotlib.pyplot as plt
plt.pie(values_data, labels=labels_data, autopct='%1.1f%%')
plt.title('Color Distribution')
plt.savefig('test_chart.png', bbox_inches='tight', dpi=150)"""
        
        write_da_script(data, chart_code)
        
        mock_file.assert_called_once_with("test_da.py", "w", encoding='utf-8')
        mock_file().write.assert_called()
    
    @patch('subprocess.run')
    def test_run_da_script_success(self, mock_run):
        """Test running DA script successfully"""
        mock_process = MagicMock()
        mock_process.returncode = 0
        mock_process.stdout = "Chart generated successfully"
        mock_run.return_value = mock_process
        
        success, output = run_da_script_capture_error()
        
        self.assertTrue(success)
        self.assertIn("Chart generated successfully", output)
        mock_run.assert_called_once()
    
    @patch('subprocess.run')
    def test_run_da_script_failure(self, mock_run):
        """Test running DA script with failure"""
        mock_run.side_effect = subprocess.CalledProcessError(1, "python test_da.py")
        
        success, output = run_da_script_capture_error()
        
        self.assertFalse(success)
        self.assertIn("Script Execution Error", output)
    
    @patch('subprocess.run')
    def test_run_da_script_file_not_found(self, mock_run):
        """Test running DA script when file is not found"""
        mock_run.side_effect = FileNotFoundError("No such file or directory: 'python'")
        
        success, output = run_da_script_capture_error()
        
        self.assertFalse(success)
        self.assertIn("General script execution error", output)
    
    def test_write_da_script_actual_file(self):
        """Test writing DA script to actual file"""
        data = {"chart_type": "line", "x": [1, 2, 3], "y": [4, 5, 6]}
        chart_code = """import matplotlib.pyplot as plt
plt.plot(x_data, y_data)
plt.title('Line Chart')
plt.xlabel('X Axis')
plt.ylabel('Y Axis')
plt.savefig('test_chart.png', bbox_inches='tight', dpi=150)"""
        
        # Write the script
        write_da_script(data, chart_code)
        
        # Check if file was created
        self.assertTrue(os.path.exists("test_da.py"))
        
        # Read and verify content
        with open("test_da.py", "r") as f:
            content = f.read()
        
        # Should contain the chart code
        self.assertIn("import matplotlib.pyplot as plt", content)
        self.assertIn("plt.plot(x_data, y_data)", content)
        self.assertIn("plt.savefig('test_chart.png'", content)


if __name__ == '__main__':
    unittest.main()
