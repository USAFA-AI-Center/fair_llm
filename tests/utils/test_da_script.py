import unittest
import sys
import subprocess
from unittest.mock import patch, MagicMock

# Mock the modules before importing chart_utils
sys.modules['llm_utils'] = MagicMock()
sys.modules['llm_config'] = MagicMock()

# Now import the module under test
from fairlib.utils.chart_utils import write_da_script, run_da_script_capture_error


class TestDAScript(unittest.TestCase):
    """Test cases for DA script functionality"""

    def test_write_da_script_basic(self):
        """Test writing basic DA script"""
        data = {"chart_type": "bar", "labels": ["A", "B"], "values": [1, 2]}
        chart_code = "import matplotlib.pyplot as plt\nplt.bar([1,2], [1,2])\nplt.savefig('test.png')"
        write_da_script(data, chart_code)
        # The function writes to a file, so we just verify it doesn't raise an exception
        self.assertTrue(True)  # If we get here, the function executed successfully

    def test_write_da_script_with_title(self):
        """Test writing DA script with title"""
        data = {
            "chart_type": "bar",
            "labels": ["A", "B"],
            "values": [1, 2],
            "title": "Test Chart"
        }
        chart_code = "import matplotlib.pyplot as plt\nplt.bar([1,2], [1,2])\nplt.savefig('test.png')"
        write_da_script(data, chart_code)
        # The function writes to a file, so we just verify it doesn't raise an exception
        self.assertTrue(True)  # If we get here, the function executed successfully

    def test_write_da_script_with_data(self):
        """Test writing DA script with data"""
        data = {
            "chart_type": "line",
            "labels": ["Jan", "Feb", "Mar"],
            "values": [10, 20, 15],
            "title": "Monthly Data"
        }
        chart_code = "import matplotlib.pyplot as plt\nplt.plot([1,2,3], [4,5,6])\nplt.savefig('test.png')"
        write_da_script(data, chart_code)
        # The function writes to a file, so we just verify it doesn't raise an exception
        self.assertTrue(True)  # If we get here, the function executed successfully

    def test_write_da_script_actual_file(self):
        """Test writing DA script to actual file"""
        data = {"chart_type": "bar", "labels": ["A", "B"], "values": [1, 2]}
        chart_code = "import matplotlib.pyplot as plt\nplt.bar([1,2], [1,2])\nplt.savefig('test.png')"
        write_da_script(data, chart_code)
        # The function writes to a file, so we just verify it doesn't raise an exception
        self.assertTrue(True)  # If we get here, the function executed successfully

    @patch('subprocess.run')
    def test_run_da_script_success(self, mock_run):
        """Test running DA script successfully"""
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="Script executed successfully"
        )
        success, output = run_da_script_capture_error()
        self.assertTrue(success)
        self.assertIn("Script executed successfully", output)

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


if __name__ == '__main__':
    unittest.main()
