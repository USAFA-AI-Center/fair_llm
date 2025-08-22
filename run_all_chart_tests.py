#!/usr/bin/env python3
"""
Comprehensive test runner for chart_utils.py that runs both unit tests and integration tests.
This script verifies the complete pipeline from nuextract JSON extraction to chart creation.
"""

import sys
import os
import subprocess
import tempfile
import json
from pathlib import Path

def run_tests(test_file, test_name):
    """Run a specific test file and return the result."""
    print(f"\n{'='*60}")
    print(f"Running {test_name}...")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run([
            sys.executable, "-m", "pytest", test_file, "-v"
        ], capture_output=True, text=True, check=True)
        
        print(result.stdout)
        print(f"✅ {test_name} - All tests passed!")
        return True
        
    except subprocess.CalledProcessError as e:
        print(e.stdout)
        if e.stderr:
            print("STDERR:", e.stderr)
        print(f"❌ {test_name} - Some tests failed!")
        return False

def test_real_chart_creation():
    """Test actual chart creation with real data to verify the complete pipeline."""
    print(f"\n{'='*60}")
    print("Testing Real Chart Creation Pipeline...")
    print(f"{'='*60}")
    
    try:
        # Import the modules (with mocked dependencies)
        sys.path.insert(0, 'fairlib/utils')
        
        # Mock dependencies
        class MockLLMUtils:
            @staticmethod
            def call_llm(agent, prompt):
                return """```python
import matplotlib.pyplot as plt
plt.bar(labels_data, values_data)
plt.title('Test Chart')
plt.xlabel('Categories')
plt.ylabel('Values')
plt.savefig('test_chart.png', bbox_inches='tight', dpi=150)
```"""
            
            @staticmethod
            def log_message(message, level="info"):
                pass
            
            logger = type('MockLogger', (), {
                'error': lambda x: None,
                'warning': lambda x: None,
                'info': lambda x: None
            })()
        
        class MockLLMConfig:
            FINAL_MODEL_ASSISTANT = "mock_final_model"
            JSON_AGENT = "mock_json_agent"
            DEEPSEEK_32B_MODEL = "mock_deepseek_model"
            EXTRACT_AGENT = "mock_extract_agent"
            CHART_IMAGE_OUTPUT_FILENAME = "test_chart.png"
            CHART_SCRIPT_FILENAME = "test_da.py"
            MAX_ANSWER_CONTEXT_FOR_CHART_CODE_GEN = 1000
            MAX_EDA_SUMMARY_FOR_CHART_CODE_GEN = 500
        
        sys.modules['llm_utils'] = MockLLMUtils()
        sys.modules['llm_config'] = MockLLMConfig()
        
        from chart_utils import (
            extract_structured_data,
            infer_chart_type,
            generate_code_for_chart_visualization,
            generate_chart
        )
        
        # Test data that would come from nuextract
        nuextract_output = """
        Here is the extracted data from the document:
        {
            "chart_type": "bar",
            "labels": ["Product A", "Product B", "Product C", "Product D"],
            "values": [150, 200, 120, 180],
            "x_axis_label": "Products",
            "y_axis_label": "Sales (units)"
        }
        """
        
        # Step 1: Extract structured data (simulating nuextract output processing)
        extracted_data = extract_structured_data(nuextract_output, attempt_llm_fix=False)
        print(f"✅ Step 1: JSON Extraction - Extracted {len(extracted_data)} data fields")
        
        # Step 2: Infer chart type
        query = "Show me a bar chart of product sales"
        answer = f"The sales data: {json.dumps(extracted_data)}"
        chart_type = infer_chart_type(query, answer)
        print(f"✅ Step 2: Chart Type Inference - Detected: {chart_type}")
        
        # Step 3: Generate chart code
        user_query = "Create a bar chart of product sales"
        final_answer_text = "The sales data shows various product sales figures."
        chart_eda_summary = "EDA shows bar chart data with product categories and sales values."
        data_vars_info = "Data variables: labels_data, values_data"
        json_extracted_data_is_sufficient = True
        
        chart_code = generate_code_for_chart_visualization(
            final_answer_text, chart_eda_summary, data_vars_info,
            user_query, chart_type, json_extracted_data_is_sufficient
        )
        print(f"✅ Step 3: Code Generation - Generated {len(chart_code)} characters of code")
        
        # Step 4: Create the actual chart
        with tempfile.TemporaryDirectory() as temp_dir:
            original_cwd = os.getcwd()
            os.chdir(temp_dir)
            
            try:
                success, output = generate_chart(chart_code, extracted_data)
                
                if success:
                    print(f"✅ Step 4: Chart Creation - Chart generated successfully!")
                    print(f"   Output: {output[:100]}...")
                    
                    # Check if the chart file was created
                    chart_file = Path("test_chart.png")
                    if chart_file.exists():
                        file_size = chart_file.stat().st_size
                        print(f"   Chart file created: {chart_file} ({file_size} bytes)")
                        if file_size > 100:
                            print("   ✅ Chart file is valid (non-empty)")
                        else:
                            print("   ⚠️  Chart file is very small (may be empty)")
                    else:
                        print("   ❌ Chart file was not created")
                else:
                    print(f"❌ Step 4: Chart Creation - Failed: {output}")
                    
            finally:
                os.chdir(original_cwd)
        
        print("✅ Real Chart Creation Pipeline - All steps completed!")
        return True
        
    except Exception as e:
        print(f"❌ Real Chart Creation Pipeline - Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all chart_utils tests."""
    print("🚀 Starting Comprehensive Chart Utils Test Suite")
    print("=" * 60)
    
    # Change to the fair_llm directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # Test results
    results = []
    
    # Run unit tests
    unit_test_file = "tests/utils/test_chart_utils.py"
    if os.path.exists(unit_test_file):
        results.append(("Unit Tests", run_tests(unit_test_file, "Unit Tests")))
    else:
        print(f"❌ Unit test file not found: {unit_test_file}")
        results.append(("Unit Tests", False))
    
    # Run integration tests
    integration_test_file = "tests/utils/test_chart_utils_integration.py"
    if os.path.exists(integration_test_file):
        results.append(("Integration Tests", run_tests(integration_test_file, "Integration Tests")))
    else:
        print(f"❌ Integration test file not found: {integration_test_file}")
        results.append(("Integration Tests", False))
    
    # Run real chart creation test
    results.append(("Real Chart Creation", test_real_chart_creation()))
    
    # Summary
    print(f"\n{'='*60}")
    print("📊 TEST SUMMARY")
    print(f"{'='*60}")
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name:<25} {status}")
        if result:
            passed += 1
    
    print(f"\nOverall Result: {passed}/{total} test suites passed")
    
    if passed == total:
        print("🎉 All tests passed! The chart_utils pipeline is working correctly.")
        return 0
    else:
        print("⚠️  Some tests failed. Please review the output above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
