#!/usr/bin/env python3
"""
Demonstration script showing the complete pipeline from nuextract JSON extraction to chart creation.
This script simulates the real-world usage of the chart_utils module with nuextract data.
"""

import sys
import os
import json
import tempfile
from pathlib import Path

# Add the fairlib/utils directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'fairlib', 'utils'))

# Mock the dependencies
class MockLLMUtils:
    @staticmethod
    def call_llm(agent, prompt):
        # Return realistic chart code based on the prompt
        if "pie chart" in prompt.lower():
            return """```python
import matplotlib.pyplot as plt
plt.pie(values_data, labels=labels_data, autopct='%1.1f%%')
plt.title('Market Share Distribution')
plt.savefig('test_chart.png', bbox_inches='tight', dpi=150)
```"""
        elif "line chart" in prompt.lower():
            return """```python
import matplotlib.pyplot as plt
plt.plot(x_data, y_data, marker='o')
plt.title('Revenue Trend Over Time')
plt.xlabel('Quarter')
plt.ylabel('Revenue ($)')
plt.grid(True, alpha=0.3)
plt.savefig('test_chart.png', bbox_inches='tight', dpi=150)
```"""
        else:
            return """```python
import matplotlib.pyplot as plt
plt.bar(labels_data, values_data, color='skyblue')
plt.title('Sales Data')
plt.xlabel('Products')
plt.ylabel('Sales (units)')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('test_chart.png', bbox_inches='tight', dpi=150)
```"""
    
    @staticmethod
    def log_message(message, level="info"):
        print(f"[{level.upper()}] {message}")
    
    logger = type('MockLogger', (), {
        'error': lambda x: print(f"[ERROR] {x}"),
        'warning': lambda x: print(f"[WARNING] {x}"),
        'info': lambda x: print(f"[INFO] {x}")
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

# Mock the imports
sys.modules['llm_utils'] = MockLLMUtils()
sys.modules['llm_config'] = MockLLMConfig()

# Import chart_utils functions
from chart_utils import (
    extract_structured_data,
    extract_json_from_final_answer,
    infer_chart_type,
    generate_code_for_chart_visualization,
    generate_chart
)

def simulate_nuextract_extraction():
    """Simulate nuextract extracting data from different types of documents."""
    
    # Example 1: Sales data from a PDF report
    sales_data_text = """
    Quarterly Sales Report Q4 2023
    
    Product Performance:
    - Laptops: 1,250 units sold
    - Tablets: 890 units sold  
    - Smartphones: 2,100 units sold
    - Accessories: 3,450 units sold
    
    Total Revenue: $2.8M
    """
    
    # Simulate nuextract extracting structured data
    sales_extracted_data = {
        "chart_type": "bar",
        "labels": ["Laptops", "Tablets", "Smartphones", "Accessories"],
        "values": [1250, 890, 2100, 3450],
        "x_axis_label": "Product Category",
        "y_axis_label": "Units Sold",
        "title": "Q4 2023 Product Sales"
    }
    
    # Example 2: Market share data from a presentation
    market_share_text = """
    Market Share Analysis 2023
    
    Company Market Share:
    - TechCorp: 35%
    - InnovateInc: 25%
    - FutureTech: 20%
    - Others: 20%
    """
    
    market_share_extracted_data = {
        "chart_type": "pie",
        "labels": ["TechCorp", "InnovateInc", "FutureTech", "Others"],
        "values": [35, 25, 20, 20],
        "title": "Market Share Distribution 2023"
    }
    
    # Example 3: Revenue trend from financial report
    revenue_trend_text = """
    Annual Revenue Trend (2020-2023)
    
    Revenue by Year:
    2020: $1.2M
    2021: $1.8M
    2022: $2.3M
    2023: $2.8M
    """
    
    revenue_trend_extracted_data = {
        "chart_type": "line",
        "x": ["2020", "2021", "2022", "2023"],
        "y": [1200000, 1800000, 2300000, 2800000],
        "x_axis_label": "Year",
        "y_axis_label": "Revenue ($)",
        "title": "Annual Revenue Trend"
    }
    
    return [
        ("Sales Data", sales_data_text, sales_extracted_data),
        ("Market Share", market_share_text, market_share_extracted_data),
        ("Revenue Trend", revenue_trend_text, revenue_trend_extracted_data)
    ]

def demonstrate_pipeline():
    """Demonstrate the complete pipeline from nuextract to chart creation."""
    
    print("🚀 Chart Utils Pipeline Demonstration")
    print("=" * 60)
    print("This demonstration shows the complete pipeline from nuextract JSON extraction to chart creation.")
    print()
    
    # Get simulated nuextract data
    examples = simulate_nuextract_extraction()
    
    for i, (data_type, original_text, extracted_data) in enumerate(examples, 1):
        print(f"📊 Example {i}: {data_type}")
        print("-" * 40)
        
        # Step 1: Simulate nuextract output (JSON in text)
        nuextract_output = f"Extracted data from document: {json.dumps(extracted_data, indent=2)}"
        print(f"Step 1: Nuextract Output")
        print(f"   Original text: {original_text[:100]}...")
        print(f"   Extracted JSON: {json.dumps(extracted_data, indent=2)}")
        
        # Step 2: Extract structured data using chart_utils
        structured_data = extract_json_from_final_answer(nuextract_output)
        print(f"\nStep 2: JSON Extraction")
        print(f"   ✅ Successfully extracted {len(structured_data)} data fields")
        print(f"   Chart type: {structured_data.get('chart_type', 'unknown')}")
        
        # Step 3: Infer chart type
        query = f"Show me a {structured_data.get('chart_type', 'bar')} chart of {data_type.lower()}"
        answer = f"The data shows: {json.dumps(structured_data)}"
        inferred_chart_type = infer_chart_type(query, answer)
        print(f"\nStep 3: Chart Type Inference")
        print(f"   Query: {query}")
        print(f"   Inferred type: {inferred_chart_type}")
        print(f"   ✅ Match: {inferred_chart_type == structured_data.get('chart_type')}")
        
        # Step 4: Generate chart code
        user_query = f"Create a {inferred_chart_type} chart of {data_type.lower()}"
        final_answer_text = f"The {data_type.lower()} data shows various figures."
        chart_eda_summary = f"EDA shows {inferred_chart_type} chart data with relevant categories and values."
        data_vars_info = "Data variables: labels_data, values_data, x_data, y_data"
        json_extracted_data_is_sufficient = True
        
        chart_code = generate_code_for_chart_visualization(
            final_answer_text, chart_eda_summary, data_vars_info,
            user_query, inferred_chart_type, json_extracted_data_is_sufficient
        )
        
        print(f"\nStep 4: Code Generation")
        print(f"   Generated {len(chart_code)} characters of matplotlib code")
        print(f"   Code preview: {chart_code[:100]}...")
        
        # Step 5: Create the chart
        print(f"\nStep 5: Chart Creation")
        with tempfile.TemporaryDirectory() as temp_dir:
            original_cwd = os.getcwd()
            os.chdir(temp_dir)
            
            try:
                success, output = generate_chart(chart_code, structured_data)
                
                if success:
                    print(f"   ✅ Chart generated successfully!")
                    
                    # Check the chart file
                    chart_file = Path("test_chart.png")
                    if chart_file.exists():
                        file_size = chart_file.stat().st_size
                        print(f"   📁 Chart file: {chart_file} ({file_size} bytes)")
                        if file_size > 100:
                            print(f"   ✅ Chart file is valid")
                        else:
                            print(f"   ⚠️  Chart file is very small")
                    else:
                        print(f"   ❌ Chart file was not created")
                else:
                    print(f"   ❌ Chart generation failed: {output}")
                    
            finally:
                os.chdir(original_cwd)
        
        print(f"\n{'='*60}\n")

def main():
    """Run the pipeline demonstration."""
    try:
        demonstrate_pipeline()
        print("🎉 Pipeline demonstration completed successfully!")
        print("\nKey Features Demonstrated:")
        print("✅ JSON extraction from nuextract output")
        print("✅ Chart type inference")
        print("✅ Code generation for different chart types")
        print("✅ Actual chart creation with matplotlib")
        print("✅ Integration between nuextract and chart_utils")
        return 0
    except Exception as e:
        print(f"❌ Pipeline demonstration failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
