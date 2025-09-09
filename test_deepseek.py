#!/usr/bin/env python3
"""
Test script for DeepSeek 32B R1 WolframGPT implementation
Run this once the model download is complete
"""

import sys
from pathlib import Path

# Add the fair_llm directory to the Python path
sys.path.append(str(Path(__file__).parent))

def test_deepseek_wolfram():
    """Test the DeepSeek 32B R1 WolframGPT implementation"""
    print("🧮 Testing DeepSeek 32B R1 WolframGPT Implementation")
    print("=" * 60)
    
    try:
        from fairlib.utils.WolframGPT import (
            chat_with_tools, 
            interpret_user_input, 
            interpret_wolfram_result
        )
        print("✅ All functions imported successfully")
        
        # Test cases
        test_cases = [
            "Hello, how are you?",
            "What is 2+2?",
            "What is the integral of x^2?",
            "Convert 100 miles to kilometers",
            "How are you today?"
        ]
        
        for i, test_input in enumerate(test_cases, 1):
            print(f"\n🔍 Test {i}: {test_input}")
            print("-" * 40)
            
            # Test input interpretation
            interpretation = interpret_user_input(test_input)
            print(f"Interpretation: {interpretation}")
            
            # Test complete pipeline
            response = chat_with_tools(test_input)
            print(f"Response: {response}")
            print()
        
        print("✅ All tests completed successfully!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_deepseek_wolfram()
